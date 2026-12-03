"""The job that actually runs.

Everything else in this package is a component; this is the thing that fires on
a schedule, reads the real league, decides, and tells the user. Its contract:

  * It never acts on unverified data. A failed invariant pages him and stops.
  * It never fails silently. Every terminal state sends a message — including
    "nothing to change", because silence is indistinguishable from a dead bot.
  * A dead session is a normal outcome with a one-tap fix, not a crash.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import structlog

from fantasy_bot.calibration.ledger import DecisionRecord, Ledger, PredictionRecord
from fantasy_bot.config import Settings
from fantasy_bot.db.models import require_utc
from fantasy_bot.decide.weekly import PlayerWeek, decide_week, to_action
from fantasy_bot.execute.executor import Action, ExecutionResult, Executor, Outcome
from fantasy_bot.execute.proposals import (
    INSTRUCTION_KEY,
    Proposal,
    record_proposal,
    record_result,
    was_vetoed,
)
from fantasy_bot.execute.veto_token import kill_link
from fantasy_bot.ingest.yahoo_fetch import (
    SessionExpiredError,
    TeamSnapshot,
    check_session,
    fetch_team,
    is_session_failure,
    unreachable_message,
)
from fantasy_bot.ingest.yahoo_html import (
    ACTIVE_ROSTER_SIZE,
    IR_SLOTS,
    PlayerPoints,
    game_started,
    scheduled_kickoff,
)
from fantasy_bot.jobs.locks import (
    KICKOFF_MARGIN,
    PACIFIC,
    next_early_kickoff_lock,
    next_lock,
    next_thursday_lock,
)
from fantasy_bot.notify.telegram import Level, TelegramNotifier
from fantasy_bot.projections.availability import Designation, parse_designation
from fantasy_bot.projections.consensus import YahooRef, prepare_consensus
from fantasy_bot.routines_io.store import SubmissionStore
from fantasy_bot.yahoo.session import SessionStore

log = structlog.get_logger(__name__)

# Yahoo standard slots for this league, read off the real roster page.
SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "W/R/T", "K", "DEF"]

# The 2026 game key. Several comments in this repo assume 461; it is 470, and
# that was verified against the live league (AGENTS.md, AGENTS.md ("How lazybot talks to Yahoo")).
YAHOO_GAME_KEY = "470"


def league_key(settings: Settings) -> str:
    """The partition every uniqueness constraint on `proposed_action` is scoped to.

    Derived rather than configured. `YAHOO_LEAGUE_KEY` is dead config per
    AGENTS.md and is empty in production, and what matters here is not the form
    of the string but that it never changes: if it did, open proposals for the
    week would stop being found and every supersede would miss, silently. It is
    still honored when set, because a league key read off Yahoo is more right
    than one assembled from a constant.
    """
    return settings.yahoo_league_key or f"{YAHOO_GAME_KEY}.l.{settings.yahoo_league_id}"


@dataclass(frozen=True, slots=True)
class JobResult:
    status: str  # ok | session_expired | unverified | disabled | error
    detail: str = ""
    notified: bool = False
    # The proposal row this run queued, or None when the database was
    # unreachable. None means "advised but not persisted", which is a degraded
    # success and never a reason to withhold the recommendation.
    proposal_id: int | None = None


def run_weekly_lineup(
    settings: Settings,
    *,
    week: int,
    executor: Executor | None = None,
    job_id: str = "friday-lineup",
) -> JobResult:
    """Read the league, decide the lineup, and report it.

    The decision reaches the user through an `Executor` rather than through a
    direct `notifier.send`. Nothing about the message changes — `AdvisoryExecutor`
    is the default and it is handed the exact text this job has always sent —
    but the decision now travels the pipeline autonomy will use, and leaves a
    `proposed_action` row behind it. Every idempotency collision and supersede
    race therefore surfaces now, while the worst outcome is a duplicate text.
    """
    notifier = TelegramNotifier(settings)
    # A game-day sweep is a second look at a lineup already set. When it cannot
    # look, that lineup stands, and saying "set it manually" would be false.
    late = job_id == GAME_DAY_SWEEP

    if not settings.bot_enabled:
        log.info("weekly.skipped", reason="BOT_ENABLED=false")
        return JobResult("disabled", "BOT_ENABLED is false")

    # Validate the alert channel before doing the work. A dead token here would
    # otherwise let the whole run complete and report nothing.
    check = notifier.verify()
    if not check.delivered:
        log.error("weekly.telegram_dead", detail=check.detail)
        return JobResult("error", f"telegram unusable: {check.detail}")

    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        notifier.send(
            "Yahoo session missing",
            _reauth_message(settings, "No session cookie is stored."),
            Level.CRITICAL,
        )
        return JobResult("session_expired", "no session stored", notified=True)

    alive, why = check_session(session, league_id=settings.yahoo_league_id)
    if not alive and not is_session_failure(why):
        notifier.send(
            "Late lineup check skipped — Yahoo did not answer" if late
            else "Lineup not checked — Yahoo did not answer",
            unreachable_message(
                why, LATE_CHECK_STANDS if late
                else "No lineup was set by this run. Set it manually if a game is close.",
            ),
            Level.WARNING if late else Level.CRITICAL,
        )
        return JobResult("error", why, notified=True)
    if not alive:
        notifier.send(
            "Yahoo session expired",
            _reauth_message(settings, why),
            Level.CRITICAL,
        )
        return JobResult("session_expired", why, notified=True)

    try:
        mine = fetch_team(
            session=session,
            league_id=settings.yahoo_league_id,
            team_id=settings.yahoo_team_id,
            expected_team_name=settings.yahoo_team_name,
            week=week,
        )
    except SessionExpiredError as exc:
        notifier.send("Yahoo session expired", _reauth_message(settings, str(exc)), Level.CRITICAL)
        return JobResult("session_expired", str(exc), notified=True)

    if not mine.report.passed:
        # Refusing is the correct behavior: acting on a roster that might not be
        # his is worse than not acting.
        notifier.send(
            "Late lineup check skipped — data failed verification" if late
            else "Lineup check skipped — data failed verification",
            "The roster read from Yahoo did not pass its own consistency checks, "
            "so no recommendation was made.\n\n"
            + "\n".join(f"• {f}" for f in mine.report.failures)
            + "\n\n" + (LATE_CHECK_STANDS if late else "Set your lineup manually this week."),
            Level.WARNING if late else Level.CRITICAL,
        )
        return JobResult("unverified", "; ".join(mine.report.failures), notified=True)

    adjustments, llm_input = _routine_adjustments(settings, week)

    # The second opinion, applied after verification (which must judge Yahoo's
    # own numbers against Yahoo's published totals) and before deciding. Yahoo
    # alone until a blend weight has been earned out of sample; see
    # projections/consensus.py. It cannot fail this run. Players the routine
    # adjusted are held at Yahoo's number: its multipliers were judged against
    # that number, and on top of a blend they could count the same news twice.
    # Players who have played are left out: their number is fixed now, and an
    # archive row captured after kickoff would be graded as a prediction.
    locked = {
        p.yahoo_id for p in mine.players
        if game_started(mine.game_statuses.get(p.yahoo_id, ""))
    }
    consensus = prepare_consensus(
        settings.data_dir,
        week=week,
        players=[
            YahooRef(p.yahoo_id, p.name, p.position, p.team,
                     mine.projections.get(p.yahoo_id, 0.0), "roster", p.injury)
            for p in mine.players
            if p.yahoo_id not in locked
        ],
        job=job_id,
        hold=adjustments.keys(),
    )
    mine = mine.with_projections(consensus.apply(mine.projections))

    decision = decide_week(
        week=week,
        slots=SLOTS,
        roster=_to_player_weeks(mine, adjustments, game_day=job_id in GAME_DAY_JOBS),
        opponent_projection=_opponent_total(mine),
        seed=week,
        llm_input=llm_input,
    )

    benched, started = decision.changes_vs_current()
    holes = unfilled_slots(decision)
    reserve, reserve_note = reserve_moves(mine)
    to_ir = [pid for pid, slot in reserve.items() if slot == "IR"]
    stuck = stuck_in_ir(mine, reserve)
    if stuck:
        # A player off IR with the roster full freezes every transaction --
        # a hole fill included, so none is attempted until he has room.
        from fantasy_bot.jobs.waivers import make_room

        log.warning("weekly.stuck_in_ir", week=week, players=[p.name for p in stuck])
        make_room(settings, mine, stuck=stuck, week=week, job_id=job_id,
                  notifier=notifier, starting=frozenset(decision.lineup.player_ids()))
    if job_id == GAME_DAY_SWEEP and not (benched or started or holes or reserve):
        # The game-day sweeps run four times a week to catch a starter ruled out
        # late. When nothing changed there is nothing to say: Friday's message
        # already stands, and a fourth "no change" a week is noise.
        log.info("weekly.game_day_sweep_quiet", week=week)
        return JobResult("ok", "no change", notified=False)

    _record(settings, decision, mine, week, consensus_weight=consensus.weight)

    title = (
        f"Week {week} — lineup change"
        if benched or started
        else f"Week {week} — moving players to IR"
        if to_ir
        else f"Week {week} — moving players off IR"
        if reserve
        else f"Week {week} — no lineup change needed"
    )
    instruction = _format(
        decision, mine, week, autonomous=settings.writes_allowed, basis=consensus.note
    )
    if reserve_note:
        instruction = f"{reserve_note}\n\n{instruction}"

    key = league_key(settings)
    # The before-state is part of the decision's identity, not context: a roster
    # PUT replaces the whole week, so the same target lineup against a different
    # current lineup is a different write. Hashing the target alone made the
    # Sunday sweep's re-derivation look like Friday's row and get dropped.
    before = {p.yahoo_id: p.slot for p in mine.players}
    action = to_action(decision, league_key=key, before=before, reserve=reserve)

    # Proposed, then acted on -- the row exists before anything acts on it, and
    # now it also waits. Best-effort by design: a dead database degrades this run
    # rather than costing the user a lineup.
    window = _veto_window_minutes(settings, job_id)
    now = datetime.now(UTC)
    deadline = _deadline(job_id, now)
    # And never past the kickoff of a player this lineup moves. The job
    # deadlines above are the main windows; a game-day sweep moving a 1:25 PM
    # player, or any run moving a Monday-night one, is bound by his game.
    # Every player whose slot changes, not only who comes in or goes out: a
    # starter moved from WR to W/R/T, or one moved to or off IR, is a move
    # Yahoo refuses once his game locks.
    target = {f.player_id: f.slot for f in decision.lineup.assignments}
    moved = {
        p.yahoo_id for p in mine.players
        if p.slot not in IR_SLOTS and target.get(p.yahoo_id, "BN") != p.slot
    } | set(reserve)
    kickoffs = [
        scheduled_kickoff(mine.game_statuses.get(pid, ""), now) for pid in moved
    ]
    kickoffs = [k for k in kickoffs if k is not None]
    if kickoffs:
        deadline = min(deadline, min(kickoffs) - KICKOFF_MARGIN)
    # A margin short of the deadline, never onto it: the worker runs
    # `expire_overdue` before `claim_due`, so a row whose execute_at equals its
    # deadline is expired rather than executed (the waiver path learned this as
    # `_EXECUTE_MARGIN`). Never earlier than now.
    execute_at = max(
        min(now + timedelta(minutes=window), deadline - LINEUP_EXECUTE_MARGIN), now
    )

    if job_id == GAME_DAY_SWEEP and was_vetoed(action, league_key=key, settings=settings):
        # The same lineup against the same roster, killed earlier this week. A
        # later sweep re-deriving it would fire it unless the user vetoed again.
        log.info("weekly.game_day_sweep_vetoed_earlier", week=week)
        return JobResult("ok", "vetoed earlier", notified=False)

    proposal = record_proposal(
        action,
        league_key=key,
        settings=settings,
        execute_at=execute_at,
        deadline=deadline,
        # The worker holds an Action, not this snapshot, and cannot re-derive the
        # instruction text. Storing it is what lets the degraded path tell the user
        # exactly what to do when the write is refused.
        #
        # The blend weight rides along for D1: with the projection archive's
        # rows for this job and week, every number the decision used is
        # recoverable. Merged under the action's payload, so it cannot touch
        # the decision or its hash.
        extra_payload={
            INSTRUCTION_KEY: instruction,
            "consensus_weight": consensus.weight,
        },
        before_state=before,
    )
    if proposal is None:
        log.warning("weekly.proposal_not_persisted", week=week)
    elif not proposal.created:
        log.info("weekly.already_proposed", week=week, row_id=proposal.row_id)

    # An injected executor means a caller wants this run to act immediately
    # rather than queue -- the tests, and nothing else. The scheduler never
    # passes one: the worker at the end of the window is what executes now.
    if executor is not None:
        result = executor.execute(action)
        record_result(proposal, result, settings=settings)
        row_id = proposal.row_id if proposal else None
        if not result.succeeded:
            log.error("weekly.not_delivered", week=week, outcome=str(result.outcome))
            return JobResult("error", result.detail, notified=False, proposal_id=row_id)
        return JobResult("ok", decision.summary(), notified=True, proposal_id=row_id)

    if job_id == GAME_DAY_SWEEP and proposal is not None and not proposal.created:
        # The same lineup against the same roster an earlier run already
        # proposed or made -- including a move the writer found nothing to do
        # for. Re-announcing it as "live now" four times a week is noise.
        log.info("weekly.game_day_sweep_already_covered", week=week, row_id=proposal.row_id)
        sent = True
    else:
        sent = _announce(
            settings,
            notifier,
            title=title,
            instruction=instruction,
            proposal=proposal,
            action=action,
            execute_at=execute_at,
        )
    row_id = proposal.row_id if proposal else None

    # Every starting slot filled, or the user told loudly that one is not. The
    # lineup above is the best this roster allows; a slot nobody on it can
    # fill -- the only TE ruled out on Friday -- is a free-agent add, and after
    # Wednesday nothing else would make one.
    if holes and not stuck:
        from fantasy_bot.jobs.waivers import fill_lineup_holes

        log.warning("weekly.unfilled_slots", week=week, slots=holes, job=job_id)
        fill_lineup_holes(settings, week=week, job_id=job_id)
    if not sent:
        # The proposal did not reach the user. Reporting "ok" would tell the
        # breadcrumb -- and so the watchdog -- that he was told when he was not,
        # which is the same class of lie as reporting a recommendation as
        # executed. Worse under autonomy: the worker will execute this on the
        # deadline regardless, so an undelivered alert is a move made with no
        # veto window at all. Fail the row so nothing fires unannounced.
        if proposal is not None:
            record_result(
                proposal,
                ExecutionResult(action, Outcome.FAILED, "proposal alert not delivered"),
                settings=settings,
            )
        log.error("weekly.proposal_not_announced", week=week)
        return JobResult(
            "error", "proposal alert not delivered", notified=False, proposal_id=row_id
        )

    return JobResult("ok", decision.summary(), notified=True, proposal_id=row_id)


# Five minutes, not the waiver path's fifteen: the Sunday sweep has only a
# twenty-five minute gap to its deadline, and the worker ticks every two.
LINEUP_EXECUTE_MARGIN = timedelta(minutes=5)

# The sweeps that run after inactives are announced for a later window: see
# `scheduler.GAME_DAY_SWEEP_TIMES`.
GAME_DAY_SWEEP = "game-day-sweep"
GAME_DAY_SWEEP_HORIZON = timedelta(hours=2)
LATE_CHECK_STANDS = (
    "The lineup set earlier still stands. This run was the late check for a "
    "starter ruled out before a later game; look at any late-game starter on "
    "the injury report yourself."
)


def reserve_moves(snapshot: TeamSnapshot) -> tuple[dict[str, str], str]:
    """IR-slot moves this roster needs, and a line for the user saying so.

    A player Yahoo carries as Injured Reserve, sitting on the bench while an IR
    slot is open, is a bench spot thrown away: Week 5 to 6 of 2026 had three of
    five bench spots held that way with both IR slots empty, and the roster
    audit's "move them to IR" went unacted on for two weeks. A player in an IR
    slot who is no longer on IR must come off it -- Yahoo blocks every add and
    drop while he sits there -- and goes to the bench if there is room.

    Only on the page's own IR count: without it, nothing is moved.
    """
    if snapshot.ir_usage is None:
        return {}, ""
    used, total = snapshot.ir_usage

    def locked(p) -> bool:
        return game_started(snapshot.game_statuses.get(p.yahoo_id, ""))

    moves: dict[str, str] = {}
    lines: list[str] = []
    stranded = sorted(
        (p for p in snapshot.players
         if p.slot == "BN" and parse_designation(p.injury) is Designation.IR
         and not locked(p)),
        key=lambda p: p.yahoo_id,
    )
    to_ir = stranded[: max(0, total - used)]
    for p in to_ir:
        moves[p.yahoo_id] = "IR"
    if to_ir:
        lines.append("Moving to IR (frees a bench spot each): "
                     + ", ".join(p.name for p in to_ir) + ".")

    active = sum(1 for p in snapshot.players if p.slot not in IR_SLOTS) - len(to_ir)
    # The designation does render on an occupied IR row: the live page read
    # back after the first IR move, 2026-10-17, shows both players with it
    # (tests/test_ir_full_page.py). The writer still moves him only if Yahoo's
    # roster read agrees he is off IR (`session_write._reserve_slot`).
    off: list[str] = []
    for p in activated_in_ir(snapshot):
        if active < ACTIVE_ROSTER_SIZE:
            moves[p.yahoo_id] = "BN"
            off.append(p.name)
            active += 1
        else:
            log.warning("weekly.healed_in_ir_without_room", player=p.name)
    if off:
        lines.append("Moving off IR to the bench (no longer injured): "
                     + ", ".join(off) + ".")
    return moves, " ".join(lines)


def activated_in_ir(snapshot: TeamSnapshot) -> list:
    """Players in an IR slot who are no longer on IR and can be moved now.

    Healthy, questionable or doubtful only -- designations no IR slot takes.
    An Out player (and Yahoo's NA, SUSP, COVID-19) stays: whether this league's
    IR slots accept Out is not established, and treating him as activated when
    Yahoo does not would announce a move the writer then skips, every run, and
    could force a drop nobody needed.
    """
    return [
        p for p in snapshot.players
        if p.slot in IR_SLOTS
        and parse_designation(p.injury) in _ACTIVATED
        and not game_started(snapshot.game_statuses.get(p.yahoo_id, ""))
    ]


_ACTIVATED = frozenset({Designation.NONE, Designation.QUESTIONABLE, Designation.DOUBTFUL})


def stuck_in_ir(snapshot: TeamSnapshot, reserve: dict[str, str]) -> list:
    """Activated players `reserve_moves` could not move for want of a spot.

    Yahoo blocks every add and drop while one sits there, so each needs a drop
    (`waivers.make_room`). Only on the page's own IR count, like the moves.
    """
    if snapshot.ir_usage is None:
        return []
    return [p for p in activated_in_ir(snapshot) if reserve.get(p.yahoo_id) != "BN"]


def unfilled_slots(decision) -> list[str]:
    """Starting slots the decision leaves empty: no startable rostered player
    can fill them, and none is locked into them."""
    filled = {f.index for f in decision.lineup.assignments}
    return [slot for i, slot in enumerate(SLOTS) if i not in filled]


def _on_bye(snapshot: TeamSnapshot, player) -> bool:
    """On bye by two signals, not one: his row's bye column equals the week AND
    Yahoo gave him no projection -- exactly what verification exempts. The bye
    number is read positionally, so a column Yahoo inserts could make it equal
    the week for a player who plays; benching a starter on one cell is the
    failure. When the two disagree he is left startable and it is logged."""
    if snapshot.week is None:
        return False
    bye = snapshot.points.get(player.yahoo_id, PlayerPoints()).on_bye(snapshot.week)
    projected = snapshot.projections.get(player.yahoo_id, 0.0) > 0
    if bye and projected:
        log.warning(
            "weekly.bye_column_disagrees", player=player.name, week=snapshot.week
        )
    return bye and not projected


def _veto_window_minutes(settings: Settings, job_id: str) -> int:
    """How long the user gets to say no.

    Not one constant. The Thursday job runs at 8:00 AM PT against a 9:25 AM
    deadline; the Friday job runs at 3:25 PM PT with a whole evening before
    anything matters; the Sunday sweep runs at 9:30 AM against a roughly
    10:00 AM lock and has twenty minutes to spare, not two hours. `propose`
    clamps to the deadline as a backstop, but a window chosen per job is the
    difference between a veto window and a formality.
    """
    if job_id in ("sunday-sweep", GAME_DAY_SWEEP):
        return settings.veto_window_minutes_sweep
    if job_id == "thursday-lineup":
        return settings.veto_window_minutes_thursday
    return settings.veto_window_minutes_lineup


def _deadline(job_id: str, now: datetime) -> datetime:
    """When this job's proposal stops being worth executing.

    The Thursday run exists to set Thursday's players before they lock, so its
    deadline is Thursday morning rather than Sunday's. With Sunday's, a Thursday
    row that missed its window would still fire hours after the players it was
    written for had locked -- harmless, since locked players keep their slots,
    but a move made for no reason it was proposed for.
    """
    if job_id == GAME_DAY_SWEEP:
        # Its real bound is the kickoff of the players it moves, applied by the
        # caller. This only stops a row outliving the window it was written for.
        return now + GAME_DAY_SWEEP_HORIZON
    base = next_thursday_lock(now) if job_id == "thursday-lineup" else next_lock(now)
    # And never past an early kickoff (`locks.EARLY_KICKOFFS`): the dated run
    # before a Wednesday or Friday game exists to beat it, and a row that missed
    # it would otherwise fire after those players locked.
    early = next_early_kickoff_lock(now)
    return min(base, early) if early is not None else base


def _announce(
    settings: Settings,
    notifier: TelegramNotifier,
    *,
    title: str,
    instruction: str,
    proposal: Proposal | None,
    action: Action,
    execute_at: datetime,
) -> bool:
    """Tell the user what is about to happen, and how to stop it.

    The kill link is the entire point of the window, so a proposal that cannot
    carry one must say so rather than imply a veto is available. Three ways that
    happens: the database was unreachable (no row, nothing to cancel),
    `VETO_TOKEN_SECRET` is unset (no link can be trusted), and the row this run
    adopted has already been executed (nothing left to stop). All three are
    reported as what they are.

    **The time announced comes from the ROW, never from this run's arithmetic.**
    `propose` returns `created=False` when D3 matched a decision already queued
    or already done — the quiet week where the Sunday sweep re-derives Friday's
    lineup from an unchanged roster is exactly that case. Announcing the locally
    computed `execute_at` then told the user a move would be submitted at 9:50 AM
    when the row it adopted was written Friday and, if Friday's worker had
    already run, was `executed`: a message promising a future write for a move
    already made, carrying a kill link that answers "too late" when tapped.
    """
    if proposal is not None and proposal.already_done:
        # Already live on Yahoo. Saying anything else here is the failure this
        # project rates worst, and a kill link would be actively misleading.
        body = (
            f"{instruction}\n\nThis was already submitted to Yahoo earlier and is "
            "live now — nothing further will be sent, and there is nothing to "
            "cancel. Reported again because the roster still supports it."
        )
        result = notifier.send(title, body, Level.INFO)
        return bool(getattr(result, "delivered", True))

    # An adopted row keeps the window it was written with; only a row this run
    # created has the window this run computed.
    effective = execute_at
    if proposal is not None and proposal.execute_at is not None:
        # require_utc, because SQLite hands back a NAIVE datetime even from a
        # timezone=True column, and comparing that against an aware now() raises
        # TypeError. The helper existed for exactly this and had no importer.
        effective = require_utc(proposal.execute_at)

    # An adopted row's window may already have closed — the worker was down, or
    # this is Friday's row seen again on Sunday. "Will submit at 5:25 PM on
    # Friday" read on Sunday morning is a false statement about the future, so
    # a lapsed window is described as what it is: imminent.
    autonomous = settings.writes_allowed
    if effective <= datetime.now(UTC):
        lead = (
            "The bot will submit this to Yahoo within the next few minutes "
            "unless you stop it now."
            if autonomous
            else "The bot will send you this instruction within the next few "
            "minutes. Nothing is submitted to Yahoo — this build is advisory."
        )
    else:
        when = effective.astimezone(PACIFIC).strftime("%-I:%M %p %Z on %A")
        lead = (
            f"The bot will submit this to Yahoo at {when} unless you stop it."
            if autonomous
            else f"The bot will send you this instruction at {when}. "
            "Nothing is submitted to Yahoo — this build is advisory."
        )

    link = _kill_link(settings, proposal, action)
    # The link goes ABOVE the lineup table, not after it. `TelegramNotifier`
    # truncates an over-length body from the end, and the kill link is the one
    # element the entire veto window depends on — putting it last means the
    # first thing overflow deletes is the ability to stop the write. Today's
    # bodies are nowhere near 4096 characters, which is exactly when to fix the
    # ordering rather than after a roster grows.
    body = f"{lead}\n\n{link}\n\n{instruction}"
    result = notifier.send(title, body, Level.INFO)
    return bool(getattr(result, "delivered", True))


def _kill_link(settings: Settings, proposal: Proposal | None, action: Action) -> str:
    """This job's kill link. The minting lives in `execute/veto_token.py`.

    Shared with the waiver job rather than copied, so the two cannot drift into
    promising different things about whether a move can be stopped.
    """
    return kill_link(
        settings,
        proposal.row_id if proposal else None,
        action.decision_hash,
        by_hand="Set your lineup by hand.",
    )


def _record(
    settings: Settings,
    decision,
    snapshot: TeamSnapshot,
    week: int,
    *,
    consensus_weight: float = 0.0,
) -> None:
    """Write what we believed, before we know whether it was right.

    Recorded on every run including no-change weeks: a bot that only logs the
    weeks it intervened cannot be scored against doing nothing.

    `projection` is the number the decision used, which is blended once a
    consensus weight is live; `yahoo_projection` keeps Yahoo's own beside it,
    so the column never silently changes meaning in an append-only file.
    """
    yahoo = (
        snapshot.yahoo_projections
        if snapshot.yahoo_projections is not None
        else snapshot.projections
    )
    ledger = Ledger(settings.data_dir)
    ledger.record_predictions(
        [
            PredictionRecord(
                week=week,
                player_id=p.player_id,
                player_name=p.name,
                position=p.position,
                projection=p.projection,
                play_probability=p.availability(),
                probability_source=(
                    "routine" if p.play_probability_override is not None else "prior"
                ),
                routine_confidence=(
                    p.override_confidence if p.play_probability_override is not None else ""
                ),
                # What the engine would have used had no routine run.
                # `availability_shift()` is defined as blended - prior, so the
                # prior is exactly recoverable and does not have to be
                # recomputed here. Recorded only where something was actually
                # displaced; elsewhere the prior IS `play_probability` and a
                # duplicate would let the override scorer count untouched rows.
                prior_probability=(
                    p.availability() - p.availability_shift()
                    if p.play_probability_override is not None
                    else None
                ),
                yahoo_projection=yahoo.get(p.player_id),
                consensus_weight=consensus_weight,
            )
            for p in decision.players.values()
            # A player whose game has started has no prediction left to make,
            # and the ledger keeps the LATEST row per player-week: a Sunday row
            # for a Thursday player would replace what was believed before he
            # played with whatever Yahoo shows after.
            if not p.locked
        ]
    )
    ledger.record_decision(
        DecisionRecord(
            week=week,
            recommended_ids=list(decision.lineup.player_ids()),
            current_ids=list(decision.current_player_ids),
            recommended_projection=sum(
                decision.players[f.player_id].adjusted_projection()
                for f in decision.lineup.assignments
                if f.player_id in decision.players
            ),
            current_projection=snapshot.projected_total,
            opponent_projection=_opponent_total(snapshot),
            win_probability=decision.lineup.win_probability,
        )
    )


def _routine_adjustments(
    settings: Settings, week: int
) -> tuple[dict[str, dict], str]:
    """This week's scouting input, keyed by Yahoo player id, and its freshness.

    Until now nothing read the store. The routine ran on its schedule, the API
    accepted the submission, the volume persisted it, and the lineup job
    constructed every PlayerWeek without ever setting play_probability_override,
    volume_multiplier or practice — so `llm_input` was hardcoded "absent" in
    production and the single largest measured edge in this system (+6.1pp of
    win probability on a doubtful starter) was disconnected from the decision it
    exists to inform.

    Returns ({} , "absent") when nothing was submitted, which D2 treats as a
    normal state rather than an error.
    """
    stored = SubmissionStore(settings.data_dir).latest("news-usage-adjustments", week)
    if stored is None:
        return {}, "absent"

    by_player: dict[str, dict] = {}
    for adjustment in stored.payload.get("adjustments", []):
        key = str(adjustment.get("player_key", ""))
        # Yahoo player keys look like "461.p.1234"; the roster is keyed on the
        # bare id. Accept either so a routine that echoes one form still lands.
        player_id = key.rsplit(".", 1)[-1] if key else ""
        if player_id:
            by_player[player_id] = adjustment

    freshness = stored.freshness()
    log.info(
        "weekly.routine_input",
        week=week,
        slot=stored.slot,
        adjustments=len(by_player),
        freshness=freshness,
        age_hours=round(stored.age_hours, 1),
    )
    return by_player, freshness


def is_locked(snapshot: TeamSnapshot, player_id: str, *, game_day: bool = False) -> bool:
    """Whether a player's game has kicked off, so Yahoo will not move him.

    His status cell says so, or his row already carries a score -- no captured
    unplayed page has ever shown one. On a game-day run a status that did not
    read at all counts as locked too: no capture has shown a live game's
    markup, and moving a locked player makes Yahoo refuse the entire lineup,
    while leaving an unlocked one in place costs at most this one change.
    """
    status = snapshot.game_statuses.get(player_id, "")
    if game_started(status):
        return True
    points = snapshot.points.get(player_id)
    if points is not None and points.actual is not None:
        return True
    # Only one row missing while others read. No status read at all is the
    # parser broken, and locking the whole roster on it would freeze the
    # lineup in silence; that case stays as it was.
    return game_day and not status.strip() and bool(snapshot.game_statuses)


# The runs made while games are being played.
GAME_DAY_JOBS = frozenset({GAME_DAY_SWEEP, "sunday-sweep"})


def _to_player_weeks(
    snapshot: TeamSnapshot,
    adjustments: dict[str, dict] | None = None,
    *,
    game_day: bool = False,
) -> list[PlayerWeek]:
    adjustments = adjustments or {}
    players = []
    for p in snapshot.players:
        adjustment = adjustments.get(p.yahoo_id, {})
        players.append(
            PlayerWeek(
                player_id=p.yahoo_id,
                name=p.name,
                position=p.position,
                projection=snapshot.projections.get(p.yahoo_id, 0.0),
                designation=parse_designation(p.injury),
                # Same NFL game -> shared environment. Team is the best proxy we
                # have without a schedule feed.
                game_id=p.team or None,
                team_id=p.team or None,
                currently_starting=p.is_starter,
                current_slot=p.slot,
                locked=is_locked(snapshot, p.yahoo_id, game_day=game_day),
                # Read off the player's own row. Yahoo gives a bye no projection,
                # so he already scored 0.0 -- but "startable at zero" and "on
                # bye" are different facts, and only the second benches him by
                # rule and names him in the alert's "On bye" line.
                on_bye=_on_bye(snapshot, p),
                # Blended with the measured prior, never substituted for it —
                # see availability.reconcile_play_probability.
                play_probability_override=adjustment.get("play_probability"),
                override_confidence=adjustment.get("confidence", "medium"),
                volume_multiplier=float(adjustment.get("volume_multiplier", 1.0)),
            )
        )
    return players


def _opponent_total(snapshot: TeamSnapshot) -> float:
    """The published total that is NOT ours. See TeamSnapshot for why."""
    return snapshot.opponent_projection


def _reauth_message(settings: Settings, why: str) -> str:
    return (
        f"{why}\n\n"
        "The bot cannot read your league until the session is refreshed. "
        "No lineup was set.\n\n"
        "To fix (about 30 seconds):\n"
        f"1. Open {settings.engine_public_url}/admin/session/form\n"
        "2. In Yahoo Fantasy on desktop, DevTools > Network, reload, right-click "
        "the first document request > Copy > Copy as cURL\n"
        "3. Paste it into the form"
    )


def _format(
    decision,
    snapshot: TeamSnapshot,
    week: int,
    *,
    autonomous: bool = False,
    basis: str = "",
) -> str:
    lines = [decision.summary(), "", decision.rationale(), "", "Starting lineup:"]
    for fill in decision.lineup.assignments:
        player = decision.players.get(fill.player_id)
        if player is None:
            continue
        availability = player.availability()
        flag = f"  ({availability:.0%} to play)" if availability < 0.9 else ""
        lines.append(
            f"  {fill.slot:6} {player.name} — {player.adjusted_projection():.1f}{flag}"
        )
    recommended = sum(
        decision.players[f.player_id].adjusted_projection()
        for f in decision.lineup.assignments
        if f.player_id in decision.players
    )
    lines += [
        "",
        f"Recommended lineup projects {recommended:.1f}; "
        f"your current lineup projects {snapshot.projected_total:.1f}. "
        f"Opponent {_opponent_total(snapshot):.1f}.",
        *([f"Projections: {basis}."] if basis else []),
        "",
        _submission_note(autonomous),
    ]
    return "\n".join(lines)


def _submission_note(autonomous: bool) -> str:
    """The one line that must never be wrong.

    This used to read "Advisory only — Yahoo's API is read-only, so nothing was
    submitted." Both halves were a problem. The reason was false: the public API
    is read-only, the platform is not, and a per-player roster PUT was proved
    against the real league on 2026-09-14 (AGENTS.md ("How lazybot talks to Yahoo")). And
    the claim itself becomes false the moment `writes_allowed` is true, which is
    a single environment variable away — at which point the bot would be setting
    lineups while telling the user it had not.

    So it is derived from the flag that actually governs the write, and never
    written as a constant.
    """
    if autonomous:
        return (
            "The bot will submit this to Yahoo itself unless you cancel it first — "
            "you will get a second message confirming what landed."
        )
    return (
        "Advisory only — nothing will be submitted to Yahoo. Writes are turned off "
        "on the engine, so this one is yours to set."
    )
