"""The job that closes the loop: what actually happened, written down.

Everything else in this engine makes claims. This is the only thing that checks
them. Until it existed the calibration ledger recorded predictions into a file
nothing ever read back, so no statement about whether the bot helps — or hurts —
could be settled by anything except opinion.

What it writes, once per completed week:

  * every rostered player's realized points, bench included, because scoring a
    lineup decision means comparing the lineup we recommended against the one
    that was set, and those differ precisely in bench players
  * whether each player actually took a snap, which is what makes the play
    probabilities scorable — availability is the largest measured edge in the
    system and nothing has ever checked it against reality
  * both teams' published totals, so the week's result is recorded as a result

Three things it refuses to do, in descending order of how badly they would end:

  **It will not write a week twice.** The ledger is append-only by design, so a
  double-fire double-counts forever and every running total is wrong with no way
  to correct it. `Ledger.has_outcome` is checked first.

  **It will not write a week that is not over.** A player whose game has not
  kicked off shows an en dash, not a zero, and the team page during Sunday
  afternoon is a partial sum that looks exactly like a final one. Both the
  per-player dashes and the game-status lines have to agree the week is done.

  **It will not write numbers that do not reconcile.** Our sum of the starters'
  realized points must reproduce Yahoo's published team total to the cent — the
  same invariant that caught a dropped projection once already. A mismatch means
  the parse is wrong, and a wrong outcome is worse than no outcome: it would be
  used to "prove" things about the bot for the rest of the season.

Refusal is loud. A week that could not be scored sends a message saying so.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
import structlog

from fantasy_bot.calibration.ledger import Ledger, OutcomeRecord
from fantasy_bot.calibration.score import (
    score_decisions,
    score_overrides,
    score_probabilities,
    score_projections,
)
from fantasy_bot.config import Settings
from fantasy_bot.ingest.yahoo_fetch import (
    SessionExpiredError,
    TeamSnapshot,
    check_session,
    fetch_scoreboard,
    fetch_team,
    is_session_failure,
    unreachable_message,
)
from fantasy_bot.ingest.yahoo_html import ParsedMatchup, Scoreboard, TeamScore
from fantasy_bot.notify.telegram import Level, TelegramNotifier
from fantasy_bot.yahoo.session import SessionStore

log = structlog.get_logger(__name__)

# Yahoo publishes team totals to the cent and a correct read reproduces them
# exactly. Matching the ingest tolerance on purpose: a looser bound here is how
# a systematically wrong parse gets accepted one week at a time.
TOTAL_TOLERANCE = 0.02


@dataclass(frozen=True, slots=True)
class OutcomeResult:
    status: str  # ok | recorded_unreported | already_recorded | not_played |
    #              no_such_week | in_progress | week_incomplete | unreconciled |
    #              session_expired | unverified | disabled | error
    #
    # `recorded_unreported` is a SUCCESS for the ledger and a FAILURE for the
    # report: the week is scored and will never be scored again, but the user was
    # not told. It is deliberately not benign — see BENIGN_OUTCOME_STATUSES.
    #
    # Any status added here must also be classified in `outcomes_job`, which
    # treats an unrecognized one as a failure on purpose — see the allowlist
    # note in jobs/scheduler.py.
    detail: str = ""
    week: int | None = None
    notified: bool = False


def run_week_outcomes(
    settings: Settings, *, week: int, in_progress: bool = False
) -> OutcomeResult:
    """Read a completed week's results and record them against the predictions.

    `in_progress` marks the league's current week, whose games are still being
    played for most of the week; see `_why_not_scorable` for what it changes.
    """
    notifier = TelegramNotifier(settings)

    if not settings.bot_enabled:
        log.info("outcomes.skipped", reason="BOT_ENABLED=false")
        return OutcomeResult("disabled", "BOT_ENABLED is false", week=week)

    check = notifier.verify()
    if not check.delivered:
        log.error("outcomes.telegram_dead", detail=check.detail)
        return OutcomeResult("error", f"telegram unusable: {check.detail}", week=week)

    ledger = Ledger(settings.data_dir)
    if ledger.has_outcome(week):
        # Not an error and not worth a message. A re-run after a transient
        # failure lands here, and so does a redeploy mid-schedule.
        log.info("outcomes.already_recorded", week=week)
        return OutcomeResult("already_recorded", f"week {week} is already scored", week=week)

    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        notifier.send(
            "Yahoo session missing",
            f"Week {week} results could not be recorded — no session cookie is stored.\n\n"
            f"{settings.engine_public_url}/admin/session/form",
            Level.CRITICAL,
        )
        return OutcomeResult("session_expired", "no session stored", week=week, notified=True)

    alive, why = check_session(session, league_id=settings.yahoo_league_id)
    if not alive and not is_session_failure(why):
        notifier.send(
            f"Week {week} results not recorded — could not reach Yahoo",
            unreachable_message(
                why, "The next scheduled run will retry this week automatically."
            ),
            Level.WARNING,
        )
        return OutcomeResult("error", why, week=week, notified=True)
    if not alive:
        notifier.send(
            "Yahoo session expired",
            f"Week {week} results could not be recorded.\n\n{why}\n\n"
            f"{settings.engine_public_url}/admin/session/form",
            Level.CRITICAL,
        )
        return OutcomeResult("session_expired", why, week=week, notified=True)

    try:
        board = fetch_scoreboard(
            session=session, league_id=settings.yahoo_league_id, week=week
        )
        # No published PROJECTED total is supplied, on purpose, so the ingest
        # reconciliation is skipped rather than failed.
        #
        # A past week's roster page carries the current week's projections in
        # its ad block, so the only per-week projections available are the
        # scoreboard's — and nobody has ever seen a completed week's scoreboard.
        # Whether Yahoo freezes a played week's projected column or lets it
        # drift is unknown, and the evidence leans toward drift: for week 3 the
        # team page publishes (106.64, 100.49) while the scoreboard publishes
        # (103.65, 105.43) for the same two teams, and 100.49 matches neither
        # week's figure. Gating on that at a 0.02 tolerance would bet the whole
        # job on a guess, and losing the bet means refusing every week forever.
        #
        # Nothing is given up. This job reconciles REALIZED points against the
        # published final score below, which is strictly stronger evidence that
        # the read is right: it proves the numbers about to be written reproduce
        # Yahoo's own score to the cent. The projection check stays a hard gate
        # for the lineup jobs, where the projections are the decision input.
        snapshot = fetch_team(
            session=session,
            league_id=settings.yahoo_league_id,
            team_id=settings.yahoo_team_id,
            expected_team_name=settings.yahoo_team_name,
            week=week,
            published_totals=ParsedMatchup(),
        )
    except SessionExpiredError as exc:
        notifier.send("Yahoo session expired", str(exc), Level.CRITICAL)
        return OutcomeResult("session_expired", str(exc), week=week, notified=True)
    except httpx.HTTPError as exc:
        # A timeout is not a dead cookie and must not be reported as one. It
        # also must not pass silently: this module's whole contract is that a
        # week which could not be scored says so.
        notifier.send(
            f"Week {week} results not recorded — could not reach Yahoo",
            f"{type(exc).__name__}: {exc}\n\nThe session is probably fine. The "
            "next scheduled run will retry this week automatically.",
            Level.WARNING,
        )
        log.warning("outcomes.transport_error", week=week, error=str(exc))
        return OutcomeResult("error", str(exc), week=week, notified=True)

    refusal = _why_not_scorable(
        board, snapshot, week, settings.yahoo_team_id, in_progress=in_progress
    )
    if refusal is not None:
        if refusal.loud:
            notifier.send(
                f"Week {week} results not recorded",
                f"{refusal.detail}\n\nNothing was written to the calibration "
                "ledger. Every unscored week is retried on the next run, so this "
                "will be picked up once it resolves.",
                Level.WARNING,
            )
            log.warning(
                "outcomes.refused", week=week, reason=refusal.reason, detail=refusal.detail
            )
        else:
            log.info("outcomes.skipped", week=week, reason=refusal.reason)
        return OutcomeResult(
            refusal.reason, refusal.detail, week=week, notified=refusal.loud
        )

    matchup = board.for_team(settings.yahoo_team_id)
    assert matchup is not None  # established by _why_not_scorable
    mine = matchup.find(settings.yahoo_team_id)
    theirs = matchup.opponent_of(settings.yahoo_team_id)
    assert mine is not None and theirs is not None

    record = OutcomeRecord(
        week=week,
        # Every rostered player, not just starters: scoring a lineup decision
        # means pricing the players we said to bench.
        actual_points={
            player.yahoo_id: _realized(snapshot, player.yahoo_id, week)
            for player in snapshot.players
            if _realized(snapshot, player.yahoo_id, week) is not None
        },
        # Only players whose participation could actually be read. An entry left
        # out is scored as unknown; an entry guessed at would be scored as fact.
        actually_played={
            player.yahoo_id: snapshot.points[player.yahoo_id].played
            for player in snapshot.players
            if snapshot.points.get(player.yahoo_id) is not None
            and snapshot.points[player.yahoo_id].played is not None
        },
        my_actual_total=mine.actual,
        opponent_actual_total=theirs.actual,
    )

    # Verify the parser's evidence directly. A completed roster can honestly
    # have positive points for every participant and zero for every inactive
    # player; equality between participation and positive points proves nothing.
    if any(
        points.actual is not None and points.played is None for points in snapshot.points.values()
    ):
        detail = (
            "Counting-stat columns are missing or unreadable for a scored player. "
            "Participation cannot be safely recorded for availability calibration."
        )
        # The send result is deliberately NOT read here, unlike the scorecard
        # at the end of this function. The asymmetry is the point: every
        # refusal in this job returns a status the scheduler classifies as a
        # failure, so an undelivered message still surfaces through the
        # breadcrumb and the watchdog. The scorecard was uniquely exposed
        # because it returns `ok` on a week that can never be scored again,
        # so a dropped message there was the only path to a silent loss.
        # Reading it everywhere would add noise without adding an alarm.
        notifier.send(f"Week {week} results not recorded", detail, Level.CRITICAL)
        log.error("outcomes.participation_unreadable", week=week, players=len(record.actual_points))
        return OutcomeResult("unreadable_participation", detail, week=week, notified=True)
    # BOT_DRY_RUN is deliberately NOT consulted here, and it used to be.
    #
    # This append was gated on it, on the reasoning that AGENTS.md says to check
    # BOT_DRY_RUN and that this is "the only job in the repo that appends to a
    # file which cannot afterwards be corrected". The second half is simply not
    # true: `jobs/weekly.py:_record` appends predictions and decisions to this
    # same append-only ledger, in production, every single week, ungated. So the
    # engine recorded every belief it has ever held and refused to record a
    # single result — which leaves the ledger permanently unscoreable, the exact
    # condition Stream D exists to end.
    #
    # It was also a deadlock. Production runs BOT_DRY_RUN=true; `writes_allowed`
    # is `bot_enabled and not bot_dry_run`; and the project roadmap gates flipping
    # `writes_allowed` on Stream D having scored real weeks. Under the old gate,
    # scoring a week required clearing the flag that the scoring was supposed to
    # gate. The gate could never be satisfied.
    #
    # What BOT_DRY_RUN means here is settled by .env.example, which defines it as
    # "decide + notify, never write to Yahoo", and by the repository safety
    # constraint, which is about writing to Yahoo from a local machine. The
    # calibration ledger is neither Yahoo nor shared: it is a file under
    # `data_dir`, which in production is the Railway volume and on a laptop is a
    # laptop. A local run cannot reach the production ledger, so the pollution
    # the gate was guarding against has no path to happen.
    #
    # The risk that IS real — the same week appended twice, forever, with every
    # running total silently wrong — is unrelated to dry run and is already
    # handled properly by the `has_outcome` check at the top of this function.
    ledger.record_outcome(record)
    log.info(
        "outcomes.recorded",
        week=week,
        players=len(record.actual_points),
        played_known=len(record.actually_played),
        won=record.won,
    )

    # The send result is read rather than discarded. The week is now in an
    # append-only ledger that `has_outcome` will never let this job write again,
    # so if the message did not land there is no second attempt: nothing will
    # ever ask about this week, and a scored week nobody was told about looks
    # exactly like a week that was never scored.
    sent = notifier.send(*_scorecard(ledger, record, mine, theirs, snapshot, week))
    if not sent.delivered:
        log.error("outcomes.scorecard_not_delivered", week=week, detail=sent.detail)
        return OutcomeResult(
            "recorded_unreported",
            f"week {week} recorded but the scorecard did not send: {sent.detail}",
            week=week,
            notified=False,
        )
    return OutcomeResult("ok", f"week {week} recorded", week=week, notified=True)


def _realized(snapshot: TeamSnapshot, yahoo_id: str, week: int) -> float | None:
    """A player's realized points, or None if Yahoo never scored him.

    A player on a bye scored 0.0 — Yahoo shows a dash because there was no game,
    not because the result is pending, and a starter left in through his bye
    really did contribute nothing. Recording that as 0.0 is what lets the week
    reconcile; recording it as unknown would drop a starter out of the sum.
    """
    points = snapshot.points.get(yahoo_id)
    if points is None:
        return None
    if points.actual is not None:
        return points.actual
    return 0.0 if points.on_bye(week) else None


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why a week was not written, and whether that is worth waking someone for."""

    reason: str
    detail: str
    # False when nothing is wrong — the week simply has not been played, or does
    # not exist in this league's schedule. Alerting on those turns the weekly
    # message into noise, and a channel that cries wolf every Tuesday is one
    # nobody reads on the Tuesday that matters.
    loud: bool = True


def _why_not_scorable(
    board: Scoreboard,
    snapshot: TeamSnapshot,
    week: int,
    team_id: str,
    *,
    in_progress: bool = False,
) -> Refusal | None:
    """The reason this week must not be written, or None if it may be.

    Order matters, and it used to be wrong. `report.passed` was checked first,
    so asking for a week that does not exist reported a *data integrity*
    failure — "the roster did not pass its own consistency checks" — when the
    actual problem was that the caller asked for the wrong week and Yahoo
    quietly served a different one. Blaming the data for a bug in the caller is
    the same inversion this codebase already has a meta-lesson about.

    So the checks run from the outside in, each one establishing the premise the
    next one needs:

        1. does this week exist at all           (the scoreboard's own week)
        2. has it been played                    (any published total non-zero)
        3. are we on it                          (our matchup is present)
        4. is the page we read internally sound  (the verification report)
        5. is every game final                   (statuses, then per-player dashes)
        6. do our numbers reproduce Yahoo's      (the realized total)

    1 and 2 are quiet: nothing is broken, there is just nothing to score yet.
    Everything from 3 down is loud, because the week WAS played and we still
    could not record it.

    Except 5 for the CURRENT week (`in_progress`), which is quiet and reported
    as `in_progress`. From Thursday night to Monday night the current week has
    been partly played, so unfinished games are its normal state, not a failure.
    The Tuesday sweep never sees this (by 06:20 Tuesday the current week has
    rolled over and is unplayed), but the session catch-up reruns this job at
    any hour, and on 2026-10-16 a Friday rerun paged "Week 6 results not
    recorded" and failed the job for a week still being played. Quiet is safe
    here because it cannot outlive the week: once it stops being current, the
    same refusal is loud again.
    """
    # 1. Does the week exist? Yahoo answers `?matchup_week=N` for a week outside
    #    the schedule with the current week's board and no error, which is what
    #    happens asking for week 1 in a league whose season starts at week 2.
    if board.week != week:
        return Refusal(
            "no_such_week",
            f"Asked for week {week}; Yahoo returned week {board.week}. That week "
            "is not in this league's schedule.",
            loud=False,
        )

    # 2. Has it been played? Covers the current week before kickoff and every
    #    future week, both of which are normal states on a Tuesday morning.
    if not board.any_points_scored:
        return Refusal(
            "not_played",
            f"Every published total for week {week} is 0.00 — not played yet.",
            loud=False,
        )

    # 3. Are we in it? From here down something is genuinely wrong.
    matchup = board.for_team(team_id)
    if matchup is None:
        return Refusal(
            "unverified",
            f"Team {team_id} does not appear in any week {week} matchup on the "
            f"scoreboard ({len(board.matchups)} matchups found). The scoreboard "
            "parse or the team id is wrong.",
        )

    if snapshot.report.failures:
        return Refusal(
            "unverified",
            "The roster read from Yahoo did not pass its own consistency checks:\n"
            + "\n".join(f"• {failure}" for failure in snapshot.report.failures),
        )

    pending = snapshot.games_pending
    if pending:
        return Refusal(
            "in_progress" if in_progress else "week_incomplete",
            "These starters' games have not kicked off yet: "
            + ", ".join(p.name for p in pending)
            + ". Recording now would file a partial week as a final one.",
            loud=not in_progress,
        )

    unscored = snapshot.unscored_starters
    if unscored:
        return Refusal(
            "in_progress" if in_progress else "week_incomplete",
            "No realized points yet for: "
            + ", ".join(p.name for p in unscored)
            + ". Yahoo shows a dash until a game is scored.",
            loud=not in_progress,
        )

    mine = matchup.find(team_id)
    assert mine is not None
    computed = snapshot.actual_total
    assert computed is not None  # unscored_starters was empty
    if abs(computed - mine.actual) > TOTAL_TOLERANCE:
        return Refusal(
            "unreconciled",
            f"Our starters sum to {computed:.2f} but Yahoo published "
            f"{mine.actual:.2f} for week {week}. Suspect the parse before the "
            f"site — but check the lineup too: a starter left in through a bye, "
            f"or a roster that changed after the week ended, moves this number "
            f"without anything being wrong with the parser. Nothing was recorded.",
        )
    return None


def _scorecard(
    ledger: Ledger,
    record: OutcomeRecord,
    mine: TeamScore,
    theirs: TeamScore,
    snapshot: TeamSnapshot,
    week: int,
) -> tuple[str, str, Level]:
    """The week's result, then the running scoreboard on the bot itself.

    Two halves, deliberately, because they fail differently. The result half is
    built from this week's own numbers and cannot fail on anything the ledger
    holds. The calibration half reads every row ever written and is the part
    that can raise on a row shape some earlier version of this code produced.

    `record_outcome` has already run by the time this is called, which is not an
    ordering that can be swapped: the running calibration is supposed to INCLUDE
    the week just recorded, so building the report first would quietly change
    every number in it. The ordering stays; the risk is contained instead.
    """
    verdict = "TIE" if record.tied else ("WIN" if record.won else "LOSS")
    lines = [
        f"{verdict} — {mine.actual:.2f} to {theirs.actual:.2f} vs {theirs.team_name}.",
        f"Projected {mine.projected:.2f}; scored {mine.actual:.2f} "
        f"({mine.actual - mine.projected:+.2f}).",
        "",
    ]

    missed = [
        player.name
        for player in snapshot.players
        if record.actually_played.get(player.yahoo_id) is False
    ]
    started_and_missed = [
        player.name
        for player in snapshot.starters
        if record.actually_played.get(player.yahoo_id) is False
    ]
    on_bye = [p.name for p in snapshot.bye_starters]
    if on_bye:
        # Worth naming plainly. It is a pure unforced loss, it is invisible in
        # the score line, and it is the one mistake the Friday job exists to
        # prevent — so if it happened, that job did not run or was not followed.
        lines.append(
            "Started through a bye (scored zero): " + ", ".join(on_bye) + "."
        )
    if started_and_missed:
        lines.append(
            "Started and did not play: " + ", ".join(started_and_missed) + "."
        )
    elif missed:
        lines.append("Did not play (all benched): " + ", ".join(missed) + ".")

    lines += ["", "Running calibration:"]
    lines += _calibration_lines(ledger, week)

    return (f"Week {week} result — {verdict}", "\n".join(lines), Level.INFO)


def _calibration_lines(ledger: Ledger, week: int) -> list[str]:
    """The running scoreboard on the bot itself, or an honest line saying why not.

    Guarded because of what sits either side of it. `record_outcome` has already
    appended this week to an append-only file and `has_outcome` will refuse to
    write it again, so a raise here does not cost a report that can be retried —
    it costs that week's report permanently, and the week can never be re-scored.

    Every function called below reads rows written by every earlier version of
    this code. As of the first real scoring week none of them has ever run
    against anything but a synthetic fixture, so the failure this catches is not
    hypothetical: it is a key that one season's row shape has and another's does
    not. Degrading to a named failure keeps the result — the irreplaceable half
    — in the user's hands, and says plainly that a number is missing rather than
    printing a report that looks complete.
    """
    try:
        return _calibration(ledger)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error(
            "outcomes.calibration_failed",
            week=week,
            error=f"{type(exc).__name__}: {exc}",
            exc_info=True,
        )
        return [
            f"  UNAVAILABLE — {type(exc).__name__}: {exc}",
            "",
            "The week's result above is recorded and correct. The running "
            "calibration could not be computed from the ledger, which is a bug "
            "in the scoring code or a row it cannot read — not a problem with "
            "this week. The ledger is intact; the scorecard can be regenerated "
            "once it is fixed.",
        ]


def _calibration(ledger: Ledger) -> list[str]:
    predictions = ledger.read("predictions")
    outcomes = ledger.read("outcomes")
    decisions = ledger.read("decisions")

    projection = score_projections(predictions, outcomes)
    probability = score_probabilities(predictions, outcomes)
    decision = score_decisions(decisions, outcomes)
    overrides = score_overrides(predictions, outcomes)
    lines = [
        f"  Projections · {projection.summary()}",
        f"  Play prob   · {probability.summary()}",
        f"  Decisions   · {decision.summary()}",
    ]
    if overrides.n:
        # Only once there is something to say. A permanent "no scored routine
        # overrides yet" is a line the reader learns to skip, and this is the
        # line that has to be read on the week it turns bad.
        lines.append(f"  Routine     · {overrides.summary()}")
        # `comparable` is the gate, not `beats_prior` alone. Telling the user to
        # switch off the highest-value input in the system is the strongest
        # editorial this file makes, and on `beats_prior` alone it fired on a
        # single wrong call — or on an exact tie, which branded a routine that
        # moved nothing "WORSE than the prior" on the same line that reported
        # helped 0, hurt 0. A recommendation that is wrong the first few times it
        # fires is one that gets ignored the time it is right.
        if overrides.comparable and not overrides.beats_prior:
            lines += [
                "",
                "Claude's availability calls have been WORSE than the measured "
                "prior they replaced, by more than chance explains (sign test "
                f"p={overrides.sign_test_p:.2f}). Availability is this system's "
                "largest edge, so a routine losing to the prior is worth "
                "switching off rather than tuning.",
            ]

    if decision.changes_recommended and not decision.worth_running:
        # Stated plainly and early rather than buried. The point of this ledger
        # is to make "turn it off" a reachable conclusion.
        lines += [
            "",
            "The lineup changes this bot has recommended have LOST points on net. "
            "On the evidence so far, following them is worse than leaving the "
            "lineup alone.",
        ]

    return lines
