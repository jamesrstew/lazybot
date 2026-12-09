"""Suggested waiver pickups.

The mistake this job exists to avoid is ranking free agents by projection. The
top of Yahoo's available list is dominated by quarterbacks — Tyler Shough at
18.37, Bryce Young at 17.01 — and every one of them is worth exactly nothing to
a team already starting Josh Allen at 21.17. A player's value is the UPGRADE he
provides over whoever he would replace in the starting lineup, and then only if
that upgrade moves the season.

So each candidate is priced in three steps:

  1. What does he displace? The weakest current starter he is eligible to
     replace. If he does not beat anyone, he is worth zero regardless of his
     projection.
  2. What is that upgrade worth to THIS team, right now, and for how long? Run
     it through the season simulator, in TITLE odds — eight of ten teams here
     make the playoffs, so playoff odds saturate and the same upgrade was being
     undervalued three to five times over. Duration is part of the question,
     not a refinement: P(title) has a bracket term, and a defense streamed for
     one matchup does not move it.
  3. Is it worth the queue position? This league has NO BUDGET -- waivers are a
     weekly rolling priority list, so a claim costs your place in line rather
     than cash. decide/waiver_priority prices that, and the bar moves with the
     season phase: hold position early, spend it freely in the playoffs when it
     is about to be worth nothing.

Waivers and free agents are handled differently on purpose: a free agent can be
added immediately, while a waiver player needs a claim that processes on the
league's waiver day.

**Know what this job is bad at.** Replaying 2022-2025, of the available players
who went on to out-produce the weakest starter they would have replaced, this
ranking surfaces 6.4% -- 1.5% once quarterbacks are excluded. Precision is fine
(71% of what it surfaces pays off against an 8% base rate); recall is close to
zero, and lowering the threshold makes it worse rather than better, because a
breakout's value is by definition not yet in the projection being ranked. The
oracle is +6.41 points per game over the weakest starter, every week.

Two things follow. `role_changes`, supplied by the waiver-memo routine, is the
channel for the part the projection cannot see, and it is the highest-value
input this job takes. And the case for an opportunity feed is **weaker than this
docstring used to say, and not settled.** Ranking on carries and targets beat
ranking on TRAILING POINTS (R^2 0.198 -> 0.263), but this job ranks on a weekly
PROJECTION. `scripts/probe_usage_signal.py` finds trailing usage adds nothing,
on average error, to Rotowire's FINAL game-day projection -- which already holds
news this Tuesday scan does not have, so it is biased against usage, and
average error over every projected player is not recall on the wire, which is
the failure above. The honest re-test needs point-in-time projections, which
the projection archive now collects. Meanwhile every scan archives Sleeper's
projection beside Yahoo's, and the blend between them is refit every Tuesday
and applied only once it beats Yahoo out of sample (`projections/consensus.py`,
`jobs/calibrate.py`).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import structlog

from fantasy_bot.calibration.ledger import Ledger
from fantasy_bot.config import Settings
from fantasy_bot.db.models import require_utc
from fantasy_bot.decide.lineup import (
    SLOT_ELIGIBILITY,
    RosterPlayer,
    optimize_expected_points,
)
from fantasy_bot.decide.roster import (
    SINGLE_START_POSITIONS,
    RosterFinding,
    RosterPlayerView,
    Severity,
    audit_roster,
)
from fantasy_bot.decide.strategy import (
    FIRST_PLAYOFF_WEEK,
    LAST_PLAYOFF_WEEK,
    LAST_REGULAR_WEEK,
    Posture,
    describe_calendar,
    is_playoff_week,
    posture_for,
)
from fantasy_bot.decide.waiver_priority import (
    ClaimDecision,
    WaiverPosition,
    decide_add,
    decide_claim,
    describe_position,
)
from fantasy_bot.execute.executor import Action, ActionKind
from fantasy_bot.execute.proposals import (
    FOLLOW_UP_KEY,
    INSTRUCTION_KEY,
    Proposal,
    record_proposal,
    refused_moves,
    retire_lost_claim,
    vetoed_moves,
)
from fantasy_bot.execute.transactions import undroppable_ids
from fantasy_bot.execute.veto_token import kill_link
from fantasy_bot.ingest.league_settings import LeagueSettings, WaiverType
from fantasy_bot.ingest.yahoo_fetch import (
    SessionExpiredError,
    TeamSnapshot,
    check_session,
    fetch_available,
    fetch_league_settings,
    fetch_league_week,
    fetch_team,
    fetch_team_standing,
    is_session_failure,
    unreachable_message,
)
from fantasy_bot.ingest.yahoo_html import (
    BENCH_SLOTS,
    IR_SLOTS,
    AvailablePlayer,
    ParsedPlayer,
    PlayerPoints,
    TeamRecord,
    game_started,
    scheduled_kickoff,
)
from fantasy_bot.jobs.locks import (
    PACIFIC,
    next_add_deadline,
    next_waiver_run,
    waiver_cycle_start,
)
from fantasy_bot.jobs.weekly import (
    GAME_DAY_JOBS,
    GAME_DAY_SWEEP,
    SLOTS,
    activated_in_ir,
    is_locked,
    league_key,
    reserve_moves,
    stuck_in_ir,
)
from fantasy_bot.notify.telegram import Level, TelegramNotifier
from fantasy_bot.projections.availability import (
    LASTING_SHARE,
    Designation,
    parse_designation,
    play_probability,
    reconcile_volume_multiplier,
)
from fantasy_bot.projections.consensus import YahooRef, prepare_consensus
from fantasy_bot.routines_io.store import SubmissionStore
from fantasy_bot.sim.season import SeasonState, TeamStrength
from fantasy_bot.sim.title import marginal_title_value
from fantasy_bot.yahoo.session import SessionStore

log = structlog.get_logger(__name__)

# Below this the pickup is not worth a roster spot or the transaction.
MIN_UPGRADE_POINTS = 1.0

# How many to surface. More than this and the message stops being actionable.
MAX_SUGGESTIONS = 5

# Typical spread of a full lineup's weekly total, used by the season simulator.
LINEUP_SD = 24.0

# Positions you re-stream every week rather than hold. A defense picked up for a
# good matchup is a ONE WEEK upgrade, and valuing it as season-long is what
# produced a recommendation to bid half the season budget on a +1.67 point
# defense worth, correctly measured, -0.02pp.
STREAMING_POSITIONS = frozenset({"DEF", "DST", "K"})

# How much of a skill-position pickup's PROJECTED upgrade actually shows up as
# points, per week, for the rest of the season. Fitted by
# `scripts/probe_hold_weeks.py`: every player-week of nflverse 2022-2025 is
# re-projected with `projections/baseline.py` from the information available at
# the time, and his REALIZED weekly gain over this league's weakest-starter level
# across his team's next six games is regressed on his projected upgrade, with
# no intercept because that is how it is charged. A missed game adds nothing --
# his manager starts the man he replaced.
#
#     pooled leave-one-season-out, weekly gain     MAE     bias (pts/week)
#         raw upgrade, no discount                 3.475   +1.48
#         retired step function                    3.313   +0.44
#         this constant (0.631 * u)                3.164   +0.13
#     fitted on each three-season subset: 0.597 - 0.657
#
# It replaces two things. `SEASON_LONG_UPGRADE = 4.0` mapped an upgrade to two
# weeks, four weeks or the whole season, with a 13.3x valuation step at 4.0 that
# nothing in the data supported. And the first draft of this change priced a
# pickup by how OFTEN he beat a weekly bar -- mostly single-week noise, which
# `LINEUP_SD` already carries -- as if it were how much of his edge he KEEPS. A
# fresh-eyes review caught that; this constant is fitted on the quantity the
# valuation actually charges.
#
# Known residual, stated rather than fitted: the smallest upgrades retain less.
# +1 to +2 realizes about 0.32 of its projection against 0.55-0.70 above +2, so
# a flat constant overvalues a marginal pickup by roughly 0.45 points a week. A
# two-parameter curve was tried and did not beat the flat constant out of
# sample (MAE 3.167 against 3.169), and its slope changed sign with one season
# held out. D7: the flat number is what the evidence earns.
UPGRADE_RETENTION = 0.631

# How much of that retained edge is still there in Weeks 15-17, as a share of
# the near-term figure. Measured on a FIXED cohort -- decisions in Weeks 2-5,
# the only rows where both windows are observed -- against the same starter
# reference, NFL Week 18 excluded.
#
# WEAK, and labeled as such: pooled it is 0.736, but season by season it runs
# from 0.44 to 1.10, and against the position median instead of the starter it
# is 0.945. Every version is below 1.0, so reusing the regular-season figure for
# December would overstate the bracket; the pooled starter figure is used
# because the starter is the reference the engine prices against. Refit as the
# calibration ledger accumulates this league's own pickups.
BRACKET_RETENTION_RATIO = 0.736

# What the user reads as the currency in every claim decision and in the message.
# Kept next to the objective it names so the two cannot drift apart.
ODDS_UNIT = "title odds"
# The playoff-weeks currency. A bare literal in two places before, which is
# exactly what ODDS_UNIT was introduced to stop.
WEEK_ODDS_UNIT = "this week's win probability"

# The floor is simulated at higher precision than the candidates are, because it
# is the one number every candidate is compared against and it is computed ONCE
# per run. Measured seed-to-seed spread of the floor at this league's inputs, on
# a value of about 1.40pp -- when the floor was priced at face value; see the
# 2026-09-24 note at the end of this comment for the current numbers:
#
#     10k simulations   0.302pp spread    80 ms
#     50k               0.176pp          430 ms
#     200k              0.086pp         1710 ms
#
# At the default 10k the spread is a fifth of the quantity, so the bar's LEVEL
# would be substantially a simulation artifact — reproducible run to run,
# because the seed is fixed (D1), but arbitrary in level. 50k is the chosen
# trade: it is not the most precise option, it is the one whose cost the test
# suite can carry, since every test that calls `suggest_pickups` pays it.
#
# What this does NOT fix, and should not be read as fixing: a candidate sitting
# within a tenth of a point of its bar is decided by simulation noise whatever
# the precision. The +4.0 season-long case at waiver position one is 0.05pp from
# the bar. That is a knife-edge decision, and no achievable `n_sims` makes it
# not one.
#
# Candidates are simulated at the same precision, and for a sharper reason than
# the floor: a +4.0 season-long candidate's spread at the 10k default is
# sd 0.26pp, while two ADJACENT waiver positions' bars are only 0.48pp apart. So
# candidate noise was 55% of one waiver position's worth of bar, and the verdict
# margin's noise was 80% of it. Common random numbers do not rescue that — the
# floor (+1.0, permanent) and a candidate (+4.0, twelve weeks) are different
# quantities, so sharing the stream correlates them and still leaves ~0.39pp of
# residual on a margin of ~0.05pp. Measured over 60 seeds, the marquee +4.0
# candidate at waiver position one was claimed in 44 of them; at the production
# seed it was declined by 0.05pp, and a test asserted that decline as behavior.
# A fixed seed makes a verdict reproducible (D1) without making it correct.
#
# Affordable only because `marginal_title_value` now caches the baseline, which
# was half the work: about 11.5s for a 147-candidate scan before, against
# IN_PROGRESS_MINUTES = 30.
#
# What this does NOT buy, at any achievable n_sims: a candidate sitting within a
# tenth of a point of its bar is still decided by noise. No test may assert such
# a verdict, and the alert should not narrate one as the waiver-position model
# protecting a queue spot.
#
# **2026-09-24, and the numbers above are history.** Since the floor is priced
# like a candidate (the roadmap Stream H2, step 4) it is about 0.60pp at the live
# inputs, and adjacent queue positions' bars are about 0.20pp apart rather
# than 0.48pp -- so candidate noise is roughly twice as large relative to one
# position's worth of bar as the paragraph above says. Over 30 seeds at 50k the
# floor's sd is 0.027pp; the production seed gave the LOWEST of the 30 (0.598pp
# against a mean of 0.659pp, about 2.3 sd down), so at the live inputs every bar
# sits at the permissive end of its own spread.
#
# ONE constant, not two, because the floor and the candidates must be simulated
# identically: a +1.0 candidate prices at exactly the floor only when both run
# the same number of simulations on the same seed, and raising the floor's
# precision alone would silently break that. It was FLOOR_SIMULATIONS and
# CANDIDATE_SIMULATIONS, equal by coincidence of choice.
SIMULATIONS = 50_000


def reference_floor(
    *,
    state: SeasonState,
    current: TeamStrength,
    league_mean: float,
) -> float:
    """The bar's floor: what a MINIMUM-worthwhile pickup is worth, priced
    exactly as a candidate of that size is priced.

    `MIN_UPGRADE_POINTS` already declares the projected upgrade below which a
    pickup is not worth a roster spot, so no new constant is invented: the
    floor is `_held_title_value` of that many projected points, charged the
    same `UPGRADE_RETENTION` and `BRACKET_RETENTION_RATIO` as every held
    candidate. A +1.0 candidate therefore prices at EXACTLY the floor -- same
    function, same simulation count, same seed -- so at the back of the queue
    the bar is the minimum-worthwhile line and nothing else.

    **It used to price +1.0 at face value, permanently, with full bracket
    credit** -- 2.15x what a +1.0 candidate was worth once H2.1 started
    charging candidates measured retention (1.285pp against 0.598pp at the live
    2026-09-22 inputs; 0.45-0.47 at 12, 6 and 2 weeks remaining). The
    floor and the candidates were in different units again, which is the
    mistake deriving the floor was meant to make impossible. At the live
    inputs every claim bar fell to about 46% of its old level when this was
    corrected, from 5.10 / 3.83 / 1.29pp to 2.37 / 1.78 / 0.60pp at queue
    positions 1 / 4 / 10. The ratio depends on team strength -- 0.53-0.59 for
    a league-average team -- and the playoff-week bars did not move at all,
    because that branch prices its floor in single-week win probability.

    Known bias, inherited rather than introduced: the flat retention constant
    overvalues +1 to +2 pickups (they realize about 0.32 of their projection,
    not 0.631), so the bar at the back of the queue leans permissive on exactly
    that band. The floor and the candidates share the bias, so they stay
    comparable; the level is what the calibration ledger has to settle.

    It is a SEASON-LONG yardstick deliberately applied to candidates of every
    duration, so a one-week pickup has to be very large to clear it early. NOT
    "no size clears it": a fresh-eyes review measured a one-week DEF clearing
    it at Week 3 at +30 for a league-average team (+20 for a 98-point one), at
    Week 9 at +12 to +15, and at about +6 for a team near elimination, whose
    floor collapses. At this team's live strength a realistic stream does not
    clear it. Giving streaming its own single-week objective is the deferred D5
    question under Stream H, not a tuning artifact.
    """
    return _held_title_value(
        state=state,
        current=current,
        retained=UPGRADE_RETENTION * MIN_UPGRADE_POINTS,
        league_mean=league_mean,
        n_sims=SIMULATIONS,
    )


# How far before the hard deadline a proposal must be set to execute. The worker
# expires overdue rows BEFORE it claims due ones, so a row scheduled exactly on
# its deadline is expired rather than executed and the move is lost silently.
_EXECUTE_MARGIN = timedelta(minutes=15)


def retained_upgrade(position: str, upgrade_points: float) -> float | None:
    """The weekly points a pickup is priced at: his projected upgrade, times
    the share of a projection that historically shows up (`UPGRADE_RETENTION`).

    `None` for the streaming positions, and that is a different ANSWER rather
    than a missing one: a defense is added for one matchup and re-streamed next
    week by design, so it is priced as one week at face value with no bracket
    credit. That branch is the one part of the old step function the evidence
    never questioned, and it is what closed the Week 13-14 bug -- see
    `candidate_title_value`.
    """
    if position.upper() in STREAMING_POSITIONS:
        return None
    return UPGRADE_RETENTION * max(upgrade_points, 0.0)


def candidate_title_value(
    *,
    state: SeasonState,
    current: TeamStrength,
    upgrade: float,
    position: str,
    league_mean: float,
    n_sims: int = SIMULATIONS,
) -> tuple[float, float | None]:
    """What one candidate is worth, and the weekly points he was priced at.

    Extracted so the job and its tests cannot price a candidate differently.
    Three separate review findings on H1 were tests that re-derived a valuation
    inline and therefore passed against a broken call site; two of the three
    translated the hold length differently from the job. One function removes
    the whole class of mistake.

    Returns `(odds_gain, retained_points)`, with `retained_points` as
    `retained_upgrade` returns it -- `None` means "this week only".
    """
    retained = retained_upgrade(position, upgrade)

    if retained is None:
        # Streamed: one week, and no bracket credit at any point in the season.
        # `reaches_playoffs=False` is the half that bites at the end: at Week 14
        # `weeks_remaining == 1`, so duration alone said a one-week defense was
        # "held for everything that remains". That priced a +6.0 defense at
        # 8.04pp against a 1.11pp bar -- within 2% of a bell-cow held the rest of
        # the way -- and recommended it. Weeks 3-12 were unaffected, which is why
        # every test in the suite missed it.
        return marginal_title_value(
            state=state,
            current=current,
            improved=TeamStrength(current.mean + upgrade, current.sd),
            league_mean=league_mean,
            league_sd=LINEUP_SD,
            upgrade_weeks=None if state.weeks_remaining <= 1 else 1,
            reaches_playoffs=False,
            n_sims=n_sims,
        ), None

    return _held_title_value(
        state=state,
        current=current,
        retained=retained,
        league_mean=league_mean,
        n_sims=n_sims,
    ), retained


def _held_title_value(
    *,
    state: SeasonState,
    current: TeamStrength,
    retained: float,
    league_mean: float,
    n_sims: int,
) -> float:
    """A held pickup worth `retained` points a week, in title odds.

    The one place a held pickup is priced, shared by `candidate_title_value`
    and `reference_floor` so the bar and the candidates cannot be charged
    differently -- which is exactly what happened when H2.1 discounted the
    candidates and left the floor at face value.
    """
    # A plain mean shift, held from here on, and deliberately NOT a mixture: the
    # retention constant is measured in expected points, so the week-to-week
    # noise around it is already the simulator's `LINEUP_SD`. Adding a
    # presence-probability variance term on top is how the first draft of H2.1
    # counted the same noise twice.
    return marginal_title_value(
        state=state,
        current=current,
        improved=TeamStrength(current.mean + retained, current.sd),
        playoff_improved=TeamStrength(
            current.mean + retained * BRACKET_RETENTION_RATIO, current.sd
        ),
        league_mean=league_mean,
        league_sd=LINEUP_SD,
        upgrade_weeks=None,
        n_sims=n_sims,
    )


@dataclass(frozen=True, slots=True)
class WaiverSuggestion:
    player: AvailablePlayer
    # Who this pickup displaces IN THE LINEUP. A valuation quantity: it is what
    # `upgrade_points` is measured against, and it is a starter by construction.
    replaces_name: str
    replaces_id: str
    # Measured on LASTING points for a held pickup and on this week's effective
    # points for a one-week one (`lasting_points`, `effective_points`).
    upgrade_points: float
    odds_gain: float
    # The weekly points the valuation credited him with (`retained_upgrade`).
    # `None` means this week only: a streamed position, or a playoff week where
    # nothing after the whistle counts.
    retained_points: float | None
    # `decide_claim` for a waiver claim, `decide_add` for a free agent: its
    # `threshold` is the bar this move was actually held to, and its
    # `reasoning` becomes the proposal's rationale.
    claim: ClaimDecision
    # Who actually gets CUT to make room, chosen over the whole roster by
    # `choose_drop`. Deliberately separate from `replaces_*`: the player whose
    # points a pickup displaces and the player a roster can afford to lose are
    # different questions, and answering the second with the first cut starters
    # while the bench sat untouched.
    drop_id: str = ""
    drop_name: str = ""
    # Whether the wire holds the cut player's equal (`choose_drop`). False means
    # the drop has real value nothing here prices, so the move is advice only:
    # `submittable` never proposes it. Defaults to False -- fail closed -- so a
    # suggestion built without asking cannot become a proposal.
    drop_replaceable: bool = False
    # Why, and on what evidence (`DropChoice`). None only for suggestions built
    # outside `suggest_pickups`, which are therefore never proposable either.
    drop_detail: DropChoice | None = None
    # The starting slot this pickup fills because nobody on the roster can this
    # week (`lineup_holes`), or "" for an ordinary upgrade. A hole fill is priced
    # in THIS week's win probability, not title odds -- see `_hole_fills`.
    fills_hole: str = ""

    @property
    def is_claim(self) -> bool:
        """A waiver claim costs your queue position; a free agent add does not."""
        return self.player.on_waivers


def effective_points(projection: float, injury: str) -> float:
    """Projection discounted by the chance the player actually takes the field.

    This is what makes an injured starter show up as a HOLE rather than a filled
    slot. Without it the waiver scan reads an IR'd running back's full 16-point
    projection, concludes the position is covered, and recommends nothing —
    exactly when a replacement matters most.
    """
    designation = parse_designation(injury)
    if designation in (Designation.OUT, Designation.IR):
        return 0.0
    if designation is Designation.NONE:
        # No discount. Yahoo's projection already prices expected participation
        # for an undesignated player, so applying the 92.4% healthy base rate
        # here would double-count it and understate every upgrade.
        return projection
    return projection * play_probability(designation)


def lasting_points(projection: float, injury: str) -> float:
    """Projection discounted by how much of a player's level lasts past THIS
    week (`LASTING_SHARE`), for anything priced as held from here on.

    `effective_points` is right for one week and wrong for a season: it makes an
    Out starter a 0-point hole, and a held pickup then collects that hole every
    remaining week. Measured, an Out player keeps 0.655 of his level over his
    next six games and a Questionable one 0.902. IR stays a hole.
    """
    return projection * LASTING_SHARE[parse_designation(injury)]


def _no_read_on_level(snapshot: TeamSnapshot, player, week: int) -> bool:
    """Whether this week's projection says nothing about a player's level.

    A player on bye projects zero, and so does one whose projection did not
    parse. Neither zero is his level, and `lasting_points` scales THIS week's
    projection, so without this a starter on bye read as a permanent 0-point
    hole: any pickup at his position priced as a season-long upgrade of his
    whole projection, and `choose_drop` then offered the bye starter himself as
    the displaced cut. Josh Allen, Week 7.

    Both signals, not just the bye column, so one unparsed cell cannot reopen it.
    """
    if snapshot.points.get(player.yahoo_id, PlayerPoints()).on_bye(week):
        return True
    return snapshot.projections.get(player.yahoo_id, 0.0) <= 0


def _startable_this_week(snapshot: TeamSnapshot, player, week: int) -> bool:
    """Whether a rostered player can fill a starting slot this week.

    On POSITIVE evidence only: an IR slot, his own row's bye week, or an Out/IR
    designation. Deliberately NOT a zero or missing projection, which is what
    `_no_read_on_level` also treats as unreadable. The two uses point in
    opposite directions: for the drop guard and held pricing, "unreadable" must
    mean "do not act on it"; here, reading an unparsed bench cell as absence
    would invent a hole and buy a player -- with an irreversible drop -- for a
    slot that was covered. So an unreadable player still fills his slot, at
    zero, and no move is made on his account.
    """
    if player.slot.upper() in IR_SLOTS:
        return False
    if snapshot.points.get(player.yahoo_id, PlayerPoints()).on_bye(week):
        return False
    return parse_designation(player.injury) not in (Designation.OUT, Designation.IR)


@dataclass(frozen=True, slots=True)
class LineupHoles:
    """Starting slots nobody on the roster can legally fill this week."""

    slots: tuple[str, ...]
    # The best lineup the roster CAN field, holes scoring zero -- the baseline a
    # hole fill is measured against, rather than whatever Yahoo's slots hold.
    total: float


def lineup_holes(
    snapshot: TeamSnapshot, week: int, *, game_day: bool = False
) -> LineupHoles:
    """Solve this week's lineup exactly and report the slots it leaves empty.

    The optimizer already refuses to fill a slot illegally, so a hole is just a
    slot index missing from its answer. A bye with no bench cover, an Out
    starter nobody backs up -- the lineup job leaves the slot empty, correctly,
    and until this existed nothing anywhere tried to fill it.

    The same optimizer and slots as the lineup job, over effective points; who
    counts as startable is `_startable_this_week`, which asks for positive
    evidence of absence.
    """
    players = _lineup_rows(snapshot, week, game_day=game_day)
    unreadable = [
        p.name for p, row in zip(snapshot.players, players, strict=True)
        if row.startable and p.yahoo_id not in snapshot.projections
    ]
    if unreadable:
        log.warning("waiver.unreadable_projection", week=week, players=unreadable)
    fills = optimize_expected_points(SLOTS, players)
    by_id = {p.player_id: p.projection for p in players}
    filled = {f.index for f in fills}
    return LineupHoles(
        slots=tuple(slot for i, slot in enumerate(SLOTS) if i not in filled),
        total=sum(by_id[f.player_id] for f in fills),
    )


def _lineup_rows(
    snapshot: TeamSnapshot, week: int, *, game_day: bool = False
) -> list[RosterPlayer]:
    """The roster as the lineup optimizer sees it this week."""
    return [
        RosterPlayer(
            player_id=p.yahoo_id,
            name=p.name,
            position=(p.position or "").strip().upper(),
            projection=effective_points(
                snapshot.projections.get(p.yahoo_id, 0.0), p.injury
            ),
            startable=_startable_this_week(snapshot, p, week),
            # The lineup run's locks, or a backup who has already played
            # covers the hole here and the scan reports nothing to fill.
            locked=is_locked(snapshot, p.yahoo_id, game_day=game_day),
            current_slot=p.slot if p.is_starter else None,
        )
        for p in snapshot.players
    ]


def planned_lineup(
    snapshot: TeamSnapshot, week: int, *, game_day: bool = False
) -> TeamSnapshot:
    """The roster in the slots the next lineup run will put it in.

    Yahoo's page shows whatever slots last week ended with, and the waiver scans
    run before Thursday's lineup, so every Tuesday and Wednesday scan read a
    stale lineup as this week's. On 2026-10-28 that had Aaron Rodgers holding QB
    from Josh Allen's bye, with Allen on the bench: Jacoby Brissett priced as a
    +3.73 season-long upgrade at a position where he would never start, and the
    bot tried to cut a receiver for him. A move is judged against the lineup it
    would actually change.
    """
    fills = optimize_expected_points(SLOTS, _lineup_rows(snapshot, week, game_day=game_day))
    slot_of = {f.player_id: f.slot for f in fills}
    return replace(
        snapshot,
        players=[
            p if p.slot.upper() in IR_SLOTS
            else replace(p, slot=slot_of.get(p.yahoo_id, "BN"))
            for p in snapshot.players
        ],
    )


# Larger than any projection, so a player on bye always takes a slot when the
# lineup is solved for an ordinary week. He has no level this week to rank on.
_ALWAYS_STARTS = 1e4


def _ordinary_week_rows(snapshot: TeamSnapshot, week: int) -> list[RosterPlayer]:
    """The roster at its LASTING level, with this week's byes over.

    A held pickup is measured against the lineup of an ordinary week. This
    week's lineup is the wrong baseline when someone is on bye: the stopgap
    covering Christian McCaffrey's bye is not who a season-long pickup replaces
    once McCaffrey is back.

    So a player on bye is forced into the solve, because his zero is not his
    level. A bench player on bye gets forced in too, which raises the bar a
    pickup must clear. That is the safe direction for a move paid for with an
    irreversible drop. Anyone else with no read on his level is left out.

    Not at a single-start position, where forcing in a bench player moves the real
    starter to flex or out of the lineup. `_bye_clouds_position` stops held
    pricing at that position for the week instead.
    """
    def on_bye(p) -> bool:
        if not snapshot.points.get(p.yahoo_id, PlayerPoints()).on_bye(week):
            return False
        return (p.position or "").strip().upper() not in SINGLE_START_POSITIONS

    return [
        RosterPlayer(
            player_id=p.yahoo_id,
            name=p.name,
            position=(p.position or "").strip().upper(),
            projection=(
                _ALWAYS_STARTS if on_bye(p)
                else lasting_points(snapshot.projections.get(p.yahoo_id, 0.0), p.injury)
            ),
            startable=p.slot.upper() not in IR_SLOTS and (
                on_bye(p) or not _no_read_on_level(snapshot, p, week)
            ),
            locked=False,
            current_slot=None,
        )
        for p in snapshot.players
    ]


def _bye_clouds_position(snapshot: TeamSnapshot, position: str, week: int) -> bool:
    """Whether someone on bye makes this week useless for pricing a held pickup.

    At a position that starts one player, a player on bye may be the star or the
    backup, and his zero cannot say which. Josh Allen's bye had Aaron Rodgers
    starting, and any quarterback a little better than Rodgers looked like a
    season-long upgrade. So no held pickup is priced there until the bye is over,
    and an empty slot is left to `_hole_fills`, which prices one week.
    """
    return position in SINGLE_START_POSITIONS and any(
        (p.position or "").strip().upper() == position
        and p.slot.upper() not in IR_SLOTS
        and snapshot.points.get(p.yahoo_id, PlayerPoints()).on_bye(week)
        for p in snapshot.players
    )


def _lineup_change(
    rows: list[RosterPlayer], candidate: RosterPlayer
) -> tuple[float, RosterPlayer | None] | None:
    """What adding `candidate` does to the best lineup, solved both ways.

    Returns the gain in points and who leaves the lineup, or None when he would
    not start. A slot-by-slot comparison is not the same thing: it depends on
    which of two tied players the solver put at flex, and a pickup can improve a
    lineup through a chain of moves, such as an RB taking flex from a WR who
    takes a weak WR's slot.
    """
    def solved(players: list[RosterPlayer]) -> tuple[frozenset[str], float]:
        points = {p.player_id: p.projection for p in players}
        ids = frozenset(f.player_id for f in optimize_expected_points(SLOTS, players))
        return ids, sum(points[i] for i in ids)

    before, before_total = solved(rows)
    after, after_total = solved([*rows, candidate])
    if candidate.player_id not in after:
        return None
    gone = before - after
    by_id = {r.player_id: r for r in rows}
    return after_total - before_total, by_id[next(iter(gone))] if gone else None


def _absent_holder(
    snapshot: TeamSnapshot, position: str, week: int
) -> tuple[str, str] | None:
    """The rostered player an empty slot at `position` is empty for, if any."""
    absent = [
        p for p in snapshot.players
        if p.slot.upper() not in IR_SLOTS
        and (p.position or "").strip().upper() == position
        and not _startable_this_week(snapshot, p, week)
    ]
    if not absent:
        return None
    best = max(absent, key=lambda p: snapshot.projections.get(p.yahoo_id, 0.0))
    return best.yahoo_id, best.name


def _after_move(
    snapshot: TeamSnapshot, add: AvailablePlayer, drop_id: str
) -> TeamSnapshot:
    """The roster as it would stand after adding `add` and cutting `drop_id`.

    What a move leaves behind is the only honest test of what it does. Judged
    by the added player's position alone, a keeper RB who cut the displaced RB
    "covered" an empty RB slot while leaving it exactly as empty, and a fill
    that cut a bench player starting at flex this week opened a new hole while
    being credited for closing one.
    """
    kept = [p for p in snapshot.players if p.yahoo_id != drop_id]
    projections = {k: v for k, v in snapshot.projections.items() if k != drop_id}
    projections[add.yahoo_id] = add.projection
    return replace(
        snapshot,
        players=[
            *kept,
            ParsedPlayer(add.yahoo_id, add.name, "BN", add.team, add.position, add.injury),
        ],
        projections=projections,
        # Or on a game day his blank status reads as locked, and he fills nothing.
        # Not into an empty map: no statuses at all is a broken parser, and one
        # entry would make everyone else's blank status read as locked. And not a
        # finished game: on a Tuesday that is last week's, and he is not locked.
        game_statuses=(
            {
                **snapshot.game_statuses,
                add.yahoo_id: "" if game_started(add.game_status) else add.game_status,
            }
            if snapshot.game_statuses else snapshot.game_statuses
        ),
    )


def _closes(before: LineupHoles, after: LineupHoles) -> bool:
    """A move closes a hole only if it leaves strictly fewer, and more points."""
    return len(after.slots) < len(before.slots) and after.total > before.total


def _weakest_replaceable(
    candidate: AvailablePlayer,
    starters: list[tuple[str, str, str, float]],
) -> tuple[str, str, float] | None:
    """The weakest current starter this candidate is eligible to replace.

    `starters` is (player_id, name, slot, projection). Eligibility is by slot,
    not by position: a WR can take a flex spot but not a TE spot.
    """
    eligible = [
        (pid, name, projection)
        for pid, name, slot, projection in starters
        if candidate.position in SLOT_ELIGIBILITY.get(slot, frozenset())
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda s: s[2])


def _opponent_now(snapshot: TeamSnapshot, league_mean: float, week: int) -> float:
    """This week's opponent total, or the league mean when it cannot be told
    apart from ours -- see the playoff branch of `suggest_pickups` for why a
    self-matchup is the failure to avoid.

    Compared against `published_total`, because that is the sum
    `opponent_projection` identifies our total by, and what it falls back to
    with fewer than two published totals. The guard used to compare against the
    caller's own total -- effective points in the playoff branch, the best
    fieldable lineup for a hole fill -- and whenever an injury or a bye made
    those differ from Yahoo's raw slot sum, it missed the fallback and measured
    this team against itself.
    """
    opponent = snapshot.opponent_projection
    # Yahoo's scale, which is what the fallback returns -- not the blended sum.
    mine = snapshot.published_total
    if abs(opponent - mine) < 0.05:
        log.warning(
            "waiver.opponent_total_indistinguishable",
            week=week,
            mine=round(mine, 2),
            using_league_mean=round(league_mean, 2),
        )
        return league_mean
    return opponent


def single_week_win_probability(mine: float, opponent: float) -> float:
    """P(outscoring one opponent this week), normal approximation.

    Used in Weeks 15-17, where playoff odds are the wrong objective: there is no
    "rest of season" left for an upgrade to compound into, and AGENTS D5 says to
    maximise each week's P(win) independently. Both lineups carry LINEUP_SD, so
    the margin's spread is LINEUP_SD * sqrt(2).
    """
    from math import erf, sqrt

    spread = LINEUP_SD * sqrt(2.0)
    z = (mine - opponent) / spread
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


# How deep the wire must be at a position before a bench player there counts as
# replaceable: this many healthy, unrostered players projecting at least as well.
# Two, not one, because the best waiver player is the one most likely to be
# claimed by another team in the same Wednesday run. A guard parameter chosen
# for robustness, not a fitted constant -- there is no outcome to fit it to
# until the calibration ledger holds this league's own drops.
REPLACEMENT_DEPTH = 2


@dataclass(frozen=True, slots=True)
class DropChoice:
    """`choose_drop`'s answer, with the evidence -- stored on the proposal row
    so a proposed drop can be rebuilt (D1), and read by the alert so the reason
    the user sees is the reason the guard used."""

    yahoo_id: str
    name: str
    replaceable: bool
    reason: str
    projection: float | None
    replacement_level: float | None
    replacement_id: str | None


def choose_drop(
    snapshot: TeamSnapshot,
    *,
    add_position: str,
    protected: frozenset[str],
    wire: list[AvailablePlayer],
    adding_id: str,
    replaces_id: str,
    game_day: bool = False,
) -> DropChoice | None:
    """Who to actually cut to make room, and whether that cut may be PROPOSED.

    **`replaceable` is Gate 6's drop half** (the roadmap). A drop was never priced:
    the cut player's value -- bye cover, injury cover -- simply vanished from
    the comparison, although D5 says a drop must be valued against the season.
    The rule chosen is a guard rather than a price, because pricing it needs a
    bench-usage rate nothing here can measure. A cut is `replaceable` in
    exactly two cases:

    * **He is the starter this pickup displaces** (`replaces_id`). His loss is
      not unpriced: the upgrade the pickup was valued on is "the pickup MINUS
      him". This is also what keeps a defense or kicker stream -- the incoming
      one replacing the outgoing one -- proposable.
    * **He is on the bench and the wire holds his equal twice over**: at least
      `REPLACEMENT_DEPTH` healthy, unrostered players at his position, the
      pickup excluded, project at least as well. Losing him then costs about
      nothing. Twice over, not once, because the best waiver player is the one
      most likely to be claimed by someone else on Wednesday.

    Every other starter is NOT replaceable: nothing values his loss to the
    lineup, and the fresh-eyes review of this gate reproduced the guard walking
    past irreplaceable bench players onto one. A bench player projecting
    nothing this week -- a star on bye, or a row whose projection did not
    parse -- is NOT replaceable either: his one-week zero says nothing about
    his value, and `0.0 <= anything` passed the first draft of this guard, which
    would have proposed cutting Josh Allen in Week 7.

    The pool is available players, not only free agents, and deliberately:
    this league moves players to waivers at kickoff and the scan runs Tuesday,
    so the live wire is almost entirely waiver players (17 of 18 in the
    captured listing). It excludes anyone with an injury designation -- Yahoo
    does not discount projections for injury, so an IR player on the wire
    would set the level at his healthy number -- and anyone already on this
    roster, whom Yahoo occasionally echoes in the listing.

    The cheapest replaceable cut is preferred. When none is, the cheapest legal
    one is still returned, marked, with the reason -- the alert shows the move
    as advice, and `submittable` never proposes it.

    **This is not `_weakest_replaceable`, and conflating the two was a bug.**
    That function answers a VALUATION question — whose points does this pickup
    displace in the starting lineup — and it only ever looks at
    `snapshot.starters`, by SLOT eligibility. Using its answer as the drop
    target meant cutting one of the nine best players on the roster while the
    bench sat untouched, and because flex eligibility crosses positions, a WR
    pickup displacing the W/R/T could have dropped a running back.

    The drop target is a different question with a different answer: the least
    valuable player the roster can afford to lose. Bench before starters, then
    lowest projection.

    Two deliberate conservatisms, both because a drop is irreversible:

    * **Injury does not make a player droppable.** Ranking on
      `effective_points` would sort an injured star to the front, since that
      function discounts to zero for OUT and IR — so the bot would cut the
      best player it owns the week he gets hurt. Raw projection is used here
      even though effective points are right for the upgrade math.
    * **Players in IR slots are never dropped.** An IR slot does not consume an
      active roster spot, so cutting one frees nothing for the add, and
      STRATEGY.md holds that those slots are option value worth keeping full.

    **A blended projection may only ever make a cut harder to justify.** Once
    the projection consensus is live, the numbers here are Yahoo moved toward
    Sleeper. The guard judges the player being cut on the HIGHER of his blended
    and Yahoo numbers, and the wire on the LOWER of each replacement's. So
    "replaceable" can never be reached by a blend that Yahoo alone would have
    refused: the second source can make the guard stricter, never looser,
    because what it is wrong about here cannot be undone.

    Returns None when nothing can be dropped safely, and the caller must treat
    that as "this pickup is not available" rather than picking something.

    **An open roster spot is the first answer.** When the roster read found
    room (`TeamSnapshot.open_roster_spots`), the move is an add with no drop:
    cutting someone to fill a spot that is already empty throws a player away
    for nothing. Before IR moves were automatic this hardly arose; now every
    move to IR opens one. Unknown (None) is treated as full, which is the old
    behavior; the transaction guard re-counts from Yahoo's roster before an add
    with no drop is sent.
    """
    if snapshot.open_roster_spots:
        return DropChoice(
            "", "nobody (an open roster spot)", True,
            f"an open roster spot ({snapshot.open_roster_spots} free)",
            None, None, None,
        )
    yahoo_own = snapshot.yahoo_projections  # None when nothing was blended

    def keep_value(player_id: str) -> float | None:
        blended = snapshot.projections.get(player_id)
        own = yahoo_own.get(player_id) if yahoo_own is not None else None
        return blended if blended is None or own is None else max(blended, own)

    def level_value(player: AvailablePlayer) -> float:
        own = player.yahoo_projection
        return player.projection if own is None else min(player.projection, own)

    # The league's slots, not the starters': a slot left empty this week is
    # still required, and has no starter to name it.
    required = {slot for slot in SLOTS if "/" not in slot}
    add_position = add_position.strip().upper()

    def covers(player) -> str:
        return (player.position or "").strip().upper()

    candidates = [
        p
        for p in snapshot.players
        if p.slot.upper() not in IR_SLOTS
        and p.yahoo_id not in protected
        # Yahoo will not drop a player whose game has started.
        and not is_locked(snapshot, p.yahoo_id, game_day=game_day)
        # A player whose position did not parse cannot be shown safe to cut.
        and covers(p)
    ]

    # A backup at a position that starts one player, behind a healthy starter. He
    # scores nothing unless the starter misses a game, and the wire has a starter
    # for that week (STRATEGY.md: "never carry a backup at a single-start
    # position"). Raw projections ranked him as the most valuable bench player,
    # since quarterbacks project highest: on 2026-10-27 the bot cut a receiver for
    # a one-week kicker and kept Aaron Rodgers behind Josh Allen.
    #
    # "Clearly" behind him: the lineup benches whoever projects a point less this
    # week, and that must never make Josh Allen a backup. The cut is proposable
    # only if the wire is close to him (`judge`), for the same reason.
    healthy_starter_level = {
        covers(p): keep_value(p.yahoo_id) or 0.0
        for p in snapshot.starters
        if parse_designation(p.injury) is Designation.NONE
    }

    def idle_backup(player) -> bool:
        level = keep_value(player.yahoo_id) or 0.0
        return (
            not player.is_starter
            and covers(player) in SINGLE_START_POSITIONS
            and covers(player) in healthy_starter_level
            and parse_designation(player.injury) is Designation.NONE
            and level > 0
            and level <= healthy_starter_level[covers(player)] - IDLE_BACKUP_GAP[covers(player)]
        )

    idle = {p.yahoo_id for p in candidates if idle_backup(p)}

    legal: list[tuple[bool, float, str, str]] = []
    for player in candidates:
        after = [p for p in snapshot.players if p.yahoo_id != player.yahoo_id]
        empties = False
        for slot in required:
            before = sum(1 for p in snapshot.players if covers(p) == slot)
            remaining = sum(1 for p in after if covers(p) == slot)
            if slot == add_position:
                remaining += 1
            if before > 0 and remaining == 0:
                empties = True
                break
        if empties:
            continue
        legal.append(
            (
                player.is_starter,
                keep_value(player.yahoo_id) or 0.0,
                player.yahoo_id,
                player.name,
            )
        )

    if not legal:
        return None
    # Idle backups go first, then whoever a streaming pickup replaces: replacing
    # last week's defense is the design, but a kicker on bye is still better than
    # a quarterback who will not play. A bench player projecting nothing goes
    # last, because his zero says nothing, and `judged[0]` below is what the alert
    # names when nobody is replaceable. It must never read "cut Josh Allen" in his
    # bye week.
    legal.sort(
        key=lambda row: (row[0], row[2] not in idle, row[2] != replaces_id, row[1] <= 0, row[1])
    )

    rostered = {p.yahoo_id for p in snapshot.players}
    pool = [
        a
        for a in wire
        if a.yahoo_id != adding_id
        and a.yahoo_id not in rostered
        and parse_designation(a.injury) is Designation.NONE
        and level_value(a) > 0
    ]

    def replacement(position: str) -> AvailablePlayer | None:
        at = sorted(
            (a for a in pool if a.position.strip().upper() == position),
            key=lambda a: -level_value(a),
        )
        if len(at) < REPLACEMENT_DEPTH:
            return None
        # Carried at the value it is judged on, so the recorded level and the
        # message state the number the guard actually compared against.
        level = at[REPLACEMENT_DEPTH - 1]
        return replace(level, projection=level_value(level))

    positions = {p.yahoo_id: covers(p) for p in candidates}
    injuries = {p.yahoo_id: p.injury for p in candidates}
    raw = {pid: keep_value(pid) for _, _, pid, _ in legal}

    def judge(is_starter: bool, player_id: str, name: str) -> DropChoice:
        projection = raw[player_id]
        position = positions[player_id]
        if player_id == replaces_id and (
            parse_designation(injuries[player_id]) is Designation.IR
        ):
            # His loss is "priced" only at IR's lasting share, which is an
            # unmeasured 0.0 -- so cutting him would look free, and his return
            # is exactly what is being thrown away. Never on that basis.
            return DropChoice(
                player_id, name, False,
                "he is on IR, and what his return is worth is not priced",
                projection, None, None,
            )
        if player_id == replaces_id:
            return DropChoice(
                player_id, name, True, "the starter this pickup displaces",
                projection, None, None,
            )
        if is_starter:
            return DropChoice(
                player_id, name, False,
                "he starts, and nothing prices his loss to the lineup",
                projection, None, None,
            )
        if projection is None or projection <= 0:
            return DropChoice(
                player_id, name, False,
                "he projects nothing this week (a bye, or no projection), which "
                "says nothing about what he is worth",
                projection, None, None,
            )
        level = replacement(position)
        if level is None:
            return DropChoice(
                player_id, name, False,
                f"fewer than {REPLACEMENT_DEPTH} healthy {position}s are available "
                "to replace him",
                projection, None, None,
            )
        if player_id in idle and projection - level.projection <= BACKUP_WIRE_GAP:
            return DropChoice(
                player_id, name, True,
                f"he is a backup {position}, and the wire holds starters for the "
                f"week he is needed ({level.name}, {level.projection:.1f})",
                projection, level.projection, level.yahoo_id,
            )
        if projection <= level.projection:
            return DropChoice(
                player_id, name, True,
                f"the wire holds his equal ({level.name}, {level.projection:.1f})",
                projection, level.projection, level.yahoo_id,
            )
        return DropChoice(
            player_id, name, False,
            f"he out-projects the wire at {position} ({level.name}, "
            f"{level.projection:.1f}, is the #{REPLACEMENT_DEPTH} available)",
            projection, level.projection, level.yahoo_id,
        )

    judged = [judge(is_starter, pid, name) for is_starter, _, pid, name in legal]
    for choice in judged:
        if choice.replaceable:
            return choice
    return judged[0]


# How far behind the starter a player must project to count as his backup. This
# week's projection is the only read on level, so a real gap has to protect a star
# having a low week: Josh Allen at 16.0 behind a 19.5 is not a backup. Rodgers behind
# Allen on 2026-10-30 was 8.9. A second kicker or defense has no such star to protect.
# Chosen rather than fitted, and it can only keep a player off the front of the line.
IDLE_BACKUP_GAP = {"QB": 6.0, "TE": 3.0, "K": 0.5, "DEF": 0.5}

# How far above the wire a backup may project and still be the first cut. He plays
# only in his starter's absence, so this is about what one such week could cost. A
# guard against a wire with nothing on it, chosen rather than fitted.
BACKUP_WIRE_GAP = 6.0

# Yahoo above Sleeper by more than this is a number one source cannot vouch for.
# Measured 2026-11-01 on 264 healthy players in the Week 6-7 waiver scans: mean gap
# +0.16, sd 1.06, 5th-95th percentile -1.26 to +1.96, and one player beyond 4.0. It
# marks an outlier for a guard that can only hold a drop back. It says nothing
# about which source is right, and the sample cannot: both average about 4.4 points
# of error, including where they disagree.
SECOND_OPINION_GAP = 4.0


def unconfirmed(move: WaiverSuggestion, opinions: dict[str, float | None]) -> str:
    """Why a held pickup should not be paid for with a drop, or "" if it may.

    Thomas Fidone II cost the Week 5 starting TE on Yahoo's roughly 10.4, then
    projected 0.00 by kickoff. Sleeper never projected him. An average-error
    blend cannot see that, and the blend has weight zero anyway. A player Sleeper
    did not match at all is not evidence, so he is left alone, as is a one-week
    fill, whose hole is costing points now.
    """
    if move.fills_hole or not move.drop_id:
        return ""
    return second_source_doubt(move.player, opinions)


def second_source_doubt(player: AvailablePlayer, opinions: dict[str, float | None]) -> str:
    """What Sleeper says against Yahoo's number for him, or "" if nothing."""
    if player.yahoo_id not in opinions:
        return ""
    other = opinions[player.yahoo_id]
    own = player.yahoo_projection
    yahoo = player.projection if own is None else own
    if other is None or other <= 0:
        return f"Sleeper projects no role for {player.name}, against Yahoo's {yahoo:.1f}"
    if yahoo - other > SECOND_OPINION_GAP:
        return f"Yahoo has {player.name} at {yahoo:.1f} and Sleeper at {other:.1f}"
    return ""


def protected_ids(settings: Settings) -> frozenset[str]:
    """Players the bot may never drop unattended, as bare Yahoo ids.

    `PROTECTED_PLAYERS` has existed since the first commit and had no reader
    until the transaction path needed one; a safety rail nothing consults is
    indistinguishable from no safety rail. Accepts either a bare id or a full
    `{game_key}.p.{id}` player key, because both forms appear in this repo and
    a setting that silently ignores the wrong one is worse than one that errors.
    """
    return frozenset(
        str(p).rsplit(".p.", 1)[-1].strip()
        for p in settings.protected_players
        if str(p).strip()
    )


def submittable(
    suggestions: list[WaiverSuggestion], *, protected: frozenset[str]
) -> WaiverSuggestion | None:
    """The ONE move this run may submit, or None.

    One, not all of them, and the engine's own model is why: `decide_claim`
    prices every claim against the current waiver position and says plainly
    that claiming "drops you to last". The second claim in a week is therefore
    mispriced by construction — it was valued at a position already spent on the
    first. Submitting only the best one is the move the valuation actually
    supports; the rest stay in the message as advice for the user to act on with
    the information the engine does not have.

    It also matches the queue: `uq_action_one_open_per_kind` allows exactly one
    open proposal per (league, week, kind), so a second claim would supersede
    the first rather than join it.

    A suggestion naming a protected player is skipped rather than refused, and
    the scan moves to the next one — the protection is about that player, not
    about the week.
    """
    for suggestion in suggestions:
        if suggestion.drop_id in protected:
            log.info(
                "waiver.skipped_protected",
                player=suggestion.player.name,
                drop=suggestion.drop_name,
            )
            continue
        # Gate 6: a drop the wire cannot replace has value nothing here prices.
        # Shown to the user as advice; never queued for execution.
        if not suggestion.drop_replaceable:
            detail = suggestion.drop_detail
            log.info(
                "waiver.skipped_irreplaceable_drop",
                player=suggestion.player.name,
                drop=suggestion.drop_name,
                reason=detail.reason if detail else "no drop evidence",
                drop_projection=detail.projection if detail else None,
                replacement_level=detail.replacement_level if detail else None,
            )
            continue
        # Defence in depth, and UNREACHABLE today: `suggest_pickups` already
        # drops sub-bar claims before they become suggestions. Kept because this
        # function is what stands between a ranking and an irreversible move and
        # should not assume its caller filtered — but named as unreachable so
        # nobody mistakes it for the place the bar is enforced. The bar itself is
        # tested against `suggest_pickups`, where it actually applies.
        # Both kinds: `decide_add` gives a free agent a real verdict too, and this
        # is the last check before an irreversible drop.
        if not suggestion.claim.should_claim:  # pragma: no cover
            continue
        return suggestion
    return None


def to_action(
    suggestion: WaiverSuggestion, *, league_key: str, week: int
) -> Action:
    """Package one waiver move for whichever executor is in use.

    Mirrors `decide/weekly.py:to_action`, including the hashing, and the reason
    is the same: D3 keys a Yahoo write on (league, week, kind, decision) so a
    retry, a double-fire or a redeploy mid-job cannot submit it twice. blake2b
    rather than `hash()`, which CPython salts per process — a redeploy is
    precisely when that seed changes.

    `kind` carries the mode but does NOT enter the fingerprint, and that is
    deliberate. Yahoo decides claim-versus-immediate from the player's status
    rather than from anything we send, so the same two players are the same
    decision either way; `kind` is already the third column of both uniqueness
    indexes, so it partitions without being hashed.

    The payload carries bare Yahoo ids. Full `{game_key}.p.{id}` keys are minted
    at execute time from the game key in the idempotency key, so a decision can
    never address the wrong season.
    """
    player = suggestion.player
    # ONE kind for both modes, and this is a correctness requirement rather than
    # a simplification.
    #
    # Both uniqueness indexes are scoped by `kind`, so emitting the predicted
    # mode meant a player whose waiver status flipped mid-week produced TWO
    # independent open rows for the same two players — neither able to see the
    # other, both eligible to fire. If the first executed as a queued claim the
    # add player is correctly still absent from the roster, so the second row's
    # drop guard passes and a second transaction is submitted.
    #
    # Predicting the mode here was never necessary and is the same mistake the
    # alert used to make: Yahoo decides claim-versus-immediate from the player's
    # status at write time, and `TransactionExecutor._confirm` observes which
    # actually happened. The decision is "swap these two players"; the mode is
    # an outcome, not part of the decision's identity. The user still sees "Claim"
    # or "Add" in the summary, which is where he reads it.
    kind = ActionKind.ADD_DROP
    payload = {
        "add_id": player.yahoo_id,
        "add_name": player.name,
        "drop_id": suggestion.drop_id,
        "drop_name": suggestion.drop_name,
        "position": player.position,
    }
    digest = f"{player.yahoo_id}->{suggestion.drop_id}@{week}"
    fingerprint = hashlib.blake2b(digest.encode(), digest_size=8).hexdigest()

    verb = "Claim" if suggestion.is_claim else "Add"
    summary = (
        f"{verb} {player.name} ({player.position}, {player.team}), "
        + (f"drop {suggestion.drop_name}" if suggestion.drop_id
           else "into an open roster spot, dropping nobody")
    )
    return Action(
        kind=kind,
        week=week,
        summary=summary,
        payload=payload,
        idempotency_key=f"{league_key}|{week}|{fingerprint}",
        rationale=suggestion.claim.reasoning,
    )


def suggest_pickups(
    *,
    snapshot: TeamSnapshot,
    available: list[AvailablePlayer],
    state: SeasonState,
    league_mean: float,
    position: WaiverPosition,
    posture: Posture,
    week: int,
    role_changes: dict[str, float] | None = None,
    protected: frozenset[str] = frozenset(),
    free_agents_only: bool = False,
    game_day: bool = False,
    opinions: dict[str, float | None] | None = None,
    skip_adds: frozenset[str] = frozenset(),
) -> list[WaiverSuggestion]:
    """Rank available players by what they are worth to THIS roster.

    `free_agents_only` is the Wednesday pass: nobody on waivers is a CANDIDATE,
    though everyone available still counts as a replacement for the player cut
    (`wire=available` in `choose_drop`, Gate 6). A claim queued on Wednesday
    would sit at Yahoo for a week beside whatever next Tuesday's scan proposes.

    Two objectives, because the season has two regimes. Through Week 14 a pickup
    is an investment and is priced in TITLE odds. In Weeks 15-17 there is no
    later, so it is priced in this week's win probability — an earlier version
    used season odds throughout, which returned exactly 0.00pp for every
    candidate in all three playoff rounds and so recommended nothing in the only
    weeks that decide the title.

    **Title odds, not playoff odds, and the difference is not cosmetic.** Eight
    of ten teams in this league qualify, so playoff odds saturate: measured
    against the live 2026-09-22 inputs this team sat at 97.8%, and pricing an
    upgrade in a number with nowhere left to go undervalued every season-long
    pickup by three to five times. STRATEGY.md has said the objective is title
    odds since it was written; `sim/title.py` computed it and had no caller.

    Duration is what makes the swap safe. `marginal_title_value` takes the same
    `upgrade_weeks` as the playoff version, because P(title) has a bracket term
    and a one-week streaming defense does not move it. Without that, the same
    measurement showed a one-week hold priced at **40-135x** its playoff value —
    the
    move this job produces most often, overvalued hardest.
    """
    role_changes = role_changes or {}
    opinions = opinions or {}
    # Yahoo's published totals describe the page, so the opponent is read off the
    # page. Summed over the planned slots, "the total that is not ours" can be ours.
    opponent_now = _opponent_now(snapshot, league_mean, week)
    snapshot = planned_lineup(snapshot, week, game_day=game_day)
    holes_now = lineup_holes(snapshot, week, game_day=game_day)
    rostered = {p.yahoo_id for p in snapshot.players}
    players_by_id = {p.yahoo_id: p for p in snapshot.players}
    # Starters are valued at EFFECTIVE points. A slot nobody can fill this week
    # holds nobody, which is what exposes the hole to the rest of this function.
    starters = [
        (
            p.yahoo_id,
            p.name,
            p.slot,
            effective_points(snapshot.projections.get(p.yahoo_id, 0.0), p.injury),
        )
        for p in snapshot.starters
    ]
    current_total = sum(projection for _, _, _, projection in starters)
    current = TeamStrength(current_total, LINEUP_SD)
    # The two lineups a pickup is measured against. `current_total` deliberately
    # stays on effective points -- see the roadmap, Gate 6, for why that half was
    # left alone. A one-week hole in the held lineup is `_hole_fills`'s to price.
    this_week_rows = _lineup_rows(snapshot, week, game_day=game_day)
    ordinary_rows = _ordinary_week_rows(snapshot, week)
    ordinary_starters = [
        (f.player_id, r.name, f.slot, r.projection)
        for f in optimize_expected_points(SLOTS, ordinary_rows)
        for r in ordinary_rows
        if r.player_id == f.player_id and r.projection < _ALWAYS_STARTS
    ]

    # The bar's floor, in the SAME currency the candidates below are priced in.
    # The two branches use different objectives, so they need different floors;
    # sharing one hardcoded number across both was a latent version of exactly
    # the units bug this change exists to remove. Both read "what a
    # minimum-worthwhile pickup is worth", which is the only definition that
    # survives the objective changing again.
    if is_playoff_week(week):
        unit = WEEK_ODDS_UNIT
        # NOT `opponent_projection or league_mean`, which is what the candidate
        # path beside this one does and which is a dead guard: the property
        # returns a float and falls back to OUR OWN total, never to None, so the
        # `or` fires only if our starters sum to exactly zero. When the two
        # published totals cannot be told apart we would then be measuring
        # ourselves against ourselves — pinned at the 50/50 point, the maximum-
        # sensitivity failure this file documents at length for `league_mean`.
        # Substitute the league instead, and say so in the log.
        # Measured at the live inputs: a +1.0 point pickup is worth 1.114pp of
        # win probability, so this branch's bar moves from 0.150pp to 0.334pp
        # once the PLAYOFFS posture's 0.3x is applied. Stricter, and stated
        # rather than absorbed — but it still admits anything worth about a
        # third of a point, which is what "claim anyone who helps at all" in
        # the playoff posture is asking for.
        floor = single_week_win_probability(
            current_total + MIN_UPGRADE_POINTS, opponent_now
        ) - single_week_win_probability(current_total, opponent_now)
    else:
        unit = ODDS_UNIT
        floor = reference_floor(
            state=state, current=current, league_mean=league_mean
        )

    suggestions: list[WaiverSuggestion] = []
    doubted: set[str] = set()
    for candidate in available:
        # Yahoo occasionally lists a player we already hold; never suggest one.
        if candidate.yahoo_id in rostered or candidate.projection <= 0:
            continue
        if free_agents_only and candidate.on_waivers:
            continue
        if candidate.yahoo_id in skip_adds:
            continue

        # A pickup priced as HELD is measured on lasting points, both sides; a
        # one-week one (a streamed position, or any playoff week) on this
        # week's effective points. Mixing them is the bug Gate 6 names: this
        # week's injury discount on the starter, held for the whole season.
        held = (
            not is_playoff_week(week)
            and candidate.position.upper() not in STREAMING_POSITIONS
        )
        if held and _bye_clouds_position(snapshot, candidate.position.strip().upper(), week):
            continue
        # A role change reported by the waiver memo, already shrunk toward 1.0
        # at the confidence the routine claimed. This is the only channel that
        # can see a promotion the projection has not caught up with, which is
        # 94% of the value on this wire; without it the engine ranks the
        # inheriting back on the snaps he took behind the starter.
        role_multiplier = role_changes.get(candidate.yahoo_id, 1.0)
        # Discount the candidate for his own injury too — a questionable free
        # agent is not worth his headline projection.
        candidate_points = (lasting_points if held else effective_points)(
            candidate.projection * role_multiplier, candidate.injury
        )
        change = _lineup_change(
            ordinary_rows if held else this_week_rows,
            RosterPlayer(
                player_id=candidate.yahoo_id,
                name=candidate.name,
                position=candidate.position.strip().upper(),
                projection=candidate_points,
            ),
        )
        if change is None:
            continue
        upgrade, leaving = change
        if leaving is not None:
            replaced_id, replaced_name = leaving.player_id, leaving.name
        elif held:
            # Nobody leaves because a slot is empty, and an empty slot is a
            # one-week fact. Held pricing compares him to the weakest starter he
            # could replace, and `_hole_fills` prices the hole as what it is.
            weakest = _weakest_replaceable(candidate, ordinary_starters)
            if weakest is None:
                continue
            replaced_id, replaced_name, replaced_projection = weakest
            upgrade = candidate_points - replaced_projection
        else:
            # An empty slot this week. A streamed position may cut last week's
            # holder, which is the design; the checks below keep a skill player
            # this pickup only covers for.
            absent = _absent_holder(snapshot, candidate.position.strip().upper(), week)
            replaced_id, replaced_name = absent or ("", "(empty slot)")

        # Who `choose_drop` may treat as the displaced -- and therefore
        # cuttable -- starter. Not a skill player this pickup only covers for
        # this week: priced one week at a time, his absence is the whole upgrade
        # and his return is priced at nothing. In the playoff weeks that cut an
        # Out star for a Week 15 fill and played the semifinal without him. A
        # streamed position keeps it: replacing last week's defense is the design.
        cut_for = replaced_id
        if not held and candidate.position.upper() not in STREAMING_POSITIONS:
            displaced = players_by_id.get(replaced_id)
            if displaced is not None and not _startable_this_week(
                snapshot, displaced, week
            ):
                cut_for = ""
        # Nor a skill starter carrying ANY designation, held pricing or not. His
        # loss is "priced" at a discounted level -- 0.902 for Questionable, an
        # effect whose own interval includes 1.0, or 0.655 for Out, a six-game
        # share applied to the whole season -- read off last week's status on a
        # Tuesday. That discount may rank and price a move; it may not be the
        # reason a starter is cut. Live from 2026-10-14, when designations were
        # first parsed at all: on the real Week 7 page it proposed cutting a
        # Questionable Jadarian Price for Kenny Gainwell on a +0.70 edge the
        # discount turned into +1.65. Without `cut_for`, `choose_drop` treats
        # him as the starter he is, whom nothing may cut; the move stays advice.
        if candidate.position.upper() not in STREAMING_POSITIONS:
            displaced = players_by_id.get(replaced_id)
            if displaced is not None and (
                parse_designation(displaced.injury) is not Designation.NONE
            ):
                cut_for = ""

        if upgrade < MIN_UPGRADE_POINTS:
            continue

        # The displaced starter is cuttable because his loss is priced in the
        # upgrade -- but under a live projection consensus that upgrade is made
        # of blended numbers, validated only on AVERAGE error, and a wrong match
        # or a stale feed is a per-player failure the average cannot see. So the
        # cut must also survive the conservative reading: the pickup at the
        # lower of his blended and Yahoo numbers, the starter at the higher.
        # Otherwise the blend alone would justify an irreversible cut. Blended
        # numbers still rank the move and price it; this only decides whether
        # the starter may be the one dropped. At weight 0 both readings are
        # Yahoo's and nothing changes.
        if cut_for:
            displaced = players_by_id.get(cut_for)
            yahoo_own = snapshot.yahoo_projections or {}
            blended_starter = snapshot.projections.get(cut_for, 0.0)
            starter_high = max(blended_starter, yahoo_own.get(cut_for, blended_starter))
            candidate_low = min(
                candidate.projection,
                candidate.projection
                if candidate.yahoo_projection is None
                else candidate.yahoo_projection,
            )
            price = lasting_points if held else effective_points
            injury = displaced.injury if displaced is not None else ""
            sure_upgrade = price(candidate_low * role_multiplier, candidate.injury) - price(
                starter_high, injury
            )
            if sure_upgrade < MIN_UPGRADE_POINTS:
                log.info(
                    "waiver.displaced_cut_needs_the_blend",
                    player=candidate.name, starter=replaced_name,
                    upgrade=round(upgrade, 2), sure_upgrade=round(sure_upgrade, 2),
                )
                cut_for = ""

        if is_playoff_week(week):
            # Win now. Bench depth, queue position and future weeks are worth
            # exactly zero after the final whistle, so the only question is
            # whether this player raises the probability of winning THIS game.
            retained_points = None
            # The same opponent the floor used. `opponent_projection or
            # league_mean` was the dead guard described above, left here after
            # the floor was fixed: every gain measured against our own total
            # while the bar was measured against the league.
            opponent = opponent_now
            odds_gain = single_week_win_probability(
                current_total + upgrade, opponent
            ) - single_week_win_probability(current_total, opponent)
        else:
            odds_gain, retained_points = candidate_title_value(
                state=state,
                current=current,
                upgrade=upgrade,
                position=candidate.position,
                league_mean=league_mean,
            )
        # A claim spends the queue position and is held to the queue-dependent
        # bar. A free agent spends none, so it is held to the floor alone --
        # never to more than a claim at any queue position. It was an un-fitted
        # QUARTER of the claim bar until 2026-09-24, which still moved with the
        # queue: the same free agent skipped at position one was ADD NOW at ten.
        if candidate.on_waivers:
            claim = decide_claim(
                player_id=candidate.yahoo_id,
                player_name=candidate.name,
                odds_gain=odds_gain,
                position=position,
                weeks_remaining=state.weeks_remaining,
                floor=floor,
                unit=unit,
                bar_multiplier=posture.waiver_bar_multiplier,
            )
        else:
            claim = decide_add(
                player_id=candidate.yahoo_id,
                player_name=candidate.name,
                odds_gain=odds_gain,
                floor=floor,
                unit=unit,
                bar_multiplier=posture.waiver_bar_multiplier,
            )
        if not claim.should_claim:
            continue

        # Who to CUT, which is not who this pickup displaces in the lineup.
        # Chosen over the whole roster, and a candidate with no safe drop is
        # not a candidate at all -- the move cannot be made without one.
        drop = choose_drop(
            snapshot, add_position=candidate.position, protected=protected,
            wire=available, adding_id=candidate.yahoo_id, replaces_id=cut_for,
            game_day=game_day,
        )
        if drop is None:
            log.info(
                "waiver.no_safe_drop",
                player=candidate.name,
                position=candidate.position,
            )
            continue

        # Whatever the reasoning above, a move may not open a hole this week.
        if drop.replaceable and drop.yahoo_id:
            leaves = lineup_holes(
                _after_move(snapshot, candidate, drop.yahoo_id), week, game_day=game_day
            )
            if len(leaves.slots) > len(holes_now.slots):
                drop = replace(
                    drop, replaceable=False,
                    reason=f"cutting him leaves {', '.join(leaves.slots)} empty this week",
                )

        suggestion = WaiverSuggestion(
            player=candidate,
            replaces_name=replaced_name,
            replaces_id=replaced_id,
            upgrade_points=upgrade,
            odds_gain=odds_gain,
            retained_points=retained_points,
            claim=claim,
            drop_id=drop.yahoo_id,
            drop_name=drop.name,
            drop_replaceable=drop.replaceable,
            drop_detail=drop,
        )
        # A second source has to agree before a held pickup may cost a drop. Here,
        # before coverage is worked out below: a keeper who cannot be proposed must
        # not count as covering a hole, or the fill behind him never gets offered.
        if held and suggestion.drop_replaceable and (doubt := unconfirmed(suggestion, opinions)):
            suggestion = replace(
                suggestion, drop_replaceable=False, drop_detail=replace(drop, reason=doubt)
            )
            doubted.add(candidate.yahoo_id)
        suggestions.append(suggestion)

    # By SURPLUS over each move's own bar, not by raw gain. A claim spends the
    # queue position and a free agent spends nothing, so ranking on raw gain
    # would submit a claim at position one worth 0.05pp more than a free agent
    # for the same slot -- burning the most valuable position in the league for
    # nothing. For suggestions of one kind the bar is shared, so this is the
    # same order as before.
    suggestions.sort(key=lambda s: -(s.odds_gain - s.claim.threshold))

    # Empty starting slots, in their own currency. Not in the playoff weeks,
    # where every candidate above is already priced as one week against this
    # week's effective starters -- a hole there is just a large upgrade.
    #
    # After the ordinary suggestions, not before, and deferring to them: a
    # player who is a real upgrade from here on AND can fill this week's hole is
    # the keeper he is priced as above, and he fills the hole too. Pricing him as
    # a one-week fill instead would discard his season value, and submitting a
    # lesser one-week fill ahead of him would spend the run's one move on the
    # worse of the two.
    fills: list[WaiverSuggestion] = []
    covering: list[WaiverSuggestion] = []
    rest = suggestions
    if not is_playoff_week(week):
        holes = holes_now
        # Coverage is read off the roster the move leaves, never off the added
        # player's position: a keeper who cuts the displaced starter at the
        # hole's own position adds one and removes one, and the slot is as
        # empty as before.
        still_open = Counter(holes.slots)
        for s in suggestions:
            if not holes.slots or not s.drop_replaceable or s.drop_id in protected:
                continue
            after = lineup_holes(
                _after_move(snapshot, s.player, s.drop_id), week, game_day=game_day
            )
            if _closes(holes, after):
                covering.append(s)
                still_open -= Counter(holes.slots) - Counter(after.slots)
        open_slots = tuple(still_open.elements())
        rest = [s for s in suggestions if s not in covering]
        fills = _hole_fills(
            snapshot=snapshot, available=available, week=week, holes=holes,
            # A doubted keeper stays available as a one-week fill, as a last resort.
            # The guard is about paying a drop for his season, and an empty slot
            # costs points this week.
            slots=open_slots,
            exclude=({s.player.yahoo_id for s in suggestions} - doubted) | skip_adds,
            opponent=opponent_now, position=position, posture=posture,
            protected=protected, free_agents_only=free_agents_only, game_day=game_day,
            opinions=opinions,
        )
        fills.sort(key=lambda s: -(s.odds_gain - s.claim.threshold))
        filling = {s.player.yahoo_id for s in fills}
        rest = [s for s in rest if s.player.yahoo_id not in filling]

    # Moves that fill a hole first -- an empty starting slot is certain points
    # lost this week, an upgrade is a margin -- and hole fills are never ranked
    # against the rest by surplus: they are in a different currency, so the
    # comparison would be meaningless.
    ranked = covering + fills + rest
    log.info(
        "waivers.ranked",
        considered=len(available),
        suggested=len(ranked),
        hole_fills=len(fills),
    )
    return ranked[:MAX_SUGGESTIONS]


def _hole_fills(
    *,
    snapshot: TeamSnapshot,
    available: list[AvailablePlayer],
    week: int,
    holes: LineupHoles,
    slots: tuple[str, ...],
    exclude: set[str],
    opponent: float,
    position: WaiverPosition,
    posture: Posture,
    protected: frozenset[str],
    free_agents_only: bool = False,
    game_day: bool = False,
    opinions: dict[str, float | None] | None = None,
) -> list[WaiverSuggestion]:
    """The best pickup for each starting slot the roster cannot fill this week.

    **Priced in this week's win probability, not title odds, and that is D5
    rather than an exception to the season objective.** Filling a bye is a
    decision whose consequences end at the final whistle, so maximizing this
    week's P(win) is the right objective for it. The two parts of the move that
    DO outlive the week are each guarded rather than priced: the drop must be a
    bench player the wire holds twice over (`choose_drop` with no displaced
    starter), and a claim still has to clear the queue-dependent bar, which is
    what charges it for the position it spends. This is the same currency, bar
    and floor the playoff-week branch already uses.

    Priced as the season-long move it is not, a bye fill could never clear the
    title-odds floor before about Week 11 -- the deferred D5 question from
    Stream H, which is why Week 7 would otherwise have started nobody at QB.

    The drop never names the player whose absence made the hole: he is on bye,
    not gone. The one exception is a streaming position, where cutting last
    week's defense for this week's is the design (`retained_upgrade`).

    **The claim bar is in one-week units too, and for THIS league that is
    right**, though a fresh-eyes review argued otherwise: the setting is
    "Weekly rolling list based on standings" (`priority_resets_weekly`), so
    spending the top position costs this week's position and nothing after,
    and the scan makes one move a week regardless. `claim_threshold`'s option
    value still assumes a continual list, so if anything it over-charges.
    Under a continual list this would have to be revisited.
    """
    if not slots:
        return []
    rostered = {p.yahoo_id for p in snapshot.players}
    floor = single_week_win_probability(
        holes.total + MIN_UPGRADE_POINTS, opponent
    ) - single_week_win_probability(holes.total, opponent)

    out: list[WaiverSuggestion] = []
    taken: set[str] = set(exclude)
    for slot in dict.fromkeys(slots):
        allowed = SLOT_ELIGIBILITY.get(slot, frozenset())
        # Every eligible candidate, not only the highest-projected: the best one
        # may fail his bar or have no safe cut while the next one passes both.
        # Chosen by (proposable, surplus over his OWN bar), so a free agent
        # beats a slightly better claim -- the claim spends the queue for the
        # difference -- and a move that can actually be submitted beats advice.
        best: tuple[tuple[bool, bool, float], WaiverSuggestion] | None = None
        for candidate in available:
            if (
                candidate.yahoo_id in rostered
                or candidate.yahoo_id in taken
                # Filtered HERE, not off the result: only the best candidate
                # per slot survives, so dropping a winning claim afterwards
                # would also lose the free agent behind it.
                or (free_agents_only and candidate.on_waivers)
                or candidate.position.strip().upper() not in allowed
                or effective_points(candidate.projection, candidate.injury)
                < MIN_UPGRADE_POINTS
            ):
                continue

            # Only at a streaming position may the absent starter be the cut.
            owner = ""
            if candidate.position.strip().upper() in STREAMING_POSITIONS:
                absent = _absent_holder(snapshot, slot, week)
                owner = absent[0] if absent else ""
            drop = choose_drop(
                snapshot, add_position=candidate.position, protected=protected,
                wire=available, adding_id=candidate.yahoo_id, replaces_id=owner,
                game_day=game_day,
            )
            if drop is None:
                continue

            # Priced on the lineup the move LEAVES, against the one there is: a
            # cut who starts this week is charged for, and a move that opens a
            # hole to close one is not a fill at all.
            after = lineup_holes(
                _after_move(snapshot, candidate, drop.yahoo_id), week, game_day=game_day
            )
            gain = after.total - holes.total
            if not _closes(holes, after) or gain < MIN_UPGRADE_POINTS:
                continue
            odds_gain = single_week_win_probability(
                after.total, opponent
            ) - single_week_win_probability(holes.total, opponent)
            if candidate.on_waivers:
                claim = decide_claim(
                    player_id=candidate.yahoo_id,
                    player_name=candidate.name,
                    odds_gain=odds_gain,
                    position=position,
                    weeks_remaining=_weeks_remaining(week),
                    floor=floor,
                    unit=WEEK_ODDS_UNIT,
                    bar_multiplier=posture.waiver_bar_multiplier,
                )
            else:
                claim = decide_add(
                    player_id=candidate.yahoo_id,
                    player_name=candidate.name,
                    odds_gain=odds_gain,
                    floor=floor,
                    unit=WEEK_ODDS_UNIT,
                    bar_multiplier=posture.waiver_bar_multiplier,
                )
            if not claim.should_claim:
                continue

            fill = WaiverSuggestion(
                player=candidate,
                replaces_name=f"nobody (empty {slot} slot this week)",
                replaces_id="",
                upgrade_points=gain,
                odds_gain=odds_gain,
                retained_points=None,
                claim=claim,
                drop_id=drop.yahoo_id,
                drop_name=drop.name,
                drop_replaceable=drop.replaceable,
                drop_detail=drop,
                fills_hole=slot,
            )
            # A number a second source can vouch for beats a bigger one it cannot.
            key = (
                drop.replaceable,
                not second_source_doubt(candidate, opinions or {}),
                odds_gain - claim.threshold,
            )
            if best is None or key > best[0]:
                best = (key, fill)

        if best is None:
            log.info("waiver.hole_unfillable", slot=slot, week=week)
            continue
        taken.add(best[1].player.yahoo_id)
        out.append(best[1])
    return out


@dataclass(frozen=True, slots=True)
class StashCandidate:
    """An injured player worth an IR slot, if he comes back in time.

    Carries no UNCONDITIONAL odds number on purpose. Whether this is a good
    stash depends almost entirely on the return date, which Yahoo does not
    publish and this engine cannot infer; inventing a probability here would be
    exactly the kind of confident guess that has cost this project twice. The
    engine's job is to make the player VISIBLE — the routine and the user supply
    the return date.

    `title_odds_if_he_returns` does not weaken that. It is the value of the
    stash GIVEN the condition, not an estimate of the condition: what he is
    worth if he is in the Week 15 lineup, and nothing at all is claimed about
    whether he will be. That is the same division of labor the paragraph above
    describes — the engine prices the part it can see, the user supplies the part
    it cannot — and it is the number this job could never produce before,
    because a player who helps only in Weeks 15-17 is worth exactly zero
    playoff odds and real title odds.

    It does not reorder anything, though not for the reason first written here:
    the sort key is `-beats_starter_by` and this diff does not touch it, so the
    ranking is unchanged whether or not the new field is monotone. (It is
    monotone -- swept +1.0 to +25.0 with no violation -- but that is not the
    operative mechanism.) So this is strictly more information in the alert.
    """

    player: AvailablePlayer
    healthy_projection: float
    beats_starter_by: float
    weakest_starter: str
    # Conditional on him being back for the playoffs. See above: the condition
    # is deliberately not modeled.
    #
    # REQUIRED, no default. A defaulted 0.0 renders as "+0.00pp of title odds IF
    # he is back by Week 15", which reads to the user as WORTHLESS rather than as
    # NOT COMPUTED -- and this diff makes `claim_threshold`'s floor required on
    # exactly that argument.
    title_odds_if_he_returns: float


def suggest_stashes(
    *,
    snapshot: TeamSnapshot,
    available: list[AvailablePlayer],
    ir_free: int,
    posture: Posture,
    state: SeasonState,
    league_mean: float,
    limit: int = 3,
) -> list[StashCandidate]:
    """Injured players on the wire who would upgrade the lineup when healthy.

    This exists because the main scan could not see them, ever. It values every
    candidate at `effective_points`, which is 0.0 for anyone OUT or on IR, so an
    injured star's upgrade is negative and he is discarded before he is priced.
    That silently made STRATEGY.md's first principle — "stash aggressively",
    "both IR slots should almost always be full" — unreachable by any code path,
    while the roster audit went on reporting the empty slots it could not fill.

    Yahoo does not discount its projection for injury (the same fact that makes
    the availability gate worth +6.1pp), so an OUT player's published projection
    is still his healthy one, and that is what makes this measurable at all.
    """
    if ir_free <= 0 or not posture.stash_worthwhile:
        return []

    rostered = {p.yahoo_id for p in snapshot.players}
    starters = [
        (
            p.yahoo_id,
            p.name,
            p.slot,
            effective_points(snapshot.projections.get(p.yahoo_id, 0.0), p.injury),
        )
        for p in snapshot.starters
    ]
    current_total = sum(projection for _, _, _, projection in starters)
    current = TeamStrength(current_total, LINEUP_SD)

    found: list[StashCandidate] = []
    for candidate in available:
        if candidate.yahoo_id in rostered or candidate.projection <= 0:
            continue
        if parse_designation(candidate.injury) not in (Designation.OUT, Designation.IR):
            continue
        # Against what the starter will be WORTH by then, not this week: an Out
        # starter is a 0-point hole this week and 0.655 of himself over his
        # next six games, and pricing a December stash over the hole is the
        # held-hole mistake Gate 6 removed from the pickup path.
        replaced = _weakest_replaceable(
            candidate,
            [
                (
                    p.yahoo_id, p.name, p.slot,
                    lasting_points(snapshot.projections.get(p.yahoo_id, 0.0), p.injury),
                )
                for p in snapshot.starters
            ],
        )
        if replaced is None:
            continue
        _, replaced_name, replaced_projection = replaced
        margin = candidate.projection - replaced_projection
        if margin < MIN_UPGRADE_POINTS:
            continue
        found.append(
            StashCandidate(
                player=candidate,
                healthy_projection=candidate.projection,
                beats_starter_by=margin,
                weakest_starter=replaced_name,
                # `playoff_weeks_only=True` is the whole point: it leaves the
                # regular season untouched and moves only the bracket, which is
                # the one shape of value a playoff-odds objective scores at
                # zero. It has had no caller since it was written.
                title_odds_if_he_returns=marginal_title_value(
                    state=state,
                    current=current,
                    improved=TeamStrength(current_total + margin, LINEUP_SD),
                    league_mean=league_mean,
                    league_sd=LINEUP_SD,
                    playoff_weeks_only=True,
                ),
            )
        )

    found.sort(key=lambda s: -s.beats_starter_by)
    log.info("waivers.stashes", ir_free=ir_free, found=len(found))
    return found[:limit]



def unsupported_format(league: LeagueSettings) -> list[str]:
    """Why the waiver valuations would be wrong for this league, if they would.

    Empty means supported. Only called once `league.understood` holds, so every
    field read here was actually parsed rather than defaulted.
    """
    reasons = []
    if league.uses_budget:
        reasons.append(
            "FAAB bidding: claims would be submitted without a bid "
            "(only priority-list waivers are supported)"
        )
    supported_weeks = tuple(range(FIRST_PLAYOFF_WEEK, LAST_PLAYOFF_WEEK + 1))
    if league.playoff_weeks != supported_weeks:
        shown = ", ".join(map(str, league.playoff_weeks)) or "unreadable"
        reasons.append(
            f"playoffs in Weeks {shown} (only Weeks "
            f"{FIRST_PLAYOFF_WEEK}-{LAST_PLAYOFF_WEEK} are supported)"
        )
    elif league.playoff_teams != 2 ** len(supported_weeks):
        reasons.append(
            f"{league.playoff_teams} playoff teams (only "
            f"{2 ** len(supported_weeks)}, a bracket with no byes, is supported)"
        )
    return reasons

def run_waiver_scan(
    settings: Settings,
    *,
    week: int,
    free_agents_only: bool = False,
    holes_only: str | None = None,
) -> dict:
    """Fetch, rank, and report. Mirrors the lineup job's failure handling.

    `free_agents_only` is the Wednesday pass, after Yahoo's claim run. It exists
    because a claim that loses on Wednesday -- a hole fill above all -- was
    otherwise not reconsidered until the next Tuesday, and the players nobody
    claimed become free agents at that same run. It proposes immediate adds
    only (see `suggest_pickups`), and leaves out the IR stashes and the roster
    audit, which Tuesday's message already carried and which have not changed
    since.

    `holes_only` is a lineup run asking for an empty starting slot to be filled
    NOW, and names that run's job id (see `fill_lineup_holes`). It implies
    `free_agents_only` -- a claim cannot land before the game -- and considers
    only players whose own kickoff leaves time to slot them.
    """
    free_agents_only = free_agents_only or bool(holes_only)
    notifier = TelegramNotifier(settings)
    if not settings.bot_enabled:
        return {"status": "disabled"}

    check = notifier.verify()
    if not check.delivered:
        return {"status": "error", "detail": f"telegram unusable: {check.detail}"}

    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        notifier.send("Yahoo session missing", "Cannot scan waivers.", Level.CRITICAL)
        return {"status": "session_expired"}

    alive, why = check_session(session, league_id=settings.yahoo_league_id)
    if not alive and not is_session_failure(why):
        notifier.send(
            "Waiver scan skipped — Yahoo did not answer",
            unreachable_message(why, "No waiver move was made by this run."),
            Level.WARNING,
        )
        return {"status": "error", "detail": why}
    if not alive:
        notifier.send("Yahoo session expired", f"{why}\nWaiver scan skipped.", Level.CRITICAL)
        return {"status": "session_expired", "detail": why}

    try:
        snapshot = fetch_team(
            session=session,
            league_id=settings.yahoo_league_id,
            team_id=settings.yahoo_team_id,
            expected_team_name=settings.yahoo_team_name,
            week=week,
        )
        league_week = fetch_league_week(
            session=session, league_id=settings.yahoo_league_id, week=week
        )
        # "Max Teams" on the settings page is the league's capacity, not its
        # size. The real count comes off the league page.
        league = fetch_league_settings(
            session=session, league_id=settings.yahoo_league_id
        ).with_team_count(league_week.num_teams)
        standing = fetch_team_standing(
            session=session,
            league_id=settings.yahoo_league_id,
            team_id=settings.yahoo_team_id,
        )
        priority = standing.waiver_priority
        available = fetch_available(session=session, league_id=settings.yahoo_league_id)
    except SessionExpiredError as exc:
        notifier.send("Yahoo session expired", str(exc), Level.CRITICAL)
        return {"status": "session_expired", "detail": str(exc)}

    game_day = holes_only in GAME_DAY_JOBS
    holes = lineup_holes(snapshot, week, game_day=game_day) if holes_only else None
    if holes is not None and not holes.slots:
        # The lineup run saw a hole this read does not -- a player added since,
        # or a slot only its lock-aware solve leaves open. Nothing to fill.
        log.info("waiver.no_holes_to_fill", week=week, job=holes_only)
        return {"status": "ok", "holes": 0}
    if holes is not None:
        # This league moves a player to waivers at his kickoff, so a free agent
        # whose game is under way -- or too close to slot him -- is a claim, not
        # a fill. Marked as one rather than removed: he still counts as the
        # wire's replacement level for the drop guard.
        now = datetime.now(UTC)
        available = [
            a if _addable_in_time(a, now) else replace(
                a, waiver_until=a.waiver_until or "gametime"
            )
            for a in available
        ]

    if not snapshot.report.passed:
        notifier.send(
            "Waiver scan skipped — roster failed verification",
            "\n".join(f"• {f}" for f in snapshot.report.failures),
            Level.CRITICAL,
        )
        return {"status": "unverified", "detail": "; ".join(snapshot.report.failures)}

    # A player off IR in an IR slot, with the roster full, makes Yahoo refuse
    # every add and drop -- any move this scan proposed would fail at the wire.
    # Make room first; the game-day sweep that follows the drop moves him to
    # the bench, and the next scan proposes against the roster that leaves.
    # Not for a lineup run's hole fill: that run has already made the call.
    reserve = {} if holes_only else reserve_moves(snapshot)[0]
    if any(reserve.get(p.yahoo_id) == "BN" for p in activated_in_ir(snapshot)):
        # Activated with room to spare, but only a lineup run moves him off IR,
        # and none runs between this scan and Thursday. Yahoo may refuse every
        # add while he sits there, so a sweep proposes that move now: it is
        # quiet unless there is a change, and its window closes hours before
        # any pickup proposed below can execute.
        log.info("waiver.activated_in_ir_with_room", week=week)
        try:
            from fantasy_bot.jobs.weekly import run_weekly_lineup

            run_weekly_lineup(settings, week=week, job_id=GAME_DAY_SWEEP)
        except Exception as exc:  # noqa: BLE001 - the scan must still run
            log.error("waiver.off_ir_move_raised", error=f"{type(exc).__name__}: {exc}")
    stuck = [] if holes_only else stuck_in_ir(snapshot, reserve)
    if stuck:
        log.warning("waiver.stuck_in_ir", week=week, players=[p.name for p in stuck])
        made, why = make_room(settings, snapshot, stuck=stuck, week=week,
                              job_id=GAME_DAY_SWEEP, notifier=notifier)
        # The scan's pickups would fail at the wire either way, so it stops.
        # A veto, a page already sent or a missed window is a normal state;
        # an unreadable veto record or a crash is not, and fails the run.
        broken = why in ("veto_unknown", "error")
        return {"status": "blocked" if broken else "ok",
                "detail": f"room for {stuck[0].name} off IR: {why}",
                "made_room": made is not None}

    # Refuse rather than guess. A recommendation computed against the wrong
    # acquisition rules is worse than none — this engine assumed FAAB bidding in
    # a league that has no budget until the settings were actually read.
    if not league.understood:
        notifier.send(
            "Waiver scan skipped — could not read league rules",
            "Yahoo's pages did not yield the waiver type, the number of playoff "
            "spots and the number of teams. Every valuation below is measured "
            "against the qualifying bar those three imply, so a missing one "
            "makes the answer guesswork rather than approximate.\n\n"
            f"waiver type: {league.waiver_type}\n"
            f"playoff teams: {league.playoff_teams}\n"
            f"teams in league: {league.league_teams}",
            Level.CRITICAL,
        )
        return {"status": "unknown_rules"}

    # Understood is not the same as supported. Every valuation below assumes a
    # priority-list league with an eight-team, three-round playoff in Weeks
    # 15-17 (decide/strategy.py, sim/title.py). A league that differs would get
    # confident, wrong prices -- a FAAB claim would even go out with no bid and
    # be reported as queued -- so it is refused, by name, instead.
    unsupported = unsupported_format(league)
    if unsupported:
        notifier.send(
            "Waiver scan skipped — league format not supported yet",
            "lazybot sets lineups for this league, but its waiver valuations "
            "assume a different format and would be wrong here:\n\n"
            + "\n".join(f"• {reason}" for reason in unsupported)
            + "\n\nWork the waiver wire by hand for now. Lineups are unaffected.",
            Level.WARNING,
        )
        return {"status": "unsupported_league"}

    # The record is read, never assumed. It used to be hardcoded 0-0, which is
    # not a neutral placeholder: an even record sits at the steepest part of the
    # playoff-odds curve, so it prices every upgrade near the maximum the model
    # can produce. Measured at Week 9 on a +2.0 point add held four weeks, 0-0
    # reports +2.35pp where a real 5-3 gets +0.60pp and a real 7-1 gets +0.00pp.
    if standing.record is None:
        notifier.send(
            "Waiver scan skipped — could not read your record",
            "The team page did not yield a W-L-T. A claim's value depends "
            "entirely on where this team stands, so nothing was recommended "
            "rather than valuing everything as though the season were 0-0.",
            Level.CRITICAL,
        )
        return {"status": "no_record"}

    if priority is None and league.waiver_type is not WaiverType.FAAB:
        notifier.send(
            "Waiver scan skipped — no waiver position found",
            "This league uses a priority list, and the claim decision turns "
            "entirely on your position in it. It could not be read from your "
            "team page, so nothing was recommended.",
            Level.CRITICAL,
        )
        return {"status": "no_priority"}

    usable, share = _projections_usable(available)
    if not usable:
        # This failure is silent, which is what makes it worth a hard stop. The
        # free-agent listing has no labeled projection column, so projections
        # there are read as "the first two-decimal number in the row". If Yahoo
        # ever renders that column without two decimals — a season total as
        # `128`, a one-decimal average — the regex matches nothing, every
        # candidate's projection falls to 0.0, `suggest_pickups` drops everyone
        # at or below zero, and this job reports "nothing worth claiming,
        # checked 150 available players" every week for the rest of the season.
        # No exception, no empty list, and a count that still looks healthy
        # because it counts rows rather than usable numbers.
        notifier.send(
            "Waiver scan skipped — projections did not parse",
            f"Only {share:.0%} of {len(available)} available players came back "
            f"with a projection above zero; a healthy read is around 95%.\n\n"
            "Yahoo has most likely changed the points column on the players "
            "page. Left unchecked this shows up as 'nothing worth claiming' "
            "every week rather than as an error.\n\nNo recommendation was made.",
            Level.CRITICAL,
        )
        return {"status": "projections_unusable", "share": round(share, 3)}

    # The second opinion, after the parse check above (which must judge Yahoo's
    # numbers) and before anything is valued. Every downstream valuation --
    # candidate vs starter, the floor -- then sees one consistent set of numbers;
    # the drop guard alone also reads Yahoo's (see `choose_drop`). Yahoo-only
    # whenever the weight has not been earned or Sleeper cannot be read. A
    # player the waiver memo re-rated is held at Yahoo's number, because its
    # multiplier was judged against that number and would otherwise stack on a
    # blend that may already carry the same news.
    role_changes = _role_changes(settings, week)
    consensus = prepare_consensus(
        settings.data_dir,
        week=week,
        players=[
            YahooRef(p.yahoo_id, p.name, p.position, p.team,
                     snapshot.projections.get(p.yahoo_id, 0.0), "roster", p.injury)
            for p in snapshot.players
        ] + [
            YahooRef(a.yahoo_id, a.name, a.position, a.team, a.projection, "available",
                     a.injury)
            for a in available
        ],
        job=holes_only or (
            "wednesday-free-agents" if free_agents_only else "tuesday-waivers"
        ),
        hold=role_changes.keys(),
    )
    snapshot = snapshot.with_projections(consensus.apply(snapshot.projections))
    available = [
        replace(
            a,
            projection=consensus.projection(a.yahoo_id, a.projection),
            yahoo_projection=a.projection,
        )
        for a in available
    ]

    position = WaiverPosition(priority=priority or league.league_teams,
                              teams=league.league_teams,
                              resets_weekly=league.priority_resets_weekly)
    record = standing.record
    mine_this_week = league_week.find(snapshot.team_name)
    state = SeasonState(
        wins=record.wins,
        losses=record.losses,
        ties=record.ties,
        weeks_remaining=_weeks_remaining(week),
        playoff_teams=league.playoff_teams,
        league_teams=league.league_teams,
        rival_wins=tuple(
            t.wins for t in league_week.teams if t.name != snapshot.team_name
        ),
    )

    # The league's own scoring mean, not this team's. Passing our own projected
    # total as `league_mean` pins modelled win probability near 50% whatever the
    # roster looks like, which is exactly the point of maximum sensitivity, so
    # every upgrade was priced at the largest value the curve can return. Read
    # live on 2026-09-14 the league mean was 103.48 against this team's 106.64.
    league_mean = league_week.mean_projected
    if league_mean is None:
        notifier.send(
            "Waiver scan skipped — could not read the league's scoring level",
            "Without the other teams' projected totals there is no opponent to "
            "measure a win against, and substituting our own total makes every "
            "matchup a 50/50 by construction.",
            Level.CRITICAL,
        )
        return {"status": "no_league_mean"}

    posture = posture_for(week)
    # Yahoo's can't-cut list, on top of ours. Best effort: the flag changes
    # during the season, and the executor re-reads it before anything is sent.
    uncuttable = undroppable_ids(settings, session)
    # A refusal holds the player it was about, and it has to happen BEFORE ranking.
    # After it, the next candidate usually carries the same drop, and a hole keeps
    # one candidate per slot, so nothing would be left to offer. Yahoo's reason is
    # about the drop more often than the add, so the same add may try another cut;
    # one refused twice, or with no drop to blame, is held too.
    refused = refused_moves(
        league_key=league_key(settings), kind=ActionKind.ADD_DROP,
        since=waiver_cycle_start(), settings=settings,
    )
    refused_adds = Counter(r.add_id for r in refused if r.add_id)
    skip_adds = frozenset(
        r.add_id for r in refused
        if r.add_id and (not r.drop_id or refused_adds[r.add_id] > 1)
    )
    refused_drops = frozenset(r.drop_id for r in refused if r.drop_id)
    suggestions = suggest_pickups(
        snapshot=snapshot,
        available=available,
        state=state,
        league_mean=league_mean,
        position=position,
        posture=posture,
        week=week,
        role_changes=role_changes,
        protected=protected_ids(settings) | uncuttable | refused_drops,
        free_agents_only=free_agents_only,
        game_day=game_day,
        opinions=consensus.opinions,
        skip_adds=skip_adds,
    )
    if holes is not None:
        # Recomputed on the blended numbers the suggestions were priced on.
        holes = lineup_holes(snapshot, week, game_day=game_day)
        suggestions = [
            s for s in suggestions
            if _closes(
                holes,
                lineup_holes(_after_move(snapshot, s.player, s.drop_id), week, game_day=game_day),
            )
        ]

    ir_free = 0
    if standing.ir_total is not None and standing.ir_used is not None:
        ir_free = max(0, standing.ir_total - standing.ir_used)
    stashes = [] if free_agents_only else suggest_stashes(
        snapshot=snapshot,
        available=available,
        ir_free=ir_free,
        posture=posture,
        state=state,
        league_mean=league_mean,
    )

    findings = [] if free_agents_only else audit_roster(
        _roster_view(planned_lineup(snapshot, week)),
        ir_slots=standing.ir_total if standing.ir_total is not None else 2,
        ir_used=standing.ir_used,
        weeks_absent=weeks_absent(settings, snapshot),
    )

    # The move this run may actually submit, queued before anything acts on it.
    # One per run -- see `submittable`. Everything else in `suggestions` stays
    # advice, which is what it has always been.
    # A veto of a move holds for the rest of the waiver cycle, and covers BOTH
    # players in it: nothing adding the player the user rejected, and nothing
    # cutting the one he kept, is proposed again until next Tuesday. Which half
    # he objected to is not recorded, and guessing wrong about the drop is the
    # irreversible direction. See `vetoed_moves` for why this has to outlive
    # the run that made it when a lineup's veto does not.
    protected = protected_ids(settings) | uncuttable | refused_drops
    held: list[str] = []
    if refused:
        held.append(
            "Yahoo refused an earlier move since Tuesday, so its cut is not tried "
            "again this cycle: " + "; ".join(dict.fromkeys(r.summary for r in refused)) + "."
        )
    blocked: list[WaiverSuggestion] = []
    vetoed = vetoed_moves(
        league_key=league_key(settings), kind=ActionKind.ADD_DROP,
        since=waiver_cycle_start(), settings=settings,
    )
    if vetoed is None:
        # Unknown is treated as vetoed: a lost veto costs an irreversible drop,
        # a skipped proposal costs a move the user can still make by hand.
        move = None
        held.append(
            "Nothing was queued: the record of your vetoes could not be read, "
            "and the bot will not risk re-proposing a move you already killed."
        )
    else:
        vetoed_adds = {v.add_id for v in vetoed if v.add_id}
        vetoed_drops = {v.drop_id for v in vetoed if v.drop_id}
        blocked = [
            s for s in suggestions
            if s.player.yahoo_id in vetoed_adds or s.drop_id in vetoed_drops
        ]
        move = submittable(
            [s for s in suggestions if s not in blocked], protected=protected
        )
        # Named only when the veto actually held something back that would
        # otherwise have been proposable -- not for advice that was never going
        # to be queued anyway.
        mattered = [s for s in blocked if submittable([s], protected=protected)]
        if mattered:
            log.info("waiver.vetoed_skipped", week=week, count=len(mattered))
            touching = [
                v.summary for v in vetoed
                if any(s.player.yahoo_id == v.add_id or s.drop_id == v.drop_id
                       for s in mattered)
            ]
            held.append(
                "Not proposed again, because you vetoed a move with the same "
                "player since Tuesday: " + "; ".join(dict.fromkeys(touching)) + "."
            )
    propose = lambda: _propose_move(  # noqa: E731 - called twice below
        settings, move, week=week, notifier=notifier,
        follow_up=holes_only,
        context={
            # What the bar was built from. With `threshold` and `bar` from
            # `_valuation`, the floor is recoverable exactly: a free agent's
            # threshold is floor * bar_multiplier, and a claim's is
            # `claim_threshold(priority, weeks_remaining, floor) * bar_multiplier`.
            "priority": position.priority,
            "teams": position.teams,
            "weeks_remaining": state.weeks_remaining,
            "record": [state.wins, state.losses, state.ties],
            "league_mean": round(league_mean, 3),
            "bar_multiplier": posture.waiver_bar_multiplier,
            # And what the candidate set was (D1): the Wednesday pass considers
            # free agents only, and a vetoed move changes what ranks first.
            "mode": "hole_fill" if holes_only else (
                "free_agents_only" if free_agents_only else "all"
            ),
            "vetoed_skipped": [f"{s.player.yahoo_id}->{s.drop_id}" for s in blocked],
            # The blend every projection above was moved by; with the archive's
            # row for each player, his number is reproducible exactly (D1).
            "consensus_weight": consensus.weight,
        },
    )
    proposal, action = propose()
    if (
        move is not None and proposal is not None and proposal.already_done
        and proposal.row_id is not None
        and retire_lost_claim(proposal.row_id, processed_after=next_waiver_run,
                              now=datetime.now(UTC), settings=settings)
    ):
        # The same move, already "executed" -- but as a claim, which only
        # means queued, and Yahoo's run has passed with him still not here.
        # The claim was lost; the move is open again, most often now as a
        # free-agent add of a player nobody else claimed.
        log.info("waiver.lost_claim_reproposed", week=week, add=move.player.name)
        proposal, action = propose()

    # What the message may promise follows from the ROW, not from the move. A
    # move that is chosen is not necessarily queued: too late for a window, a
    # database that did not take the row, or an identical decision already made
    # earlier in the cycle and adopted (D3). Only an open row gets "WILL" and a
    # kill link -- anything else would promise a move that is not coming, or
    # offer to stop one already made.
    queued = proposal is not None and proposal.open_for_veto
    if move is not None and not queued:
        if action is None:
            held.append(
                f"{move.player.name} was not queued: too little time is left before "
                "its deadline to leave you a veto window. Make it by hand if you "
                "want it."
            )
        elif proposal is None:
            held.append(
                f"{move.player.name} was not queued: the proposal could not be "
                "recorded. Make it by hand if you want it."
            )
        elif proposal.already_done:
            held.append(
                f"This exact move ({action.summary}) was already submitted earlier "
                "in this cycle. Nothing new was queued."
            )
        else:
            held.append(
                f"This exact move ({action.summary}) is being submitted now. "
                "Nothing new was queued."
            )
    if queued and proposal.superseded_id is not None:
        held.append(
            "It replaces an earlier proposal that was still waiting; that one's "
            "veto link no longer applies."
        )

    if holes is not None and move is not None and proposal is not None \
            and proposal.already_done:
        # This exact fill was already submitted -- most often a claim Yahoo has
        # queued but not processed. Saying "EMPTY, could not fill" would be a
        # false CRITICAL; a game-day sweep says nothing, any other run says
        # once that it is waiting on Yahoo.
        log.info("waiver.hole_fill_already_submitted", week=week, job=holes_only)
        if holes_only not in GAME_DAY_JOBS:
            names = ", ".join(dict.fromkeys(holes.slots))
            notifier.send(
                f"Week {week} — {names} fill already submitted",
                f"{action.summary} was submitted earlier and {move.player.name} is "
                f"not on the roster yet, so the {names} slot is still empty. If it "
                "was a waiver claim, Yahoo adds him when it processes claims; if "
                "the claim fails, the next run looks for another fill.",
                Level.WARNING,
            )
        return {"status": "ok", "holes": len(holes.slots), "queued": False,
                "already_submitted": True}

    if holes is not None:
        notifier.send(*_hole_fill_message(
            holes.slots, move if queued else None, week, settings=settings,
            held="\n".join(held), proposal=proposal, action=action,
        ))
        return {
            "status": "ok",
            "holes": len(holes.slots),
            "queued": bool(queued),
            "suggestions": len(suggestions),
        }

    notifier.send(
        *_message(
            suggestions, week, position, league, len(available), posture,
            record=record, league_mean=league_mean,
            my_projection=mine_this_week.projected if mine_this_week else None,
            ir_used=standing.ir_used, ir_total=standing.ir_total,
            stashes=stashes, findings=findings,
            submitting=move if queued else None, settings=settings,
            free_agents_only=free_agents_only,
            held="\n".join(held),
            basis=consensus.note,
            kill=(
                kill_link(
                    settings,
                    proposal.row_id,
                    action.decision_hash,
                    by_hand=(
                        "Put the claim in yourself if you want it."
                        if move is not None and move.is_claim
                        else "Make the add yourself if you want it."
                    ),
                )
                if queued and action is not None and settings.transaction_writes_allowed
                else ""
            ),
        )
    )
    return {
        "status": "ok",
        "suggestions": len(suggestions),
        # Suggestions Gate 6 kept off the queue. EVERY suggestion blocked, week
        # after week, is the sign a listing broke (every replacement level
        # missing) rather than a thin wire; the reasons are in the logs.
        "irreplaceable": sum(not s.drop_replaceable for s in suggestions),
        "findings": len(findings),
        "stashes": len(stashes),
        "considered": len(available),
        "priority": position.priority,
        "record": f"{record.wins}-{record.losses}-{record.ties}",
        "league_mean": round(league_mean, 2),
    }


# On a healthy read of the real page 17 of 18 players carry a projection above
# zero, the exception being a genuine zero-projection deep-bench player. A
# threshold well below that catches a broken column without tripping on a week
# when the wire happens to be thin.
MIN_PROJECTED_SHARE = 0.5


def _propose_move(
    settings: Settings,
    move: WaiverSuggestion | None,
    *,
    week: int,
    notifier: TelegramNotifier,
    context: dict,
    follow_up: str | None = None,
) -> tuple[Proposal | None, Action | None]:
    """Queue the move so the veto worker can act on it. Best effort, always.

    `context` is the scan state the bar was built from, stored beside the
    valuation so the row can be rebuilt (D1). Required, not defaulted: a row
    missing it is exactly the unrebuildable row this parameter exists to stop.

    `record_proposal` rather than `propose`: a dead database must degrade this
    run, never cost the user the recommendation. The message goes out either way,
    and a run that could not persist says so in the kill-link line rather than
    implying a window that does not exist.

    The deadline is the part that is NOT shared with the lineup job.
    `claim_due` refuses any row whose deadline is NULL, and the two clocks are
    days apart: a claim dies at Yahoo's Wednesday waiver run, while an immediate
    add has to land before the next kickoff (`next_add_deadline`), after which
    the player is on waivers and the same request becomes a claim.
    """
    if move is None:
        return None, None

    key = league_key(settings)
    action = to_action(move, league_key=key, week=week)
    # An add's deadline is the next kickoff, not Sunday's: after his game
    # starts the player is on waivers and the same request becomes a claim.
    deadline = next_waiver_run() if move.is_claim else next_add_deadline()
    now = datetime.now(UTC)
    window = timedelta(minutes=settings.veto_window_minutes_waiver)
    if follow_up:
        # A fill is worth nothing unless a lineup run slots him before his own
        # kickoff, so that kickoff -- less the lead the follow-up needs -- is
        # the deadline. And the sweep's window, not the waiver path's twelve
        # hours: the hole costs this week's points, not a waiver position.
        kickoff = scheduled_kickoff(move.player.game_status, now)
        if kickoff is not None:
            deadline = min(deadline, kickoff - HOLE_FILL_LEAD)
        window = timedelta(minutes=settings.veto_window_minutes_sweep)
    # Clamped to a margin BEFORE the deadline, never onto it. `_sweep` runs
    # `expire_overdue` before `claim_due`, so a row whose `execute_at` equals
    # its `deadline` is expired by the first phase instead of fired by the
    # second — the move is silently lost rather than made or vetoed. With a
    # 12-hour window that collapse happens for any scan run later than about
    # 13:00 PT on a Tuesday, which is exactly what a manual re-run looks like.
    latest = deadline - _EXECUTE_MARGIN
    execute_at = min(now + window, latest)
    if execute_at <= now:
        # Proposing here would queue a row that fires immediately with no veto
        # window at all, or one already past its own margin. Neither is a
        # proposal; say so rather than manufacture one.
        log.warning(
            "waiver.too_late_to_propose",
            week=week,
            deadline=deadline.isoformat(),
            add=move.player.name,
        )
        return None, None

    instruction = (
        f"{action.summary}\n\n{action.rationale}\n\n"
        f"{_submission_note(settings, move)}"
    )
    proposal = record_proposal(
        action,
        league_key=key,
        settings=settings,
        execute_at=execute_at,
        deadline=deadline,
        # The worker holds an Action and not this scan's snapshot, so the text
        # it would need to tell the user what to do by hand is stored with the row.
        extra_payload={
            INSTRUCTION_KEY: instruction,
            # What the valuation assumed, stored so a recommendation can be
            # rebuilt from its row (D1) and the retention constants checked
            # against this league's own outcomes. Not part of the decision
            # hash, which is the Action's alone.
            VALUATION_KEY: {**_valuation(move), **context},
            # The lineup job the worker runs once this add lands, so the player
            # bought for an empty slot is actually put in it.
            **({FOLLOW_UP_KEY: follow_up} if follow_up else {}),
        },
    )
    if proposal is None:
        log.warning("waiver.proposal_not_persisted", week=week)
    elif not proposal.created:
        log.info("waiver.already_proposed", week=week, row_id=proposal.row_id)

    log.info(
        "waiver.proposed",
        week=week,
        kind=str(action.kind),
        add=move.player.name,
        drop=move.drop_name,
        execute_at=execute_at.isoformat(),
        deadline=deadline.isoformat(),
        autonomous=settings.transaction_writes_allowed,
        **_valuation(move),
    )
    return proposal, action


VALUATION_KEY = "valuation"

# How long before the added player's kickoff a hole-fill add must land: the
# follow-up lineup run's veto window (`veto_window_minutes_sweep`, 20) plus its
# execute margin (5) plus a worker tick and a Yahoo fetch.
HOLE_FILL_LEAD = timedelta(minutes=35)


def _addable_in_time(player: AvailablePlayer, now: datetime) -> bool:
    """Whether a free agent can be added and slotted before his game starts.

    Unknown counts as no: a fill whose kickoff cannot be read might already be
    under way, and then the add is a claim nobody wanted.
    """
    kickoff = scheduled_kickoff(player.game_status, now)
    return kickoff is not None and kickoff - HOLE_FILL_LEAD - _EXECUTE_MARGIN > now


def fill_lineup_holes(settings: Settings, *, week: int, job_id: str) -> dict:
    """Fill a starting slot no rostered player can, from the lineup run itself.

    The Tuesday and Wednesday scans fill a hole they can see, but nothing after
    Wednesday morning could: a TE ruled out on Friday, a kicker hurt in
    practice, a starter dropped after the last pass. The lineup runs set the
    best lineup the roster allowed and left the slot empty in silence. Never
    raises -- a failure here must not cost the lineup run it rides on.
    """
    try:
        return run_waiver_scan(settings, week=week, holes_only=job_id)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("waiver.hole_fill_raised", week=week, error=f"{type(exc).__name__}: {exc}")
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}


def _hole_fill_message(
    slots: tuple[str, ...],
    move: WaiverSuggestion | None,
    week: int,
    *,
    settings: Settings,
    held: str,
    proposal: Proposal | None,
    action: Action | None,
) -> tuple[str, str, Level]:
    """Either the fill that is coming, or a loud statement that none is."""
    names = ", ".join(dict.fromkeys(slots))
    if move is None:
        return (
            f"Week {week} — {names} slot EMPTY, could not fill it",
            f"No player on your roster can start at {names} this week, and the "
            "bot found no free agent it could add in time with a safe drop.\n\n"
            + (f"{held}\n\n" if held else "")
            + f"Add a {names} by hand before his game, or this slot scores zero.",
            Level.CRITICAL,
        )
    when = ""
    if proposal is not None and proposal.execute_at is not None:
        local = require_utc(proposal.execute_at).astimezone(PACIFIC)
        when = f" at {local.strftime('%-I:%M %p %Z on %A')}"
    link = (
        kill_link(settings, proposal.row_id, action.decision_hash,
                  by_hand="Fill the slot yourself if you want a different player.")
        if proposal is not None and action is not None
        and settings.transaction_writes_allowed
        else ""
    )
    verb = "will add" if settings.transaction_writes_allowed else "recommends adding"
    return (
        f"Week {week} — filling the empty {names} slot",
        f"No player on your roster can start at {names} this week.\n\n"
        f"The bot {verb} {move.player.name} ({move.player.position}, "
        f"{move.player.team}, projects {move.player.projection:.1f}) and drop "
        f"{move.drop_name}{when}, then set the lineup to start him."
        + (f"\n\n{link}" if link else "")
        + (f"\n\n{held}" if held else ""),
        Level.WARNING,
    )


def room_drop(
    snapshot: TeamSnapshot,
    *,
    activated: ParsedPlayer,
    protected: frozenset[str],
    starting: frozenset[str] = frozenset(),
) -> ParsedPlayer | None:
    """Who to drop so a player activated off IR has a roster spot.

    The drop is forced, not chosen: Yahoo blocks every add and drop while a
    player who is no longer on IR sits in an IR slot, so until someone goes the
    bot can fill no hole and make no pickup. The candidates are the bench and
    the activated player himself, and the cheapest by this week's projection
    goes. Never a starter, a protected player, a player whose game has started,
    or one projecting nothing (a bye says nothing about his worth -- the rule
    that keeps `choose_drop` from cutting Josh Allen in his bye week), and never
    the last player at a position the lineup requires. None when nobody
    qualifies, and then the user is told.

    `starting` is the lineup the run just decided, which may differ from the
    page: a backup TE promoted over an Out starter is on the page's bench and
    is exactly who must not go. And cover is counted from players who can
    actually start -- not one in an IR slot, not one Out or on IR -- or that
    same backup would look like one of two TEs.
    """

    def covers(p) -> str:
        return (p.position or "").strip().upper()

    required = {
        p.slot.upper() for p in snapshot.starters
        if "/" not in p.slot and p.slot.upper() not in BENCH_SLOTS
    }

    def startable(p) -> bool:
        return p.slot.upper() not in IR_SLOTS and parse_designation(p.injury) not in (
            Designation.OUT, Designation.IR,
        )

    def empties(cut) -> bool:
        return any(
            covers(cut) == slot
            and not any(covers(p) == slot and startable(p)
                        for p in snapshot.players if p.yahoo_id != cut.yahoo_id)
            for slot in required
        )

    def eligible(p) -> bool:
        projection = snapshot.projections.get(p.yahoo_id)
        return (
            p.yahoo_id not in protected
            and p.yahoo_id not in starting
            and bool(covers(p))
            and not game_started(snapshot.game_statuses.get(p.yahoo_id, ""))
            and projection is not None and projection > 0
            and not empties(p)
        )

    pool = [p for p in snapshot.players if p.slot.upper() in BENCH_SLOTS and eligible(p)]
    if eligible(activated):
        pool.append(activated)
    if not pool:
        return None
    # Ties keep the activated player: he is the one Yahoo just cleared.
    return min(pool, key=lambda p: (snapshot.projections[p.yahoo_id],
                                    p.yahoo_id == activated.yahoo_id))


def room_action(
    drop: ParsedPlayer, activated: ParsedPlayer, *, league_key: str, week: int
) -> Action:
    """A drop with no add, hashed like every other move (D3)."""
    digest = f"room:{activated.yahoo_id}->{drop.yahoo_id}@{week}"
    fingerprint = hashlib.blake2b(digest.encode(), digest_size=8).hexdigest()
    reason = (
        f"Drop {activated.name} from IR: he is off Injured Reserve, the roster "
        "is full, and he projects the least of anyone who could go"
        if drop.yahoo_id == activated.yahoo_id
        else f"Drop {drop.name} to make room for {activated.name}, who is off "
        "Injured Reserve with the roster full"
    )
    return Action(
        kind=ActionKind.ADD_DROP,
        week=week,
        summary=reason,
        payload={
            "add_id": "", "add_name": "", "position": "",
            "drop_id": drop.yahoo_id, "drop_name": drop.name,
            # Checked against Yahoo's own roster at the wire: the drop goes
            # only if Yahoo agrees he is off IR (`TransactionExecutor.plan`).
            ACTIVATED_KEY: activated.yahoo_id,
        },
        idempotency_key=f"{league_key}|{week}|{fingerprint}",
        rationale=(
            "Yahoo blocks every add and drop while a player who is no longer "
            "on IR occupies an IR slot."
        ),
    )


ACTIVATED_KEY = "activated_id"

# How long a room-making drop may wait when the activated player's kickoff is
# unknown. It unblocks every other transaction, so it is not left for days.
ROOM_DEADLINE = timedelta(hours=12)


def make_room(
    settings: Settings,
    snapshot: TeamSnapshot,
    *,
    stuck: list[ParsedPlayer],
    week: int,
    job_id: str,
    notifier: TelegramNotifier,
    starting: frozenset[str] = frozenset(),
) -> tuple[Proposal | None, str]:
    """Propose the drop that lets an activated player off IR. Never raises.

    Returns the proposal and why: "proposed", or "vetoed", "no_candidate"
    (the user was paged), "too_late", "veto_unknown" or "error". Only the last
    two mean something is broken.

    The lineup run that follows the drop (`FOLLOW_UP_KEY`) moves him to the
    bench, through `jobs.weekly.reserve_moves`, now that there is room.
    """
    try:
        return _make_room(settings, snapshot, stuck=stuck, week=week,
                          job_id=job_id, notifier=notifier, starting=starting)
    except Exception as exc:  # noqa: BLE001 - must not cost the lineup run
        log.error("waiver.make_room_raised", week=week, error=f"{type(exc).__name__}: {exc}")
        return None, "error"


def _make_room(settings, snapshot, *, stuck, week, job_id, notifier, starting):
    activated = stuck[0]
    # A vetoed cut holds for the waiver cycle, as in the scan: The user killed it,
    # and proposing it again every lineup run would make him repeat himself.
    # Unknown is treated as vetoed, for the same reason the scan gives.
    vetoed = vetoed_moves(
        league_key=league_key(settings), kind=ActionKind.ADD_DROP,
        since=waiver_cycle_start(), settings=settings,
    )
    if vetoed is None:
        log.warning("waiver.make_room_veto_unknown", week=week, player=activated.name)
        return None, "veto_unknown"
    if any(not v.add_id and v.drop_id for v in vetoed):
        # Only room-making drops carry no add. The user vetoed one this cycle:
        # he is handling the roster, and walking down the bench offering the
        # next cut would make him veto it player by player.
        log.info("waiver.make_room_vetoed", week=week, player=activated.name)
        return None, "vetoed"
    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    uncuttable = undroppable_ids(settings, session) if session is not None else frozenset()
    protected = protected_ids(settings) | uncuttable | {v.drop_id for v in vetoed if v.drop_id}
    drop = room_drop(snapshot, activated=activated, protected=protected, starting=starting)
    if drop is None:
        if not _first_page_today(settings, f"no-room:{activated.yahoo_id}"):
            return None, "no_candidate"
        notifier.send(
            f"Week {week} — {activated.name} is off IR with no roster spot",
            f"{activated.name} is no longer on Injured Reserve and the roster is "
            "full. Yahoo blocks every add and drop until he leaves the IR slot, "
            "and the bot found nobody it may drop for him (starters, protected "
            "players, players whose game has started and the last player at a "
            "position are never cut).\n\nDrop a bench player by hand.",
            Level.CRITICAL,
        )
        return None, "no_candidate"

    key = league_key(settings)
    action = room_action(drop, activated, league_key=key, week=week)
    now = datetime.now(UTC)
    deadline = now + ROOM_DEADLINE
    for pid in (activated.yahoo_id, drop.yahoo_id):
        # The follow-up has to move him before his own game locks him, and
        # Yahoo will not drop a player whose game has started.
        kickoff = scheduled_kickoff(snapshot.game_statuses.get(pid, ""), now)
        if kickoff is not None:
            deadline = min(deadline, kickoff - HOLE_FILL_LEAD)
    execute_at = min(now + timedelta(minutes=settings.veto_window_minutes_sweep),
                     deadline - _EXECUTE_MARGIN)
    if execute_at <= now:
        log.warning("waiver.make_room_too_late", week=week, player=activated.name)
        return None, "too_late"

    proposal = record_proposal(
        action,
        league_key=key,
        settings=settings,
        execute_at=execute_at,
        deadline=deadline,
        extra_payload={
            INSTRUCTION_KEY: f"{action.summary}.\n\n{action.rationale}",
            FOLLOW_UP_KEY: job_id,
        },
    )
    if proposal is not None and not proposal.created:
        # An earlier run already proposed and announced this exact drop.
        return proposal, "proposed"

    local = execute_at.astimezone(PACIFIC).strftime("%-I:%M %p %Z on %A")
    autonomous = settings.transaction_writes_allowed
    link = (
        kill_link(settings, proposal.row_id, action.decision_hash,
                  by_hand="Drop someone else yourself if you prefer.")
        if proposal is not None and autonomous else ""
    )
    drop_line = (
        f"The bot {'will drop' if autonomous else 'recommends dropping'} "
        f"{drop.name} ({drop.position}, projects "
        f"{snapshot.projections[drop.yahoo_id]:.1f}) at {local}"
        + (f", then move {activated.name} to the bench."
           if drop.yahoo_id != activated.yahoo_id else ".")
    )
    notifier.send(
        f"Week {week} — making room for {activated.name} off IR",
        f"{activated.name} is no longer on Injured Reserve and the roster is "
        "full. Yahoo blocks every add and drop until he leaves the IR slot.\n\n"
        f"{drop_line}" + (f"\n\n{link}" if link else ""),
        Level.WARNING,
    )
    log.info("waiver.make_room_proposed", week=week, activated=activated.name,
             drop=drop.name, execute_at=execute_at.isoformat())
    return proposal, "proposed"


def _first_page_today(settings: Settings, key: str) -> bool:
    """True the first time `key` is asked about on a Pacific date, else False.

    For a page that would otherwise repeat on every run while nothing can
    change it. Best effort: a store that cannot be read or written pages.
    """
    import json

    path = Path(settings.data_dir) / "daily_pages.json"
    today = datetime.now(PACIFIC).date().isoformat()
    try:
        seen = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        seen = {}
    if seen.get(key) == today:
        return False
    seen[key] = today
    try:
        path.write_text(json.dumps(seen))
    except OSError as exc:
        log.warning("waiver.daily_page_unrecorded", error=str(exc))
    return True


def _valuation(move: WaiverSuggestion) -> dict:
    """The inputs a claim was priced on, for the row and the log."""
    return {
        "upgrade_points": round(move.upgrade_points, 3),
        "retained_points": (
            None if move.retained_points is None else round(move.retained_points, 3)
        ),
        "odds_gain": round(move.odds_gain, 6),
        "threshold": round(move.claim.threshold, 6),
        # Which bar that threshold is. Both kinds are emitted as ADD_DROP, so
        # without this the row cannot say whether the queue-dependent claim
        # bar or the free-agent floor was applied, and a recommendation cannot
        # be rebuilt from it (D1).
        "bar": "claim" if move.is_claim else "free_agent",
        # A hole fill is priced in this week's win probability, not title odds;
        # the threshold above is in that currency too.
        "fills_hole": move.fills_hole or None,
        # Why the drop was judged safe to propose (Gate 6), so a proposed drop
        # can be rebuilt from its row.
        "drop_replaceable": move.drop_replaceable,
        "drop_reason": move.drop_detail.reason if move.drop_detail else None,
        "drop_projection": move.drop_detail.projection if move.drop_detail else None,
        "replacement_level": (
            move.drop_detail.replacement_level if move.drop_detail else None
        ),
        "replacement_id": move.drop_detail.replacement_id if move.drop_detail else None,
        "upgrade_retention": UPGRADE_RETENTION,
        "bracket_retention_ratio": BRACKET_RETENTION_RATIO,
    }


def _projections_usable(available: list[AvailablePlayer]) -> tuple[bool, float]:
    """Whether enough of the wire parsed to make a recommendation from.

    Returns (ok, share). An empty list is NOT a parse failure — a league where
    every useful player is rostered is a real state — so it passes here and is
    reported as "nothing worth claiming" downstream, which is then true.
    """
    if not available:
        return True, 0.0
    share = sum(p.projection > 0 for p in available) / len(available)
    if share < MIN_PROJECTED_SHARE:
        log.error(
            "waivers.projections_unusable", share=round(share, 3), players=len(available)
        )
    return share >= MIN_PROJECTED_SHARE, share


def weeks_absent(settings: Settings, snapshot: TeamSnapshot) -> dict[str, int]:
    """Straight weeks each rostered player has not played, newest week backward.

    Read from what the outcomes job recorded, which reads participation from the
    box score. A week whose participation was not read for him ends his count
    rather than extending it. Empty on an unreadable ledger, since the audit is
    advice and a ledger problem must not cost the scan.
    """
    try:
        recorded = sorted(
            Ledger(settings.data_dir).read("outcomes"), key=lambda o: o["week"], reverse=True
        )
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.warning("waiver.weeks_absent_unreadable", error=str(exc))
        return {}
    absent: dict[str, int] = {}
    for player in snapshot.players:
        count = 0
        for outcome in recorded:
            # A week the ledger is missing is not a week he is known to have sat.
            if outcome["week"] != recorded[0]["week"] - count:
                break
            if (outcome.get("actually_played") or {}).get(player.yahoo_id) is not False:
                break
            count += 1
        if count:
            absent[player.yahoo_id] = count
    return absent


def _roster_view(snapshot: TeamSnapshot) -> list[RosterPlayerView]:
    """The roster as the construction audit wants to see it.

    Raw projections, not effective ones: this audit is about roster SHAPE over
    the rest of the season, and discounting a questionable player to zero would
    make him look like a wasted spot for a one-week reason.
    """
    return [
        RosterPlayerView(
            player_id=player.yahoo_id,
            name=player.name,
            position=player.position,
            slot=player.slot,
            projection=snapshot.projections.get(player.yahoo_id, 0.0),
            injury=player.injury,
        )
        for player in snapshot.players
    ]


# The audit answers a different question from the rest of this job — not "who
# should I add this week" but "is this roster shaped to win in December" — so it
# rides along with the waiver scan rather than getting its own alert. It is the
# same decision either way: what a bench spot is FOR determines whether a given
# pickup is worth one.
AUDIT_LABEL = {
    Severity.ACT: "ACT",
    Severity.CONSIDER: "CONSIDER",
    Severity.NOTE: "NOTE",
}
MAX_FINDINGS = 4


def _audit_section(findings: list[RosterFinding]) -> str:
    """Roster construction, appended to the waiver message."""
    if not findings:
        return "\n\nRoster construction: nothing to flag."
    lines = ["", "", "Roster construction:"]
    for finding in findings[:MAX_FINDINGS]:
        lines.append(f"  [{AUDIT_LABEL[finding.severity]}] {finding.headline}")
        lines.append(f"     {finding.detail}")
    if len(findings) > MAX_FINDINGS:
        lines.append(f"  (+{len(findings) - MAX_FINDINGS} more)")
    return "\n".join(lines)


def _role_changes(settings: Settings, week: int) -> dict[str, float]:
    """Role-change multipliers from the waiver memo, keyed by Yahoo player id.

    Shrunk toward 1.0 at the confidence the routine claimed, exactly as
    play_probability is. Absent or stale input is a normal state (D2): the scan
    runs on the numbers and simply cannot see promotions that week.
    """
    stored = SubmissionStore(settings.data_dir).latest("waiver-memo", week)
    if stored is None or stored.is_expired:
        return {}
    out: dict[str, float] = {}
    for change in stored.payload.get("role_changes", []):
        key = str(change.get("player_key", ""))
        player_id = key.rsplit(".", 1)[-1] if key else ""
        if not player_id:
            continue
        out[player_id] = reconcile_volume_multiplier(
            submitted=float(change.get("volume_multiplier", 1.0)),
            confidence=str(change.get("confidence", "medium")),
        )
    log.info("waivers.role_changes", week=week, applied=len(out))
    return out


def _weeks_remaining(week: int) -> int:
    """Regular-season weeks left to play, counting this one.

    `max(0, 14 - week)` was off by one and the off-by-one was load-bearing: it
    returned 0 from Week 14 onward, which made playoff odds collapse to a
    certainty and every candidate worth exactly 0.00pp for the last four weeks
    of the season -- including all three playoff rounds, the phase whose own
    posture says to claim anyone who helps at all.
    """
    return max(0, LAST_REGULAR_WEEK - week + 1)


def _duration(retained_points: float | None) -> str:
    """What the valuation assumed he adds, in words the user can check."""
    if retained_points is None:
        return "for this week only"
    return (
        f"priced at {retained_points:+.1f} pts/week from here on "
        f"({UPGRADE_RETENTION:.0%} of a projected edge is what historically shows up)"
    )


def _message(
    suggestions: list[WaiverSuggestion],
    week: int,
    position: WaiverPosition,
    league: LeagueSettings,
    considered: int,
    posture: Posture,
    *,
    record: TeamRecord,
    league_mean: float,
    my_projection: float | None,
    ir_used: int | None,
    ir_total: int | None,
    stashes: list[StashCandidate],
    findings: list[RosterFinding],
    submitting: WaiverSuggestion | None = None,
    settings: Settings | None = None,
    kill: str = "",
    free_agents_only: bool = False,
    held: str = "",
    basis: str = "",
) -> tuple[str, str, Level]:
    # State the inputs the valuation actually turned on. Every one of these was
    # previously either hardcoded or substituted with the wrong quantity, and
    # none of it was visible in the message, so a wrong number could not have
    # been caught by reading the alert.
    standing = (
        f"{record.wins}-{record.losses}-{record.ties}, "
        f"{record.place} of {league.league_teams}"
    )
    strength = ""
    if my_projection is not None:
        strength = (
            f" • projecting {my_projection:.1f} against a league mean of "
            f"{league_mean:.1f} ({my_projection - league_mean:+.1f})"
        )
    unit = WEEK_ODDS_UNIT if is_playoff_week(week) else ODDS_UNIT
    header = (
        f"{describe_calendar(week)}\n{posture.headline}\n\n"
        f"Record {standing}{strength}\n"
        f"Waiver priority: {describe_position(position)}"
        # Which numbers every value in this message was computed on (D1). In
        # the header, so the "nothing worth claiming" messages carry it too.
        + (f"\nProjections: {basis}" if basis else "")
    )

    lines = [header]
    if free_agents_only and not suggestions:
        # Still sent: a pass that says nothing is indistinguishable from one
        # that died. Short, because Tuesday's message already said the rest.
        return (
            f"Week {week} free agents — nothing worth adding",
            f"{header}\n\nAfter Wednesday's waiver run, checked {considered} "
            "available players for an immediate add. None cleared the bar.\n\n"
            "Waiver claims are Tuesday's scan's business; this pass never makes one.",
            Level.INFO,
        )
    if not suggestions and not stashes:
        return (
            f"Week {week} waivers — nothing worth claiming",
            # Deliberately does NOT name the reason. It used to say "None beat a
            # current starter by enough", which was the only filter that existed
            # when it was written; a candidate can now also be dropped for having
            # no legal player to cut, and asserting the wrong reason in the one
            # message the user reads is how a real blockage gets misdiagnosed as a
            # thin wire. `waiver.no_safe_drop` carries the detail in the logs.
            f"{header}\n\nChecked {considered} available players. None cleared "
            f"the bar for a move.\n\n"
            f"No claim recommended — hold your position." + _audit_section(findings),
            Level.INFO,
        )

    if suggestions and free_agents_only:
        lines += [
            "Free agents after Wednesday's waiver run — immediate adds only.",
            "",
            f"Checked {considered} available players.\n",
        ]
    elif suggestions:
        lines += [
            f"Waivers process {league.waiver_day}.",
            "",
            f"Checked {considered} available players.\n",
        ]
    # Listed in both modes. Inside the elif above, the Wednesday pass said
    # "N suggestion(s)" and named none of them.
    if suggestions:
        for rank, s in enumerate(suggestions, 1):
            action = (
                f"CLAIM (on waivers until {s.player.waiver_until})"
                if s.is_claim
                else "ADD NOW (free agent, costs no priority)"
            )
            lines.append(
                f"{rank}. {s.player.name} ({s.player.position}, {s.player.team}) — {action}\n"
                f"   projects {s.player.projection:.1f}, replacing {s.replaces_name} "
                f"({s.upgrade_points:+.1f} pts)\n"
                # Named separately, and never folded into the line above. The
                # player displaced in the LINEUP and the player CUT from the
                # roster are different, and the cut is the irreversible half —
                # it is the one thing in this message the user most needs to see
                # before the veto window closes.
                + (f"   would drop {s.drop_name}" if s.drop_id
                   else "   drops nobody: there is an open roster spot")
                + (
                    ""
                    if s.drop_replaceable
                    else " -- advice only, not proposed: "
                    + (s.drop_detail.reason if s.drop_detail else "no drop evidence")
                )
                + "\n"
                f"   worth {s.odds_gain * 100:.2f}pp of "
                f"{WEEK_ODDS_UNIT if s.fills_hole else unit}, "
                f"{_duration(s.retained_points)}\n"
                f"   rostered in {s.player.percent_rostered}% of leagues"
            )
        if any(s.is_claim for s in suggestions) and not position.resets_weekly:
            lines.append(
                "\nOnly the first successful claim costs your position — after that "
                "you are at the back anyway, so order matters more than count."
            )

    if stashes:
        free = (ir_total or 0) - (ir_used or 0)
        lines.append(
            f"\nIR STASHES — {ir_used} of {ir_total} slots used, {free} free.\n"
            f"These project above a current starter when healthy. The value "
            f"below is CONDITIONAL on him being back for the playoffs — the "
            f"engine does not estimate the return date, because Yahoo does not "
            f"publish it. That call is yours."
        )
        for s in stashes:
            lines.append(
                f"• {s.player.name} ({s.player.position}, {s.player.team}) — "
                f"{s.player.injury or 'injured'}\n"
                f"   projects {s.healthy_projection:.1f} healthy, "
                f"{s.beats_starter_by:+.1f} on {s.weakest_starter}\n"
                f"   +{s.title_odds_if_he_returns * 100:.2f}pp of {ODDS_UNIT} "
                f"IF he is back by Week {FIRST_PLAYOFF_WEEK}"
            )

    lines.append("\n" + _submission_note(settings, submitting, held=held))
    if kill:
        lines.append(kill)
    count = len(suggestions) + len(stashes)
    return (
        f"Week {week} {'free agents' if free_agents_only else 'waivers'} — "
        f"{count} suggestion(s)",
        "\n".join(lines) + _audit_section(findings),
        Level.INFO,
    )


def _submission_note(
    settings: Settings | None, submitting: WaiverSuggestion | None, *, held: str = ""
) -> str:
    """Whether this move will be SUBMITTED or only INSTRUCTED, derived not fixed.

    This line used to be a constant saying the bot never submits claims, and it
    also said Yahoo's transaction endpoint had never been exercised. The second
    half stopped being true on 2026-09-16 and the constant could not notice.

    The rule AGENTS.md puts above everything else is that a decision is never
    reported as executed when it was only recommended, and a line hardcoded on
    either side of that breaks it eventually — as the old one did. So it is read
    off the flag every time.

    `held` is the specific reason nothing is being submitted, when the scan
    knows one (a veto, a row that was not written, a move already made). It
    replaces the generic reason rather than following it, so the user is not
    told two different reasons of which only one is true.
    """
    if settings is None or not settings.transaction_writes_allowed:
        note = (
            "Claims are yours to make — the bot decided this but will not submit "
            "it. Transaction writes are off (BOT_TRANSACTIONS_ALLOWED)."
        )
        return f"{note}\n{held}" if held else note
    if submitting is None:
        return held or (
            "Nothing will be submitted from this scan: no move cleared its bar, "
            "or the only ones that did name a protected player or a drop the "
            "wire cannot replace."
        )
    if not submitting.drop_id:
        # Into an open roster spot: nobody is cut, so nothing here is final.
        note = (
            f"The bot WILL {'submit a claim for' if submitting.is_claim else 'add'} "
            f"{submitting.player.name} into an open roster spot, dropping nobody, "
            "unless you stop it."
            + (" A claim is queued, not granted: Yahoo processes claims around "
               "1:00 AM PT Wednesday and your roster will not show him before then."
               if submitting.is_claim else " A free-agent add applies immediately.")
        )
    elif submitting.is_claim:
        note = (
            f"The bot WILL submit this claim — {submitting.player.name} for "
            f"{submitting.drop_name} — unless you stop it. A claim is queued, "
            "not granted: Yahoo processes claims around 1:00 AM PT Wednesday and "
            "your roster will not show him before then."
        )
    else:
        note = (
            f"The bot WILL make this move — add {submitting.player.name}, drop "
            f"{submitting.drop_name} — unless you stop it. A free-agent add "
            "applies immediately, and the drop is irreversible once it does."
        )
    return f"{note}\n{held}" if held else note

