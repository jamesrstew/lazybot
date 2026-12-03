"""Season strategy, encoded rather than written down and forgotten.

A strategy document nobody reads changes nothing, so this is the executable
version: the phase model every job consults, with thresholds that move as the
season does. The prose companion is STRATEGY.md, which explains WHY these
numbers are what they are; this file is what actually runs.

Everything below is derived from league 424242's real settings, not from
general fantasy advice:

    10 teams, 8 make the playoffs        -> qualifying is the expected outcome
    playoffs Weeks 15-17                 -> the season is decided in December
    trade deadline November 28           -> falls in Week 12
    rolling waiver priority, no budget   -> claims cost queue position, not cash
    no acquisition cap, 5 BN + 2 IR      -> churn is free, stashing is free
    half PPR, fractional scoring         -> volume matters slightly less

The governing insight, quantified in sim/title.py: an average team here makes
the playoffs 80.0% of the time -- exactly 8 of 10, which symmetry gives without
any simulation. Getting in is not the achievement. So the objective is title
odds, and a player who only helps in Weeks 15-17 still captures about 68% of the
value of one who helps all year at league-average strength. That figure was 64%
when this league was believed to have 12 teams; it is also not a constant, and
runs 0.53 to 0.83 across the range of team strength actually present here.

That single fact is what makes the phases below differ. The same decision — take
this player, make this trade — has a different right answer in Week 3 than in
Week 12, and a bot that applies one policy all season is wrong most of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

# Week 1 opened Wednesday, September 9, 2026.
FIRST_PLAYOFF_WEEK = 15
LAST_PLAYOFF_WEEK = 17
LAST_REGULAR_WEEK = 14
TRADE_DEADLINE_WEEK = 12  # November 28, 2026


class Phase(StrEnum):
    EARLY = "early"  # Weeks 1-4
    CHURN = "churn"  # Weeks 5-11
    DEADLINE = "deadline"  # Week 12
    POSITIONING = "positioning"  # Weeks 13-14
    PLAYOFFS = "playoffs"  # Weeks 15-17


@dataclass(frozen=True, slots=True)
class Posture:
    """How the bot should behave right now, and why."""

    phase: Phase
    headline: str
    rationale: str

    # Multiplier on the waiver-priority bar. Above 1.0 means be more reluctant
    # to burn queue position; below 1.0 means spend it.
    waiver_bar_multiplier: float

    # How much to weight a player's Weeks 15-17 contribution relative to now.
    # 1.0 = indifferent; higher = prefer December production.
    #
    # SUPERSEDED, and deliberately left unwired. It has never had a production
    # reader — only tests/test_strategy.py touches it — and now it should not
    # get one: the waiver scan prices candidates in TITLE odds, whose bracket
    # term models Weeks 15-17 directly and by duration (sim/title.py,
    # `playoff_participation`). Multiplying that by a phase weight would
    # double-count the preference the objective already expresses, and do it
    # with a number nobody fitted. Kept as a readable statement of the season's
    # shape rather than deleted.
    playoff_weight: float

    # Whether an injured player who returns for the playoffs is worth a spot.
    stash_worthwhile: bool

    # Whether trades can still be made at all.
    trades_open: bool


def phase_for(week: int) -> Phase:
    if week >= FIRST_PLAYOFF_WEEK:
        return Phase.PLAYOFFS
    if week > TRADE_DEADLINE_WEEK:
        return Phase.POSITIONING
    if week == TRADE_DEADLINE_WEEK:
        return Phase.DEADLINE
    if week <= 4:
        return Phase.EARLY
    return Phase.CHURN


def posture_for(week: int) -> Posture:
    """The stance to take this week, with the reasoning attached.

    The reasoning travels with the numbers on purpose. A threshold with no
    explanation is a threshold nobody will ever be willing to change.
    """
    phase = phase_for(week)

    if phase is Phase.EARLY:
        return Posture(
            phase=phase,
            headline="Gather information. Stash aggressively. Do not overreact.",
            rationale=(
                "Projections in Weeks 1-4 are the least informative they will be all "
                "season, and the measured result is that recency weighting makes them "
                "WORSE (3-week average MAE 4.85 against 4.59 for a season mean). The "
                "cheap edge now is roster shape rather than lineup tinkering: both IR "
                "slots filled, no dead weight at single-start positions, and a bench "
                "spot spent on upside rather than redundancy. With 8 of 10 making the "
                "playoffs, nothing that happens in September decides the season. The "
                "wire, however, is at its richest right now: measured on 2022-2025, "
                "the best available add in Weeks 2-3 is worth about +9 points a game "
                "over the starter it replaces, more than any later week."
            ),
            # Was 1.3 ("hold queue position early: the best waiver targets of
            # the year have not emerged yet"). Measured on nflverse 2022-2025,
            # that premise is false. Taking the best available skill player each
            # week and scoring him on his ACTUAL rest-of-season points per game
            # against the weakest starter he would replace, the wire is at its
            # richest in exactly the weeks this was suppressing:
            #
            #     wk2 +8.66   wk5 +7.54   wk8  +6.75
            #     wk3 +9.28   wk6 +6.97   wk9  +6.56
            #     wk4 +7.39   wk7 +7.20
            #
            # Weeks 2-3 are the peak, and they are also the most reliable
            # numbers in the table because they are averaged over twelve or
            # thirteen remaining games rather than four. Later opportunities are
            # not better, so there is nothing to save the position for, and a
            # week of delay forfeits a week of the upgrade. Set to neutral
            # rather than below 1.0: the measurement says the premium was
            # unjustified, not that early adds deserve a discount.
            waiver_bar_multiplier=1.0,
            playoff_weight=1.0,
            stash_worthwhile=True,
            trades_open=True,
        )

    if phase is Phase.CHURN:
        return Posture(
            phase=phase,
            headline="Peak waiver window. Spend priority on genuine role changes.",
            rationale=(
                "Roles have settled enough to tell a breakout from a hot streak, and "
                "there is still enough season left for an upgrade to compound. This is "
                "when waiver position converts into wins, and when holding it becomes "
                "the error rather than the discipline. Sunday-night and Monday injuries "
                "are the highest-yield thing on the wire because the roles they open "
                "have not been priced yet."
            ),
            waiver_bar_multiplier=1.0,
            playoff_weight=1.1,
            stash_worthwhile=True,
            trades_open=True,
        )

    if phase is Phase.DEADLINE:
        return Posture(
            phase=phase,
            headline="Trade deadline week. Last chance to reshape for December.",
            rationale=(
                "After this week the roster is fixed apart from waivers. Value every "
                "trade on Weeks 15-17, not on the rest of the regular season: with an "
                "80% baseline playoff probability, giving up October production for a "
                "stronger December is usually correct and almost always available, "
                "because most managers are still optimizing the standings. Trades here "
                "need a league vote and two days, so anything lopsided will be blocked "
                "regardless of merit."
            ),
            waiver_bar_multiplier=0.9,
            playoff_weight=1.5,
            stash_worthwhile=True,
            trades_open=True,
        )

    if phase is Phase.POSITIONING:
        return Posture(
            phase=phase,
            headline="Set the playoff roster. Stashes must be back or dropped.",
            rationale=(
                "Trades are closed; waivers are the only remaining lever. Every roster "
                "spot should now be held by someone who can help in Weeks 15-17. A "
                "stash that will not return by Week 15 has become dead weight and "
                "should be dropped for a player who can actually start. Seeding still "
                "has some value, but far less than arriving with the right roster."
            ),
            waiver_bar_multiplier=0.8,
            playoff_weight=2.0,
            # A stash that has not returned by now cannot pay off in time.
            stash_worthwhile=False,
            trades_open=False,
        )

    return Posture(
        phase=Phase.PLAYOFFS,
        headline="Win now. Nothing has option value.",
        rationale=(
            "Waiver position, bench depth and future weeks are all worth exactly zero "
            "after the final whistle, so spend everything. Claim any player who "
            "improves this week's lineup by any amount — there is no later to save "
            "for. This is the one phase where the aggressive read is also the correct "
            "one."
        ),
        # Nothing left to protect: claim anything that helps.
        waiver_bar_multiplier=0.3,
        playoff_weight=1.0,
        stash_worthwhile=False,
        trades_open=False,
    )


def weeks_until_playoffs(week: int) -> int:
    return max(0, FIRST_PLAYOFF_WEEK - week)


def is_playoff_week(week: int) -> bool:
    return FIRST_PLAYOFF_WEEK <= week <= LAST_PLAYOFF_WEEK


def describe_calendar(week: int) -> str:
    """One line of orientation for the top of every report."""
    posture = posture_for(week)
    if is_playoff_week(week):
        round_number = week - FIRST_PLAYOFF_WEEK + 1
        return f"Week {week} — PLAYOFF ROUND {round_number} of 3"
    remaining = weeks_until_playoffs(week)
    if week < TRADE_DEADLINE_WEEK:
        trade_note = f", {TRADE_DEADLINE_WEEK - week} weeks to the trade deadline"
    elif week == TRADE_DEADLINE_WEEK:
        trade_note = ", TRADE DEADLINE THIS WEEK"
    else:
        trade_note = ", trade deadline passed"
    return (
        f"Week {week} — {posture.phase} phase, {remaining} weeks until the "
        f"playoffs{trade_note}"
    )
