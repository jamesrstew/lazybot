"""Title odds, and why they are the right objective for THIS league.

Read off the real pages on 2026-09-14: **10 teams**, **8 make the playoffs**,
Weeks 15-17. Not 12 teams — the settings page says "Max Teams: 12", which is the
league's capacity, while the league page reports `varPRLeagueNumTeams: 10` and
lists exactly ten. Everything here was previously computed for a twelve-team
league that does not exist.

That reframes the whole season, and harder than the twelve-team version did:

    team strength        playoff odds (8 of 10)
    average                    80.0%   (exactly 8/10, by symmetry)
    bracket, average           12.5%   (exactly 1/8)
    title, average             10.0%   (exactly 1/12 -> now 1/10)

An average team in this league makes the playoffs **80% of the time**. Getting
in is the expected outcome, not the achievement. Which means:

  * Marginal regular-season improvements are worth far less than they look. The
    difference between average and above-average is 13 points of playoff
    probability, and then you still have to win three games.
  * The season is decided in Weeks 15-17. A roster that is good in October and
    thin in December is a losing roster, and the reverse is a winning one.

So the objective is P(title), not P(playoffs):

    P(title) = P(make playoffs) x P(win three games | your Week 15-17 strength)

and the second term is driven by playoff-week strength specifically, not by a
season-long average. This is the formal justification for things a good manager
does on instinct: stashing an injured star who returns in November, trading
early-season production for a stronger December, and refusing to burn a waiver
position on a player who helps in Week 5 and is gone by Week 12.

A caveat kept deliberately visible: the bracket model below assumes each playoff
game is an independent matchup against a field-average opponent. Real brackets
seed, so a top seed faces weaker teams early. That is not modeled, and it has
now been measured rather than waved at: simulating the full league with a
properly seeded eight-team bracket and then with a randomised one changes the
December-only value ratio by 0.01. Seeding is worth about a hundredth of the
quantity it was flagged as biasing, so ignoring it is fine and the old caveat
overstated its own importance.

**The 64% number was for the wrong league.** With the real shape, a player who
only helps in Weeks 15-17 captures **68%** of the title-odds value of one who
helps all year, at league-average strength. But it is not a constant and should
not be used as one: against the cross-team spread actually measured on the
league page (sd 3.23), the ratio runs 0.53 for the weakest team in the league to
0.83 for the strongest. A team that has effectively banked its playoff spot
should value December far more highly than a bubble team, which is the same
point sim/season.py makes about upgrades generally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from fantasy_bot.sim.season import SeasonState, TeamStrength, simulate_playoff_odds

DEFAULT_SIMULATIONS = 10_000

# Weeks 15, 16 and 17 in this league.
PLAYOFF_ROUNDS = 3


# Both halves of P(title) are pure functions of their arguments once a seed is
# fixed, and a waiver scan asks for the SAME baseline once per candidate: the
# 2026-09-22 run would have recomputed one identical season simulation 148
# times. Memoizing is what makes precision affordable — and precision is not a
# nicety here, because a candidate's own Monte Carlo spread at 10k simulations
# (sd 0.26pp on a +4.0 season-long upgrade) is larger than the gap between two
# adjacent waiver positions' bars (0.48pp). Left uncached, the bot's verdict
# near a bar is an RNG output wearing a model's explanation.
#
# Only ever called with a concrete seed. `seed=None` means "draw fresh", and
# caching that would hand back one draw forever; `marginal_title_value` resolves
# None to a real seed before it gets here.
@lru_cache(maxsize=512)
def _playoff_odds_cached(
    state: SeasonState,
    mine: TeamStrength,
    league_mean: float,
    league_sd: float,
    n_sims: int,
    seed: int,
    upgrade: TeamStrength | None,
    upgrade_weeks: int,
) -> float:
    return simulate_playoff_odds(
        state=state, mine=mine, league_mean=league_mean, league_sd=league_sd,
        n_sims=n_sims, seed=seed, upgrade=upgrade, upgrade_weeks=upgrade_weeks,
    )


@lru_cache(maxsize=512)
def _bracket_odds_cached(
    playoff_strength: TeamStrength,
    field_mean: float,
    field_sd: float,
    n_sims: int,
    seed: int,
) -> float:
    return bracket_odds(
        playoff_strength=playoff_strength, field_mean=field_mean,
        field_sd=field_sd, n_sims=n_sims, seed=seed,
    )


def blend_strength(
    current: TeamStrength, improved: TeamStrength, share: float
) -> TeamStrength:
    """A lineup that has the upgrade with probability `share`, and otherwise not.

    A MIXTURE, not an interpolation: in any given week the lineup either has him
    or it does not, so the law of total variance applies. Interpolating `sd`
    linearly alongside the mean is not a meaningful operation on a standard
    deviation, and it drops the `share * (1 - share) * gap**2` term, which IS
    the uncertainty about whether he is there.

    Its reader is the bracket term, where `share` is the part of a
    tenure-shaped upgrade that reaches December. The waiver job does NOT use
    it: an earlier draft priced a pickup as a mixture over how often he beat a
    weekly bar, which counted single-week noise the simulator already carries
    in `LINEUP_SD`. It now charges a measured mean shift instead
    (`jobs/waivers.py:UPGRADE_RETENTION`).
    """
    gap = improved.mean - current.mean
    variance = (
        share * improved.sd**2
        + (1.0 - share) * current.sd**2
        + share * (1.0 - share) * gap**2
    )
    return TeamStrength(current.mean + gap * share, math.sqrt(variance))


def playoff_participation(upgrade_weeks: int | None, weeks_remaining: int) -> float:
    """How much of an upgrade survives to Weeks 15-17, in [0, 1].

    P(title) has two terms and a pickup does not necessarily move both. A
    streaming defense added for one good matchup improves the regular season a
    little and the bracket not at all; a back who takes over a backfield
    improves both. Without this distinction `marginal_title_value` credits every
    pickup with the full bracket gain, which at the live 2026-09-22 inputs
    overvalued a one-week hold by **40-135x** against `marginal_playoff_value`
    (135x at +1.0 point, 42-49x from +1.67 up) --
    the same failure `sim/season.py` documents fixing with `upgrade_weeks`, and
    it lands hardest on the streaming defenses that are the waiver scan's most
    common output.

    A SMOOTHED version of the boolean "did he hold the spot all the way", not a
    fitted model, and labeled as such. Strictly, only a pickup held for every
    remaining week is in the Week 15 lineup; anything shorter is gone before
    December by construction. But the waiver job's duration was once a
    four-value bucket rather than a tenure estimate, and hanging a cliff on it
    put a measured ~20x valuation step on the un-fitted
    `SEASON_LONG_UPGRADE = 4.0` constant. So the boolean is softened rather
    than trusted.

    **No production caller reaches the integer branch any more.** The waiver
    job now prices skill players as a permanent, retention-discounted mean
    shift (`upgrade_weeks=None`, with its December edge passed separately as
    `playoff_improved`), and its streaming positions pass
    `reaches_playoffs=False`, which zeroes the share before this is consulted.
    Kept because `upgrade_weeks` remains the API for a tenure-shaped upgrade
    and the reasoning below is what any such caller needs.

        horizon = weeks_remaining + PLAYOFF_ROUNDS
        share   = exp(1 - horizon / upgrade_weeks)

    **The horizon runs to the END of the bracket, not to the end of the regular
    season, and getting that wrong was a live bug.** `weeks_remaining` counts
    regular-season weeks only, so an earlier version divided by it — and since
    the curve depends on the RATIO, a one-week hold's share climbed as the season
    shortened: 0.0000 at twelve weeks, 0.368 at two, and **1.000 at one**. At
    Week 14 a defense streamed for a single matchup collected the ENTIRE bracket
    term. Driven end to end, a +6.0 one-week DEF at Week 14 priced at 8.04pp of
    title odds against a 1.11pp bar and was recommended — within 2% of a +6.0
    upgrade held the whole rest of the season (8.22pp), on the same line of the
    alert that said `over ~1 week(s)`. Week 13 claimed it too, and so did a plain
    +2.0 stream. Nothing surfaced in Weeks 3-12, which is why no test caught it.

    Two things were wrong and the horizon fixes both. The payout window is Weeks
    15-17, so at Week 14 the distance to the thing being paid for is three games
    and not zero — the old form conflated the horizon with the payout window. And
    the waiver job treats DEF/DST/K as one week *categorically*, before it looks
    at anything, so "he held it for all of what remains" was an artifact of the
    remainder being one week long rather than evidence he would be there. With
    the bracket in the horizon a one-week hold can never reach 1.0 while three
    playoff games are still ahead: it tops out at exp(1 - 4/1) = 0.0498.

    An exponential tenure with mean `upgrade_weeks` survives the horizon with
    probability `exp(-horizon / upgrade_weeks)`; the `exp(1)` normalizes a hold
    as long as the horizon to exactly 1.0, rather than the 37% a raw survival
    curve would give it. It decays fast, which is the point: at twelve weeks
    remaining a two-week hold keeps 0.15% of the bracket term and a four-week
    hold 6.4%.

    **Duration cannot settle this on its own, and `None` is how the caller says
    so.** At Week 14 `weeks_remaining` is 1, so a defense streamed for one
    matchup and a bell-cow back who is yours through December are the same
    `upgrade_weeks=1` — the first deserves no bracket credit and the second
    deserves all of it. Nothing in the number distinguishes them. So an integer
    means "expected tenure of about N weeks" and is discounted accordingly (a
    12-week tenure against a 15-week horizon keeps 78%, not 100%), while `None`
    means "permanent — the upgrade as given applies through Week 15" and is
    the value a caller passes when it knows that. `jobs/waivers.py` passes
    `None` for every skill-position pickup, having already discounted the
    upgrade itself to the share of it that is measured to show up, and
    suppresses the bracket term outright for the positions it re-streams by
    definition.

    Linear interpolation was tried first and is wrong in a way worth recording:
    it credited a two-of-twelve-week hold with 9% of December, enough that a
    +1.0 point pickup held two weeks outscored a +6.0 point pickup held one —
    on bracket value neither player is present to collect.

    `None` means the whole remaining season, matching `marginal_playoff_value`.
    """
    # Duration is settled BEFORE the horizon, deliberately. The reverse order
    # let `upgrade_weeks=0` mean "no credit" at twelve weeks and "full credit" at
    # one, and let a negative `weeks_remaining` return 1.0 — a +5.0 upgrade
    # "held zero weeks" priced at 6.82pp off a bracket that had already been
    # played. Unreachable in this league's schedule, and one schedule change from
    # reachable.
    if upgrade_weeks is None:
        return 1.0
    if upgrade_weeks <= 0:
        return 0.0
    if weeks_remaining < 0:
        return 0.0
    horizon = weeks_remaining + PLAYOFF_ROUNDS
    return float(min(1.0, math.exp(1.0 - horizon / upgrade_weeks)))


@dataclass(frozen=True, slots=True)
class TitleOdds:
    playoff_odds: float
    bracket_odds: float  # P(winning three games | in the playoffs)
    title_odds: float

    def summary(self) -> str:
        return (
            f"{self.playoff_odds:.1%} to make the playoffs, "
            f"{self.bracket_odds:.1%} to win it from there, "
            f"{self.title_odds:.1%} title odds"
        )


def bracket_odds(
    *,
    playoff_strength: TeamStrength,
    field_mean: float,
    field_sd: float,
    rounds: int = PLAYOFF_ROUNDS,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
) -> float:
    """P(winning `rounds` straight games against field-average opponents.

    `playoff_strength` is deliberately a separate argument from regular-season
    strength: a roster built around a player returning from IR in November is
    stronger in Week 15 than its season average suggests, and a roster leaning
    on someone with a Week 14 bye or a brutal December schedule is weaker.
    """
    rng = np.random.default_rng(seed)
    mine = rng.normal(playoff_strength.mean, playoff_strength.sd, (n_sims, rounds))
    theirs = rng.normal(field_mean, field_sd, (n_sims, rounds))
    return float(np.all(mine > theirs, axis=1).mean())


def title_odds(
    *,
    state: SeasonState,
    regular_season: TeamStrength,
    playoff_strength: TeamStrength | None = None,
    league_mean: float,
    league_sd: float,
    field_mean: float | None = None,
    upgrade: TeamStrength | None = None,
    upgrade_weeks: int = 0,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
) -> TitleOdds:
    """The objective this league should actually be played against.

    `upgrade` and `upgrade_weeks` are passed straight through to
    `simulate_playoff_odds`, which already knows how to apply a lineup change to
    a bounded stretch of the remaining season. Routing through it rather than
    re-implementing is what inherits its common-random-numbers ordering, which
    is load-bearing: drawing rivals BEFORE the upgrade block is what keeps two
    seeded runs facing the same league, and getting it wrong tripled the spread
    of the answer on a quantity decided at around a point.

    `field_mean` is the average strength of the teams that will be IN the
    bracket, and it should be measured rather than modelled -- the league page
    publishes every team's projected total, so the mean of the likely qualifiers
    is readable rather than assumed. It defaults to `league_mean`, which is the
    right answer whenever qualification is mostly luck.

    This used to synthesise a lift instead: `league_sd * 0.5 * (1 - qualifying
    fraction)`, which conflated two quantities that differ by an order of
    magnitude. `league_sd` is the week-to-week spread of ONE lineup's total
    (~24 points); the spread of TEAM strength across the league is a different
    number, measured at 3.23 on this league's page on 2026-09-14. The formula
    therefore added 4.0 points to every playoff opponent, which is larger than
    the entire observed gap between the best and worst team in the league. Its
    cost was checkable without any data: an average team must win a 3-round
    bracket exactly 1/8 of the time, and the lift produced 9.3%.
    """
    # An `upgrade` with no `upgrade_weeks` is silently discarded by
    # `simulate_playoff_odds`, which gates on `upgrade_weeks > 0` — twenty points
    # of lineup vanish and the answer comes back bit-identical to no upgrade at
    # all. This function's own module makes the argument against exactly that
    # shape for `claim_threshold`'s floor, so refuse it here rather than ship the
    # footgun the diff is elsewhere removing.
    if upgrade is not None and upgrade_weeks <= 0:
        raise ValueError(
            "title_odds got an `upgrade` with upgrade_weeks="
            f"{upgrade_weeks}; it would be silently ignored. Pass the number of "
            "weeks the upgrade applies for, or omit `upgrade`."
        )
    playoffs = simulate_playoff_odds(
        state=state,
        mine=regular_season,
        league_mean=league_mean,
        league_sd=league_sd,
        n_sims=n_sims,
        seed=seed,
        upgrade=upgrade,
        upgrade_weeks=upgrade_weeks,
    )
    bracket = bracket_odds(
        playoff_strength=playoff_strength or regular_season,
        field_mean=field_mean if field_mean is not None else league_mean,
        field_sd=league_sd,
        n_sims=n_sims,
        seed=None if seed is None else seed + 1,
    )
    return TitleOdds(playoffs, bracket, playoffs * bracket)


def marginal_title_value(
    *,
    state: SeasonState,
    current: TeamStrength,
    improved: TeamStrength,
    league_mean: float,
    league_sd: float,
    playoff_weeks_only: bool = False,
    upgrade_weeks: int | None = None,
    reaches_playoffs: bool = True,
    playoff_improved: TeamStrength | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = 12345,
) -> float:
    """Change in TITLE odds from an upgrade.

    `playoff_weeks_only` is the lever that separates a good manager from a
    busy one. An upgrade that only helps in Weeks 15-17 — a stashed player
    returning from injury, say — does nothing for the regular season but moves
    the bracket, and valuing it against playoff odds alone scores it at zero.

    `upgrade_weeks` is the mirror lever and is REQUIRED thinking for the same
    reason `marginal_playoff_value` says it is: how long the pickup actually
    holds the roster spot decides how much of the season he improves AND
    whether he is still here for the bracket. `None` means permanent — see
    `playoff_participation`, where the difference between `None` and an integer
    equal to `weeks_remaining` is load-bearing. Ignored when
    `playoff_weeks_only`, where the regular season is by definition unchanged.

    `reaches_playoffs=False` suppresses the bracket term outright, for a caller
    that knows the duration estimate cannot be read as tenure. It exists because
    the waiver job treats DEF/DST/K as one week *categorically*, before it
    looks at the upgrade at all, so at Week 14 a streamed defense is numerically
    indistinguishable from a player who is yours through December. Duration
    cannot separate them; the position class can, and only the caller knows it.

    `playoff_improved` is the lineup in Weeks 15-17 when it is not `improved`:
    a permanent upgrade whose edge is measured to be smaller by December than
    it is now (`jobs/waivers.py:BRACKET_RETENTION_RATIO`). Only meaningful for
    a permanent upgrade that reaches the bracket, and refused otherwise rather
    than silently ignored -- the same reasoning as `title_odds` refusing an
    `upgrade` with no `upgrade_weeks`.

    Written as explicit term-by-term arithmetic rather than two `title_odds`
    calls. The baseline is identical for every candidate in a scan, so composing
    it twice per call recomputed one season simulation 148 times in the
    2026-09-22 run — and it is precision, not wall-clock, that this pays for: a
    candidate's own spread at 10k simulations is wider than the gap between two
    adjacent waiver positions' bars, so a verdict near a bar was an RNG output.
    """
    # `seed=None` means "draw fresh", and it used to break the common-random-
    # numbers guarantee this function's own docstring argues for: `title_odds`
    # derives the bracket seed as `seed + 1`, so with None the before and after
    # brackets drew independently and the spread of the answer went from 0.19pp
    # to 0.45pp. Resolve it to a concrete pair here, so every path is paired.
    if playoff_improved is not None and (
        upgrade_weeks is not None or not reaches_playoffs or playoff_weeks_only
    ):
        raise ValueError(
            "playoff_improved describes a permanent upgrade that reaches the "
            "bracket; it cannot be combined with upgrade_weeks, "
            "reaches_playoffs=False or playoff_weeks_only, where it would be "
            "silently ignored"
        )
    if seed is None:
        seed = int(np.random.default_rng().integers(1, 2**31 - 1))
        cache = False
    else:
        cache = True

    def playoffs(
        mine: TeamStrength,
        upgrade: TeamStrength | None = None,
        weeks: int = 0,
    ) -> float:
        args = (state, mine, league_mean, league_sd, n_sims, seed, upgrade, weeks)
        return _playoff_odds_cached(*args) if cache else simulate_playoff_odds(
            state=state, mine=mine, league_mean=league_mean, league_sd=league_sd,
            n_sims=n_sims, seed=seed, upgrade=upgrade, upgrade_weeks=weeks,
        )

    def bracket(strength: TeamStrength) -> float:
        args = (strength, league_mean, league_sd, n_sims, seed + 1)
        return _bracket_odds_cached(*args) if cache else bracket_odds(
            playoff_strength=strength, field_mean=league_mean,
            field_sd=league_sd, n_sims=n_sims, seed=seed + 1,
        )

    base_playoffs = playoffs(current)
    before = base_playoffs * bracket(current)

    if playoff_weeks_only:
        # The regular season is untouched, so the playoff term is the SAME draw
        # on both sides and only the bracket moves. Composing two full
        # `title_odds` calls here ran an identical season simulation twice to
        # produce a difference of exactly zero.
        return base_playoffs * bracket(improved) - before

    # How much of him reaches December, and therefore how much of the bracket
    # term he is entitled to.
    #
    # A MIXTURE, not an interpolation: in Weeks 15-17 the lineup either has him
    # or it does not, with probability `share`, so the law of total variance
    # applies. Interpolating `sd` linearly alongside the mean — which is what
    # this did first — is not a meaningful operation on a standard deviation,
    # and it dropped the `share * (1 - share) * gap**2` term entirely. That
    # term IS the uncertainty about whether he is still on the roster, which is
    # the whole thing `share` exists to express.
    #
    # It is NOT inert, which an earlier comment here claimed twice. It is inert
    # only where `share` is exactly 0 or 1; every partial share moves, because
    # the extra variance widens the playoff-week spread and so changes
    # `bracket_odds`. Measured on the four-week bucket: +2.0 went 0.46141pp ->
    # 0.45159pp and +3.9 went 0.79936pp -> 0.77968pp.
    share = 0.0 if not reaches_playoffs else playoff_participation(
        upgrade_weeks, state.weeks_remaining
    )
    playoff_strength = (
        playoff_improved if playoff_improved is not None
        else blend_strength(current, improved, share)
    )

    if upgrade_weeks is None:
        # Permanent upgrade: hand the improved lineup in directly rather than
        # through the `upgrade` branch. Both draw the same shapes from the same
        # seed, so the two runs still face the same league — this mirrors
        # `marginal_playoff_value`, which splits the same way for the same
        # reason.
        after_playoffs = playoffs(improved)
    else:
        after_playoffs = playoffs(current, upgrade=improved, weeks=upgrade_weeks)
    return after_playoffs * bracket(playoff_strength) - before
