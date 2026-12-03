"""Rest-of-season simulation to playoff odds.

Weekly win probability is the right objective for a lineup, but it is the wrong
one for a waiver claim. A claim is an investment across the remaining schedule,
and its value is the change it makes to the probability of reaching the playoffs
— which is emphatically not proportional to the points it adds.

The relationship is steeply non-linear, and that is the whole point of doing it
this way:

  * A team at 1-6 gains almost nothing from a marginal upgrade. It needs
    variance and a miracle, not +1.2 points a week.
  * A team at 4-3 is on the knife edge. The same upgrade can be worth several
    points of playoff probability.
  * A team at 7-0 has largely banked its spot. The same upgrade is worth close
    to nothing this season.

Bidding a fixed fraction of budget on "the best available player" ignores all of
this. Two managers should rationally bid very differently on the same player.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_SIMULATIONS = 10_000


@dataclass(frozen=True, slots=True)
class SeasonState:
    """Where the team stands and what is left."""

    wins: int
    losses: int
    ties: int = 0
    weeks_remaining: int = 0
    # These were 6 and 12. Both were wrong: league 424242 is 8 of 10, read off
    # its settings page and its league page on 2026-09-14. They are defaulted to
    # the real values so a test that forgets them is at least not modelling a
    # fictional league, but the defaults are not the safety mechanism -- the job
    # refuses to run at all unless LeagueSettings.understood is True, which
    # requires both to have been parsed. A wrong qualifying fraction distorts
    # every valuation and never raises.
    playoff_teams: int = 8
    league_teams: int = 10
    # Every other team's current win total, in any order, when the league page
    # has been read. Qualifying is a RANK, so who else is ahead is part of the
    # question: the same 4-4 is comfortable in a league where nobody is above
    # .500 and marginal in one with six 6-2 teams. Empty means unknown, and the
    # rivals are then drawn from a league-average record instead.
    rival_wins: tuple[int, ...] = ()

    @property
    def games_played(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_pct(self) -> float:
        played = self.games_played
        return (self.wins + 0.5 * self.ties) / played if played else 0.5


@dataclass(frozen=True, slots=True)
class TeamStrength:
    """Weekly scoring distribution for a whole starting lineup."""

    mean: float
    sd: float


def simulate_playoff_odds(
    *,
    state: SeasonState,
    mine: TeamStrength,
    league_mean: float,
    league_sd: float,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
    upgrade: TeamStrength | None = None,
    upgrade_weeks: int = 0,
) -> float:
    """P(finishing inside the playoff cut).

    Qualifying is a RANK, not a win total, and this simulates it as one: the
    whole league plays out the remaining weeks and I qualify when I finish in
    the top `playoff_teams`.

    The previous version compared my simulated win total against a scalar bar
    from a hand-tuned formula, `0.5 + (0.5 - qualifying_fraction) * 0.5`, whose
    docstring claimed a binomial derivation it did not perform. Any scalar bar
    is wrong for a structural reason: a whole-number win threshold cannot hit a
    fractional target rate, and the error does not shrink with more simulations.
    Checked against the one piece of ground truth that needs no simulation at
    all -- by symmetry an average team in a league where k of n qualify must
    make the playoffs exactly k/n of the time -- the scalar bar was off by
    +4.2pp at 8 of 12, +6.6pp at 8 of 10 and +20.8pp at 6 of 12. Ranking is
    exact by construction and reproduces k/n to within simulation noise at
    every shape tested.

    Ranking also buys two things the scalar bar could not express: points-for
    breaks ties, which AGENTS D5 calls out as a real part of the objective, and
    a rival's record is allowed to matter.
    """
    rivals = max(state.league_teams - 1, 1)
    rng = np.random.default_rng(seed)

    # Rival current records. Real ones when the league page gave them; otherwise
    # a league-average team's record over the games already played.
    if state.rival_wins:
        rival_prior = np.asarray(state.rival_wins, dtype=float)[:rivals]
        if rival_prior.size < rivals:  # partial read of the league page
            filler = rng.binomial(max(state.games_played, 0), 0.5, rivals - rival_prior.size)
            rival_prior = np.concatenate([rival_prior, filler])
        rival_prior = np.broadcast_to(rival_prior, (n_sims, rivals)).copy()
    else:
        rival_prior = rng.binomial(max(state.games_played, 0), 0.5, (n_sims, rivals)).astype(float)

    weeks = state.weeks_remaining
    if weeks <= 0:
        my_total = float(state.wins) + 0.5 * state.ties
        my_pf = np.zeros(n_sims)
        rival_total = rival_prior
        rival_pf = np.zeros((n_sims, rivals))
        my_wins = np.full(n_sims, my_total)
    else:
        # Rivals are drawn FIRST, and the ordering is load-bearing rather than
        # stylistic. marginal_playoff_value measures a difference between two
        # runs that share a seed, which only cancels simulation noise if both
        # runs see the same league. The upgrade branch used to draw an extra
        # block of normals midway, shifting the stream so the two runs faced
        # different opponents. Measured on an identical scenario across 40
        # seeds, that raised the spread of the answer from 0.144pp to 0.449pp,
        # on a quantity whose decision threshold is around 1.2pp.
        rival_scores = rng.normal(league_mean, league_sd, (n_sims, weeks, rivals))

        # One standard-normal block, shifted and scaled into a score. Reusing z
        # is what makes the upgraded weeks comparable to the baseline weeks: the
        # same underlying luck, a different lineup. Redrawing instead leaves the
        # two runs uncorrelated exactly where they differ, which is the whole
        # quantity being measured.
        z = rng.standard_normal((n_sims, weeks))
        my_scores = mine.mean + mine.sd * z

        # An upgrade that only lasts a few weeks must only be applied to those
        # weeks. Without this a one-week streaming defense is valued as though
        # it improves the lineup for the rest of the season, which priced a
        # +1.67 point pickup at 4.92pp and recommended bidding half a budget.
        if upgrade is not None and upgrade_weeks > 0:
            span = min(upgrade_weeks, weeks)
            my_scores[:, :span] = upgrade.mean + upgrade.sd * z[:, :span]

        # Each week every team is paired with another. A random pairing per week
        # is a fair stand-in for a schedule we do not have, and it preserves the
        # symmetry the correctness check depends on.
        table = np.concatenate([my_scores[:, :, None], rival_scores], axis=2)
        teams = table.shape[2]
        order = np.argsort(rng.random((n_sims, weeks, teams)), axis=2)
        paired = np.take_along_axis(table, order, axis=2)
        half = teams // 2
        left, right = paired[:, :, :half], paired[:, :, half: 2 * half]
        left_won = left > right
        won = np.empty_like(paired, dtype=bool)
        won[:, :, :half] = left_won
        won[:, :, half: 2 * half] = ~left_won
        if teams % 2:  # odd league: the unpaired team sits the week out
            won[:, :, -1] = False
        wins_by_team = np.empty_like(paired)
        np.put_along_axis(wins_by_team, order, won.astype(float), axis=2)
        season_wins = wins_by_team.sum(axis=1)

        my_wins = state.wins + 0.5 * state.ties + season_wins[:, 0]
        rival_total = rival_prior + season_wins[:, 1:]
        my_pf = my_scores.sum(axis=1)
        rival_pf = rival_scores.sum(axis=1)

    # Points-for breaks ties, as it does in the league.
    my_key = my_wins * 1e6 + my_pf
    rival_key = rival_total * 1e6 + rival_pf
    ahead = (rival_key > my_key[:, None]).sum(axis=1)
    return float(np.mean(ahead < state.playoff_teams))


def marginal_playoff_value(
    *,
    state: SeasonState,
    current: TeamStrength,
    improved: TeamStrength,
    league_mean: float,
    league_sd: float,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = 12345,
    upgrade_weeks: int | None = None,
) -> float:
    """Change in playoff probability from upgrading the lineup.

    `upgrade_weeks` is how many of the remaining weeks the upgrade actually
    lasts. It is REQUIRED thinking, not an optional refinement: a streaming
    defense held for one week and a bell-cow running back held for the rest of
    the season are worth wildly different amounts, and defaulting to "forever"
    silently overvalues every marginal pickup.

    None means the upgrade persists for the whole remaining season.

    Both branches share a seed so the difference reflects the upgrade rather
    than simulation noise.
    """
    before = simulate_playoff_odds(
        state=state, mine=current, league_mean=league_mean, league_sd=league_sd,
        n_sims=n_sims, seed=seed,
    )
    if upgrade_weeks is None:
        after = simulate_playoff_odds(
            state=state, mine=improved, league_mean=league_mean, league_sd=league_sd,
            n_sims=n_sims, seed=seed,
        )
    else:
        after = simulate_playoff_odds(
            state=state, mine=current, league_mean=league_mean, league_sd=league_sd,
            n_sims=n_sims, seed=seed, upgrade=improved, upgrade_weeks=upgrade_weeks,
        )
    return after - before
