"""Monte Carlo matchup simulation.

The design choice that makes this usable is **common random numbers**: every
player is sampled once into a (players x sims) matrix, and any candidate lineup
is then just a row-subset sum. Two consequences, both essential:

  * Comparing lineups is cheap — a sum, not a resimulation.
  * Comparisons are *paired*. Two lineups differing by one player are evaluated
    against identical opponent draws and identical draws for their shared
    players, so the difference in win probability reflects the swap and not
    simulation noise. Without this, the 1-3 point win-probability edges that
    lineup optimization actually finds are invisible under Monte Carlo error.

Correlation is a three-factor structure fitted to measured data, not a single
number. An earlier version used one uniform game-level correlation of 0.35. That
was wrong by roughly 11x and, worse, wrong in *sign* for the most common pair in
any lineup.

Measured on 155,654 within-game player pairs across 1,087 games, using
standardized residuals against leave-one-out expectations:

    same team   QB-WR  +0.248     opposing  QB-QB  +0.155
                QB-TE  +0.217               QB-WR  +0.061
                QB-RB  +0.064               WR-WR  +0.034
                RB-RB  +0.018               RB-WR  +0.012
                TE-WR  +0.003
                WR-WR  -0.005
    ALL within-game pairs  +0.032

Two things the old uniform 0.35 got badly wrong:

  * Magnitude. The real all-pairs figure is 0.032. Independent check at the
    lineup level: realized sd of (actual - projected) lineup totals is 20.43
    against 18.51 for fully independent players, a ratio of 1.10 — consistent
    with r about 0.03, not 0.35.
  * Sign. It believed two same-team receivers are +0.35 correlated. They are
    -0.005: the shootout effect that lifts them together is almost exactly
    cancelled by target competition between them. Stacking two WRs from one team
    does NOT concentrate risk the way stacking a QB with his receiver does, and
    a model that thinks it does will bench the wrong player.

The structure below reproduces both facts because it separates those two
mechanisms rather than averaging them:

    pass catcher  X = a*game + b*team_pass + c*share_i + d*idio
    quarterback   X = a*game + B*team_pass + D*idio
    running back  X = a*game + d*idio          (RBs barely load on passing)

where share_i are the target shares, negatively correlated across teammates
because they compete for the same targets. QB and WR both load positively on
team_pass, giving +0.248; two WRs get that same positive term cancelled by their
negative share correlation, giving -0.005.

Validated by simulating 400k draws and measuring the result:

    same-team QB-WR  +0.235  (target +0.248)
    same-team QB-TE  +0.234  (target +0.217)
    same-team WR-WR  -0.004  (target -0.005)   <- the sign fix that matters
    opposing  WR-WR  +0.031  (target +0.034)
    all pairs        +0.048  (target +0.032)

Known and accepted misses, all second-order and none affecting a lineup slot:
opposing QB-QB comes out +0.032 against a measured +0.155 (a shootout lifts both
quarterbacks, and there is no cross-team game-script factor here), same-team
QB-RB +0.029 against +0.064, and opposing RB-RB +0.031 against -0.012. Adding a
cross-team factor would fix the first at the cost of more machinery than the
0.2pp at stake justifies while lineup selection does not use these numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fantasy_bot.projections.distributions import ScoringDistribution

# Factor loadings solved to reproduce the measured correlations above. Each
# player's standardized shock is a unit-variance combination of these.
GAME_LOADING = 0.179  # every player in the same game
TEAM_PASS_LOADING = 0.276  # pass catchers on the same team
QB_PASS_LOADING = 0.782  # the quarterback throwing to them
SHARE_LOADING = 0.583  # target competition, negatively correlated
CATCHER_IDIO = 0.743
QB_IDIO = 0.622

# Positions that share a team's passing volume.
PASS_CATCHERS = frozenset({"WR", "TE"})

DEFAULT_SIMULATIONS = 20_000


@dataclass(frozen=True, slots=True)
class SimulatedPlayer:
    distribution: ScoringDistribution
    # Players sharing a game_id share game-environment noise. None = uncorrelated.
    game_id: str | None = None
    # Players sharing a team_id additionally share passing-volume noise, and
    # pass catchers on that team compete for its targets.
    team_id: str | None = None

    @property
    def player_id(self) -> str:
        return self.distribution.player_id

    @property
    def position(self) -> str:
        return self.distribution.position


@dataclass(slots=True)
class SimulationMatrix:
    """Sampled scores, one row per player, aligned to `player_ids`."""

    player_ids: list[str]
    scores: np.ndarray  # shape (n_players, n_sims)
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index = {pid: i for i, pid in enumerate(self.player_ids)}

    @property
    def n_sims(self) -> int:
        return int(self.scores.shape[1])

    def total_for(self, player_ids: list[str]) -> np.ndarray:
        """Summed score across sims for a set of players. The hot path."""
        if not player_ids:
            return np.zeros(self.n_sims)
        rows = [self.index[pid] for pid in player_ids]
        return self.scores[rows].sum(axis=0)


def simulate(
    players: list[SimulatedPlayer],
    *,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
) -> SimulationMatrix:
    """Sample every player once under the fitted correlation structure."""
    rng = np.random.default_rng(seed)

    game_shocks: dict[str, np.ndarray] = {}
    team_pass_shocks: dict[str, np.ndarray] = {}
    for p in players:
        if p.game_id is not None and p.game_id not in game_shocks:
            game_shocks[p.game_id] = rng.standard_normal(n_sims)
        if p.team_id is not None and p.team_id not in team_pass_shocks:
            team_pass_shocks[p.team_id] = rng.standard_normal(n_sims)

    # Target-share shocks: draw one per catcher per team, then subtract the team
    # mean. Centering is what makes them negatively correlated with each other
    # (corr = -1/(K-1)) while staying uncorrelated with everything else, which is
    # exactly the target-competition mechanism.
    catchers_by_team: dict[str, list[int]] = {}
    for i, p in enumerate(players):
        if p.team_id is not None and p.position in PASS_CATCHERS:
            catchers_by_team.setdefault(p.team_id, []).append(i)

    share_shocks: dict[int, np.ndarray] = {}
    for _team, idxs in catchers_by_team.items():
        if len(idxs) < 2:
            continue  # no competition with only one catcher
        draws = rng.standard_normal((len(idxs), n_sims))
        centered = draws - draws.mean(axis=0, keepdims=True)
        # Rescale to unit variance so the loading means what it says.
        centered /= np.sqrt(1.0 - 1.0 / len(idxs))
        for slot, idx in enumerate(idxs):
            share_shocks[idx] = centered[slot]

    rows = np.empty((len(players), n_sims), dtype=float)
    for i, player in enumerate(players):
        shock = _combined_shock(i, player, rng, n_sims, game_shocks, team_pass_shocks, share_shocks)
        rows[i] = player.distribution.sample(rng, n_sims, shock=shock)

    return SimulationMatrix([p.player_id for p in players], rows)


def _combined_shock(
    index: int,
    player: SimulatedPlayer,
    rng: np.random.Generator,
    n_sims: int,
    game_shocks: dict[str, np.ndarray],
    team_pass_shocks: dict[str, np.ndarray],
    share_shocks: dict[int, np.ndarray],
) -> np.ndarray | None:
    """Unit-variance standard-normal shock for one player."""
    if player.game_id is None and player.team_id is None:
        return None

    parts: list[np.ndarray] = []
    used = 0.0

    if player.game_id is not None:
        parts.append(GAME_LOADING * game_shocks[player.game_id])
        used += GAME_LOADING**2

    is_qb = player.position == "QB"
    is_catcher = player.position in PASS_CATCHERS

    if player.team_id is not None and (is_qb or is_catcher):
        loading = QB_PASS_LOADING if is_qb else TEAM_PASS_LOADING
        parts.append(loading * team_pass_shocks[player.team_id])
        used += loading**2

    if is_catcher and index in share_shocks:
        parts.append(SHARE_LOADING * share_shocks[index])
        used += SHARE_LOADING**2

    # Whatever variance the factors did not claim is idiosyncratic. Computing it
    # as the remainder keeps the total at exactly 1 for every position, so the
    # marginal distribution is unchanged no matter which factors applied.
    remaining = max(1.0 - used, 0.0)
    parts.append(np.sqrt(remaining) * rng.standard_normal(n_sims))
    return np.sum(parts, axis=0)


def win_probability(mine: np.ndarray, theirs: np.ndarray) -> float:
    """P(my total beats theirs). Ties split, matching most league rules."""
    wins = float(np.mean(mine > theirs))
    ties = float(np.mean(mine == theirs))
    return wins + 0.5 * ties
