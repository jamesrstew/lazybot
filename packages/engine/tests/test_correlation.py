"""Correlation structure tests.

The uniform DEFAULT_GAME_CORRELATION = 0.35 these replace was wrong by ~11x in
magnitude and, more importantly, wrong in SIGN for two same-team receivers — the
most common pair in any real lineup. A model that thinks stacking two WRs
concentrates risk will bench the wrong player.
"""

from __future__ import annotations

import numpy as np
import pytest

from fantasy_bot.projections.distributions import ScoringDistribution
from fantasy_bot.sim.montecarlo import SimulatedPlayer, simulate

SIMS = 200_000


def player(pid, pos, mu, team, game):
    return SimulatedPlayer(
        ScoringDistribution.from_projection(player_id=pid, position=pos, mean=mu),
        game_id=game,
        team_id=team,
    )


@pytest.fixture(scope="module")
def game():
    players = []
    for t in ("A", "B"):
        players.append(player(f"{t}_qb", "QB", 18.0, t, "G1"))
        for k in range(3):
            players.append(player(f"{t}_wr{k}", "WR", 11.0, t, "G1"))
        players.append(player(f"{t}_te", "TE", 8.0, t, "G1"))
        players.append(player(f"{t}_rb", "RB", 12.0, t, "G1"))
    return simulate(players, n_sims=SIMS, seed=5)


def corr(m, a, b):
    return float(np.corrcoef(m.scores[m.index[a]], m.scores[m.index[b]])[0, 1])


class TestMeasuredCorrelations:
    def test_qb_and_his_own_receiver_are_strongly_correlated(self, game):
        assert corr(game, "A_qb", "A_wr0") == pytest.approx(0.248, abs=0.05)

    def test_two_same_team_receivers_are_not_correlated(self, game):
        """The sign fix. Measured -0.005: the shootout effect that lifts them
        together is cancelled by target competition between them."""
        assert corr(game, "A_wr0", "A_wr1") == pytest.approx(-0.005, abs=0.03)

    def test_qb_receiver_stack_is_far_more_correlated_than_a_receiver_pair(self, game):
        stack = corr(game, "A_qb", "A_wr0")
        pair = corr(game, "A_wr0", "A_wr1")
        assert stack > pair + 0.15

    def test_opposing_players_are_weakly_positive(self, game):
        assert 0.0 < corr(game, "A_wr0", "B_wr0") < 0.10

    def test_overall_correlation_is_near_the_measured_value_not_the_old_guess(self, game):
        n = len(game.player_ids)
        vals = [
            float(np.corrcoef(game.scores[i], game.scores[j])[0, 1])
            for i in range(n)
            for j in range(i + 1, n)
        ]
        mean = float(np.mean(vals))
        assert mean < 0.10, "nowhere near the old uniform 0.35"
        assert mean == pytest.approx(0.032, abs=0.03)


class TestMarginalsArePreserved:
    """Correlation must not distort any individual player's distribution."""

    def test_means_match_projections(self, game):
        for pid, expected in [("A_qb", 18.0), ("A_wr0", 11.0), ("A_rb", 12.0)]:
            assert game.scores[game.index[pid]].mean() == pytest.approx(expected, rel=0.02)

    def test_uncorrelated_players_still_work(self):
        m = simulate(
            [
                SimulatedPlayer(
                    ScoringDistribution.from_projection(player_id="x", position="RB", mean=10.0)
                )
            ],
            n_sims=50_000,
            seed=1,
        )
        assert m.scores[0].mean() == pytest.approx(10.0, rel=0.03)

    def test_a_lone_receiver_has_no_share_competition(self):
        """Target competition needs at least two catchers; a solo WR must not be
        handed a phantom negative shock."""
        m = simulate(
            [
                player("qb", "QB", 18.0, "A", "G1"),
                player("wr", "WR", 11.0, "A", "G1"),
            ],
            n_sims=100_000,
            seed=2,
        )
        assert m.scores[m.index["wr"]].mean() == pytest.approx(11.0, rel=0.03)
