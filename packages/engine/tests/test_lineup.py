"""Lineup selection tests.

The win-probability hill climb this file used to test has been removed. See the
module docstring in decide/lineup.py: measured out of sample it was worth
-0.002pp, and the tests that "proved" it worked used a SAFE(sd 4.0) /
BOOM(sd 13.0) pair that expected_sd() cannot produce — the real spread at that
projection is 6.94.

TestVarianceModelLeavesNoBoomBustAxis below is the guard against reintroducing
it. It asserts the structural fact that made the optimizer inert, so anyone who
adds a per-player variance model will see that test fail and know the
prerequisite has changed.
"""

from __future__ import annotations

import numpy as np
import pytest

from fantasy_bot.decide.lineup import (
    RosterPlayer,
    optimize_expected_points,
    select_lineup,
)
from fantasy_bot.projections.distributions import ScoringDistribution, expected_sd
from fantasy_bot.sim.montecarlo import SimulatedPlayer, simulate

SIMS = 40_000
SEED = 20260913


def matrix_for(specs, seed=SEED):
    return simulate(
        [
            SimulatedPlayer(
                ScoringDistribution.from_projection(player_id=pid, position=pos, mean=mu)
            )
            for pid, pos, mu in specs
        ],
        n_sims=SIMS,
        seed=seed,
    )


class TestExactAssignment:
    """The part that genuinely earns its place. Greedy is not equivalent."""

    def test_solves_the_flex_trap_greedy_gets_wrong(self):
        players = [
            RosterPlayer("wr1", "Best WR", "WR", 20.0),
            RosterPlayer("wr2", "Weak WR", "WR", 5.0),
            RosterPlayer("rb1", "Solid RB", "RB", 12.0),
        ]
        by_slot = {f.slot: f.player_id for f in optimize_expected_points(["WR", "W/R/T"], players)}
        assert by_slot["WR"] == "wr1"
        assert by_slot["W/R/T"] == "rb1"

    def test_duplicate_slots_are_each_filled_once(self):
        """Regression: assignments were once keyed by slot name, so RB/RB and
        WR/WR/WR collapsed and every lineup silently ran three players short."""
        slots = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "W/R/T"]
        spec = [
            ("qb1", "QB", 19.0), ("rb1", "RB", 17.0), ("rb2", "RB", 11.0), ("rb3", "RB", 9.5),
            ("wr1", "WR", 16.5), ("wr2", "WR", 12.0), ("wr3", "WR", 10.5), ("wr4", "WR", 9.0),
            ("te1", "TE", 9.5),
        ]
        players = [RosterPlayer(i, i, p, m) for i, p, m in spec]
        fills = optimize_expected_points(slots, players)
        assert [f.slot for f in fills] == slots
        ids = [f.player_id for f in fills]
        assert len(set(ids)) == len(ids)
        total = sum(dict((i, m) for i, _, m in spec)[i] for i in ids)
        # Flex correctly takes rb3 (9.5) over wr4 (9.0).
        assert total == pytest.approx(105.0)

    def test_bye_hole_leaves_the_slot_empty_rather_than_failing(self):
        fills = optimize_expected_points(["QB", "TE"], [RosterPlayer("qb1", "QB", "QB", 18.0)])
        assert [(f.slot, f.player_id) for f in fills] == [("QB", "qb1")]

    def test_unstartable_players_are_never_assigned(self):
        players = [
            RosterPlayer("rb1", "Injured stud", "RB", 22.0, startable=False),
            RosterPlayer("rb2", "Healthy scrub", "RB", 6.0),
        ]
        assert optimize_expected_points(["RB"], players)[0].player_id == "rb2"


class TestSelection:
    def test_reports_win_probability_without_using_it_to_choose(self):
        spec = [("a", "WR", 12.0), ("b", "WR", 11.0)]
        matrix = matrix_for(spec)
        rng = np.random.default_rng(SEED + 1)
        players = [RosterPlayer("a", "A", "WR", 12.0), RosterPlayer("b", "B", "WR", 11.0)]

        # Wildly different opponents must NOT change the selection — only the
        # reported probability. Selection is expected-points optimal, full stop.
        picks, probs = set(), []
        for opp_mean in (40.0, 110.0, 180.0):
            opponent = rng.normal(opp_mean, 22.0, SIMS)
            d = select_lineup(
                slots=["WR"], players=players, matrix=matrix, opponent_total=opponent
            )
            picks.add(tuple(d.player_ids()))
            probs.append(d.win_probability)
        assert picks == {("a",)}
        assert probs[0] > probs[1] > probs[2]

    def test_expected_points_is_reported(self):
        spec = [("a", "WR", 12.0), ("b", "WR", 11.0)]
        rng = np.random.default_rng(3)
        d = select_lineup(
            slots=["WR"],
            players=[RosterPlayer("a", "A", "WR", 12.0), RosterPlayer("b", "B", "WR", 11.0)],
            matrix=matrix_for(spec),
            opponent_total=rng.normal(100.0, 22.0, SIMS),
        )
        assert d.expected_points == pytest.approx(12.0)


class TestVarianceModelLeavesNoBoomBustAxis:
    """The structural fact that made win-probability optimization inert.

    If someone builds a real per-player variance model, these assertions should
    start failing — which is the signal that reintroducing the optimizer is
    finally worth reconsidering.
    """

    def test_spread_is_a_deterministic_function_of_the_projection(self):
        assert expected_sd(11.0, "WR") == expected_sd(11.0, "WR")
        # Two different players, same projection, same position -> same sd.
        # There is nothing to choose between them on shape.

    def test_similar_projections_produce_similar_spread(self):
        a, b = expected_sd(11.0, "WR"), expected_sd(12.0, "WR")
        assert abs(a - b) < 0.6

    def test_the_old_tests_used_a_spread_the_model_cannot_produce(self):
        """The retired tests paired sd 4.0 against sd 13.0 at ~11-12 projected
        points. The model produces neither."""
        real = expected_sd(11.0, "WR")
        assert real == pytest.approx(6.94, abs=0.1)
        assert not (3.5 < real < 4.5)
        assert not (12.0 < real < 14.0)
