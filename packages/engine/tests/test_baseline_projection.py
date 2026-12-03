"""Baseline projection tests.

The behavioral assertions encode findings measured on held-out 2025 data. If a
future change makes one of these fail, the change is very likely wrong.
"""

from __future__ import annotations

import pytest

from fantasy_bot.projections.baseline import (
    NO_HISTORY_PRIOR,
    POSITION_PRIOR,
    BaselineProjection,
    blend,
    project,
)


class TestNoHistory:
    def test_rookie_gets_the_harsher_no_history_prior(self):
        """Players with no history at all average 2.45-3.45 points, well below
        the position median, because most never earn a role."""
        p = project(player_id="r1", position="RB", prior_points=[])
        assert p.points == NO_HISTORY_PRIOR["RB"]
        assert p.points < POSITION_PRIOR["RB"]
        assert p.source == "no_history"
        assert p.is_speculative

    def test_unknown_position_still_projects(self):
        assert project(player_id="x", position="LS", prior_points=[]).points > 0


class TestShrinkage:
    def test_one_huge_game_is_not_taken_at_face_value(self):
        """A 30-point week 1 must not project 30 in week 2. Shrinkage toward the
        position prior is what stops the bot chasing one outlier."""
        p = project(player_id="x", position="WR", prior_points=[30.0])
        assert p.points < 20.0
        assert p.points > POSITION_PRIOR["WR"]

    def test_shrinkage_relaxes_as_evidence_accumulates(self):
        few = project(player_id="x", position="WR", prior_points=[18.0] * 2)
        many = project(player_id="x", position="WR", prior_points=[18.0] * 12)
        assert few.points < many.points < 18.0
        # Still below the observed average even at 12 games, and correctly so:
        # part of any above-average run is luck, and regression to the mean is
        # the single best-established result in fantasy projection.
        assert many.points == pytest.approx(16.5, abs=0.5)

    def test_speculative_flag_clears_with_evidence(self):
        assert project(player_id="x", position="RB", prior_points=[8.0] * 2).is_speculative
        assert not project(player_id="x", position="RB", prior_points=[8.0] * 6).is_speculative


class TestNoRecencyWeighting:
    def test_ordering_of_games_does_not_change_the_projection(self):
        """Measured on held-out data, recency weighting makes projections WORSE
        (3-week EWMA MAE 4.85 vs season mean 4.59). A future 'improvement' that
        weights recent games will break this test, and should."""
        cold_then_hot = project(player_id="x", position="RB", prior_points=[2, 3, 4, 20, 22, 24])
        hot_then_cold = project(player_id="x", position="RB", prior_points=[24, 22, 20, 4, 3, 2])
        assert cold_then_hot.points == pytest.approx(hot_then_cold.points)


class TestBlend:
    def test_external_projection_dominates_when_present(self):
        assert blend(baseline=10.0, external=20.0, external_weight=0.7) == pytest.approx(17.0)

    def test_missing_external_degrades_to_baseline_rather_than_failing(self):
        """A degraded projection is recoverable; a missing lineup is not."""
        assert blend(baseline=10.0, external=None) == 10.0

    def test_nan_external_is_ignored(self):
        assert blend(baseline=10.0, external=float("nan")) == 10.0


class TestSanity:
    def test_projection_is_never_negative(self):
        assert project(player_id="x", position="QB", prior_points=[-3.0, -1.0]).points >= 0.0

    @pytest.mark.parametrize("pos", ["QB", "RB", "WR", "TE"])
    def test_steady_player_converges_toward_their_average(self, pos):
        """Converges toward the observed mean without ever quite reaching it —
        the residual gap is deliberate regression to the mean."""
        p: BaselineProjection = project(player_id="x", position=pos, prior_points=[12.0] * 14)
        prior = POSITION_PRIOR[pos]
        assert abs(p.points - 12.0) < abs(prior - 12.0) / 4
        # Pulled toward the position prior, in whichever direction that lies.
        assert (p.points < 12.0) if prior < 12.0 else (p.points > 12.0)


class TestPriorSeasonCarryover:
    """The largest measured accuracy gain on this project.

    Without carryover, Week 1 produced FOUR distinct projected values for 355
    players — the model could not distinguish Patrick Mahomes from a
    third-stringer. Held out on 2025: Week 1 MAE 5.74 -> 4.84 (15.6% better),
    Weeks 1-3 11.1% better, full season 4.4% better.
    """

    def test_week_one_distinguishes_players_with_no_games_yet(self):
        elite = project(
            player_id="a", position="QB", prior_points=[],
            prior_season_mean=24.0, prior_season_games=17,
        )
        backup = project(
            player_id="b", position="QB", prior_points=[],
            prior_season_mean=4.0, prior_season_games=6,
        )
        assert elite.points > backup.points + 10.0
        assert elite.source == "prior_season"

    def test_a_true_rookie_gets_the_no_history_prior(self):
        r = project(player_id="r", position="WR", prior_points=[])
        assert r.points == NO_HISTORY_PRIOR["WR"]
        assert r.source == "no_history"
        assert not r.used_prior_season

    def test_last_season_is_shrunk_toward_the_position_prior(self):
        """A year-old average is weaker evidence than this year's games, so it
        does not carry over at face value."""
        r = project(
            player_id="a", position="RB", prior_points=[],
            prior_season_mean=20.0, prior_season_games=17,
        )
        assert POSITION_PRIOR["RB"] < r.points < 20.0

    def test_a_tiny_prior_sample_is_ignored(self):
        r = project(
            player_id="a", position="RB", prior_points=[],
            prior_season_mean=25.0, prior_season_games=2,
        )
        assert r.points == NO_HISTORY_PRIOR["RB"]
        assert not r.used_prior_season

    def test_this_season_progressively_overrides_last_season(self):
        kwargs = {"prior_season_mean": 20.0, "prior_season_games": 17}
        none = project(player_id="a", position="RB", prior_points=[], **kwargs).points
        few = project(player_id="a", position="RB", prior_points=[5.0] * 2, **kwargs).points
        many = project(player_id="a", position="RB", prior_points=[5.0] * 14, **kwargs).points
        assert none > few > many
        # Converges toward this season without fully abandoning last season: at
        # 14 games the anchor still carries 12.5% weight. Held-out data supports
        # keeping it -- carryover still improves MAE 2.5% as late as Week 10.
        assert 5.0 < many < 7.0

    def test_carryover_does_not_reintroduce_recency_weighting(self):
        kwargs = {"prior_season_mean": 12.0, "prior_season_games": 17}
        a = project(player_id="a", position="RB", prior_points=[2, 4, 20, 22], **kwargs)
        b = project(player_id="a", position="RB", prior_points=[22, 20, 4, 2], **kwargs)
        assert a.points == pytest.approx(b.points)
