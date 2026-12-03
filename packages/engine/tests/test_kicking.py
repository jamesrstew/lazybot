"""Kicker scoring tests.

These exist because of a silent-zero trap: nflverse's fantasy_points_ppr is 0.0
for EVERY kicker row (1,086 weeks, mean 0.001) while the same rows carry real
fg_made and pat_made. An ingest reading the usual column projects every kicker
at zero, the optimizer treats the K slot as worthless, and nothing looks broken.
"""

from __future__ import annotations

import pytest

from fantasy_bot.projections.distributions import expected_sd
from fantasy_bot.projections.kicking import (
    KICKER_MEDIAN_POINTS,
    KickerWeek,
    ScoringDataUnavailableError,
    assert_scoreable,
    kicker_points,
)


class TestScoring:
    def test_typical_week(self):
        # 2 short FGs, 1 from 45, 3 PATs = 3 + 3 + 4 + 3
        week = KickerWeek(fg_made_20_29=1, fg_made_30_39=1, fg_made_40_49=1, pat_made=3)
        assert kicker_points(week) == 13.0

    def test_long_field_goals_score_more(self):
        assert kicker_points(KickerWeek(fg_made_50_59=1)) > kicker_points(
            KickerWeek(fg_made_20_29=1)
        )

    def test_misses_are_penalized(self):
        assert kicker_points(KickerWeek(fg_made_30_39=2, fg_missed=1)) == 5.0

    def test_a_blank_week_is_zero(self):
        assert kicker_points(KickerWeek()) == 0.0
        assert not KickerWeek().attempted_anything()

    def test_computed_points_land_near_the_measured_median(self):
        """Measured mean 8.16, median 8.00 across 2,140 kicker weeks."""
        typical = KickerWeek(fg_made_30_39=1, fg_made_40_49=1, pat_made=2)
        assert abs(kicker_points(typical) - KICKER_MEDIAN_POINTS) <= 2.0


class TestSilentZeroGuard:
    """The guard is the point of the module."""

    def test_a_zero_kicker_projection_raises_rather_than_scoring_zero(self):
        with pytest.raises(ScoringDataUnavailableError, match="fantasy_points_ppr"):
            assert_scoreable("K", 0.0, source="nflverse")

    def test_a_zero_defense_projection_raises_with_the_real_reason(self):
        with pytest.raises(ScoringDataUnavailableError, match="no DEF/DST rows"):
            assert_scoreable("DEF", 0.0)

    def test_a_real_kicker_projection_passes(self):
        assert_scoreable("K", 8.0)  # does not raise

    def test_skill_positions_are_not_guarded(self):
        """A genuine zero is plausible for a benched WR and must not raise."""
        assert_scoreable("WR", 0.0)
        assert_scoreable("RB", 0.0)


class TestKickerVariance:
    def test_kickers_have_their_own_fitted_curve(self):
        """Previously they borrowed TE's shape. Kickers are lower variance:
        measured sd 4.60 at mean 8.16, and P(under 1 point) is only 1.7%."""
        assert expected_sd(8.0, "K") == pytest.approx(4.38, abs=0.4)

    def test_kickers_are_a_floor_play_relative_to_a_te(self):
        assert expected_sd(8.0, "K") < expected_sd(8.0, "TE")
