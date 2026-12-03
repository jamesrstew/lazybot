"""Season phase tests.

These encode the league's real calendar: playoffs Weeks 15-17, trade deadline
November 28 which falls in Week 12, 8 of 12 teams qualifying.

The assertions are mostly about MONOTONICITY rather than exact constants. The
numbers are judgment calls and should be tunable; the shape is not. Queue
position must get cheaper as the season ends, and December must matter more as
it approaches, or the phase model is not doing anything.
"""

from __future__ import annotations

from fantasy_bot.decide.strategy import (
    FIRST_PLAYOFF_WEEK,
    TRADE_DEADLINE_WEEK,
    Phase,
    describe_calendar,
    is_playoff_week,
    phase_for,
    posture_for,
    weeks_until_playoffs,
)


class TestPhases:
    def test_the_calendar_maps_to_the_real_league(self):
        assert phase_for(1) is Phase.EARLY
        assert phase_for(8) is Phase.CHURN
        assert phase_for(TRADE_DEADLINE_WEEK) is Phase.DEADLINE
        assert phase_for(13) is Phase.POSITIONING
        assert phase_for(FIRST_PLAYOFF_WEEK) is Phase.PLAYOFFS
        assert phase_for(17) is Phase.PLAYOFFS

    def test_playoff_weeks_are_identified(self):
        assert not is_playoff_week(14)
        assert all(is_playoff_week(w) for w in (15, 16, 17))

    def test_weeks_until_playoffs_never_goes_negative(self):
        assert weeks_until_playoffs(2) == 13
        assert weeks_until_playoffs(17) == 0


class TestPostureShape:
    """Monotonicity is the contract; the constants are tunable."""

    def test_queue_position_gets_cheaper_as_the_season_ends(self):
        bars = [posture_for(w).waiver_bar_multiplier for w in (2, 8, 12, 13, 15)]
        assert bars == sorted(bars, reverse=True)
        # In the playoffs there is nothing left to save it for.
        assert posture_for(15).waiver_bar_multiplier < 0.5

    def test_december_matters_more_as_it_approaches(self):
        weights = [posture_for(w).playoff_weight for w in (2, 8, 12, 13)]
        assert weights == sorted(weights)

    def test_stashing_stops_once_a_stash_cannot_return_in_time(self):
        assert posture_for(8).stash_worthwhile
        assert not posture_for(13).stash_worthwhile
        assert not posture_for(15).stash_worthwhile

    def test_trades_close_after_the_deadline(self):
        assert posture_for(TRADE_DEADLINE_WEEK).trades_open
        assert not posture_for(TRADE_DEADLINE_WEEK + 1).trades_open

    def test_the_early_bar_no_longer_charges_a_premium(self):
        """Weeks 1-4 used to sit at 1.3x on the theory that the best targets of
        the year had not emerged yet. Measured on 2022-2025 the opposite is
        true: the best available add is worth about +9 points a game in Weeks
        2-3, more than in any later week, so there is nothing to save for."""
        assert posture_for(2).waiver_bar_multiplier <= 1.0
        assert posture_for(2).waiver_bar_multiplier == posture_for(7).waiver_bar_multiplier


class TestReasoningTravelsWithTheNumbers:
    def test_every_phase_explains_itself(self):
        for week in (2, 8, 12, 13, 16):
            posture = posture_for(week)
            assert len(posture.headline) > 10
            assert len(posture.rationale) > 100

    def test_the_early_rationale_cites_the_measured_result(self):
        assert "4.85" in posture_for(2).rationale


class TestCalendarDescription:
    def test_deadline_week_is_not_described_as_passed(self):
        """Off-by-one: Week 12 IS the deadline, not after it."""
        assert "THIS WEEK" in describe_calendar(TRADE_DEADLINE_WEEK)
        assert "passed" in describe_calendar(TRADE_DEADLINE_WEEK + 1)

    def test_playoff_rounds_are_numbered(self):
        assert "ROUND 1 of 3" in describe_calendar(15)
        assert "ROUND 3 of 3" in describe_calendar(17)
