"""Availability tests.

These encode measured rates from nflverse 2022-2025. They are assertions about
the world, not about taste — if one fails after a refit, the constant changed and
someone should look at why.
"""

from __future__ import annotations

import pytest

from fantasy_bot.projections.availability import (
    Designation,
    Practice,
    effective_multiplier,
    parse_designation,
    parse_practice,
    play_probability,
    reconcile_play_probability,
)


class TestMeasuredRates:
    def test_doubtful_means_out(self):
        """0.8% over 118 starter-weeks. Treating Doubtful as a coin flip is one
        of the most expensive mistakes available."""
        assert play_probability(Designation.DOUBTFUL) <= 0.02

    def test_out_and_ir_are_zero(self):
        assert play_probability(Designation.OUT) == 0.0
        assert play_probability(Designation.IR) == 0.0

    def test_practice_status_dominates_the_designation(self):
        """The whole point: Questionable alone is nearly uninformative, spanning
        51% to 85.5% once practice status is known."""
        full = play_probability(Designation.QUESTIONABLE, Practice.FULL)
        limited = play_probability(Designation.QUESTIONABLE, Practice.LIMITED)
        dnp = play_probability(Designation.QUESTIONABLE, Practice.DNP)
        assert full > limited > dnp
        assert full - dnp > 0.3

    def test_questionable_dnp_is_a_coin_flip_not_a_write_off(self):
        """An earlier hand-written prompt guessed 0.25-0.45 for DNP-Friday.
        Measured is 0.51 — the guess would have benched too many players."""
        assert play_probability(Designation.QUESTIONABLE, Practice.DNP) == pytest.approx(
            0.51, abs=0.02
        )

    def test_healthy_baseline_is_high_but_not_one(self):
        p = play_probability(Designation.NONE)
        assert 0.88 < p < 0.96

    def test_unknown_practice_falls_back_to_the_overall_rate(self):
        assert play_probability(Designation.QUESTIONABLE, Practice.UNKNOWN) == pytest.approx(
            0.681, abs=0.01
        )


class TestPlayingHurt:
    def test_questionable_players_are_discounted_when_they_play(self):
        assert effective_multiplier(Designation.QUESTIONABLE) == pytest.approx(0.85)

    def test_healthy_players_are_not_discounted(self):
        assert effective_multiplier(Designation.NONE) == 1.0

    def test_out_players_are_not_double_counted(self):
        """Availability already zeroes them; a multiplier here too would be
        double-counting."""
        assert effective_multiplier(Designation.OUT) == 1.0


class TestParsing:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Q", Designation.QUESTIONABLE),
            ("Questionable", Designation.QUESTIONABLE),
            ("game-time decision", Designation.QUESTIONABLE),
            ("D", Designation.DOUBTFUL),
            ("Out", Designation.OUT),
            ("IR", Designation.IR),
            ("injured reserve", Designation.IR),
            ("PUP", Designation.IR),
            # Yahoo's reserve-list suffixes, readable since the injury markup is.
            ("IR-R", Designation.IR),
            ("PUP-R", Designation.IR),
            ("PUP-P", Designation.IR),
            ("NFI", Designation.IR),
            # The rest of Yahoo's status legend: none of them plays.
            ("NA", Designation.OUT),
            ("SUSP", Designation.OUT),
            ("COVID-19", Designation.OUT),
            ("CEL", Designation.OUT),
            ("DNR", Designation.OUT),
            ("EX", Designation.OUT),
            ("RET", Designation.OUT),
            ("NFI-A", Designation.OUT),
            ("NFI-R", Designation.IR),
            ("", Designation.NONE),
            (None, Designation.NONE),
            ("probable", Designation.NONE),
        ],
    )
    def test_designation_spellings(self, raw, expected):
        assert parse_designation(raw) is expected

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Full Participation in Practice", Practice.FULL),
            ("Limited Participation in Practice", Practice.LIMITED),
            ("Did Not Participate In Practice", Practice.DNP),
            ("DNP", Practice.DNP),
            (None, Practice.UNKNOWN),
        ],
    )
    def test_practice_spellings(self, raw, expected):
        assert parse_practice(raw) is expected


class TestOrdering:
    def test_probability_is_monotonic_in_severity(self):
        assert (
            play_probability(Designation.NONE)
            > play_probability(Designation.QUESTIONABLE)
            > play_probability(Designation.DOUBTFUL)
            > play_probability(Designation.OUT) - 1e-9
        )


class TestOverrideReconciliation:
    """A routine's estimate is blended with the measured prior, never substituted.

    Before this, `play_probability_override` won outright, so one miscalibrated
    run could move the highest-value input in the system to an arbitrary value.
    """

    def test_no_override_leaves_the_prior_untouched(self):
        value, shift = reconcile_play_probability(prior=0.51, override=None)
        assert value == 0.51
        assert shift == 0.0

    def test_confidence_controls_how_far_the_override_moves_things(self):
        low, _ = reconcile_play_probability(prior=0.51, override=0.10, confidence="low")
        med, _ = reconcile_play_probability(prior=0.51, override=0.10, confidence="medium")
        high, _ = reconcile_play_probability(prior=0.51, override=0.10, confidence="high")
        assert 0.51 > low > med > high > 0.10

    def test_the_prior_always_keeps_a_vote(self):
        """Even at high confidence the base rate is not fully discarded — it is
        the better estimate whenever the routine is wrong."""
        value, _ = reconcile_play_probability(prior=0.51, override=0.0, confidence="high")
        assert value > 0.0

    def test_shift_is_reported_for_calibration(self):
        _, shift = reconcile_play_probability(prior=0.51, override=0.10, confidence="high")
        assert shift == pytest.approx(-0.307, abs=0.01)

    def test_an_out_of_range_override_is_clamped_before_blending(self):
        value, _ = reconcile_play_probability(prior=0.5, override=5.0, confidence="high")
        assert value <= 1.0

    def test_unknown_confidence_falls_back_to_medium(self):
        odd, _ = reconcile_play_probability(prior=0.5, override=0.1, confidence="banana")
        med, _ = reconcile_play_probability(prior=0.5, override=0.1, confidence="medium")
        assert odd == med
