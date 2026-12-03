"""Guards on what a routine may submit.

Confidence-weighted shrinkage narrows the blast radius of a bad submission but
does not remove it: a hallucinated play_probability of 0.0 on a healthy,
undesignated 20-point receiver still lands at 0.23 after 75% shrinkage — low
enough to bench him outright, unsupervised, at a measured 6-8pp of win
probability.

The schema's guarantee that a bad run degrades to "no adjustment" rather than to
a wrong one did not hold for that case, because the submission is well-formed.
These tests are that guarantee.
"""

from __future__ import annotations

import pydantic
import pytest

from fantasy_bot.routines_io.schemas import (
    UsageAdjustment,
    UsageAdjustmentSubmission,
    validate_against_roster,
)


def adjustment(**overrides):
    base = dict(
        player_key="461.p.1",
        player_name="Some Player",
        confidence="high",
        rationale="A specific and sufficiently long rationale describing what was reported.",
        sources=["team injury report"],
    )
    base.update(overrides)
    return UsageAdjustment(**base)


class TestSourcesAreMandatory:
    def test_an_unsourced_submission_is_rejected_at_parse_time(self):
        """The prompt has always said never submit a number you cannot attribute.
        Until now the contract did not enforce it."""
        with pytest.raises(pydantic.ValidationError):
            UsageAdjustment(
                player_key="a", player_name="X", play_probability=0.3, confidence="high",
                rationale="Beat writer says he looked limited in warmups this morning.",
            )

    def test_one_source_is_enough(self):
        assert adjustment(play_probability=0.4).sources == ["team injury report"]


class TestCannotInventAnInjury:
    """The catastrophic path."""

    def _submission(self, **kw):
        return UsageAdjustmentSubmission(week=3, adjustments=[adjustment(**kw)])

    def test_low_probability_on_an_undesignated_player_is_rejected(self):
        problems = validate_against_roster(
            self._submission(play_probability=0.0, player_name="Healthy Star"),
            {"461.p.1": "none"},
        )
        assert problems
        assert "no injury designation" in problems[0]

    def test_the_shrunk_value_would_still_have_benched_him(self):
        """Documents why parse-level shrinkage was not sufficient on its own."""
        from fantasy_bot.projections.availability import reconcile_play_probability

        value, _ = reconcile_play_probability(prior=0.924, override=0.0, confidence="high")
        assert value < 0.25  # low enough to bench a healthy starter

    @pytest.mark.parametrize(
        ("submitted", "served"), [("470.p.1", "1"), ("1", "470.p.1"), ("461.p.1", "1")]
    )
    def test_the_key_form_does_not_decide_the_designation(self, submitted, served):
        """The route serves bare ids; a routine may write `470.p.<id>`. Compared
        raw, a Questionable player's discount read as an invented injury and
        422'd the whole submission -- and an Out player's guard did not fire."""
        questionable = validate_against_roster(
            UsageAdjustmentSubmission(
                week=3, adjustments=[adjustment(player_key=submitted, play_probability=0.4)]
            ),
            {served: "questionable"},
        )
        assert questionable == []

        ruled_out = validate_against_roster(
            UsageAdjustmentSubmission(
                week=3, adjustments=[adjustment(player_key=submitted, play_probability=0.9)]
            ),
            {served: "out"},
        )
        assert ruled_out, "the Out guard must still see him"

    def test_a_mild_adjustment_on_an_undesignated_player_is_allowed(self):
        """Not every move on a healthy player is an invention — a coach resting a
        starter is real, and 0.85+ leaves room to say so."""
        assert (
            validate_against_roster(
                self._submission(play_probability=0.88), {"461.p.1": "none"}
            )
            == []
        )

    def test_moving_within_a_designation_band_is_allowed(self):
        assert (
            validate_against_roster(
                self._submission(play_probability=0.25), {"461.p.1": "questionable"}
            )
            == []
        )


class TestCannotResurrectARuledOutPlayer:
    def _submission(self, prob):
        return UsageAdjustmentSubmission(
            week=3, adjustments=[adjustment(play_probability=prob)]
        )

    @pytest.mark.parametrize("designation", ["out", "ir"])
    def test_high_probability_on_a_ruled_out_player_is_rejected(self, designation):
        problems = validate_against_roster(self._submission(0.6), {"461.p.1": designation})
        assert problems
        assert designation.upper() in problems[0]

    def test_confirming_a_ruled_out_player_is_allowed(self):
        assert validate_against_roster(self._submission(0.0), {"461.p.1": "out"}) == []


class TestValidationUsesEngineDataNotRoutineClaims:
    def test_an_unknown_player_defaults_to_undesignated(self):
        """A routine cannot dodge the check by submitting a player the engine did
        not serve — absence is treated as no designation, the strictest band."""
        submission = UsageAdjustmentSubmission(
            week=3, adjustments=[adjustment(play_probability=0.1, player_key="461.p.unknown")]
        )
        assert validate_against_roster(submission, {}) != []

    def test_volume_only_adjustments_are_unaffected(self):
        submission = UsageAdjustmentSubmission(
            week=3, adjustments=[adjustment(volume_multiplier=0.5)]
        )
        assert validate_against_roster(submission, {"461.p.1": "none"}) == []
