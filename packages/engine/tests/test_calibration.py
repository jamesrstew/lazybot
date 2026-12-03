"""Calibration tests.

The point of this module is to make bad news reachable, so most of these assert
that the bot can be scored as UNHELPFUL when it is.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest

from fantasy_bot.calibration.ledger import (
    DecisionRecord,
    Ledger,
    OutcomeRecord,
    PredictionRecord,
)
from fantasy_bot.calibration.score import (
    score_decisions,
    score_overrides,
    score_probabilities,
    score_projections,
)


def prediction(pid, proj, prob=0.9, week=2):
    return PredictionRecord(
        week=week, player_id=pid, player_name=pid, position="WR",
        projection=proj, play_probability=prob,
    )


def override(pid, *, used, prior, week=2):
    """A player-week where a routine moved the number off the measured prior."""
    return PredictionRecord(
        week=week, player_id=pid, player_name=pid, position="WR",
        projection=10.0, play_probability=used,
        probability_source="routine", routine_confidence="medium",
        prior_probability=prior,
    )


class TestLedger:
    def test_append_only_round_trip(self, tmp_path):
        ledger = Ledger(tmp_path)
        ledger.record_predictions([prediction("a", 10.0), prediction("b", 12.0)])
        assert len(ledger.read("predictions")) == 2

    def test_appends_rather_than_overwrites(self, tmp_path):
        """A calibration record that can be quietly revised is worthless."""
        ledger = Ledger(tmp_path)
        ledger.record_predictions([prediction("a", 10.0)])
        ledger.record_predictions([prediction("b", 11.0)])
        assert len(ledger.read("predictions")) == 2

    def test_missing_file_reads_empty(self, tmp_path):
        assert Ledger(tmp_path).read("outcomes") == []


class TestProjectionScoring:
    def test_measures_error_and_bias(self):
        preds = [prediction("a", 12.0), prediction("b", 8.0)]
        outcomes = [
            asdict(OutcomeRecord(2, {"a": 10.0, "b": 10.0}, {}, 0.0, 0.0)),
        ]
        score = score_projections([asdict(p) for p in preds], outcomes)
        assert score.n == 2
        assert score.mae == pytest.approx(2.0)
        # +2 on one, -2 on the other -> unbiased.
        assert score.bias == pytest.approx(0.0)

    def test_detects_systematic_optimism(self):
        preds = [prediction(f"p{i}", 15.0) for i in range(5)]
        outcomes = [asdict(OutcomeRecord(2, {f"p{i}": 10.0 for i in range(5)}, {}, 0.0, 0.0))]
        assert score_projections([asdict(p) for p in preds], outcomes).bias == pytest.approx(5.0)


class TestProbabilityScoring:
    def test_a_confident_correct_forecaster_beats_the_base_rate(self):
        preds = [prediction(f"p{i}", 10.0, prob=0.95) for i in range(8)]
        preds += [prediction(f"q{i}", 10.0, prob=0.05) for i in range(8)]
        played = {f"p{i}": True for i in range(8)} | {f"q{i}": False for i in range(8)}
        outcomes = [asdict(OutcomeRecord(2, {}, played, 0.0, 0.0))]
        score = score_probabilities([asdict(p) for p in preds], outcomes)
        assert score.beats_baseline

    def test_a_useless_forecaster_does_not_beat_the_base_rate(self):
        """Predicting 0.5 for everyone must be visibly no better than the prior."""
        preds = [prediction(f"p{i}", 10.0, prob=0.5) for i in range(10)]
        played = {f"p{i}": i % 2 == 0 for i in range(10)}
        outcomes = [asdict(OutcomeRecord(2, {}, played, 0.0, 0.0))]
        assert not score_probabilities([asdict(p) for p in preds], outcomes).beats_baseline

    def test_calibration_gap_exposes_optimism(self):
        preds = [prediction(f"p{i}", 10.0, prob=0.9) for i in range(10)]
        played = {f"p{i}": i < 5 for i in range(10)}  # only half played
        outcomes = [asdict(OutcomeRecord(2, {}, played, 0.0, 0.0))]
        score = score_probabilities([asdict(p) for p in preds], outcomes)
        assert score.calibration_gap == pytest.approx(0.4, abs=0.01)


class TestRoutineOverridesAreScoredAgainstThePriorTheyReplaced:
    """The one metric here whose subject is an LLM.

    `availability_shift()` has been logged every week and says only how far
    Claude MOVED a number. Movement is not skill, and availability is the
    largest measured edge in the system, so the routine has to be scored head to
    head against the prior it displaced — not pooled with it.
    """

    def test_a_routine_that_called_an_inactive_beats_the_prior(self):
        # The prior was confident he would play; the routine was not; he did not.
        preds = [override(f"p{i}", used=0.2, prior=0.9) for i in range(4)]
        outcomes = [asdict(OutcomeRecord(2, {}, {f"p{i}": False for i in range(4)}, 0.0, 0.0))]
        score = score_overrides([asdict(p) for p in preds], outcomes)
        assert score.n == 4
        assert score.beats_prior
        assert score.helped == 4 and score.hurt == 0
        assert score.mean_shift == pytest.approx(-0.7)

    def test_a_routine_that_benched_a_healthy_starter_loses_to_the_prior(self):
        """The failure this metric exists to catch, stated as a test."""
        preds = [override(f"p{i}", used=0.3, prior=0.95) for i in range(4)]
        outcomes = [asdict(OutcomeRecord(2, {}, {f"p{i}": True for i in range(4)}, 0.0, 0.0))]
        score = score_overrides([asdict(p) for p in preds], outcomes)
        assert not score.beats_prior
        assert score.hurt == 4
        assert "WORSE than the prior" in score.summary()

    def test_rows_with_no_recorded_prior_are_skipped_not_reconstructed(self):
        """A guessed counterfactual would be scored as fact."""
        stale = PredictionRecord(
            week=2, player_id="p0", player_name="p0", position="WR",
            projection=10.0, play_probability=0.3, probability_source="routine",
        )
        outcomes = [asdict(OutcomeRecord(2, {}, {"p0": True}, 0.0, 0.0))]
        assert score_overrides([asdict(stale)], outcomes).n == 0

    def test_untouched_rows_are_not_counted_as_overrides(self):
        preds = [prediction(f"p{i}", 10.0) for i in range(5)]
        outcomes = [asdict(OutcomeRecord(2, {}, {f"p{i}": True for i in range(5)}, 0.0, 0.0))]
        assert score_overrides([asdict(p) for p in preds], outcomes).n == 0

    def test_a_player_whose_participation_is_unknown_is_not_scored(self):
        """Absent from `actually_played` means unknown, never 'did not play'."""
        preds = [override("p0", used=0.2, prior=0.9)]
        outcomes = [asdict(OutcomeRecord(2, {"p0": 0.0}, {}, 0.0, 0.0))]
        assert score_overrides([asdict(p) for p in preds], outcomes).n == 0

    def test_nothing_to_score_is_a_state_not_a_crash(self):
        assert score_overrides([], []).summary() == "no scored routine overrides yet"


class TestPriorAndRoutineAreSeparable:
    """Pooled, a stale prior and a bad routine produce the same single number."""

    def test_the_prior_is_scored_on_the_rows_no_routine_touched(self):
        preds = [asdict(prediction(f"p{i}", 10.0, prob=0.95)) for i in range(4)]
        preds += [asdict(override(f"q{i}", used=0.1, prior=0.9)) for i in range(4)]
        played = {f"p{i}": True for i in range(4)} | {f"q{i}": True for i in range(4)}
        outcomes = [asdict(OutcomeRecord(2, {}, played, 0.0, 0.0))]

        pooled = score_probabilities(preds, outcomes)
        prior_only = score_probabilities(preds, outcomes, source="prior")
        routine_only = score_probabilities(preds, outcomes, source="routine")

        assert pooled.n == 8
        assert prior_only.n == 4 and routine_only.n == 4
        # The prior was nearly right and the routine was badly wrong. Pooling
        # splits the difference and indicts neither.
        assert prior_only.brier < pooled.brier < routine_only.brier


class TestDecisionScoring:
    def _decision(self, recommended, current, week=2):
        record = DecisionRecord(
            week=week, recommended_ids=recommended, current_ids=current,
            recommended_projection=0.0, current_projection=0.0,
            opponent_projection=100.0, win_probability=0.5,
        )
        return asdict(record)

    def test_a_good_change_is_credited(self):
        decisions = [self._decision(["a"], ["b"])]
        outcomes = [asdict(OutcomeRecord(2, {"a": 20.0, "b": 5.0}, {}, 0.0, 100.0))]
        score = score_decisions(decisions, outcomes)
        assert score.points_gained == pytest.approx(15.0)
        assert score.weeks_helped == 1
        assert score.worth_running

    def test_a_bad_change_is_recorded_as_a_loss(self):
        """The bot must be scoreable as harmful, or the scoreboard is decoration."""
        decisions = [self._decision(["a"], ["b"])]
        outcomes = [asdict(OutcomeRecord(2, {"a": 3.0, "b": 18.0}, {}, 0.0, 100.0))]
        score = score_decisions(decisions, outcomes)
        assert score.points_gained == pytest.approx(-15.0)
        assert score.weeks_hurt == 1
        assert not score.worth_running

    def test_counts_wins_actually_swung_not_just_points(self):
        """Points are the proxy; results are the thing."""
        decisions = [self._decision(["a"], ["b"])]
        # Recommended clears the opponent's 100; current does not.
        outcomes = [asdict(OutcomeRecord(2, {"a": 105.0, "b": 95.0}, {}, 0.0, 100.0))]
        assert score_decisions(decisions, outcomes).wins_swung == 1

    def test_a_change_that_cost_a_win_is_negative(self):
        decisions = [self._decision(["a"], ["b"])]
        outcomes = [asdict(OutcomeRecord(2, {"a": 95.0, "b": 105.0}, {}, 0.0, 100.0))]
        assert score_decisions(decisions, outcomes).wins_swung == -1

    def test_weeks_with_no_change_are_not_scored(self):
        decisions = [self._decision(["a"], ["a"])]
        outcomes = [asdict(OutcomeRecord(2, {"a": 10.0}, {}, 0.0, 100.0))]
        score = score_decisions(decisions, outcomes)
        assert score.changes_recommended == 0
        assert "nothing to score" in score.summary()


class TestTwoJobsRecordingTheSameWeek:
    """friday-lineup and sunday-sweep both run run_weekly_lineup, which calls
    _record unconditionally, so every NFL week reaches the ledger twice.

    Before the scorers deduped, every total was exactly 2x reality -- including
    points_gained, which drives worth_running, which is the verdict gating write
    access. Worse: the Sunday sweep exists to SUPERSEDE Friday once inactives
    publish, so when the two differ both were scored against the same outcome,
    crediting a recommendation that was never in force at kickoff.
    """

    def _outcome(self):
        return asdict(
            OutcomeRecord(2, {"a": 20.0, "b": 5.0}, {"a": True, "b": True}, 100.0, 90.0)
        )

    def test_a_week_recorded_twice_scores_once(self, tmp_path):
        ledger = Ledger(tmp_path)
        rows = [prediction("a", 12.0), prediction("b", 8.0)]
        ledger.record_predictions(rows)
        ledger.record_predictions(rows)  # the Sunday sweep
        assert len(ledger.read("predictions")) == 4  # append-only, as designed

        score = score_projections(ledger.read("predictions"), [self._outcome()])
        assert score.n == 2, "player-weeks, not prediction rows"

    def test_a_decision_recorded_twice_counts_one_change(self, tmp_path):
        ledger = Ledger(tmp_path)
        row = DecisionRecord(
            week=2, recommended_ids=["a"], current_ids=["b"],
            recommended_projection=12.0, current_projection=8.0,
            opponent_projection=90.0, win_probability=0.5,
        )
        ledger.record_decision(row)
        ledger.record_decision(row)

        score = score_decisions(ledger.read("decisions"), [self._outcome()])
        assert score.changes_recommended == 1
        assert score.points_gained == pytest.approx(15.0)

    def test_the_later_decision_wins_when_they_differ(self, tmp_path):
        """The Sunday sweep supersedes Friday. Only the one that stood is scored."""
        ledger = Ledger(tmp_path)
        ledger.record_decision(
            DecisionRecord(
                week=2, recommended_ids=["b"], current_ids=["a"],  # would have LOST
                recommended_projection=8.0, current_projection=12.0,
                opponent_projection=90.0, win_probability=0.5, recorded_at=1.0,
            )
        )
        ledger.record_decision(
            DecisionRecord(
                week=2, recommended_ids=["a"], current_ids=["b"],  # actually stood
                recommended_projection=12.0, current_projection=8.0,
                opponent_projection=90.0, win_probability=0.5, recorded_at=2.0,
            )
        )

        score = score_decisions(ledger.read("decisions"), [self._outcome()])
        assert score.changes_recommended == 1
        # Sunday's call gained +15. Friday's superseded one would have lost 15;
        # scoring both nets zero and hides that the bot was right.
        assert score.points_gained == pytest.approx(15.0)
        assert score.weeks_helped == 1
        assert score.weeks_hurt == 0


class TestOverrideVerdictIsEarned:
    """'Switch the routine off' is the strongest editorial this system makes,
    about its largest measured edge. It must not fire on one observation."""

    def _score(self, used, prior, played, week=2):
        preds = [
            asdict(override(f"p{i}", used=u, prior=pr, week=week))
            for i, (u, pr) in enumerate(zip(used, prior, strict=True))
        ]
        outcomes = [
            asdict(
                OutcomeRecord(
                    week,
                    {f"p{i}": 10.0 for i in range(len(used))},
                    {f"p{i}": p for i, p in enumerate(played)},
                    0.0, 0.0,
                )
            )
        ]
        return score_overrides(preds, outcomes)

    def test_a_single_wrong_call_is_not_a_verdict(self):
        score = self._score(used=[0.2], prior=[0.9], played=[True])
        assert score.n == 1
        assert not score.beats_prior          # the routine WAS worse on this row
        assert not score.comparable           # ...but one row proves nothing
        assert "no verdict yet" in score.summary()

    def test_an_exact_tie_is_not_branded_worse(self):
        """A tie was reported 'WORSE than the prior' on the same line that said
        helped 0, hurt 0."""
        score = self._score(used=[0.9, 0.9], prior=[0.9, 0.9], played=[True, True])
        assert score.brier == score.prior_brier
        assert not score.comparable
        assert "identical to the prior" in score.summary()
        assert "WORSE" not in score.summary()

    def test_a_consistently_wrong_routine_does_reach_a_verdict(self):
        """The guard must not make the conclusion unreachable -- that would be a
        refusal that cannot stop refusing."""
        score = self._score(used=[0.1] * 5, prior=[0.9] * 5, played=[True] * 5)
        assert score.n == 5
        assert not score.beats_prior
        assert score.comparable, "5 unanimous rows clears p<0.10"
        assert "WORSE than the prior" in score.summary()

    def test_the_sign_test_floor_is_where_the_math_puts_it(self):
        """0.5**3 = 0.125 > 0.10 > 0.0625 = 0.5**4, so three unanimous rows
        cannot reach a verdict and four can. No asserted n floor (D7)."""
        three = self._score(used=[0.1] * 3, prior=[0.9] * 3, played=[True] * 3)
        four = self._score(used=[0.1] * 4, prior=[0.9] * 4, played=[True] * 4)
        assert not three.comparable
        assert four.comparable
