"""Scoring the ledger. The honest scoreboard.

Deliberately written to make bad news visible. Every metric here has a stated
baseline to beat, because a number with no comparison is a number that can
always be spun:

  projection MAE      -> beat Yahoo's own projection, which we consume for free
  play-probability    -> beat the measured base rate (Brier of the prior alone)
  routine overrides   -> beat the measured prior the routine displaced
  decisions           -> beat doing nothing, i.e. the lineup already set

The routine line is scored apart from the engine's own priors on purpose. They
fail independently — a prior can go stale while the routine is fine, and a
routine can hallucinate while the prior is fine — and pooling them into one
Brier score makes both invisible. It is also the only metric here whose subject
is an LLM, which is exactly the input D1 says must never be trusted unchecked.

A week where the bot recommended a change and the change LOST is recorded as a
loss. If the running totals say the bot is not adding anything, the correct
response is to turn it off, and this file exists to make that conclusion
reachable rather than arguable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ProjectionScore:
    n: int
    mae: float
    rmse: float
    bias: float  # positive = we project too high

    def summary(self) -> str:
        direction = "high" if self.bias > 0 else "low"
        return (
            f"{self.n} player-weeks · MAE {self.mae:.2f} · RMSE {self.rmse:.2f} · "
            f"runs {abs(self.bias):.2f} {direction}"
        )


@dataclass(frozen=True, slots=True)
class ProbabilityScore:
    n: int
    brier: float
    # Brier of always predicting the base rate. Beating this is the bar.
    baseline_brier: float
    mean_predicted: float
    actual_rate: float

    @property
    def beats_baseline(self) -> bool:
        return self.brier < self.baseline_brier

    @property
    def comparable(self) -> bool:
        """Whether the baseline is a real bar or an artifact of too little data.

        The baseline is the Brier of predicting the OBSERVED base rate, fitted
        on the same sample it is scored against. When everyone in the sample
        played — which is the usual case for one week of fourteen players — the
        observed rate is 1.0, its Brier is exactly 0.0, and nothing can beat it.
        A verdict drawn from that says nothing about the model and everything
        about n, and the first scorecard the user ever sees would announce that
        the play-probability model is "WORSE than base rate."

        D6 in AGENTS.md is the general form of this: choosing and scoring on the
        same draw measures nothing. Here it cannot be fixed by holding data out,
        only by waiting for some, so the number is withheld until there is
        enough to mean something.
        """
        return self.n > 0 and self.baseline_brier > 0.0 and self.actual_rate not in (0.0, 1.0)

    @property
    def calibration_gap(self) -> float:
        """Positive means we are systematically optimistic about players suiting up."""
        return self.mean_predicted - self.actual_rate

    def summary(self) -> str:
        if self.n == 0:
            return "no scored predictions yet"
        if not self.comparable:
            return (
                f"{self.n} predictions · Brier {self.brier:.4f} · no verdict yet: "
                f"{self.actual_rate:.0%} of them played, so predicting the base "
                f"rate is unbeatable by construction"
            )
        verdict = "better than base rate" if self.beats_baseline else "WORSE than base rate"
        return (
            f"{self.n} predictions · Brier {self.brier:.4f} vs baseline "
            f"{self.baseline_brier:.4f} ({verdict}) · predicted "
            f"{self.mean_predicted:.1%} played, actual {self.actual_rate:.1%}"
        )


@dataclass(frozen=True, slots=True)
class DecisionScore:
    weeks: int
    changes_recommended: int
    points_gained: float
    weeks_helped: int
    weeks_hurt: int
    wins_swung: int  # changes that flipped a loss to a win, or the reverse
    # Weeks where a change WAS recommended but could not be scored, because a
    # player in one of the two lineups is missing from the outcome. Counted
    # rather than folded into "no changes": the summary is the one line that
    # answers "is this worth running", and a week nobody could score is not the
    # same fact as a week where the bot had nothing to say.
    unscorable: int = 0

    @property
    def worth_running(self) -> bool:
        return self.points_gained > 0

    def summary(self) -> str:
        unscored = f" · {self.unscorable} not scorable" if self.unscorable else ""
        if self.changes_recommended == 0:
            return (
                f"{self.weeks} weeks · no changes could be scored{unscored}"
                if self.unscorable
                else f"{self.weeks} weeks · no changes recommended · nothing to score"
            )
        return (
            f"{self.weeks} weeks · {self.changes_recommended} changes · "
            f"{self.points_gained:+.1f} points · helped {self.weeks_helped}, "
            f"hurt {self.weeks_hurt} · {self.wins_swung:+d} wins swung{unscored}"
        )


@dataclass(frozen=True, slots=True)
class OverrideScore:
    """Was the routine right, or just loud?

    `availability_shift()` has been logged every week since the judgment layer
    was wired up, and it answers only how far Claude MOVED a number. Movement is
    not skill. This is the other half: on the same player-weeks, the blended
    number the engine actually used, scored head to head against the measured
    prior it displaced.

    Availability is the largest measured edge in this system (+6.1pp of win
    probability on a doubtful starter) and an LLM feeds it. It is therefore the
    one input where an unmeasured routine can do real damage, and the only one
    where "turn the routine off" needs to be a reachable conclusion.

    This is a fair comparison rather than a D6 violation: two forecasts of the
    same events, neither of them chosen using the outcome. What would be
    in-sample is picking the winner per week and reporting only that.
    """

    n: int
    brier: float  # the blended number the engine used
    prior_brier: float  # the measured prior the routine displaced
    # Signed mean movement. Persistently positive means the routine is
    # systematically more optimistic about players suiting up than the prior.
    mean_shift: float
    helped: int
    hurt: int

    @property
    def beats_prior(self) -> bool:
        return self.brier < self.prior_brier

    @property
    def sign_test_p(self) -> float:
        """One-sided sign test on helped vs hurt. 1.0 when there is nothing to test.

        `helped` and `hurt` are already a paired comparison of the same events:
        for each override, did the blended number beat the prior it displaced.
        Under the null that the routine is no better than the prior, each is a
        fair coin, so the probability of seeing at least this lopsided a split is
        the binomial tail.

        Ties count toward neither bucket (both comparisons at `_override_rows`
        are strict), which is correct here — a row where the routine matched the
        prior exactly is evidence for neither.
        """
        trials = self.helped + self.hurt
        if trials == 0:
            return 1.0
        wins = max(self.helped, self.hurt)
        tail = sum(math.comb(trials, k) for k in range(wins, trials + 1))
        return tail / float(2**trials)

    @property
    def comparable(self) -> bool:
        """Whether a verdict is earned, mirroring ProbabilityScore.comparable.

        This is the one metric in the file whose whole purpose is to make "turn
        the routine off" a reachable conclusion — about availability, the largest
        measured edge in the system (+6.1pp of win probability on a doubtful
        starter). Making that conclusion reachable on one observation makes it
        wrong, and a recommendation that is wrong the first few times it fires is
        one that gets ignored the time it is right.

        Before this, `beats_prior` alone decided it, so a routine that touched a
        single player and got that one call wrong told the user to disable the
        highest-value input in the system. An exact tie was branded "WORSE than
        the prior" on the same line that reported `helped 0, hurt 0`.

        No arbitrary n floor is asserted (D7): the threshold falls out of the
        test. A unanimous split needs four overrides before it can clear p<0.10
        at all, since 0.5**3 = 0.125 > 0.10 > 0.0625 = 0.5**4.
        """
        return self.brier != self.prior_brier and self.sign_test_p < 0.10

    def summary(self) -> str:
        if self.n == 0:
            return "no scored routine overrides yet"
        if self.brier == self.prior_brier:
            return (
                f"{self.n} overrides · Brier {self.brier:.4f}, identical to the "
                f"prior · the routine moved nothing measurable"
            )
        if not self.comparable:
            leaning = "better" if self.beats_prior else "worse"
            return (
                f"{self.n} overrides · Brier {self.brier:.4f} vs prior "
                f"{self.prior_brier:.4f} · leaning {leaning}, but no verdict yet: "
                f"helped {self.helped}, hurt {self.hurt} is not yet separable from "
                f"chance (sign test p={self.sign_test_p:.2f})"
            )
        verdict = "better than the prior" if self.beats_prior else "WORSE than the prior"
        return (
            f"{self.n} overrides · Brier {self.brier:.4f} vs prior "
            f"{self.prior_brier:.4f} ({verdict}, sign test p={self.sign_test_p:.2f}) · "
            f"moved {self.mean_shift:+.3f} on average · helped {self.helped}, "
            f"hurt {self.hurt}"
        )


def _played_lookup(outcomes: list[dict]) -> dict[int, dict]:
    return {o["week"]: o["actually_played"] for o in outcomes}


def latest_per(rows: list[dict], key) -> list[dict]:
    """Collapse an append-only log to the most recent row per key.

    The ledger is append-only and TWO scheduled jobs record the same NFL week:
    friday-lineup and sunday-sweep both run `run_weekly_lineup`, which calls
    `_record` unconditionally. So every week arrives here twice.

    Double-counting is the smaller half of the problem. The Sunday sweep exists
    to SUPERSEDE Friday's recommendation once inactives publish, so when the two
    differ, scoring both credits or debits a decision that was never in force at
    kickoff. Only the last one stood, so only the last one is scored.

    This matters more than the arithmetic suggests: `points_gained` drives
    `DecisionScore.worth_running`, which is what tells the user whether following
    this bot is better than leaving his lineup alone — and that verdict is the
    gate on ever giving it write access.

    Ties on `recorded_at` keep the later row in file order, which is the later
    write.
    """
    best: dict = {}
    for row in rows:
        k = key(row)
        previous = best.get(k)
        if previous is None or row.get("recorded_at", 0.0) >= previous.get("recorded_at", 0.0):
            best[k] = row
    return list(best.values())


def _one_per_player_week(predictions: list[dict]) -> list[dict]:
    return latest_per(predictions, lambda p: (p.get("week"), p.get("player_id")))


def score_projections(predictions: list[dict], outcomes: list[dict]) -> ProjectionScore:
    predictions = _one_per_player_week(predictions)
    actuals = {o["week"]: o["actual_points"] for o in outcomes}
    errors = [
        p["projection"] - actuals[p["week"]][p["player_id"]]
        for p in predictions
        if p["week"] in actuals and p["player_id"] in actuals[p["week"]]
    ]
    if not errors:
        return ProjectionScore(0, 0.0, 0.0, 0.0)
    arr = np.array(errors)
    return ProjectionScore(
        n=len(arr),
        mae=float(np.abs(arr).mean()),
        rmse=float(np.sqrt((arr**2).mean())),
        bias=float(arr.mean()),
    )


def score_probabilities(
    predictions: list[dict], outcomes: list[dict], *, source: str | None = None
) -> ProbabilityScore:
    """Brier score for the play probabilities, optionally for one source only.

    `source="prior"` scores the engine's own measured priors on the weeks no
    routine touched, which is the only way to tell a drifting prior from a bad
    routine. Pooling them hides both: a routine that is reliably wrong and a
    prior that has gone stale produce the same single number.

    A player-week is only scorable when the outcome records whether he actually
    played. `actually_played` deliberately omits anyone whose participation
    could not be read, so those rows drop out here rather than being scored as
    "did not play" — which is the distinction the whole availability model
    rests on.
    """
    predictions = _one_per_player_week(predictions)
    played = _played_lookup(outcomes)
    pairs = [
        (p["play_probability"], 1.0 if played[p["week"]][p["player_id"]] else 0.0)
        for p in predictions
        if p["week"] in played
        and p["player_id"] in played[p["week"]]
        and (source is None or p.get("probability_source", "prior") == source)
    ]
    if not pairs:
        return ProbabilityScore(0, 0.0, 0.0, 0.0, 0.0)

    predicted = np.array([p for p, _ in pairs])
    actual = np.array([a for _, a in pairs])
    base_rate = float(actual.mean())
    return ProbabilityScore(
        n=len(pairs),
        brier=float(((predicted - actual) ** 2).mean()),
        # Predicting the observed base rate for everyone. Any real signal beats it.
        baseline_brier=float(((base_rate - actual) ** 2).mean()),
        mean_predicted=float(predicted.mean()),
        actual_rate=base_rate,
    )


def score_overrides(predictions: list[dict], outcomes: list[dict]) -> OverrideScore:
    """Score the routine's availability calls against the prior they displaced.

    Only rows that carry BOTH numbers are scored. A prediction written before
    `prior_probability` existed, or one where the routine's override was
    rejected outright by the designation guard so nothing was displaced, is
    skipped rather than reconstructed — a guessed counterfactual would be scored
    as fact, and this metric exists precisely to stop an unverified number being
    treated as a verified one.
    """
    predictions = _one_per_player_week(predictions)
    played = _played_lookup(outcomes)
    rows = [
        (float(p["play_probability"]), float(p["prior_probability"]),
         1.0 if played[p["week"]][p["player_id"]] else 0.0)
        for p in predictions
        if p.get("probability_source") == "routine"
        and p.get("prior_probability") is not None
        and p["week"] in played
        and p["player_id"] in played[p["week"]]
    ]
    if not rows:
        return OverrideScore(0, 0.0, 0.0, 0.0, 0, 0)

    used = np.array([r[0] for r in rows])
    prior = np.array([r[1] for r in rows])
    actual = np.array([r[2] for r in rows])
    used_error = (used - actual) ** 2
    prior_error = (prior - actual) ** 2
    return OverrideScore(
        n=len(rows),
        brier=float(used_error.mean()),
        prior_brier=float(prior_error.mean()),
        mean_shift=float((used - prior).mean()),
        helped=int((used_error < prior_error).sum()),
        hurt=int((used_error > prior_error).sum()),
    )


def score_decisions(decisions: list[dict], outcomes: list[dict]) -> DecisionScore:
    decisions = latest_per(decisions, lambda row: row.get("week"))
    by_week = {o["week"]: o for o in outcomes}
    gained = 0.0
    helped = hurt = changes = swung = unscorable = 0

    for decision in decisions:
        outcome = by_week.get(decision["week"])
        if outcome is None:
            continue
        recommended = set(decision["recommended_ids"])
        current = set(decision["current_ids"])
        if recommended == current:
            continue

        points = outcome["actual_points"]
        # Realized points come from the roster page for that week, so a player
        # dropped before it was read is simply absent. Treating absent as 0.0
        # would silently score him as a zero and bias the comparison toward
        # whichever lineup did NOT contain him. An incomplete week is not
        # scored at all; the ledger keeps the decision for a later re-run.
        if not (recommended | current) <= points.keys():
            unscorable += 1
            continue

        changes += 1
        rec_total = sum(points.get(pid, 0.0) for pid in recommended)
        cur_total = sum(points.get(pid, 0.0) for pid in current)
        delta = rec_total - cur_total
        gained += delta
        helped += delta > 0
        hurt += delta < 0

        # Did following the advice change the RESULT, not just the score?
        opponent = outcome["opponent_actual_total"]
        if (rec_total > opponent) != (cur_total > opponent):
            swung += 1 if rec_total > opponent else -1

    return DecisionScore(
        weeks=len(by_week),
        changes_recommended=changes,
        points_gained=gained,
        weeks_helped=helped,
        weeks_hurt=hurt,
        wins_swung=swung,
        unscorable=unscorable,
    )
