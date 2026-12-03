"""The prompts must describe the contract the engine actually enforces.

Two separate failures motivate this file, and both are the same shape: prose and
code drifting apart with nothing to notice.

  * `waiver-memo.md` asked for FAAB bids, a percentage of budget and a
    "remaining budget" input, in a league that has no budget at all. Its worked
    example — the most imitated part of any prompt — said "Jaylen Wright at 22%
    of budget looks right."
  * The `volume_multiplier` floor once had to move 0.5 -> 0.4 because the
    prompt's own example was being rejected by the schema. A prompt that
    demonstrates an invalid submission teaches the model to produce one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from fantasy_bot.routines_io.schemas import (
    UsageAdjustmentSubmission,
    WaiverMemoSubmission,
)

ROUTINES = Path(__file__).resolve().parents[1] / "routines"
WAIVER_MEMO = (ROUTINES / "waiver-memo.md").read_text()
NEWS = (ROUTINES / "news-usage-adjustments.md").read_text()


def json_blocks(text: str) -> list[dict]:
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)\n```", text, re.S)]


class TestWaiverMemoMatchesTheLeague:
    @pytest.mark.parametrize("term", ["FAAB shortlist", "% of budget", "remaining budget"])
    def test_no_budget_language_survives(self, term):
        assert term.lower() not in WAIVER_MEMO.lower()

    def test_the_prompt_says_plainly_that_there_is_no_budget(self):
        assert "no FAAB and no budget" in WAIVER_MEMO

    def test_every_example_validates_against_the_schema(self):
        """Including the format template. A template the engine would reject is
        a template that teaches the model to be rejected."""
        blocks = json_blocks(WAIVER_MEMO)
        assert blocks, "no JSON examples found in the prompt"
        for block in blocks:
            WaiverMemoSubmission.model_validate(block)

    def test_the_worked_example_demonstrates_a_role_change(self):
        """The memo's whole reason to exist is the role change the engine cannot
        see. If the example only shows prose, that is what gets imitated."""
        richest = max(json_blocks(WAIVER_MEMO), key=lambda b: len(b.get("body_markdown", "")))
        submission = WaiverMemoSubmission.model_validate(richest)
        assert submission.role_changes
        change = submission.role_changes[0]
        assert change.volume_multiplier > 1.0
        # The justification must be an event with a time, not an assessment.
        assert any(
            word in change.what_changed.lower()
            for word in ("sunday", "monday", "injury", "sprain", "out")
        )


class TestNewsPromptMatchesTheSchema:
    def test_every_example_validates(self):
        for block in json_blocks(NEWS):
            if block.get("job") == "news-usage-adjustments":
                UsageAdjustmentSubmission.model_validate(block)

    def test_the_confidence_weights_it_quotes_are_the_ones_in_use(self):
        """The prompt tells the model that low/medium/high weight its number at
        25/50/75%. If those drift, the model is calibrating against a fiction."""
        from fantasy_bot.projections.availability import _OVERRIDE_WEIGHT

        assert _OVERRIDE_WEIGHT == {"low": 0.25, "medium": 0.50, "high": 0.75}
        assert "| low | 25% |" in NEWS
        assert "| medium | 50% |" in NEWS
        assert "| high | 75% |" in NEWS
