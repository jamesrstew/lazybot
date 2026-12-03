"""The judgment layer, end to end.

Routines submitted, the API stored, the volume persisted — and nothing ever read
it back. `jobs/weekly.py` built every PlayerWeek without setting
`play_probability_override`, `volume_multiplier` or `practice`, and called
`decide_week` without `llm_input`, so the field was hardcoded "absent" in
production. The largest measured edge in this system (+6.1pp of win probability
on a doubtful starter) was wired to nothing.

These tests assert the loop closes, and that the second dial is guarded as well
as the first.
"""

from __future__ import annotations

import time

import pytest

from fantasy_bot.decide.weekly import PlayerWeek
from fantasy_bot.jobs.weekly import _routine_adjustments, _to_player_weeks
from fantasy_bot.projections.availability import (
    Designation,
    reconcile_volume_multiplier,
)
from fantasy_bot.routines_io.store import StoredSubmission, SubmissionStore


class _Settings:
    def __init__(self, data_dir):
        self.data_dir = str(data_dir)


def _store(tmp_path, *, adjustments, age_hours=1.0, ttl_hours=72):
    now = time.time()
    SubmissionStore(tmp_path).save(
        StoredSubmission(
            job="news-usage-adjustments",
            week=3,
            slot="friday",
            payload={"adjustments": adjustments},
            stored_at=now - age_hours * 3600,
            expires_at=now - age_hours * 3600 + ttl_hours * 3600,
        )
    )
    return _Settings(tmp_path)


ADJUSTMENT = {
    "player_key": "461.p.1234",
    "player_name": "Questionable RB",
    "play_probability": 0.3,
    "volume_multiplier": 0.7,
    "confidence": "high",
    "rationale": "Did not practice Friday; beat writer expects a limited snap count.",
    "sources": ["beat report"],
}


class TestTheLoopCloses:
    def test_nothing_submitted_reads_as_absent(self, tmp_path):
        adjustments, freshness = _routine_adjustments(_Settings(tmp_path), 3)
        assert adjustments == {}
        assert freshness == "absent"

    def test_a_fresh_submission_is_read_back(self, tmp_path):
        settings = _store(tmp_path, adjustments=[ADJUSTMENT])
        adjustments, freshness = _routine_adjustments(settings, 3)
        assert freshness == "fresh"
        assert "1234" in adjustments
        assert adjustments["1234"]["play_probability"] == 0.3

    def test_an_expired_submission_is_stale_rather_than_absent(self, tmp_path):
        """D2: stale input is a normal state, and the decision log must be able
        to tell "the routine was wrong" from "the routine never ran"."""
        settings = _store(tmp_path, adjustments=[ADJUSTMENT], age_hours=100, ttl_hours=72)
        _, freshness = _routine_adjustments(settings, 3)
        assert freshness == "stale"

    def test_a_yahoo_player_key_matches_the_bare_roster_id(self, tmp_path):
        """Yahoo keys look like 461.p.1234; the roster is keyed on 1234."""
        settings = _store(tmp_path, adjustments=[ADJUSTMENT])
        adjustments, _ = _routine_adjustments(settings, 3)
        assert set(adjustments) == {"1234"}

    def test_the_adjustment_reaches_the_player(self):
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
        from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer

        snapshot = TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L",
            players=[ParsedPlayer("1234", "Questionable RB", "RB", "SF", "RB")],
            projections={"1234": 16.0},
            matchup=ParsedMatchup(published_totals=()),
            report=VerificationReport(),
        )
        players = _to_player_weeks(snapshot, {"1234": ADJUSTMENT})
        assert players[0].play_probability_override == 0.3
        assert players[0].override_confidence == "high"
        assert players[0].volume_multiplier == 0.7

    def test_no_adjustment_leaves_the_player_untouched(self):
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
        from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer

        snapshot = TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L",
            players=[ParsedPlayer("1234", "Healthy RB", "RB", "SF", "RB")],
            projections={"1234": 16.0},
            matchup=ParsedMatchup(published_totals=()),
            report=VerificationReport(),
        )
        players = _to_player_weeks(snapshot, {})
        assert players[0].play_probability_override is None
        assert players[0].volume_multiplier == 1.0


class TestBothDialsAreGuarded:
    """`play_probability` was shrunk toward a prior AND rejected below 0.85 for
    an undesignated player. `volume_multiplier` had neither, and it is applied
    straight into the projection — so a single hallucinated 0.4 on a healthy
    starter benched him unsupervised, through the field next to the guarded one.
    """

    def test_a_volume_multiplier_is_shrunk_by_confidence(self):
        shrink = reconcile_volume_multiplier
        assert shrink(submitted=0.4, confidence="low") == pytest.approx(0.85)
        assert shrink(submitted=0.4, confidence="medium") == pytest.approx(0.70)
        assert shrink(submitted=0.4, confidence="high") == pytest.approx(0.55)

    def test_no_claim_means_no_movement(self):
        assert reconcile_volume_multiplier(submitted=1.0, confidence="high") == 1.0

    def test_the_worst_case_no_longer_halves_a_healthy_starter(self):
        healthy = PlayerWeek(
            player_id="1", name="Stud WR", position="WR", projection=20.0,
            designation=Designation.NONE, volume_multiplier=0.4,
            override_confidence="high",
        )
        # Raw, this was 8.0 — low enough to bench him. Shrunk, 11.0.
        assert healthy.adjusted_projection() == pytest.approx(11.0)

    def test_a_genuine_demotion_still_moves_the_number(self):
        """The floor exists because a lead back demoted to change-of-pace really
        does go from ~19 touches to ~7. Shrinkage must not neuter that."""
        demoted = PlayerWeek(
            player_id="1", name="Demoted RB", position="RB", projection=16.0,
            designation=Designation.NONE, volume_multiplier=0.4,
            override_confidence="high",
        )
        assert demoted.adjusted_projection() < 9.0


class TestIdempotencyKeyIsStable:
    KEY_SCRIPT = """
from fantasy_bot.decide.lineup import LineupDecision, SlotFill
from fantasy_bot.decide.weekly import WeeklyDecision, to_action
decision = WeeklyDecision(
    week=3,
    lineup=LineupDecision(
        assignments=(SlotFill(0, "QB", "p1"), SlotFill(1, "RB", "p2")),
        win_probability=0.5,
        expected_points=100.0,
    ),
    players={},
    opponent_projection=100.0,
)
print(to_action(decision, league_key="461.l.424242").idempotency_key)
"""

    def test_the_same_lineup_gives_the_same_key_in_any_process(self):
        """D3 keys a write on (league, week, decision). Python randomises string
        hashing per process, so `hash(digest)` produced a different key after
        every redeploy — which is exactly when a double-submit would happen.

        Run in subprocesses with different PYTHONHASHSEEDs, because within one
        interpreter the old implementation looked perfectly stable.
        """
        import subprocess
        import sys

        keys = set()
        for seed in ("0", "1", "12345"):
            result = subprocess.run(
                [sys.executable, "-c", self.KEY_SCRIPT],
                capture_output=True, text=True, check=True,
                env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": seed},
            )
            keys.add(result.stdout.strip())
        assert len(keys) == 1, f"key varies with PYTHONHASHSEED: {keys}"
        assert keys.pop().startswith("461.l.424242|3|")
