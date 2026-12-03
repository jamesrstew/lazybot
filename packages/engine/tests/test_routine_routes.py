"""Routine endpoint tests.

These endpoints were referenced by the prompts and by routines/README.md before
they existed, so every routine run would have 404'd. It failed safe — the
prompts say stop and report rather than invent inputs — but the judgment layer
had never contributed anything.

The slot behavior is the important part. Keyed on (job, week) alone, the Sunday
run's submission would be rejected as a duplicate every single week, so the run
closest to kickoff could never land.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fantasy_bot.api import routine_routes
from fantasy_bot.api.app import create_app
from fantasy_bot.config import get_settings
from fantasy_bot.routines_io.store import SubmissionStore

KEY = "test-key"
JOB = "news-usage-adjustments"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINE_API_KEY", KEY)
    # Never the real data dir: a stored Yahoo session there would turn these
    # tests into live reads against the league.
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    routine_routes.get_submission_store.cache_clear()
    monkeypatch.setattr(
        routine_routes, "get_submission_store", lambda: SubmissionStore(tmp_path)
    )
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


def volume_body(week=2, player="461.p.2"):
    return {
        "job": JOB,
        "week": week,
        "adjustments": [
            {
                "player_key": player,
                "player_name": "Committee RB",
                "volume_multiplier": 0.6,
                "confidence": "high",
                "rationale": "Walker returns to full practice and reclaims lead-back work.",
                "sources": ["beat report"],
            }
        ],
    }


def probability_body(week=2):
    body = volume_body(week)
    body["adjustments"][0]["play_probability"] = 0.3
    return body


def post(client, body, **params):
    return client.post(
        f"/routines/{JOB}/submit", json=body, params=params, headers={"X-API-Key": KEY}
    )


class TestAuth:
    def test_endpoints_require_the_api_key(self, client):
        assert client.get(f"/routines/{JOB}/inputs", params={"week": 2}).status_code == 401

    def test_unknown_job_is_404(self, client):
        r = client.get("/routines/not-a-job/inputs", params={"week": 2}, headers={"X-API-Key": KEY})
        assert r.status_code == 404


class TestInputs:
    def test_missing_roster_feed_is_stated_explicitly(self, client):
        """An empty roster must not look like a week where nobody is hurt."""
        r = client.get(f"/routines/{JOB}/inputs", params={"week": 2}, headers={"X-API-Key": KEY})
        body = r.json()
        assert body["roster_available"] is False
        assert "Stop and report" in body["detail"]

    def test_a_bare_call_is_told_the_week(self, client, monkeypatch):
        """Every prompt calls this route with no `week` and reads the week back.
        Required, it answered 422 on each routine's first call."""
        monkeypatch.setattr(routine_routes, "_resolve_week", lambda: (7, "yahoo"))
        r = client.get(f"/routines/{JOB}/inputs", headers={"X-API-Key": KEY})

        assert r.status_code == 200
        assert r.json()["week"] == 7
        assert r.json()["week_source"] == "yahoo"

    def test_a_guessed_week_stops_the_routine(self, client, monkeypatch):
        """A date-calculated week can disagree with the job that later reads
        the submission, which files it where nothing looks."""
        monkeypatch.setattr(routine_routes, "_resolve_week", lambda: (7, "arithmetic"))

        def must_not_fetch(week):
            raise AssertionError("served a roster under a guessed week")

        # Without this, the fixture's missing session already fails the roster
        # fetch, and the test would pass whether or not the guard exists.
        monkeypatch.setattr(routine_routes, "_fetch_roster", must_not_fetch)
        body = client.get(f"/routines/{JOB}/inputs", headers={"X-API-Key": KEY}).json()

        assert body["roster_available"] is False
        assert body["week_source"] == "arithmetic"
        assert "date calculation" in body["detail"]

    def test_an_explicit_week_never_asks_yahoo(self, client, monkeypatch):
        def must_not_run():
            raise AssertionError("resolved the week although one was given")

        monkeypatch.setattr(routine_routes, "_resolve_week", must_not_run)
        r = client.get(f"/routines/{JOB}/inputs", params={"week": 3}, headers={"X-API-Key": KEY})

        assert r.json()["week"] == 3
        assert r.json()["week_source"] == "requested"


class TestTheWeekIsTheEnginesToSay:
    """A submission under any week but the one the jobs read is stored and
    never looked at. The prompts' examples carry a literal week."""

    def test_a_submission_for_another_week_is_refused(self, client, monkeypatch):
        monkeypatch.setattr(routine_routes, "_resolve_week", lambda: (5, "yahoo"))
        r = post(client, volume_body(week=3), slot="friday")

        assert r.status_code == 422
        assert "Copy `week` from the /inputs response" in str(r.json())

    def test_the_current_week_is_accepted(self, client, monkeypatch):
        monkeypatch.setattr(routine_routes, "_resolve_week", lambda: (3, "yahoo"))
        assert post(client, volume_body(week=3), slot="friday").status_code == 200

    def test_an_unconfirmed_week_is_not_grounds_to_refuse(self, client, monkeypatch):
        """Refusing on a date calculation would reject good submissions every
        time Yahoo's page hiccups."""
        monkeypatch.setattr(routine_routes, "_resolve_week", lambda: (5, "arithmetic"))
        assert post(client, volume_body(week=3), slot="friday").status_code == 200


class TestTheDefaultSlotFollowsTheDay:
    """Unslotted, a Friday run used to land in MANUAL -- which outranks Sunday,
    so Sunday's post-inactives submission was accepted and then ignored."""

    @pytest.mark.parametrize(
        ("local", "slot"),
        [
            ((2026, 9, 25, 15, 10), "friday"),
            ((2026, 9, 27, 8, 45), "sunday"),
            ((2026, 9, 29, 4, 10), "manual"),  # the Tuesday memo
            # 11:30 PM Friday Pacific is already Saturday in UTC.
            ((2026, 9, 25, 23, 30), "friday"),
        ],
    )
    def test_it_is_read_off_the_pacific_weekday(self, local, slot):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        now = datetime(*local, tzinfo=ZoneInfo("America/Los_Angeles"))
        assert routine_routes._default_slot(now).value == slot

    def test_an_unslotted_submission_takes_it(self, client, monkeypatch):
        from fantasy_bot.routines_io.store import Slot

        monkeypatch.setattr(routine_routes, "_default_slot", lambda: Slot.SUNDAY)
        r = post(client, volume_body())

        assert r.status_code == 200
        assert r.json()["slot"] == "sunday"


class TestSlotIdempotency:
    """The bug this design exists to prevent."""

    def test_friday_and_sunday_are_separate_slots(self, client):
        assert post(client, volume_body(), slot="friday").status_code == 200
        # Under a (job, week) key this would 409 and the Sunday run — the one
        # that has seen official inactives — could never contribute.
        assert post(client, volume_body(), slot="sunday").status_code == 200

    def test_refiring_the_same_slot_is_rejected(self, client):
        post(client, volume_body(), slot="friday")
        assert post(client, volume_body(), slot="friday").status_code == 409

    def test_replace_overwrites_a_slot_deliberately(self, client):
        post(client, volume_body(), slot="friday")
        assert post(client, volume_body(), slot="friday", replace=True).status_code == 200

    def test_latest_prefers_the_later_slot(self, client):
        post(client, volume_body(), slot="friday")
        post(client, volume_body(), slot="sunday")
        body = client.get(
            f"/routines/{JOB}/latest", params={"week": 2}, headers={"X-API-Key": KEY}
        ).json()
        assert body["slot"] == "sunday"
        assert body["freshness"] == "fresh"

    def test_latest_reports_absence_distinctly(self, client):
        body = client.get(
            f"/routines/{JOB}/latest", params={"week": 9}, headers={"X-API-Key": KEY}
        ).json()
        assert body["present"] is False
        assert body["freshness"] == "absent"


class TestUnverifiableProbabilities:
    def test_play_probability_is_refused_while_the_feed_is_down(self, client):
        """"No designation" and "cannot check for a designation" are different
        claims, and only the first justifies calling a submission invented. With
        no feed we cannot validate, so we refuse rather than guess."""
        r = post(client, probability_body(), slot="friday")
        assert r.status_code == 422
        assert "roster feed is unavailable" in r.json()["detail"][0]

    def test_volume_only_adjustments_still_work(self, client):
        """They carry no power to bench a healthy starter."""
        assert post(client, volume_body(), slot="friday").status_code == 200


class TestBodyConsistency:
    def test_body_job_must_match_the_path(self, client):
        body = volume_body()
        body["job"] = JOB
        r = client.post(
            "/routines/waiver-memo/submit", json=body, headers={"X-API-Key": KEY}
        )
        assert r.status_code == 400


class TestDelete:
    def test_deleting_a_slot(self, client):
        post(client, volume_body(), slot="friday")
        r = client.delete(
            f"/routines/{JOB}/submission",
            params={"week": 2, "slot": "friday"},
            headers={"X-API-Key": KEY},
        )
        assert r.json()["deleted"] is True
