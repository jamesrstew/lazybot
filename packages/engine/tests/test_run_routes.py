"""/api/runs/latest — the route the watchdog has been polling into a 404.

The field names asserted here are not ours to choose. `.github/workflows/
watchdog.yml` already reads `.status`, `.age_minutes` and `.last_stage`, and has
been failing on every run since it was written. These tests pin the contract to
the consumer so the two cannot drift apart again.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel

from fantasy_bot.api.app import create_app
from fantasy_bot.config import get_settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import RunBreadcrumb

KEY = "test-key"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINE_API_KEY", KEY)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("BOT_ENABLED", "false")
    get_settings.cache_clear()
    SQLModel.metadata.create_all(get_engine(get_settings()))
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


def add_breadcrumb(**overrides) -> None:
    defaults = dict(
        job="friday-lineup",
        status="success",
        started_at=datetime.now(UTC),
        last_stage="notify",
        stages=["decide", "notify"],
        errors=[],
    )
    with Session(get_engine(get_settings())) as s:
        s.add(RunBreadcrumb(**{**defaults, **overrides}))
        s.commit()


class TestAuth:
    def test_it_is_behind_the_api_key(self, client):
        assert client.get("/api/runs/latest").status_code == 401


class TestWatchdogContract:
    def test_it_returns_the_three_fields_the_watchdog_reads(self, client):
        add_breadcrumb()
        body = client.get("/api/runs/latest", headers={"X-API-Key": KEY}).json()
        assert body["status"] == "success"
        assert body["last_stage"] == "notify"
        assert body["age_minutes"] < 1

    def test_no_runs_yet_reports_never_run_rather_than_404(self, client):
        """The watchdog treats an unreachable route as a hard failure.

        It should page for "this bot has never run" — true and actionable — not
        for "the monitoring endpoint is missing", which is what it has actually
        been reporting every day.
        """
        response = client.get("/api/runs/latest", headers={"X-API-Key": KEY})
        assert response.status_code == 200
        assert response.json()["status"] == "never_run"

    def test_it_returns_the_newest_run(self, client):
        add_breadcrumb(job="old", started_at=datetime.now(UTC) - timedelta(hours=5))
        add_breadcrumb(job="new", started_at=datetime.now(UTC))
        body = client.get("/api/runs/latest", headers={"X-API-Key": KEY}).json()
        assert body["job"] == "new"

    def test_a_stale_run_is_flagged(self, client):
        add_breadcrumb(started_at=datetime.now(UTC) - timedelta(days=2))
        body = client.get("/api/runs/latest", headers={"X-API-Key": KEY}).json()
        assert body["is_stale"] is True
        assert body["age_minutes"] > 1440

    def test_a_failed_run_surfaces_its_errors(self, client):
        """The watchdog reports last_stage and status in its page text."""
        add_breadcrumb(
            status="failed",
            last_stage="session_expired",
            stages=["decide", "session_expired"],
            errors=["cookie expired"],
        )
        body = client.get("/api/runs/latest", headers={"X-API-Key": KEY}).json()
        assert body["status"] == "failed"
        assert body["last_stage"] == "session_expired"
        assert body["errors"] == ["cookie expired"]

    def test_it_can_be_filtered_to_one_job(self, client):
        add_breadcrumb(job="tuesday-waivers", last_stage="scan")
        add_breadcrumb(job="session-health", last_stage="alive")
        body = client.get(
            "/api/runs/latest", headers={"X-API-Key": KEY}, params={"job": "tuesday-waivers"}
        ).json()
        assert body["job"] == "tuesday-waivers"


class TestEveryScheduledJobIsWatched:
    """The registry and the budget table must name the same jobs.

    They did not. `tuesday-outcomes` was added to `build_scheduler` and never
    added to `JOB_BUDGET_MINUTES`, so the one job that scores this bot was the
    one job nothing watched — it could have failed every Tuesday of the season
    with the watchdog green, and the symptom would have been an empty
    calibration ledger discovered in December.

    Asserting equality rather than containment on purpose. A budget for a job
    that is no longer scheduled is the same bug wearing the other hat: it pages
    forever for a job that is never coming back, and an alarm that cannot be
    satisfied is one that gets muted.
    """

    def test_the_budget_table_names_exactly_the_scheduled_jobs(self, client):
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES
        from fantasy_bot.jobs.scheduler import build_scheduler

        # `build_scheduler` configures but never starts, so there is nothing to
        # shut down — and calling shutdown on it raises.
        scheduled = {job.id for job in build_scheduler(get_settings()).get_jobs()}
        assert scheduled == set(JOB_BUDGET_MINUTES)

    def test_the_job_that_scores_the_bot_is_watched(self, client):
        """Named on its own so the regression reads as itself in the log."""
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES

        assert "tuesday-outcomes" in JOB_BUDGET_MINUTES

    def test_a_stale_outcomes_job_fails_the_check(self, client):
        """End to end: the budget is enforced, not merely declared."""
        add_breadcrumb(job="session-health", status="success")
        for job in ("tuesday-outcomes", "tuesday-waivers", "friday-lineup", "sunday-sweep"):
            add_breadcrumb(
                job=job, status="success", started_at=datetime.now(UTC) - timedelta(days=20)
            )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        assert "tuesday-outcomes" in body["detail"]


class TestRunsHealth:
    """The endpoint the watchdog actually gates on.

    /api/runs/latest with no filter is answered entirely by session-health, which
    runs daily at 7:05 AM PT and is therefore always the newest breadcrumb when
    the watchdog polls at 8:20. friday-lineup could throw every week and an
    unfiltered check would stay green — the old watchdog failed every day for a
    useless reason, and that version would have passed every day for one.
    """

    def test_all_jobs_healthy_reports_ok(self, client):
        for job in ("session-health", "tuesday-waivers", "friday-lineup", "sunday-sweep"):
            add_breadcrumb(job=job, status="success")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is True

    def test_a_job_that_never_ran_fails_the_check(self, client):
        # Recording started long ago, so the first-run grace period has expired
        # and a job with no runs is genuinely missing — e.g. silently
        # unregistered from the scheduler.
        add_breadcrumb(
            job="engine-start",
            status="success",
            started_at=datetime.now(UTC) - timedelta(days=20),
        )
        for job in ("session-health", "tuesday-waivers", "friday-lineup"):
            add_breadcrumb(job=job, status="success")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        assert "sunday-sweep" in body["detail"]

    def test_one_failing_weekly_job_fails_the_check(self, client):
        """The case the unfiltered version could never see."""
        for job in ("session-health", "tuesday-waivers", "sunday-sweep"):
            add_breadcrumb(job=job, status="success")
        add_breadcrumb(job="friday-lineup", status="failed", last_stage="session_expired")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        assert "friday-lineup" in body["detail"]

    def test_a_failure_past_its_rerun_window_stops_paging(self, client):
        """Last Friday's lineup failed; Sunday's lock has passed since, so nothing
        can act on it and this Friday's run is the verdict. 2026-10-16."""
        for job in ("session-health", "tuesday-waivers", "sunday-sweep"):
            add_breadcrumb(job=job, status="success")
        add_breadcrumb(
            job="friday-lineup",
            status="failed",
            last_stage="session_expired",
            detail="redirected to login — cookie expired",
            started_at=datetime.now(UTC) - timedelta(days=7, minutes=-30),
        )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        friday = next(j for j in body["jobs"] if j["job"] == "friday-lineup")
        assert friday["ok"] is True
        assert friday["status"] == "missed"
        assert "cookie expired" in friday["detail"]
        assert "friday-lineup" not in body["detail"]

    def test_a_missed_job_that_never_runs_again_still_pages(self, client):
        add_breadcrumb(
            job="friday-lineup",
            status="failed",
            started_at=datetime.now(UTC) - timedelta(days=9),
        )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        friday = next(j for j in body["jobs"] if j["job"] == "friday-lineup")
        assert friday["ok"] is False
        assert "budget" in friday["detail"]

    def test_a_failure_without_a_rerun_window_pages_until_it_succeeds(self, client):
        add_breadcrumb(
            job="session-health",
            status="failed",
            started_at=datetime.now(UTC) - timedelta(hours=20),
        )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        health = next(j for j in body["jobs"] if j["job"] == "session-health")
        assert health["ok"] is False
        assert health["status"] == "failed"

    def test_a_fresh_session_health_does_not_mask_a_stale_weekly_job(self, client):
        """The exact blind spot, pinned."""
        add_breadcrumb(job="session-health", status="success")
        for job in ("tuesday-waivers", "friday-lineup", "sunday-sweep"):
            add_breadcrumb(
                job=job, status="success", started_at=datetime.now(UTC) - timedelta(days=20)
            )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        assert "budget" in body["detail"]

    def test_a_job_in_progress_does_not_page(self, client):
        """A `running` row written at job start is normal while it is fresh."""
        for job in ("tuesday-waivers", "friday-lineup", "sunday-sweep"):
            add_breadcrumb(job=job, status="success")
        add_breadcrumb(job="session-health", status="running", last_stage="check")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is True

    def test_a_job_stuck_running_does_page(self, client):
        """A hung or SIGKILLed job is exactly what the up-front row exists to expose."""
        for job in ("tuesday-waivers", "friday-lineup", "sunday-sweep"):
            add_breadcrumb(job=job, status="success")
        add_breadcrumb(
            job="session-health",
            status="running",
            last_stage="check",
            started_at=datetime.now(UTC) - timedelta(hours=3),
        )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        assert "never finished" in body["detail"]

    def test_it_is_behind_the_api_key(self, client):
        assert client.get("/api/runs/health").status_code == 401


class TestFirstRunGracePeriod:
    """A job that has not come round yet is not a job that stopped firing.

    Caught in production: right after deploy every job reads `never_run`, so a
    naive check pages at 08:20 the next morning and keeps paging until the
    following Sunday, when the last weekly job finally runs once. Six days of
    false alarms is how a watchdog gets muted — and a muted watchdog is worse
    than none, because it is still believed.
    """

    def test_a_weekly_job_is_not_overdue_on_a_fresh_deploy(self, client):
        """The exact scenario: engine just started, nothing has run."""
        add_breadcrumb(job="engine-start", status="success", last_stage="boot")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is True
        statuses = {j["job"]: j["status"] for j in body["jobs"]}
        assert statuses["sunday-sweep"] == "pending_first_run"
        assert statuses["friday-lineup"] == "pending_first_run"

    def test_a_weekly_job_that_never_ran_does_page_once_it_is_overdue(self, client):
        """The grace period must expire, or it would hide a real outage forever."""
        add_breadcrumb(
            job="engine-start",
            status="success",
            started_at=datetime.now(UTC) - timedelta(days=20),
        )
        add_breadcrumb(job="session-health", status="success")
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False
        statuses = {j["job"]: j["status"] for j in body["jobs"]}
        assert statuses["sunday-sweep"] == "never_run"

    def test_the_daily_job_goes_overdue_quickly(self, client):
        """session-health has a 26h budget, so it should not get a week's grace."""
        add_breadcrumb(
            job="engine-start",
            status="success",
            started_at=datetime.now(UTC) - timedelta(days=3),
        )
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        statuses = {j["job"]: j["status"] for j in body["jobs"]}
        assert statuses["session-health"] == "never_run"
        # ...while the weekly jobs are still inside theirs.
        assert statuses["sunday-sweep"] == "pending_first_run"
        assert body["ok"] is False

    def test_an_utterly_empty_table_still_pages(self, client):
        """No breadcrumbs at all means nothing is recording. That is a real fault."""
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False

    def _every_job_but(self, new_job: str) -> None:
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES

        add_breadcrumb(
            job="engine-start", status="success",
            started_at=datetime.now(UTC) - timedelta(days=20),
        )
        for job in JOB_BUDGET_MINUTES:
            if job != new_job:
                add_breadcrumb(job=job, status="success")

    @pytest.mark.parametrize(
        ("introduced_days_ago", "ok", "status"),
        [(1, True, "pending_first_run"), (20, False, "never_run")],
    )
    def test_a_job_added_to_a_running_engine_gets_its_own_first_run_allowance(
        self, client, monkeypatch, introduced_days_ago, ok, status
    ):
        """Recording began weeks before the job existed. Judged against the
        engine's oldest breadcrumb, a newly added weekly job paged "set your
        lineup manually" every morning from deploy until its first run -- and
        the allowance must still expire, or it hides a job that never fires."""
        import fantasy_bot.api.run_routes as routes

        monkeypatch.setitem(
            routes.JOB_INTRODUCED, "wednesday-free-agents",
            datetime.now(UTC) - timedelta(days=introduced_days_ago),
        )
        self._every_job_but("wednesday-free-agents")

        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        statuses = {j["job"]: j["status"] for j in body["jobs"]}

        assert statuses["wednesday-free-agents"] == status
        assert body["ok"] is ok

    def test_every_introduced_job_is_a_scheduled_one(self, client):
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES, JOB_INTRODUCED

        assert set(JOB_INTRODUCED) <= set(JOB_BUDGET_MINUTES)

    # Frozen on purpose: the jobs whose first run predates `JOB_INTRODUCED`.
    # Never add to this set. A new job goes in `JOB_INTRODUCED` instead.
    ESTABLISHED_JOBS = frozenset(
        {
            "session-health",
            "tuesday-outcomes",
            "tuesday-waivers",
            "friday-lineup",
            "sunday-sweep",
            "veto-worker",
        }
    )

    def test_every_new_job_declares_when_it_was_introduced(self, client):
        """`thursday-lineup` was scheduled, budgeted, and never listed in
        `JOB_INTRODUCED`. It was merged after its only Thursday slot, so it read
        `never_run` against weeks of older breadcrumbs and paged the morning
        after deploy. Adding a job must force the decision, not rely on memory."""
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES, JOB_INTRODUCED

        undeclared = set(JOB_BUDGET_MINUTES) - self.ESTABLISHED_JOBS - set(JOB_INTRODUCED)
        assert not undeclared, f"add to JOB_INTRODUCED: {sorted(undeclared)}"

    def test_thursday_lineup_is_not_overdue_before_its_first_thursday(self, client):
        """The page that was sent, reproduced: recording began weeks ago, every
        other job is green, and the first Thursday since deploy has not come."""
        from unittest.mock import patch

        import fantasy_bot.api.run_routes as routes

        self._every_job_but("thursday-lineup")
        wednesday_after_deploy = datetime(2026, 9, 30, 15, 20, tzinfo=UTC)
        with patch.object(
            routes, "_age_minutes",
            lambda ts: (wednesday_after_deploy - routes._as_utc(ts)).total_seconds() / 60,
        ):
            body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        statuses = {j["job"]: j["status"] for j in body["jobs"]}
        assert statuses["thursday-lineup"] == "pending_first_run"


class TestDatabaseUnavailable:
    """A dead database must read as 'unavailable', not as a 500 or as healthy."""

    def test_latest_reports_unavailable_rather_than_raising(self, client, monkeypatch):
        from fantasy_bot.api import run_routes

        def explode(*_a, **_k):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(run_routes, "session_scope", explode)
        body = client.get("/api/runs/latest", headers={"X-API-Key": KEY}).json()
        assert body["status"] == "unavailable"
        # The watchdog's `.age_minutes // 99999` turns this into a page.
        assert body["age_minutes"] is None

    def test_health_reports_not_ok_rather_than_raising(self, client, monkeypatch):
        from fantasy_bot.api import run_routes

        def explode(*_a, **_k):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(run_routes, "session_scope", explode)
        body = client.get("/api/runs/health", headers={"X-API-Key": KEY}).json()
        assert body["ok"] is False

    def test_recent_runs_does_not_500(self, client, monkeypatch):
        """The dashboard treats a 500 as a hard error; it should see a clean empty."""
        from fantasy_bot.api import run_routes

        def explode(*_a, **_k):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(run_routes, "session_scope", explode)
        response = client.get("/api/runs", headers={"X-API-Key": KEY})
        assert response.status_code == 200
        assert response.json()["runs"] == []


class TestHistory:
    def test_it_lists_recent_runs_newest_first(self, client):
        add_breadcrumb(job="a", started_at=datetime.now(UTC) - timedelta(hours=2))
        add_breadcrumb(job="b", started_at=datetime.now(UTC))
        runs = client.get("/api/runs", headers={"X-API-Key": KEY}).json()["runs"]
        assert [r["job"] for r in runs] == ["b", "a"]
