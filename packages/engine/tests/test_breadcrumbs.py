"""Run breadcrumbs.

The property that matters most is the one in the last class: recording must
never break the thing being recorded. Losing a breadcrumb costs a watchdog
cycle. Failing the Sunday sweep because Postgres hiccuped while writing an
observability row would be a self-inflicted missed lineup.
"""

from __future__ import annotations

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import RunBreadcrumb
from fantasy_bot.jobs import breadcrumbs
from fantasy_bot.jobs.breadcrumbs import record_run


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'b.db'}")
    SQLModel.metadata.create_all(get_engine(s))
    return s


def rows(settings: Settings) -> list[RunBreadcrumb]:
    with Session(get_engine(settings)) as s:
        return list(s.exec(select(RunBreadcrumb)).all())


class TestRecording:
    def test_a_successful_run_is_recorded_with_its_stages(self, settings):
        with record_run("friday-lineup", settings) as run:
            run.stage("session")
            run.stage("decide")
            run.succeed("no change needed")

        (row,) = rows(settings)
        assert row.job == "friday-lineup"
        assert row.status == "success"
        assert row.stages == ["session", "decide"]
        assert row.last_stage == "decide"
        assert row.finished_at is not None

    def test_a_raising_job_is_recorded_as_failed_and_the_error_still_propagates(self, settings):
        """The exception is the job's business. We record it and get out of the way."""
        with pytest.raises(ValueError, match="boom"), record_run("x", settings) as run:
            run.stage("fetch")
            raise ValueError("boom")

        (row,) = rows(settings)
        assert row.status == "failed"
        assert row.last_stage == "fetch"
        assert "ValueError: boom" in row.errors[0]

    def test_a_job_that_never_reports_an_outcome_counts_as_failed(self, settings):
        """Falling out of the body without saying you succeeded is not success.

        This is the case that would otherwise read as healthy forever: a job that
        returns early down some branch nobody thought about.
        """
        with record_run("x", settings) as run:
            run.stage("started")

        (row,) = rows(settings)
        assert row.status == "failed"
        assert "without reporting an outcome" in row.detail


class TestRecordingNeverBreaksTheJob:
    def test_a_database_failure_does_not_fail_the_job(self, settings, monkeypatch):
        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(breadcrumbs, "session_scope", explode)

        # The body must complete normally despite persistence being broken.
        completed = False
        with record_run("friday-lineup", settings) as run:
            run.stage("decide")
            run.succeed()
            completed = True

        assert completed

    def test_a_database_failure_does_not_mask_a_real_job_error(self, settings, monkeypatch):
        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(breadcrumbs, "session_scope", explode)

        # The job's own exception must still surface, not the recorder's.
        with pytest.raises(ValueError, match="real failure"), record_run("x", settings):
            raise ValueError("real failure")
