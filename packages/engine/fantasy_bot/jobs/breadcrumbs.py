"""Run breadcrumbs.

AGENTS.md has required these from the start ("Every scheduled job writes a
breadcrumb") and no job wrote one, so `/api/runs/latest` — which the watchdog
polls every day — has been a 404 for the life of the project. A bot that has
quietly stopped acting is indistinguishable from a healthy one when /health is
the only signal, and that is precisely the state autonomous writes must not run
in.

The one rule here: **recording must never break the thing being recorded.**
A Postgres hiccup while noting that the lineup job finished must not fail the
lineup job. So every write is wrapped and every failure is logged and swallowed.
The breadcrumb is observability, not a decision input — losing one costs a
watchdog cycle, and that is a much cheaper failure than a missed lineup.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

import structlog

from fantasy_bot.config import Settings
from fantasy_bot.db import session_scope
from fantasy_bot.db.models import RunBreadcrumb

log = structlog.get_logger(__name__)


class RunRecorder:
    """Collects stages as a job runs, then persists once at the end.

    Deliberately not a write per stage: a job makes half a dozen stage
    transitions and none of them is individually interesting, while six round
    trips to Postgres inside the Sunday sweep is latency spent on nothing.
    """

    def __init__(self, job: str) -> None:
        self.job = job
        self.started_at = datetime.now(UTC)
        self.stages: list[str] = []
        self.errors: list[str] = []
        self.status = "running"
        self.detail = ""
        self.row_id: int | None = None

    @property
    def last_stage(self) -> str:
        return self.stages[-1] if self.stages else ""

    def stage(self, name: str) -> None:
        self.stages.append(name)
        log.debug("job.stage", job=self.job, stage=name)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def succeed(self, detail: str = "") -> None:
        self.status = "success"
        self.detail = detail

    def fail(self, detail: str = "") -> None:
        self.status = "failed"
        self.detail = detail
        if detail:
            self.errors.append(detail)


@contextmanager
def record_run(job: str, settings: Settings) -> Iterator[RunRecorder]:
    """Instrument a scheduled job.

    A `running` row is written up front and updated at the end. Writing only at
    the end — the obvious version — cannot record the two failures that matter
    most, because in both the end never arrives: a job that HANGS (a fetch
    against a wedged Yahoo) and a job that is KILLED mid-run (redeploy, OOM).
    Both would leave no trace at all, and the watchdog would read the previous
    run and call it healthy. With the row written first, a hung job shows up as
    `running` and stale, and `last_stage` says where it stopped.

    Marks the run failed if the body raises, then re-raises — the exception is
    the job's business, not ours. An unset status at exit also counts as failed:
    a job that fell out of its body without saying it succeeded did not succeed.
    """
    recorder = RunRecorder(job)
    recorder.row_id = _open_row(recorder, settings)
    try:
        yield recorder
    except Exception as exc:
        recorder.fail(f"{type(exc).__name__}: {exc}")
        _persist(recorder, settings)
        raise
    if recorder.status == "running":
        recorder.fail("job ended without reporting an outcome")
    _persist(recorder, settings)


def record_engine_start(settings: Settings) -> None:
    """Note that the engine came up.

    Two jobs. It is a restart log — useful on its own when something is
    crash-looping — and it is the anchor for "how long have we been watching",
    which is what lets /api/runs/health tell a weekly job that is not due yet
    from one that has stopped firing.

    Without it, a freshly deployed engine has an empty breadcrumb table, every
    job reads `never_run`, and the watchdog pages every morning from deploy
    until the following Sunday. An alarm that cries wolf for six days is one
    that gets muted, which costs more than it ever saved.
    """
    try:
        with session_scope(settings) as session:
            session.add(
                RunBreadcrumb(
                    job="engine-start",
                    status="success",
                    started_at=datetime.now(UTC),
                    finished_at=datetime.now(UTC),
                    last_stage="boot",
                    stages=["boot"],
                    errors=[],
                    detail="engine started",
                )
            )
    except Exception as exc:  # noqa: BLE001 - never block startup on this
        log.error("breadcrumb.engine_start_failed", error=str(exc))


def _open_row(recorder: RunRecorder, settings: Settings) -> int | None:
    try:
        with session_scope(settings) as session:
            row = RunBreadcrumb(
                job=recorder.job,
                status="running",
                started_at=recorder.started_at,
                last_stage="",
                stages=[],
                errors=[],
            )
            session.add(row)
            session.flush()
            return row.id
    except Exception as exc:  # noqa: BLE001 - see module docstring
        log.error("breadcrumb.open_failed", job=recorder.job, error=str(exc))
        return None


def _persist(recorder: RunRecorder, settings: Settings) -> None:
    try:
        with session_scope(settings) as session:
            row = (
                session.get(RunBreadcrumb, recorder.row_id)
                if recorder.row_id is not None
                else None
            )
            if row is None:
                # The opening write failed, or someone pruned the row. Record the
                # outcome anyway — a breadcrumb with no start beats none at all.
                row = RunBreadcrumb(job=recorder.job, started_at=recorder.started_at)
                session.add(row)
            row.status = recorder.status
            row.finished_at = datetime.now(UTC)
            row.last_stage = recorder.last_stage
            row.stages = list(recorder.stages)
            row.errors = list(recorder.errors)
            row.detail = recorder.detail
            session.add(row)
    except Exception as exc:  # noqa: BLE001 - see module docstring
        log.error("breadcrumb.write_failed", job=recorder.job, error=str(exc))
