"""Run state, for the watchdog.

The field names here are not a design choice — .github/workflows/watchdog.yml
has been reading `.status`, `.age_minutes` and `.last_stage` from
/api/runs/latest since it was written, against a route that returned 404 every
time. The route is being written to match the consumer that already exists.
"""

from __future__ import annotations

from datetime import UTC, datetime

import structlog
from fastapi import APIRouter, Depends, Query
from sqlmodel import desc, select

from fantasy_bot.api.deps import require_api_key
from fantasy_bot.config import get_settings
from fantasy_bot.db import session_scope
from fantasy_bot.db.models import RunBreadcrumb

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/runs", tags=["ops"])

# The watchdog fails the run if the newest breadcrumb is older than this. Kept
# here so the number the engine reports and the number the watchdog enforces
# have an obvious relationship.
STALE_AFTER_MINUTES = 1440


def _as_utc(value: datetime) -> datetime:
    """SQLite hands back naive datetimes even from a timezone-aware column."""
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _age_minutes(started_at: datetime) -> float:
    return (datetime.now(UTC) - _as_utc(started_at)).total_seconds() / 60.0


@router.get("/latest", dependencies=[Depends(require_api_key)])
def latest_run(job: str = Query(default="")) -> dict:
    """The most recent run, optionally for one job.

    Returns 200 with `status: "never_run"` rather than 404 when there are no
    breadcrumbs yet. The watchdog treats an unreachable endpoint as a hard
    failure and a bad status as a hard failure — it should page for "this bot
    has never run", which is true and actionable, not for "the monitoring route
    is missing", which is what it has actually been reporting.
    """
    settings = get_settings()
    try:
        with session_scope(settings) as session:
            statement = select(RunBreadcrumb).order_by(desc(RunBreadcrumb.started_at)).limit(1)
            if job:
                statement = (
                    select(RunBreadcrumb)
                    .where(RunBreadcrumb.job == job)
                    .order_by(desc(RunBreadcrumb.started_at))
                    .limit(1)
                )
            row = session.exec(statement).first()
            if row is None:
                return {
                    "status": "never_run",
                    "age_minutes": None,
                    "last_stage": "",
                    "job": job or None,
                    "detail": "No run breadcrumbs recorded yet.",
                }
            age = _age_minutes(row.started_at)
            return {
                "status": row.status,
                "age_minutes": round(age, 1),
                "last_stage": row.last_stage,
                "job": row.job,
                "started_at": _as_utc(row.started_at).isoformat(),
                "finished_at": _as_utc(row.finished_at).isoformat() if row.finished_at else None,
                "stages": row.stages,
                "errors": row.errors,
                "detail": row.detail,
                "is_stale": age > STALE_AFTER_MINUTES,
            }
    except Exception as exc:  # noqa: BLE001 - surfaced as status, not a 500
        # The watchdog's job is to notice trouble. A database it cannot reach is
        # trouble, and it should be reported as such rather than as a stack trace.
        log.error("runs.latest_failed", error=str(exc))
        return {
            "status": "unavailable",
            "age_minutes": None,
            "last_stage": "",
            "detail": f"Could not read run breadcrumbs: {exc}",
        }


# What "acting normally" means, per job. The watchdog cannot infer these — it has
# no idea the waiver scan is weekly — and polling /latest with no filter answers
# every question with the daily heartbeat, because session-health (07:05 PT) is
# always the newest breadcrumb by the time the watchdog runs (08:20 PDT, 07:20 PST). That
# would let friday-lineup throw every Friday with the probe still green.
#
# Budgets are generous: a weekly job gets 8 days, so one skipped run pages rather
# than one late one.
# A job still marked `running` after this long did not finish. The real jobs take
# seconds; this is loose enough that a slow Yahoo fetch is never mistaken for a
# hang, and tight enough that a killed job is caught by the next daily probe.
IN_PROGRESS_MINUTES = 30

# This dict and `build_scheduler` are two lists of the same jobs, and they drifted:
# `tuesday-outcomes` was registered on the scheduler and never added here, so the
# only job that scores the bot was also the only job nothing was watching. It
# could have thrown every Tuesday of the season with the probe green, and the
# first symptom would have been an empty calibration ledger in December.
#
# The missing row is added below. The drift itself is guarded by a test that
# asserts these keys are exactly the scheduler's job ids, in both directions —
# adding a job without a budget now fails CI instead of going quiet.
JOB_BUDGET_MINUTES = {
    "session-health": 26 * 60,
    # Two four-hour passes plus slack, so a single skipped pass (a restart at
    # the wrong minute) is not a page. A pass that FAILED shows as failed until
    # the next one succeeds; the keepalive retries once before failing, so that
    # takes Yahoo being unreachable twice in a row.
    "session-keepalive": 9 * 60,
    "tuesday-outcomes": 8 * 24 * 60,
    "tuesday-calibration": 8 * 24 * 60,
    "tuesday-waivers": 8 * 24 * 60,
    "wednesday-free-agents": 8 * 24 * 60,
    "thursday-lineup": 8 * 24 * 60,
    "friday-lineup": 8 * 24 * 60,
    "sunday-sweep": 8 * 24 * 60,
    # Four runs a week; the longest gap is Monday to Thursday.
    "game-day-sweep": 4 * 24 * 60,
    # Not the two-minute interval: an idle pass deliberately writes no
    # breadcrumb (see veto_worker_job), so what is actually being watched is
    # the hourly heartbeat, plus room for one missed one.
    "veto-worker": 150,
}

# When a job was ADDED to the scheduler, for every job added after this engine
# began keeping breadcrumbs. "Not due yet" used to be judged against the oldest
# breadcrumb of ANY job, which is right on a fresh engine and wrong for a job
# added to a running one: recording began weeks earlier, so the new job read
# `never_run` from its first deploy and paged "set your lineup manually" every
# morning -- Sunday's included -- until its first run. An alarm that cries on
# every deploy is an alarm that gets muted. A date no later than the deploy is
# enough; an earlier one only shortens the first-run allowance.
#
# Every job added after the table existed must have an entry here -- a test
# enforces it. `thursday-lineup` was merged at 16:58 UTC on September 24, after
# that Thursday's 15:00 UTC slot, so it could not run for a week; it was never
# listed, and it paged "set your lineup manually" the next morning.
JOB_INTRODUCED = {
    "thursday-lineup": datetime(2026, 9, 24, 16, 58, tzinfo=UTC),
    "wednesday-free-agents": datetime(2026, 9, 25, tzinfo=UTC),
    "session-keepalive": datetime(2026, 10, 14, tzinfo=UTC),
    # Merged October 14 UTC; its first slot is Tuesday October 20.
    "tuesday-calibration": datetime(2026, 10, 14, tzinfo=UTC),
    # Merged October 16 UTC; its first slot is Sunday October 18.
    "game-day-sweep": datetime(2026, 10, 16, 22, tzinfo=UTC),
}


def _past_rerun_window(job: str, started_at: datetime) -> bool:
    """True once a failed run of `job` can no longer usefully be rerun.

    The window is the catch-up horizon: the deadline past which the run's
    purpose is gone (Sunday's lock for a lineup, Yahoo's claim run for waivers).
    A failure inside it is actionable -- rerun it, or set the lineup by hand --
    and pages. A failure past it is history: nothing can act on it, the job's
    own alert already reported it, and the next scheduled run is the verdict.
    Paging on it anyway is what happened on 2026-10-16: last Friday's lineup,
    failed on a session since restored, paged "the bot is not managing your
    team" every morning until this Friday's run, while the bot was managing it.
    A job with no horizon (session-health, the keepalive) has no window, so its
    failure pages until it succeeds.
    """
    from fantasy_bot.jobs.scheduler import CATCH_UP_HORIZON

    horizon = CATCH_UP_HORIZON.get(job)
    return horizon is not None and datetime.now(UTC) >= horizon(_as_utc(started_at))


@router.get("/health", dependencies=[Depends(require_api_key)])
def runs_health() -> dict:
    """Worst case across every job the scheduler is supposed to be running.

    One call the watchdog can gate on. `ok` is false if ANY expected job is
    missing, stale, or last reported a failure — so a job that silently stopped
    firing is caught, which polling the newest breadcrumb alone cannot do.
    """
    settings = get_settings()
    jobs: list[dict] = []
    try:
        with session_scope(settings) as session:
            # How long we have been recording at all. Used to tell a job that is
            # not due yet from one that has genuinely stopped firing.
            oldest = session.exec(
                select(RunBreadcrumb).order_by(RunBreadcrumb.started_at).limit(1)
            ).first()
            recording_since = oldest.started_at if oldest else None

            for job, budget in JOB_BUDGET_MINUTES.items():
                row = session.exec(
                    select(RunBreadcrumb)
                    .where(RunBreadcrumb.job == job)
                    .order_by(desc(RunBreadcrumb.started_at))
                    .limit(1)
                ).first()
                if row is None:
                    # "Has not run yet" is not the same as "should have run and
                    # did not". A weekly job on a freshly deployed engine is
                    # legitimately absent until its day comes round — and with a
                    # naive check the watchdog would page every morning from
                    # deploy until the following Sunday, which is how an alarm
                    # gets muted and stops being an alarm.
                    #
                    # `recording_since` is the oldest breadcrumb, i.e. roughly
                    # when this engine started keeping records. A job is only
                    # overdue once we have been watching for longer than its
                    # budget. Self-healing: no state to seed, no deploy marker.
                    introduced = JOB_INTRODUCED.get(job)
                    watching_since = (
                        max(_as_utc(recording_since), introduced)
                        if recording_since is not None and introduced is not None
                        else recording_since
                    )
                    not_due_yet = watching_since is not None and (
                        _age_minutes(watching_since) < budget
                    )
                    jobs.append(
                        {
                            "job": job,
                            "ok": not_due_yet,
                            "status": "pending_first_run" if not_due_yet else "never_run",
                            "age_minutes": None,
                            "budget_minutes": budget,
                            "detail": (
                                "has not run yet, and is not overdue"
                                if not_due_yet
                                else "has never run"
                            ),
                        }
                    )
                    continue
                age = _age_minutes(row.started_at)
                stale = age > budget
                # A `running` row means the job is mid-flight. Fresh, that is
                # normal and must not page. Old, it means the job hung or was
                # killed — which is exactly the failure writing the row up front
                # exists to expose, so it must page.
                in_progress = row.status == "running" and age <= IN_PROGRESS_MINUTES
                stuck = row.status == "running" and age > IN_PROGRESS_MINUTES
                # Still subject to `stale`: a job that never runs again pages
                # once its budget runs out, whatever its last failure was.
                missed = row.status == "failed" and _past_rerun_window(job, row.started_at)
                jobs.append(
                    {
                        "job": job,
                        "ok": (row.status == "success" or in_progress or missed) and not stale,
                        "status": "missed" if missed else row.status,
                        "age_minutes": round(age, 1),
                        "budget_minutes": budget,
                        "last_stage": row.last_stage,
                        "detail": (
                            f"started {age:.0f}m ago and never finished "
                            f"(last stage: {row.last_stage or 'none'})"
                            if stuck
                            else f"last run {age / 60:.0f}h ago exceeds "
                            f"{budget / 60:.0f}h budget"
                            if stale
                            else f"failed {age / 60:.0f}h ago, past its rerun window; "
                            f"the next scheduled run decides ({row.detail})"
                            if missed
                            else row.detail
                        ),
                    }
                )
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        log.error("runs.health_failed", error=str(exc))
        return {"ok": False, "detail": f"Could not read run breadcrumbs: {exc}", "jobs": []}

    bad = [j for j in jobs if not j["ok"]]
    return {
        "ok": not bad,
        "detail": (
            "; ".join(f"{j['job']}: {j['status']} ({j['detail']})" for j in bad)
            if bad
            else "all scheduled jobs reporting success within budget"
        ),
        "jobs": jobs,
    }


@router.get("", dependencies=[Depends(require_api_key)])
def recent_runs(limit: int = Query(default=20, ge=1, le=200)) -> dict:
    """Recent history, for the dashboard and for answering 'what has it done?'."""
    settings = get_settings()
    try:
        with session_scope(settings) as session:
            rows = session.exec(
                select(RunBreadcrumb).order_by(desc(RunBreadcrumb.started_at)).limit(limit)
            ).all()
            return {
                "runs": [
                    {
                        "job": r.job,
                        "status": r.status,
                        "started_at": _as_utc(r.started_at).isoformat(),
                        "age_minutes": round(_age_minutes(r.started_at), 1),
                        "last_stage": r.last_stage,
                        "stages": r.stages,
                        "errors": r.errors,
                        "detail": r.detail,
                    }
                    for r in rows
                ]
            }
    except Exception as exc:  # noqa: BLE001 - same contract as /latest
        # The dashboard is slated to consume this. A dead database should read as
        # "unavailable" here exactly as it does on /latest, not as a 500 — the web
        # app's fetchOrMock treats a 500 as a hard error and a mock as a lie.
        log.error("runs.recent_failed", error=str(exc))
        return {"runs": [], "detail": f"Could not read run breadcrumbs: {exc}"}
