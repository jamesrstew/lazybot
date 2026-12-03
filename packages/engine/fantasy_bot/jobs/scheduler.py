"""In-process scheduler.

Times are Pacific and were chosen against when the information actually exists,
not for convenience — see routines/README.md for the reasoning behind each:

  Fri 3:25 PM  final injury reports are filed 4:00 PM ET; practice status is the
               most predictive field we have (85.5% vs 51.0% between Full and DNP).
               The Claude routine that feeds it runs at 3:10 PM; this is the job
  Sun 9:30 AM  the sweep, after official inactives publish 90 min before the
               1:00 PM ET window (8:30 AM PT). Deliberately independent of any
               Claude routine: the most time-critical job of the week must never
               wait on an agent session
  Tue 6:20 AM  outcomes. Monday night football ends around 11:30 PM PT, so this
               is the first hour at which every game of the league week is final
               — and it runs before the waiver scan so the scan sees an up-to-date
               record
  Tue 6:30 AM  projection check. Grades Yahoo and Sleeper against the week just
               played and refits the blend between them (jobs/calibrate.py)
  Tue 6:40 AM  waiver scan, with the roster-construction audit riding along.
               Yahoo processes claims Wednesday morning, and Sunday-night and
               Monday injuries are the highest-yield thing on the wire — the
               roles they open have not been priced yet. The audit belongs here
               because "is this bench spot worth keeping" and "is this pickup
               worth a bench spot" are the same question
  Wed 9:00 AM  free-agent pass. After Yahoo's 1:00 AM claim run, a lost claim is
               final and unclaimed players have cleared to free agency; without
               this, a hole-fill claim that lost waited a week. Immediate adds
               only — never a claim
  every 4 h    session keepalive. Renews the Yahoo session by keeping the
               cookies Yahoo rotates, and reruns any job a dead session broke
               once it is alive again
  daily 7:05 AM  session health. A cookie that died on Tuesday must not be
               discovered on Sunday morning, and inside SESSION_ESCALATE_WITHIN_HOURS
               of a lock an aging one pages rather than warns
  every 2 min  the veto worker. Not a decision-maker: it executes proposals whose
               window has closed. Two minutes is set against the Sunday margin —
               a 9:30 proposal with a 20-minute window fires at 9:50 and has to
               land before a roughly 10:00 lock

Every job checks BOT_ENABLED first and reports its outcome to Telegram, including
"nothing to change" — silence is indistinguishable from a dead bot. The veto
worker is the one exception to the reporting half, and only when it is idle: at a
two-minute interval an unconditional breadcrumb writes ~720 rows a day and buries
every other job in /api/runs. It writes one whenever it touches a row, and a
heartbeat hourly otherwise, which is what JOB_BUDGET_MINUTES watches.

The times above are Pacific and are what build_scheduler actually registers. An
earlier version of this list mixed in Claude Routine slots — "Fri 3:10 PM" and a
"Sun 8:45 AM" job that does not exist — which read as the scheduler's own.
"""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import structlog
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.combining import OrTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from fantasy_bot.calibration.ledger import Ledger
from fantasy_bot.config import Settings
from fantasy_bot.ingest.yahoo_fetch import (
    SessionExpiredError,
    fetch_current_week,
    is_session_failure,
    refresh_session,
)
from fantasy_bot.jobs.breadcrumbs import record_run
from fantasy_bot.jobs.calibrate import CALIBRATION_SUCCESS, run_projection_calibration
from fantasy_bot.jobs.locks import (
    early_runs,
    hours_until_lock,
    next_lock,
    next_thursday_lock,
    next_waiver_run,
)
from fantasy_bot.jobs.outcomes import run_week_outcomes
from fantasy_bot.jobs.veto_worker import run_veto_worker
from fantasy_bot.jobs.waivers import run_waiver_scan
from fantasy_bot.jobs.weekly import run_weekly_lineup
from fantasy_bot.notify.telegram import Level, TelegramNotifier
from fantasy_bot.yahoo.session import SessionStore

log = structlog.get_logger(__name__)
PACIFIC = ZoneInfo("America/Los_Angeles")

# Warn while there is still time to act, rather than at the moment of failure.
SESSION_WARN_AFTER_DAYS = 12

# Inside this many hours of a lock, an aging session stops being a warning
# and becomes a page. Wider than one overnight so a Saturday-morning notice
# still has a whole day of runway.
SESSION_ESCALATE_WITHIN_HOURS = 30.0

# See veto_worker_job: an idle pass writes no breadcrumb, so this is how often
# one is written anyway to keep the job distinguishable from a dead one.
_WORKER_HEARTBEAT_SECONDS = 3600.0
_LAST_WORKER_HEARTBEAT = -_WORKER_HEARTBEAT_SECONDS


def current_nfl_week(settings: Settings) -> int:
    """The week Yahoo itself says it is, with date arithmetic only as a fallback.

    The arithmetic was wrong for this league and would have stayed wrong quietly.
    It counts weeks from the NFL's opening Wednesday, but a fantasy league's week
    numbers are the LEAGUE's, and this one does not play week 1 at all — its
    schedule runs weeks 2 through 17. On the Monday of NFL week 1 the arithmetic
    returned 1 while every Yahoo page said 2, so every job would have asked for a
    week that does not exist and been silently served a different one.

    So the week is read off the team page, which states it in Yahoo's own config
    object. The fallback survives a dead cookie, and logs that it was used.
    """
    return resolve_nfl_week(settings)[0]


WEEK_FROM_YAHOO = "yahoo"
WEEK_FROM_ARITHMETIC = "arithmetic"


def resolve_nfl_week(settings: Settings) -> tuple[int, str]:
    """`current_nfl_week`, plus where the answer came from.

    For a caller that must not act on a guessed week. The jobs tolerate the
    arithmetic fallback because they re-read the roster for the week they are
    given; a routine's submission is keyed on the week and read back hours
    later by a job that resolves it again, so a fallback week on one side and
    Yahoo's on the other files the submission where nothing will look.
    """
    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is not None:
        try:
            page_week = fetch_current_week(
                session=session,
                league_id=settings.yahoo_league_id,
                team_id=settings.yahoo_team_id,
            )
        # Transport errors too, not just a dead cookie. This function is
        # evaluated as the ARGUMENT to every run_* call, which puts it ahead of
        # each job's Telegram pre-flight — so an uncaught ReadTimeout here would
        # kill the Friday lineup job, the Sunday sweep or the Tuesday scan with
        # no alert at all, which is the exact failure the pre-flight exists to
        # prevent. It used to be pure arithmetic and could not raise; making it
        # fetch a page put that guarantee at risk, so the fallback has to cover
        # every way a fetch can fail.
        except (SessionExpiredError, httpx.HTTPError) as exc:
            log.warning(
                "scheduler.week_lookup_failed", detail=str(exc), error=type(exc).__name__
            )
        else:
            if page_week is not None:
                return page_week, WEEK_FROM_YAHOO

    from datetime import UTC, datetime

    # 2026 season opened Wednesday September 9.
    kickoff = datetime(2026, 9, 9, tzinfo=UTC)
    delta = (datetime.now(UTC) - kickoff).days
    fallback = max(1, min(18, delta // 7 + 1))
    log.warning("scheduler.week_from_arithmetic", week=fallback)
    return fallback, WEEK_FROM_ARITHMETIC


# Every four hours. The session that died on 2026-10-08 lived about six and a
# half days with no keepalive at all, so this is many refreshes inside even the
# shortest lifetime observed — and cheap, one page load.
KEEPALIVE_HOURS = 4

# How long after a session-caused failure each job is still worth rerunning:
# a deadline computed from when the failed run STARTED, past which the run's
# purpose is gone and a rerun would do some other job's work at an odd hour.
#
#   waivers      until Yahoo's claim run; after it, the Wednesday pass owns the
#                wire, and a claim believed queued could land as an immediate add
#   free agents  until Thursday's lock, after which Friday re-derives everything
#   thursday     until Thursday's lock
#   friday/sun   until Sunday's main-window lock
#   outcomes     a week: it sweeps every unscored week, so later is still useful
#
# Every job re-derives from current state and D3 makes a repeated proposal adopt
# the existing one, so a rerun inside its horizon is safe by construction.
CATCH_UP_HORIZON = {
    "tuesday-outcomes": lambda started: started + timedelta(days=7),
    "tuesday-waivers": next_waiver_run,
    "wednesday-free-agents": next_thursday_lock,
    "thursday-lineup": next_thursday_lock,
    "friday-lineup": next_lock,
    "sunday-sweep": next_lock,
    # Each run is for one window's inactives; two hours later its games are on.
    "game-day-sweep": lambda started: started + timedelta(hours=2),
}

# In the order they run in a normal week: outcomes before waivers, so the scan
# sees an up-to-date record — the same reason they are scheduled that way.
CATCH_UP_JOBS = tuple(CATCH_UP_HORIZON)

# Seconds before a keepalive retries a pass that could not reach Yahoo at all.
KEEPALIVE_RETRY_SECONDS = 60

# Catch-up can start from the keepalive, a paste and the refresh endpoint. One
# at a time: a second caller while one runs would snapshot the same failures
# and run the same jobs twice.
_CATCH_UP_LOCK = threading.Lock()


def _catch_up_runner(settings: Settings, job_id: str):
    return {
        "tuesday-outcomes": lambda: outcomes_job(settings),
        "tuesday-waivers": lambda: waiver_job(
            settings, job_id="tuesday-waivers", free_agents_only=False
        ),
        "wednesday-free-agents": lambda: waiver_job(
            settings, job_id="wednesday-free-agents", free_agents_only=True
        ),
        "thursday-lineup": lambda: lineup_job(settings, job_id="thursday-lineup"),
        "friday-lineup": lambda: lineup_job(settings, job_id="friday-lineup"),
        "sunday-sweep": lambda: lineup_job(settings, job_id="sunday-sweep"),
        "game-day-sweep": lambda: lineup_job(settings, job_id="game-day-sweep"),
    }[job_id]


def jobs_to_catch_up(settings: Settings, *, now: datetime | None = None) -> list[str]:
    """Jobs whose most recent run was stopped by the session, and still matter.

    The MOST RECENT run, so a job that has since succeeded, failed for a reason
    of its own, or is running right now is never replayed. That also stops a
    loop: a rerun writes a newer breadcrumb, and one that failed on the session
    again means the session is dead, so no catch-up runs at all.
    """
    from sqlmodel import desc, select

    from fantasy_bot.db import session_scope
    from fantasy_bot.db.models import RunBreadcrumb

    now = now or datetime.now(UTC)
    due: list[str] = []
    with session_scope(settings) as db:
        for job_id, horizon in CATCH_UP_HORIZON.items():
            latest = db.exec(
                select(RunBreadcrumb)
                .where(RunBreadcrumb.job == job_id)
                .order_by(desc(RunBreadcrumb.started_at))
                .limit(1)
            ).first()
            if latest is None or latest.status != "failed":
                continue
            if not is_session_failure(latest.detail):
                continue
            started = latest.started_at
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            if now < horizon(started):
                due.append(job_id)
    return due


def catch_up(settings: Settings) -> list[str]:
    """Rerun, in order, every job a dead session broke that still matters.

    Each job writes its own breadcrumb and sends its own alert, exactly as a
    scheduled run would. One job raising does not stop the next. Returns the
    jobs it ran; an empty list if another catch-up is already running.
    """
    if not _CATCH_UP_LOCK.acquire(blocking=False):
        log.info("scheduler.catch_up_already_running")
        return []
    try:
        try:
            due = jobs_to_catch_up(settings)
        except Exception as exc:  # noqa: BLE001 - a DB hiccup must not fail the keepalive
            log.error("scheduler.catch_up_lookup_failed", error=str(exc))
            return []
        for job_id in due:
            log.warning("scheduler.catching_up", job=job_id)
            try:
                _catch_up_runner(settings, job_id)()
            except Exception as exc:  # noqa: BLE001 - recorded by the job's own breadcrumb
                log.error("scheduler.catch_up_failed", job=job_id, error=str(exc))
        if due:
            TelegramNotifier(settings).send(
                "Yahoo session restored — reran missed jobs",
                "The session is signed in again, so these jobs, which had failed "
                f"on the dead session, were run again: {', '.join(due)}.\n\n"
                "Each sent its own result; a rerun that failed says so there.",
                Level.INFO,
            )
        return due
    finally:
        _CATCH_UP_LOCK.release()


def session_keepalive(settings: Settings) -> None:
    """Keep the Yahoo session alive, and recover what its death cost.

    Refreshes through a cookie jar (see `refresh_session`), so the cookies
    Yahoo rotates are kept rather than discarded. When the session is alive,
    reruns any job a dead session stopped while that job still matters — so
    every revival, automatic or a fresh paste, is a complete recovery with
    nobody having to remember what was missed.

    Three outcomes, kept apart because only one of them is news:
      alive    succeed, then catch up (outside this job's breadcrumb, so a long
               rerun never reads as a hung keepalive)
      expired  Yahoo's sign-in page. Page once per death — when the session was
               confirmed alive on the previous pass, or was just pasted — and
               let the daily session-health check keep paging after that
      unknown  a timeout, a 429, an interstitial. Retried once; if it persists,
               the breadcrumb fails but nobody is told the session expired,
               because nobody knows that
    """
    with record_run("session-keepalive", settings) as run:
        if not settings.bot_enabled:
            run.stage("disabled")
            run.fail("BOT_ENABLED is false")
            return

        store = SessionStore(Path(settings.data_dir) / "yahoo_session.json")
        before = store.load()
        run.stage("refresh")
        result = refresh_session(store, league_id=settings.yahoo_league_id)
        if not result.alive and not result.expired:
            run.stage("retry")
            time.sleep(KEEPALIVE_RETRY_SECONDS)
            result = refresh_session(store, league_id=settings.yahoo_league_id)

        if not result.alive and not result.expired:
            run.stage("unreachable")
            run.fail(f"keepalive could not confirm the session: {result.detail}")
            return

        if not result.alive:
            run.stage("dead")
            current = store.load()
            if before is not None and current is not None \
                    and current.fingerprint != before.fingerprint:
                # A fresh session landed while this pass was testing the old one
                # -- the minter's push. The death is of a session nobody uses.
                log.info("scheduler.keepalive_superseded_death")
                run.succeed("the session tested was replaced mid-check")
                return
            if _death_is_news(before):
                TelegramNotifier(settings).send(
                    "Yahoo session expired",
                    f"{result.detail}\n\nYahoo ended the session and the keepalive "
                    "could not renew it. The bot cannot read or set your lineup "
                    "until a new session is captured; whatever fails meanwhile is "
                    "rerun automatically once it is.\n\n"
                    f"Re-capture: {settings.engine_public_url}/admin/session/form",
                    Level.CRITICAL,
                )
            run.fail(f"Yahoo session is missing or expired: {result.detail}")
            return

        run.stage("alive")
        rotated = ", ".join(result.rotated) or "none"
        run.succeed(f"session alive; rotated: {rotated}")

    catch_up(settings)


def _death_is_news(before) -> bool:
    """Confirmed alive on the last pass, or pasted within the hour."""
    if before is None:
        return False
    now = time.time()
    if before.verified_at:
        return now - before.verified_at <= (KEEPALIVE_HOURS + 1) * 3600
    return now - before.captured_at <= 3600


def session_health(settings: Settings) -> None:
    """Page the user before the session dies, not after.

    This is also the heartbeat. It runs daily, and the watchdog fails when the
    newest breadcrumb is over 24 hours old — so this job going quiet is itself
    the signal that something is wrong, whatever it was supposed to report.
    """
    with record_run("session-health", settings) as run:
        run.stage("check")
        alive = _session_health(settings)
        if alive is None:
            # Not a failure, and deliberately not a page. Yahoo not answering
            # twice at 07:05 says nothing about the session, and failing here
            # made the 08:20 watchdog page "the bot is not managing your team"
            # on top of this job's own warning -- two alerts for one blip, the
            # second with the wrong cause. The keepalive retries every four
            # hours and pages if Yahoo stays unreachable or ends the session.
            run.stage("unconfirmed")
            run.succeed("could not reach Yahoo to confirm the session; the keepalive owns it")
            return
        run.stage("alive" if alive else "dead")
        if alive:
            run.succeed("session alive")
        else:
            run.fail("Yahoo session is missing or expired")


def _session_health(settings: Settings) -> bool | None:
    """True alive, False missing or expired (and paged), None if Yahoo did not
    answer clearly even after one retry."""
    notifier = TelegramNotifier(settings)
    store = SessionStore(Path(settings.data_dir) / "yahoo_session.json")
    session = store.load()

    if session is None:
        notifier.send(
            "Yahoo session missing",
            "No session cookie is stored, so the bot cannot read your league.\n\n"
            f"Re-capture: {settings.engine_public_url}/admin/session/form",
            Level.CRITICAL,
        )
        return False

    # The keepalive's own refresh, not the frozen-header probe: on 2026-10-13
    # the probe called a session dead that the refresh revived in one pass, and
    # two checks that can disagree about "alive" will eventually page the user
    # about a session that is fine.
    result = refresh_session(store, league_id=settings.yahoo_league_id)
    if not result.alive and not result.expired:
        time.sleep(KEEPALIVE_RETRY_SECONDS)
        result = refresh_session(store, league_id=settings.yahoo_league_id)
    if not result.alive and not result.expired:
        log.warning("scheduler.session_health_unconfirmed", detail=result.detail)
        return None
    if not result.alive:
        notifier.send(
            "Yahoo session expired",
            f"{result.detail}\n\nThe bot is blind until this is refreshed. No lineup "
            "will be set; jobs that fail meanwhile are rerun once it is.\n\n"
            f"Re-capture (about 30 seconds): {settings.engine_public_url}/admin/session/form",
            Level.CRITICAL,
        )
        return False

    # Age only means something for a session nothing is renewing. Once the
    # keepalive has verified it, liveness is checked every few hours and a death
    # pages within one pass — and capture age stopped predicting death: the
    # session revived on 2026-10-13 was 12.4 days old, past this threshold.
    age_days = session.age_seconds / 86400
    if age_days >= SESSION_WARN_AFTER_DAYS and not session.verified_at:
        # Escalated near a lock. The cookie is the single point of failure for
        # everything, and under autonomy a cookie that dies on Saturday means
        # the lineup is never set and the bot cannot say why. The same daily
        # 07:05 check runs on a Wednesday and on a Sunday morning; only one of
        # those is an emergency, and before this they read identically.
        hours = hours_until_lock()
        near_lock = hours <= SESSION_ESCALATE_WITHIN_HOURS
        urgency = (
            f"Kickoff is in {hours:.0f}h and this bot sets your lineup. "
            "Refresh it now."
            if near_lock
            else "Refreshing now avoids finding out on a Sunday morning."
        )
        notifier.send(
            "Yahoo session is getting old",
            f"Still working, but it is {age_days:.0f} days old and will expire "
            f"eventually. {urgency}\n\n"
            f"{settings.engine_public_url}/admin/session/form",
            Level.CRITICAL if near_lock else Level.WARNING,
        )
    log.info("session.health", alive=True, age_days=round(age_days, 1))
    return True


# An ALLOWLIST, not a blocklist. Only these mean the bot actually did its job.
#
# The blocklist version of this missed `unknown_rules`, `no_priority` and
# `disabled` — so a waiver scan that could not parse Yahoo's settings page (which
# the incident notes records has already broken twice) recommended nothing, every week,
# forever, and recorded success. An allowlist fails the other way: a status added
# to a job later shows up as a visible failure instead of silently passing, which
# is the direction you want to be wrong in.
#
# `unsupported_league` is the one deliberate exception: the waiver scan
# recognized a league format it cannot value (FAAB, a different playoff
# calendar) and told the user so, by name. That state is permanent for the
# season, so classing it as a failure would page through the watchdog every
# day about something nobody can fix by morning.
SUCCESS_STATUSES = frozenset({"ok", "unsupported_league"})

# The outcome sweep's sibling of the above, and an allowlist for the same reason.
# These mean "there was nothing to record", which is the normal state on
# most Tuesdays: before the league's first scoring week, after its last, and on
# any week already in the ledger. Everything else means a week WAS played and we
# still could not record it, which is a real failure and pages.
#
# Anything not named here fails, on purpose. A status invented later and left
# unclassified surfaces as a visible failure instead of passing quietly — and
# that is not hypothetical. `dry_run` used to land on the failure side by
# nobody's intent, which, now that tuesday-outcomes has a watchdog budget, would
# have paged daily through a job doing exactly what it was configured to do.
# `in_progress` is the current week with games still to play: normal from
# Thursday night to Monday night, and only ever reported for the current week.
BENIGN_OUTCOME_STATUSES = frozenset(
    {"ok", "already_recorded", "not_played", "no_such_week", "in_progress"}
)


def waiver_job(settings: Settings, *, job_id: str, free_agents_only: bool) -> None:
    # Both required, for lineup_job's reason: a default wrote breadcrumbs under a
    # name no watchdog budget knows, and a defaulted mode is how the Wednesday
    # pass would quietly start queueing claims.
    with record_run(job_id, settings) as run:
        run.stage("scan")
        result = run_waiver_scan(
            settings,
            week=current_nfl_week(settings),
            free_agents_only=free_agents_only,
        )
        status = str(result.get("status", "unknown"))
        run.stage(status)
        if status in SUCCESS_STATUSES:
            run.succeed(status)
        else:
            run.fail(str(result.get("detail", status)))
        log.info("scheduler.waivers_done", **result)


def calibration_job(settings: Settings) -> None:
    """Grade both projection sources and refit the blend. See jobs/calibrate.py.

    No week lookup here, on purpose: `current_nfl_week` fetches a Yahoo page,
    and this job needs nothing from Yahoo -- it reads which weeks are final off
    the calendar, so a dead cookie can neither stop it nor shift it a week.
    """
    with record_run("tuesday-calibration", settings) as run:
        run.stage("calibrate")
        result = run_projection_calibration(settings)
        run.stage(result.status)
        if result.status in CALIBRATION_SUCCESS:
            run.succeed(result.detail)
        else:
            run.fail(result.detail or result.status)
        log.info("scheduler.calibration_done", status=result.status, detail=result.detail)


def lineup_job(settings: Settings, *, job_id: str) -> None:
    # job_id is required, not defaulted. A default wrote breadcrumbs under a name
    # no watchdog budget knows about, which is the same as not writing them.
    with record_run(job_id, settings) as run:
        run.stage("decide")
        result = run_weekly_lineup(
            settings, week=current_nfl_week(settings), job_id=job_id
        )
        run.stage(result.status)
        if result.status in SUCCESS_STATUSES:
            run.succeed(result.detail or result.status)
        else:
            run.fail(result.detail or result.status)
        log.info("scheduler.lineup_done", status=result.status, notified=result.notified)


def veto_worker_job(settings: Settings) -> None:
    """The veto queue's worker, on a short interval.

    **Breadcrumbs are thinned deliberately.** At a two-minute interval an
    unconditional `record_run` writes ~720 rows a day, which buries every other
    job in `/api/runs` and makes the table useless to a human — the audience it
    exists for. So a pass that touched nothing writes nothing, and a heartbeat
    goes in once an hour so the watchdog can still tell "idle" from "dead".

    The budget in JOB_BUDGET_MINUTES is set against that heartbeat, not against
    the interval.
    """
    global _LAST_WORKER_HEARTBEAT

    now = time.monotonic()
    due_heartbeat = (now - _LAST_WORKER_HEARTBEAT) >= _WORKER_HEARTBEAT_SECONDS

    # Peek before opening a breadcrumb, so an idle pass costs one indexed query
    # and no write. A failure here is reported by the next pass that does open
    # one; it must not take the worker down.
    try:
        outcome = run_veto_worker(settings)
    except Exception as exc:  # noqa: BLE001 - the worker must survive its own bugs
        log.error("scheduler.veto_worker_raised", error=str(exc))
        with record_run("veto-worker", settings) as run:
            run.fail(f"worker raised {type(exc).__name__}: {exc}")
        _LAST_WORKER_HEARTBEAT = now
        return

    if not outcome.touched and not due_heartbeat:
        return

    _LAST_WORKER_HEARTBEAT = now
    with record_run("veto-worker", settings) as run:
        run.stage("sweep")
        if outcome.failed:
            # A move the bot could not make is not a healthy pass, and the
            # watchdog should be able to see it without reading logs.
            run.fail(
                f"{outcome.failed} proposal(s) could not be executed; "
                f"{outcome.executed} executed, {outcome.expired} expired, "
                f"{outcome.reclaimed} reclaimed"
            )
        else:
            run.succeed(
                f"executed {outcome.executed}, expired {outcome.expired}, "
                f"reclaimed {outcome.reclaimed}"
                if outcome.touched
                else "idle"
            )


# Tuesday and Wednesday, Pacific: the only days a week can be over and still
# be Yahoo's current one. Yahoo rolls the current week over by the Tuesday
# sweep, so this matters for the season's last week, which stays current
# after its Monday game. Earlier weeks are never subject to it: a week before
# the current one has finished by definition.
FINAL_WEEK_DAYS = frozenset({1, 2})  # datetime.weekday(): Tuesday, Wednesday


def _pacific_now() -> datetime:
    return datetime.now(PACIFIC)


def current_week_may_be_final() -> bool:
    return _pacific_now().weekday() in FINAL_WEEK_DAYS


def outcomes_job(settings: Settings) -> None:
    """Score every week that has been played and is not in the ledger yet.

    Every unscored week, not just the last one, and that is the point. A single
    `current - 1` had no retry anywhere: a week refused for any reason — a dead
    cookie on Tuesday morning, a timeout, a game still in progress — was lost
    permanently, because nothing would ever ask about it again. The ledger is
    append-only and the only record of whether this engine is worth running, so
    a silently missing week is the most expensive kind of gap it can have.

    Sweeping is cheap and self-correcting instead: weeks already recorded return
    `already_recorded` without a fetch, and weeks not yet played refuse quietly.
    The current week is included so the final week of the season gets scored —
    with `current - 1` alone, week 17 would never be.
    """
    with record_run("tuesday-outcomes", settings) as run:
        # BOT_ENABLED first, ahead of the week lookup — which is a Yahoo fetch,
        # and a disabled bot should not be touching Yahoo at all. `current` used
        # to be resolved before anything was checked.
        if not settings.bot_enabled:
            run.stage("disabled")
            run.fail("BOT_ENABLED is false")
            return

        # The token is validated here, before the sweep, and not only inside
        # `run_week_outcomes`. On most Tuesdays every week is already recorded,
        # so that inner check is never reached — meaning a token that died in
        # October would first be discovered by the week it was needed to report.
        # AGENTS.md puts the validation ahead of the work for exactly this.
        notifier = TelegramNotifier(settings)
        check = notifier.verify()
        if not check.delivered:
            run.stage("telegram_dead")
            run.fail(f"telegram unusable: {check.detail}")
            return

        current = current_nfl_week(settings)
        ledger = Ledger(settings.data_dir)
        statuses: dict[int, str] = {}
        announced = False

        for week in range(1, current + 1):
            if ledger.has_outcome(week):
                continue
            if week == current and not current_week_may_be_final():
                # Not fetched at all. Nothing on Yahoo's pages says a week is
                # FINAL: a game in progress already shows points, so the
                # per-starter checks pass mid-game, and the opponent's games are
                # never checked. A Sunday-night catch-up would then have written
                # a half-played week, possibly with the wrong `won`, into a
                # ledger that is append-only. Scheduled runs never get here on a
                # Thursday-to-Monday; catch-up reruns do.
                statuses[week] = "in_progress"
                continue
            run.stage(f"week-{week}")
            result = run_week_outcomes(settings, week=week, in_progress=week == current)
            statuses[week] = result.status
            announced = announced or result.notified
            # Stop sweeping forward once a week has not been played: every later
            # week is in the same state, and each attempt costs two page fetches.
            #
            # ONLY `not_played`. `no_such_week` used to break here too, and that
            # cost this league its entire season of scoring: its schedule starts
            # at week 2, so week 1 answers `no_such_week`, the sweep stopped
            # there, and week 2 was never attempted — on 2026-09-22 the
            # breadcrumb read `stages: ["week-1"], status: success` while the
            # ledger stayed empty. Reported success, scored nothing, every
            # Tuesday, silently.
            #
            # The two statuses look alike and are opposite. `not_played` is
            # about TIME — this week has not happened, so no later one has
            # either. `no_such_week` is about the SCHEDULE — this week is
            # before the league's first, which says nothing whatsoever about
            # the weeks after it. Only the first generalizes forward.
            #
            # Skipping rather than stopping brings back the waste the break was
            # added to remove: weeks below the league's first scoring week are
            # re-fetched every Tuesday. That cost is bounded and small — one
            # week here, two page fetches — and it buys back the thing the
            # ledger exists for. If it ever needs removing, the fix is to learn
            # the first scoring week, not to stop the sweep.
            if result.status == "not_played":
                break

        # A sweep that wrote nothing is the NORMAL state for most of the week, so
        # it must count as a success — see BENIGN_OUTCOME_STATUSES above for why
        # this is spelled as an allowlist.
        failures = {
            week: status
            for week, status in statuses.items()
            if status not in BENIGN_OUTCOME_STATUSES
        }
        # `recorded_unreported` counts as recorded here even though it fails the
        # run above, and both are right: the ledger row exists and will never be
        # written again, so calling the week unrecorded would be false — while
        # the fact that the user was not told is a real failure that must page.
        recorded = [
            week
            for week, status in statuses.items()
            if status in ("ok", "recorded_unreported")
        ]
        if failures:
            run.fail(f"weeks that could not be scored: {failures}")
        else:
            run.succeed(f"recorded {recorded}" if recorded else "nothing new to score")

        if not announced and not recorded:
            # Nothing above sent a message: every week was already in the ledger,
            # or the only ones left have not been played. Both are normal, and
            # both are indistinguishable from a job that died before it got to
            # the reporting line — so the sweep says so itself rather than going
            # quiet. Once per run, never once per week, so a five-week backlog
            # is one message and not five.
            #
            # `not recorded` as well as `not announced`, because a week that
            # scored but could not announce leaves `announced` false — and
            # sending "found nothing to record" after recording a week would be
            # a plain lie told by the one message meant to prove the job ran.
            scored = sorted(week for week in range(1, current + 1) if ledger.has_outcome(week))
            notifier.send(
                "Week outcomes — nothing new to score",
                (
                    f"Swept weeks 1 to {current} and found nothing to record.\n\n"
                    + (
                        f"Weeks already in the calibration ledger: "
                        f"{', '.join(str(w) for w in scored)}."
                        if scored
                        else "The calibration ledger is still empty — no week of "
                        "this league's schedule has been played and scored yet."
                    )
                    + "\n\nThis is the normal state before the season's first "
                    "scoring week and after the last one. The sweep runs again "
                    "next Tuesday."
                ),
                Level.INFO,
            )
        log.info(
            "scheduler.outcomes_done",
            current_week=current,
            weeks=statuses,
            announced=announced,
        )


LINEUP_MISFIRE_GRACE_SECONDS = 30 * 60

# (day, hour, minute) PT of each game-day sweep, and the window it serves:
#   Thu 16:30  Thursday night, 5:15 PM PT (inactives 3:45)
#   Sun 12:20  the late window, 1:05 / 1:25 PM PT (inactives 11:35 / 11:55)
#   Sun 16:35  Sunday night, 5:20 PM PT (inactives 3:50)
#   Mon 16:30  Monday night, 5:15 PM PT (inactives 3:45)
# Each leaves the sweep's 20-minute veto window and a margin before kickoff.
GAME_DAY_SWEEP_TIMES = (
    ("thu", 16, 30),
    ("sun", 12, 20),
    ("sun", 16, 35),
    ("mon", 16, 30),
)
SWEEP_MISFIRE_GRACE_SECONDS = 15 * 60


def build_scheduler(settings: Settings) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=PACIFIC)

    def cron(**kwargs) -> CronTrigger:
        return CronTrigger(timezone=PACIFIC, **kwargs)

    def catch_up(job_id: str) -> dict:
        """Run now if a dated early run fell due in the last grace window.

        The jobstore is in memory, so a container that restarts across a dated
        run's minute -- a redeploy at 7:00 AM on Christmas -- rebuilds the
        schedule from `now` and the run is simply gone; misfire grace cannot
        help a job that no longer knows it was due. A rerun of a run that did
        complete is harmless: the lineup job re-derives from current state and
        D3 adopts an identical proposal rather than making a second one.
        """
        now = datetime.now(UTC)
        grace = timedelta(seconds=LINEUP_MISFIRE_GRACE_SECONDS)
        missed = [run for run in early_runs(job_id) if now - grace <= run <= now]
        if missed:
            log.warning("scheduler.early_run_caught_up", job=job_id, due=missed[-1].isoformat())
            return {"next_run_time": now}
        return {}

    def with_early_runs(job_id: str, regular: CronTrigger):
        """The regular cron plus a dated run before each early kickoff the job
        precedes (`locks.EARLY_KICKOFFS`): Week 12's Wednesday game, Black
        Friday, Christmas. Same job id, so the watchdog's budget covers it."""
        # A one-shot CronTrigger pinned to the minute, NOT a DateTrigger. A
        # DateTrigger fires only when it has no previous fire time, and inside
        # an OrTrigger that time is shared: after the first ordinary Thursday
        # run every dated run returned None and would never have fired. It also
        # reports a date already past as due. A cron computes forward from now.
        dated = [
            cron(year=local.year, month=local.month, day=local.day,
                 hour=local.hour, minute=local.minute)
            for local in (run.astimezone(PACIFIC) for run in early_runs(job_id))
        ]
        return OrTrigger([regular, *dated]) if dated else regular

    scheduler.add_job(
        lambda: session_health(settings), cron(hour=7, minute=5),
        id="session-health", replace_existing=True,
    )
    # Its first pass is at boot, not four hours after it: a deploy is exactly
    # when someone is waiting to see whether the session is alive, and a
    # revival's catch-up should not sit out the interval.
    scheduler.add_job(
        lambda: session_keepalive(settings),
        IntervalTrigger(hours=KEEPALIVE_HOURS),
        id="session-keepalive", replace_existing=True,
        next_run_time=datetime.now(UTC) + timedelta(seconds=30),
        misfire_grace_time=KEEPALIVE_HOURS * 3600, coalesce=True, max_instances=1,
    )
    scheduler.add_job(
        lambda: outcomes_job(settings), cron(day_of_week="tue", hour=6, minute=20),
        id="tuesday-outcomes", replace_existing=True,
    )
    # Between outcomes and the waiver scan: every game is final, and the scan
    # should price the wire on the newest fit. Needs no Yahoo session.
    scheduler.add_job(
        lambda: calibration_job(settings), cron(day_of_week="tue", hour=6, minute=30),
        id="tuesday-calibration", replace_existing=True,
    )
    scheduler.add_job(
        lambda: waiver_job(settings, job_id="tuesday-waivers", free_agents_only=False),
        cron(day_of_week="tue", hour=6, minute=40),
        id="tuesday-waivers", replace_existing=True,
    )
    # After Yahoo's claim run (01:00 PT, `locks.WAIVER_RUN`; measured 1:13 AM),
    # when a lost claim is final and every player nobody claimed has cleared to
    # free agency. Immediate adds only -- see `run_waiver_scan`. 9:00 rather than
    # straight after the run so the user reads the alert awake, and it still leaves
    # the 12-hour veto window closing Wednesday night, ahead of Thursday's lock.
    scheduler.add_job(
        lambda: waiver_job(
            settings, job_id="wednesday-free-agents", free_agents_only=True
        ),
        cron(day_of_week="wed", hour=9, minute=0),
        id="wednesday-free-agents", replace_existing=True,
    )
    # Before Thursday's kickoff. Without it, nothing decided a Thursday player at
    # all: the Friday run found him locked into whatever slot last week left him
    # in. 8:00 AM PT beats the earliest Thursday kickoff (Thanksgiving, 9:30 AM
    # PT); see THURSDAY_LOCK. Pacific, so it follows DST like the games do.
    # Misfire grace, because APScheduler's default is ONE SECOND: a restart or a
    # slow tick at the minute a lineup run is due drops it silently. A weekly
    # run comes back next week; the dated early runs (Christmas is the Week 16
    # semifinal) never do. Thirty minutes is well inside every early run's
    # three-hour lead and the Thursday and Friday deadlines; the sweep's is
    # shorter because its deadline is twenty-five minutes out. `coalesce` so a
    # backlog is one run, never several.
    scheduler.add_job(
        lambda: lineup_job(settings, job_id="thursday-lineup"),
        with_early_runs("thursday-lineup", cron(day_of_week="thu", hour=8, minute=0)),
        id="thursday-lineup", replace_existing=True,
        misfire_grace_time=LINEUP_MISFIRE_GRACE_SECONDS, coalesce=True,
        **catch_up("thursday-lineup"),
    )
    scheduler.add_job(
        lambda: lineup_job(settings, job_id="friday-lineup"),
        with_early_runs("friday-lineup", cron(day_of_week="fri", hour=15, minute=25)),
        id="friday-lineup", replace_existing=True,
        misfire_grace_time=LINEUP_MISFIRE_GRACE_SECONDS, coalesce=True,
        **catch_up("friday-lineup"),
    )
    scheduler.add_job(
        lambda: lineup_job(settings, job_id="sunday-sweep"),
        cron(day_of_week="sun", hour=9, minute=30),
        id="sunday-sweep", replace_existing=True,
        misfire_grace_time=SWEEP_MISFIRE_GRACE_SECONDS, coalesce=True,
    )
    # After each later window's inactives are announced (about 90 minutes before
    # kickoff), so a starter ruled out at 11:35 AM for a 1:05 PM game is benched
    # rather than left to score zero. The 9:30 AM sweep cannot know: it runs
    # before those lists exist. Silent unless the lineup changes or a slot is
    # empty (`weekly.GAME_DAY_SWEEP`). Each run's deadline is the kickoff of the
    # players it moves. Pacific, so they follow DST like the games.
    scheduler.add_job(
        lambda: lineup_job(settings, job_id="game-day-sweep"),
        OrTrigger([cron(day_of_week=day, hour=hour, minute=minute)
                   for day, hour, minute in GAME_DAY_SWEEP_TIMES]),
        id="game-day-sweep", replace_existing=True,
        misfire_grace_time=SWEEP_MISFIRE_GRACE_SECONDS, coalesce=True,
    )
    scheduler.add_job(
        lambda: veto_worker_job(settings),
        IntervalTrigger(minutes=settings.veto_worker_interval_minutes),
        id="veto-worker", replace_existing=True,
        # APScheduler's default misfire_grace_time is ONE SECOND: a tick delayed
        # past that by a slow pass or a busy event loop is dropped silently.
        # For this job a dropped tick is not a delay, it is a decision — the
        # Sunday sweep's window closes at 9:50 against a 9:55 deadline, and
        # `expire_overdue` runs before `claim_due`, so one missed tick expires a
        # lineup instead of setting it.
        misfire_grace_time=int(settings.veto_worker_interval_minutes * 60),
        # And never run two passes at once. The default is already 1; stated
        # because it is load-bearing here rather than incidental.
        max_instances=1,
    )
    log.info("scheduler.configured", jobs=[j.id for j in scheduler.get_jobs()])
    return scheduler
