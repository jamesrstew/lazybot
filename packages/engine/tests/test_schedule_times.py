"""When the scheduled pieces run relative to one another, in both DST regimes.

The engine's own jobs are Pacific-zoned `CronTrigger`s, so they follow DST with
the games. The watchdog is a GitHub Actions cron, which is UTC-only, so it
shifts an hour against every engine job when PST begins on November 1 -- mid
season. These pin the orderings that shift must not break, reading the cron out
of the workflow file itself so an edit there is checked here.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from pydantic import SecretStr

from fantasy_bot.config import Settings
from fantasy_bot.jobs.locks import THURSDAY_LOCK, WAIVER_RUN

PACIFIC = ZoneInfo("America/Los_Angeles")
WATCHDOG = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "watchdog.yml"

# A Sunday on each side of the November 1, 2026 change.
PDT_SUNDAY = date(2026, 10, 25)
PST_SUNDAY = date(2026, 11, 8)


def watchdog_time_utc() -> time:
    """The one daily cron in watchdog.yml, as a UTC time of day."""
    crons = re.findall(r"cron:\s*'([^']+)'", WATCHDOG.read_text())
    assert len(crons) == 1, f"expected one watchdog schedule, found {crons}"
    minute, hour, dom, month, dow = crons[0].split()
    assert (dom, month, dow) == ("*", "*", "*"), "the watchdog is meant to run daily"
    return time(int(hour), int(minute))


def watchdog_local(day: date) -> datetime:
    return datetime.combine(day, watchdog_time_utc(), tzinfo=UTC).astimezone(PACIFIC)


def pt(day: date, hh: int, mm: int) -> datetime:
    return datetime.combine(day, time(hh, mm), tzinfo=PACIFIC)


@pytest.fixture
def jobs(tmp_path):
    from fantasy_bot.jobs.scheduler import build_scheduler

    settings = Settings(
        _env_file=None, data_dir=str(tmp_path),
        telegram_bot_token=SecretStr("stub"), telegram_chat_id="stub",
    )
    return {job.id: job for job in build_scheduler(settings).get_jobs()}


@pytest.mark.parametrize("day", [PDT_SUNDAY, PST_SUNDAY], ids=["PDT", "PST"])
class TestTheWatchdogAcrossTheChange:
    """GitHub delays scheduled runs -- often by tens of minutes -- but never runs
    one early, so the nominal time is the EARLIEST the probe can fire. Each
    ordering below is checked at that point."""

    def test_it_runs_after_the_daily_heartbeat(self, day):
        """session-health (7:05 PT) is the 26-hour heartbeat the probe reads.
        Probing before it would read yesterday's, and miss today's failure."""
        assert watchdog_local(day) - pt(day, 7, 5) >= timedelta(minutes=10)

    def test_a_dead_engine_is_caught_with_time_to_set_a_lineup_by_hand(self, day):
        """The point on a Sunday: page while the sweep (9:30 PT) and the 10:00
        AM lock are still ahead. An hour is the least useful warning."""
        assert pt(day, 9, 30) - watchdog_local(day) >= timedelta(hours=1)


class TestTheWednesdayFreeAgentPass:
    def test_it_is_registered_with_its_own_budget(self, jobs):
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES

        assert "wednesday-free-agents" in jobs
        assert JOB_BUDGET_MINUTES["wednesday-free-agents"] >= 7 * 24 * 60

    @pytest.mark.parametrize(
        "after",
        [datetime(2026, 10, 26, tzinfo=PACIFIC), datetime(2026, 11, 2, tzinfo=PACIFIC)],
        ids=["PDT", "PST"],
    )
    def test_it_fires_wednesday_after_the_claim_run_and_before_thursday(self, jobs, after):
        fire = jobs["wednesday-free-agents"].trigger.get_next_fire_time(None, after)
        local = fire.astimezone(PACIFIC)
        assert local.weekday() == 2  # Wednesday
        assert local.time() > WAIVER_RUN
        # The CONFIGURED veto window still closes before Thursday's lock, so an
        # ordinary Wednesday add is not squeezed by its deadline clamp.
        window = timedelta(minutes=Settings(_env_file=None).veto_window_minutes_waiver)
        thursday_lock = datetime.combine(
            local.date() + timedelta(days=1), THURSDAY_LOCK, tzinfo=PACIFIC
        )
        assert local + window < thursday_lock


class TestAnAddLandsBeforeItsPlayerCanLock:
    """This league moves players to waivers at gametime, so an add executed
    after a kickoff silently becomes a week-long claim."""

    def test_week_12s_wednesday_game_bounds_the_wednesday_pass(self):
        """9:00 AM proposal, 5:00 PM GB @ LA, and a 12-hour window that used
        to close at 9:00 PM -- four hours after the kickoff."""
        from fantasy_bot.jobs.locks import next_add_deadline

        now = datetime(2026, 11, 25, 9, 0, tzinfo=PACIFIC)
        assert next_add_deadline(now) == datetime(2026, 11, 25, 16, 55, tzinfo=PACIFIC)

    def test_an_ordinary_week_is_bounded_by_thursday_not_sunday(self):
        from fantasy_bot.jobs.locks import next_add_deadline

        now = datetime(2026, 10, 6, 6, 40, tzinfo=PACIFIC)  # a Tuesday scan
        assert next_add_deadline(now) == datetime(2026, 10, 8, 9, 25, tzinfo=PACIFIC)

    def test_after_thursday_it_is_sundays_lock(self):
        from fantasy_bot.jobs.locks import next_add_deadline, next_lock

        now = datetime(2026, 10, 9, 12, 0, tzinfo=PACIFIC)  # a Friday
        assert next_add_deadline(now) == next_lock(now)


class TestTheWaiverCycle:
    @pytest.mark.parametrize(
        ("now", "start"),
        [
            (datetime(2026, 10, 6, 6, 40, tzinfo=PACIFIC), datetime(2026, 10, 6, tzinfo=PACIFIC)),
            (datetime(2026, 10, 7, 9, 0, tzinfo=PACIFIC), datetime(2026, 10, 6, tzinfo=PACIFIC)),
            (datetime(2026, 10, 12, 23, 59, tzinfo=PACIFIC), datetime(2026, 10, 6, tzinfo=PACIFIC)),
            (datetime(2026, 10, 13, 0, 0, tzinfo=PACIFIC), datetime(2026, 10, 13, tzinfo=PACIFIC)),
            # Across the DST change: Tuesday midnight PST, not an hour off.
            (datetime(2026, 11, 4, 9, 0, tzinfo=PACIFIC), datetime(2026, 11, 3, tzinfo=PACIFIC)),
        ],
    )
    def test_it_starts_at_the_most_recent_tuesday_midnight(self, now, start):
        from fantasy_bot.jobs.locks import waiver_cycle_start

        assert waiver_cycle_start(now) == start.astimezone(UTC)

    @pytest.mark.parametrize(
        ("job_id", "free_agents_only"),
        [("tuesday-waivers", False), ("wednesday-free-agents", True)],
    )
    def test_each_pass_scans_in_its_own_mode(
        self, jobs, monkeypatch, job_id, free_agents_only
    ):
        """The Wednesday pass must never run in claim mode: a claim queued then
        would sit at Yahoo for a week beside next Tuesday's."""
        import fantasy_bot.jobs.scheduler as scheduler

        calls: list[dict] = []
        crumbs: list[str] = []

        @contextmanager
        def fake_record_run(name, settings):
            crumbs.append(name)
            yield SimpleNamespace(
                stage=lambda *a: None, succeed=lambda *a: None, fail=lambda *a: None
            )

        monkeypatch.setattr(scheduler, "record_run", fake_record_run)
        monkeypatch.setattr(scheduler, "current_nfl_week", lambda s: 5)
        monkeypatch.setattr(
            scheduler, "run_waiver_scan",
            lambda settings, **kw: calls.append(kw) or {"status": "ok"},
        )

        jobs[job_id].func()

        assert calls == [{"week": 5, "free_agents_only": free_agents_only}]
        assert crumbs == [job_id], "breadcrumb must be written under the job's own id"


@pytest.mark.parametrize(
    "after",
    [datetime(2026, 10, 5, tzinfo=PACIFIC), datetime(2026, 11, 2, tzinfo=PACIFIC)],
    ids=["PDT", "PST"],
)
class TestALineupRunFollowsEveryTransaction:
    """A drop of a starter leaves an `(Empty)` slot that only a lineup run fills.

    There is deliberately no lineup re-run triggered from the transaction
    executor; the schedule is what guarantees one. Week 5 of 2026 is the case:
    Tuesday's claim dropped the starting TE, Yahoo's claim run emptied the slot
    early Wednesday, and Thursday's lineup run was due to start the bench TE --
    it refused on a verifier bug instead (fixed by counting `(Empty)` rows), not
    for want of a run. These pin the ordering that makes a trigger unnecessary:
    every transaction lands before a lineup run, which lands before the lock.
    """

    def test_a_claim_clears_before_thursdays_lineup_run(self, jobs, after):
        tuesday = jobs["tuesday-waivers"].trigger.get_next_fire_time(None, after)
        tuesday = tuesday.astimezone(PACIFIC)
        claim_run = datetime.combine(
            tuesday.date() + timedelta(days=1), WAIVER_RUN, tzinfo=PACIFIC
        )
        lineup = jobs["thursday-lineup"].trigger.get_next_fire_time(None, claim_run)
        lineup = lineup.astimezone(PACIFIC)
        assert lineup.weekday() == 3 and lineup.date() - tuesday.date() == timedelta(days=2)

    def test_a_wednesday_add_executes_before_thursdays_lineup_run(self, jobs, after):
        fire = jobs["wednesday-free-agents"].trigger.get_next_fire_time(None, after)
        window = timedelta(minutes=Settings(_env_file=None).veto_window_minutes_waiver)
        executed = (fire + window).astimezone(PACIFIC)
        lineup = jobs["thursday-lineup"].trigger.get_next_fire_time(None, fire)
        lineup = lineup.astimezone(PACIFIC)
        assert executed < lineup, "the add would land after the run meant to slot it"
        assert lineup.date() == executed.date() + timedelta(days=1)

    def test_thursdays_run_executes_before_thursdays_lock(self, jobs, after):
        fire = jobs["thursday-lineup"].trigger.get_next_fire_time(None, after)
        local = fire.astimezone(PACIFIC)
        window = timedelta(minutes=Settings(_env_file=None).veto_window_minutes_thursday)
        lock = datetime.combine(local.date(), THURSDAY_LOCK, tzinfo=PACIFIC)
        assert local + window < lock
