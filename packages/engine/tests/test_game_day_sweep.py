"""Game day: the sweeps after each later window's inactives, and the page they read.

The 9:30 AM Sunday sweep runs before the late window's inactives exist, so a
starter ruled out at 11:35 for a 1:05 PM game used to start and score zero.
And once any starter has played, the page no longer looks like anything a
fixture has captured -- so the checks and records built on an unplayed page
have to stop assuming one.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta

import pytest
from pydantic import SecretStr

from fantasy_bot.config import Settings
from fantasy_bot.ingest.verify import verify_team_page
from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer, ParsedRoster
from fantasy_bot.jobs.locks import PACIFIC
from tests.test_weekly import _proposals, _snapshot, wired  # noqa: F401 - fixture


def kickoff_in(hours: float) -> str:
    """A scheduled status `hours` from now, in Yahoo's Eastern time."""
    from zoneinfo import ZoneInfo

    at = (datetime.now(UTC) + timedelta(hours=hours)).astimezone(ZoneInfo("America/New_York"))
    return at.strftime("%a %-I:%M %p vs LAC").replace("AM", "am").replace("PM", "pm")


class TestVerificationOnAGameDayPage:
    def page(self, published):
        roster = ParsedRoster(
            players=[ParsedPlayer("1", "A", "QB", "SF", "QB"),
                     ParsedPlayer("2", "B", "K", "SF", "K")],
            parsed=True,
        )
        return dict(
            page_html="<title>Mine - L | Yahoo</title>",
            roster=roster,
            projections={"1": 20.0, "2": 8.0},
            matchup=ParsedMatchup(published_totals=published),
            expected_team_name="Mine",
            expected_starters=2,
            active_roster_size=14,
        )

    def failures(self, report):
        return [f for f in report.failures if f.startswith("total_reconciles")]

    def test_before_kickoff_the_total_must_still_reconcile(self):
        report = verify_team_page(**self.page((50.0, 90.0)))
        assert self.failures(report)

    def test_once_a_starter_has_kicked_off_it_is_not_demanded(self):
        report = verify_team_page(**self.page((50.0, 90.0)), started=frozenset({"2"}))
        assert not self.failures(report)
        assert any("already kicked off" in n for n in report.notes)

    def test_a_bench_player_who_has_played_changes_nothing(self):
        report = verify_team_page(**self.page((50.0, 90.0)), started=frozenset({"9"}))
        assert self.failures(report)


def _with(snapshot, *, statuses=None, injury=None):
    players = snapshot.players
    if injury:
        players = [replace(p, injury=injury.get(p.yahoo_id, p.injury)) for p in players]
    return replace(snapshot, players=players, game_statuses=statuses or {})


class TestTheSweepIsQuietUnlessItMatters:
    def test_no_change_sends_nothing_and_queues_nothing(self, wired):  # noqa: F811
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        result = run_weekly_lineup(settings, week=2, job_id="game-day-sweep")
        assert result.status == "ok" and not result.notified
        assert notifier.sent == [] and _proposals(settings) == []

    def test_a_late_scratch_is_benched_before_his_kickoff(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        # WR Two plays in the late window and was just ruled out.
        late = kickoff_in(1.0)
        hurt = _with(_snapshot(), injury={"wr2": "O"},
                     statuses={"wr2": late, "bn1": kickoff_in(1.5)})
        monkeypatch.setattr(job, "fetch_team", lambda **_k: hurt)

        before = datetime.now(UTC)
        result = job.run_weekly_lineup(settings, week=2, job_id="game-day-sweep")

        assert result.status == "ok" and notifier.sent
        [row] = _proposals(settings)
        deadline = row.deadline.replace(tzinfo=UTC)
        # Bound by the moved player's kickoff, minus the margin.
        assert deadline <= before + timedelta(hours=1) - timedelta(minutes=4)
        assert row.execute_at.replace(tzinfo=UTC) < deadline

    @pytest.mark.parametrize("job_id,level", [
        ("game-day-sweep", "warning"), ("sunday-sweep", "critical"),
    ])
    def test_a_failed_read_is_a_warning_only_for_a_sweep(
        self, wired, monkeypatch, job_id, level,  # noqa: F811
    ):
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        bad = replace(_snapshot(), report=VerificationReport(
            checks_run=1, failures=["starter_count: 8 starters"]))
        monkeypatch.setattr(job, "fetch_team", lambda **_k: bad)
        job.run_weekly_lineup(settings, week=2, job_id=job_id)
        [(title, body, sent_level)] = notifier.sent
        assert str(sent_level).lower().endswith(level)
        if job_id == "game-day-sweep":
            assert "still stands" in body and "manually this week" not in body

    def test_the_regular_runs_still_report_a_quiet_week(self, wired):  # noqa: F811
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2, job_id="sunday-sweep")
        assert len(notifier.sent) == 1


class TestPlayedPlayersAreNotPredictions:
    def test_the_ledger_and_archive_leave_out_whoever_has_played(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.calibration.ledger import Ledger
        from fantasy_bot.jobs import weekly as job

        settings, _, _ = wired
        # Every row carries a status, as every captured page does; only the
        # kicker's game is over.
        later = kickoff_in(3.0)
        played = _with(_snapshot(), statuses={
            **{p.yahoo_id: later for p in _snapshot().players},
            "k1": "Final W 24-10 vs Cle",
        })
        monkeypatch.setattr(job, "fetch_team", lambda **_k: played)
        archived: list[str] = []
        real = job.prepare_consensus

        def spy(data_dir, *, players, **kw):
            archived.extend(p.yahoo_id for p in players)
            return real(data_dir, players=players, **kw)

        monkeypatch.setattr(job, "prepare_consensus", spy)
        job.run_weekly_lineup(settings, week=2, job_id="sunday-sweep")

        recorded = {r["player_id"] for r in Ledger(settings.data_dir).read("predictions")}
        assert "k1" not in recorded and "qb1" in recorded
        assert "k1" not in archived and "qb1" in archived


SUNDAY = date(2026, 10, 18)
MONDAY = date(2026, 10, 19)
THURSDAY = date(2026, 10, 22)


@pytest.fixture
def jobs(tmp_path):
    from fantasy_bot.jobs.scheduler import build_scheduler

    settings = Settings(_env_file=None, data_dir=str(tmp_path),
                        telegram_bot_token=SecretStr("stub"), telegram_chat_id="stub")
    return {job.id: job for job in build_scheduler(settings).get_jobs()}


class TestTheSchedule:
    def fires(self, job, start: datetime, n: int) -> list[datetime]:
        out, prev = [], None
        now = start
        for _ in range(n):
            nxt = job.trigger.get_next_fire_time(prev, now)
            out.append(nxt.astimezone(PACIFIC))
            prev, now = nxt, nxt + timedelta(seconds=1)
        return out

    def test_it_fires_after_each_windows_inactives(self, jobs):
        start = datetime.combine(date(2026, 10, 17), time(0, 0), tzinfo=PACIFIC)
        got = [(d.date(), d.hour, d.minute) for d in self.fires(jobs["game-day-sweep"], start, 4)]
        assert got == [(SUNDAY, 12, 20), (SUNDAY, 16, 35), (MONDAY, 16, 30), (THURSDAY, 16, 30)]

    @pytest.mark.parametrize("hh,mm,kick_h,kick_m", [
        (16, 30, 17, 15), (12, 20, 13, 5), (16, 35, 17, 20),
    ])
    def test_each_leaves_the_veto_window_before_kickoff(self, hh, mm, kick_h, kick_m):
        window = timedelta(minutes=Settings(_env_file=None).veto_window_minutes_sweep)
        run = datetime.combine(SUNDAY, time(hh, mm))
        kickoff = datetime.combine(SUNDAY, time(kick_h, kick_m))
        assert run + window + timedelta(minutes=10) <= kickoff

    def test_it_does_not_page_long_after_a_miss(self):
        from fantasy_bot.jobs.scheduler import CATCH_UP_HORIZON

        started = datetime(2026, 10, 18, 19, 20, tzinfo=UTC)
        assert CATCH_UP_HORIZON["game-day-sweep"](started) == started + timedelta(hours=2)


class TestALockIsReadTwoWays:
    """No capture has shown a live game's status cell. Moving a player whose
    lock was missed makes Yahoo refuse the whole lineup."""

    def statuses(self, **override):
        later = kickoff_in(3.0)
        return {**{p.yahoo_id: later for p in _snapshot().players}, **override}

    def test_a_score_on_the_row_is_a_lock(self):
        from fantasy_bot.ingest.yahoo_html import PlayerPoints
        from fantasy_bot.jobs.weekly import is_locked

        snap = replace(_with(_snapshot(), statuses=self.statuses(wr1="??")),
                       points={"wr1": PlayerPoints(actual=7.4)})
        assert is_locked(snap, "wr1") and not is_locked(snap, "wr2")

    def test_one_unread_status_on_game_day_is_a_lock(self):
        from fantasy_bot.jobs.weekly import is_locked

        statuses = self.statuses()
        del statuses["wr1"]
        snap = _with(_snapshot(), statuses=statuses)
        assert is_locked(snap, "wr1", game_day=True)
        assert not is_locked(snap, "wr1", game_day=False)

    def test_no_status_read_at_all_locks_nobody(self):
        """That is the parser broken; locking everyone would freeze the
        lineup in silence."""
        from fantasy_bot.jobs.weekly import is_locked

        assert not is_locked(_with(_snapshot(), statuses={}), "wr1", game_day=True)

    def test_a_tie_keeps_each_player_in_his_slot(self):
        from fantasy_bot.decide.lineup import RosterPlayer, optimize_expected_points

        slots = ["WR", "W/R/T"]
        for flex_first in (True, False):
            players = [
                RosterPlayer("a", "A", "WR", 10.0, current_slot="W/R/T"),
                RosterPlayer("b", "B", "WR", 10.0, current_slot="WR"),
            ]
            fills = optimize_expected_points(slots, players[::1 if flex_first else -1])
            assert {f.player_id: f.slot for f in fills} == {"a": "W/R/T", "b": "WR"}


class TestARepeatIsNotNews:
    def test_a_second_sweep_on_the_same_lineup_sends_nothing(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        hurt = _with(_snapshot(), injury={"wr2": "O"},
                     statuses={"wr2": kickoff_in(3.0), "bn1": kickoff_in(3.5)})
        monkeypatch.setattr(job, "fetch_team", lambda **_k: hurt)
        job.run_weekly_lineup(settings, week=2, job_id="game-day-sweep")
        sent = len(notifier.sent)
        assert sent

        job.run_weekly_lineup(settings, week=2, job_id="game-day-sweep")

        assert len(notifier.sent) == sent and len(_proposals(settings)) == 1


class TestAVetoHoldsOnGameDay:
    def test_a_later_sweep_does_not_bring_back_a_vetoed_lineup(
        self, wired, monkeypatch,  # noqa: F811
    ):
        from sqlmodel import Session

        from fantasy_bot.db import get_engine
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        hurt = _with(_snapshot(), injury={"wr2": "O"},
                     statuses={"wr2": kickoff_in(1.0), "bn1": kickoff_in(1.5)})
        monkeypatch.setattr(job, "fetch_team", lambda **_k: hurt)
        job.run_weekly_lineup(settings, week=2, job_id="game-day-sweep")
        [row] = _proposals(settings)
        with Session(get_engine(settings)) as s:
            stored = s.get(type(row), row.id)
            stored.status = ActionStatus.VETOED.value
            s.add(stored)
            s.commit()
        sent = len(notifier.sent)

        result = job.run_weekly_lineup(settings, week=2, job_id="game-day-sweep")

        assert result.detail == "vetoed earlier" and len(notifier.sent) == sent
        assert len(_proposals(settings)) == 1
