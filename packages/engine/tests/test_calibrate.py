"""The Tuesday self-check: grade, refit, report -- never the week in play, never
a page over an optional input."""

from __future__ import annotations

import random
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from fantasy_bot.ingest import sleeper
from fantasy_bot.ingest.sleeper import SleeperResult
from fantasy_bot.jobs import calibrate as job
from fantasy_bot.notify.telegram import Level
from fantasy_bot.projections.consensus import (
    PACIFIC,
    CaptureLog,
    ConsensusModel,
    ProjectionArchive,
    load_model,
    save_model,
)

NOW = datetime(2026, 11, 3, 14, 30, tzinfo=UTC)  # Tuesday 6:30 AM PST, after Week 8


class Sent:
    delivered = True


class Notifier:
    def __init__(self, *_a, **_k):
        self.sent: list[tuple[str, str, object]] = []

    def verify(self):
        return Sent()

    def send(self, title, body, level=None):
        self.sent.append((title, body, level))
        return Sent()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from fantasy_bot.config import Settings

    settings = Settings(
        _env_file=None, bot_enabled=True, data_dir=str(tmp_path), consensus_half_ppr=True
    )
    notifier = Notifier()
    monkeypatch.setattr(job, "TelegramNotifier", lambda *_a, **_k: notifier)
    return settings, notifier


def seed(settings, *, weeks, per_week, sleeper_noise, yahoo_noise, seed=11):
    """Archive rows plus the box scores that grade them."""
    rng = random.Random(seed)
    rows, results = [], {}
    for week in weeks:
        results[week] = {}
        for i in range(per_week):
            sid = f"{week}-{i}"
            true = rng.uniform(4, 20)
            rows.append(
                {
                    "season": 2026, "week": week, "yahoo_id": f"y{sid}",
                    "sleeper_id": sid, "context": "available", "held": "",
                    "position": ("RB", "WR", "TE", "QB")[i % 4],
                    "captured_at": f"2026-10-{week:02d}T00:00:00+00:00",
                    "yahoo": round(max(0.5, true + rng.gauss(0, yahoo_noise)), 2),
                    "sleeper": round(max(0.5, true + rng.gauss(0, sleeper_noise)), 2),
                }
            )
            results[week][sid] = SleeperResult(sid, true + rng.gauss(0, 5), True)
    ProjectionArchive(settings.data_dir).append(rows)
    return results


def serve(monkeypatch, results, *, calls=None):
    def fetch(season, week, **_k):
        if calls is not None:
            calls.append(week)
        if week not in results:
            raise sleeper.SleeperUnavailableError("no such week")
        return results[week]

    monkeypatch.setattr(sleeper, "fetch_results", fetch)


class TestTheCalendar:
    """Which weeks are final, read off the calendar rather than Yahoo -- so a
    dead cookie cannot make the job skip the week just played."""

    def test_week_one_is_final_from_the_following_tuesday_morning(self):
        assert job.last_final_week(2026, datetime(2026, 9, 15, 5, 59, tzinfo=PACIFIC)) == 0
        assert job.last_final_week(2026, datetime(2026, 9, 15, 6, 0, tzinfo=PACIFIC)) == 1

    def test_the_tuesday_run_grades_the_week_just_played_across_dst(self):
        # Week 6 ended Monday October 19 (PDT); Week 8 ended Monday November 2 (PST).
        assert job.last_final_week(2026, datetime(2026, 10, 20, 6, 30, tzinfo=PACIFIC)) == 6
        assert job.last_final_week(2026, NOW) == 8

    def test_an_unknown_season_is_none(self):
        assert job.last_final_week(2027, datetime(2027, 10, 1, tzinfo=UTC)) is None


def test_the_offseason_is_quiet(setup):
    """March to September, before the next calendar is added and nothing has
    been captured: nothing to grade and nothing to say, every Tuesday."""
    settings, notifier = setup
    result = job.run_projection_calibration(settings, now=datetime(2027, 5, 4, 13, 30,
                                                                   tzinfo=UTC))
    assert result.status == "kept_previous"
    assert notifier.sent == []


def test_after_the_league_season_ends_it_stops_reporting(setup):
    settings, notifier = setup
    result = job.run_projection_calibration(settings, now=datetime(2027, 1, 19, 14, 30,
                                                                   tzinfo=UTC))
    assert result.status == "kept_previous" and result.detail == "season over"
    assert notifier.sent == []


def test_a_new_season_with_captures_but_no_calendar_says_so(setup):
    settings, notifier = setup
    ProjectionArchive(settings.data_dir).append([{"season": 2027, "week": 1}])
    job.run_projection_calibration(settings, now=datetime(2027, 9, 21, 13, 30, tzinfo=UTC))
    assert "calendar unknown" in notifier.sent[-1][0]


def test_disabled_does_nothing(setup):
    settings, notifier = setup
    settings = settings.model_copy(update={"bot_enabled": False})
    assert job.run_projection_calibration(settings, now=NOW).status == "disabled"
    assert notifier.sent == []


def test_an_empty_archive_reports_and_stays_yahoo_only(setup):
    settings, notifier = setup
    result = job.run_projection_calibration(settings, now=NOW)
    assert result.status == "ok"
    assert load_model(settings.data_dir).effective_weight(NOW) == 0.0
    title, body, _ = notifier.sent[-1]
    assert title == "Projection check — Week 9"
    assert "Nothing to grade yet" in body


def test_an_informative_source_is_adopted_and_announced(setup, monkeypatch):
    settings, notifier = setup
    results = seed(settings, weeks=[5, 6, 7, 8], per_week=80, sleeper_noise=2, yahoo_noise=3)
    serve(monkeypatch, results)

    result = job.run_projection_calibration(settings, now=NOW)

    assert result.status == "ok"
    model = load_model(settings.data_dir)
    assert model.status == "adopted" and model.effective_weight(NOW) > 0
    body = notifier.sent[-1][1]
    assert "blending earned" in body
    assert "Average lean" in body
    assert "Changed from 0% last week" in body



def test_an_earned_blend_is_not_adopted_unless_the_league_is_half_ppr(setup, monkeypatch):
    """The blend is graded on half-PPR box scores. In any other format it would
    earn its weight against the wrong truth, so an unconfirmed league keeps
    collecting evidence and decides on Yahoo alone."""
    settings, _ = setup
    settings = settings.model_copy(update={"consensus_half_ppr": False})
    results = seed(settings, weeks=[5, 6, 7, 8], per_week=80, sleeper_noise=2, yahoo_noise=3)
    serve(monkeypatch, results)

    result = job.run_projection_calibration(settings, now=NOW)

    assert result.status == "ok"
    model = load_model(settings.data_dir)
    assert model.status == "not_half_ppr"
    assert model.effective_weight(NOW) == 0.0
    assert "CONSENSUS_HALF_PPR" in model.describe(NOW)

def test_the_week_in_play_is_never_graded(setup, monkeypatch):
    settings, _ = setup
    results = seed(settings, weeks=[7, 8, 9], per_week=10, sleeper_noise=2, yahoo_noise=3)
    calls: list[int] = []
    serve(monkeypatch, results, calls=calls)
    job.run_projection_calibration(settings, now=NOW)
    assert calls == [7, 8]
    assert load_model(settings.data_dir).weeks == (7, 8)


def test_a_sleeper_outage_keeps_the_previous_fit_without_failing(setup, monkeypatch):
    settings, notifier = setup
    seed(settings, weeks=[7, 8], per_week=10, sleeper_noise=2, yahoo_noise=3)
    previous = ConsensusModel(weight=0.2, status="adopted",
                              fitted_at=NOW.isoformat(), rows=300)
    save_model(settings.data_dir, previous)
    serve(monkeypatch, {})

    result = job.run_projection_calibration(settings, now=NOW)

    # Benign for the watchdog: the engine still decides correctly on Yahoo.
    assert result.status == "kept_previous"
    assert result.status in job.CALIBRATION_SUCCESS
    assert load_model(settings.data_dir) == previous
    title, _, level = notifier.sent[-1]
    assert "unreachable" in title and level == Level.WARNING


def test_a_weight_that_stops_helping_falls_back_to_zero(setup, monkeypatch):
    settings, notifier = setup
    save_model(settings.data_dir, ConsensusModel(weight=0.4, status="adopted",
                                                 fitted_at=NOW.isoformat(), rows=300))
    # Sleeper is now worse than Yahoo.
    results = seed(settings, weeks=[5, 6, 7, 8], per_week=80, sleeper_noise=8, yahoo_noise=1)
    serve(monkeypatch, results)

    job.run_projection_calibration(settings, now=NOW)

    assert load_model(settings.data_dir).effective_weight(NOW) == 0.0
    assert "Changed from 40% last week to 0% now." in notifier.sent[-1][1]


def test_runs_that_could_not_reach_sleeper_are_reported(setup):
    settings, notifier = setup
    log = CaptureLog(settings.data_dir)
    for status in ("ok", "unavailable", "unavailable"):
        log.append({"season": 2026, "week": 8, "job": "friday-lineup", "status": status})
    job.run_projection_calibration(settings, now=NOW)
    body = notifier.sent[-1][1]
    assert "Week 8: 1 run(s) archived both projections, 2 could not (unavailable)." in body


def test_the_scheduler_counts_kept_previous_as_success(monkeypatch):
    from fantasy_bot.jobs import scheduler

    outcome = {}

    class Run:
        def stage(self, name):
            pass

        def succeed(self, detail=""):
            outcome["status"] = "success"

        def fail(self, detail=""):
            outcome["status"] = "failed"

    @contextmanager
    def record_run(_job, _settings):
        yield Run()

    monkeypatch.setattr(scheduler, "record_run", record_run)
    monkeypatch.setattr(
        scheduler, "run_projection_calibration",
        lambda settings: job.CalibrationResult("kept_previous", "no box scores"),
    )
    scheduler.calibration_job(settings=None)
    assert outcome == {"status": "success"}
