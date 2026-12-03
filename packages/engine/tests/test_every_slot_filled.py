"""Every starting slot filled, or the user told loudly that one is not.

Week 5 of 2026 lost with nobody at TE. The verifier fix (PR #48) stopped the
jobs refusing to read an `(Empty)` row, but one gap remained: only the Tuesday
and Wednesday scans ever filled a slot no rostered player could, so a hole that
opened later -- the only TE ruled out on Friday, a kicker hurt in practice --
was left empty by every lineup run in silence. Now each lineup run fills it
from the wire, and the worker starts the player once the add lands.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ProposedAction
from fantasy_bot.execute.executor import Action, ActionKind, ExecutionResult, Outcome
from fantasy_bot.execute.proposals import FOLLOW_UP_KEY, ClaimedAction
from fantasy_bot.execute.transactions import MODE_APPLIED, MODE_QUEUED
from fantasy_bot.ingest.league_settings import LeagueSettings, WaiverType
from fantasy_bot.ingest.yahoo_fetch import TeamStanding
from fantasy_bot.ingest.yahoo_html import LeagueTeam, ParsedLeagueWeek, TeamRecord
from fantasy_bot.jobs.waivers import (
    HOLE_FILL_LEAD,
    _addable_in_time,
    run_waiver_scan,
)
from tests.test_bye_holes import MEAN, WEEK, WR_DEPTH, _Recorder, team, wire_player
from tests.test_weekly import _snapshot, wired  # noqa: F401 - fixture

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def kickoff_in(days: int) -> str:
    """A scheduled status for 1:00 PM ET, `days` from today."""
    day = datetime.now(UTC) + timedelta(days=days)
    return f"{WEEKDAYS[day.weekday()]} 1:00 pm vs LAC"


def settings_for(tmp_path) -> Settings:
    settings = Settings(
        _env_file=None, data_dir=str(tmp_path),
        database_url=f"sqlite:///{tmp_path / 'fill.db'}",
        bot_enabled=True, bot_dry_run=False, bot_transactions_allowed=True,
        telegram_bot_token="stub", telegram_chat_id="stub",
        veto_token_secret="secret", yahoo_league_id="424242",
        yahoo_team_id="9", yahoo_team_name="Mine",
    )
    SQLModel.metadata.create_all(get_engine(settings))
    return settings


@pytest.fixture
def yahoo(monkeypatch):
    """Every Yahoo read the scan makes, stubbed. Week 7: Allen on bye, no QB."""
    import fantasy_bot.jobs.waivers as job

    sent = _Recorder()
    wire: list = []
    monkeypatch.setattr(job, "TelegramNotifier", lambda s: sent)
    monkeypatch.setattr(job, "SessionStore", lambda p: SimpleNamespace(load=lambda: object()))
    monkeypatch.setattr(job, "check_session", lambda session, league_id: (True, "ok"))
    monkeypatch.setattr(job, "fetch_team", lambda **kw: team())
    monkeypatch.setattr(job, "fetch_league_week", lambda **kw: ParsedLeagueWeek(
        teams=tuple(LeagueTeam(name=n, wins=3, losses=2, ties=0, projected=MEAN)
                    for n in ("Mine", "Them", "Third", "Fourth")),
        num_teams=10,
    ))
    monkeypatch.setattr(job, "fetch_league_settings", lambda **kw: LeagueSettings(
        waiver_type=WaiverType.REVERSE_STANDINGS, league_teams=10,
        playoff_teams=8, max_teams=10, playoff_weeks=(15, 16, 17),
    ))
    monkeypatch.setattr(job, "fetch_team_standing", lambda **kw: TeamStanding(
        record=TeamRecord(wins=3, losses=2, ties=0, place=4),
        waiver_priority=4, ir_used=0, ir_total=1,
    ))
    monkeypatch.setattr(job, "fetch_available", lambda **kw: list(wire))
    return SimpleNamespace(sent=sent, wire=wire)


def rows(settings) -> list[ProposedAction]:
    with Session(get_engine(settings)) as s:
        return list(s.exec(select(ProposedAction)).all())


class TestTheLineupRunFillsTheHole:
    def test_a_free_agent_is_queued_to_fill_it_and_names_the_follow_up(
        self, tmp_path, yahoo
    ):
        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Wire QB", "QB", 17.0, waiver=False),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        before = datetime.now(UTC)
        result = run_waiver_scan(settings, week=WEEK, holes_only="friday-lineup")

        assert result["status"] == "ok" and result["queued"]
        [row] = rows(settings)
        assert (row.payload["add_id"], row.payload["drop_id"]) == ("q1", "bn_wr")
        assert row.payload[FOLLOW_UP_KEY] == "friday-lineup"
        # The sweep's short window, not the waiver path's twelve hours.
        execute_at = row.execute_at.replace(tzinfo=UTC)
        assert execute_at - before <= timedelta(minutes=settings.veto_window_minutes_sweep + 1)
        [(title, body, level)] = yahoo.sent.messages
        assert "filling the empty QB slot" in title
        assert "Wire QB" in body and "Bench WR" in body

    @pytest.mark.parametrize("job,messages", [("friday-lineup", 1), ("game-day-sweep", 0)])
    def test_a_fill_already_submitted_is_never_called_empty(
        self, tmp_path, yahoo, job, messages
    ):
        from fantasy_bot.db.models import ActionStatus

        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Wire QB", "QB", 17.0, waiver=False),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, holes_only="friday-lineup")
        [row] = rows(settings)
        with Session(get_engine(settings)) as s:
            stored = s.get(ProposedAction, row.id)
            stored.status = ActionStatus.EXECUTED.value
            s.add(stored)
            s.commit()
        yahoo.sent.messages.clear()

        result = run_waiver_scan(settings, week=WEEK, holes_only=job)

        assert result["already_submitted"] and len(rows(settings)) == 1
        assert len(yahoo.sent.messages) == messages
        assert not any("EMPTY" in t for t, *_ in yahoo.sent.messages)

    @pytest.mark.parametrize("days_ago,reproposed", [(8, True), (0, False)])
    def test_a_lost_claim_does_not_cover_the_move_after_waivers_run(
        self, tmp_path, yahoo, days_ago, reproposed
    ):
        from fantasy_bot.db.models import ActionStatus

        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Wire QB", "QB", 17.0, waiver=False),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, holes_only="friday-lineup")
        [row] = rows(settings)
        with Session(get_engine(settings)) as s:
            stored = s.get(ProposedAction, row.id)
            stored.status = ActionStatus.EXECUTED.value
            # What `_confirm` records for a claim: its key, which is no `.tr.N`.
            stored.after_state = {"470.l.424242.w.c.9_q1": "pending"}
            stored.updated_at = datetime.now(UTC) - timedelta(days=days_ago)
            s.add(stored)
            s.commit()

        result = run_waiver_scan(settings, week=WEEK, holes_only="friday-lineup")

        statuses = sorted(r.status for r in rows(settings))
        if reproposed:
            assert result["queued"] and statuses == ["failed", "pending"]
        else:
            assert result["already_submitted"] and statuses == ["executed"]

    def test_a_free_agent_whose_game_has_started_is_never_the_fill(self, tmp_path, yahoo):
        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Played QB", "QB", 17.0, waiver=False),
                    game_status="Final W 24-10 vs Cle"),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, holes_only="sunday-sweep")
        assert rows(settings) == []
        [(title, body, level)] = yahoo.sent.messages
        assert "QB slot EMPTY" in title and "CRITICAL" in level.upper()
        assert "by hand" in body

    def test_a_claim_is_never_the_fill(self, tmp_path, yahoo):
        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Waiver QB", "QB", 17.0, waiver=True),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, holes_only="friday-lineup")
        assert rows(settings) == []
        assert "EMPTY" in yahoo.sent.messages[0][0]

    def test_no_hole_sends_nothing(self, tmp_path, yahoo, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        settings = settings_for(tmp_path)
        monkeypatch.setattr(job, "fetch_team", lambda **kw: team(week=12))
        result = run_waiver_scan(settings, week=12, holes_only="friday-lineup")
        assert result == {"status": "ok", "holes": 0}
        assert yahoo.sent.messages == []


class TestAddableInTime:
    NOW = datetime(2026, 10, 18, 15, 0, tzinfo=UTC)  # Sunday 8:00 AM PT

    @pytest.mark.parametrize("status,ok", [
        ("Sun 4:25 pm @ LV", True),      # 1:25 PM PT
        ("Sun 1:00 pm vs LAC", True),    # 10:00 AM PT: 2h out
        ("Sun 11:30 am vs LAC", False),  # 8:30 AM PT: inside the lead
        ("Sun 9:30 am @ Jax", False),    # London, under way
        ("Final L 14-17 @ Den", False),
        ("", False),
    ])
    def test_it(self, status, ok):
        assert _addable_in_time(replace(wire_player("x", "X", "QB", 9.0),
                                        game_status=status), self.NOW) is ok

    def test_the_lead_covers_the_follow_up_lineup_window(self):
        settings = Settings(_env_file=None)
        assert timedelta(minutes=settings.veto_window_minutes_sweep + 5) < HOLE_FILL_LEAD


class TestTheWorkerStartsThePlayer:
    def claimed(self, payload) -> ClaimedAction:
        action = Action(kind=ActionKind.ADD_DROP, week=7, summary="Add Wire QB, drop X",
                        payload=payload, idempotency_key="l|7|abc")
        now = datetime.now(UTC)
        return ClaimedAction(row_id=1, action=action, league_key="l", execute_at=now,
                             deadline=now + timedelta(hours=1), attempts=1, instruction="")

    def run(self, monkeypatch, payload, mode):
        import fantasy_bot.jobs.scheduler as scheduler
        import fantasy_bot.jobs.veto_worker as worker

        ran: list[str] = []

        class Executor:
            last_observed_mode = mode

            def execute(self, action):
                return ExecutionResult(action, Outcome.EXECUTED, "done")

        monkeypatch.setattr(worker, "record_worker_result", lambda *a, **k: None)
        monkeypatch.setattr(worker, "_alert", lambda *a, **k: None)
        monkeypatch.setattr(scheduler, "lineup_job", lambda s, *, job_id: ran.append(job_id))
        worker._execute_one(Settings(_env_file=None), self.claimed(payload),
                            notifier=None, executor=Executor())
        return ran

    def test_an_applied_fill_runs_the_lineup_job(self, monkeypatch):
        assert self.run(monkeypatch, {FOLLOW_UP_KEY: "sunday-sweep"}, MODE_APPLIED) == [
            "sunday-sweep"
        ]

    def test_a_queued_claim_does_not(self, monkeypatch):
        assert self.run(monkeypatch, {FOLLOW_UP_KEY: "sunday-sweep"}, MODE_QUEUED) == []

    def test_an_ordinary_add_does_not(self, monkeypatch):
        assert self.run(monkeypatch, {}, MODE_APPLIED) == []


class TestEveryLineupRunChecks:
    def test_an_unfillable_kicker_triggers_a_fill(self, wired, monkeypatch):  # noqa: F811
        import fantasy_bot.jobs.waivers as waivers
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        hurt = _snapshot()
        hurt = replace(hurt, players=[
            replace(p, injury="O") if p.yahoo_id == "k1" else p for p in hurt.players
        ])
        monkeypatch.setattr(job, "fetch_team", lambda **_k: hurt)
        calls: list[tuple[int, str]] = []
        monkeypatch.setattr(
            waivers, "fill_lineup_holes",
            lambda s, *, week, job_id: calls.append((week, job_id)) or {"status": "ok"},
        )
        job.run_weekly_lineup(settings, week=2, job_id="friday-lineup")
        assert calls == [(2, "friday-lineup")]

    def test_a_full_lineup_does_not(self, wired, monkeypatch):  # noqa: F811
        import fantasy_bot.jobs.waivers as waivers
        from fantasy_bot.jobs import weekly as job

        settings, _, _ = wired
        calls: list = []
        monkeypatch.setattr(waivers, "fill_lineup_holes",
                            lambda *a, **k: calls.append(1))
        job.run_weekly_lineup(settings, week=2, job_id="friday-lineup")
        assert calls == []


class TestScheduledKickoff:
    """Yahoo prints Eastern time; the live Week 6 page read 'Sun 9:30 am' for
    London (6:30 AM PT) and 'Sun 4:25 pm' for a late game."""

    FRIDAY = datetime(2026, 10, 16, 21, 0, tzinfo=UTC)

    @pytest.mark.parametrize("status,expected", [
        ("Sun 4:25 pm @ LV ", datetime(2026, 10, 18, 20, 25, tzinfo=UTC)),
        ("Sun 9:30 am @ Jax", datetime(2026, 10, 18, 13, 30, tzinfo=UTC)),
        ("Mon 8:15 pm vs Was", datetime(2026, 10, 20, 0, 15, tzinfo=UTC)),
        ("Sun 12:00 pm vs Ari", datetime(2026, 10, 18, 16, 0, tzinfo=UTC)),
        ("Final L 14-17 @ Den", None),
        ("Bye", None),
    ])
    def test_it(self, status, expected):
        from fantasy_bot.ingest.yahoo_html import scheduled_kickoff

        assert scheduled_kickoff(status, self.FRIDAY) == expected

    def test_a_kickoff_just_passed_is_not_rolled_to_next_week(self):
        from fantasy_bot.ingest.yahoo_html import scheduled_kickoff

        sunday_11_et = datetime(2026, 10, 18, 15, 0, tzinfo=UTC)
        assert scheduled_kickoff("Sun 9:30 am @ Jax", sunday_11_et) == datetime(
            2026, 10, 18, 13, 30, tzinfo=UTC
        )

    def test_the_free_agent_listing_carries_it(self):
        from pathlib import Path

        from fantasy_bot.ingest.yahoo_html import parse_available_players

        html = (Path(__file__).parent / "fixtures" / "players_listing.html").read_text()
        players = parse_available_players(html)
        assert sum(bool(p.game_status) for p in players) >= len(players) - 1


class TestTheScanMakesRoomFirst:
    """Yahoo refuses every add and drop while an activated player sits in an
    IR slot, so a scan that proposed a pickup then would fail at the wire."""

    def test_it_proposes_the_drop_and_nothing_else(self, tmp_path, yahoo, monkeypatch):
        import fantasy_bot.jobs.waivers as job
        from tests.test_ir_moves import full_with_reed

        settings = settings_for(tmp_path)
        monkeypatch.setattr(job, "fetch_team", lambda **kw: full_with_reed())

        result = run_waiver_scan(settings, week=6)

        assert result["status"] == "ok" and result["made_room"]
        [row] = rows(settings)
        assert row.payload["drop_id"] == "b4" and row.payload["add_id"] == ""
        assert row.payload[FOLLOW_UP_KEY] == "game-day-sweep"
        assert any("making room" in t for t, *_ in yahoo.sent.messages)

    @pytest.mark.parametrize("vetoed,status", [
        (None, "blocked"),  # the veto record could not be read: broken
        ([SimpleNamespace(add_id="", drop_id="b4", summary="room")], "ok"),  # The user's call
    ])
    def test_only_a_broken_veto_record_fails_the_run(
        self, tmp_path, yahoo, monkeypatch, vetoed, status
    ):
        import fantasy_bot.jobs.waivers as job
        from tests.test_ir_moves import full_with_reed

        settings = settings_for(tmp_path)
        monkeypatch.setattr(job, "fetch_team", lambda **kw: full_with_reed())
        monkeypatch.setattr(job, "vetoed_moves", lambda **kw: vetoed)

        result = run_waiver_scan(settings, week=6)

        assert result["status"] == status and not result["made_room"]
        assert rows(settings) == []

    def test_activated_with_room_the_scan_has_him_moved_first(
        self, tmp_path, yahoo, monkeypatch
    ):
        import fantasy_bot.jobs.waivers as job
        import fantasy_bot.jobs.weekly as weekly
        from tests.test_ir_moves import full_with_reed

        settings = settings_for(tmp_path)
        snap = full_with_reed()
        roomy = replace(snap, players=[p for p in snap.players if p.yahoo_id != "b5"])
        monkeypatch.setattr(job, "fetch_team", lambda **kw: roomy)
        calls = []
        monkeypatch.setattr(weekly, "run_weekly_lineup",
                            lambda settings, **kw: calls.append(kw["job_id"]))

        result = run_waiver_scan(settings, week=6)

        assert calls == ["game-day-sweep"]
        assert not result.get("made_room")

    def test_the_wednesday_message_names_its_suggestions(self, tmp_path, yahoo):
        settings = settings_for(tmp_path)
        yahoo.wire += [
            replace(wire_player("q1", "Wire QB", "QB", 17.0, waiver=False),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, free_agents_only=True)
        body = "\n".join(b for _t, b, _l in yahoo.sent.messages)
        assert "1. Wire QB" in body

    def test_a_hole_fill_does_not_repeat_the_lineup_runs_call(
        self, tmp_path, yahoo, monkeypatch
    ):
        import fantasy_bot.jobs.waivers as job
        from tests.test_ir_moves import full_with_reed

        settings = settings_for(tmp_path)
        monkeypatch.setattr(job, "fetch_team", lambda **kw: full_with_reed())

        result = run_waiver_scan(settings, week=6, holes_only="friday-lineup")

        assert not result.get("made_room") and rows(settings) == []
