"""IR-slot moves, made by the bot rather than recommended to the user.

Weeks 5 and 6 of 2026: Reed, Pierce and Price -- all carried by Yahoo as
Injured Reserve -- held three of five bench spots with both IR slots empty.
The roster audit said "move them to IR... the bot does not make IR-slot moves
itself yet" and nobody did. The live roster read (2026-10-16) lists "IR" among
exactly those three players' eligible positions, which is the guard used here.
"""

from __future__ import annotations

from dataclasses import replace

import httpx
import respx

import tests.test_session_write as sw
from fantasy_bot.decide.weekly import PlayerWeek, decide_week, to_action
from fantasy_bot.execute.executor import Outcome
from fantasy_bot.execute.session_write import (
    RW_BASE,
    RosterSlot,
    _requested_reserve,
    _requested_slots,
    build_target,
)
from fantasy_bot.ingest.yahoo_html import ParsedPlayer
from fantasy_bot.jobs.weekly import reserve_moves, stuck_in_ir
from tests.test_weekly import _proposals, _snapshot, wired  # noqa: F401 - fixture

SMALL = ["QB", "RB"]


def slot(pid, position, eligible, *, locked=False):
    return RosterSlot(f"470.p.{pid}", position, f"P{pid}", frozenset(eligible), locked=locked)


def target_for(before, reserve):
    roster = [PlayerWeek("1", "QB", "QB", 20.0, currently_starting=True, current_slot="QB"),
              PlayerWeek("2", "RB", "RB", 12.0, currently_starting=True, current_slot="RB")]
    d = decide_week(week=6, slots=SMALL, roster=roster, opponent_projection=90.0, seed=1)
    action = to_action(d, league_key="470.l.1", reserve=reserve)
    target = build_target(before, _requested_slots(action, SMALL), SMALL,
                          reserve=_requested_reserve(action))
    return {a.player_key.rsplit(".p.", 1)[-1]: a.position for a in target}


class TestTheWriter:
    BASE = [slot("1", "QB", {"QB"}), slot("2", "RB", {"RB", "W/R/T"})]

    def test_an_ir_eligible_bench_player_goes_to_ir(self):
        before = [*self.BASE, slot("3", "BN", {"WR", "W/R/T", "IR"})]
        assert target_for(before, {"3": "IR"})["3"] == "IR"

    def test_one_yahoo_does_not_call_ir_eligible_stays_on_the_bench(self):
        before = [*self.BASE, slot("3", "BN", {"WR", "W/R/T"})]
        assert target_for(before, {"3": "IR"})["3"] == "BN"

    def test_a_locked_player_is_not_moved(self):
        # Price on 2026-10-16: IR-eligible, but his Thursday game locked him.
        before = [*self.BASE, slot("3", "BN", {"RB", "IR"}, locked=True)]
        assert target_for(before, {"3": "IR"})["3"] == "BN"

    def test_off_ir_only_when_yahoo_agrees_he_is_off_ir(self):
        still_hurt = [*self.BASE, slot("3", "IR", {"WR", "IR"})]
        healed = [*self.BASE, slot("3", "IR", {"WR", "W/R/T"})]
        assert target_for(still_hurt, {"3": "BN"})["3"] == "IR"
        assert target_for(healed, {"3": "BN"})["3"] == "BN"

    def test_no_reserve_keeps_the_hash(self):
        roster = [PlayerWeek("1", "QB", "QB", 20.0, currently_starting=True)]
        d = decide_week(week=6, slots=["QB"], roster=roster, opponent_projection=90.0, seed=1)
        assert (to_action(d, league_key="l").idempotency_key
                == to_action(d, league_key="l", reserve={}).idempotency_key)


def snapshot_with(players, *, ir_usage=(0, 2), statuses=None):
    snap = _snapshot()
    return replace(snap, players=[*snap.players, *players], ir_usage=ir_usage,
                   game_statuses=statuses or {})


class TestTheDecision:
    def test_the_week_six_roster(self):
        snap = snapshot_with([
            ParsedPlayer("price", "Jadarian Price", "BN", "Sea", "RB", "IR"),
            ParsedPlayer("reed", "Jayden Reed", "BN", "GB", "WR", "IR"),
            ParsedPlayer("pierce", "Alec Pierce", "BN", "Ind", "WR", "IR"),
        ], statuses={"price": "Final L 14-17 @ Den", "reed": "Sun 8:20 pm vs Dal",
                     "pierce": "Sun 1:00 pm vs Ten"})
        moves, note = reserve_moves(snap)
        assert moves == {"reed": "IR", "pierce": "IR"}
        assert "Jayden Reed" in note and "Alec Pierce" in note

    def test_never_more_than_the_open_slots(self):
        snap = snapshot_with([
            ParsedPlayer("a", "A", "BN", "X", "WR", "IR"),
            ParsedPlayer("b", "B", "BN", "X", "WR", "IR"),
        ], ir_usage=(1, 2))
        assert len(reserve_moves(snap)[0]) == 1

    def test_nothing_without_the_pages_ir_count(self):
        snap = snapshot_with([ParsedPlayer("a", "A", "BN", "X", "WR", "IR")], ir_usage=None)
        assert reserve_moves(snap) == ({}, "")

    def test_out_is_not_ir(self):
        snap = snapshot_with([ParsedPlayer("a", "A", "BN", "X", "WR", "O")])
        assert reserve_moves(snap)[0] == {}

    def test_off_ir_is_made_and_announced_with_room(self):
        snap = snapshot_with([ParsedPlayer("a", "A", "IR", "X", "WR", "")], ir_usage=(1, 2))
        moves, note = reserve_moves(snap)
        assert moves == {"a": "BN"} and "off IR" in note and "A" in note

    def test_an_out_player_stays_in_ir(self):
        # Whether this league's IR slots take Out is not established.
        snap = snapshot_with([ParsedPlayer("a", "A", "IR", "X", "WR", "O")], ir_usage=(1, 2))
        assert reserve_moves(snap) == ({}, "")
        assert stuck_in_ir(snap, {}) == []


class TestTheLineupRunCarriesThem:
    def test_the_proposal_holds_the_moves_and_the_message_says_so(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        snap = snapshot_with([ParsedPlayer("reed", "Jayden Reed", "BN", "GB", "WR", "IR")])
        monkeypatch.setattr(job, "fetch_team", lambda **_k: snap)
        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")
        [row] = _proposals(settings)
        assert row.payload["reserve"] == {"reed": "IR"}
        title, body, _ = notifier.sent[0]
        assert "IR" in title and "Jayden Reed" in body


class TestTheWireAcceptsOrTheLineupStillGoes:
    """An IR move rides the lineup PUT. If Yahoo refuses that body outright,
    the lineup is sent again without it -- an IR move is worth a bench spot,
    never the lineup."""

    def entries(self):
        return [
            (i, n, p, [*e, "IR"] if i == "33514" else e)
            for i, n, p, e in sw.ROSTER
        ]

    def action(self):
        a = sw.make_action()
        return replace(a, payload={**a.payload, "reserve": {"33514": "IR"}})

    def after(self, rice_slot):
        swapped = []
        for i, n, p, e in self.entries():
            p = {"30977": "BN", "29235": "QB", "33514": rice_slot}.get(i, p)
            swapped.append((i, n, p, e))
        return sw.roster_json(swapped)

    @respx.mock
    def test_the_move_goes_out_with_the_lineup(self):
        sw.mock_reads(roster_bodies=[sw.roster_json(self.entries()), self.after("IR")])
        put = sw.mock_put(sw.SUCCESS)
        result = sw.make_executor().execute(self.action())
        assert result.outcome is Outcome.EXECUTED, result.detail
        body = put.calls[0].request.content.decode()
        assert f"<player_key>{sw.GAME_KEY}.p.33514</player_key><position>IR</position>" in body

    @respx.mock
    def test_a_refused_body_is_resent_without_the_ir_move(self):
        before = sw.roster_json(self.entries())
        sw.mock_reads(roster_bodies=[before, before, self.after("BN")])
        put = respx.put(url__startswith=f"{RW_BASE}/team/{sw.TEAM_KEY}/roster").mock(
            side_effect=[httpx.Response(400, text="bad position"), sw.SUCCESS]
        )
        result = sw.make_executor().execute(self.action())
        assert result.outcome is Outcome.EXECUTED, result.detail
        assert "refused the IR moves" in result.detail
        assert put.call_count == 2
        second = put.calls[1].request.content.decode()
        assert f"<player_key>{sw.GAME_KEY}.p.33514</player_key><position>BN</position>" in second


def full_with_reed(*, reed_injury="", reed_projection=11.0, statuses=None):
    """A full 14-man active roster, Reed activated in an IR slot.

    `_snapshot` carries nine starters and one bench WR; four more bench players
    fill it. Bench projections run 2.0 to 6.9, so the weakest is unambiguous.
    """
    bench = [("b2", "Bench Two", 4.0), ("b3", "Bench Three", 3.0),
             ("b4", "Bench Four", 2.0), ("b5", "Bench Five", 5.0)]
    snap = snapshot_with(
        [*(ParsedPlayer(pid, name, "BN", "SF", "WR", "") for pid, name, _ in bench),
         ParsedPlayer("reed", "Jayden Reed", "IR", "GB", "WR", reed_injury)],
        ir_usage=(1, 2), statuses=statuses,
    )
    projections = {**snap.projections, **{pid: v for pid, _, v in bench},
                   "reed": reed_projection}
    return replace(snap, projections=projections)


class TestAnActivatedPlayerWithNoRoom:
    """Yahoo blocks every add and drop while a player who is off IR sits in an
    IR slot -- hole fills included. With the roster full, somebody goes."""

    def test_he_is_stuck_rather_than_moved(self):
        snap = full_with_reed()
        moves, _ = reserve_moves(snap)
        assert "reed" not in moves
        assert [p.yahoo_id for p in stuck_in_ir(snap, moves)] == ["reed"]

    def test_the_weakest_bench_player_goes(self):
        from fantasy_bot.jobs.waivers import room_drop

        snap = full_with_reed()
        assert room_drop(snap, activated=snap.players[-1], protected=frozenset()).yahoo_id == "b4"

    def test_never_a_protected_locked_or_zero_projection_player(self):
        from fantasy_bot.jobs.waivers import room_drop

        snap = full_with_reed(statuses={"b3": "Final W 20-3 vs Ari"})
        snap = replace(snap, projections={**snap.projections, "b2": 0.0})
        drop = room_drop(snap, activated=snap.players[-1], protected=frozenset({"b4"}))
        assert drop.yahoo_id == "b5"

    def test_the_activated_player_himself_when_he_projects_least(self):
        from fantasy_bot.jobs.waivers import room_drop

        snap = full_with_reed(reed_projection=1.0)
        assert room_drop(snap, activated=snap.players[-1], protected=frozenset()).yahoo_id == "reed"

    def test_the_drop_is_proposed_announced_once_and_followed_by_a_lineup_run(
        self, wired, monkeypatch,  # noqa: F811
    ):
        from fantasy_bot.execute.executor import ActionKind
        from fantasy_bot.execute.proposals import FOLLOW_UP_KEY
        from fantasy_bot.jobs import waivers
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        monkeypatch.setattr(job, "fetch_team", lambda **_k: full_with_reed())
        monkeypatch.setattr(waivers, "TelegramNotifier", lambda *_a, **_k: notifier)

        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")
        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")

        drops = [r for r in _proposals(settings) if r.kind == ActionKind.ADD_DROP]
        assert len(drops) == 1
        assert drops[0].payload["drop_id"] == "b4" and drops[0].payload["add_id"] == ""
        assert drops[0].payload[FOLLOW_UP_KEY] == "friday-lineup"
        warned = [t for t, _b, _l in notifier.sent if "making room" in t]
        assert len(warned) == 1

    def test_a_vetoed_cut_is_not_proposed_again(self, wired, monkeypatch):  # noqa: F811
        from sqlmodel import Session

        from fantasy_bot.db import get_engine
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.execute.executor import ActionKind
        from fantasy_bot.jobs import weekly as job

        settings, _notifier, _ = wired
        monkeypatch.setattr(job, "fetch_team", lambda **_k: full_with_reed())
        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")
        [first] = [r for r in _proposals(settings) if r.kind == ActionKind.ADD_DROP]
        with Session(get_engine(settings)) as s:
            row = s.get(type(first), first.id)
            row.status = ActionStatus.VETOED.value
            s.add(row)
            s.commit()

        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")

        # Not the next-cheapest either: the user vetoed a room drop, so they are
        # handling it, and offering one cut after another would make them
        # veto their way down the bench.
        drops = [r.payload["drop_id"] for r in _proposals(settings)
                 if r.kind == ActionKind.ADD_DROP]
        assert drops == ["b4"]

    def test_never_the_backup_the_lineup_starts(self):
        from fantasy_bot.jobs.waivers import room_drop

        snap = full_with_reed()
        drop = room_drop(snap, activated=snap.players[-1], protected=frozenset(),
                         starting=frozenset({"b4"}))
        assert drop.yahoo_id == "b3"

    def test_an_out_player_is_no_cover(self):
        """Week 5 again: the only healthy TE must not be cut because an Out TE
        is also on the roster."""
        from fantasy_bot.jobs.waivers import room_drop

        snap = full_with_reed()
        players = [
            replace(p, position="TE") if p.yahoo_id == "b4" else
            replace(p, injury="O") if p.yahoo_id == "te1" else p
            for p in snap.players
        ]
        snap = replace(snap, players=players)
        assert room_drop(snap, activated=snap.players[-1],
                         protected=frozenset()).yahoo_id == "b3"

    def test_nobody_droppable_pages_once_a_day(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        snap = full_with_reed(reed_projection=0.0)
        snap = replace(snap, projections={
            **snap.projections, **{pid: 0.0 for pid in ("bn1", "b2", "b3", "b4", "b5")}})
        monkeypatch.setattr(job, "fetch_team", lambda **_k: snap)

        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")
        job.run_weekly_lineup(settings, week=6, job_id="sunday-sweep")

        assert len([s for s in notifier.sent if "no roster spot" in s[0]]) == 1

    def test_the_drop_carries_who_it_makes_room_for(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.execute.executor import ActionKind
        from fantasy_bot.jobs import weekly as job

        settings, _notifier, _ = wired
        monkeypatch.setattr(job, "fetch_team", lambda **_k: full_with_reed())
        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")
        [row] = [r for r in _proposals(settings) if r.kind == ActionKind.ADD_DROP]
        assert row.payload["activated_id"] == "reed"

    def test_nobody_droppable_is_critical(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        snap = full_with_reed(reed_projection=0.0)
        snap = replace(snap, projections={
            **snap.projections, **{pid: 0.0 for pid in ("bn1", "b2", "b3", "b4", "b5")}})
        monkeypatch.setattr(job, "fetch_team", lambda **_k: snap)

        job.run_weekly_lineup(settings, week=6, job_id="friday-lineup")

        [(_t, body, level)] = [s for s in notifier.sent if "no roster spot" in s[0]]
        assert str(level).lower().endswith("critical") and "by hand" in body

    def test_a_quiet_game_day_sweep_is_not_quiet_about_him(self, wired, monkeypatch):  # noqa: F811
        from fantasy_bot.jobs import weekly as job

        settings, notifier, _ = wired
        monkeypatch.setattr(job, "fetch_team", lambda **_k: full_with_reed())
        job.run_weekly_lineup(settings, week=6, job_id="game-day-sweep")
        assert any("making room" in t for t, _b, _l in notifier.sent)
