"""An open roster spot is filled by an add, never by a cut.

Moving players to IR opens bench spots (two on 2026-10-16: Reed and Pierce).
Every waiver move used to be an add/drop, so the next scan would have cut a
bench player to fill a spot that was already empty -- an irreversible drop
for nothing.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from sqlmodel import Session, select

from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ProposedAction
from fantasy_bot.execute.session_write import RosterSlot
from fantasy_bot.execute.transactions import TransactionRefusedError, assert_safe_to_drop
from fantasy_bot.jobs.waivers import choose_drop, run_waiver_scan, to_action
from tests.test_bye_holes import WEEK, WR_DEPTH, scan, team, wire_player
from tests.test_every_slot_filled import kickoff_in, settings_for, yahoo  # noqa: F401


class TestChooseDrop:
    def test_an_open_spot_drops_nobody(self):
        snap = replace(team(), open_roster_spots=1)
        choice = choose_drop(snap, add_position="QB", protected=frozenset(),
                             wire=WR_DEPTH, adding_id="q1", replaces_id="")
        assert choice.yahoo_id == "" and choice.replaceable

    @pytest.mark.parametrize("spots", [None, 0])
    def test_unknown_or_full_is_the_old_behavior(self, spots):
        snap = replace(team(), open_roster_spots=spots)
        choice = choose_drop(snap, add_position="QB", protected=frozenset(),
                             wire=WR_DEPTH, adding_id="q1", replaces_id="")
        assert choice is not None and choice.yahoo_id != ""

    def test_the_fill_and_its_summary_say_nobody_is_dropped(self):
        snap = replace(team(), open_roster_spots=1)
        [fill, *_] = scan(snap, [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        assert fill.drop_id == ""
        action = to_action(fill, league_key="470.l.1", week=WEEK)
        assert action.payload["drop_id"] == ""
        assert "dropping nobody" in action.summary


class TestTheWireGuard:
    def roster(self, active: int):
        rows = [RosterSlot(f"470.p.{i}", "BN", f"P{i}", frozenset({"WR"}))
                for i in range(active)]
        return rows + [RosterSlot("470.p.900", "IR", "Hurt", frozenset({"WR", "IR"}))]

    def check(self, active):
        assert_safe_to_drop(self.roster(active), drop_key="", add_key="470.p.1000",
                            add_positions=frozenset({"WR"}), protected=[],
                            required_slots=["WR"])

    def test_room_passes(self):
        self.check(13)

    def test_a_full_roster_is_refused_before_sending(self):
        with pytest.raises(TransactionRefusedError, match="no open spot"):
            self.check(14)


class TestTheScanQueuesAnAddOnly:
    def test_end_to_end(self, tmp_path, yahoo, monkeypatch):  # noqa: F811
        import fantasy_bot.jobs.waivers as job

        settings = settings_for(tmp_path)
        monkeypatch.setattr(job, "fetch_team", lambda **kw: replace(team(), open_roster_spots=1))
        yahoo.wire += [
            replace(wire_player("q1", "Wire QB", "QB", 17.0, waiver=False),
                    game_status=kickoff_in(2)),
            *WR_DEPTH,
        ]
        run_waiver_scan(settings, week=WEEK, free_agents_only=True)
        with Session(get_engine(settings)) as s:
            [row] = list(s.exec(select(ProposedAction)).all())
        assert (row.payload["add_id"], row.payload["drop_id"]) == ("q1", "")
