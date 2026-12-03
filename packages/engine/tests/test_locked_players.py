"""Players whose games have kicked off are fixed facts of the lineup, not choices.

Before the optimizer knew about locks, a Sunday sweep that wanted a played
Thursday player in -- or out -- produced a decision the writer refuses whole
(`session_write.build_target`), and the lineup went unset on the morning the
late injury news made the sweep matter.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fantasy_bot.decide.lineup import RosterPlayer, optimize_expected_points
from fantasy_bot.decide.weekly import PlayerWeek, decide_week, to_action
from fantasy_bot.execute.session_write import RosterSlot, _requested_slots, build_target
from fantasy_bot.ingest.yahoo_html import game_started, parse_game_statuses
from fantasy_bot.projections.availability import Designation

FIXTURES = Path(__file__).parent / "fixtures"


class TestTheOptimizer:
    SLOTS = ["RB", "WR", "W/R/T"]

    def test_a_locked_starter_keeps_his_slot_and_the_rest_is_solved_around_him(self):
        players = [
            # Thursday's flex, played: projected low, and immovable.
            RosterPlayer("thu", "Thursday RB", "RB", 3.0, locked=True, current_slot="W/R/T"),
            RosterPlayer("rb", "RB", "RB", 12.0),
            RosterPlayer("wr", "WR", "WR", 11.0),
            RosterPlayer("wr2", "Better bench WR", "WR", 10.0),
        ]
        fills = optimize_expected_points(self.SLOTS, players)
        assert {(f.slot, f.player_id) for f in fills} == {
            ("RB", "rb"), ("WR", "wr"), ("W/R/T", "thu"),
        }

    def test_a_locked_bench_player_is_never_started(self):
        players = [
            RosterPlayer("thu", "Thursday WR", "WR", 30.0, locked=True),
            RosterPlayer("rb", "RB", "RB", 12.0),
            RosterPlayer("wr", "WR", "WR", 11.0),
            RosterPlayer("rb2", "RB Two", "RB", 5.0),
        ]
        fills = optimize_expected_points(self.SLOTS, players)
        assert "thu" not in {f.player_id for f in fills}
        assert len(fills) == 3

    def test_a_locked_starter_who_is_now_out_still_holds_his_slot(self):
        players = [
            RosterPlayer("thu", "Hurt in-game", "WR", 0.0, startable=False,
                         locked=True, current_slot="WR"),
            RosterPlayer("rb", "RB", "RB", 12.0),
            RosterPlayer("wr2", "WR Two", "WR", 9.0),
        ]
        fills = optimize_expected_points(self.SLOTS, players)
        assert ("WR", "thu") in {(f.slot, f.player_id) for f in fills}

    def test_every_slot_locked_returns_the_lineup_as_it_stands(self):
        players = [
            RosterPlayer("a", "A", "RB", 1.0, locked=True, current_slot="RB"),
            RosterPlayer("b", "B", "WR", 1.0, locked=True, current_slot="WR"),
            RosterPlayer("c", "C", "WR", 1.0, locked=True, current_slot="W/R/T"),
            RosterPlayer("d", "D", "WR", 40.0),
        ]
        fills = optimize_expected_points(self.SLOTS, players)
        assert [f.player_id for f in fills] == ["a", "b", "c"]


class TestTheSweepAfterAThursdayGame:
    SLOTS = ["QB", "RB", "RB", "WR", "W/R/T"]

    def roster(self) -> list[PlayerWeek]:
        return [
            PlayerWeek("101", "QB", "QB", 20.0, currently_starting=True, current_slot="QB"),
            PlayerWeek("102", "RB", "RB", 15.0, currently_starting=True, current_slot="RB"),
            # Thursday's flex: played, scored little, now projects low.
            PlayerWeek("103", "Thursday WR", "WR", 2.0, currently_starting=True,
                       current_slot="W/R/T", locked=True),
            # Thursday's bench WR: played, big night, still on the bench.
            PlayerWeek("104", "Thursday bench WR", "WR", 25.0, locked=True),
            PlayerWeek("105", "WR", "WR", 14.0, currently_starting=True, current_slot="WR"),
            # Ruled out Sunday morning: the reason the sweep exists.
            PlayerWeek("106", "Out RB", "RB", 12.0, currently_starting=True,
                       current_slot="RB", designation=Designation.OUT),
            PlayerWeek("107", "Bench RB", "RB", 9.0),
        ]

    def decide(self, roster):
        return decide_week(week=6, slots=self.SLOTS, roster=roster,
                           opponent_projection=100.0, seed=1)

    def test_the_out_starter_is_replaced_and_the_locked_players_stay_put(self):
        lineup = {f.player_id: f.slot for f in self.decide(self.roster()).lineup.assignments}
        assert lineup["103"] == "W/R/T"
        assert "104" not in lineup
        assert "106" not in lineup and lineup["107"] == "RB"

    def test_the_writer_accepts_the_decision(self):
        roster = self.roster()
        action = to_action(self.decide(roster), league_key="470.l.1",
                           before={p.player_id: p.current_slot or "BN" for p in roster})
        before = [
            RosterSlot(f"470.p.{p.player_id}", p.current_slot or "BN", p.name,
                       frozenset({p.position}), locked=p.locked)
            for p in roster
        ]
        # Raises RosterParseError if any locked player is asked to move.
        target = build_target(before, _requested_slots(action, self.SLOTS), self.SLOTS)
        by_key = {a.player_key: a.position for a in target}
        assert by_key["470.p.103"] == "W/R/T"
        assert by_key["470.p.104"] == "BN"
        assert by_key["470.p.107"] == "RB"

    def test_without_the_lock_the_writer_would_have_refused(self):
        """The failure this fixes, pinned so it cannot quietly come back."""
        from fantasy_bot.execute.session_write import RosterParseError

        roster = self.roster()
        unaware = [replace(p, locked=False) for p in roster]
        action = to_action(self.decide(unaware), league_key="470.l.1")
        before = [
            RosterSlot(f"470.p.{p.player_id}", p.current_slot or "BN", p.name,
                       frozenset({p.position}), locked=p.locked)
            for p in roster
        ]
        with pytest.raises(RosterParseError, match="already started"):
            build_target(before, _requested_slots(action, self.SLOTS), self.SLOTS)


class TestGameStarted:
    """Which statuses lock a player, on the captured pages' own strings."""

    @pytest.mark.parametrize("status", [
        "Final L 10-24 @ Atl", "Final W 21-17 @ NYJ", "Final T 27-27 @ Was",
        # Never captured: a live game. Unfamiliar must read as started.
        "Q2 4:31 W 7-3 vs Buf", "Postponed",
    ])
    def test_started(self, status):
        assert game_started(status)

    @pytest.mark.parametrize("status", [
        "Sun 1:00 pm vs LAC", "Mon 8:15 pm @ Chi", "Sun 1:00 pm @ Ind ",
        "Thu 8:15 pm @ Buf", "Bye", "",
    ])
    def test_not_started(self, status):
        assert not game_started(status)

    def test_a_played_week_page_locks_everyone(self):
        statuses = parse_game_statuses((FIXTURES / "mine_team9_week2_played.html").read_text())
        assert statuses and all(game_started(s) for s in statuses.values())

    def test_an_unplayed_week_page_locks_no_one(self):
        statuses = parse_game_statuses((FIXTURES / "mine_team9_week7_bye.html").read_text())
        assert statuses and not any(game_started(s) for s in statuses.values())
