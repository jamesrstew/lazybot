"""The team page with both IR slots occupied -- real markup, read back after the
bot's own IR move.

`mine_team9_week7_ir_full.html` is this team's Week 7 page, read from the live
league on 2026-10-17 00:29 UTC, minutes after the lineup run moved Jayden Reed
and Alec Pierce from the bench into the two IR slots. It was trimmed of style,
svg and noscript blocks (every parser returns the same output on the trimmed
page as on the raw one), and the owner's surname, email, profile handle,
account GUIDs and every crumb were scrubbed.

Until this page, no capture had shown an occupied IR row, so the slot code the
IR logic keys on ("IR"), the count `parse_ir_usage` reads, and the open roster
spots that the move frees were all inferred rather than seen.
"""

from __future__ import annotations

from pathlib import Path

from fantasy_bot.ingest.verify import verify_team_page
from fantasy_bot.ingest.yahoo_html import (
    ACTIVE_ROSTER_SIZE,
    IR_SLOTS,
    ParsedMatchup,
    game_started,
    parse_game_statuses,
    parse_ir_usage,
    parse_league_meta,
    parse_page_week,
    parse_player_points,
    parse_projections,
    parse_roster,
)

PAGE = (Path(__file__).parent / "fixtures" / "mine_team9_week7_ir_full.html").read_text()
REED, PIERCE, PRICE = "40063", "34008", "42654"


def slots() -> dict[str, str]:
    return {p.yahoo_id: p.slot for p in parse_roster(PAGE).players}


class TestTheOccupiedIrRows:
    def test_both_players_read_as_ir_and_nobody_is_lost(self):
        roster = parse_roster(PAGE)
        assert roster.parsed and len(roster.players) == 14
        assert slots()[REED] == "IR" and slots()[PIERCE] == "IR"

    def test_yahoo_counts_both_slots_used(self):
        assert parse_ir_usage(PAGE) == (2, 2)

    def test_the_move_frees_two_roster_spots(self):
        active = sum(1 for slot in slots().values() if slot not in IR_SLOTS)
        assert ACTIVE_ROSTER_SIZE - active == 2

    def test_a_third_ir_player_stays_on_the_bench(self):
        # Price is designated IR too, but both slots are taken.
        price = next(p for p in parse_roster(PAGE).players if p.yahoo_id == PRICE)
        assert price.slot == "BN" and price.injury == "IR"


class TestVerification:
    def test_the_page_passes_with_ir_players_off_the_starter_count(self):
        roster = parse_roster(PAGE)
        page_week = parse_page_week(PAGE)
        points = parse_player_points(PAGE)
        statuses = parse_game_statuses(PAGE)
        report = verify_team_page(
            page_html=PAGE,
            roster=roster,
            projections=parse_projections(PAGE),
            # A future week's page carries the current week's ad-block totals
            # (see `fetch_team`), so reconciliation is skipped here.
            matchup=ParsedMatchup(published_totals=()),
            expected_team_name=parse_league_meta(PAGE).team_name,
            expected_week=7,
            on_bye=frozenset(
                pid for pid, p in points.items() if p.on_bye(page_week)
            ),
            started=frozenset(pid for pid, s in statuses.items() if game_started(s)),
        )
        assert report.passed, report.failures
