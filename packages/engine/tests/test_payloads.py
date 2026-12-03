"""Payload shapes are the least-documented part of the Yahoo API, so they get the
most explicit tests. Assertions are on parsed structure, not string equality, so
attribute ordering or declaration style can change without breaking the suite.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from fantasy_bot.yahoo.payloads import (
    SlotAssignment,
    add_drop,
    respond_to_trade,
    roster_lineup,
)


def parse(xml: str) -> ET.Element:
    root = ET.fromstring(xml)
    assert root.tag == "fantasy_content"
    return root


class TestRosterLineup:
    def test_emits_slot_per_player(self):
        root = parse(
            roster_lineup(
                [
                    SlotAssignment("461.p.100", "QB"),
                    SlotAssignment("461.p.200", "W/R/T"),
                    SlotAssignment("461.p.300", "BN"),
                ],
                week=3,
            )
        )
        roster = root.find("roster")
        assert roster.findtext("coverage_type") == "week"
        assert roster.findtext("week") == "3"

        players = roster.find("players").findall("player")
        assert [(p.findtext("player_key"), p.findtext("position")) for p in players] == [
            ("461.p.100", "QB"),
            ("461.p.200", "W/R/T"),
            ("461.p.300", "BN"),
        ]

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="at least one assignment"):
            roster_lineup([], week=1)

    def test_rejects_duplicate_player(self):
        # A duplicate means two slots claim the same player: Yahoo would reject it,
        # but we want to fail before burning a request and before the veto window.
        with pytest.raises(ValueError, match="same player_key twice"):
            roster_lineup(
                [SlotAssignment("461.p.1", "RB"), SlotAssignment("461.p.1", "BN")], week=1
            )


class TestAddDrop:
    def test_free_agent_add(self):
        root = parse(add_drop(team_key="461.l.1.t.7", add_player_key="461.p.9"))
        txn = root.find("transaction")
        assert txn.findtext("type") == "add"
        assert txn.find("faab_bid") is None

        # The documented single-leg form: one bare <player>, no <players>.
        assert txn.find("players") is None
        player = txn.find("player")
        assert player.findtext("player_key") == "461.p.9"
        assert player.findtext("transaction_data/type") == "add"
        assert player.findtext("transaction_data/destination_team_key") == "461.l.1.t.7"

    def test_drop_uses_source_team_key(self):
        root = parse(add_drop(team_key="461.l.1.t.7", drop_player_key="461.p.4"))
        txn = root.find("transaction")
        assert txn.findtext("type") == "drop"
        data = txn.find("player/transaction_data")
        assert data.findtext("type") == "drop"
        assert data.findtext("source_team_key") == "461.l.1.t.7"
        assert data.find("destination_team_key") is None

    def test_waiver_claim_with_faab(self):
        root = parse(
            add_drop(
                team_key="461.l.1.t.7",
                add_player_key="461.p.9",
                drop_player_key="461.p.4",
                faab_bid=34,
            )
        )
        txn = root.find("transaction")
        assert txn.findtext("type") == "add/drop"
        assert txn.findtext("faab_bid") == "34"
        legs = [p.findtext("transaction_data/type") for p in txn.findall("players/player")]
        assert legs == ["add", "drop"]

    @pytest.mark.parametrize("leg", ["add_player_key", "drop_player_key"])
    def test_a_single_leg_can_be_wrapped_for_the_fallback(self, leg):
        root = parse(add_drop(team_key="461.l.1.t.7", wrapped=True, **{leg: "461.p.9"}))
        txn = root.find("transaction")
        assert txn.find("player") is None
        assert txn.find("players/player").findtext("player_key") == "461.p.9"

    def test_zero_faab_bid_is_kept(self):
        # A $0 bid is a real, meaningful claim. It must not be dropped as falsy.
        root = parse(add_drop(team_key="461.l.1.t.7", add_player_key="461.p.9", faab_bid=0))
        assert root.find("transaction").findtext("faab_bid") == "0"

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({}, "at least one of"),
            ({"drop_player_key": "461.p.4", "faab_bid": 5}, "only meaningful on a claim"),
            ({"add_player_key": "461.p.9", "faab_bid": -1}, "non-negative"),
        ],
    )
    def test_rejects_invalid_combinations(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            add_drop(team_key="461.l.1.t.7", **kwargs)


class TestRespondToTrade:
    def test_reject(self):
        root = parse(respond_to_trade(transaction_key="461.l.1.pt.2", action="reject"))
        txn = root.find("transaction")
        assert txn.findtext("type") == "pending_trade"
        assert txn.findtext("action") == "reject"

    def test_note_with_xml_metacharacters_is_escaped(self):
        # Trade notes are free text and will eventually contain a '&' or a '<'.
        note = 'No thanks — Chase & Co. are "not" available <ever>'
        xml = respond_to_trade(
            transaction_key="461.l.1.pt.2", action="reject", trade_note=note
        )
        assert "&amp;" in xml
        assert parse(xml).find("transaction").findtext("trade_note") == note
