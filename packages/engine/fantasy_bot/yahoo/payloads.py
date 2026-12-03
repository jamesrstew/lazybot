"""XML request bodies for Yahoo Fantasy write operations.

Yahoo documents these only through scattered sample code, so each builder below
records the shape it produces and every builder is covered by a unit test. Bodies
are serialized with ElementTree rather than string templating: trade notes carry
free text, and a stray '&' in a player's name must not corrupt the request.

Nothing here talks to the network. Building a payload is always safe; sending it
is gated in YahooClient and again in execute/.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Literal

CoverageType = Literal["week", "date"]


def _document(child: ET.Element) -> str:
    root = ET.Element("fantasy_content")
    root.append(child)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _text(parent: ET.Element, tag: str, value: str | int) -> None:
    ET.SubElement(parent, tag).text = str(value)


# ---------------------------------------------------------------------------
# Roster / lineup
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SlotAssignment:
    """One player and the roster slot they should occupy.

    `position` is the Yahoo slot code — QB, RB, WR, TE, W/R/T, K, DEF, BN, IR.
    Bench players must be included explicitly; Yahoo treats the submitted set as
    the complete assignment for the covered week.
    """

    player_key: str
    position: str


def roster_lineup(
    assignments: list[SlotAssignment],
    *,
    week: int,
    coverage_type: CoverageType = "week",
) -> str:
    """PUT team/{team_key}/roster

    <fantasy_content><roster>
      <coverage_type>week</coverage_type><week>3</week>
      <players><player><player_key/><position/></player>...</players>
    </roster></fantasy_content>
    """
    if not assignments:
        raise ValueError("roster_lineup requires at least one assignment")

    duplicates = {a.player_key for a in assignments}
    if len(duplicates) != len(assignments):
        raise ValueError("roster_lineup received the same player_key twice")

    roster = ET.Element("roster")
    _text(roster, "coverage_type", coverage_type)
    _text(roster, "week", week)
    players = ET.SubElement(roster, "players")
    for assignment in assignments:
        player = ET.SubElement(players, "player")
        _text(player, "player_key", assignment.player_key)
        _text(player, "position", assignment.position)
    return _document(roster)


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------


def _player_leg(
    players: ET.Element,
    *,
    player_key: str,
    leg: Literal["add", "drop"],
    team_key: str,
) -> None:
    player = ET.SubElement(players, "player")
    _text(player, "player_key", player_key)
    data = ET.SubElement(player, "transaction_data")
    _text(data, "type", leg)
    # Yahoo keys the team differently depending on the direction of the move.
    _text(data, "destination_team_key" if leg == "add" else "source_team_key", team_key)


def add_drop(
    *,
    team_key: str,
    add_player_key: str | None = None,
    drop_player_key: str | None = None,
    faab_bid: int | None = None,
    wrapped: bool = False,
) -> str:
    """POST league/{league_key}/transactions

    Covers the in-season roster moves:
      - free-agent add            (add only)
      - drop                      (drop only)
      - add/drop                  (both)

    **Proved against the real league on 2026-09-16.** `add/drop` was sent to
    `POST pub-api-rw/fantasy/v2/league/{league_key}/transactions?format=json_f`
    with a crumb, returned **HTTP 201**, and was confirmed by read-back on both
    sides: the added player present on the roster, the dropped player absent, and
    the transactions collection reporting `type: add/drop, status: successful`
    (transaction `470.l.424242.tr.8`). Transcript in
    AGENTS.md ("How lazybot talks to Yahoo").

    That settles what used to be an inference here — the REQUEST takes the same
    per-leg shape Yahoo REPORTS BACK: `type` add/drop, `destination_team_key` on
    an add, `source_team_key` on a drop.

    **The waiver case is proved too, 2026-09-18.** The SAME body — no
    `<type>waiver</type>`, no bid — returned 201 for a player who was genuinely
    on waivers, and created a PENDING claim rather than an immediate add. Yahoo
    decides which from the player's status, not from anything we send.

    Two consequences for any caller:

    * A claim cannot be confirmed by reading the roster back; the player will
      correctly be absent until the weekly run. It is confirmed by finding it in
      `league/{league_key}/transactions;team_key={team_key};type=waiver`, which
      is the ONLY query that returns pending claims — and which answers 400
      without the team_key.
    * A pending claim can be retracted with
      `DELETE transaction/{league_key}.w.c.{team}_{add}_{drop}` (204). Note the
      key shape: it is not a `.tr.N` id, and using one is refused.

    See AGENTS.md ("How lazybot talks to Yahoo").

    **A single leg is NOT proved, and its shape is the documented one.** Only
    add/drop has been sent live. Yahoo's transaction documentation, and the
    widely used `yahoo_fantasy_api` client, send a lone add or drop as one bare
    `<player>` under `<transaction>`, not inside `<players>`; that is the
    default here. `wrapped=True` builds the `<players>` form instead, which is
    the executor's one fallback when Yahoo answers the documented form with a
    4xx (`TransactionExecutor._post`). Both legs always use `<players>`.
    """
    if add_player_key is None and drop_player_key is None:
        raise ValueError("add_drop requires at least one of add_player_key / drop_player_key")
    if faab_bid is not None:
        if add_player_key is None:
            raise ValueError("faab_bid is only meaningful on a claim that adds a player")
        if faab_bid < 0:
            raise ValueError("faab_bid must be non-negative")

    if add_player_key and drop_player_key:
        transaction_type = "add/drop"
    elif add_player_key:
        transaction_type = "add"
    else:
        transaction_type = "drop"

    transaction = ET.Element("transaction")
    _text(transaction, "type", transaction_type)
    if faab_bid is not None:
        _text(transaction, "faab_bid", faab_bid)

    single = not (add_player_key and drop_player_key)
    players = transaction if single and not wrapped else ET.SubElement(transaction, "players")
    if add_player_key:
        _player_leg(players, player_key=add_player_key, leg="add", team_key=team_key)
    if drop_player_key:
        _player_leg(players, player_key=drop_player_key, leg="drop", team_key=team_key)
    return _document(transaction)


def respond_to_trade(
    *,
    transaction_key: str,
    action: Literal["accept", "reject"],
    trade_note: str = "",
) -> str:
    """PUT transaction/{transaction_key} — accept or reject a pending trade."""
    transaction = ET.Element("transaction")
    _text(transaction, "transaction_key", transaction_key)
    _text(transaction, "type", "pending_trade")
    _text(transaction, "trade_note", trade_note)
    _text(transaction, "action", action)
    return _document(transaction)
