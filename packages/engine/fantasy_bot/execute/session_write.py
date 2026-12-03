"""Autonomous roster writes over a captured Yahoo browser session.

This is `scripts/probe_write_contract.py` graduated into the `Executor`
interface. The probe discovered the contract; this module is the only place
allowed to use it, and it deliberately discovers nothing.

WHAT WAS ESTABLISHED, AND WHERE
-------------------------------
Yahoo's OAuth write scope is dead — `fspt-w` and `fspt-r` both return
`invalid_scope`, verified 2026-09-13. The *transport* is not. On 2026-09-14 a
per-player roster PUT over cookie auth was sent against the real league,
returned 200, and was confirmed by read-back on both sides of a starter/bench
swap, which was then reverted. AGENTS.md ("How lazybot talks to Yahoo") is the transcript.

    GET  pub-api.fantasysports.yahoo.com/fantasy/v3/getCrumb?format=json_f
    GET  pub-api-rw.../fantasy/v2/team/{team_key}/roster;week={week}?format=json_f
    PUT  pub-api-rw.../fantasy/v2/team/{team_key}/roster?format=json_f&crumb=...

Four contract facts worth not re-deriving:

  * The crumb lives on the **read** host under **v3** — the same path on
    `pub-api-rw` is a 404 — and it rotates. It is fetched per write and never
    stored, never logged, never persisted.
  * `format=json_f` returns flat JSON, so this path needs no `xmltodict`.
  * The 2026 game key is **470**, not the 461 that several older comments
    assume. It is resolved at runtime here rather than hardcoded, because a
    hardcoded season constant is exactly how the 461 comments went stale.
  * `player_key` is `{game_key}.p.{yahoo_id}`, and the bare numeric id the HTML
    scraper yields (and that `decide/weekly.to_action` puts in the payload) is
    that `yahoo_id`.

The body shape is the per-player `<position>` form that `yahoo/payloads.py`
already builds. It is NOT `<action>start_active_players</action>`, which every
public example of this endpoint uses: that invokes Yahoo's own auto-start
heuristic and would mean submitting Yahoo's lineup instead of ours, which is
strictly worse than the advisory product.

THE DANGEROUS PROPERTY
----------------------
**A roster PUT replaces the entire week's assignment.** Every player must be in
the body carrying the slot they should occupy. A player omitted, or one whose
slot was misparsed, is benched — silently, with a 200 and a
`"status": "success"`. So the before-read is *validated* before any part of it
is echoed back, and a read that is not fully understood aborts before anything
is sent. `assert_safe_to_echo` is that guard, and it is shared verbatim with the
probe so the two cannot drift.

SAFETY GATES
------------
Writes are blocked in three independent places, and that redundancy is house
policy rather than an accident: at this transport (`settings.writes_allowed`,
checked both before any network call and again immediately before the PUT), in
the caller in `execute/`, and again by the veto queue. A write also gets exactly
one attempt: retrying a PUT that Yahoo may already have accepted is the second
submission D3 exists to prevent.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
import structlog

from fantasy_bot.config import Settings
from fantasy_bot.execute.executor import (
    Action,
    ActionKind,
    ExecutionResult,
    Executor,
    Outcome,
)
from fantasy_bot.notify.telegram import Level, redact_token
from fantasy_bot.yahoo import payloads
from fantasy_bot.yahoo.client import YahooWriteBlockedError
from fantasy_bot.yahoo.session import YahooSession

log = structlog.get_logger(__name__)

# The read/write host Yahoo's own web app talks to. Same v2 resource tree as the
# public API, authenticated by the browser session cookie rather than OAuth.
RW_BASE = "https://pub-api-rw.fantasysports.yahoo.com/fantasy/v2"

# The crumb lives on the READ host, under v3. Verified 2026-09-14: the same path
# on pub-api-rw is a 404.
CRUMB_URL = "https://pub-api.fantasysports.yahoo.com/fantasy/v3/getCrumb?format=json_f"

TIMEOUT = 30.0

# Slots that are not part of the starting lineup. "IL" is Yahoo's web-page label
# for what the API calls "IR"; both are accepted here so a page-sourced slot
# vocabulary cannot be mistaken for a starting slot.
NON_STARTING_SLOTS = frozenset({"BN", "IR", "IL"})
IR_SLOTS = frozenset({"IR", "IL"})

# The lineup payload's IR-slot moves, `{yahoo_id: "IR" | "BN"}`.
RESERVE_KEY = "reserve"


class RosterParseError(RuntimeError):
    """The roster response could not be parsed into something safe to echo back.

    Raised rather than returned, and never defaulted around. The whole hazard of
    this transport is that `payloads.roster_lineup` submits the COMPLETE
    assignment for the week — so a parse that silently loses a player, or that
    cannot read one player's slot and guesses, turns a lineup change into a
    bench-everyone.
    """


def redact_crumb(url: str) -> str:
    """Strip the CSRF token out of a URL bound for a log line or a transcript."""
    return re.sub(r"(crumb=)[^&\s]+", r"\1<redacted>", url)


# ---------------------------------------------------------------------------
# Roster shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RosterSlot:
    """One player as Yahoo currently has them assigned.

    `position` is the slot they occupy right now, read from the response and
    never defaulted. `eligible` is the set of slots they may legally occupy.
    """

    player_key: str
    position: str
    name: str
    eligible: frozenset[str]
    # True when Yahoo reports this player as no longer editable — his game has
    # kicked off. Read from the per-player `is_editable`, which arrives as the
    # STRING "0"/"1" (captured 2026-09-14, see AGENTS.md ("How lazybot talks to Yahoo")).
    #
    # Absent means unknown, and unknown is treated as editable rather than
    # locked: blocking on a field Yahoo might stop sending would be a refusal
    # that cannot stop refusing, and the read-back still verifies the result.
    locked: bool = False
    # Yahoo's can't-cut list. Read from `is_undroppable`, the STRING "0"/"1". It
    # changes during the season: DeVonta Smith read 1 on 2026-09-14, was refused
    # as can't-cut on 2026-10-28, and read 0 on 2026-11-01. Absent means unknown,
    # which is treated as droppable because Yahoo refuses at the wire anyway.
    undroppable: bool = False

    @property
    def yahoo_id(self) -> str:
        """The bare numeric id, which is what the crosswalk and payloads carry."""
        return self.player_key.rsplit(".p.", 1)[-1]

    @property
    def is_starting(self) -> bool:
        return self.position not in NON_STARTING_SLOTS


@dataclass(frozen=True, slots=True)
class SlotChange:
    player_key: str
    name: str
    before: str
    after: str

    def __str__(self) -> str:
        return f"{self.name} ({self.player_key}): {self.before} -> {self.after}"


@dataclass(frozen=True, slots=True)
class RosterWritePlan:
    """Exactly what would be sent, and how it differs from what Yahoo has.

    Building a plan performs reads only, so it is safe under `BOT_DRY_RUN` and
    is what shadow mode runs: construct the real body for a real week and diff
    it against the live roster, so a body that would have benched someone shows
    up as a diff rather than as a Monday-morning discovery.
    """

    team_key: str
    week: int
    before: tuple[RosterSlot, ...]
    target: tuple[payloads.SlotAssignment, ...]
    changes: tuple[SlotChange, ...]
    body: str

    @property
    def is_noop(self) -> bool:
        return not self.changes

    def describe(self) -> str:
        if self.is_noop:
            return f"week {self.week}: roster already matches the decision; no change"
        return f"week {self.week}: " + "; ".join(str(c) for c in self.changes)


# ---------------------------------------------------------------------------
# Parsing — shared with scripts/probe_write_contract.py
# ---------------------------------------------------------------------------


def _declared_player_count(data: Any) -> int | None:
    """The roster size Yahoo states alongside the players collection, if present.

    json_f puts collection metadata in a sibling `<name>:attributes` object:
    `roster["players:attributes"] == {"count": 14}`. Searched for rather than
    navigated to, because the surrounding shape varies and a hardcoded path that
    silently misses would turn this guard off without anyone noticing.

    None means Yahoo did not declare one — the check is skipped rather than
    guessed at.
    """
    if isinstance(data, dict):
        for key, value in data.items():
            if key.endswith(":attributes") and isinstance(value, dict):
                count = value.get("count")
                if isinstance(count, int):
                    return count
                if isinstance(count, str) and count.isdigit():
                    return int(count)
            found = _declared_player_count(value)
            if found is not None:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _declared_player_count(item)
            if found is not None:
                return found
    return None


def extract_players(raw: str) -> list[RosterSlot]:
    """Pull every roster entry out of a `json_f` roster response.

    Yahoo's json_f varies in whether collections arrive as lists or as
    integer-keyed objects, so both are handled — but an unrecognized shape is an
    error, not a default.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RosterParseError(f"response was not JSON: {exc}") from exc

    found: list[RosterSlot] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            key = node.get("player_key")
            if isinstance(key, str):
                position = _selected_position(node)
                if position is None:
                    raise RosterParseError(
                        f"player {key} has no readable selected_position. Refusing to "
                        "guess: submitting a roster with a guessed slot would bench a "
                        "real player. Response shape needs handling in "
                        "_selected_position()."
                    )
                found.append(
                    RosterSlot(
                        player_key=key,
                        position=position,
                        name=_player_name(node),
                        eligible=_eligible_positions(node),
                        locked=str(node.get("is_editable", "1")) == "0",
                        undroppable=str(node.get("is_undroppable", "0")) == "1",
                    )
                )
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    if not found:
        raise RosterParseError("no players found in the roster response")

    # Every player_key in the raw body must have produced a parsed player. If the
    # walker missed a branch, the PUT would submit a SUBSET — which benches
    # everyone it omitted. Counting the raw occurrences catches that.
    raw_keys = len(re.findall(r'"player_key"\s*:', raw))
    if raw_keys != len(found):
        raise RosterParseError(
            f"parsed {len(found)} players but the response mentions player_key "
            f"{raw_keys} times. The walker is missing a branch; submitting this "
            "would bench everyone it skipped."
        )

    # The check above compares the body against ITSELF, so it cannot catch a
    # response that is a subset of the real roster — a truncated page, a
    # partial edge cache, a server-side error that returns five of fourteen
    # players. That body parses consistently, passes every internal check, and
    # produces a PUT that benches the nine it omitted and takes any IR player
    # off IR as a side effect. Yahoo answers 200 "success".
    #
    # Yahoo declares the true size alongside the collection. Captured
    # 2026-09-14 from the live league: roster["players:attributes"]["count"]
    # == 14, matching the 14 player nodes.
    declared = _declared_player_count(data)
    if declared is not None and declared != len(found):
        raise RosterParseError(
            f"Yahoo declared {declared} players but the response carried "
            f"{len(found)}. This is a partial roster; submitting it would bench "
            f"the {declared - len(found)} it omitted."
        )

    duplicates = [k for k, n in Counter(p.player_key for p in found).items() if n > 1]
    if duplicates:
        raise RosterParseError(
            f"the same player_key appeared twice in the roster: {sorted(duplicates)}. "
            "Yahoo rejects a body with a duplicate player, and a response that "
            "contains one is not understood."
        )
    return found


def _selected_position(player: dict) -> str | None:
    """The slot this player currently occupies, or None if it cannot be read."""
    node = player.get("selected_position")
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        value = node.get("position")
        if isinstance(value, str):
            return value
    if isinstance(node, list):
        for entry in node:
            if isinstance(entry, dict) and isinstance(entry.get("position"), str):
                return entry["position"]
    return None


def _player_name(player: dict) -> str:
    """Best-effort display name, so a diff and an alert are readable by a human."""
    node = player.get("name")
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        full = node.get("full")
        if isinstance(full, str):
            return full
    return player.get("player_key", "?")


def _eligible_positions(player: dict) -> frozenset[str]:
    """Which slots this player may legally occupy."""
    out: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, str):
            out.add(value)
        elif isinstance(value, dict):
            for inner in value.values():
                collect(inner)
        elif isinstance(value, list):
            for inner in value:
                collect(inner)

    collect(player.get("eligible_positions"))
    return frozenset(out)


def assert_safe_to_echo(
    players: Sequence[RosterSlot],
    *,
    expected_slots: Sequence[str] | None = None,
    allow_unfilled_slots: bool = False,
) -> None:
    """Refuse to build a body out of a roster read we do not understand.

    The submitted set is the complete assignment for the week, so every player
    we are *not* changing is still carried in the body at the slot we read for
    them. That is only safe if the read was understood, so it is checked rather
    than assumed.

    `allow_unfilled_slots` exists because the same check has two callers with
    genuinely different obligations, and a refusal that cannot stop refusing is
    an outage rather than rigor:

      * The probe echoes the roster back unchanged, so its starting slots must
        match the league's exactly (False, the default).
      * The executor runs against a live roster that may legitimately have an
        empty starting slot — a player was dropped and not replaced. Refusing
        there would block every lineup write until a human noticed. With True,
        the parsed starters must still be a sub-multiset of the league's slots,
        which is what actually catches a misparse (two QB slots on a roster with
        one), without refusing on a roster that is merely short a player.
    """
    if not players:
        raise RosterParseError("refusing to submit an empty roster")

    # Classify against the LEAGUE's vocabulary, not a hardcoded list of the
    # three non-starting codes we happened to have seen.
    #
    # `NON_STARTING_SLOTS` is {BN, IR, IL}. Yahoo's NFL game also uses `IR+` and
    # `NA`, and a player in either was classified as a STARTER, landed in `got`,
    # and failed the excess check below -- so one IR+ player on the roster
    # refused every lineup write, every week, until someone noticed. The message
    # blamed a misparse, which would have sent the reader into
    # `_selected_position`, which was working correctly the whole time.
    #
    # Anything outside the league's own starting slots is non-starting by
    # definition and is preserved verbatim by `_slot_for_unnamed`. The excess
    # check keeps its real job: catching two QBs on a one-QB roster.
    if expected_slots:
        known = set(expected_slots)
        starters = [p for p in players if p.position in known]
        unknown = sorted({p.position for p in players if p.position not in known}
                         - NON_STARTING_SLOTS)
        if unknown:
            log.warning("session_write.unrecognized_slots", slots=unknown)
    else:
        starters = [p for p in players if p.is_starting]

    if not starters:
        raise RosterParseError(
            "every player parsed as bench/IR. A real roster always has starters, so "
            "this is a parse failure — and submitting it would bench the whole team."
        )
    if not expected_slots:
        return

    got = Counter(p.position for p in starters)
    want = Counter(expected_slots)
    if allow_unfilled_slots:
        excess = got - want
        if excess:
            raise RosterParseError(
                f"parsed starting slots {sorted(got.elements())} are not a subset of "
                f"the league's slots {sorted(want.elements())} (excess: "
                f"{sorted(excess.elements())}). Refusing to submit a lineup we do "
                "not understand."
            )
        return
    if got != want:
        raise RosterParseError(
            f"starting slots {sorted(got.elements())} do not match the league's "
            f"configured slots {sorted(want.elements())}. Refusing to submit a "
            "lineup we do not understand."
        )


# ---------------------------------------------------------------------------
# The requested lineup
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RequestedSlot:
    yahoo_id: str
    slot: str


def _requested_slots(action: Action, expected_slots: Sequence[str]) -> list[_RequestedSlot]:
    """Read `decide/weekly.to_action`'s payload, strictly.

    The payload is `{"slots": [{"index", "slot", "player_id"}, ...]}` and carries
    starters only — the bench is implied, which is precisely the thing this
    transport cannot afford to leave implied.
    """
    raw = action.payload.get("slots")
    if not isinstance(raw, list) or not raw:
        raise RosterParseError(
            "action payload has no 'slots' list; refusing to guess a lineup"
        )

    requested: list[_RequestedSlot] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise RosterParseError(f"slot entry is not an object: {entry!r}")
        slot = entry.get("slot")
        player_id = entry.get("player_id")
        if not isinstance(slot, str) or not slot:
            raise RosterParseError(f"slot entry has no readable slot: {entry!r}")
        if not isinstance(player_id, str | int) or str(player_id) == "":
            raise RosterParseError(f"slot entry has no readable player_id: {entry!r}")
        # Accept either the bare yahoo_id the optimizer carries or a full
        # player_key, so a caller that already resolved one is not punished.
        requested.append(_RequestedSlot(str(player_id).rsplit(".p.", 1)[-1], slot))

    duplicates = [k for k, n in Counter(r.yahoo_id for r in requested).items() if n > 1]
    if duplicates:
        raise RosterParseError(
            f"the decision starts the same player in two slots: {sorted(duplicates)}"
        )

    # A SUB-MULTISET, not equality. The optimizer drops any slot it cannot
    # legally fill (`decide/lineup.py`: `if cost[i, j] < ineligible_cost`), and
    # `startable` excludes bye-week players -- so when the only K or the only DEF
    # is on bye, the decision legitimately fills 8 of 9 slots.
    #
    # Demanding equality meant the executor sent NOTHING in that week: the eight
    # fillable slots were abandoned along with the ninth. That is a recurring
    # in-season condition (weeks 5-14, any roster carrying one K or one DEF), and
    # it failed in exactly the weeks a lineup change matters most.
    #
    # It also made `allow_unfilled_slots=True` dead for its stated purpose --
    # this check refused one call earlier, so `assert_safe_to_echo` was never
    # reached on the very path that flag exists to permit.
    #
    # What still refuses is a slot the league does not have, or more of one than
    # it has: two QBs on a one-QB roster is the misparse this was written to
    # catch, and that is what `excess` tests.
    got = Counter(r.slot for r in requested)
    want = Counter(expected_slots)
    excess = got - want
    if excess:
        raise RosterParseError(
            f"the decision fills slots {sorted(got.elements())}, which the league's "
            f"starting lineup {sorted(want.elements())} does not allow (excess: "
            f"{sorted(excess.elements())}). Refusing to submit a lineup that does "
            "not match the league's shape."
        )
    return requested


def _slot_for_unnamed(
    player: RosterSlot, expected_slots: Sequence[str], claimed: set[str]
) -> str:
    """Where a player the decision did not mention belongs in the body.

    Benching everything unnamed is wrong in two distinct ways.

    First, a slot code the league does not use is not a lineup choice at all.
    IR was already preserved, but Yahoo's NFL game also uses `IR+` and `NA`, and
    benching one of those is a roster transaction nobody asked for -- it may be
    rejected outright, or it may cost an IR slot. Anything outside the league's
    own starting vocabulary is therefore preserved verbatim, rather than a
    hardcoded list of the three codes we happened to have seen.

    Second, when the decision leaves a starting slot UNFILLED -- which it does
    legitimately when the only K or DEF is on bye -- the player currently sitting
    in that slot must be left where he is. Benching him would pull a starter out
    of DEF for no reason, as a side effect of a bye hole somewhere else.

    A player in a starting slot that the decision DID claim for somebody else is
    benched, which is the ordinary case and the whole point of a lineup change.
    """
    if player.locked:
        # His game has kicked off. Yahoo will not accept a change to him, and a
        # body that tries takes the whole PUT down with it — including the other
        # eight slots that were perfectly legal. The canonical case is the Sunday
        # sweep after Thursday Night Football.
        return player.position
    if player.position not in expected_slots:
        # Not a starting slot in this league: IR, IR+, NA, BN, or something
        # Yahoo adds next season. Leave it exactly as it is.
        return player.position
    if player.position not in claimed:
        # A starting slot the decision left unfilled. He keeps it.
        return player.position
    return "BN"


def _requested_reserve(action: Action) -> dict[str, str]:
    """`{yahoo_id: "IR" | "BN"}`: the IR-slot moves the decision asked for.

    Optional, and read leniently where `_requested_slots` is strict: a reserve
    move is worth a bench spot, never the lineup, so a malformed entry is
    dropped rather than refusing the write.
    """
    raw = action.payload.get(RESERVE_KEY)
    if not isinstance(raw, dict):
        return {}
    return {
        str(pid).rsplit(".p.", 1)[-1]: slot
        for pid, slot in raw.items()
        if slot in ("IR", "BN")
    }


def _reserve_slot(player: RosterSlot, wanted: str) -> str | None:
    """The slot a requested IR move may actually give him, or None to skip it.

    Yahoo's own word decides, both ways: a player goes to IR only when the
    roster read lists IR among his eligible positions (it does for a player
    Yahoo carries as Injured Reserve, measured on the live roster 2026-10-16),
    and comes off it only when it no longer does. The second matters because no
    captured team page has shown an occupied IR row, so a page that renders one
    without its designation must not read as "healed" and bounce him back to
    the bench every run. Nobody locked moves. Skipped, not refused -- see
    `_requested_reserve`.
    """
    if player.locked:
        return None
    if wanted == "IR" and player.position == "BN" and "IR" in player.eligible:
        return "IR"
    if wanted == "BN" and player.position in IR_SLOTS and "IR" not in player.eligible:
        return "BN"
    return None


def build_target(
    before: Sequence[RosterSlot],
    requested: Sequence[_RequestedSlot],
    expected_slots: Sequence[str],
    reserve: dict[str, str] | None = None,
) -> list[payloads.SlotAssignment]:
    """The complete week assignment: every player on the roster, with a slot.

    Anyone the decision did not name keeps a slot chosen by `_slot_for_unnamed`
    rather than being benched outright — see there for why benching everything
    unnamed is wrong in two distinct ways.

    `reserve` moves a bench player to IR, or an IR player back to the bench,
    for anyone the lineup itself does not name.
    """
    by_id: dict[str, RosterSlot] = {}
    for player in before:
        by_id[player.yahoo_id] = player

    wanted: dict[str, str] = {}
    for entry in requested:
        player = by_id.get(entry.yahoo_id)
        if player is None:
            raise RosterParseError(
                f"the decision starts player {entry.yahoo_id}, who is not on the "
                "roster Yahoo just returned. Refusing to submit: the crosswalk or "
                "the roster read disagrees with the decision."
            )
        wanted[player.player_key] = entry.slot

    # A locked player cannot be moved, and asking Yahoo to move one risks the
    # whole PUT — the legal slot changes go down with it, and the next run
    # rebuilds the identical body and fails identically, so "the next run
    # reconsiders from current state" does not recover it.
    #
    # Refused here rather than silently pinned: the decision and the roster
    # genuinely disagree, and quietly submitting something other than what was
    # decided is how this system loses the user's trust. The optimizer does not
    # read `locked` (it filters only on `startable`), so this is the only place
    # the conflict can be seen.
    immovable = [
        f"{p.name} ({p.player_key}) is locked in {p.position}, decision wants "
        f"{wanted[p.player_key]}"
        for p in before
        if p.locked and wanted.get(p.player_key, p.position) != p.position
    ]
    if immovable:
        raise RosterParseError(
            "the decision moves a player whose game has already started: "
            + "; ".join(immovable)
            + ". Refusing to submit — Yahoo may reject the entire roster PUT."
        )

    claimed = {entry.slot for entry in requested}

    target: list[payloads.SlotAssignment] = []
    for player in before:
        position = wanted.get(player.player_key)
        if position is None and player.yahoo_id in (reserve or {}):
            position = _reserve_slot(player, reserve[player.yahoo_id])
            if position is None:
                log.warning(
                    "session_write.reserve_move_skipped", player=player.name,
                    wanted=reserve[player.yahoo_id], position=player.position,
                    eligible=sorted(player.eligible), locked=player.locked,
                )
        if position is None:
            position = _slot_for_unnamed(player, expected_slots, claimed)
        target.append(
            payloads.SlotAssignment(player_key=player.player_key, position=position)
        )

    # The body must name every player on the roster exactly once. Anything else
    # benches somebody, and this is the last place to notice.
    if len(target) != len(before):
        raise RosterParseError(
            f"built {len(target)} assignments for a roster of {len(before)}"
        )
    return target


def _changes(
    before: Sequence[RosterSlot], target: Sequence[payloads.SlotAssignment]
) -> list[SlotChange]:
    current = {p.player_key: p for p in before}
    out: list[SlotChange] = []
    for assignment in target:
        player = current[assignment.player_key]
        if player.position != assignment.position:
            out.append(
                SlotChange(
                    player_key=player.player_key,
                    name=player.name,
                    before=player.position,
                    after=assignment.position,
                )
            )
    return out


# ---------------------------------------------------------------------------
# The executor
# ---------------------------------------------------------------------------


class SessionWriteError(RuntimeError):
    """A transport-level failure: no session, a bad status, an unreadable body.

    Carries `status` when Yahoo answered at all. A refusal that reached Yahoo
    and a refusal that never left this process are different facts, and the
    audit row on `proposed_action` is the place they get told apart — so the
    status travels with the error rather than being lost by raising.
    `None` means nothing was answered: a timeout, a DNS failure, no session.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# The transport, as free functions
# ---------------------------------------------------------------------------
#
# These were private methods on SessionWriteExecutor until a second write path
# needed them. They are promoted rather than copied, and they stay in THIS file
# rather than moving to a new module, for the reason AGENTS.md gives about the
# probe: the thing that was validated against the real league and the thing that
# runs in production must not be able to drift apart. `scripts/probe_write_
# contract.py` already imports RW_BASE, CRUMB_URL, TIMEOUT and
# assert_safe_to_echo from here; `execute/transactions.py` now imports these.
#
# The executor keeps its methods as thin delegates so its own call sites and
# tests are unchanged.


def require_session(
    provider: Callable[[], YahooSession | None], *, league_id: str, team_id: str
) -> YahooSession:
    session = provider()
    if session is None:
        raise SessionWriteError(
            "no Yahoo session on file. Capture one at /admin/session/form."
        )
    if not league_id or not team_id:
        raise SessionWriteError(
            "YAHOO_LEAGUE_ID and YAHOO_TEAM_ID must both be set; the team id is "
            "not assumable (this league's owner is team 9, not team 1)."
        )
    if session.is_stale:
        # Not fatal — age is a prompt to re-probe, not an expiry claim — but
        # it is the single point of failure, so it is on the record.
        log.warning("session_write.session_stale", **session.redacted())
    return session


def open_client(session: YahooSession) -> httpx.Client:
    # follow_redirects=False deliberately. The cookie is a full Yahoo account
    # session, Mail included; httpx does not strip client-level headers across
    # a cross-origin redirect, so a 302 would replay the whole session to
    # whatever host sent it. A redirect is also not a valid answer to an API
    # call — it is a finding.
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=False,
        headers={
            "User-Agent": session.user_agent,
            "Accept": "application/json",
            # Yahoo's own app sends these on the XHR; some edges check them.
            "Origin": "https://football.fantasysports.yahoo.com",
            "Referer": "https://football.fantasysports.yahoo.com/",
        },
    )


def call(
    http: httpx.Client,
    session: YahooSession,
    method: str,
    url: str,
    *,
    body: str | None = None,
) -> tuple[str, int]:
    """One request. Returns (body, status) — never retries, raises on non-2xx.

    The status comes back alongside the body rather than being stashed on an
    object, because it is the caller that has to record what Yahoo answered and
    two write paths cannot share one slot. 201 and 204 both pass the 2xx check:
    a transaction POST answers 201 and a claim cancellation answers 204.
    """
    # The cookie is attached per-request rather than on the client, so it is
    # never carried anywhere the client might later be pointed.
    headers = {"Cookie": session.cookie_header}
    if body is not None:
        headers["Content-Type"] = "application/xml"

    safe_url = redact_crumb(url)
    try:
        response = http.request(method, url, content=body, headers=headers)
    except httpx.HTTPError as exc:
        raise SessionWriteError(f"{method} {safe_url} transport error: {exc}") from exc

    if response.is_redirect:
        raise SessionWriteError(
            f"{method} {safe_url} returned {response.status_code} redirect to "
            f"{response.headers.get('location', '?')} — not followed. The session "
            "is probably not being accepted.",
            status=response.status_code,
        )
    if not 200 <= response.status_code < 300:
        raise SessionWriteError(
            f"{method} {safe_url} returned HTTP {response.status_code}: "
            f"{redact_crumb(response.text[:300])}",
            status=response.status_code,
        )
    log.debug("session_write.call_ok", method=method, url=safe_url)
    return response.text, response.status_code


def decision_game_key(action: Action) -> str:
    """The game key the decision was made against, from its own key.

    `idempotency_key` is "{league_key}|{week}|{hash}" and league_key is
    "{game_key}.l.{league_id}". Parsed strictly: a key that does not carry a
    game key is refused rather than defaulted, because defaulting here picks
    a season, and picking the wrong one addresses somebody else's league.
    """
    league_key = action.idempotency_key.split("|", 1)[0]
    game_key = league_key.split(".l.", 1)[0].strip()
    if not game_key or not game_key.isdigit():
        raise SessionWriteError(
            f"could not read a game key from idempotency_key "
            f"{action.idempotency_key!r}. Expected "
            "'{game_key}.l.{league_id}|{week}|{hash}'."
        )
    return game_key


def live_game_key(http: httpx.Client, session: YahooSession) -> str:
    """Resolve the season's game key rather than hardcoding it.

    470 in 2026. Several comments in this repo still say 461, which is what
    a hardcoded season constant turns into.
    """
    raw, _ = call(http, session, "GET", f"{RW_BASE}/game/nfl?format=json_f")
    try:
        key = json.loads(raw)["fantasy_content"]["game"]["game_key"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SessionWriteError(f"could not read game_key from /game/nfl: {exc}") from exc
    if not key:
        raise SessionWriteError("/game/nfl returned an empty game_key")
    return str(key)


def fetch_crumb(http: httpx.Client, session: YahooSession) -> str:
    """Fetch the CSRF crumb. Per write, never stored.

    It rotates far faster than the cookie does, and it is a live CSRF token,
    so it exists only as a local for the duration of one call and is redacted
    out of every URL that reaches a log. It lives on the READ host under v3 —
    the same path on pub-api-rw is a 404.
    """
    raw, _ = call(http, session, "GET", CRUMB_URL)
    try:
        value = json.loads(raw)["service"]["crumb"]
    except (json.JSONDecodeError, KeyError, TypeError):
        value = None
    if not value:
        raise SessionWriteError(
            "crumb came back empty, which is what an unauthenticated call "
            "returns. The cookie is probably no longer being accepted."
        )
    return str(value)


class SessionWriteExecutor(Executor):
    """Sets the lineup on Yahoo by replaying a captured browser session.

    Autonomous, and says so. Nothing in the running system calls this yet: the
    jobs, the scheduler and the veto queue are wired separately, and the
    `is_autonomous` flag is what every alert and the dashboard read to decide
    whether to tell the user a move was *executed* or only *instructed*.
    """

    def __init__(
        self,
        settings: Settings,
        session_provider: Callable[[], YahooSession | None],
        *,
        expected_slots: Sequence[str],
        league_id: str = "",
        team_id: str = "",
        notifier: Any = None,
    ) -> None:
        # A provider rather than a session, because the cookie is recaptured out
        # of band at /admin/session/form and a long-lived executor must pick the
        # new one up without a restart.
        self._settings = settings
        self._session_provider = session_provider
        # Required, not defaulted. The league's starting slots are what tells a
        # misparsed roster from a real one, and defaulting a league constant is
        # how this repo has produced confident wrong output before.
        self._expected_slots = tuple(expected_slots)
        if not self._expected_slots:
            raise ValueError("expected_slots is required; it is the shape guard")
        self._league_id = league_id or settings.yahoo_league_id
        self._team_id = team_id or settings.yahoo_team_id
        self._notifier = notifier
        # The body last submitted, for the veto queue's audit trail. Public and
        # mutable rather than returned, because `Executor.execute` returns an
        # `ExecutionResult` shared with transports that have no body at all.
        # Safe as instance state only because the worker builds one executor per
        # row; it is never shared across concurrent writes.
        self.last_request_body = ""
        self.last_response_status: int | None = None
        self._last_status: int | None = None
        # The roster as Yahoo reported it back after the write. `proposed_action`
        # keeps it because it is the only evidence the write took effect — the
        # PUT's own 200 says Yahoo accepted the request, not that the lineup
        # changed.
        self.last_after_state: dict[str, str] | None = None

    @property
    def name(self) -> str:
        return "session_write"

    @property
    def is_autonomous(self) -> bool:
        return True

    # -- public API ---------------------------------------------------------

    def plan(self, action: Action) -> RosterWritePlan:
        """Build the exact PUT body and diff it against the live roster.

        Reads only. This is shadow mode, and it is deliberately not gated on
        `writes_allowed` — the entire point is to run it for weeks while writes
        are still off.
        """
        if action.kind is not ActionKind.SET_LINEUP:
            raise SessionWriteError(
                f"{action.kind} is not supported by this transport, which sets "
                "lineups and nothing else. Adds, drops and waiver claims go to "
                "TransactionExecutor (execute/transactions.py) — a separate "
                "endpoint behind a separate flag. Routing happens in "
                "execute/factory.py; reaching here means it did not."
            )

        requested = _requested_slots(action, self._expected_slots)
        # The write target comes from the DECISION, not from a live call.
        #
        # `Action.idempotency_key` is "{league_key}|{week}|{hash}", and
        # league_key is "470.l.424242" — the game key and the league id that the
        # decision was actually made against. Composing the target from
        # /game/nfl instead made the write target a function of a network call at
        # execution time, which cuts against D1: every decision must be
        # reproducible from the stored inputs alone.
        #
        # It was also wrong across a season boundary. `league_id` is
        # season-scoped, and Yahoo rolls /game/nfl to the next season in the
        # spring, so from roughly February the executor composed
        # {next_game_key}.l.{this_season's_league_id} — a key addressing a league
        # that is not ours.
        #
        # /game/nfl is kept, demoted to a cross-check that refuses on
        # disagreement. It caught nothing before because nothing compared it to
        # anything.
        game_key = self._decision_game_key(action)
        team_key = f"{game_key}.l.{self._league_id}.t.{self._team_id}"

        session = self._require_session()
        with self._open(session) as http:
            live_game_key = self._game_key(http, session)
            if live_game_key != game_key:
                raise SessionWriteError(
                    f"the decision was made for game key {game_key} but Yahoo's "
                    f"current NFL season is {live_game_key}. Refusing to write: the "
                    "decision is from a different season than the one Yahoo would "
                    "apply it to."
                )
            before = self._read_roster(http, session, team_key, action.week)

        assert_safe_to_echo(
            before, expected_slots=self._expected_slots, allow_unfilled_slots=True
        )
        target = build_target(
            before, requested, self._expected_slots, reserve=_requested_reserve(action)
        )
        return RosterWritePlan(
            team_key=team_key,
            week=action.week,
            before=tuple(before),
            target=tuple(target),
            changes=tuple(_changes(before, target)),
            body=payloads.roster_lineup(target, week=action.week),
        )

    def execute(self, action: Action) -> ExecutionResult:
        """Always returns an ExecutionResult. Never raises.

        `AdvisoryExecutor.execute` returns one on every path including notifier
        failure, and that is the interface contract callers are entitled to
        assume. It was not true here: `_require_session()` sat outside the try,
        and `action.payload` is an unvalidated dict, so a cleared session or a
        None payload raised straight out of `execute()`.

        That matters most for the veto-queue worker (the roadmap Stream B), which
        commits its `pending -> executing` claim BEFORE the HTTP call. An
        exception escaping here strands that row in `executing` — and because
        `executing` counts as open, it silently blocks every future proposal for
        that week. Lease reclamation is listed as unbuilt, so nothing recovers
        it.
        """
        try:
            return self._execute(action)
        except Exception as exc:  # noqa: BLE001 - the contract is to return, not raise
            log.error(
                "session_write.unhandled",
                week=action.week,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._alert(
                "Yahoo write failed — unexpected error",
                f"Week {action.week}: {type(exc).__name__}: {exc}\n\n"
                "This is a bug rather than a Yahoo failure. Whether anything was "
                "sent is unknown — check the roster on Yahoo by hand.",
            )
            return ExecutionResult(
                action, Outcome.FAILED, f"unhandled {type(exc).__name__}: {exc}"
            )

    def _execute(self, action: Action) -> ExecutionResult:
        if action.kind is not ActionKind.SET_LINEUP:
            detail = (
                f"{action.kind} is not supported by SessionWriteExecutor, which "
                "sets lineups only. Transactions belong to TransactionExecutor."
            )
            log.error("session_write.unsupported_kind", kind=str(action.kind))
            return ExecutionResult(action, Outcome.FAILED, detail)

        writes_allowed = self._settings.writes_allowed

        try:
            plan = self.plan(action)
        except (RosterParseError, SessionWriteError) as exc:
            # Nothing was sent. In shadow mode this is the finding the shadow
            # period exists to surface, so it is loud either way.
            log.error(
                "session_write.refused",
                week=action.week,
                writes_allowed=writes_allowed,
                error=str(exc),
            )
            self._alert(
                "Yahoo write refused",
                f"Week {action.week}: nothing was sent to Yahoo.\n\n{exc}",
            )
            outcome = Outcome.BLOCKED if not writes_allowed else Outcome.FAILED
            return ExecutionResult(action, outcome, f"refused before sending: {exc}")

        if not writes_allowed:
            # Defense in depth, first of two: no network write is even attempted.
            log.info(
                "session_write.shadow",
                week=action.week,
                team_key=plan.team_key,
                changes=[str(c) for c in plan.changes],
                body_bytes=len(plan.body),
            )
            return ExecutionResult(
                action,
                Outcome.BLOCKED,
                f"writes disabled (BOT_ENABLED={self._settings.bot_enabled} "
                f"BOT_DRY_RUN={self._settings.bot_dry_run}); "
                f"would have sent — {plan.describe()}",
            )

        if plan.is_noop:
            # Truthful, and verified by the read this plan was built from: the
            # roster on Yahoo already is the decided lineup.
            log.info("session_write.no_change", week=action.week, team_key=plan.team_key)
            return ExecutionResult(
                action, Outcome.EXECUTED, "no change needed; roster already matches"
            )

        session = self._require_session()
        # Set the instant the PUT returns, so the failure handler can tell the
        # two states apart. "The crumb fetch 401'd, nothing was sent" and "the
        # PUT returned 200 and the read-back was unparseable" are the two things
        # an operator most needs to distinguish, and they used to produce the
        # same alert ending "Not retried. Check the roster on Yahoo." — which
        # asserts the false one for a write that actually landed, and invites a
        # human to resubmit a lineup Yahoo already has.
        sent = False
        try:
            with self._open(session) as http:
                crumb = self._crumb(http, session)
                # Captured immediately BEFORE the call and only here, so the
                # recorded body is the one that went on the wire. Building it a
                # second time from a fresh read would record a body that was
                # never submitted, which is worse than recording none: it is the
                # artifact you diff against when a read-back disagrees.
                self.last_request_body = plan.body
                self._put_roster(http, session, plan, crumb)
                sent = True
                after = self._read_roster(http, session, plan.team_key, action.week)
                self.last_after_state = {p.player_key: p.position for p in after}
        except YahooWriteBlockedError as exc:
            # The transport-level gate fired after the caller-level one passed,
            # which means the kill switch moved mid-run. Nothing was sent.
            log.warning("session_write.blocked_at_transport", week=action.week, error=str(exc))
            return ExecutionResult(action, Outcome.BLOCKED, str(exc))
        except (SessionWriteError, RosterParseError) as exc:
            # AGENTS.md: a non-2xx is logged and alerted, the row is left failed,
            # and the next scheduled run reconsiders from current state. It is
            # never retried here — a PUT that timed out may already have landed.
            log.error("session_write.failed", week=action.week, sent=sent, error=str(exc))
            status = getattr(exc, "status", None)
            if (
                not sent
                and status is not None
                and 400 <= status < 500
                and action.payload.get(RESERVE_KEY)
            ):
                # Yahoo refused the body outright, and it carried IR moves -- the
                # one part of it no capture has proved. A refusal is not the
                # ambiguous timeout the no-retry rule is about, and an IR move
                # is worth a bench spot, never the lineup: send the lineup once
                # more without them.
                log.error("session_write.reserve_refused", week=action.week, status=status)
                without = dataclasses.replace(action, payload={
                    k: v for k, v in action.payload.items() if k != RESERVE_KEY
                })
                retry = self._execute(without)
                return ExecutionResult(
                    action, retry.outcome,
                    f"Yahoo refused the IR moves ({status}); lineup sent without "
                    f"them: {retry.detail}",
                )
            if sent:
                detail = f"submitted but unverified: {exc}"
                self._alert(
                    "Yahoo write submitted but NOT verified",
                    f"Week {action.week}: the roster PUT was accepted by Yahoo, then "
                    f"verification failed.\n\n{exc}\n\nIntended change — "
                    f"{plan.describe()}\n\n"
                    "DO NOT resubmit. The change may already be live. Check the "
                    "roster on Yahoo by hand.",
                )
            else:
                detail = f"nothing sent: {exc}"
                self._alert(
                    "Yahoo write failed — nothing was sent",
                    f"Week {action.week}: {exc}\n\nIntended change — "
                    f"{plan.describe()}\n\n"
                    "Nothing reached Yahoo and it was not retried. The roster is "
                    "unchanged.",
                )
            return ExecutionResult(action, Outcome.FAILED, detail)

        mismatches = _verify(plan, after)
        if mismatches:
            # A 200 is not proof. Both sides of every change are checked, because
            # confirming only that the new starter arrived would pass a write
            # that started him without benching anyone.
            detail = "accepted (200) but not reflected: " + "; ".join(mismatches)
            log.error("session_write.unverified", week=action.week, mismatches=mismatches)
            self._alert(
                "Yahoo write unverified",
                f"Week {action.week}: Yahoo accepted the roster PUT but the read-back "
                f"disagrees.\n\n{detail}\n\nCheck the roster on Yahoo by hand.",
            )
            return ExecutionResult(action, Outcome.FAILED, detail)

        log.info(
            "session_write.executed",
            week=action.week,
            team_key=plan.team_key,
            key=action.idempotency_key,
            changes=[str(c) for c in plan.changes],
        )
        return ExecutionResult(
            action, Outcome.EXECUTED, f"confirmed by read-back — {plan.describe()}"
        )

    # -- transport ----------------------------------------------------------

    # Thin delegates onto the module-level transport above. Kept as methods so
    # every call site and test in this class is unchanged by the promotion.

    def _require_session(self) -> YahooSession:
        return require_session(
            self._session_provider, league_id=self._league_id, team_id=self._team_id
        )

    def _open(self, session: YahooSession) -> httpx.Client:
        return open_client(session)

    def _call(
        self,
        http: httpx.Client,
        session: YahooSession,
        method: str,
        url: str,
        *,
        body: str | None = None,
    ) -> str:
        # Kept so the veto queue can record what Yahoo actually answered, rather
        # than the row asserting a status nobody read off the wire — and set on
        # the failure path too, which is where a status is most worth having.
        try:
            body_text, status = call(http, session, method, url, body=body)
        except SessionWriteError as exc:
            if exc.status is not None:
                self._last_status = exc.status
            raise
        self._last_status = status
        return body_text

    def _decision_game_key(self, action: Action) -> str:
        return decision_game_key(action)

    def _game_key(self, http: httpx.Client, session: YahooSession) -> str:
        return live_game_key(http, session)

    def _crumb(self, http: httpx.Client, session: YahooSession) -> str:
        return fetch_crumb(http, session)

    def _read_roster(
        self, http: httpx.Client, session: YahooSession, team_key: str, week: int
    ) -> list[RosterSlot]:
        raw = self._call(
            http,
            session,
            "GET",
            f"{RW_BASE}/team/{team_key}/roster;week={week}?format=json_f",
        )
        return extract_players(raw)

    def _put_roster(
        self, http: httpx.Client, session: YahooSession, plan: RosterWritePlan, crumb: str
    ) -> None:
        # Defense in depth, second of two. The first gate is in execute(); this
        # one sits on the call itself, so an accidental import from a notebook or
        # a test cannot reach the real league.
        if not self._settings.writes_allowed:
            raise YahooWriteBlockedError(
                f"Refusing roster PUT for {plan.team_key}: BOT_ENABLED="
                f"{self._settings.bot_enabled} BOT_DRY_RUN={self._settings.bot_dry_run}"
            )
        # Percent-encoded: a raw '+' in a crumb decodes to a space server-side and
        # would silently invalidate the write.
        url = (
            f"{RW_BASE}/team/{plan.team_key}/roster"
            f"?format=json_f&crumb={quote(crumb, safe='')}"
        )
        # One attempt. Never a retry, not even on a timeout: a PUT that Yahoo
        # already accepted and then failed to acknowledge is the canonical
        # "did it land?" case, and resending it is the second submission D3
        # exists to prevent. The next scheduled run reconsiders from a fresh read.
        self._call(http, session, "PUT", url, body=plan.body)
        self.last_response_status = self._last_status

    def _alert(self, title: str, body: str, level: Level = Level.CRITICAL) -> None:
        """Every alert from this module is a write that did not go as planned.

        Defaults to CRITICAL rather than INFO: an unverified Yahoo write is not
        an informational event, and these were all landing at the same priority
        as "nothing to change".

        The delivery result is READ, not discarded. TelegramNotifier never
        raises — it returns SendResult(delivered=False) — so catching only
        exceptions meant a dropped alert about a failed write was itself
        silent. That is the same defect that was live in `advisory.py` and the
        weekly job, in the one place where the thing being reported is a write
        to the user's actual team.
        """
        if self._notifier is None:
            return
        try:
            result = self._notifier.send(title, body, level)
        except TypeError:
            # A notifier fake that takes only (title, body).
            result = self._notifier.send(title, body)
        except Exception as exc:  # noqa: BLE001 - a failed alert must not mask the failure
            log.error("session_write.alert_failed", error=redact_token(str(exc)))
            return
        if not getattr(result, "delivered", True):
            log.error(
                "session_write.alert_not_delivered",
                title=title,
                detail=redact_token(getattr(result, "detail", "")),
            )


def _verify(plan: RosterWritePlan, after: Sequence[RosterSlot]) -> list[str]:
    """Every player, at the slot we asked for. Both sides of every swap.

    Checked across the whole roster rather than only the changed players, because
    the failure this transport can produce is a player we did not mention being
    benched — which by definition is not one of the changes we made.
    """
    actual = {p.player_key: p.position for p in after}
    problems: list[str] = []
    for assignment in plan.target:
        got = actual.get(assignment.player_key)
        if got is None:
            problems.append(f"{assignment.player_key} missing from the read-back")
        elif got != assignment.position:
            problems.append(
                f"{assignment.player_key} is {got}, expected {assignment.position}"
            )
    extra = sorted(set(actual) - {a.player_key for a in plan.target})
    if extra:
        problems.append(f"read-back has players we did not submit: {extra}")
    return problems
