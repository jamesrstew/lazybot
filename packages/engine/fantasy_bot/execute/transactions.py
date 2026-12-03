"""Adds, drops and waiver claims, over the same cookie transport as the lineup.

The sibling of `session_write.py`, and deliberately a separate class behind a
separate flag. `SessionWriteExecutor` replaces a week's lineup, which the next
scheduled run re-derives from current state if it goes wrong. This one removes a
player from the roster, and the moment Yahoo accepts that he is in the pool for
nine other managers. There is no re-derivation from that.

**Both modes are proved against the real league**, and the transcripts are the
evidence rather than this docstring:

    POST   pub-api-rw/fantasy/v2/league/{league_key}/transactions   -> 201
    GET    .../transactions;team_key={team_key};type=waiver         -> pending claims
    DELETE pub-api-rw/fantasy/v2/transaction/{claim_key}            -> 204

See AGENTS.md ("How lazybot talks to Yahoo") (2026-09-16, immediate add/drop) and
AGENTS.md ("How lazybot talks to Yahoo") (2026-09-18, pending claim, retracted).

Three things those runs settled that constrain everything below:

**The same body serves both modes.** No `<type>waiver</type>`, no `faab_bid` —
this league has no budget. The byte-identical body produced an immediate add on
the 16th and a pending claim on the 18th. Yahoo decides which from the player's
status, not from anything we send. So this executor does not predict the mode
either: it submits, then reads back, and reports what actually happened.

**A claim cannot be confirmed by the roster.** The player is correctly absent
until the weekly run. Confirming a claim against the roster reports failure every
time, and the ONLY query that returns a pending claim is the collection scoped to
both team_key and type=waiver — `;type=waiver` alone answers 400.

**`executed` for a claim can only mean queued.** Never "we have the player";
the acquisition resolves at the weekly run, measured 1:13:58 AM PT Wednesday.
Every string this module produces for a claim says so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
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
from fantasy_bot.execute.session_write import (
    RW_BASE,
    RosterParseError,
    RosterSlot,
    SessionWriteError,
    call,
    decision_game_key,
    extract_players,
    fetch_crumb,
    live_game_key,
    open_client,
    require_session,
)
from fantasy_bot.notify.telegram import Level
from fantasy_bot.yahoo import payloads
from fantasy_bot.yahoo.session import YahooSession

log = structlog.get_logger(__name__)

TRANSACTION_KINDS = frozenset({ActionKind.ADD_DROP, ActionKind.WAIVER_CLAIM})

# What Yahoo was observed to do, as opposed to what the decision predicted.
# The detail prefix of a refusal made by a safety guard (`TransactionRefusedError`)
# rather than a transport failure. The veto worker keys on it: a guard refusal
# must never be followed by "make this move by hand".
GUARD_REFUSAL_PREFIX = "refused by a safety guard, nothing sent: "
# Every result detail whose failure `_execute` has already alerted on, so the
# worker does not send the user a second, contradicting message about it.
TRANSACTION_ALERTED_PREFIXES = (
    GUARD_REFUSAL_PREFIX,
    "refused before sending: ",
    "nothing sent: ",
    "no answer from Yahoo, delivery UNKNOWN: ",
    "submitted but unverified: ",
)

MODE_APPLIED = "applied"
MODE_QUEUED = "queued"


class TransactionBlockedError(RuntimeError):
    """The kill switch, checked again at the wire. Nothing was sent."""


class TransactionRefusedError(RuntimeError):
    """A safety guard refused the move before anything was sent.

    Separate from `SessionWriteError` on purpose: that one means the transport
    failed, this one means the transport was never asked because the move itself
    is one this bot may not make.
    """


@dataclass(frozen=True, slots=True)
class TransactionPlan:
    """What is about to be sent, and what it is expected to do."""

    league_key: str
    team_key: str
    add_player_key: str
    drop_player_key: str
    add_name: str
    drop_name: str
    body: str
    # The `<players>` form of a single-leg body, sent once if Yahoo answers the
    # documented form with a 4xx. Empty for add/drop, whose shape is proved.
    fallback_body: str = ""

    def describe(self) -> str:
        if self.add_player_key and self.drop_player_key:
            return f"add {self.add_name}, drop {self.drop_name}"
        if self.add_player_key:
            return f"add {self.add_name}"
        return f"drop {self.drop_name}"


def _player_key(game_key: str, yahoo_id: str) -> str:
    """`{game_key}.p.{yahoo_id}`.

    The bare numeric id is what the HTML scraper yields and what the decision
    payload carries; this is the only place in the engine that composes the full
    key for a write, and the game key comes from the decision rather than from a
    constant so a decision made in one season cannot address another.
    """
    return f"{game_key}.p.{yahoo_id}"


def _refuse_needless_room(roster: list[RosterSlot], activated_key: str) -> None:
    """Refuse a drop made for an activated IR player unless Yahoo agrees.

    The proposal was built from the HTML page's designation, and a markup
    change that blanks it reads as "healthy". Yahoo's own roster says
    whether he still sits in an IR slot and whether IR is still a slot he
    may hold; only when he does and it is not is a roster spot needed.
    """
    slot = next((p for p in roster if p.player_key == activated_key), None)
    if slot is None or slot.position not in ("IR", "IL"):
        raise TransactionRefusedError(
            f"this drop was to make room for {activated_key} coming off IR, and "
            "Yahoo no longer shows him in an IR slot. No room is needed."
        )
    if slot.eligible & {"IR", "IL"}:
        raise TransactionRefusedError(
            f"this drop was to make room for {slot.name} coming off IR, and Yahoo "
            "still lists him as IR-eligible. No room is needed yet."
        )
    # And only into a full roster. A second room drop -- two runs that keyed
    # it to different weeks -- would otherwise also pass while he waits in
    # the slot for the follow-up to move him.
    active = sum(1 for p in roster if p.position not in ("IR", "IL"))
    if active < ACTIVE_ROSTER_LIMIT:
        raise TransactionRefusedError(
            f"this drop was to make room for {slot.name} coming off IR, and the "
            f"roster already has an open spot ({active} active). No room is needed."
        )


def _normalize_protected(entries) -> frozenset[str]:
    """Bare Yahoo ids, from either spelling and with padding removed.

    The same normalization `jobs/waivers.protected_ids` applies. Kept in
    sync by being the function that one calls, so the two layers cannot
    disagree about who is protected.
    """
    return frozenset(
        str(e).strip().rsplit(".p.", 1)[-1].strip()
        for e in entries
        if str(e).strip()
    )


def _flex(slot: str) -> bool:
    """A multi-position slot like W/R/T — covered by the positions it accepts."""
    return "/" in slot


ACTIVE_ROSTER_LIMIT = 14


def assert_safe_to_drop(
    roster: list[RosterSlot],
    *,
    drop_key: str,
    add_key: str,
    add_positions: frozenset[str],
    protected: list[str],
    required_slots: list[str],
) -> None:
    """Refuse a move this bot may not make.

    The transactions analogue of `assert_safe_to_echo`, and load-bearing for the
    same reason: a drop is irreversible on acceptance, so every check that can be
    made before sending has to be made before sending. Raises rather than
    returning a flag, because a caller that forgets to look at a flag is exactly
    how a guard becomes decoration.

    **Where it runs, stated precisely.** This is called by `plan()`, not by
    `_post`. It used to describe itself as "the last thing before the wire",
    which is not true: `_post` gates on `transaction_writes_allowed` and nothing
    else, so a caller holding a hand-built `TransactionPlan` reaches the POST
    with no drop validation at all. Nothing in the engine does that — `_execute`
    is the only production path and it always goes through `plan()` — but the
    claim was wrong, and a guard described as covering more than it does is how
    the gap gets designed around later.

    Each refusal names the specific player, because the alert the user reads at 3am
    has to be actionable without opening a dashboard.
    """
    by_key = {p.player_key: p for p in roster}

    if add_key in by_key:
        raise TransactionRefusedError(
            f"{by_key[add_key].name} is already on this roster. Adding a rostered "
            "player is not a move; the decision was built against a stale read."
        )

    if not drop_key:
        # An add with no drop needs room, and a full roster makes Yahoo refuse
        # it in a way this code cannot interpret. 14 active is this league's
        # 9 starters and 5 bench; IR slots do not count against it.
        active = [p for p in roster if p.position not in ("IR", "IL")]
        if len(active) >= ACTIVE_ROSTER_LIMIT:
            raise TransactionRefusedError(
                f"this add drops nobody, but the roster has {len(active)} active "
                f"players and no open spot. It changed after the decision was "
                "made; nothing was sent."
            )
        return

    dropped = by_key.get(drop_key)
    if dropped is None:
        # The roster changed under the decision. Submitting anyway would drop
        # nobody and add a player into a roster that may have no room, which
        # Yahoo would refuse in a way this code cannot interpret.
        raise TransactionRefusedError(
            f"the player this move would drop ({drop_key}) is not on the roster. "
            "It changed after the decision was made; nothing was sent."
        )

    if dropped.yahoo_id in protected or drop_key in protected:
        raise TransactionRefusedError(
            f"{dropped.name} is on the protected list (PROTECTED_PLAYERS) and the "
            "bot may never drop him unattended."
        )

    if dropped.undroppable:
        raise TransactionRefusedError(
            f"{dropped.name} is on Yahoo's can't-cut list, so Yahoo would refuse "
            "this drop."
        )

    # Would this drop empty a position the league requires a starter at? Only a
    # drop that CAUSES the gap is refused -- a position already at zero is a
    # roster the manager built, not something this move did.
    #
    # **The incoming player counts.** An add/drop is atomic on Yahoo in both
    # modes -- one request, one transaction -- so the roster this move produces
    # contains him. Evaluating the drop in isolation refused every same-position
    # swap at a single-slot position: streaming a defense, swapping a kicker,
    # replacing a quarterback. Defense and kicker streaming is a first-class
    # output of the waiver job (`STREAMING_POSITIONS`), and no roster carries two
    # defenses, so the most common move this engine can produce was guaranteed to
    # be refused at the wire -- after the user had been told it was going to happen.
    # A roster read that carried no eligibility at all would make every
    # `before` zero, every comparison vacuous, and this entire check pass
    # silently — the exact "guard that disables itself on missing input" shape
    # the constructor already refuses for `required_slots`. `_read_roster` uses
    # `/roster` with no `;week=`, a URL shape no capture in this repo covers, so
    # the assumption that it carries `eligible_positions` is untested.
    if not any(p.eligible for p in roster):
        raise TransactionRefusedError(
            f"the roster read carried no eligible positions for any of its "
            f"{len(roster)} players, so no drop can be shown safe. Refusing "
            "rather than evaluating a check that would pass everything."
        )

    after_move = [p for p in roster if p.player_key != drop_key]
    for slot in {s for s in required_slots if not _flex(s)}:
        before = sum(1 for p in roster if slot in p.eligible)
        after = sum(1 for p in after_move if slot in p.eligible)
        if slot in add_positions:
            after += 1
        if before > 0 and after == 0:
            raise TransactionRefusedError(
                f"dropping {dropped.name} would leave nobody eligible at {slot}, "
                f"and the incoming player does not cover it. This team has "
                "already lost a backup quarterback to exactly this move; the "
                "drop was refused and nothing was sent."
            )


def undroppable_ids(settings: Settings, session: YahooSession) -> frozenset[str]:
    """This team's players on Yahoo's can't-cut list, as of now. Never raises.

    Lets a scan choose a different drop instead of proposing one Yahoo refuses.
    Empty on a failed read: `assert_safe_to_drop` checks again before sending,
    and a read failure must not cost the scan.
    """
    try:
        with open_client(session) as http:
            game_key = live_game_key(http, session)
            team_key = f"{game_key}.l.{settings.yahoo_league_id}.t.{settings.yahoo_team_id}"
            raw, _ = call(http, session, "GET", f"{RW_BASE}/team/{team_key}/roster?format=json_f")
        return frozenset(p.yahoo_id for p in extract_players(raw) if p.undroppable)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.warning("transaction.undroppable_read_failed", error=str(exc))
        return frozenset()


def _yahoo_reason(exc: Exception) -> str:
    """Yahoo's own sentence from a rejection, without the URL and JSON around it."""
    found = re.search(r'"description"\s*:\s*"([^"]+)"', str(exc))
    return found.group(1) if found else str(exc)


def find_transaction_for(raw: str, player_key: str) -> tuple[str, str]:
    """The transaction naming this player, and its status, from a collection.

    Ported from the probe, with its bare `except` deliberately NOT kept. There,
    an unparseable body returns ("", "") and the operator reads the transcript.
    Here, ("", "") means "no claim was found", which is indistinguishable from a
    claim that was created and whose confirmation could not be read — and the
    difference is whether the user is told to submit it again.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SessionWriteError(
            f"the transactions collection was not JSON ({exc}); the claim's "
            "status is UNKNOWN rather than absent."
        ) from exc
    try:
        entries = payload["fantasy_content"]["league"]["transactions"]
    except (KeyError, TypeError) as exc:
        raise SessionWriteError(
            f"could not find transactions in the collection response: {exc}. The "
            "claim's status is UNKNOWN rather than absent."
        ) from exc

    for entry in entries or []:
        transaction = entry.get("transaction", entry)
        legs = transaction.get("players") or []
        for leg in legs if isinstance(legs, list) else [legs]:
            player = leg.get("player", leg)
            if player.get("player_key") == player_key:
                return (
                    str(transaction.get("transaction_key", "")),
                    str(transaction.get("status", "")),
                )
    return "", ""


# `{league_key}.w.c.{team_id}_{add_id}_{drop_id}`, verified against the real
# league on 2026-09-18 (AGENTS.md ("How lazybot talks to Yahoo"), "Four things").
_CLAIM_KEY = re.compile(r"^(?P<game>\d+)\.l\.\d+\.w\.c\.\d+_(?P<add>\d+)_(?P<drop>\d+)$")
# The same key for a claim that drops nobody. Not yet seen live: inferred from
# the verified form above with the drop id absent.
_ADD_ONLY_CLAIM_KEY = re.compile(r"^\d+\.l\.\d+\.w\.c\.\d+_\d+$")


# Statuses that mean a claim is over and holds its drop no longer. An allowlist
# of RESOLVED states, so a status never seen before -- "Pending", "queued" --
# counts as still holding the drop, which is the safe direction for a guard in
# front of an irreversible write.
_RESOLVED_CLAIM_STATUSES = frozenset(
    {"successful", "failed", "cancelled", "canceled", "completed", "rejected"}
)

# Enough of the body to see its shape in a log or an alert, never the whole of
# a response that also carries league metadata.
_SHAPE_SAMPLE = 500


def pending_claim_drops(raw: str) -> dict[str, str]:
    """Every player a pending claim of this team would drop: player_key -> claim key.

    Read from the team-scoped `type=waiver` collection, the only place pending
    claims appear. Two sources per claim, because the recorded capture of this
    response is truncated before its player legs: the claim KEY, whose format
    is verified and carries the drop id, and the legs, when present.

    Raises `SessionWriteError` -- UNKNOWN, never "none" -- on anything that is
    not a league with a list of transactions or a recognizably empty one, and
    every such error carries a sample of the body. The empty form of this
    collection has never been captured, so the first time it differs from what
    is accepted here the refusal itself has to say what Yahoo actually sent.
    """

    def unknown(why: str) -> SessionWriteError:
        return SessionWriteError(
            f"the pending-claims collection {why}; whether this drop is already "
            f"promised to a claim is UNKNOWN. Body began: {raw[:_SHAPE_SAMPLE]!r}"
        )

    try:
        league = json.loads(raw)["fantasy_content"]["league"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise unknown(f"did not parse as a league ({exc})") from exc
    if not isinstance(league, dict):
        raise unknown(f"had a {type(league).__name__} where a league belongs")

    if "transactions" not in league:
        # Accepted, because a league with no transactions subresource is the
        # likeliest empty rendering -- but logged, because it is also what a
        # response that ignored `;team_key=...;type=waiver` would look like.
        log.warning("transaction.pending_claims_key_absent", sample=raw[:_SHAPE_SAMPLE])
        return {}
    entries = league["transactions"]
    if entries is None or entries == []:
        return {}
    if not isinstance(entries, list):
        # `{"count": 0}` is how json_f renders some empty collections.
        if isinstance(entries, dict) and entries.get("count") in (0, "0"):
            return {}
        raise unknown(f"had an unrecognized {type(entries).__name__} of transactions")

    drops: dict[str, str] = {}
    try:
        for entry in entries:
            transaction = entry.get("transaction", entry)
            key = str(transaction.get("transaction_key", ""))
            status = str(transaction.get("status") or "").strip().lower()
            if status in _RESOLVED_CLAIM_STATUSES:
                continue
            named: set[str] = set()
            match = _CLAIM_KEY.match(key)
            if match:
                named.add(f"{match['game']}.p.{match['drop']}")
            legs = transaction.get("players") or []
            types: set[str] = set()
            for leg in legs if isinstance(legs, list) else [legs]:
                player = leg.get("player", leg)
                data = player.get("transaction_data") or {}
                data = data[0] if isinstance(data, list) and data else data
                types.add(str(data.get("type") or ""))
                if data.get("type") == "drop" and player.get("player_key"):
                    named.add(str(player["player_key"]))
            if not named and (types == {"add"} or _ADD_ONLY_CLAIM_KEY.match(key)):
                # A claim into an open roster spot: it drops nobody, so it
                # promises no drop. Read positively -- an add leg alone, or the
                # key with no drop id -- never inferred from a missing leg.
                continue
            if not named:
                # Pending, and neither the key nor the legs name a drop. That is
                # unreadable, not harmless -- refuse rather than wave it through.
                raise unknown(f"had a pending claim with no readable drop ({key!r})")
            drops.update(dict.fromkeys(named, key))
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise unknown(f"had a transaction in an unrecognized shape ({exc})") from exc
    return drops


class TransactionExecutor(Executor):
    """Submits adds, drops and waiver claims. Autonomous, and says so."""

    def __init__(
        self,
        settings: Settings,
        session_provider: Callable[[], YahooSession | None],
        *,
        required_slots: list[str],
        notifier: object | None = None,
    ) -> None:
        if not required_slots:
            # Same refusal as the roster transport's `expected_slots`, for the
            # same reason: without the league's starting slots the "would this
            # empty a position" guard silently checks nothing, and a guard that
            # disables itself on missing input is worse than no guard.
            raise ValueError(
                "required_slots must be the league's starting slots; the drop "
                "guard cannot be evaluated without them"
            )
        self._settings = settings
        self._session_provider = session_provider
        self._required_slots = list(required_slots)
        self._league_id = settings.yahoo_league_id
        self._team_id = settings.yahoo_team_id
        self._notifier = notifier

        # The audit contract the veto worker reads off any executor by getattr.
        self.last_request_body = ""
        self.last_response_status: int | None = None
        self.last_after_state: dict[str, str] | None = None
        # What `_confirm` OBSERVED Yahoo do, which is not always what the
        # decision predicted. The same body produces an immediate add or a
        # pending claim depending on the player's status at Yahoo's end, and
        # that status can flip between the Tuesday scan and the write twelve
        # hours later. Published so the alert can describe what happened
        # rather than what was decided. None means nothing was observed.
        self.last_observed_mode: str | None = None

    @property
    def name(self) -> str:
        return "transaction_write"

    @property
    def is_autonomous(self) -> bool:
        return True

    # -- planning -----------------------------------------------------------

    def plan(self, action: Action, http: httpx.Client, session: YahooSession) -> TransactionPlan:
        """Build the body, after every check that can be made without sending.

        Takes an open client because the guards need a live roster read and the
        caller already has one: opening a second would mean a second cookie
        replay for no benefit.
        """
        if action.kind not in TRANSACTION_KINDS:
            raise TransactionRefusedError(
                f"{action.kind} is not a transaction. This executor handles adds, "
                "drops and waiver claims; lineups belong to SessionWriteExecutor."
            )

        payload = action.payload or {}
        add_id = str(payload.get("add_id") or "").strip()
        drop_id = str(payload.get("drop_id") or "").strip()
        if not add_id and not drop_id:
            raise TransactionRefusedError(
                f"the decision payload carries neither add_id nor drop_id: "
                f"{sorted(payload)}. Nothing was sent."
            )

        # The game key comes from the decision's own idempotency key, never from
        # a constant and never from the live call alone -- then the live one is
        # used to cross-check. A decision carried across a season boundary
        # addresses a league that is not this one.
        game_key = decision_game_key(action)
        live = live_game_key(http, session)
        if live != game_key:
            raise TransactionRefusedError(
                f"this decision was made against game key {game_key} and Yahoo is "
                f"now serving {live} — a different season. Nothing was sent."
            )

        league_key = f"{game_key}.l.{self._league_id}"
        team_key = f"{league_key}.t.{self._team_id}"
        add_key = _player_key(game_key, add_id) if add_id else ""
        drop_key = _player_key(game_key, drop_id) if drop_id else ""

        # Required, not defaulted. Without the incoming player's position the
        # "would this empty a position" check cannot credit him, and a guard
        # that silently evaluates the wrong roster is worse than no guard.
        add_position = str(payload.get("position") or "").strip().upper()
        if add_key and not add_position:
            raise TransactionRefusedError(
                f"the decision payload carries no position for the player being "
                f"added: {sorted(payload)}. The drop guard cannot be evaluated "
                "without it. Nothing was sent."
            )

        roster = self._read_roster(http, session, team_key)
        assert_safe_to_drop(
            roster,
            drop_key=drop_key,
            add_key=add_key,
            add_positions=frozenset({add_position}) if add_key else frozenset(),
            # Normalized the same way the waiver job normalizes it. Testing
            # raw membership meant a whitespace-padded or full-player-key
            # entry was protected at the decision layer and unprotected at
            # the wire -- the one layer that is irreversible.
            protected=sorted(_normalize_protected(self._settings.protected_players)),
            required_slots=self._required_slots,
        )
        if drop_key:
            self._refuse_promised_drop(http, session, league_key, team_key, drop_key)
        activated = str(payload.get("activated_id") or "").strip()
        if activated:
            _refuse_needless_room(roster, _player_key(game_key, activated))

        by_key = {p.player_key: p for p in roster}
        return TransactionPlan(
            league_key=league_key,
            team_key=team_key,
            add_player_key=add_key,
            drop_player_key=drop_key,
            add_name=str(payload.get("add_name") or add_id),
            drop_name=(
                by_key[drop_key].name
                if drop_key in by_key
                else str(payload.get("drop_name") or drop_id)
            ),
            body=payloads.add_drop(
                team_key=team_key,
                add_player_key=add_key or None,
                drop_player_key=drop_key or None,
            ),
            fallback_body=payloads.add_drop(
                team_key=team_key,
                add_player_key=add_key or None,
                drop_player_key=drop_key or None,
                wrapped=True,
            ) if not (add_key and drop_key) else "",
        )

    def _refuse_promised_drop(
        self,
        http: httpx.Client,
        session: YahooSession,
        league_key: str,
        team_key: str,
        drop_key: str,
    ) -> None:
        """Refuse a drop a pending claim already names.

        The waiver scan runs Tuesday and Wednesday, and the user makes claims by
        hand. A free-agent add that cuts the player a queued claim is set to
        drop leaves that claim with nobody to drop, so Yahoo fails it at the
        run -- the move the user (or Tuesday) chose is lost to one made later, and
        the roster never shows why. The roster read cannot see this: a claim
        is invisible there until Yahoo processes it.
        """
        raw, _ = call(
            http,
            session,
            "GET",
            f"{RW_BASE}/league/{league_key}/transactions"
            f";team_key={team_key};type=waiver?format=json_f",
        )
        # Every read, at INFO. The empty form of this collection has never been
        # captured; the first ordinary Tuesday or Wednesday captures it here.
        log.info("transaction.pending_claims_read", sample=raw[:_SHAPE_SAMPLE])
        claim = pending_claim_drops(raw).get(drop_key)
        if claim:
            raise TransactionRefusedError(
                f"the player this move would drop ({drop_key}) is already the drop "
                f"in a pending waiver claim ({claim}). Making this move would void "
                "that claim at Yahoo's next run. Nothing was sent."
            )

    # -- execution ----------------------------------------------------------

    def execute(self, action: Action) -> ExecutionResult:
        """Total: never raises. The worker has already committed `executing`.

        An exception escaping here strands that row with the lease held and no
        record of what happened, which is the one state the queue cannot reason
        about.
        """
        try:
            return self._execute(action)
        except Exception as exc:  # noqa: BLE001 - see docstring
            log.error(
                "transaction.unhandled",
                kind=str(action.kind),
                error=f"{type(exc).__name__}: {exc}",
                exc_info=True,
            )
            self._alert(
                f"Transaction failed — week {action.week}",
                f"{action.summary}\n\nUnhandled error: {type(exc).__name__}: {exc}\n\n"
                "Nothing is known to have reached Yahoo. Check the Yahoo app "
                "before making this move by hand.",
            )
            return ExecutionResult(
                action, Outcome.FAILED, f"unhandled {type(exc).__name__}: {exc}"
            )

    def _execute(self, action: Action) -> ExecutionResult:
        if action.kind not in TRANSACTION_KINDS:
            detail = (
                f"{action.kind} is not supported by TransactionExecutor, which "
                "handles adds, drops and waiver claims only."
            )
            log.error("transaction.unsupported_kind", kind=str(action.kind))
            return ExecutionResult(action, Outcome.FAILED, detail)

        allowed = self._settings.transaction_writes_allowed

        # Inside the refusal path, not outside it. A missing cookie is an
        # ordinary, expected state with a one-tap fix — and escaping to the
        # blanket handler in `execute` reported it as an unhandled error with a
        # CRITICAL saying "Nothing is known to have reached Yahoo", which is
        # both alarming and false, in advisory mode where nothing was ever going
        # to be sent. `session_write.py` documents fixing exactly this.
        try:
            session = require_session(
                self._session_provider,
                league_id=self._league_id,
                team_id=self._team_id,
            )
        except SessionWriteError as exc:
            log.error("transaction.no_session", error=str(exc))
            self._alert(
                f"Move not submitted — week {action.week}",
                f"{action.summary}\n\nReason: {exc}\n\nNothing was sent.",
            )
            return ExecutionResult(
                action,
                Outcome.BLOCKED if not allowed else Outcome.FAILED,
                f"refused before sending: {exc}",
            )

        with open_client(session) as http:
            try:
                plan = self.plan(action, http, session)
            except TransactionRefusedError as exc:
                # A GUARD said no, which is a different message from a transport
                # that could not. The veto worker's degraded path ends every
                # failure with "make this move by hand", and for a guard that is
                # the one instruction that must not be given: following it drops
                # a protected player, empties a position, or voids a pending
                # claim. So this is the only alert, and it says so; the worker
                # recognizes the prefix and stays quiet.
                log.error("transaction.refused_by_guard", kind=str(action.kind), error=str(exc))
                self._alert(
                    f"Move refused — week {action.week}",
                    f"The bot decided this and REFUSED to submit it:\n\n"
                    f"{action.summary}\n\nReason: {exc}\n\nNothing was sent. "
                    "Do NOT make this move by hand unless you have checked the "
                    "reason above and still want it.",
                )
                return ExecutionResult(
                    action,
                    Outcome.BLOCKED if not allowed else Outcome.FAILED,
                    f"{GUARD_REFUSAL_PREFIX}{exc}",
                )
            except (SessionWriteError, RosterParseError) as exc:
                log.error("transaction.refused", kind=str(action.kind), error=str(exc))
                self._alert(
                    f"Move refused — week {action.week}",
                    f"The bot decided this and REFUSED to submit it:\n\n"
                    f"{action.summary}\n\nReason: {exc}\n\nNothing was sent.",
                )
                return ExecutionResult(
                    action,
                    Outcome.BLOCKED if not allowed else Outcome.FAILED,
                    f"refused before sending: {exc}",
                )

            # Gate 1 of 2. The plan is built either way, because knowing what
            # WOULD have been sent is the whole value of advisory mode.
            if not allowed:
                log.info(
                    "transaction.shadow",
                    kind=str(action.kind),
                    plan=plan.describe(),
                )
                return ExecutionResult(
                    action,
                    Outcome.BLOCKED,
                    f"transaction writes disabled (BOT_ENABLED="
                    f"{self._settings.bot_enabled} BOT_DRY_RUN="
                    f"{self._settings.bot_dry_run} BOT_TRANSACTIONS_ALLOWED="
                    f"{self._settings.bot_transactions_allowed}); would have sent — "
                    f"{plan.describe()}",
                )

            sent = False
            posting = False
            try:
                crumb = fetch_crumb(http, session)
                posting = True
                # Captured immediately before the call, so what is recorded is
                # what went on the wire rather than something rebuilt after.
                self.last_request_body = plan.body
                self._post(http, session, plan, crumb)
                sent = True
                return self._confirm(action, plan, http, session)
            except TransactionBlockedError as exc:
                log.warning("transaction.blocked_at_wire", error=str(exc))
                return ExecutionResult(action, Outcome.BLOCKED, str(exc))
            except (SessionWriteError, RosterParseError) as exc:
                # Only while nothing has been submitted. Once `sent` is true,
                # `last_response_status` holds the POST's status — the 201 that
                # says Yahoo accepted the transaction — and that is precisely
                # the evidence the audit row needs on the "submitted but
                # unverified" path. Overwriting it with the confirmation read's
                # 503 recorded the failure of the read as the failure of the
                # write, on the one path where the two must not be confused.
                # And only the POST's status: a 400 from the crumb read says nothing
                # about the move, and the worker holds a move Yahoo answered with 400.
                if (
                    posting
                    and not sent
                    and isinstance(exc, SessionWriteError)
                    and exc.status is not None
                ):
                    self.last_response_status = exc.status
                if sent:
                    # The distinction that matters at 3am. A resubmission here
                    # could mean two drops, and one of them irreversible.
                    self._alert(
                        f"SUBMITTED BUT UNVERIFIED — week {action.week}",
                        f"{plan.describe()} was accepted by Yahoo and the "
                        f"confirmation could NOT be read:\n\n{exc}\n\n"
                        "DO NOT resubmit. Open the Yahoo app and check the "
                        "roster and your pending claims before doing anything.",
                        Level.CRITICAL,
                    )
                    return ExecutionResult(
                        action, Outcome.FAILED, f"submitted but unverified: {exc}"
                    )
                # `sent` is False, which means the POST did not RETURN — not
                # that it never left. A timeout mid-POST is indistinguishable
                # here from a connection that was refused, and Yahoo may have
                # processed it. `exc.status is None` is what tells them apart:
                # a status means Yahoo answered and rejected, no status means
                # nobody knows. Asserting "Nothing reached Yahoo" for the second
                # case invites exactly the resubmission that produces two drops.
                answered = isinstance(exc, SessionWriteError) and exc.status is not None
                if answered and not posting:
                    body = (
                        f"{action.summary}\n\nThe move was not sent: Yahoo's write token "
                        f"could not be read ({exc}).\n\nNothing was applied. The next "
                        "scan will reconsider it."
                    )
                elif answered:
                    body = (
                        f"{action.summary}\n\nYahoo refused it: {_yahoo_reason(exc)}\n\n"
                        "Nothing was applied. If Yahoo's reason is about the move "
                        "itself, making it by hand will not work either."
                    )
                else:
                    body = (
                        f"{action.summary}\n\nThe request did not complete and "
                        f"Yahoo never answered: {exc}\n\nWHETHER IT REACHED YAHOO "
                        "IS UNKNOWN. Check the roster and your pending claims "
                        "before making this move by hand."
                    )
                self._alert(
                    f"Could not submit — week {action.week}",
                    body,
                    Level.CRITICAL,
                )
                return ExecutionResult(
                    action,
                    Outcome.FAILED,
                    f"nothing sent: {exc}"
                    if answered
                    else f"no answer from Yahoo, delivery UNKNOWN: {exc}",
                )

    def _post(
        self,
        http: httpx.Client,
        session: YahooSession,
        plan: TransactionPlan,
        crumb: str,
    ) -> None:
        # Gate 2 of 2, at the wire itself, so an import from a notebook or a
        # stray test cannot reach the real league by bypassing the caller.
        if not self._settings.transaction_writes_allowed:
            raise TransactionBlockedError(
                f"Refusing transaction POST for {plan.team_key}: BOT_ENABLED="
                f"{self._settings.bot_enabled} BOT_DRY_RUN="
                f"{self._settings.bot_dry_run} BOT_TRANSACTIONS_ALLOWED="
                f"{self._settings.bot_transactions_allowed}"
            )
        # The crumb is percent-encoded: a raw '+' decodes to a space server-side
        # and would silently invalidate the write.
        url = (
            f"{RW_BASE}/league/{plan.league_key}/transactions"
            f"?format=json_f&crumb={quote(crumb, safe='')}"
        )
        try:
            _, status = call(http, session, "POST", url, body=plan.body)
        except SessionWriteError as exc:
            # A single leg's documented shape is unproved here (see
            # `payloads.add_drop`). An ANSWERED 4xx applied nothing, so sending
            # the other shape once cannot double a move; anything else -- no
            # answer, a 5xx -- is not retried, because then nobody knows.
            if not plan.fallback_body or exc.status is None or not 400 <= exc.status < 500:
                raise
            log.warning("transaction.single_leg_fallback", status=exc.status, error=str(exc))
            self.last_request_body = plan.fallback_body
            _, status = call(http, session, "POST", url, body=plan.fallback_body)
        self.last_response_status = status

    def _confirm(
        self,
        action: Action,
        plan: TransactionPlan,
        http: httpx.Client,
        session: YahooSession,
    ) -> ExecutionResult:
        """Read back what Yahoo actually did, rather than what we predicted.

        A 201 says the REQUEST was accepted, never that the roster changed, and
        the same body produces an immediate add or a pending claim depending on
        the player's status at Yahoo's end. So the mode is observed here, not
        assumed from `action.kind`: the roster is read first, and only a player
        who is NOT on it is looked for in the pending-claim collection.
        """
        roster = self._read_roster(http, session, plan.team_key)
        keys = {p.player_key for p in roster}

        if not plan.add_player_key:
            # A drop alone is immediate; there is no claim to look for.
            if plan.drop_player_key not in keys:
                self.last_after_state = {plan.drop_player_key: "dropped"}
                self.last_observed_mode = MODE_APPLIED
                return ExecutionResult(
                    action,
                    Outcome.EXECUTED,
                    f"applied immediately and confirmed by roster read-back — "
                    f"{plan.describe()}",
                )
            self._alert(
                f"Drop not reflected — week {action.week}",
                f"Yahoo accepted the request to drop {plan.drop_name} and he is "
                "STILL on the roster. Open the Yahoo app and check before "
                "resubmitting.",
                Level.CRITICAL,
            )
            return ExecutionResult(
                action, Outcome.FAILED,
                f"accepted but {plan.drop_name} is still on the roster",
            )

        if plan.add_player_key in keys:
            dropped_ok = not plan.drop_player_key or plan.drop_player_key not in keys
            self.last_after_state = {plan.add_player_key: "rostered"}
            self.last_observed_mode = MODE_APPLIED
            if not dropped_ok:
                self._alert(
                    f"Half-applied move — week {action.week}",
                    f"{plan.add_name} was added but {plan.drop_name} is STILL on "
                    "the roster. The roster is over-full or the drop was refused; "
                    "open Yahoo and fix it by hand.",
                    Level.CRITICAL,
                )
                return ExecutionResult(
                    action,
                    Outcome.FAILED,
                    f"added {plan.add_name} but {plan.drop_name} was not dropped",
                )
            return ExecutionResult(
                action,
                Outcome.EXECUTED,
                f"applied immediately and confirmed by roster read-back — "
                f"{plan.describe()}",
            )

        # Not on the roster. Either this was a claim (correct, and the roster
        # will never show it until the weekly run) or the write did not take.
        # The team-scoped waiver collection is the only query that can tell
        # those apart; `;type=waiver` without the team_key answers 400.
        raw, _ = call(
            http,
            session,
            "GET",
            f"{RW_BASE}/league/{plan.league_key}/transactions"
            f";team_key={plan.team_key};type=waiver?format=json_f",
        )
        claim_key, status = find_transaction_for(raw, plan.add_player_key)
        if claim_key:
            self.last_after_state = {claim_key: status or "pending"}
            self.last_observed_mode = MODE_QUEUED
            return ExecutionResult(
                action,
                Outcome.EXECUTED,
                f"claim QUEUED (status={status or 'pending'}, key={claim_key}) — "
                f"{plan.describe()}. Yahoo processes claims around 1:00 AM PT "
                "Wednesday; the player is NOT on the roster until then, and this "
                "can still be retracted in the Yahoo app before it runs.",
            )

        self._alert(
            f"Move not reflected — week {action.week}",
            f"Yahoo accepted the request for {plan.describe()} and it appears "
            "NEITHER on the roster NOR in your pending claims. Open the Yahoo app "
            "and check before resubmitting.",
            Level.CRITICAL,
        )
        return ExecutionResult(
            action,
            Outcome.FAILED,
            f"accepted but not reflected on the roster or in pending claims — "
            f"{plan.describe()}",
        )

    # -- transport ----------------------------------------------------------

    def _read_roster(
        self, http: httpx.Client, session: YahooSession, team_key: str
    ) -> list[RosterSlot]:
        # No `;week=`: a transaction is not scoped to a week, and the current
        # roster is what a drop is validated against.
        raw, _ = call(
            http, session, "GET", f"{RW_BASE}/team/{team_key}/roster?format=json_f"
        )
        return extract_players(raw)

    def _alert(self, title: str, body: str, level: Level = Level.CRITICAL) -> None:
        """Best effort, and never the reason a result is lost."""
        if self._notifier is None:
            return
        try:
            try:
                result = self._notifier.send(title, body, level)
            except TypeError:
                result = self._notifier.send(title, body)
        except Exception as exc:  # noqa: BLE001 - an alert must not raise
            log.error("transaction.alert_failed", error=str(exc))
            return
        if result is not None and not getattr(result, "delivered", True):
            log.error("transaction.alert_not_delivered", title=title)
