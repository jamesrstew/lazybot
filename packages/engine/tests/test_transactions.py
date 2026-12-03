"""The transactions transport: adds, drops and waiver claims.

The sibling of `test_session_write.py`, and it mirrors that file's guards on
purpose — a dry run sends nothing, the wire refuses even if the caller gate is
bypassed, a non-2xx is not retried, a redirect is a finding.

What is NOT shared with the lineup path is what most of these tests are about.
A roster PUT is confirmed by reading the roster back; a waiver claim can never
be, because the player is correctly absent until Yahoo's weekly run. Confirming
a claim against the roster reports failure every time it works. And a drop is
irreversible on acceptance, so the refusals that run BEFORE the POST are the
load-bearing part of this file rather than an edge case.

The response shapes are transcribed from the real runs recorded in
AGENTS.md ("How lazybot talks to Yahoo") (2026-09-16) and
AGENTS.md ("How lazybot talks to Yahoo") (2026-09-18), including the detail that a
pending claim's key is `{league_key}.w.c.{team}_{add}_{drop}` and not a `.tr.N`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import respx

from fantasy_bot.config import Settings
from fantasy_bot.execute.executor import Action, ActionKind, Outcome
from fantasy_bot.execute.session_write import (
    CRUMB_URL,
    RW_BASE,
    RosterSlot,
    SessionWriteError,
    extract_players,
)
from fantasy_bot.execute.transactions import (
    GUARD_REFUSAL_PREFIX,
    TransactionExecutor,
    TransactionRefusedError,
    _yahoo_reason,
    assert_safe_to_drop,
    find_transaction_for,
    pending_claim_drops,
    undroppable_ids,
)
from fantasy_bot.yahoo.session import YahooSession

GAME_KEY = "470"
LEAGUE_ID = "424242"
TEAM_ID = "9"
LEAGUE_KEY = f"{GAME_KEY}.l.{LEAGUE_ID}"
TEAM_KEY = f"{LEAGUE_KEY}.t.{TEAM_ID}"
WEEK = 3

SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "W/R/T", "K", "DEF"]

FAKE_COOKIE = "T=fake-t-value; Y=fake-y-value; SPT=fake; SPTB=fake"

# The add and the drop from the proved 2026-09-16 run: Alec Pierce in, Jared
# Goff out. That run is also why the "would empty a position" guard exists.
ADD_ID = "34008"
ADD_KEY = f"{GAME_KEY}.p.{ADD_ID}"
DROP_ID = "29235"
DROP_KEY = f"{GAME_KEY}.p.{DROP_ID}"

# Two quarterbacks, so dropping one is legal and dropping both is not.
ROSTER = [
    ("30977", "Josh Allen", "QB", ["QB"]),
    ("29235", "Jared Goff", "BN", ["QB"]),
    ("30121", "Bijan Robinson", "RB", ["RB"]),
    ("33398", "Puka Nacua", "WR", ["WR"]),
    ("41877", "Brock Bowers", "TE", ["TE"]),
    ("29792", "Harrison Butker", "K", ["K"]),
    ("100023", "Steelers", "DEF", ["DEF"]),
]


def player_node(yahoo_id: str, name: str, position: str, eligible: list[str]) -> dict:
    return {
        "player": {
            "player_key": f"{GAME_KEY}.p.{yahoo_id}",
            "player_id": yahoo_id,
            "name": {"full": name, "first": name.split()[0], "last": name.split()[-1]},
            "eligible_positions": [{"position": p} for p in eligible],
            "selected_position": {"coverage_type": "week", "week": str(WEEK), "position": position},
        }
    }


def roster_json(entries=ROSTER) -> str:
    return json.dumps(
        {
            "fantasy_content": {
                "team": {
                    "team_key": TEAM_KEY,
                    "team_id": TEAM_ID,
                    "name": "Lazy Sunday Legends",
                    "roster": {
                        "coverage_type": "week",
                        "week": str(WEEK),
                        "is_editable": 1,
                        "players": [player_node(*e) for e in entries],
                    },
                }
            }
        }
    )


def roster_after_move() -> str:
    """Goff gone, Pierce on the bench — the immediate-add outcome."""
    entries = [e for e in ROSTER if e[0] != DROP_ID]
    entries.append((ADD_ID, "Alec Pierce", "BN", ["WR"]))
    return roster_json(entries)


# The pending claim Yahoo returned on 2026-09-18. Note `type` reads back as
# `waiver` even though `add/drop` was sent, and the key is NOT a `.tr.N`.
CLAIM_KEY = f"{LEAGUE_KEY}.w.c.{TEAM_ID}_{DROP_ID}_{ADD_ID}"


def waiver_collection(*, present: bool = True) -> str:
    transactions = (
        [
            {
                "transaction": {
                    "transaction_key": CLAIM_KEY,
                    "type": "waiver",
                    "status": "pending",
                    "players": [
                        {"player": {"player_key": ADD_KEY}},
                        {"player": {"player_key": DROP_KEY}},
                    ],
                }
            }
        ]
        if present
        else []
    )
    return json.dumps(
        {"fantasy_content": {"league": {"league_key": LEAGUE_KEY, "transactions": transactions}}}
    )


def make_action(kind=ActionKind.WAIVER_CLAIM, **overrides) -> Action:
    payload = {
        "add_id": ADD_ID,
        "add_name": "Alec Pierce",
        "drop_id": DROP_ID,
        "drop_name": "Jared Goff",
        "position": "WR",
    }
    payload.update(overrides)
    return Action(
        kind=kind,
        week=WEEK,
        summary="Claim Alec Pierce (WR, IND), drop Jared Goff",
        payload=payload,
        idempotency_key=f"{LEAGUE_KEY}|{WEEK}|deadbeef",
    )


def make_session() -> YahooSession:
    return YahooSession(cookie_header=FAKE_COOKIE, user_agent="probe-test", captured_at=2**31)


class CapturingNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, title: str, body: str) -> None:
        self.sent.append((title, body))


def make_executor(*, allowed: bool = True, notifier=None) -> TransactionExecutor:
    settings = Settings(
        _env_file=None,
        bot_enabled=allowed,
        bot_dry_run=not allowed,
        bot_transactions_allowed=allowed,
        yahoo_league_id=LEAGUE_ID,
        yahoo_team_id=TEAM_ID,
    )
    assert settings.transaction_writes_allowed is allowed
    return TransactionExecutor(
        settings, make_session, required_slots=SLOTS, notifier=notifier
    )


def mock_reads(*, roster_bodies: list[str], crumb: str = "aSxmeiVK27f", game_key: str = GAME_KEY):
    game = respx.get(f"{RW_BASE}/game/nfl", params={"format": "json_f"}).mock(
        return_value=httpx.Response(200, json={"fantasy_content": {"game": {"game_key": game_key}}})
    )
    crumb_route = respx.get(CRUMB_URL).mock(
        return_value=httpx.Response(200, json={"service": {"crumb": crumb}})
    )
    read = respx.get(url__startswith=f"{RW_BASE}/team/{TEAM_KEY}/roster").mock(
        side_effect=[httpx.Response(200, text=b) for b in roster_bodies]
    )
    # The pre-send check for a drop already promised to a pending claim. Empty by
    # default; `mock_waiver_query` points it at a claim for the read-back.
    waivers = respx.get(
        url__startswith=f"{RW_BASE}/league/{LEAGUE_KEY}/transactions", name="waivers"
    ).mock(return_value=httpx.Response(200, text=waiver_collection(present=False)))
    return {"game": game, "crumb": crumb_route, "read": read, "waivers": waivers}


def mock_post(response: httpx.Response):
    # url__startswith because the crumb query string varies per call.
    return respx.post(url__startswith=f"{RW_BASE}/league/{LEAGUE_KEY}/transactions").mock(
        return_value=response
    )


def mock_waiver_query(body: str):
    """The collection before the POST (no claims) and after it (`body`).

    Reuses the route `mock_reads` registered: respx matches in registration
    order, so a second route for the same URL would never be reached.
    """
    route = respx.routes["waivers"]
    route.side_effect = [
        httpx.Response(200, text=waiver_collection(present=False)),
        httpx.Response(200, text=body),
    ]
    return route


# Yahoo answers 201 and echoes the created transaction under league.transactions.
CREATED = httpx.Response(
    201,
    json={
        "fantasy_content": {
            "league": {
                "league_key": LEAGUE_KEY,
                "transactions": [
                    {
                        "transaction": {
                            "transaction_key": CLAIM_KEY,
                            "type": "waiver",
                            "status": "pending",
                        }
                    }
                ],
            }
        }
    },
)


# ---------------------------------------------------------------------------


class TestTheDropGuards:
    """The checks that run before anything is sent.

    A lineup mistake is corrected by the next scheduled run. A drop puts a
    player in the pool for nine other managers the moment Yahoo accepts it, so
    every check that can happen before the POST happens before the POST.
    """

    def roster(self):
        from fantasy_bot.execute.session_write import extract_players

        return extract_players(roster_json())

    def test_a_protected_player_is_never_dropped(self):
        with pytest.raises(TransactionRefusedError, match="protected"):
            assert_safe_to_drop(
                self.roster(),
                drop_key=DROP_KEY,
                add_key=ADD_KEY,
                add_positions=frozenset({"WR"}),
                protected=[DROP_ID],
                required_slots=SLOTS,
            )

    def test_the_protected_list_accepts_a_full_player_key_too(self):
        """Both spellings appear in this repo; silently ignoring one is worse
        than erroring, because the setting would look configured and do nothing."""
        with pytest.raises(TransactionRefusedError, match="protected"):
            assert_safe_to_drop(
                self.roster(),
                drop_key=DROP_KEY,
                add_key=ADD_KEY,
                add_positions=frozenset({"WR"}),
                protected=[DROP_KEY],
                required_slots=SLOTS,
            )

    def test_dropping_the_last_player_at_a_position_is_refused(self):
        """The mistake already made by hand: Goff was dropped, leaving no backup
        quarterback with Allen's bye in Week 7."""
        one_qb = [e for e in ROSTER if e[0] != "29235"]
        from fantasy_bot.execute.session_write import extract_players

        roster = extract_players(roster_json(one_qb))
        with pytest.raises(TransactionRefusedError, match="nobody eligible at QB"):
            assert_safe_to_drop(
                roster,
                drop_key=f"{GAME_KEY}.p.30977",
                add_key=ADD_KEY,
                add_positions=frozenset({"WR"}),
                protected=[],
                required_slots=SLOTS,
            )

    def test_dropping_one_of_two_at_a_position_is_allowed(self):
        assert_safe_to_drop(
            self.roster(),
            drop_key=DROP_KEY,
            add_key=ADD_KEY,
            add_positions=frozenset({"WR"}),
            protected=[],
            required_slots=SLOTS,
        )

    def test_a_drop_target_that_is_not_on_the_roster_is_refused(self):
        """The roster changed under the decision. Sending anyway would drop
        nobody and add into a roster that may have no room."""
        with pytest.raises(TransactionRefusedError, match="not on the roster"):
            assert_safe_to_drop(
                self.roster(),
                drop_key=f"{GAME_KEY}.p.99999",
                add_key=ADD_KEY,
                add_positions=frozenset({"WR"}),
                protected=[],
                required_slots=SLOTS,
            )

    def test_adding_a_player_already_rostered_is_refused(self):
        with pytest.raises(TransactionRefusedError, match="already on this roster"):
            assert_safe_to_drop(
                self.roster(),
                drop_key=DROP_KEY,
                add_key=f"{GAME_KEY}.p.30121",
                add_positions=frozenset({"RB"}),
                protected=[],
                required_slots=SLOTS,
            )

    def test_a_flex_slot_is_not_treated_as_a_position(self):
        """W/R/T is covered by the positions it accepts. Treating it as its own
        requirement would refuse almost every legal drop."""
        assert_safe_to_drop(
            self.roster(),
            drop_key=DROP_KEY,
            add_key=ADD_KEY,
            add_positions=frozenset({"WR"}),
            protected=[],
            required_slots=["W/R/T"],
        )


class TestTheKillSwitch:
    @respx.mock
    def test_dry_run_sends_no_post_and_reports_blocked(self):
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(CREATED)

        result = make_executor(allowed=False).execute(make_action())

        assert result.outcome is Outcome.BLOCKED
        assert post.call_count == 0
        assert "would have sent" in result.detail
        assert "Alec Pierce" in result.detail

    @respx.mock
    def test_the_post_itself_refuses_even_if_the_caller_gate_is_bypassed(self):
        """Gate 2 of 2. An import from a notebook must not reach the league."""
        from fantasy_bot.execute.transactions import TransactionBlockedError

        executor = make_executor(allowed=False)
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(CREATED)

        with httpx.Client() as http, pytest.raises(TransactionBlockedError):
            executor._post(http, make_session(), _a_plan(), "crumb")
        assert post.call_count == 0

    @respx.mock
    def test_lineups_are_refused_by_this_transport(self):
        result = make_executor().execute(make_action(kind=ActionKind.SET_LINEUP))
        assert result.outcome is Outcome.FAILED
        assert "not supported" in result.detail
        assert not respx.calls  # nothing touched the network


class TestTheImmediateAdd:
    @respx.mock
    def test_a_free_agent_add_is_confirmed_by_the_roster(self):
        reads = mock_reads(roster_bodies=[roster_json(), roster_after_move()])
        post = mock_post(CREATED)

        result = make_executor().execute(make_action(kind=ActionKind.ADD_DROP))

        assert result.outcome is Outcome.EXECUTED
        assert "applied immediately" in result.detail
        assert post.call_count == 1
        assert reads["read"].call_count == 2

    @respx.mock
    def test_the_crumb_is_fetched_per_write_and_percent_encoded(self):
        """A raw '+' in a crumb decodes to a space server-side and silently
        invalidates the write."""
        reads = mock_reads(roster_bodies=[roster_json(), roster_after_move()], crumb="a+b/c")
        post = mock_post(CREATED)

        make_executor().execute(make_action(kind=ActionKind.ADD_DROP))

        assert reads["crumb"].call_count == 1
        assert "crumb=a%2Bb%2Fc" in str(post.calls[0].request.url)

    @respx.mock
    def test_a_half_applied_move_is_a_failure_not_a_success(self):
        """Added but not dropped leaves the roster over-full. Reporting that as
        done would have the user believe a move completed that did not."""
        still_there = list(ROSTER) + [(ADD_ID, "Alec Pierce", "BN", ["WR"])]
        mock_reads(roster_bodies=[roster_json(), roster_json(still_there)])
        mock_post(CREATED)
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action(kind=ActionKind.ADD_DROP))

        assert result.outcome is Outcome.FAILED
        assert "not dropped" in result.detail
        assert notifier.sent


class TestTheWaiverClaim:
    @respx.mock
    def test_a_claim_is_confirmed_by_the_waiver_collection_not_the_roster(self):
        """The player is correctly ABSENT from the roster until the weekly run.
        Confirming a claim against the roster reports failure every time."""
        mock_reads(roster_bodies=[roster_json(), roster_json()])
        mock_post(CREATED)
        waivers = mock_waiver_query(waiver_collection())

        result = make_executor().execute(make_action())

        assert result.outcome is Outcome.EXECUTED
        # Once before sending (is the drop already promised?), once to confirm.
        assert waivers.call_count == 2
        assert "team_key=" in str(waivers.calls[1].request.url)
        assert "type=waiver" in str(waivers.calls[1].request.url)

    @respx.mock
    def test_executed_says_queued_and_never_says_we_have_him(self):
        """AGENTS.md fixes this meaning: `executed` for a claim can only mean
        queued. The user believing they have a player they do not have is the worst
        failure this system can produce."""
        mock_reads(roster_bodies=[roster_json(), roster_json()])
        mock_post(CREATED)
        mock_waiver_query(waiver_collection())

        result = make_executor().execute(make_action())

        assert "QUEUED" in result.detail
        assert CLAIM_KEY in result.detail
        assert "NOT on the roster until then" in result.detail

    @respx.mock
    def test_the_claim_key_is_recorded_for_the_audit_row(self):
        mock_reads(roster_bodies=[roster_json(), roster_json()])
        mock_post(CREATED)
        mock_waiver_query(waiver_collection())

        executor = make_executor()
        executor.execute(make_action())

        assert executor.last_after_state == {CLAIM_KEY: "pending"}
        assert executor.last_response_status == 201
        assert "<transaction>" in executor.last_request_body

    @respx.mock
    def test_a_move_in_neither_place_is_a_failure(self):
        """Accepted, not on the roster, not in pending claims. That is not a
        success with a missing read — it is a move nobody can account for."""
        mock_reads(roster_bodies=[roster_json(), roster_json()])
        mock_post(CREATED)
        mock_waiver_query(waiver_collection(present=False))
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "not reflected" in result.detail
        assert notifier.sent

    @respx.mock
    def test_the_mode_is_observed_rather_than_taken_from_the_decision(self):
        """Yahoo decides claim-versus-immediate from the player's status, not
        from anything we send, so a WAIVER_CLAIM that applies at once is a
        correct outcome and must be reported as what happened."""
        mock_reads(roster_bodies=[roster_json(), roster_after_move()])
        mock_post(CREATED)

        result = make_executor().execute(make_action(kind=ActionKind.WAIVER_CLAIM))

        assert result.outcome is Outcome.EXECUTED
        assert "applied immediately" in result.detail


class TestConfirmationFailuresAreNotReadAsAbsence:
    def test_an_unparseable_collection_raises_rather_than_reporting_no_claim(self):
        """The probe returns ("", "") here and a human reads the transcript. In
        production that is indistinguishable from a claim that was created and
        could not be confirmed — and the difference is whether the user is told to
        submit it again."""
        with pytest.raises(SessionWriteError, match="UNKNOWN"):
            find_transaction_for("<html>login</html>", ADD_KEY)

    def test_a_collection_missing_its_transactions_key_raises_too(self):
        with pytest.raises(SessionWriteError, match="UNKNOWN"):
            find_transaction_for(json.dumps({"fantasy_content": {}}), ADD_KEY)

    def test_an_empty_collection_is_a_real_absence(self):
        assert find_transaction_for(waiver_collection(present=False), ADD_KEY) == ("", "")

    def test_a_present_claim_is_found_with_its_status(self):
        assert find_transaction_for(waiver_collection(), ADD_KEY) == (CLAIM_KEY, "pending")


class TestTransportFailures:
    @respx.mock
    def test_a_non_2xx_is_not_retried(self):
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(httpx.Response(400, text="Unsupported transaction"))
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert post.call_count == 1
        assert "nothing sent" in result.detail

    @respx.mock
    def test_a_failed_post_still_records_the_status_it_got(self):
        mock_reads(roster_bodies=[roster_json()])
        mock_post(httpx.Response(400, text="Unsupported transaction"))

        executor = make_executor(notifier=CapturingNotifier())
        executor.execute(make_action())

        assert executor.last_response_status == 400

    @respx.mock
    def test_a_confirmation_failure_after_a_201_says_do_not_resubmit(self):
        """The distinction that matters at 3am: a resubmission here could mean
        two drops, and one of them irreversible."""
        mock_reads(roster_bodies=[roster_json(), httpx.Response(200, text="{}").text])
        mock_post(CREATED)
        # The pre-send check answers; the confirmation read after the 201 fails.
        respx.routes["waivers"].side_effect = [
            httpx.Response(200, text=waiver_collection(present=False)),
            httpx.Response(500, text="boom"),
        ]
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "submitted but unverified" in result.detail
        assert any("DO NOT resubmit" in body for _, body in notifier.sent)

    @respx.mock
    def test_a_decision_from_another_season_is_refused(self):
        mock_reads(roster_bodies=[roster_json()], game_key="471")
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "different season" in result.detail
        assert post.call_count == 0


class TestConstruction:
    def test_it_refuses_to_be_built_without_the_league_slots(self):
        """Without them the drop guard silently checks nothing, and a guard that
        disables itself on missing input is worse than no guard."""
        settings = Settings(_env_file=None, yahoo_league_id=LEAGUE_ID, yahoo_team_id=TEAM_ID)
        with pytest.raises(ValueError, match="required_slots"):
            TransactionExecutor(settings, make_session, required_slots=[])

    def test_it_says_it_is_autonomous(self):
        assert make_executor().is_autonomous is True


def _a_plan():
    from fantasy_bot.execute.transactions import TransactionPlan

    return TransactionPlan(
        league_key=LEAGUE_KEY,
        team_key=TEAM_KEY,
        add_player_key=ADD_KEY,
        drop_player_key=DROP_KEY,
        add_name="Alec Pierce",
        drop_name="Jared Goff",
        body="<fantasy_content/>",
    )


class TestTheIncomingPlayerCounts:
    """An add/drop is atomic on Yahoo, so the guard must evaluate the roster
    the move PRODUCES — not the roster with a hole in it.

    Evaluating the drop in isolation refused every same-position swap at a
    single-slot position: streaming a defense, swapping a kicker, replacing a
    quarterback. `STREAMING_POSITIONS` makes defense and kicker streaming a
    first-class output of the waiver job, and no roster carries two defenses —
    so the single most common move this engine can produce was guaranteed to be
    refused at the wire, twelve hours after the user was told it was going to
    happen.
    """

    def roster(self):
        from fantasy_bot.execute.session_write import extract_players

        return extract_players(roster_json())

    @pytest.mark.parametrize("position", ["DEF", "K", "QB"])
    def test_a_same_position_swap_is_allowed(self, position):
        by_pos = {p.position: p for p in self.roster() if p.position == position}
        target = by_pos[position]
        assert_safe_to_drop(
            self.roster(),
            drop_key=target.player_key,
            add_key="470.p.99999",
            add_positions=frozenset({position}),
            protected=[],
            required_slots=SLOTS,
        )

    @pytest.mark.parametrize(
        ("drop_position", "add_position"),
        # Each of these positions has exactly ONE player on this roster. QB is
        # deliberately absent: the fixture carries two (Allen starting, Goff
        # benched), so dropping one is genuinely safe.
        [("K", "WR"), ("TE", "RB"), ("DEF", "WR")],
    )
    def test_a_gap_the_incoming_player_does_not_cover_is_still_refused(
        self, drop_position, add_position
    ):
        """The guard must not be loosened into uselessness. Counting the add
        only helps when he actually covers the slot being vacated."""
        target = next(p for p in self.roster() if p.position == drop_position)
        with pytest.raises(TransactionRefusedError, match="nobody eligible"):
            assert_safe_to_drop(
                self.roster(),
                drop_key=target.player_key,
                add_key="470.p.99999",
                add_positions=frozenset({add_position}),
                protected=[],
                required_slots=SLOTS,
            )

    @respx.mock
    def test_a_payload_with_no_position_is_refused_rather_than_guessed(self):
        """Without the incoming player's position the guard cannot credit him,
        and a guard that silently evaluates the wrong roster is worse than no
        guard at all."""
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(CREATED)

        action = make_action(kind=ActionKind.ADD_DROP, position="")
        result = make_executor(notifier=CapturingNotifier()).execute(action)

        assert result.outcome is Outcome.FAILED
        assert "no position" in result.detail
        assert post.call_count == 0


class TestGuardsThatCouldDisableThemselves:
    """A check that silently passes everything is worse than no check, because
    it reads as protection. The constructor already refuses an empty
    `required_slots` for this reason; the roster read deserved the same."""

    def test_a_roster_with_no_eligibility_is_refused_not_waved_through(self):
        """`_read_roster` uses `/roster` with no `;week=` — a URL shape no
        capture in this repo covers. If it omits `eligible_positions`, every
        `eligible` set is empty, every `before` is zero, and the positional
        check passes everything including dropping the only quarterback."""
        from fantasy_bot.execute.session_write import RosterSlot

        blind = [
            RosterSlot(
                player_key=f"{GAME_KEY}.p.{i}",
                position=slot,
                name=f"Player {i}",
                eligible=frozenset(),
            )
            for i, slot in enumerate(["QB", "RB", "WR", "TE", "K", "DEF"])
        ]
        with pytest.raises(TransactionRefusedError, match="no eligible positions"):
            assert_safe_to_drop(
                blind,
                drop_key=f"{GAME_KEY}.p.0",
                add_key=f"{GAME_KEY}.p.999",
                add_positions=frozenset({"WR"}),
                protected=[],
                required_slots=SLOTS,
            )

    def test_the_protected_list_is_normalized_at_the_wire_too(self):
        """A padded entry was protected at the decision layer and unprotected at
        the wire — the layer that is irreversible."""
        from fantasy_bot.execute.transactions import _normalize_protected

        assert _normalize_protected(["  29235 ", f"{GAME_KEY}.p.30977", ""]) == frozenset(
            {"29235", "30977"}
        )


class TestTheAuditRecordsTheWriteNotTheReadBack:
    @respx.mock
    def test_a_failed_confirmation_does_not_overwrite_the_posts_status(self):
        """On the "submitted but unverified" path `last_response_status` is the
        evidence that Yahoo accepted the transaction. Overwriting the POST's 201
        with the confirmation read's 503 records the failure of the READ as the
        failure of the WRITE, on the one path where the two must not be
        confused."""
        # The BEFORE read must succeed — otherwise this never reaches the POST
        # and tests the refusal path instead. Only the confirmation read fails.
        respx.get(f"{RW_BASE}/game/nfl", params={"format": "json_f"}).mock(
            return_value=httpx.Response(
                200, json={"fantasy_content": {"game": {"game_key": GAME_KEY}}}
            )
        )
        respx.get(CRUMB_URL).mock(
            return_value=httpx.Response(200, json={"service": {"crumb": "c"}})
        )
        respx.get(url__startswith=f"{RW_BASE}/team/{TEAM_KEY}/roster").mock(
            side_effect=[
                httpx.Response(200, text=roster_json()),
                httpx.Response(503, text="unavailable"),
            ]
        )
        respx.get(url__startswith=f"{RW_BASE}/league/{LEAGUE_KEY}/transactions").mock(
            return_value=httpx.Response(200, text=waiver_collection(present=False))
        )
        mock_post(CREATED)

        executor = make_executor(notifier=CapturingNotifier())
        result = executor.execute(make_action())

        assert "submitted but unverified" in result.detail
        assert executor.last_response_status == 201, "recorded the read-back's status"


class TestDeliveryUnknownIsNotDeliveryFailed:
    @respx.mock
    def test_a_timeout_does_not_claim_nothing_reached_yahoo(self):
        """`sent` False means the POST did not RETURN, not that it never left.
        Asserting "Nothing reached Yahoo" for a timeout invites exactly the
        resubmission that produces two drops."""
        mock_reads(roster_bodies=[roster_json()])
        respx.post(url__startswith=f"{RW_BASE}/league/{LEAGUE_KEY}/transactions").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "UNKNOWN" in result.detail
        bodies = "\n".join(b for _, b in notifier.sent)
        assert "WHETHER IT REACHED YAHOO IS UNKNOWN" in bodies
        assert "Nothing reached Yahoo" not in bodies

    @respx.mock
    def test_a_rejection_still_says_nothing_was_applied(self):
        """The other half: Yahoo answered, so we know it did not take."""
        mock_reads(roster_bodies=[roster_json()])
        mock_post(httpx.Response(400, text="bad request"))
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert "nothing sent" in result.detail
        bodies = "\n".join(b for _, b in notifier.sent)
        assert "Nothing was applied" in bodies


class TestAMissingSessionIsARefusalNotACrash:
    @respx.mock
    def test_no_cookie_is_blocked_in_advisory_mode_not_an_unhandled_error(self):
        """A missing cookie is an ordinary state with a one-tap fix. Escaping to
        the blanket handler reported it as an unhandled error with a CRITICAL
        saying "Nothing is known to have reached Yahoo" — alarming and false, in
        the mode where nothing was ever going to be sent."""
        settings = Settings(
            _env_file=None,
            bot_enabled=True,
            bot_dry_run=True,
            yahoo_league_id=LEAGUE_ID,
            yahoo_team_id=TEAM_ID,
        )
        notifier = CapturingNotifier()
        executor = TransactionExecutor(
            settings, lambda: None, required_slots=SLOTS, notifier=notifier
        )

        result = executor.execute(make_action())

        assert result.outcome is Outcome.BLOCKED
        assert "refused before sending" in result.detail
        bodies = "\n".join(b for _, b in notifier.sent)
        assert "Unhandled error" not in bodies
        assert "Nothing is known to have reached Yahoo" not in bodies


def _claims(*transactions: dict) -> str:
    league = {
        "league_key": LEAGUE_KEY,
        "transactions": [{"transaction": t} for t in transactions],
    }
    return json.dumps({"fantasy_content": {"league": league}})


# A pending claim of the user's own, made by hand, that drops the same player this
# move drops. Key in the documented order: {team}_{add}_{drop}.
OTHER_ADD_ID = "40001"
PROMISED_KEY = f"{LEAGUE_KEY}.w.c.{TEAM_ID}_{OTHER_ADD_ID}_{DROP_ID}"


class TestADropAlreadyPromisedToAClaim:
    """A free-agent add that cuts the player a pending claim will drop voids
    that claim at Yahoo's next run. The roster cannot show the conflict; only
    the team-scoped waiver collection can."""

    @respx.mock
    def test_a_drop_named_in_a_pending_claim_key_is_refused_before_sending(self):
        """The key alone is enough: the recorded response is truncated before
        its player legs, so the legs cannot be relied on to be there."""
        reads = mock_reads(roster_bodies=[roster_json()])
        reads["waivers"].mock(return_value=httpx.Response(
            200, text=_claims({"transaction_key": PROMISED_KEY, "status": "pending"})
        ))
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(
            make_action(kind=ActionKind.ADD_DROP)
        )

        assert result.outcome is Outcome.FAILED
        assert "pending waiver claim" in result.detail
        assert PROMISED_KEY in result.detail
        assert post.call_count == 0

    @respx.mock
    def test_a_drop_leg_is_enough_when_the_key_is_unfamiliar(self):
        reads = mock_reads(roster_bodies=[roster_json()])
        reads["waivers"].mock(return_value=httpx.Response(200, text=_claims({
            "transaction_key": "something-new",
            "status": "pending",
            "players": [{"player": {
                "player_key": DROP_KEY,
                "transaction_data": {"type": "drop"},
            }}],
        })))
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(
            make_action(kind=ActionKind.ADD_DROP)
        )

        assert "pending waiver claim" in result.detail
        assert post.call_count == 0

    @respx.mock
    def test_a_claim_on_a_different_drop_does_not_block(self):
        reads = mock_reads(roster_bodies=[roster_json(), roster_after_move()])
        other = f"{LEAGUE_KEY}.w.c.{TEAM_ID}_{OTHER_ADD_ID}_30977"
        reads["waivers"].mock(return_value=httpx.Response(
            200, text=_claims({"transaction_key": other, "status": "pending"})
        ))
        post = mock_post(CREATED)

        result = make_executor().execute(make_action(kind=ActionKind.ADD_DROP))

        assert result.outcome is Outcome.EXECUTED
        assert post.call_count == 1

    @respx.mock
    def test_a_resolved_claim_no_longer_holds_its_drop(self):
        reads = mock_reads(roster_bodies=[roster_json(), roster_after_move()])
        reads["waivers"].mock(return_value=httpx.Response(
            200, text=_claims({"transaction_key": PROMISED_KEY, "status": "failed"})
        ))
        post = mock_post(CREATED)

        result = make_executor().execute(make_action(kind=ActionKind.ADD_DROP))

        assert result.outcome is Outcome.EXECUTED
        assert post.call_count == 1

    @respx.mock
    def test_an_unreadable_collection_refuses_rather_than_reading_as_empty(self):
        reads = mock_reads(roster_bodies=[roster_json()])
        reads["waivers"].mock(return_value=httpx.Response(500, text="boom"))
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(
            make_action(kind=ActionKind.ADD_DROP)
        )

        assert result.outcome is Outcome.FAILED
        assert "refused before sending" in result.detail
        assert post.call_count == 0

    @respx.mock
    def test_an_add_with_no_drop_never_asks(self):
        reads = mock_reads(roster_bodies=[roster_json(), roster_after_move()])
        mock_post(CREATED)

        make_executor().execute(make_action(kind=ActionKind.ADD_DROP, drop_id=""))

        assert reads["waivers"].call_count == 0


class TestPendingClaimDrops:
    """The parser on its own. Only one shape means "none": a league with no
    transactions in it. Everything else unrecognized refuses."""

    @pytest.mark.parametrize("transactions", [None, [], {"count": 0}, "absent"])
    def test_every_empty_form_reads_as_no_claims(self, transactions):
        league: dict = {"league_key": LEAGUE_KEY}
        if transactions != "absent":
            league["transactions"] = transactions
        raw = json.dumps({"fantasy_content": {"league": league}})
        assert pending_claim_drops(raw) == {}

    def test_the_drop_is_read_off_the_verified_key_format(self):
        # The real key from 2026-09-18: Goff (29235) added, Pierce (34008) dropped.
        key = "470.l.424242.w.c.9_29235_34008"
        raw = _claims({"transaction_key": key, "status": "pending"})
        assert pending_claim_drops(raw) == {"470.p.34008": key}

    def test_a_claim_that_drops_nobody_promises_no_drop(self):
        """The open-spot claim (Allen's Week 7 bye). Raising here refused every
        later drop until Yahoo's Wednesday run."""
        by_leg = _claims({
            "transaction_key": "470.l.424242.w.c.9_29235", "status": "pending",
            "players": [{"player": {"player_key": "470.p.29235",
                                    "transaction_data": {"type": "add"}}}],
        })
        by_key = _claims({"transaction_key": "470.l.424242.w.c.9_29235",
                          "status": "pending"})
        assert pending_claim_drops(by_leg) == {}
        assert pending_claim_drops(by_key) == {}

    def test_a_missing_status_is_treated_as_pending(self):
        raw = _claims({"transaction_key": PROMISED_KEY})
        assert DROP_KEY in pending_claim_drops(raw)

    def test_a_status_never_seen_before_still_holds_the_drop(self):
        """An allowlist of RESOLVED states: "Pending" or "queued" must not wave
        the drop through."""
        for status in ("Pending", "queued", " PENDING "):
            raw = _claims({"transaction_key": PROMISED_KEY, "status": status})
            assert DROP_KEY in pending_claim_drops(raw), status

    @pytest.mark.parametrize(
        "raw",
        [
            "not json",
            json.dumps({"error": {"description": "nope"}}),
            json.dumps({"fantasy_content": {"league": {"transactions": {"count": 2}}}}),
            # A list-shaped league (Yahoo's non-flat JSON) used to return {}.
            json.dumps({"fantasy_content": {"league": [{"league_key": LEAGUE_KEY}]}}),
            # A transaction in the non-flat shape used to escape as AttributeError.
            json.dumps({"fantasy_content": {"league": {"transactions": [
                {"transaction": [{"transaction_key": "x"}]}
            ]}}}),
            # Pending, and nothing names a drop: unreadable, not harmless.
            _claims({"transaction_key": "something-new", "status": "pending"}),
        ],
    )
    def test_anything_else_is_unknown_not_empty(self, raw):
        with pytest.raises(SessionWriteError):
            pending_claim_drops(raw)

    def test_an_unknown_shape_says_what_yahoo_sent(self):
        """The empty form has never been captured. The first time it differs,
        the refusal itself must carry the shape, or nobody can write the fix."""
        raw = json.dumps(
            {"fantasy_content": {"league": {"transactions": {"weird_marker": 1}}}}
        )
        with pytest.raises(SessionWriteError, match="weird_marker"):
            pending_claim_drops(raw)


class TestAGuardRefusalIsOneAlertThatSaysDoNotDoItByHand:
    """The worker's degraded path ends every failure with "make this move by
    hand". After a guard refusal that is the drop the guard exists to stop."""

    @respx.mock
    def test_the_executor_says_do_not(self):
        reads = mock_reads(roster_bodies=[roster_json()])
        reads["waivers"].mock(return_value=httpx.Response(
            200, text=_claims({"transaction_key": PROMISED_KEY, "status": "pending"})
        ))
        mock_post(CREATED)
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(
            make_action(kind=ActionKind.ADD_DROP)
        )

        assert result.detail.startswith(GUARD_REFUSAL_PREFIX)
        assert len(notifier.sent) == 1
        assert "Do NOT make this move by hand" in notifier.sent[0][1]

    def test_the_worker_does_not_contradict_it(self):
        from fantasy_bot.execute.executor import ExecutionResult
        from fantasy_bot.execute.proposals import ClaimedAction
        from fantasy_bot.jobs import veto_worker

        action = make_action(kind=ActionKind.ADD_DROP)

        class Refusing:
            def execute(self, a):
                return ExecutionResult(a, Outcome.FAILED, f"{GUARD_REFUSAL_PREFIX}protected")

        sent: list[str] = []
        notifier = type("N", (), {"send": lambda self, t, b, level=None: sent.append(b)})()
        row = ClaimedAction(
            row_id=1, action=action, league_key=LEAGUE_KEY,
            execute_at=datetime.now(UTC), deadline=None, attempts=1, instruction="",
        )
        settings = Settings(_env_file=None)

        with patch.object(veto_worker, "record_worker_result", lambda *a, **k: None):
            outcome = veto_worker._execute_one(
                settings, row, notifier=notifier, executor=Refusing()
            )

        assert outcome is Outcome.FAILED
        assert not any("by hand on Yahoo" in body for body in sent)


class TestASingleLeg:
    """An add into an open spot, or a drop alone -- shapes never sent live.

    The documented form (one bare `<player>`) goes first; an answered 4xx gets
    exactly one retry in the `<players>` form, and nothing else is retried.
    """

    def add_only(self):
        return make_action(kind=ActionKind.ADD_DROP, drop_id="", drop_name="")

    def drop_only(self, **overrides):
        return make_action(
            kind=ActionKind.ADD_DROP, add_id="", add_name="", position="", **overrides
        )

    def with_pierce(self):
        return roster_json(list(ROSTER) + [(ADD_ID, "Alec Pierce", "BN", ["WR"])])

    @respx.mock
    def test_an_add_goes_out_in_the_documented_form(self):
        mock_reads(roster_bodies=[roster_json(), self.with_pierce()])
        post = mock_post(CREATED)

        result = make_executor().execute(self.add_only())

        assert result.outcome is Outcome.EXECUTED
        body = post.calls[0].request.content.decode()
        assert "<type>add</type><player>" in body and "<players>" not in body

    @respx.mock
    def test_a_4xx_gets_one_retry_in_the_other_form(self):
        mock_reads(roster_bodies=[roster_json(), self.with_pierce()])
        post = mock_post(CREATED)
        post.side_effect = [httpx.Response(400, text="bad body"), CREATED]

        executor = make_executor()
        result = executor.execute(self.add_only())

        assert result.outcome is Outcome.EXECUTED
        assert post.call_count == 2
        retried = post.calls[1].request.content.decode()
        assert "<players>" in retried and executor.last_request_body == retried

    @respx.mock
    def test_a_5xx_is_not_retried(self):
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(httpx.Response(503, text="down"))

        result = make_executor(notifier=CapturingNotifier()).execute(self.add_only())

        assert result.outcome is Outcome.FAILED
        assert post.call_count == 1

    @respx.mock
    def test_two_rejections_fail_after_exactly_two_posts(self):
        mock_reads(roster_bodies=[roster_json()])
        post = mock_post(httpx.Response(400, text="bad body"))

        result = make_executor(notifier=CapturingNotifier()).execute(self.add_only())

        assert result.outcome is Outcome.FAILED
        assert post.call_count == 2

    @respx.mock
    def test_a_drop_alone_is_confirmed_by_his_absence(self):
        gone = roster_json([e for e in ROSTER if e[0] != DROP_ID])
        mock_reads(roster_bodies=[roster_json(), gone])
        post = mock_post(CREATED)

        executor = make_executor()
        result = executor.execute(self.drop_only())

        assert result.outcome is Outcome.EXECUTED
        assert "drop Jared Goff" in result.detail
        assert executor.last_after_state == {DROP_KEY: "dropped"}
        assert "<type>drop</type><player>" in post.calls[0].request.content.decode()

    @respx.mock
    def test_a_drop_still_on_the_roster_is_a_loud_failure(self):
        mock_reads(roster_bodies=[roster_json(), roster_json()])
        mock_post(CREATED)
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(self.drop_only())

        assert result.outcome is Outcome.FAILED
        assert notifier.sent and "STILL on the roster" in notifier.sent[0][1]

    @pytest.mark.parametrize("slot,eligible,pad,goes", [
        ("IR", ["WR"], 7, True),          # activated, in an IR slot, roster full
        ("IR", ["WR", "IR"], 7, False),   # the page's designation was wrong or blank
        ("BN", ["WR"], 6, False),         # already moved: no room needed
        ("IR", ["WR"], 6, False),         # an open spot already: a second room drop
    ])
    @respx.mock
    def test_a_room_drop_goes_only_if_yahoo_agrees_he_is_off_ir(
        self, slot, eligible, pad, goes
    ):
        bench = [(str(500 + i), f"Bench {i}", "BN", ["WR"]) for i in range(pad)]
        roster = [*ROSTER, *bench, ("40063", "Jayden Reed", slot, eligible)]
        gone = [e for e in roster if e[0] != DROP_ID]
        mock_reads(roster_bodies=[roster_json(roster), roster_json(gone)])
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(
            self.drop_only(activated_id="40063")
        )

        assert (result.outcome is Outcome.EXECUTED) is goes
        assert post.call_count == (1 if goes else 0)
        if not goes:
            assert result.detail.startswith(GUARD_REFUSAL_PREFIX)

    @respx.mock
    def test_a_drop_alone_still_answers_to_the_guards(self):
        # Without Goff, Allen is the only quarterback.
        mock_reads(roster_bodies=[roster_json([e for e in ROSTER if e[0] != DROP_ID])])
        post = mock_post(CREATED)

        result = make_executor(notifier=CapturingNotifier()).execute(
            self.drop_only(drop_id="30977", drop_name="Josh Allen")
        )

        assert result.outcome is Outcome.FAILED
        assert result.detail.startswith(GUARD_REFUSAL_PREFIX)
        assert post.call_count == 0


class TestYahoosCantCutList:
    """2026-10-28: Yahoo refused a drop as "on the can't cut list". The flag was in
    the roster read made right before the POST, and nothing looked at it."""

    def test_the_guard_refuses_a_player_yahoo_will_not_let_go(self):
        roster = [
            RosterSlot("470.p.1", "BN", "DeVonta Smith", frozenset({"WR"}), undroppable=True),
            RosterSlot("470.p.2", "WR", "Other WR", frozenset({"WR"})),
        ]
        with pytest.raises(TransactionRefusedError, match="can't-cut"):
            assert_safe_to_drop(
                roster, drop_key="470.p.1", add_key="470.p.9",
                add_positions=frozenset({"QB"}), protected=[], required_slots=["WR"],
            )

    def test_the_flag_is_parsed_from_the_captured_roster(self):
        raw = (Path(__file__).parent / "fixtures" / "roster_rw_week2_open.json").read_text()
        flagged = {p.name for p in extract_players(raw) if p.undroppable}
        assert flagged == {
            "Josh Allen", "Christian McCaffrey", "Derrick Henry", "DeVonta Smith",
        }

    def test_a_failed_read_never_costs_the_scan(self):
        assert undroppable_ids(Settings(), object()) == frozenset()

    def test_yahoos_reason_comes_out_of_the_error_text(self):
        text = (
            'POST x returned HTTP 400: {"error": '
            '{"description": "This player is on the can t cut list."}}'
        )
        assert _yahoo_reason(Exception(text)) == "This player is on the can t cut list."
        assert _yahoo_reason(Exception("no json here")) == "no json here"


class TestACrumbFailureIsNotARefusal:
    @respx.mock
    def test_it_does_not_read_as_yahoo_refusing_the_move(self):
        """The worker holds a move Yahoo answered with 400, so this status must not
        reach it, and the user must not be told the move itself was refused."""
        alerts, executor = [], make_executor()
        executor._alert = lambda title, body, *a: alerts.append(body)
        mock_reads(roster_bodies=[roster_json()])
        mock_waiver_query(waiver_collection(present=False))
        respx.get(CRUMB_URL).mock(return_value=httpx.Response(400, text="no"))
        result = executor.execute(make_action())
        assert result.outcome is Outcome.FAILED
        assert executor.last_response_status != 400
        assert alerts and "write token" in alerts[-1]
