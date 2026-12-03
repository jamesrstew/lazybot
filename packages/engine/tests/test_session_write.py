"""The Yahoo write transport.

Every test here uses mocked HTTP. No live Yahoo write was performed to produce
any of it — the one authorized live exercise of this endpoint already happened
on 2026-09-14 and is recorded in AGENTS.md ("How lazybot talks to Yahoo"). This module
productionizes that result rather than re-running it.

The property under test throughout is the one that makes this endpoint
dangerous: a roster PUT replaces the ENTIRE week's assignment, so a player left
out of the body — or one whose slot was misparsed and defaulted — is benched,
silently, behind a 200 and `"status": "success"`. Nearly every assertion below
is some form of "it refused to send, rather than sending something it did not
understand."
"""

from __future__ import annotations

import json
import pathlib

import httpx
import pytest
import respx

from fantasy_bot.config import Settings
from fantasy_bot.execute.executor import Action, ActionKind, ExecutionResult, Outcome
from fantasy_bot.execute.session_write import (
    CRUMB_URL,
    RW_BASE,
    RosterParseError,
    RosterSlot,
    SessionWriteError,
    SessionWriteExecutor,
    _requested_slots,
    assert_safe_to_echo,
    build_target,
    extract_players,
    redact_crumb,
)
from fantasy_bot.execute.session_write import (
    call as session_call,
)
from fantasy_bot.yahoo.client import YahooWriteBlockedError
from fantasy_bot.yahoo.session import YahooSession

GAME_KEY = "470"
LEAGUE_ID = "424242"
TEAM_ID = "9"
TEAM_KEY = f"{GAME_KEY}.l.{LEAGUE_ID}.t.{TEAM_ID}"
WEEK = 2

SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "W/R/T", "K", "DEF"]

# A cookie header shaped like the real one and containing nothing real. The
# live session is a full Yahoo account session, Mail included, and never
# appears in source, a fixture, or a log line.
FAKE_COOKIE = "T=fake-t-value; Y=fake-y-value; SPT=fake; SPTB=fake"

# The starting roster the transcript recorded, with names kept (they are public
# NFL players) and every session artifact removed.
ROSTER = [
    ("30977", "Josh Allen", "QB", ["QB"]),
    ("30121", "Bijan Robinson", "RB", ["RB"]),
    ("29279", "Alvin Kamara", "RB", ["RB"]),
    ("33398", "Puka Nacua", "WR", ["WR"]),
    ("27581", "Davante Adams", "WR", ["WR"]),
    ("41877", "Brock Bowers", "TE", ["TE"]),
    ("42654", "Ladd McConkey", "W/R/T", ["WR"]),
    ("41804", "Jaylen Wright", "BN", ["RB"]),
    ("33514", "Rashee Rice", "BN", ["WR"]),
    ("40063", "Jonathon Brooks", "BN", ["RB"]),
    ("29235", "Jared Goff", "BN", ["QB"]),
    ("34085", "Tyjae Spears", "BN", ["RB"]),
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
            "selected_position": {
                "coverage_type": "week",
                "week": str(WEEK),
                "position": position,
            },
        }
    }


def roster_json(entries=ROSTER, *, week: int = WEEK) -> str:
    """A `json_f` roster response, in the shape the RW host returns."""
    return json.dumps(
        {
            "fantasy_content": {
                "xml:lang": "en-US",
                "yahoo:uri": f"/fantasy/v2/team/{TEAM_KEY}/roster;week={week}",
                "team": {
                    "team_key": TEAM_KEY,
                    "team_id": TEAM_ID,
                    "name": "Lazy Sunday Legends",
                    "roster": {
                        "coverage_type": "week",
                        "week": str(week),
                        "is_editable": 1,
                        "players": [player_node(*e) for e in entries],
                    },
                },
            }
        }
    )


def slot_payload(pairs: list[tuple[str, str]]) -> dict:
    """The payload shape `decide/weekly.to_action` produces: starters only."""
    return {
        "slots": [
            {"index": i, "slot": slot, "player_id": pid}
            for i, (slot, pid) in enumerate(pairs)
        ]
    }


# The lineup the transcript's swap produced: Goff starts at QB, Allen benched.
SWAP_PAIRS = [
    ("QB", "29235"),
    ("RB", "30121"),
    ("RB", "29279"),
    ("WR", "33398"),
    ("WR", "27581"),
    ("TE", "41877"),
    ("W/R/T", "42654"),
    ("K", "29792"),
    ("DEF", "100023"),
]

CURRENT_PAIRS = [("QB", "30977")] + SWAP_PAIRS[1:]


def make_action(pairs=SWAP_PAIRS, *, kind=ActionKind.SET_LINEUP, week: int = WEEK) -> Action:
    return Action(
        kind=kind,
        week=week,
        summary="Start Jared Goff at QB; bench Josh Allen.",
        payload=slot_payload(pairs),
        idempotency_key=f"{GAME_KEY}.l.{LEAGUE_ID}|{week}|deadbeef",
    )


def make_session() -> YahooSession:
    return YahooSession(cookie_header=FAKE_COOKIE, user_agent="probe-test", captured_at=2**31)


class CapturingNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, title: str, body: str) -> None:
        self.sent.append((title, body))


def make_executor(
    *, writes_allowed: bool = True, session: YahooSession | None = None, notifier=None
) -> SessionWriteExecutor:
    settings = Settings(
        _env_file=None,
        bot_enabled=writes_allowed,
        bot_dry_run=not writes_allowed,
        yahoo_league_id=LEAGUE_ID,
        yahoo_team_id=TEAM_ID,
    )
    assert settings.writes_allowed is writes_allowed
    return SessionWriteExecutor(
        settings,
        lambda: session if session is not None else make_session(),
        expected_slots=SLOTS,
        notifier=notifier,
    )


def mock_reads(
    *, roster_bodies: list[str], crumb: str = "aSxmeiVK27f", game_key: str = GAME_KEY
) -> dict:
    """Register the three read endpoints. Returns the routes for assertions."""
    game = respx.get(f"{RW_BASE}/game/nfl", params={"format": "json_f"}).mock(
        return_value=httpx.Response(
            200, json={"fantasy_content": {"game": {"game_key": game_key}}}
        )
    )
    crumb_route = respx.get(CRUMB_URL).mock(
        return_value=httpx.Response(200, json={"service": {"crumb": crumb}})
    )
    responses = [httpx.Response(200, text=body) for body in roster_bodies]
    read = respx.get(f"{RW_BASE}/team/{TEAM_KEY}/roster;week={WEEK}").mock(
        side_effect=responses
    )
    return {"game": game, "crumb": crumb_route, "read": read}


def mock_put(response: httpx.Response):
    return respx.put(url__startswith=f"{RW_BASE}/team/{TEAM_KEY}/roster").mock(
        return_value=response
    )


SUCCESS = httpx.Response(
    200, json={"fantasy_content": {"confirmation": {"status": "success"}}}
)


def roster_after_swap() -> str:
    entries = []
    for yahoo_id, name, position, eligible in ROSTER:
        if yahoo_id == "30977":
            position = "BN"
        elif yahoo_id == "29235":
            position = "QB"
        entries.append((yahoo_id, name, position, eligible))
    return roster_json(entries)


# ---------------------------------------------------------------------------
# Parsing the before-read
# ---------------------------------------------------------------------------


class TestExtractPlayers:
    def test_reads_every_player_and_slot_from_a_list_shaped_response(self):
        players = extract_players(roster_json())
        assert len(players) == len(ROSTER)
        by_id = {p.yahoo_id: p for p in players}
        assert by_id["30977"].position == "QB"
        assert by_id["29235"].position == "BN"
        assert by_id["42654"].position == "W/R/T"
        assert by_id["30977"].name == "Josh Allen"
        assert by_id["41804"].eligible == frozenset({"RB"})

    def test_reads_an_integer_keyed_collection(self):
        """json_f sometimes returns collections as objects keyed '0', '1', ...

        Which shape arrives is not under our control, so both are handled — but
        an unrecognized one is an error, never a default.
        """
        payload = json.loads(roster_json())
        players = payload["fantasy_content"]["team"]["roster"]["players"]
        payload["fantasy_content"]["team"]["roster"]["players"] = {
            str(i): node for i, node in enumerate(players)
        } | {"count": len(players)}
        parsed = extract_players(json.dumps(payload))
        assert len(parsed) == len(ROSTER)

    @pytest.mark.parametrize(
        "selected",
        [
            "QB",
            {"coverage_type": "week", "position": "QB"},
            [{"coverage_type": "week"}, {"position": "QB"}],
        ],
    )
    def test_accepts_every_selected_position_shape_yahoo_has_shown(self, selected):
        payload = json.loads(roster_json([ROSTER[0]]))
        node = payload["fantasy_content"]["team"]["roster"]["players"][0]["player"]
        node["selected_position"] = selected
        assert extract_players(json.dumps(payload))[0].position == "QB"

    def test_refuses_a_player_whose_slot_cannot_be_read(self):
        """The single most dangerous default this code could have.

        An unreadable slot defaulted to BN turns a lineup change into
        bench-your-whole-team, and Yahoo answers it with 200 success.
        """
        payload = json.loads(roster_json())
        node = payload["fantasy_content"]["team"]["roster"]["players"][3]["player"]
        node["selected_position"] = {"coverage_type": "week"}  # no position
        with pytest.raises(RosterParseError, match="no readable selected_position"):
            extract_players(json.dumps(payload))

    def test_refuses_when_the_walker_misses_a_player_key(self):
        """Counting raw occurrences catches a branch the walker did not enter.

        A parse that silently loses a player submits a SUBSET, which benches
        everyone it omitted.
        """
        payload = json.loads(roster_json())
        node = payload["fantasy_content"]["team"]["roster"]["players"][5]["player"]
        # A shape the walker does not recognize as a player: the key is present
        # in the body, so the raw count still sees it, but the structural walk
        # steps straight past the node and drops the player from the body.
        node["player_key"] = int(node["player_id"])
        with pytest.raises(RosterParseError, match="missing a branch"):
            extract_players(json.dumps(payload))

    def test_refuses_a_duplicate_player_key(self):
        with pytest.raises(RosterParseError, match="appeared twice"):
            extract_players(roster_json(ROSTER + [ROSTER[0]]))

    def test_refuses_a_non_json_body(self):
        with pytest.raises(RosterParseError, match="not JSON"):
            extract_players("<html>signed out</html>")

    def test_refuses_a_roster_with_no_players(self):
        with pytest.raises(RosterParseError, match="no players found"):
            extract_players(json.dumps({"fantasy_content": {"team": {"roster": {}}}}))


class TestAssertSafeToEcho:
    """What it does with a malformed before-read: refuses, before anything is sent."""

    def test_refuses_an_empty_roster(self):
        with pytest.raises(RosterParseError, match="empty roster"):
            assert_safe_to_echo([])

    def test_refuses_a_roster_that_parsed_as_all_bench(self):
        players = [
            RosterSlot(f"{GAME_KEY}.p.{i}", "BN", f"P{i}", frozenset({"RB"}))
            for i in range(14)
        ]
        with pytest.raises(RosterParseError, match="every player parsed as bench"):
            assert_safe_to_echo(players, expected_slots=SLOTS)

    def test_probe_mode_requires_the_slots_to_match_exactly(self):
        """The probe echoes the roster back unchanged, so anything short is a misparse."""
        players = extract_players(roster_json(ROSTER[:-1]))  # no DEF
        with pytest.raises(RosterParseError, match="do not match the league's"):
            assert_safe_to_echo(players, expected_slots=SLOTS)

    def test_executor_mode_tolerates_an_unfilled_slot(self):
        """A dropped-and-not-replaced player is a real state, not a parse failure.

        Refusing here would block every lineup write until a human noticed, which
        is an outage wearing the costume of rigor.
        """
        players = extract_players(roster_json(ROSTER[:-1]))
        assert_safe_to_echo(players, expected_slots=SLOTS, allow_unfilled_slots=True)

    def test_executor_mode_still_refuses_a_slot_the_league_does_not_have(self):
        """Two QBs on a one-QB roster is the misparse shape this catches."""
        entries = [
            (e[0], e[1], "QB", e[3]) if e[0] == "30121" else e for e in ROSTER
        ]
        players = extract_players(roster_json(entries))
        with pytest.raises(RosterParseError, match="not a subset"):
            assert_safe_to_echo(players, expected_slots=SLOTS, allow_unfilled_slots=True)


class TestBuildTarget:
    def test_every_player_on_the_roster_appears_exactly_once(self):
        before = extract_players(roster_json())
        target = build_target(before, _requested_slots(make_action(), SLOTS), SLOTS)
        assert len(target) == len(before)
        assert {a.player_key for a in target} == {p.player_key for p in before}

    def test_a_player_the_decision_did_not_name_is_benched(self):
        before = extract_players(roster_json())
        target = build_target(before, _requested_slots(make_action(), SLOTS), SLOTS)
        by_key = {a.player_key: a.position for a in target}
        assert by_key[f"{GAME_KEY}.p.30977"] == "BN"  # Allen, dropped from the lineup
        assert by_key[f"{GAME_KEY}.p.29235"] == "QB"  # Goff, promoted

    def test_a_player_on_ir_keeps_that_slot(self):
        """IR is a roster-legality state, not a lineup choice.

        Moving him to BN would be a transaction nobody asked for.
        """
        entries = [
            (e[0], e[1], "IR", e[3]) if e[0] == "40063" else e for e in ROSTER
        ]
        before = extract_players(roster_json(entries))
        target = build_target(before, _requested_slots(make_action(), SLOTS), SLOTS)
        by_key = {a.player_key: a.position for a in target}
        assert by_key[f"{GAME_KEY}.p.40063"] == "IR"

    def test_refuses_a_decision_naming_a_player_who_is_not_on_the_roster(self):
        before = extract_players(roster_json())
        pairs = [("QB", "999999")] + SWAP_PAIRS[1:]
        with pytest.raises(RosterParseError, match="not on the roster"):
            build_target(before, _requested_slots(make_action(pairs), SLOTS), SLOTS)


class TestRequestedSlots:
    def test_refuses_a_payload_with_no_slots(self):
        action = Action(
            kind=ActionKind.SET_LINEUP, week=WEEK, summary="", payload={}, idempotency_key="k"
        )
        with pytest.raises(RosterParseError, match="no 'slots' list"):
            _requested_slots(action, SLOTS)

    def test_refuses_a_slot_the_league_does_not_have(self):
        """Excess is still a refusal: two QBs on a one-QB roster is the misparse
        this check exists to catch."""
        doubled = [*SWAP_PAIRS, ("999999", "QB")]
        with pytest.raises(RosterParseError, match="excess"):
            _requested_slots(make_action(doubled), SLOTS)

    def test_accepts_a_decision_that_leaves_a_slot_unfilled(self):
        """A bye hole is not a misparse.

        The optimizer drops any slot it cannot legally fill, and `startable`
        excludes bye-week players -- so when the only K or DEF is on bye the
        decision legitimately fills 8 of 9. Demanding equality meant the executor
        sent NOTHING that week: the eight fillable slots were abandoned along
        with the ninth, in exactly the weeks a lineup change matters most.
        """
        requested = _requested_slots(make_action(SWAP_PAIRS[:-1]), SLOTS)
        assert len(requested) == len(SWAP_PAIRS) - 1

    def test_refuses_the_same_player_in_two_slots(self):
        pairs = [("QB", "29235"), ("RB", "30121"), ("RB", "30121")] + SWAP_PAIRS[3:]
        with pytest.raises(RosterParseError, match="same player in two slots"):
            _requested_slots(make_action(pairs), SLOTS)

    def test_accepts_a_full_player_key_as_well_as_a_bare_id(self):
        pairs = [("QB", f"{GAME_KEY}.p.29235")] + SWAP_PAIRS[1:]
        requested = _requested_slots(make_action(pairs), SLOTS)
        assert requested[0].yahoo_id == "29235"


# ---------------------------------------------------------------------------
# The executor
# ---------------------------------------------------------------------------


class TestIdentity:
    def test_it_says_it_is_autonomous(self):
        """Surfaced in every alert and on the dashboard.

        Reporting a recommendation as an execution is the worst failure this
        system can produce, so the flag is part of the contract, not decoration.
        """
        executor = make_executor()
        assert executor.is_autonomous is True
        assert executor.name == "session_write"

    def test_expected_slots_is_required(self):
        settings = Settings(_env_file=None)
        with pytest.raises(ValueError, match="expected_slots is required"):
            SessionWriteExecutor(settings, make_session, expected_slots=[])


class TestWriteGate:
    @respx.mock
    def test_dry_run_sends_no_put_and_reports_blocked(self):
        routes = mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)

        result = make_executor(writes_allowed=False).execute(make_action())

        assert result.outcome is Outcome.BLOCKED
        assert result.succeeded is False
        assert put.call_count == 0
        assert routes["crumb"].call_count == 0, "no crumb is fetched when nothing will be written"
        # Shadow mode is the point: the diff it would have sent is reported.
        assert "Josh Allen" in result.detail
        assert "QB -> BN" in result.detail

    @respx.mock
    def test_the_put_itself_refuses_even_if_the_caller_gate_is_bypassed(self):
        """Defense in depth. The gate sits on the call, not only on execute()."""
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)
        executor = make_executor(writes_allowed=False)
        plan = executor.plan(make_action())

        with httpx.Client() as http, pytest.raises(YahooWriteBlockedError):
            executor._put_roster(http, make_session(), plan, "crumb")
        assert put.call_count == 0

    @respx.mock
    def test_a_kill_switch_thrown_mid_run_stops_the_put(self):
        """The two gates are independent, so one can fire after the other passed."""

        class FlippingSettings(Settings):
            """Writes allowed for the planning read, off by the time of the PUT."""

            reads: int = 0

            @property
            def writes_allowed(self) -> bool:
                self.reads += 1
                return self.reads == 1

        settings = FlippingSettings(
            _env_file=None,
            bot_enabled=True,
            bot_dry_run=False,
            yahoo_league_id=LEAGUE_ID,
            yahoo_team_id=TEAM_ID,
        )
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)

        result = SessionWriteExecutor(
            settings, make_session, expected_slots=SLOTS
        ).execute(make_action())

        assert result.outcome is Outcome.BLOCKED
        assert put.call_count == 0


class TestHappyPath:
    @respx.mock
    def test_it_writes_the_full_week_and_confirms_by_read_back(self):
        routes = mock_reads(roster_bodies=[roster_json(), roster_after_swap()])
        put = mock_put(SUCCESS)

        result = make_executor().execute(make_action())

        assert result.outcome is Outcome.EXECUTED
        assert put.call_count == 1
        assert routes["read"].call_count == 2, "read before and read back after"

    @respx.mock
    def test_the_body_carries_every_player_including_the_bench(self):
        """A roster PUT replaces the whole week. An omitted player is benched."""
        mock_reads(roster_bodies=[roster_json(), roster_after_swap()])
        put = mock_put(SUCCESS)

        make_executor().execute(make_action())

        body = put.calls[0].request.content.decode()
        for yahoo_id, *_ in ROSTER:
            assert f"<player_key>{GAME_KEY}.p.{yahoo_id}</player_key>" in body
        assert body.count("<player>") == len(ROSTER)

    @respx.mock
    def test_the_body_is_the_per_player_position_form_not_start_active_players(self):
        """start_active_players is Yahoo's own auto-start heuristic.

        Sending it would submit Yahoo's lineup rather than ours, which is
        strictly worse than the advisory product this replaces.
        """
        mock_reads(roster_bodies=[roster_json(), roster_after_swap()])
        put = mock_put(SUCCESS)

        make_executor().execute(make_action())

        body = put.calls[0].request.content.decode()
        assert "start_active_players" not in body
        assert "<position>QB</position>" in body
        assert f"<player_key>{GAME_KEY}.p.29235</player_key><position>QB</position>" in body
        assert f"<player_key>{GAME_KEY}.p.30977</player_key><position>BN</position>" in body
        assert f"<week>{WEEK}</week>" in body

    @respx.mock
    def test_a_roster_that_already_matches_sends_nothing(self):
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)

        result = make_executor().execute(make_action(CURRENT_PAIRS))

        assert result.outcome is Outcome.EXECUTED
        assert "no change needed" in result.detail
        assert put.call_count == 0


class TestCrumb:
    @respx.mock
    def test_the_crumb_is_fetched_per_write_from_the_v3_read_host(self):
        """It rotates, and pub-api-rw 404s on that path. Never cached, never stored."""
        routes = mock_reads(roster_bodies=[roster_json(), roster_after_swap()])
        put = mock_put(SUCCESS)
        executor = make_executor()

        executor.execute(make_action())

        assert routes["crumb"].call_count == 1
        assert str(routes["crumb"].calls[0].request.url).startswith(
            "https://pub-api.fantasysports.yahoo.com/fantasy/v3/getCrumb"
        )
        assert "crumb=aSxmeiVK27f" in str(put.calls[0].request.url)
        # Nothing on the executor retains it.
        assert not any(
            "aSxmeiVK27f" in str(getattr(executor, name, ""))
            for name in dir(executor)
            if name.startswith("_") and not name.startswith("__")
        )

    @respx.mock
    def test_the_crumb_is_percent_encoded(self):
        """A raw '+' decodes to a space server-side and silently voids the write."""
        mock_reads(roster_bodies=[roster_json(), roster_after_swap()], crumb="a+b/c")
        put = mock_put(SUCCESS)

        make_executor().execute(make_action())

        assert "crumb=a%2Bb%2Fc" in str(put.calls[0].request.url)

    @respx.mock
    def test_an_empty_crumb_fails_before_the_put(self):
        """A null crumb is what an unauthenticated call returns."""
        mock_reads(roster_bodies=[roster_json()])
        respx.get(CRUMB_URL).mock(
            return_value=httpx.Response(200, json={"service": {"crumb": None}})
        )
        put = mock_put(SUCCESS)

        result = make_executor().execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert put.call_count == 0

    def test_a_crumb_is_redacted_out_of_a_url(self):
        url = f"{RW_BASE}/team/x/roster?format=json_f&crumb=aSxmeiVK27f"
        assert redact_crumb(url).endswith("crumb=<redacted>")
        assert "aSxmeiVK27f" not in redact_crumb(url)

    def test_a_rejection_body_cannot_carry_the_crumb(self):
        # Yahoo echoes the request URL in `yahoo:uri`, and the error text goes
        # straight to Telegram. Seen in the 2026-10-28 can't-cut rejection.
        body = '{"error": {"yahoo:uri": "/transactions?crumb=aSxmeiVK27f", "description": "no"}}'

        def reject(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, text=body)

        session = YahooSession(cookie_header=FAKE_COOKIE, user_agent="test", captured_at=2**31)
        with (
            httpx.Client(transport=httpx.MockTransport(reject)) as http,
            pytest.raises(SessionWriteError) as caught,
        ):
            url = "https://example.test/x?crumb=aSxmeiVK27f"
            session_call(http, session, "POST", url, body="<a/>")
        assert "aSxmeiVK27f" not in str(caught.value)
        assert "no" in str(caught.value)


class TestFailureHandling:
    @respx.mock
    def test_a_non_2xx_is_not_retried(self):
        """A PUT Yahoo may already have accepted must never be sent twice.

        The next scheduled run reconsiders from a fresh read, which is always
        safe; resending is not.
        """
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(httpx.Response(401, text="<error>not authorized</error>"))
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert put.call_count == 1
        assert len(notifier.sent) == 1
        body = notifier.sent[0][1]
        assert "not retried" in body.lower()
        # A 401 on the PUT means it was rejected, so the alert must say so
        # plainly rather than leaving the operator to guess whether to resubmit.
        assert "Nothing reached Yahoo" in body
        assert "nothing sent" in result.detail

    @respx.mock
    def test_a_timeout_is_not_retried_either(self):
        mock_reads(roster_bodies=[roster_json()])
        put = respx.put(url__startswith=f"{RW_BASE}/team/{TEAM_KEY}/roster").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )

        result = make_executor().execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert put.call_count == 1

    @respx.mock
    def test_a_redirect_is_a_finding_not_something_to_follow(self):
        """The cookie is a whole Yahoo account session, Mail included.

        httpx does not strip client-level headers across a cross-origin
        redirect, so following one would replay it to whoever sent the 302.
        """
        mock_reads(roster_bodies=[roster_json()])
        mock_put(httpx.Response(302, headers={"location": "https://login.yahoo.com/"}))

        result = make_executor().execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "not followed" in result.detail

    @respx.mock
    def test_a_200_that_the_read_back_disagrees_with_is_a_failure(self):
        """Both sides of the swap are checked.

        Confirming only that the new starter arrived would pass a write that
        started him without benching anyone — a different roster than the one
        we asked for, and one that is illegal at most positions.
        """
        half_applied = []
        for yahoo_id, name, position, eligible in ROSTER:
            if yahoo_id == "29235":
                position = "QB"  # Goff arrived; Allen was never benched
            half_applied.append((yahoo_id, name, position, eligible))
        mock_reads(roster_bodies=[roster_json(), roster_json(half_applied)])
        mock_put(SUCCESS)
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert "not reflected" in result.detail
        assert f"{GAME_KEY}.p.30977" in result.detail
        assert notifier.sent and "unverified" in notifier.sent[0][0].lower()

    @respx.mock
    def test_a_malformed_before_read_stops_everything_before_the_put(self):
        payload = json.loads(roster_json())
        node = payload["fantasy_content"]["team"]["roster"]["players"][2]["player"]
        del node["selected_position"]
        mock_reads(roster_bodies=[json.dumps(payload)])
        put = mock_put(SUCCESS)
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        assert result.outcome is Outcome.FAILED
        assert put.call_count == 0
        assert "refused before sending" in result.detail
        assert notifier.sent and "nothing was sent" in notifier.sent[0][1]

    def test_no_session_fails_rather_than_silently_doing_nothing(self):
        settings = Settings(
            _env_file=None,
            bot_enabled=True,
            bot_dry_run=False,
            yahoo_league_id=LEAGUE_ID,
            yahoo_team_id=TEAM_ID,
        )
        executor = SessionWriteExecutor(
            settings, lambda: None, expected_slots=SLOTS
        )
        result = executor.execute(make_action())
        assert result.outcome is Outcome.FAILED
        assert "/admin/session/form" in result.detail

    def test_an_unset_team_id_refuses(self):
        """Team 9 is the user's; team 1 is a stranger's. This is not assumable."""
        settings = Settings(_env_file=None, bot_enabled=True, bot_dry_run=False)
        executor = SessionWriteExecutor(
            settings, make_session, expected_slots=SLOTS
        )
        result = executor.execute(make_action())
        assert result.outcome is Outcome.FAILED
        assert "YAHOO_TEAM_ID" in result.detail

    @respx.mock
    def test_an_unsupported_action_kind_touches_no_network(self):
        """The transactions endpoint has never been exercised against the league.

        AGENTS.md ("How lazybot talks to Yahoo") has no transaction step, so add/drop over
        this transport is unproven and is refused rather than guessed at.
        """
        routes = mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)

        result = make_executor().execute(make_action(kind=ActionKind.ADD_DROP))

        assert result.outcome is Outcome.FAILED
        assert put.call_count == 0
        assert routes["game"].call_count == 0

    @respx.mock
    def test_plan_raises_for_an_unsupported_kind(self):
        mock_reads(roster_bodies=[roster_json()])
        with pytest.raises(SessionWriteError, match="not supported"):
            make_executor().plan(make_action(kind=ActionKind.WAIVER_CLAIM))


class TestSecrets:
    @respx.mock
    def test_no_cookie_or_crumb_reaches_a_result_or_an_alert(self):
        mock_reads(roster_bodies=[roster_json()])
        mock_put(httpx.Response(500, text="boom"))
        notifier = CapturingNotifier()

        result = make_executor(notifier=notifier).execute(make_action())

        surfaces = [result.detail] + [t + b for t, b in notifier.sent]
        for text in surfaces:
            assert "fake-t-value" not in text
            assert "aSxmeiVK27f" not in text
            assert "crumb=" not in text or "crumb=<redacted>" in text

    @respx.mock
    def test_the_cookie_is_sent_per_request_and_not_left_on_the_client(self):
        routes = mock_reads(roster_bodies=[roster_json(), roster_after_swap()])
        put = mock_put(SUCCESS)

        make_executor().execute(make_action())

        for call in list(routes["read"].calls) + list(put.calls):
            assert call.request.headers["Cookie"] == FAKE_COOKIE


class TestShadowPlan:
    @respx.mock
    def test_plan_reads_but_never_writes(self):
        """Gate 1 before flipping writes_allowed: construct the real body for a
        real week and diff it against Yahoo, so a body that would have benched
        someone shows up as a diff rather than as a Monday-morning discovery.
        """
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)

        plan = make_executor(writes_allowed=False).plan(make_action())

        assert put.call_count == 0
        assert plan.team_key == TEAM_KEY
        assert len(plan.target) == len(ROSTER)
        assert {str(c) for c in plan.changes} == {
            f"Josh Allen ({GAME_KEY}.p.30977): QB -> BN",
            f"Jared Goff ({GAME_KEY}.p.29235): BN -> QB",
        }
        assert plan.is_noop is False
        assert "start_active_players" not in plan.body

    @respx.mock
    def test_a_no_change_week_is_a_noop_plan(self):
        mock_reads(roster_bodies=[roster_json()])
        plan = make_executor(writes_allowed=False).plan(make_action(CURRENT_PAIRS))
        assert plan.is_noop is True
        assert "already matches" in plan.describe()


class TestAByeHoleDoesNotAbandonTheOtherSlots:
    """The decision legitimately fills 8 of 9 when the only K or DEF is on bye.

    Refusing there sent nothing at all that week. Worse, the player already
    sitting in the unfilled slot must be LEFT there -- benching him would pull a
    starter out of DEF as a side effect of a bye hole somewhere else.
    """

    def _before(self):
        return extract_players(roster_json())

    def test_the_occupant_of_an_unfilled_slot_keeps_it(self):
        short = [p for p in SWAP_PAIRS if p[0] != "DEF"]
        target = build_target(
            self._before(), _requested_slots(make_action(short), SLOTS), SLOTS
        )
        by_key = {a.player_key: a.position for a in target}
        defense = next(p for p in self._before() if p.position == "DEF")
        assert by_key[defense.player_key] == "DEF", (
            "a DEF left unfilled by the decision must not be benched"
        )

    def test_every_player_is_still_named_exactly_once(self):
        short = [p for p in SWAP_PAIRS if p[0] != "DEF"]
        target = build_target(
            self._before(), _requested_slots(make_action(short), SLOTS), SLOTS
        )
        assert len(target) == len(ROSTER)
        assert len({a.player_key for a in target}) == len(ROSTER)


class TestSlotsOutsideTheLeagueVocabulary:
    """NON_STARTING_SLOTS was {BN, IR, IL}. Yahoo's NFL game also uses IR+ and
    NA, and one such player refused every lineup write, every week, while the
    message blamed a misparse."""

    def _with_slot(self, slot: str) -> str:
        entries = [list(e) for e in ROSTER]
        entries[-1][2] = slot  # move the DEF into an exotic slot
        return roster_json([tuple(e) for e in entries])

    def test_an_ir_plus_player_does_not_block_the_write(self):
        players = extract_players(self._with_slot("IR+"))
        # Refusing here is what blocked every write. It must parse.
        assert_safe_to_echo(players, expected_slots=SLOTS, allow_unfilled_slots=True)

    def test_an_ir_plus_player_is_preserved_verbatim(self):
        """Benching an IR+ player is a roster transaction nobody asked for."""
        before = extract_players(self._with_slot("IR+"))
        short = [p for p in SWAP_PAIRS if p[0] != "DEF"]
        target = build_target(before, _requested_slots(make_action(short), SLOTS), SLOTS)
        by_key = {a.player_key: a.position for a in target}
        exotic = next(p for p in before if p.position == "IR+")
        assert by_key[exotic.player_key] == "IR+"

    def test_two_of_the_same_real_slot_is_still_a_refusal(self):
        """The excess check keeps its real job."""
        entries = [list(e) for e in ROSTER]
        entries[-1][2] = "QB"  # a second QB on a one-QB roster
        players = extract_players(roster_json([tuple(e) for e in entries]))
        with pytest.raises(RosterParseError, match="excess"):
            assert_safe_to_echo(players, expected_slots=SLOTS, allow_unfilled_slots=True)


class TestExecuteAlwaysReturnsAResult:
    """AdvisoryExecutor returns an ExecutionResult on every path, and the veto
    worker commits its pending -> executing claim BEFORE the HTTP call. An
    exception escaping execute() strands that row in `executing`, which counts
    as open and silently blocks every future proposal for the week."""

    @respx.mock
    def test_a_session_cleared_after_the_plan_does_not_raise(self):
        """The real hole: `_require_session()` sat OUTSIDE the try, so a session
        cleared between plan() and the PUT raised straight out of execute().

        The reads are mocked so plan() genuinely succeeds and the second
        `_require_session()` is actually reached -- otherwise the failure happens
        inside plan()'s own handler and the test proves nothing.
        """
        mock_reads(roster_bodies=[roster_json()])
        put = mock_put(SUCCESS)
        sessions = [make_session(), None]
        executor = SessionWriteExecutor(
            Settings(_env_file=None, bot_enabled=True, bot_dry_run=False,
                     yahoo_league_id=LEAGUE_ID, yahoo_team_id=TEAM_ID),
            lambda: sessions.pop(0) if sessions else None,
            expected_slots=SLOTS,
        )
        result = executor.execute(make_action())
        assert isinstance(result, ExecutionResult)
        assert result.outcome is Outcome.FAILED
        assert put.call_count == 0, "nothing may be sent without a session"

    def test_a_malformed_payload_does_not_raise(self):
        action = Action(
            kind=ActionKind.SET_LINEUP, week=WEEK, summary="", payload=None,
            idempotency_key=f"{GAME_KEY}.l.{LEAGUE_ID}|{WEEK}|deadbeef",
        )
        result = make_executor().execute(action)
        assert isinstance(result, ExecutionResult)
        assert result.outcome is Outcome.FAILED


class TestTheWriteTargetComesFromTheDecision:
    """D1: every decision must be reproducible from the stored inputs alone.

    league_id is season-scoped and Yahoo rolls /game/nfl in the spring, so
    composing the target from a live call addressed a league that is not ours
    from roughly February onward."""

    def test_the_game_key_is_read_from_the_action(self):
        executor = make_executor()
        assert executor._decision_game_key(make_action()) == GAME_KEY

    def test_a_key_with_no_game_key_is_refused_not_defaulted(self):
        action = Action(
            kind=ActionKind.SET_LINEUP, week=WEEK, summary="", payload=slot_payload(SWAP_PAIRS),
            idempotency_key="|2|deadbeef",
        )
        with pytest.raises(SessionWriteError, match="game key"):
            make_executor()._decision_game_key(action)

    @respx.mock
    def test_a_season_disagreement_refuses_before_any_write(self):
        """Yahoo has rolled to next season but the decision is from this one."""
        mock_reads(roster_bodies=[roster_json()], game_key="471")
        put = mock_put(SUCCESS)
        result = make_executor().execute(make_action())
        assert result.outcome is Outcome.FAILED
        assert put.call_count == 0
        assert "different season" in result.detail


# ---------------------------------------------------------------------------
# Against the REAL captured responses
#
# Everything above this line runs on a hand-built body. These two fixtures are
# actual json_f responses from the live league, captured read-only on
# 2026-09-14 and scrubbed of account identifiers. They exist because the
# committed transcript truncated immediately after roster-level `is_editable`,
# before the players collection — and that truncation was what blocked the two
# findings below from being fixed at all.
#
#   roster_rw_week1_locked.json  week 1, played: every player is_editable "0"
#   roster_rw_week2_open.json    week 2, unplayed: every player is_editable "1"
# ---------------------------------------------------------------------------

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
REAL_LOCKED = (FIXTURES / "roster_rw_week1_locked.json").read_text()
REAL_OPEN = (FIXTURES / "roster_rw_week2_open.json").read_text()


class TestTheRealCapture:
    def test_the_parser_handles_a_real_response(self):
        """First time this parser has seen real data.

        Note `editorial_player_key` also contains the substring `player_key`;
        the raw-count guard keys on the opening quote, so it does not trip.
        """
        assert len(extract_players(REAL_OPEN)) == 14
        assert len(extract_players(REAL_LOCKED)) == 14

    def test_lock_state_is_read_per_player(self):
        assert all(p.locked for p in extract_players(REAL_LOCKED))
        assert not any(p.locked for p in extract_players(REAL_OPEN))

    def test_the_roster_level_flag_does_not_report_locks(self):
        """The finding that makes the per-player read necessary.

        Both fixtures carry roster-level `is_editable: 1` — including the week
        where all fourteen players are locked. Gating on the roster-level flag
        alone, which is what the review proposed, would catch nothing.
        """
        assert json.loads(REAL_LOCKED)["fantasy_content"]["team"]["roster"]["is_editable"] == 1
        assert all(p.locked for p in extract_players(REAL_LOCKED))

    def test_a_locked_player_is_pinned_rather_than_benched(self):
        before = extract_players(REAL_LOCKED)
        starters = [p for p in before if p.position in SLOTS]
        keep = [(p.position, p.yahoo_id) for p in starters]
        target = build_target(before, _requested_slots(make_action(keep), SLOTS), SLOTS)
        by_key = {a.player_key: a.position for a in target}
        for player in before:
            assert by_key[player.player_key] == player.position

    def test_moving_a_locked_player_is_refused(self):
        """Yahoo may reject the whole PUT, taking every legal slot change with
        it — and the next run rebuilds the identical body."""
        before = extract_players(REAL_LOCKED)
        starters = [p for p in before if p.position in SLOTS]
        bench = next(p for p in before if p.position == "BN")
        pairs = [(p.position, p.yahoo_id) for p in starters]
        pairs[0] = (pairs[0][0], bench.yahoo_id)  # start a benched player at QB
        with pytest.raises(RosterParseError, match="already started"):
            build_target(before, _requested_slots(make_action(pairs), SLOTS), SLOTS)

    def test_an_open_week_allows_the_same_change(self):
        """The lock guard must not refuse a normal week."""
        before = extract_players(REAL_OPEN)
        starters = [p for p in before if p.position in SLOTS]
        bench = next(p for p in before if p.position == "BN")
        pairs = [(p.position, p.yahoo_id) for p in starters]
        pairs[0] = (pairs[0][0], bench.yahoo_id)
        target = build_target(before, _requested_slots(make_action(pairs), SLOTS), SLOTS)
        assert len(target) == 14


class TestAPartialResponseIsRefused:
    """The internal consistency check compares the body against ITSELF, so a
    response that is a subset parses cleanly and produces a PUT that benches
    everyone it omitted. Yahoo declares the true size alongside the collection."""

    def test_the_declared_count_is_read_from_a_real_response(self):
        data = json.loads(REAL_OPEN)
        attrs = data["fantasy_content"]["team"]["roster"]["players:attributes"]
        assert attrs["count"] == 14

    def test_a_truncated_roster_is_refused(self):
        data = json.loads(REAL_OPEN)
        roster = data["fantasy_content"]["team"]["roster"]
        roster["players"] = roster["players"][:5]  # count still says 14
        with pytest.raises(RosterParseError, match="partial roster"):
            extract_players(json.dumps(data))

    def test_a_response_with_no_declared_count_still_parses(self):
        """Absent is not zero. Skipped rather than guessed at."""
        data = json.loads(REAL_OPEN)
        data["fantasy_content"]["team"]["roster"].pop("players:attributes")
        assert len(extract_players(json.dumps(data))) == 14
