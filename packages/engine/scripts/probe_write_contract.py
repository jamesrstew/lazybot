"""Establish, empirically, what Yahoo will actually accept as a write.

Everything downstream of this script is built on its output, so it is deliberately
the only place in the repo allowed to discover rather than assume. The repo's
recurring failure — see the project's incident notes, every one of the eight corrections — is an
assumption that was never checked against the real page. The 2026-09-13 finding
that killed OAuth writes survives only as prose in five files with no script
behind it. This one leaves a transcript.

WHAT IS UNCERTAIN, precisely:

  Yahoo's OAuth write scope is dead (fspt-w -> invalid_scope). But
  pub-api-rw.fantasysports.yahoo.com/fantasy/v2 — the host Yahoo's own web app
  talks to — serves the same resource tree, authenticates with the browser
  session cookie we already store, and advertises PUT/POST on the roster and
  transaction paths. Every publicly observed capture of that PUT, however,
  carries `<action>start_active_players</action>`, which invokes Yahoo's own
  auto-start heuristic rather than submitting a chosen lineup.

  If per-player position writes work, the bot becomes autonomous.
  If only start_active_players works, this whole path is worth nothing —
  it would replace our optimizer with Yahoo's weakest one. STAGE_SWAP is the
  step that decides, and nothing should be built until it has run.

SAFETY:

  * Stage 3 is a no-op PUT: the roster resubmitted exactly as it already is. It
    exercises the whole write path — cookie auth, crumb, headers, payload shape —
    and becomes the permanent pre-flight write-liveness check.

    Its safety rests entirely on the read being UNDERSTOOD, not merely received.
    Yahoo treats the submitted set as the complete assignment for the week, so a
    slot we failed to parse does not cause a partial write — it benches a real
    player. An earlier version of this script defaulted an unreadable slot to
    "BN", which would have turned the "no-op" into bench-your-whole-team on any
    response shape it did not recognize. That default is gone: an unparseable
    slot, a player count that disagrees with the raw body, or a roster with no
    starters now aborts before anything is sent, and the parsed lineup is printed
    for you to eyeball first. Pass --slots to also assert the lineup matches your
    league's configured starting slots.
  * Stages 4-5 mutate and require --allow-mutating. Stage 4 is reversible and
    prints how to undo it BEFORE it sends anything. Stage 5 drops a player,
    which is NOT reversible once someone else claims him, so it also makes you
    name both player keys explicitly.
  * Timing is the only other real hazard: a roster slot locks once that player's
    game kicks off, so a swap probe mid-Sunday will either fail confusingly or
    touch a live lineup. Run stage 4 Monday through Saturday.
  * The session cookie is a full Yahoo account session, Mail included. It is
    never printed, never written to the transcript, and never included in an
    error — only a fingerprint and the cookie names appear. It is attached
    per-request and redirects are not followed, so it cannot be replayed to a
    host we did not mean to talk to. The CSRF crumb is redacted from the
    transcript for the same reason.

USAGE:

    poetry run python scripts/probe_write_contract.py \
        --league-id <league-id> --team-id <team-id> --week 2 \
        --slots QB RB RB WR WR TE W/R/T K DEF

    # stage 4 is the decisive test, and it changes your roster:
    poetry run python scripts/probe_write_contract.py \
        --league-id <league-id> --team-id <team-id> --week 2 --stage 4 --allow-mutating

Prints the transcript of every request and response; redact before sharing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The parsing and the safety guard live in the executor now, not here. This
# script proved them; `execute/session_write.py` is what runs them in production,
# and importing rather than copying is what keeps the two from drifting — a
# divergence would mean the thing that was validated is not the thing that runs.
from fantasy_bot.execute.session_write import (  # noqa: E402
    CRUMB_URL,
    RW_BASE,
    TIMEOUT,
    RosterParseError,
    RosterSlot,
    assert_safe_to_echo,
    extract_players,
    redact_crumb,
)
from fantasy_bot.yahoo import payloads  # noqa: E402
from fantasy_bot.yahoo.session import SessionStore, YahooSession, parse_capture  # noqa: E402

STAGE_IDENTITY = 0
STAGE_CRUMB = 1
STAGE_READ = 2
STAGE_NOOP_PUT = 3
STAGE_SWAP = 4
STAGE_ADD_DROP = 5
STAGE_WAIVER_CLAIM = 6

MUTATING_STAGES = (STAGE_SWAP, STAGE_ADD_DROP, STAGE_WAIVER_CLAIM)

# Waiver runs are reported in the league's local time, which is how the user reads them.
PACIFIC = ZoneInfo("America/Los_Angeles")


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------


@dataclass
class Step:
    name: str
    method: str
    url: str
    request_body: str | None
    status: int | None
    response_body: str
    verdict: str
    note: str = ""


@dataclass
class Transcript:
    steps: list[Step] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def add(self, step: Step) -> Step:
        self.steps.append(step)
        mark = {"PASS": "ok", "FAIL": "FAILED", "SKIP": "skipped"}.get(step.verdict, step.verdict)
        print(f"  [{mark}] {step.name}: HTTP {step.status}")
        if step.verdict == "FAIL":
            print(f"         {step.response_body[:300]}")
        return step

    def render(self, *, session: YahooSession, args: argparse.Namespace) -> str:
        lines = [
            "# Yahoo write contract — probe transcript",
            "",
            f"Run {time.strftime('%Y-%m-%d %H:%M:%S %Z')} against league "
            f"`{args.league_id}` team `{args.team_id}`, week {args.week}.",
            "",
            "Produced by `scripts/probe_write_contract.py`. This file is evidence, not "
            "documentation — if the behavior changes, re-run the script rather than "
            "editing the file.",
            "",
            "## Session used",
            "",
            "```json",
            json.dumps(session.redacted(), indent=2),
            "```",
            "",
            "## Established facts",
            "",
        ]
        if self.facts:
            for key, value in self.facts.items():
                lines.append(f"- **{key}**: `{value}`")
        else:
            lines.append("_None — the probe did not get far enough._")
        lines += ["", "## Steps", ""]

        for step in self.steps:
            lines += [
                f"### {step.name} — {step.verdict}",
                "",
                f"`{step.method} {step.url}`",
                "",
            ]
            if step.note:
                lines += [step.note, ""]
            if step.request_body:
                lines += ["Request body:", "", "```xml", step.request_body.strip(), "```", ""]
            lines += [
                f"Response (HTTP {step.status}):",
                "",
                "```",
                (step.response_body or "<empty>").strip()[:2000],
                "```",
                "",
            ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class Probe:
    def __init__(self, session: YahooSession, transcript: Transcript) -> None:
        self._session = session
        self._t = transcript
        self._crumb = ""
        # follow_redirects=False deliberately. The cookie here is a full Yahoo
        # account session, Mail included. httpx strips Authorization across a
        # cross-origin redirect but does NOT strip headers set on the client, so
        # a 302 from pub-api-rw to any other host would replay the whole session
        # to it. A redirect is also not a valid answer to an API call — if one
        # shows up, that is a finding, not something to follow silently.
        self._http = httpx.Client(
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

    def _write_url(self, path: str) -> str:
        """A write URL carrying the crumb, percent-encoded.

        Encoding matters: a raw '+' in a crumb decodes to a space server-side
        and would silently invalidate every write.
        """
        return f"{RW_BASE}/{path}?format=json_f&crumb={quote(self._crumb, safe='')}"

    def close(self) -> None:
        self._http.close()

    def _call(
        self,
        name: str,
        method: str,
        url: str,
        *,
        body: str | None = None,
        note: str = "",
        record_headers: tuple[str, ...] = (),
    ) -> Step:
        # The cookie is attached per-request rather than on the client, so it is
        # never carried anywhere the client might be pointed later.
        headers = {"Cookie": self._session.cookie_header}
        if body is not None:
            headers["Content-Type"] = "application/xml"

        # The recorded URL is redacted: the transcript is meant to be committed,
        # and a crumb is a live CSRF token.
        safe_url = redact_crumb(url)
        try:
            response = self._http.request(method, url, content=body, headers=headers)
        except httpx.HTTPError as exc:
            return self._t.add(
                Step(name, method, safe_url, body, None, f"transport error: {exc}", "FAIL", note)
            )

        if response.is_redirect:
            # Not followed on purpose — see the client construction. Record it.
            return self._t.add(
                Step(
                    name,
                    method,
                    safe_url,
                    body,
                    response.status_code,
                    f"redirect to {response.headers.get('location', '?')} — not followed",
                    "FAIL",
                    note + "\n\nA redirect from an API endpoint usually means the session "
                    "is not being accepted.",
                )
            )

        ok = 200 <= response.status_code < 300
        recorded = response.text
        if record_headers:
            # Some answers live in the headers rather than the body — OPTIONS
            # replies with an empty body and puts the verbs in `Allow`. Record
            # them inline so the transcript stays a single readable artifact.
            found = [
                f"{header}: {response.headers[header]}"
                for header in record_headers
                if header in response.headers
            ]
            recorded = "\n".join(found + ["", recorded]) if found else recorded
        return self._t.add(
            Step(
                name,
                method,
                safe_url,
                body,
                response.status_code,
                recorded,
                "PASS" if ok else "FAIL",
                note,
            )
        )

    # -- stage 0 ------------------------------------------------------------

    def game_key(self) -> str | None:
        step = self._call("Resolve NFL game key", "GET", f"{RW_BASE}/game/nfl?format=json_f")
        if step.verdict != "PASS":
            return None
        try:
            key = json.loads(step.response_body)["fantasy_content"]["game"]["game_key"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            step.verdict = "FAIL"
            step.note = f"Could not read game_key: {exc}"
            return None
        self._t.facts["game_key"] = key
        return str(key)

    # -- stage 1 ------------------------------------------------------------

    def crumb(self) -> str:
        """Fetch the CSRF crumb.

        Crumbs rotate far faster than the cookie does, so this is fetched per run
        and never stored. YahooSession.crumb should become a short-TTL cache, not
        a captured field.
        """
        step = self._call("Fetch CSRF crumb", "GET", CRUMB_URL)
        if step.verdict != "PASS":
            return ""
        try:
            value = json.loads(step.response_body)["service"]["crumb"]
        except (json.JSONDecodeError, KeyError, TypeError):
            value = None
        if not value:
            step.verdict = "FAIL"
            step.note = (
                "Crumb came back null, which is what an unauthenticated call returns. "
                "The cookie is probably not being accepted."
            )
            return ""
        self._crumb = str(value)
        self._t.facts["crumb_obtained"] = "yes"
        return self._crumb

    # -- stage 2 ------------------------------------------------------------

    def read_roster(self, team_key: str, week: int) -> list[RosterSlot] | None:
        step = self._call(
            "Read roster from the RW host",
            "GET",
            f"{RW_BASE}/team/{team_key}/roster;week={week}?format=json_f",
            note=(
                "Proves cookie auth works on pub-api-rw for reads, and yields the real "
                "player_key format and selected_position vocabulary. This read is also "
                "what the executor will use for before/after verification — structured "
                "JSON, so the write-critical path stops depending on HTML parsing."
            ),
        )
        if step.verdict != "PASS":
            return None

        try:
            players = extract_players(step.response_body)
        except RosterParseError as exc:
            step.verdict = "FAIL"
            step.note += f"\n\nParse refused: {exc}"
            print(f"         parse refused: {exc}")
            return None

        # Only recorded on the first read, so a post-mutation re-read in stage 4
        # cannot overwrite the evidence the experiment started from.
        self._t.facts.setdefault("roster_size", len(players))
        self._t.facts.setdefault("player_key_example", players[0].player_key)
        self._t.facts.setdefault(
            "slots_in_use", ",".join(sorted({p.position for p in players}))
        )
        return players

    def transaction_contract(self, league_key: str, team_key: str) -> None:
        """Discover the transaction contract without sending a single write.

        This exists because `yahoo/payloads.add_drop` was written from assumption
        and has never had a request sent to it. Its docstring claims a waiver
        claim is an add/drop "with faab_bid set" — but this league has no budget,
        it uses weekly rolling priority, so that builder cannot express this
        league's claim in either mode. Guessing which way to fix it is exactly
        the failure this repo keeps repeating; Yahoo publishes the answer on two
        read-only resources, so we ask it.

        Nothing here mutates. Every body is recorded raw, and the facts below are
        best-effort reads of it — if a key is missing, that is a finding to go
        look at the transcript for, not a default to paper over.
        """
        settings_step = self._call(
            "League settings (waiver rules)",
            "GET",
            f"{RW_BASE}/league/{league_key}/settings?format=json_f",
            note=(
                "Settles the single unknown that decides the claim body: does this "
                "league use FAAB or a rolling waiver priority? `decide/faab.py` is "
                "dead code precisely because the answer is believed to be priority, "
                "but that belief came from reading the settings PAGE in HTML, not "
                "from the resource the write API itself serves."
            ),
        )
        if settings_step.verdict == "PASS":
            for key in (
                "uses_faab",
                "waiver_type",
                "waiver_rule",
                "waiver_time",
                "uses_lock_eliminated_teams",
            ):
                found = _find_key(settings_step.response_body, key)
                if found is not None:
                    self._t.facts[f"settings.{key}"] = found

        team_step = self._call(
            "Team resource (waiver position / budget)",
            "GET",
            f"{RW_BASE}/team/{team_key}?format=json_f",
            note=(
                "Cross-checks the settings answer from the other side. A team in a "
                "priority league carries `waiver_priority`; a team in a FAAB league "
                "carries `faab_balance`. Whichever is present is the one the claim "
                "body has to speak."
            ),
        )
        if team_step.verdict == "PASS":
            for key in ("waiver_priority", "faab_balance", "number_of_moves"):
                found = _find_key(team_step.response_body, key)
                if found is not None:
                    self._t.facts[f"team.{key}"] = found

        self._call(
            "Transactions collection",
            "GET",
            f"{RW_BASE}/league/{league_key}/transactions?format=json_f",
            note=(
                "The read-back shape. A waiver claim is the one write whose success "
                "CANNOT be confirmed by re-reading the roster — Yahoo does not "
                "process claims until the weekly waiver run — so this collection is "
                "the only confirmation a claim can ever have, and the executor has "
                "to be able to find its own pending claim in it."
            ),
        )

        self._call(
            "Transactions: advertised verbs",
            "OPTIONS",
            f"{RW_BASE}/league/{league_key}/transactions?format=json_f",
            note=(
                "Recorded, but do NOT read it as a capability list. Measured "
                "2026-09-16: this endpoint returns `GET, PUT, POST, OPTIONS` for "
                "every path on the host — including `league/{key}/players;status=W`, "
                "where PUT is meaningless. It is a blanket CORS header, not an "
                "advertisement of what the resource supports. Earlier notes in this "
                "repo's write-path notes cite 'advertises PUT/POST on the roster and "
                "transaction paths' as evidence the transport exists; that inference "
                "does not hold, and the roster PUT is known to work because it was "
                "SENT, not because of this header. It also means the absence of "
                "DELETE here is not evidence that cancelling a claim is unsupported."
            ),
            record_headers=("allow", "access-control-allow-methods"),
        )

    def waiver_run_time(self, league_key: str) -> None:
        """Derive when claims actually process, from the league's own history.

        `tuesday-waivers` is scheduled against "Yahoo processes claims Wednesday
        morning", which is prose in the project's incident notes with nothing behind it. Successful
        adds whose `source_type` is `waivers` and which share a timestamp are one
        waiver run, so the league records the answer and we can read it instead of
        believing it.
        """
        step = next(
            (s for s in self._t.steps if s.name == "Transactions collection"), None
        )
        if step is None or step.verdict != "PASS":
            return
        try:
            entries = json.loads(step.response_body)["fantasy_content"]["league"][
                "transactions"
            ]
        except (json.JSONDecodeError, KeyError, TypeError):
            return

        runs: set[int] = set()
        for entry in entries or []:
            transaction = entry.get("transaction", entry)
            if transaction.get("status") != "successful":
                continue
            legs = transaction.get("players") or []
            legs = legs if isinstance(legs, list) else [legs]
            for leg in legs:
                player = leg.get("player", leg)
                data = player.get("transaction_data")
                for item in data if isinstance(data, list) else [data]:
                    if item and item.get("source_type") == "waivers":
                        stamp = transaction.get("timestamp")
                        if stamp:
                            runs.add(int(stamp))

        if not runs:
            self._t.facts["waiver_run_observed"] = "none in the recorded window"
            return
        latest = datetime.fromtimestamp(max(runs), PACIFIC)
        self._t.facts["waiver_run_latest_pt"] = latest.strftime("%A %Y-%m-%d %I:%M:%S %p %Z")
        self._t.facts["waiver_runs_observed"] = len(runs)

    # -- stage 3 ------------------------------------------------------------

    def noop_put(
        self,
        team_key: str,
        week: int,
        players: list[RosterSlot],
        *,
        expected_slots: list[str] | None,
    ) -> bool:
        """Resubmit the roster exactly as it stands.

        The highest-value test here: it drives the complete write path and, IF the
        read was understood, cannot change anything — the state it asks for is the
        state that exists. That "if" is load-bearing, because Yahoo treats the
        submitted set as the complete assignment for the week: a misparsed slot
        does not produce a partial write, it benches a real player. So the read is
        validated before it is echoed, and the roster is printed for the operator
        to eyeball before the first PUT of the session.
        """
        assert_safe_to_echo(players, expected_slots=expected_slots)

        print("  About to resubmit this roster unchanged:")
        for p in sorted(players, key=lambda x: x.position):
            print(f"      {p.position:6} {p.name}  ({p.player_key})")

        body = payloads.roster_lineup(
            [
                payloads.SlotAssignment(player_key=p.player_key, position=p.position)
                for p in players
            ],
            week=week,
        )
        step = self._call(
            "No-op PUT (roster resubmitted unchanged)",
            "PUT",
            self._write_url(f"team/{team_key}/roster"),
            body=body,
            note=(
                "Cannot mutate: every player is assigned the slot they already occupy. "
                "If this passes, the transport is real and this call becomes the "
                "write-liveness pre-flight in the daily session-health job."
            ),
        )
        if step.verdict == "PASS":
            self._t.facts["write_transport"] = "CONFIRMED — cookie + crumb PUT accepted"
        return step.verdict == "PASS"

    # -- stage 4: the decisive one -----------------------------------------

    def per_player_swap(self, team_key: str, week: int, players: list[RosterSlot]) -> bool:
        """Swap a starter and a bench player at the same position.

        THE test. Everything in the plan depends on Yahoo accepting a lineup we
        chose, rather than only accepting `start_active_players` and picking one
        itself. Two payload shapes are tried, because Yahoo's docs use <position>
        for writes and <selected_position> for reads and the write host's
        preference is undocumented.
        """
        pair = _find_swappable_pair(players)
        if pair is None:
            self._t.add(
                Step(
                    "Per-player lineup swap",
                    "PUT",
                    f"{RW_BASE}/team/{team_key}/roster",
                    None,
                    None,
                    "",
                    "SKIP",
                    "No starter/bench pair sharing an eligible slot was found on this "
                    "roster, so the swap could not be constructed. Try another week or "
                    "a roster with a clearer duplicate position.",
                )
            )
            return False

        starter, benched = pair
        swapped = []
        for player in players:
            position = player.position
            if player.player_key == starter.player_key:
                position = "BN"
            elif player.player_key == benched.player_key:
                position = starter.position
            swapped.append(
                payloads.SlotAssignment(player_key=player.player_key, position=position)
            )

        note = (
            f"Benching {starter.name} (`{starter.player_key}`, was "
            f"{starter.position}) and starting {benched.name} "
            f"(`{benched.player_key}`) in its place. **This mutates the league.**"
        )

        # Recorded and printed BEFORE the PUT, unconditionally. If the request
        # lands but the read-back fails or throws, the roster may have changed
        # and the operator still needs to know what to put back — an undo
        # instruction that only appears on the success path is not an undo.
        revert = (
            f"{starter.name} ({starter.player_key}) -> {starter.position}, "
            f"{benched.name} ({benched.player_key}) -> BN"
        )
        self._t.facts["revert_with"] = revert
        print(f"  Roster is about to change. To undo: {revert}")

        body = payloads.roster_lineup(swapped, week=week)
        step = self._call(
            "Per-player lineup swap — <position> form",
            "PUT",
            self._write_url(f"team/{team_key}/roster"),
            body=body,
            note=note + "\n\nThis is the shape `yahoo/payloads.py` already builds.",
        )

        if step.verdict != "PASS":
            alt = body.replace("<position>", "<selected_position>").replace(
                "</position>", "</selected_position>"
            )
            step = self._call(
                "Per-player lineup swap — <selected_position> form",
                "PUT",
                self._write_url(f"team/{team_key}/roster"),
                body=alt,
                note=note + "\n\nFallback shape, tried because the first was rejected.",
            )
            if step.verdict == "PASS":
                self._t.facts["roster_write_element"] = "selected_position"
        else:
            self._t.facts["roster_write_element"] = "position"

        if step.verdict != "PASS":
            self._t.facts["per_player_write"] = (
                "REJECTED — this path cannot express our lineup. STOP AND REASSESS."
            )
            return False

        # A 200 is not proof. Read it back — and check BOTH sides of the swap.
        # Confirming only that the bench player arrived would pass a write that
        # started him without benching anyone, which is a different roster than
        # the one we asked for.
        after = self.read_roster(team_key, week)
        if after is None:
            self._t.facts["per_player_write"] = (
                "ACCEPTED (200) BUT UNVERIFIED — the read-back failed, so the roster "
                "may or may not have changed. Check Yahoo by hand."
            )
            print("  [FAILED] read-back failed; verify the roster in the Yahoo app")
            return False

        by_key = {p.player_key: p.position for p in after}
        arrived = by_key.get(benched.player_key) == starter.position
        vacated = by_key.get(starter.player_key) == "BN"
        confirmed = arrived and vacated

        self._t.facts["per_player_write"] = (
            "CONFIRMED by read-back (both sides)"
            if confirmed
            else f"ACCEPTED (200) BUT NOT REFLECTED — arrived={arrived} vacated={vacated}"
        )
        mark = "ok" if confirmed else "FAILED"
        print(f"  [{mark}] read-back: arrived={arrived} vacated={vacated}")
        print(f"  NOTE: your roster has changed. To undo: {revert}")
        print("        (or just fix it in the Yahoo app — it is one drag.)")
        return confirmed

    # -- stage 5 ------------------------------------------------------------

    def add_drop_probe(self, league_key: str, team_key: str, add_key: str, drop_key: str) -> bool:
        body = payloads.add_drop(
            team_key=team_key, add_player_key=add_key, drop_player_key=drop_key
        )
        step = self._call(
            "Transaction: add/drop",
            "POST",
            self._write_url(f"league/{league_key}/transactions"),
            body=body,
            note=f"Adding `{add_key}`, dropping `{drop_key}`. **This mutates the league.**",
        )
        self._t.facts["transaction_write"] = (
            "accepted" if step.verdict == "PASS" else "REJECTED"
        )
        if step.verdict != "PASS":
            return False

        # A 201 says Yahoo accepted the REQUEST, not that the roster changed.
        # Every other stage in this file confirms by reading state back, and this
        # one used to be the exception — it returned success on the status code
        # alone, which is exactly the "verify by read-back, not by status" rule
        # the rest of the repo is built on.
        after = self._call(
            "Transaction read-back",
            "GET",
            f"{RW_BASE}/team/{team_key}/roster?format=json_f",
            note=(
                "The roster after the transaction. For a FREE AGENT this is the "
                "confirmation; Yahoo applies it immediately. For a WAIVER claim it "
                "will NOT show the player — the claim sits pending until the weekly "
                "run — and the transactions collection is the only confirmation "
                "available. See `add_drop` in yahoo/payloads.py."
            ),
        )
        if after.verdict != "PASS":
            self._t.facts["transaction_readback"] = "UNVERIFIED — read-back failed"
            return False

        try:
            roster = extract_players(after.response_body)
        except RosterParseError as exc:
            self._t.facts["transaction_readback"] = f"UNVERIFIED — {exc}"
            return False

        keys = {p.player_key for p in roster}
        added_ok = add_key in keys
        dropped_ok = drop_key not in keys
        self._t.facts["transaction_readback"] = (
            "CONFIRMED — added player present, dropped player absent"
            if added_ok and dropped_ok
            else (
                f"MISMATCH — added_present={added_ok} dropped_absent={dropped_ok}. "
                "For a waiver claim this is EXPECTED: the claim is pending, not "
                "applied. For a free agent it means the write did not take effect."
            )
        )
        after.note += f"\n\nRead-back: {self._t.facts['transaction_readback']}"
        print(f"         read-back: {self._t.facts['transaction_readback']}")
        return added_ok and dropped_ok


    # -- stage 6 ------------------------------------------------------------

    def waivers_open(self, league_key: str) -> list[dict]:
        """Who is on waivers right now. Empty is a normal answer, not a failure.

        This league places free agents on waivers only when their game kicks off
        (`waiver_rule: gametime`, `waiver_time: 0`), so between the weekly run
        and the next kickoff the pool is genuinely empty and no claim of any
        shape can be made.
        """
        step = self._call(
            "Players on waivers",
            "GET",
            f"{RW_BASE}/league/{league_key}/players;status=W;count=25?format=json_f",
            note=(
                "Read first, so stage 6 refuses on evidence it HAS rather than on "
                "evidence it has not gathered. An empty pool means 'not yet', and "
                "it stops being empty at the next kickoff — a refusal that is "
                "guaranteed to lift, which is the property three earlier guards in "
                "this repo lacked (see the project's incident notes)."
            ),
        )
        if step.verdict != "PASS":
            return []
        try:
            players = json.loads(step.response_body)["fantasy_content"]["league"].get(
                "players"
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            return []
        entries = [e.get("player", e) for e in (players or [])]
        self._t.facts["waiver_pool_size"] = len(entries)
        return entries

    def waiver_claim_probe(
        self,
        league_key: str,
        team_key: str,
        claim_key: str,
        drop_key: str,
    ) -> str:
        """Claim a player who is genuinely ON WAIVERS. Returns the transaction key.

        This is NOT the same experiment as stage 5. That one added a FREE AGENT,
        which Yahoo applies immediately and which reads back on the roster. A
        waiver claim should instead create a transaction that sits **pending**
        until the weekly run, which the roster will NOT show — so the
        transactions collection is the only confirmation it can ever have. That
        difference is what decides whether `executed` can honestly mean anything
        for a WAIVER_CLAIM, so it is measured rather than assumed.
        """
        body = payloads.add_drop(
            team_key=team_key, add_player_key=claim_key, drop_player_key=drop_key
        )
        step = self._call(
            "Transaction: waiver claim",
            "POST",
            self._write_url(f"league/{league_key}/transactions"),
            body=body,
            note=(
                f"Claiming `{claim_key}` off WAIVERS, dropping `{drop_key}`. "
                "**This mutates the league.** Sent with the same add/drop body stage "
                "5 proved, and with NO faab_bid: this league has no budget "
                "(`uses_faab = '0'`). If Yahoo requires a distinct `<type>waiver</type>` "
                "for a claim, this is where that shows up — the request is not "
                "assumed to match, it is tried and recorded."
            ),
        )
        self._t.facts["waiver_claim_write"] = (
            "accepted" if step.verdict == "PASS" else "REJECTED"
        )
        if step.verdict != "PASS":
            return ""

        # Confirmation, and note WHICH read confirms it. The roster cannot.
        roster_step = self._call(
            "Waiver claim: roster read-back",
            "GET",
            f"{RW_BASE}/team/{team_key}/roster?format=json_f",
            note=(
                "Expected NOT to contain the claimed player. A claim is not an "
                "acquisition; if he appears here, Yahoo treated this as an immediate "
                "add and the player was not really on waivers."
            ),
        )
        applied_now = False
        if roster_step.verdict == "PASS":
            try:
                applied_now = claim_key in {
                    p.player_key for p in extract_players(roster_step.response_body)
                }
            except RosterParseError:
                applied_now = False
        self._t.facts["waiver_claim_applied_immediately"] = "yes" if applied_now else "no"

        # The collection matters, and getting it wrong is not cosmetic.
        #
        # A pending claim is NOT in `league/{key}/transactions`, and NOT in
        # `team/{team_key}/transactions` — both list only completed moves. It is
        # visible only with BOTH a team_key and type=waiver; `;type=waiver`
        # alone answers 400. An earlier version of this method read the plain
        # league collection, found an OLD transaction that happened to name the
        # same player, and reported ITS status. So it announced `successful` for
        # a claim that was actually `pending` — a false confirmation, which is
        # the failure this repo rates worst, produced by the code written to
        # prevent it.
        tx_step = self._call(
            "Waiver claim: pending-claim read-back",
            "GET",
            f"{RW_BASE}/league/{league_key}/transactions"
            f";team_key={team_key};type=waiver?format=json_f",
            note=(
                "The only confirmation a pending claim can have. Scoped to this team "
                "AND type=waiver, because that is the one query that returns pending "
                "claims — measured 2026-09-18."
            ),
        )
        key, status = _find_transaction_for(tx_step.response_body, claim_key)
        self._t.facts["waiver_claim_transaction"] = key or "NOT FOUND"
        self._t.facts["waiver_claim_status"] = status or "unknown"
        print(f"         claim transaction: {key or 'NOT FOUND'} status={status!r}")
        print(f"         applied immediately: {'yes' if applied_now else 'no'}")
        return key

    def cancel_claim_probe(self, claim_key: str, league_key: str, team_key: str) -> None:
        """Retract a pending claim. DELETE, proved against the real league.

        This is what makes D4's veto window mean something for a claim: a veto
        arriving after the worker has submitted can still STOP the move rather
        than only explain it.

        `claim_key` must be the pending claim's own key — the
        `{league_key}.w.c.{team}_{add}_{drop}` form, not a `.tr.N` transaction
        id. Pointing this at a completed `.tr.N` earns
        "Unsupported transaction type specified by key ...", which is how the
        first version of this method failed.
        """
        step = self._call(
            "Cancel claim: DELETE",
            "DELETE",
            self._write_url(f"transaction/{claim_key}"),
            note=(
                "Measured 2026-09-18: returns **HTTP 204** and the claim disappears "
                "from the pending collection. No body, no PUT fallback needed."
            ),
        )
        if step.verdict != "PASS":
            self._t.facts["waiver_claim_cancel"] = "REFUSED — cancel by hand in Yahoo"
            print("         cancel: REFUSED — cancel it by hand in the Yahoo app")
            return

        # Confirm by read-back rather than by the 204, same as everywhere else.
        after = self._call(
            "Cancel claim: read-back",
            "GET",
            f"{RW_BASE}/league/{league_key}/transactions"
            f";team_key={team_key};type=waiver?format=json_f",
            note="The claim should be gone from the pending collection.",
        )
        gone = _find_transaction_for(after.response_body, claim_key.split("_")[-2])[0] == ""
        self._t.facts["waiver_claim_cancel"] = (
            "DELETE accepted (204), confirmed gone"
            if gone
            else "DELETE accepted but the claim is STILL PENDING — check Yahoo"
        )
        print(f"         cancel: {self._t.facts['waiver_claim_cancel']}")


# ---------------------------------------------------------------------------
# Probe-only helpers
# ---------------------------------------------------------------------------


def _find_transaction_for(raw: str, player_key: str) -> tuple[str, str]:
    """The transaction naming this player, and its status, from the collection."""
    try:
        entries = json.loads(raw)["fantasy_content"]["league"]["transactions"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return "", ""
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


def _find_key(raw: str, key: str) -> Any | None:
    """First value for `key` anywhere in a JSON document, or None.

    `format=json_f` is flat but still nests, and the exact path to a settings
    field is not something this script should claim to know in advance — that
    would be assuming the shape it was written to discover. Searching by key and
    recording what came back keeps the finding honest.
    """
    try:
        document = json.loads(raw)
    except json.JSONDecodeError:
        return None

    stack: list[Any] = [document]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if key in node:
                return node[key]
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return None


def _find_swappable_pair(players: list[RosterSlot]) -> tuple[RosterSlot, RosterSlot] | None:
    """A starter and a benched player who are genuinely eligible to trade places.

    Eligibility is checked against the player's own `eligible_positions`, not
    against the slot they happen to sit in. An earlier version compared
    `candidate["position"]` — which is always "BN" for a bench player — and so
    would happily propose starting a defense at QB. Yahoo rejects that with a
    4xx, and stage 4 would have reported "per-player writes do not work on this
    host" and killed the project over its own bug.
    """
    benched = [p for p in players if p.position == "BN"]
    starters = [p for p in players if p.is_starting]
    for starter in starters:
        for candidate in benched:
            if starter.position in candidate.eligible:
                return starter, candidate
    return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _load_session(args: argparse.Namespace) -> YahooSession | None:
    if args.curl_file:
        cookie, ua = parse_capture(Path(args.curl_file).read_text())
        if not cookie:
            print("No cookies found in that capture.", file=sys.stderr)
            return None
        return YahooSession(cookie_header=cookie, user_agent=ua, captured_at=time.time())

    data_dir = args.data_dir or os.environ.get("DATA_DIR", "/data")
    return SessionStore(Path(data_dir) / "yahoo_session.json").load()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--league-id", required=True, help="Numeric league id, e.g. 123456")
    parser.add_argument("--team-id", required=True, help="Your team number within the league")
    parser.add_argument("--week", type=int, required=True)
    parser.add_argument(
        "--stage",
        type=int,
        default=STAGE_NOOP_PUT,
        choices=range(STAGE_IDENTITY, STAGE_WAIVER_CLAIM + 1),
        help="Highest stage to run",
    )
    parser.add_argument(
        "--allow-mutating", action="store_true", help="Permit stages 4-6"
    )
    parser.add_argument(
        "--skip-swap",
        action="store_true",
        help=(
            "Run stage 5 without re-running the stage 4 lineup swap. The stages are "
            "cumulative, so without this, probing a transaction also mutates the live "
            "lineup — which stage 4 already proved on 2026-09-14 and which nothing "
            "auto-reverts."
        ),
    )
    parser.add_argument("--data-dir", default="")
    parser.add_argument(
        "--curl-file", default="", help="A 'Copy as cURL' paste, instead of the stored session"
    )
    parser.add_argument(
        "--slots",
        nargs="*",
        default=[],
        help="League starting slots, e.g. --slots QB RB RB WR WR TE W/R/T K DEF. "
             "When given, the parsed lineup must match before any PUT is sent.",
    )
    parser.add_argument(
        "--claim-player-key", default="", help="Stage 6: player to claim off waivers"
    )
    parser.add_argument(
        "--claim-drop-key", default="", help="Stage 6: player to drop for the claim"
    )
    parser.add_argument(
        "--cancel-after",
        action="store_true",
        help=(
            "Stage 6: retract the claim once it has been verified. Leaves the league "
            "as it was found, and is how this stage stays reversible."
        ),
    )
    parser.add_argument("--add-player-key", default="", help="Stage 5: player to add")
    parser.add_argument("--drop-player-key", default="", help="Stage 5: player to drop")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[3] / "docs" / "yahoo-write-contract.md"),
        help="Where to write the transcript (default: the repo's docs/)",
    )
    args = parser.parse_args()

    # >=, not `in`: `--stage 6` used to satisfy no early-return and run every
    # stage, mutations included, while slipping past a membership test.
    if args.stage >= min(MUTATING_STAGES) and not args.allow_mutating:
        print(
            f"Stage {args.stage} changes your roster for week {args.week}. Re-run with "
            "--allow-mutating if you mean it. Stage 4 is reversible and prints how; "
            "stage 5 drops a player, which is not; stage 6 creates a PENDING claim, "
            "which is reversible until the weekly waiver run and immediately with "
            "--cancel-after.",
            file=sys.stderr,
        )
        return 2

    session = _load_session(args)
    if session is None:
        print(
            "No Yahoo session available. Capture one at /admin/session/form, or pass "
            "--curl-file with a 'Copy as cURL' paste.",
            file=sys.stderr,
        )
        return 2

    print(f"Session: {json.dumps(session.redacted())}")
    transcript = Transcript()
    probe = Probe(session, transcript)
    ok = True

    try:
        print("\nStage 0 — identity")
        game_key = probe.game_key()
        if game_key is None:
            return _finish(transcript, session, args, ok=False)
        league_key = f"{game_key}.l.{args.league_id}"
        team_key = f"{league_key}.t.{args.team_id}"
        transcript.facts["league_key"] = league_key
        transcript.facts["team_key"] = team_key
        print(f"  game_key={game_key} team_key={team_key}")
        if args.stage <= STAGE_IDENTITY:
            return _finish(transcript, session, args, ok=True)

        print("\nStage 1 — CSRF crumb")
        if not probe.crumb():
            return _finish(transcript, session, args, ok=False)
        if args.stage <= STAGE_CRUMB:
            return _finish(transcript, session, args, ok=True)

        print("\nStage 2 — roster read on the RW host")
        players = probe.read_roster(team_key, args.week)
        if players is None:
            return _finish(transcript, session, args, ok=False)

        print("\nStage 2 — transaction contract discovery (read-only)")
        probe.transaction_contract(league_key, team_key)
        probe.waiver_run_time(league_key)

        if args.stage <= STAGE_READ:
            return _finish(transcript, session, args, ok=True)

        print("\nStage 3 — no-op PUT (changes nothing)")
        if not probe.noop_put(
            team_key, args.week, players, expected_slots=args.slots or None
        ):
            print(
                "\nThe no-op PUT was rejected. The write transport does not work as "
                "assumed — stop here and reassess rather than building on it."
            )
            return _finish(transcript, session, args, ok=False)
        if args.stage <= STAGE_NOOP_PUT:
            return _finish(transcript, session, args, ok=True)

        if args.skip_swap:
            # Stage 4 already ran, on 2026-09-14, and its result is recorded in
            # AGENTS.md ("How lazybot talks to Yahoo"): per-player writes work, confirmed by
            # read-back on both sides. Re-running it is not free — it leaves the
            # lineup swapped until someone reverts by hand, and the stages are
            # cumulative, so reaching stage 5 would otherwise mean mutating a
            # live lineup to test something unrelated to it.
            print("\nStage 4 — SKIPPED (--skip-swap); already proved 2026-09-14")
            transcript.facts["stage_4"] = "skipped; see the 2026-09-14 transcript"
        elif not probe.per_player_swap(team_key, args.week, players):
            print(
                "\nPer-player writes do not work on this host. That means the path can "
                "only trigger Yahoo's own auto-start heuristic, which is strictly worse "
                "than the advisory product. STOP — do not build the executor."
            )
            return _finish(transcript, session, args, ok=False)

        if args.stage <= STAGE_SWAP:
            return _finish(transcript, session, args, ok=True)

        print("\nStage 5 — add/drop transaction")
        if not (args.add_player_key and args.drop_player_key):
            print("  skipped: pass --add-player-key and --drop-player-key to run this")
        else:
            ok = probe.add_drop_probe(
                league_key, team_key, args.add_player_key, args.drop_player_key
            )
        if args.stage <= STAGE_ADD_DROP:
            return _finish(transcript, session, args, ok=ok)

        print("\nStage 6 — waiver claim  [the pending-claim path]")
        pool = probe.waivers_open(league_key)
        if not pool:
            print(
                "  REFUSED: nobody is on waivers right now, so no claim of any shape "
                "can be made.\n"
                "  This league puts free agents on waivers only when their game kicks "
                "off (waiver_rule=gametime), so the pool fills at the next kickoff and "
                "empties at the weekly run. Re-run after a game has started."
            )
            return _finish(transcript, session, args, ok=False)

        on_waivers = {p.get("player_key") for p in pool}
        print(f"  {len(pool)} player(s) on waivers")
        if not args.claim_player_key:
            print("  skipped: pass --claim-player-key (and --claim-drop-key) to claim.")
            print("  Currently claimable:")
            for entry in pool[:10]:
                name = (entry.get("name") or {}).get("full")
                print(f"    {entry.get('player_key'):16} {name}")
            return _finish(transcript, session, args, ok=True)

        if args.claim_player_key not in on_waivers:
            # The whole point of this stage is that the target is ON WAIVERS. A
            # free agent would silently reproduce stage 5 and teach nothing.
            print(
                f"  REFUSED: {args.claim_player_key} is not on waivers. Claiming a free "
                "agent is stage 5 and is applied immediately — it would not exercise "
                "the pending path this stage exists to measure."
            )
            return _finish(transcript, session, args, ok=False)
        if not args.claim_drop_key:
            print("  REFUSED: --claim-drop-key is required; the roster is full.")
            return _finish(transcript, session, args, ok=False)

        transaction_key = probe.waiver_claim_probe(
            league_key, team_key, args.claim_player_key, args.claim_drop_key
        )
        ok = bool(transaction_key)
        if ok and args.cancel_after:
            probe.cancel_claim_probe(transaction_key, league_key, team_key)
        elif ok:
            print(
                f"\n  A PENDING CLAIM IS NOW LIVE: {transaction_key}\n"
                "  It processes at the next weekly waiver run unless cancelled. Re-run "
                "with --cancel-after, or cancel it in the Yahoo app."
            )
        return _finish(transcript, session, args, ok=ok)
    except RosterParseError as exc:
        # The roster could not be understood, so nothing was sent. This is the
        # guard that keeps a "no-op" PUT from benching a real player, and hitting
        # it means the response shape needs handling — not that the probe failed.
        print(f"\nRefused to send anything: {exc}", file=sys.stderr)
        print(
            "Nothing was written to Yahoo. Paste the raw response from the "
            "transcript and teach extract_players() in execute/session_write.py "
            "the shape it found.",
            file=sys.stderr,
        )
        return _finish(transcript, session, args, ok=False)
    finally:
        probe.close()


def _finish(
    transcript: Transcript, session: YahooSession, args: argparse.Namespace, *, ok: bool
) -> int:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(transcript.render(session=session, args=args))
    print(f"\nTranscript written to {out}")
    print("Established facts:")
    for key, value in transcript.facts.items():
        print(f"  {key}: {value}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
