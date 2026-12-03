"""Session capture tests.

The paste path is exercised hard because the input comes from a human copying a
value out of devtools under time pressure, and because the most likely mistake
(using copy(document.cookie), which silently omits HttpOnly cookies) produces a
string that looks entirely plausible.
"""

from __future__ import annotations

import time

from fantasy_bot.yahoo.session import (
    SessionStore,
    YahooSession,
    parse_cookie_header,
    validate_capture,
)

REAL_SHAPE = (
    "B=abc123def456; A1=d=AQABBLongOpaqueValueGoesHere1234567890abcdefghij&S=AQAAA; "
    "A3=d=AQABBAnotherOpaqueValue0987654321zyxwvu&S=AQAAA; A1S=d=AQABBmore; "
    "T=z=abcd&sk=DAAxyz&ks=EAA123&kt=EAA&ku=EAA&d=XNL; Y=v=1&n=abc&l=xyz; "
    "GUC=AQABBgFm; F=d=somevalue" + "x" * 60
)


class TestParsing:
    def test_strips_the_cookie_prefix_devtools_includes(self):
        parsed = parse_cookie_header(f"Cookie: {REAL_SHAPE}")
        assert not parsed.lower().startswith("cookie")
        assert "A1=" in parsed

    def test_rejoins_a_header_devtools_wrapped_across_lines(self):
        wrapped = "Cookie: B=abc123;\n  A1=d=AQABBvalue;\n  A3=d=AQABBother"
        parsed = parse_cookie_header(wrapped)
        assert "\n" not in parsed
        assert parsed.count(";") == 2

    def test_drops_empty_fragments(self):
        assert parse_cookie_header("A1=x; ; ;A3=y") == "A1=x; A3=y"

    def test_handles_values_containing_equals_signs(self):
        # Yahoo values are base64-ish and routinely contain '='.
        parsed = parse_cookie_header("A1=d=AQABB&S=AQAAA; A3=v=1")
        assert "A1=d=AQABB&S=AQAAA" in parsed


class TestValidation:
    def test_accepts_a_realistic_capture(self):
        assert validate_capture(parse_cookie_header(REAL_SHAPE)) == []

    def test_accepts_the_classic_ty_regime(self):
        """Observed on a live 2026 account: T/Y present, no A1/A3 at all. An
        earlier validator required A1/A3 and would have rejected a working
        session."""
        classic = (
            "T=af=JnRzPTE3ODkzMzk2&d=bnMBeWFob28BZwFVUlhPVEpBRVZS" + "x" * 300
            + "; Y=v=1&n=2t2i5fjej0o59&l=29j0713jsf7ap0&p=n2tvvvv00000000&r=1fl&intl=us"
            "; OTH=v=2&s=0&d=eyJraWQiOiIwIn0; GUC=AQEACAJqqHhq4EIZ2QPv"
            "; SPT=d=shVmrFZQuyTdGsZ4; PH=l=en-US"
        )
        assert validate_capture(parse_cookie_header(classic)) == []

    def test_catches_the_document_cookie_mistake(self):
        """document.cookie cannot see HttpOnly A1/A3, so it yields a long,
        healthy-looking string that will never authenticate. This is the single
        most likely capture error and the message must name the fix."""
        js_visible = "B=abc123; GUC=AQABBgFm; F=d=someval; " + "PH=l=en-US; " * 20
        problems = validate_capture(parse_cookie_header(js_visible))
        assert problems
        assert "T+Y" in problems[0] and "A1+A3" in problems[0]
        assert "Copy as cURL" in problems[0]

    def test_flags_a_truncated_paste(self):
        problems = validate_capture(parse_cookie_header("T=short; Y=alsoshort"))
        assert any("truncated" in p for p in problems)

    def test_rejects_empty(self):
        assert validate_capture(parse_cookie_header("   ")) != []


class TestRedaction:
    """The cookie is a full Yahoo account session. It must never leak."""

    def _session(self) -> YahooSession:
        return YahooSession(
            cookie_header=parse_cookie_header(REAL_SHAPE),
            user_agent="Mozilla/5.0 Chrome/128",
            captured_at=time.time(),
        )

    def test_redacted_view_contains_no_cookie_values(self):
        session = self._session()
        rendered = str(session.redacted())
        assert "AQABBLongOpaqueValueGoesHere" not in rendered
        assert "abc123def456" not in rendered

    def test_redacted_view_is_still_useful_for_debugging(self):
        view = self._session().redacted()
        assert "A1" in view["cookie_names"] and "A3" in view["cookie_names"]
        assert view["cookie_length"] > 200
        assert len(view["fingerprint"]) == 8

    def test_fingerprint_distinguishes_sessions_without_revealing_them(self):
        a = self._session()
        b = YahooSession(cookie_header="A1=different; A3=other", user_agent="x", captured_at=0)
        assert a.fingerprint != b.fingerprint
        assert a.cookie_header not in a.fingerprint


class TestStore:
    def test_round_trips(self, tmp_path):
        store = SessionStore(tmp_path / "s.json")
        original = YahooSession("A1=x; A3=y", "UA", time.time(), crumb="abc")
        store.save(original)
        loaded = store.load()
        assert loaded == original

    def test_written_owner_only(self, tmp_path):
        path = tmp_path / "s.json"
        SessionStore(path).save(YahooSession("A1=x", "UA", time.time()))
        assert oct(path.stat().st_mode)[-3:] == "600"

    def test_missing_file_returns_none_rather_than_raising(self, tmp_path):
        assert SessionStore(tmp_path / "nope.json").load() is None

    def test_corrupt_file_returns_none_rather_than_raising(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text("{ not json")
        assert SessionStore(path).load() is None

    def test_staleness_is_reported(self, tmp_path):
        old = YahooSession("A1=x", "UA", time.time() - 30 * 24 * 3600)
        assert old.is_stale
        assert not YahooSession("A1=x", "UA", time.time()).is_stale

    def test_a_recently_verified_session_is_not_stale_however_old_the_paste(self):
        # Production on 2026-10-14: captured 13 days earlier, verified by the
        # keepalive hours ago, and the watchdog paged "stale" anyway.
        now = time.time()
        session = YahooSession(
            "A1=x", "UA", now - 13 * 24 * 3600, verified_at=now - 2 * 3600
        )
        assert not session.is_stale

    def test_a_verified_session_goes_stale_when_verification_stops(self):
        # A keepalive that stopped running must still page, even for a young paste.
        now = time.time()
        session = YahooSession("A1=x", "UA", now - 3600, verified_at=now - 13 * 3600)
        assert session.is_stale
