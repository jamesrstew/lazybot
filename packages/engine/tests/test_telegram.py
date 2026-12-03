"""Telegram is how decisions reach the user while Yahoo write access is gone, so a
dropped message is a missed lineup. The failure paths matter as much as delivery."""

from __future__ import annotations

import httpx
import pytest
import respx

from fantasy_bot.config import Settings
from fantasy_bot.notify.telegram import Level, TelegramNotifier, redact_token

TOKEN = "123:ABC"
CHAT = "999"
BASE = f"https://api.telegram.org/bot{TOKEN}"


def notifier(**overrides) -> TelegramNotifier:
    return TelegramNotifier(
        Settings(telegram_bot_token=TOKEN, telegram_chat_id=CHAT, **overrides)
    )


class TestConfiguration:
    def test_unconfigured_reports_rather_than_raising(self):
        result = TelegramNotifier(Settings(telegram_bot_token="", telegram_chat_id="")).send(
            "t", "b"
        )
        assert not result.delivered
        assert "not configured" in result.detail


class TestVerify:
    @respx.mock
    def test_detects_a_dead_token_before_work_starts(self):
        """A dead token once let an HTTP 401 pass inside a green run and masked a
        two-week outage in belief-systems. Verify runs first for that reason."""
        respx.get(f"{BASE}/getMe").mock(return_value=httpx.Response(401))
        result = notifier().verify()
        assert not result.delivered
        assert "401" in result.detail

    @respx.mock
    def test_detects_an_unreachable_chat(self):
        respx.get(f"{BASE}/getMe").mock(return_value=httpx.Response(200, json={"ok": True}))
        respx.get(f"{BASE}/getChat").mock(return_value=httpx.Response(400))
        result = notifier().verify()
        assert not result.delivered
        assert "has the chat been started" in result.detail

    @respx.mock
    def test_passes_when_both_are_live(self):
        respx.get(f"{BASE}/getMe").mock(return_value=httpx.Response(200, json={"ok": True}))
        respx.get(f"{BASE}/getChat").mock(return_value=httpx.Response(200, json={"ok": True}))
        assert notifier().verify().delivered


class TestSend:
    @respx.mock
    def test_sends_plain_text_with_no_parse_mode(self):
        """Player names carry apostrophes and periods (Ja'Marr Chase, T.J.
        Hockenson). With parse_mode set, Telegram rejects the whole message."""
        route = respx.post(f"{BASE}/sendMessage").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        assert notifier().send("Lineup", "Start Ja'Marr Chase & T.J. Hockenson").delivered
        sent = dict(httpx.QueryParams(route.calls[0].request.content.decode()))
        assert "parse_mode" not in sent
        assert "Ja'Marr Chase" in sent["text"]

    @respx.mock
    def test_truncates_over_the_telegram_limit_but_keeps_the_title(self):
        route = respx.post(f"{BASE}/sendMessage").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        notifier().send("Critical lineup change", "x" * 9000)
        text = dict(httpx.QueryParams(route.calls[0].request.content.decode()))["text"]
        assert len(text) <= 4096
        assert "Critical lineup change" in text
        assert "[truncated]" in text

    @respx.mock
    def test_transport_failure_is_reported_not_raised(self):
        """A failed alert must not take down the job it was reporting on."""
        respx.post(f"{BASE}/sendMessage").mock(side_effect=httpx.ConnectError("down"))
        result = notifier().send("t", "b")
        assert not result.delivered
        assert "transport error" in result.detail

    @respx.mock
    def test_non_200_is_reported(self):
        respx.post(f"{BASE}/sendMessage").mock(return_value=httpx.Response(429))
        assert not notifier().send("t", "b").delivered

    @respx.mock
    @pytest.mark.parametrize(
        ("level", "marker"),
        [(Level.INFO, ""), (Level.WARNING, "[!] "), (Level.CRITICAL, "[ALERT] ")],
    )
    def test_level_prefixes_the_title(self, level, marker):
        route = respx.post(f"{BASE}/sendMessage").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        notifier().send("Something", "body", level)
        text = dict(httpx.QueryParams(route.calls[0].request.content.decode()))["text"]
        assert text.startswith(f"{marker}Something")


class TestTheBotTokenNeverEscapes:
    """The token sits in the request PATH, so any exception string carrying the
    URL carries the token. Those strings reach ExecutionResult.detail, which
    proposals.record_result persists into proposed_action.error -- a column that
    outlives log rotation and appears in every future audit query."""

    def test_a_token_in_an_exception_string_is_redacted(self):
        leaked = (
            "Invalid URL 'https://api.telegram.org/bot123456789:AAH-REAL-TOKEN/"
            "sendMessage'"
        )
        cleaned = redact_token(leaked)
        assert "AAH-REAL-TOKEN" not in cleaned
        assert "123456789" not in cleaned
        assert "/bot<redacted>" in cleaned

    def test_ordinary_text_is_untouched(self):
        assert redact_token("telegram returned 429") == "telegram returned 429"

    def test_none_and_empty_are_safe(self):
        assert redact_token("") == ""
        assert redact_token(None) == ""
