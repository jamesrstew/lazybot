"""Telegram delivery.

While Yahoo write access is unavailable this is not a side channel — it is how
the bot's decisions reach the user at all. A dropped message is a missed lineup, so
the failure modes matter as much as the happy path.

Two behaviors are lifted directly from the newsletter pipeline in
belief-systems, both of which were learned the hard way there:

  * Validate the token *before* doing the work. A dead token there let an HTTP
    401 pass inside a green run and masked a two-week outage.
  * Send plain text, never parse_mode. HTML/Markdown parse errors on unexpected
    characters in a payload silently reject the message, and player names are
    full of apostrophes and periods.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

import httpx
import structlog

from fantasy_bot.config import Settings

log = structlog.get_logger(__name__)

API_BASE = "https://api.telegram.org"
TIMEOUT_SECONDS = 15.0

# Telegram hard-rejects messages over 4096 characters.
MAX_MESSAGE_CHARS = 4096


class Level(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


_PREFIX = {Level.INFO: "", Level.WARNING: "[!] ", Level.CRITICAL: "[ALERT] "}


class TelegramNotConfiguredError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SendResult:
    delivered: bool
    detail: str = ""


# The bot token sits in the request PATH (`/bot{token}/sendMessage`), so any
# exception string that includes the URL carries the token with it. Most httpx
# errors omit it, but InvalidURL, UnsupportedProtocol and TooManyRedirects do
# not — and those strings reach `ExecutionResult.detail`, which
# `proposals.record_result` persists into `proposed_action.error`.
#
# A token in a database column outlives log rotation and shows up in every
# future query against the audit trail. Low probability, permanent
# consequence, one regex.
_TOKEN_RE = re.compile(r"/bot\d+:[\w-]+")


def redact_token(text: str) -> str:
    """Strip a Telegram bot token out of anything bound for a log or a column."""
    return _TOKEN_RE.sub("/bot<redacted>", text or "")


class TelegramNotifier:
    def __init__(self, settings: Settings) -> None:
        self._token = settings.telegram_bot_token.get_secret_value()
        self._chat_id = settings.telegram_chat_id

    @property
    def configured(self) -> bool:
        return bool(self._token and self._chat_id)

    def verify(self) -> SendResult:
        """Confirm the token is live and the chat is reachable.

        Called at the top of any job that will need to report, so a dead token
        fails loudly and early instead of swallowing the result at the end.
        """
        if not self._token:
            return SendResult(False, "TELEGRAM_BOT_TOKEN is not set")
        if not self._chat_id:
            return SendResult(False, "TELEGRAM_CHAT_ID is not set")
        try:
            with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
                me = client.get(f"{API_BASE}/bot{self._token}/getMe")
                if me.status_code != 200:
                    return SendResult(False, f"getMe returned {me.status_code}")
                chat = client.get(
                    f"{API_BASE}/bot{self._token}/getChat", params={"chat_id": self._chat_id}
                )
                if chat.status_code != 200:
                    return SendResult(
                        False,
                        f"getChat returned {chat.status_code} — has the chat been "
                        "started with the bot?",
                    )
        except httpx.HTTPError as exc:
            return SendResult(False, redact_token(f"transport error: {exc}"))
        return SendResult(True, "token and chat verified")

    def send(self, title: str, body: str, level: Level = Level.INFO) -> SendResult:
        """Deliver a message. Never raises — a failed alert is reported, not thrown,
        so it cannot take down the job whose result it was trying to report."""
        if not self.configured:
            log.warning("telegram.not_configured", title=title)
            return SendResult(False, "telegram is not configured")

        text = f"{_PREFIX[level]}{title}\n\n{body}"
        if len(text) > MAX_MESSAGE_CHARS:
            # Truncate the body, never the title — the title says what happened.
            keep = MAX_MESSAGE_CHARS - len(title) - 40
            text = f"{_PREFIX[level]}{title}\n\n{body[:keep]}\n\n[truncated]"

        try:
            with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
                response = client.post(
                    f"{API_BASE}/bot{self._token}/sendMessage",
                    # No parse_mode: player names carry apostrophes and periods
                    # that make HTML/Markdown parsing reject the whole message.
                    data={
                        "chat_id": self._chat_id,
                        "text": text,
                        "disable_web_page_preview": True,
                    },
                )
        except httpx.HTTPError as exc:
            log.error("telegram.send_failed", title=title, error=redact_token(str(exc)))
            return SendResult(False, redact_token(f"transport error: {exc}"))

        if response.status_code != 200:
            log.error(
                "telegram.send_rejected",
                title=title,
                status=response.status_code,
                body=response.text[:200],
            )
            return SendResult(False, f"telegram returned {response.status_code}")

        log.info("telegram.sent", title=title, level=level)
        return SendResult(True)
