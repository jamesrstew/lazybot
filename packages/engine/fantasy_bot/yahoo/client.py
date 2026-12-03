"""Typed HTTP client for the Yahoo Fantasy Sports API.

Reads return parsed XML (xmltodict). Yahoo's JSON mode exists but flattens
collections into integer-keyed objects, which is materially harder to parse
correctly than the XML it is generated from.

Writes are hard-gated on Settings.writes_allowed. That gate is redundant with the
one in execute/ and deliberately so: an accidental import of this client from a
notebook or a test must not be able to touch the real league.
"""

from __future__ import annotations

from typing import Any, Literal

import httpx
import structlog
import xmltodict
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from fantasy_bot.config import Settings
from fantasy_bot.yahoo.oauth import YahooAuth

log = structlog.get_logger(__name__)

BASE_URL = "https://fantasysports.yahooapis.com/fantasy/v2"

# NFL game key changes each season; resolved at runtime via /game/nfl.
GAME_CODE = "nfl"


class YahooWriteBlockedError(RuntimeError):
    """A write was attempted while BOT_ENABLED=false or BOT_DRY_RUN=true."""


class YahooAPIError(RuntimeError):
    def __init__(self, status: int, body: str, url: str) -> None:
        super().__init__(f"Yahoo {status} on {url}: {body[:400]}")
        self.status = status
        self.body = body
        self.url = url


def _is_retryable(exc: BaseException) -> bool:
    """Transient only. A 4xx is a bug in our request, not something to hammer."""
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, YahooAPIError) and exc.status in (429, 500, 502, 503, 504)


class YahooClient:
    def __init__(self, settings: Settings, auth: YahooAuth) -> None:
        self._settings = settings
        self._auth = auth
        self._http = httpx.Client(timeout=30.0, follow_redirects=True)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> YahooClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- reads ------------------------------------------------------------

    def get(self, path: str, **params: Any) -> dict:
        """GET a Yahoo resource. `path` is relative, e.g. 'league/461.l.123/settings'."""
        return self._request_with_retry("GET", path, params=params)

    # ---- writes -----------------------------------------------------------
    #
    # Writes get ONE attempt. Never a retry, not even on a 503 or a timeout.
    #
    # Retrying a read costs a round trip. Retrying a write risks doing the thing
    # twice: a 503 or a read timeout *after* Yahoo accepted the transaction is
    # the canonical "did it land?" case, and re-POSTing a waiver claim there is
    # exactly the second claim D3 exists to prevent. The unique constraint on
    # proposed_action does not help — it guards against a second row, not a
    # second HTTP request from one row.
    #
    # AGENTS.md: "Yahoo write returns non-2xx -> do not retry blindly. Log,
    # alert, leave the row failed, and let the next scheduled run reconsider from
    # current state." Reconsidering from a fresh read is always safe; resending
    # is not.

    def put(self, path: str, xml_body: str) -> dict:
        """PUT — used for roster (lineup) changes and editing pending claims."""
        self._assert_writes_allowed(path)
        return self._request("PUT", path, content=xml_body)

    def post(self, path: str, xml_body: str) -> dict:
        """POST — used for transactions: add, drop, add/drop, waiver claim, trade."""
        self._assert_writes_allowed(path)
        return self._request("POST", path, content=xml_body)

    def _assert_writes_allowed(self, path: str) -> None:
        if not self._settings.writes_allowed:
            raise YahooWriteBlockedError(
                f"Refusing write to {path}: BOT_ENABLED="
                f"{self._settings.bot_enabled} BOT_DRY_RUN={self._settings.bot_dry_run}"
            )

    # ---- transport --------------------------------------------------------

    # Retry wraps this, NOT `_request`, so only reads can ever be repeated.
    #
    # `retry_if_exception(_is_retryable)`, not `retry_if_exception_type`. The old
    # predicate caught every YahooAPIError, so a 400/401/403 was hammered four
    # times with backoff — the exact opposite of what _is_retryable's docstring
    # and the AGENTS.md decision rule say must happen. _is_retryable was only
    # consulted to decide whether to log.
    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        reraise=True,
    )
    def _request_with_retry(
        self,
        method: Literal["GET"],
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> dict:
        return self._request(method, path, params=params)

    def _request(
        self,
        method: Literal["GET", "PUT", "POST"],
        path: str,
        *,
        params: dict[str, Any] | None = None,
        content: str | None = None,
    ) -> dict:
        url = f"{BASE_URL}/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {self._auth.access_token()}"}
        if content is not None:
            headers["Content-Type"] = "application/xml"

        response = self._http.request(
            method, url, params=params or None, content=content, headers=headers
        )

        if response.status_code >= 400:
            error = YahooAPIError(response.status_code, response.text, url)
            if not _is_retryable(error):
                log.error(
                    "yahoo.request.failed",
                    method=method,
                    url=url,
                    status=response.status_code,
                    body=response.text[:500],
                )
            raise error

        log.debug("yahoo.request.ok", method=method, url=url, status=response.status_code)
        if not response.text.strip():
            return {}
        return xmltodict.parse(response.text)

    # ---- convenience ------------------------------------------------------

    def current_game_key(self) -> str:
        """Resolve the active NFL season's game key (e.g. '461' for 2026)."""
        data = self.get(f"game/{GAME_CODE}")
        return data["fantasy_content"]["game"]["game_key"]

    def my_leagues(self, game_key: str) -> dict:
        return self.get(f"users;use_login=1/games;game_keys={game_key}/leagues")

    def league_settings(self, league_key: str) -> dict:
        return self.get(f"league/{league_key}/settings")

    def league_standings(self, league_key: str) -> dict:
        return self.get(f"league/{league_key}/standings")

    def team_roster(self, team_key: str, week: int | None = None) -> dict:
        suffix = f";week={week}" if week is not None else ""
        return self.get(f"team/{team_key}/roster{suffix}")

    def scoreboard(self, league_key: str, week: int | None = None) -> dict:
        suffix = f";week={week}" if week is not None else ""
        return self.get(f"league/{league_key}/scoreboard{suffix}")

    def transactions(self, league_key: str, types: str = "add,drop,trade") -> dict:
        return self.get(f"league/{league_key}/transactions;types={types}")
