"""Yahoo OAuth2 — authorization-code flow with refresh.

Access tokens live 60 minutes. Refresh tokens are long-lived but revocable, so a
refresh failure is a paging event, not a retry (AGENTS.md, decision rules).

The token is persisted through a pluggable TokenStore so the same flow works
against a file on the Railway volume during bring-up and against Postgres once
the schema exists.
"""

from __future__ import annotations

import base64
import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlencode

import httpx
import structlog

from fantasy_bot.config import Settings

log = structlog.get_logger(__name__)

AUTHORIZE_URL = "https://api.login.yahoo.com/oauth2/request_auth"
TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"

# Refresh this many seconds before nominal expiry so a long job never straddles it.
REFRESH_SKEW_SECONDS = 300


class TokenRefreshError(RuntimeError):
    """Refresh failed. The bot is blind until a human re-authorizes."""


@dataclass(slots=True)
class YahooToken:
    access_token: str
    refresh_token: str
    expires_at: float  # epoch seconds
    xoauth_yahoo_guid: str | None = None

    @property
    def is_expired(self) -> bool:
        return time.time() >= (self.expires_at - REFRESH_SKEW_SECONDS)

    @classmethod
    def from_response(cls, payload: dict, *, fallback_refresh: str | None = None) -> YahooToken:
        return cls(
            access_token=payload["access_token"],
            # Yahoo usually returns a fresh refresh_token; keep the old one if it doesn't.
            refresh_token=payload.get("refresh_token") or (fallback_refresh or ""),
            expires_at=time.time() + float(payload.get("expires_in", 3600)),
            xoauth_yahoo_guid=payload.get("xoauth_yahoo_guid"),
        )


class TokenStore(ABC):
    @abstractmethod
    def load(self) -> YahooToken | None: ...

    @abstractmethod
    def save(self, token: YahooToken) -> None: ...


class FileTokenStore(TokenStore):
    """Token on disk. On Railway this lives on the /data volume so it survives redeploys."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> YahooToken | None:
        if not self.path.exists():
            return None
        return YahooToken(**json.loads(self.path.read_text()))

    def save(self, token: YahooToken) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(token), indent=2))
        self.path.chmod(0o600)


class YahooAuth:
    def __init__(self, settings: Settings, store: TokenStore) -> None:
        self._settings = settings
        self._store = store
        self._token: YahooToken | None = None

    # ---- one-time consent -------------------------------------------------

    def authorize_url(self, state: str) -> str:
        params = {
            "client_id": self._settings.yahoo_client_id,
            "redirect_uri": self._settings.yahoo_redirect_uri,
            "response_type": "code",
            "state": state,
        }
        # Omitted when blank: Yahoo then grants whatever the app is registered
        # for, which succeeds where an explicit unpermitted scope 400s.
        if self._settings.yahoo_scope:
            params["scope"] = self._settings.yahoo_scope
        return f"{AUTHORIZE_URL}?{urlencode(params)}"

    def exchange_code(self, code: str) -> YahooToken:
        payload = self._post_token(
            {
                "grant_type": "authorization_code",
                "redirect_uri": self._settings.yahoo_redirect_uri,
                "code": code,
            }
        )
        token = YahooToken.from_response(payload)
        self._store.save(token)
        self._token = token
        log.info("yahoo.oauth.authorized", guid=token.xoauth_yahoo_guid)
        return token

    # ---- ongoing use ------------------------------------------------------

    def access_token(self) -> str:
        token = self._token or self._store.load()
        if token is None:
            raise TokenRefreshError(
                "No Yahoo token on file. Visit /auth/yahoo/start to authorize."
            )
        if token.is_expired:
            token = self._refresh(token)
        self._token = token
        return token.access_token

    def _refresh(self, token: YahooToken) -> YahooToken:
        try:
            payload = self._post_token(
                {"grant_type": "refresh_token", "refresh_token": token.refresh_token}
            )
        except httpx.HTTPStatusError as exc:
            # A revoked or rotated-out refresh token lands here. Nothing to retry.
            raise TokenRefreshError(
                f"Yahoo refresh failed ({exc.response.status_code}). Re-authorize at "
                f"{self._settings.engine_public_url}/auth/yahoo/start"
            ) from exc
        refreshed = YahooToken.from_response(payload, fallback_refresh=token.refresh_token)
        self._store.save(refreshed)
        log.info("yahoo.oauth.refreshed", expires_in=int(refreshed.expires_at - time.time()))
        return refreshed

    # ---- transport --------------------------------------------------------

    def _basic_auth_header(self) -> str:
        secret = self._settings.yahoo_client_secret.get_secret_value()
        raw = f"{self._settings.yahoo_client_id}:{secret}"
        return "Basic " + base64.b64encode(raw.encode()).decode()

    def _post_token(self, data: dict[str, str]) -> dict:
        response = httpx.post(
            TOKEN_URL,
            data=data,
            headers={
                "Authorization": self._basic_auth_header(),
                "Content-Type": "application/x-www-form-urlencoded",
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
