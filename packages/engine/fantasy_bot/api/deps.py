"""Shared FastAPI dependencies: settings, auth wiring, and API-key protection."""

from __future__ import annotations

import hmac
from functools import lru_cache
from pathlib import Path

from fastapi import Header, HTTPException, status

from fantasy_bot.config import Settings, get_settings
from fantasy_bot.yahoo.client import YahooClient
from fantasy_bot.yahoo.oauth import FileTokenStore, YahooAuth


@lru_cache(maxsize=1)
def get_yahoo_auth() -> YahooAuth:
    settings = get_settings()
    # Token lives on the Railway volume so it survives redeploys.
    store = FileTokenStore(Path(settings.data_dir) / "yahoo_token.json")
    return YahooAuth(settings, store)


def get_yahoo_client() -> YahooClient:
    return YahooClient(get_settings(), get_yahoo_auth())


def require_api_key(x_api_key: str = Header(default="")) -> None:
    """Protects the routine and admin surfaces.

    Claude Routines and the dashboard's server side both authenticate this way.
    Compared with compare_digest so a wrong key can't be discovered by timing.
    """
    settings: Settings = get_settings()
    expected = settings.engine_api_key.get_secret_value()
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "ENGINE_API_KEY is not configured"
        )
    if not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bad or missing X-API-Key")
