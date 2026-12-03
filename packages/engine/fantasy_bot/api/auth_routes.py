"""One-time Yahoo consent flow.

Visited by a human exactly once per authorization. Everything afterward runs off
the stored refresh token. The CSRF state is signed rather than stored so the flow
survives a redeploy mid-authorization.
"""

from __future__ import annotations

import hmac
import secrets
import time
from hashlib import sha256

import structlog
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import HTMLResponse, RedirectResponse

from fantasy_bot.api.deps import get_yahoo_auth
from fantasy_bot.config import get_settings

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/auth/yahoo", tags=["auth"])

STATE_TTL_SECONDS = 600


def _sign_state() -> str:
    settings = get_settings()
    nonce = f"{int(time.time())}.{secrets.token_urlsafe(16)}"
    mac = hmac.new(
        settings.veto_token_secret.get_secret_value().encode(), nonce.encode(), sha256
    ).hexdigest()[:32]
    return f"{nonce}.{mac}"


def _verify_state(state: str) -> bool:
    settings = get_settings()
    # An unset secret makes every signature forgeable by anyone who knows the
    # scheme, so it refuses rather than verifying against an empty key.
    if not settings.veto_token_secret.get_secret_value():
        return False
    try:
        issued_at, nonce_part, mac = state.split(".")
    except ValueError:
        return False
    nonce = f"{issued_at}.{nonce_part}"
    expected = hmac.new(
        settings.veto_token_secret.get_secret_value().encode(), nonce.encode(), sha256
    ).hexdigest()[:32]
    if not hmac.compare_digest(mac, expected):
        return False
    return (time.time() - int(issued_at)) <= STATE_TTL_SECONDS


@router.get("/start")
def start() -> RedirectResponse:
    settings = get_settings()
    if not settings.yahoo_client_id or not settings.yahoo_redirect_uri:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "YAHOO_CLIENT_ID / YAHOO_REDIRECT_URI are not configured",
        )
    if not settings.veto_token_secret.get_secret_value():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "VETO_TOKEN_SECRET is not configured"
        )
    return RedirectResponse(get_yahoo_auth().authorize_url(_sign_state()))


@router.get("/callback", response_class=HTMLResponse)
def callback(
    code: str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
) -> HTMLResponse:
    if error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Yahoo returned: {error}")
    if not code:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No authorization code")
    if not _verify_state(state):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid or expired state")

    token = get_yahoo_auth().exchange_code(code)
    log.info("yahoo.oauth.callback.ok", guid=token.xoauth_yahoo_guid)
    return HTMLResponse(
        "<h1>Yahoo connected.</h1>"
        "<p>The token is stored on the engine volume. You can close this tab.</p>"
    )


@router.get("/status")
def auth_status() -> dict:
    """Cheap health probe for the watchdog: is the bot still able to see Yahoo?"""
    auth = get_yahoo_auth()
    try:
        auth.access_token()
    except Exception as exc:  # noqa: BLE001 - surfaced as status, not raised
        return {"connected": False, "reason": str(exc)}
    return {"connected": True}
