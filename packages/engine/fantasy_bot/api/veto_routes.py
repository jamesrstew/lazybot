"""The kill link. D4's veto window, as two HTTP routes.

Deliberately unauthenticated by API key, for the same reason
`/admin/session/form` is: this is tapped from a Telegram message on a phone, and
a browser following a link cannot set an `X-API-Key` header. The HMAC in the
token is the authentication, and `execute/veto_token.py` is where that lives.

**GET renders, POST acts.** Telegram is sent `disable_web_page_preview: True`,
so no link preview should ever fetch these — but "should" is not a safety
property, and a mutating GET is one crawler away from cancelling the user's lineup
without him touching anything. So the GET shows what would be cancelled and the
POST does it.

The refusal wording carries the weight here. A kill link that answers blandly
while the move goes out anyway is the worst failure this system can produce, so
`proposals.veto` distinguishes every terminal state and this page prints what it
says rather than a generic success.
"""

from __future__ import annotations

import html

import structlog
from fastapi import APIRouter, status
from fastapi.responses import HTMLResponse

from fantasy_bot.config import get_settings
from fantasy_bot.execute.proposals import veto
from fantasy_bot.execute.veto_token import VetoSecretMissingError, verify_veto_token

log = structlog.get_logger(__name__)

router = APIRouter(prefix="/veto", tags=["veto"])

_STYLE = """<style>
 body{font:15px system-ui;max-width:34rem;margin:3rem auto;padding:0 1rem;color:#222}
 .card{border:1px solid #ddd;border-radius:10px;padding:1.25rem}
 .bad{background:#fdecea;border-color:#f5c2bd}
 .good{background:#e8f5e9;border-color:#b6ddb9}
 .warn{background:#fff8e1;border-color:#f0d48a}
 button{margin-top:1rem;padding:.7rem 1.2rem;font:600 15px system-ui;
   background:#b3261e;color:#fff;border:0;border-radius:6px;cursor:pointer}
 h1{font-size:1.25rem;margin:0 0 .75rem}
 pre{white-space:pre-wrap;font:13px ui-monospace,monospace;margin:.5rem 0 0}
</style>"""


def _page(title: str, body: str, *, tone: str = "warn", code: int = 200) -> HTMLResponse:
    return HTMLResponse(
        f"<!doctype html><meta charset=utf-8><meta name=viewport "
        f'content="width=device-width,initial-scale=1">'
        f"<title>lazybot — {html.escape(title)}</title>{_STYLE}"
        f'<div class="card {tone}"><h1>{html.escape(title)}</h1>{body}</div>',
        status_code=code,
    )


def _bad_token() -> HTMLResponse:
    return _page(
        "Link not recognized",
        "<p>This veto link is invalid or has expired.</p>"
        "<p>If the decision is still open, the most recent Telegram alert carries a "
        "working link. <strong>Nothing has been cancelled.</strong></p>",
        tone="bad",
        code=status.HTTP_400_BAD_REQUEST,
    )


def _misconfigured() -> HTMLResponse:
    # Ours, not theirs. Never answer 400 for our own missing secret — that would
    # tell the user their link is bad when the truth is the kill switch is not wired.
    return _page(
        "Veto is not configured",
        "<p><code>VETO_TOKEN_SECRET</code> is not set on the engine, so no veto link "
        "can be trusted.</p><p><strong>Nothing has been cancelled.</strong> Stop the "
        "move in the Yahoo app directly, and set the secret.</p>",
        tone="bad",
        code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )


@router.get("/{token}", response_class=HTMLResponse)
def confirm(token: str) -> HTMLResponse:
    """Show what this link would cancel. Changes nothing."""
    settings = get_settings()
    try:
        claim = verify_veto_token(token, settings=settings)
    except VetoSecretMissingError:
        log.error("veto.secret_missing")
        return _misconfigured()
    if claim is None:
        return _bad_token()

    safe = html.escape(token)
    return _page(
        "Cancel this move?",
        f"<p>This will stop proposal <strong>#{claim.row_id}</strong> from being sent "
        "to Yahoo.</p>"
        "<p>If the veto window has already closed, it may be too late — the next "
        "page will tell you truthfully either way.</p>"
        f'<form method="post" action="/veto/{safe}"><button>Cancel the move</button></form>',
    )


@router.post("/{token}", response_class=HTMLResponse)
def submit(token: str) -> HTMLResponse:
    """Cancel the proposal this token names, if it is still cancellable."""
    settings = get_settings()
    try:
        claim = verify_veto_token(token, settings=settings)
    except VetoSecretMissingError:
        log.error("veto.secret_missing")
        return _misconfigured()
    if claim is None:
        return _bad_token()

    outcome = veto(claim.row_id, claim.decision_hash, settings=settings)
    detail = f"<p>{html.escape(outcome.detail)}</p>"
    if outcome.summary:
        detail += f"<pre>{html.escape(outcome.summary)}</pre>"

    if outcome.accepted:
        log.info("veto.accepted", row_id=claim.row_id, week=outcome.week)
        return _page("Cancelled", detail, tone="good")

    log.info("veto.refused", row_id=claim.row_id, status=outcome.status)
    return _page("Not cancelled", detail, tone="bad")
