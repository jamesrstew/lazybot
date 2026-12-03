"""Endpoints for capturing and inspecting the Yahoo browser session.

Everything here is behind X-API-Key. The paste form is served rather than asking
the user to craft a curl command, because the value being pasted is a full Yahoo
account session and it should spend as little time as possible in shell history
and scrollback.

No endpoint here ever returns the cookie. Status returns the redacted view only.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, status
from fastapi.responses import HTMLResponse

from fantasy_bot.api.deps import require_api_key
from fantasy_bot.config import get_settings
from fantasy_bot.yahoo.session import (
    SessionStore,
    YahooSession,
    parse_cookie_header,
    validate_capture,
)

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/admin/session", tags=["session"])


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    return SessionStore(Path(get_settings().data_dir) / "yahoo_session.json")


@router.get("/status", dependencies=[Depends(require_api_key)])
def session_status() -> dict:
    session = get_session_store().load()
    if session is None:
        return {"present": False, "detail": "No Yahoo session captured yet."}
    return {"present": True, **session.redacted()}


@router.post("/refresh", dependencies=[Depends(require_api_key)])
def refresh(background: BackgroundTasks) -> dict:
    """Run one keepalive pass now and say what it found.

    The same refresh the four-hourly job runs, so this is how to see it work
    rather than take it on trust: `rotated` names every cookie Yahoo re-issued
    and the engine kept. Names only — no value ever leaves this endpoint.

    If the session is alive, jobs a dead session broke are rerun after the
    response is sent; they report through their own alerts and breadcrumbs.
    """
    from fantasy_bot.ingest.yahoo_fetch import refresh_session
    from fantasy_bot.jobs.scheduler import jobs_to_catch_up

    settings = get_settings()
    result = refresh_session(get_session_store(), league_id=settings.yahoo_league_id)
    catching_up: list[str] = []
    if result.alive:
        try:
            catching_up = jobs_to_catch_up(settings)
        except Exception as exc:  # noqa: BLE001 - the refresh itself already succeeded
            log.error("session.catch_up_lookup_failed", error=str(exc))
        if catching_up:
            background.add_task(_catch_up, settings)
    session = get_session_store().load()
    return {
        "alive": result.alive,
        "detail": result.detail,
        "rotated": list(result.rotated),
        "saved": result.saved,
        "catching_up": catching_up,
        "session": session.redacted() if session else None,
    }


def _catch_up(settings) -> None:
    from fantasy_bot.jobs.scheduler import catch_up

    catch_up(settings)


@router.post("", dependencies=[Depends(require_api_key)])
def capture_session(
    background: BackgroundTasks,
    cookie_header: Annotated[str, Form()],
    user_agent: Annotated[str, Form()] = "",
    crumb: Annotated[str, Form()] = "",
) -> dict:
    """Store a pasted session after validating it looks real.

    Validation matters more than usual here: the common failure is a paste from
    copy(document.cookie), which omits the HttpOnly auth cookies and therefore
    looks fine but can never authenticate. Catching it at paste time is far
    cheaper than discovering it at a Sunday lineup deadline.
    """
    import time

    parsed = parse_cookie_header(cookie_header)
    problems = validate_capture(parsed)
    if problems:
        # 422, not 500 — this is a correctable user action, and the message says
        # exactly how to correct it.
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=problems)

    session = YahooSession(
        cookie_header=parsed,
        user_agent=user_agent.strip() or _DEFAULT_UA,
        captured_at=time.time(),
        crumb=crumb.strip(),
    )
    get_session_store().save(session)
    # A paste is a revival: verify it the way the keepalive will, and rerun
    # whatever the dead session broke, without anyone having to ask.
    background.add_task(_keepalive, get_settings())
    return {"stored": True, **session.redacted()}


def _keepalive(settings) -> None:
    from fantasy_bot.jobs.scheduler import session_keepalive

    session_keepalive(settings)


@router.delete("", dependencies=[Depends(require_api_key)])
def clear_session() -> dict:
    get_session_store().clear()
    return {"cleared": True}


_DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


# Intentionally unauthenticated: a browser navigating to a URL cannot send an
# X-API-Key header, and this page holds no secrets — only instructions and a form
# that asks for the key. Every endpoint it posts to is still protected.
@router.get("/form", response_class=HTMLResponse)
def paste_form() -> HTMLResponse:
    """Minimal paste form. The key is entered here and sent as a header by JS."""
    return HTMLResponse(
        """<!doctype html><meta charset=utf-8>
<title>lazybot — capture Yahoo session</title>
<style>
 body{font:14px system-ui;max-width:44rem;margin:3rem auto;padding:0 1rem;color:#222}
 textarea,input{width:100%;font:12px ui-monospace,monospace;padding:.5rem;
   border:1px solid #ccc;border-radius:6px;box-sizing:border-box}
 textarea{height:9rem}
 label{display:block;margin:1rem 0 .25rem;font-weight:600}
 button{margin-top:1rem;padding:.6rem 1.1rem;font:600 14px system-ui;
   background:#111;color:#fff;border:0;border-radius:6px;cursor:pointer}
 .note{background:#fff8e1;border:1px solid #f0d48a;padding:.75rem;border-radius:6px}
 code{background:#f4f4f4;padding:.1rem .3rem;border-radius:3px}
 #out{margin-top:1.25rem;white-space:pre-wrap;font:12px ui-monospace,monospace}
</style>
<h1>Capture Yahoo session</h1>
<p class=note><strong>Use the Network tab, not <code>copy(document.cookie)</code>.</strong>
Yahoo's auth cookies (<code>A1</code>, <code>A3</code>) are HttpOnly, so JavaScript
cannot see them — <code>document.cookie</code> returns a plausible-looking string
that will never authenticate.</p>
<ol>
 <li>Log into Yahoo Fantasy Football, land on your team page</li>
 <li>DevTools &rarr; <strong>Network</strong>, tick <strong>Preserve log</strong>, reload</li>
 <li>Click the first <code>football.fantasysports.yahoo.com</code> document request</li>
 <li>Request Headers &rarr; right-click the <code>Cookie:</code> line &rarr; Copy value</li>
</ol>
<form id=f>
 <label>Cookie header</label>
 <textarea name=cookie_header placeholder="Cookie: B=...; A1=...; A3=..." required></textarea>
 <label>User-Agent (copy the line just below Cookie:)</label>
 <input name=user_agent placeholder="Mozilla/5.0 ...">
 <label>Engine API key</label>
 <input name=api_key type=password required>
 <button>Store session</button>
</form>
<div id=out></div>
<script>
document.getElementById('f').addEventListener('submit', async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const key = fd.get('api_key'); fd.delete('api_key');
  const out = document.getElementById('out');
  out.textContent = 'Storing...';
  const res = await fetch('/admin/session', {
    method:'POST', headers:{'X-API-Key':key}, body:new URLSearchParams(fd)
  });
  const body = await res.json();
  out.textContent = (res.ok ? 'Stored.\\n\\n' : 'Rejected.\\n\\n')
                  + JSON.stringify(body, null, 2);
  if (res.ok) e.target.reset();
});
</script>"""
    )
