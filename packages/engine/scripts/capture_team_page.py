"""Capture this week's team page to stdout, gzipped and base64-encoded.

Read-only: one GET of the roster page with the stored session. Exists so a
page state no fixture has seen -- a game in progress, a player who has played
-- can be captured from production and examined or committed as a fixture.

    railway ssh -- python scripts/capture_team_page.py [week] > page.b64
    base64 -d page.b64 | gunzip > page.html
"""

from __future__ import annotations

import base64
import gzip
import sys
from pathlib import Path

import httpx

from fantasy_bot.config import Settings
from fantasy_bot.ingest.yahoo_fetch import BASE, TIMEOUT, YAHOO_ONLY
from fantasy_bot.yahoo.session import SessionStore


def main() -> None:
    settings = Settings()
    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        sys.exit("no session stored")
    url = f"{BASE}/{settings.yahoo_league_id}/{settings.yahoo_team_id}"
    if len(sys.argv) > 1:
        url += f"?week={int(sys.argv[1])}"
    headers = {
        "Cookie": session.cookie_header,
        "User-Agent": session.user_agent,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        response = client.get(url)
        response.raise_for_status()
    sys.stdout.write(base64.b64encode(gzip.compress(response.content)).decode())


if __name__ == "__main__":
    main()
