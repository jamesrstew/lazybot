"""Browser session capture for Yahoo's web app.

Yahoo removed write access from the Fantasy API (verified 2026-09-13: both
fspt-w and fspt-r return invalid_scope). The remaining route to acting on a
decision is to replay an authenticated browser session against the same
endpoints the Yahoo web app uses.

The session is captured on the user's own machine, never here. Two reasons:
authentication needs a human for 2FA regardless, and a login attempt is the
event a provider scrutinizes most — replaying an already-established session is
both lower risk and far more reliable than automating a sign-in.

This module handles storage and liveness only. It performs no login and holds no
password. The session is kept alive instead by `refresh_session` in
`ingest/yahoo_fetch.py`, which saves the cookies Yahoo rotates — see there for
why that, and not a stored password, is the fix for sessions that died weekly.

SENSITIVITY: this cookie is a live session for the whole Yahoo account, mail
included — a materially bigger secret than an API key. It is never logged, never
returned by an endpoint, and never included in an error message. Only its length
and a short fingerprint are ever emitted, which is enough to tell two sessions
apart in a log without revealing either.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)

# Yahoo runs two different session-cookie regimes depending on the account and
# region, and a capture is valid if it carries EITHER pair:
#
#   classic:  T + Y      (T is the big one, ~465 bytes, HttpOnly + Secure)
#   modern:   A1 + A3
#
# Observed on a live 2026 account: only T/Y were present, no A1/A3 at all. An
# earlier version required A1/A3 and would have rejected a working session.
AUTH_COOKIE_SETS = (("T", "Y"), ("A1", "A3"))

# Sent alongside the auth pair. Absence is not fatal, but SPT/SPTB are scoped to
# the fantasysports subdomains specifically and writes are likelier to need them.
SUPPORTING_COOKIES = ("OTH", "OTHD", "GUC", "SPT", "SPTB", "B", "PH", "F", "A1S")

# Analytics/third-party cookies that ride along in the browser but authenticate
# nothing. Dropped on capture so they are not replayed needlessly.
IGNORED_COOKIE_DOMAINS = ("scorecardresearch.com", "analytics.yahoo.com")

# Yahoo sessions last on the order of weeks, but the only honest test is a live
# request. This is a prompt to re-probe, not an expiry claim.
STALE_AFTER_SECONDS = 10 * 24 * 3600

# Once a keepalive has verified the session, staleness is measured from that
# proof of life instead. Three missed 4-hour keepalive passes: one miss is a
# Yahoo hiccup, three is a keepalive that has stopped running. Capture age
# stopped predicting death once the keepalive existed — Yahoo renews `ucs`, not
# A1/A3, so `age_seconds` kept counting from the paste and the watchdog paged
# "stale" daily from 2026-10-11 on a session that was signed in throughout.
VERIFIED_STALE_AFTER_SECONDS = 12 * 3600


class SessionInvalidError(RuntimeError):
    """No session on file, or the stored one no longer authenticates."""


@dataclass(frozen=True, slots=True)
class YahooSession:
    cookie_header: str
    user_agent: str
    captured_at: float
    # Yahoo embeds a CSRF token ("crumb") in page HTML; write forms reject a
    # request without it. Scraped at use time rather than capture time because
    # it rotates far more often than the cookie does.
    crumb: str = ""
    # When Yahoo last re-issued a root cookie (ROOT_COOKIE_NAMES) during a
    # keepalive, and when one last confirmed the session signed in. Both 0
    # for a session no keepalive has touched. Defaults keep a file written
    # before these existed loadable.
    rotated_at: float = 0.0
    verified_at: float = 0.0

    @property
    def age_seconds(self) -> float:
        """Age of the newest ROOT credential, not of the paste.

        A session whose A1/A3 Yahoo has re-issued is not getting old, however
        long ago it was captured. A rotated T alone does not count: it is
        renewed from A3, so A3 keeps aging underneath it.
        """
        return time.time() - max(self.captured_at, self.rotated_at)

    def cookies(self) -> dict[str, str]:
        """name -> value, in header order."""
        pairs = {}
        for part in self.cookie_header.split(";"):
            if "=" in part:
                name, value = part.split("=", 1)
                if name.strip():
                    pairs[name.strip()] = value.strip()
        return pairs

    @property
    def is_stale(self) -> bool:
        """No recent evidence the session works.

        For a session a keepalive has verified, that is time since the last
        verification; for one nothing has touched, capture age is all there is.
        """
        if self.verified_at:
            return time.time() - self.verified_at > VERIFIED_STALE_AFTER_SECONDS
        return self.age_seconds > STALE_AFTER_SECONDS

    @property
    def fingerprint(self) -> str:
        """Short, non-reversible id so logs can distinguish sessions safely."""
        return hashlib.sha256(self.cookie_header.encode()).hexdigest()[:8]

    def cookie_names(self) -> list[str]:
        return sorted(
            {
                part.split("=", 1)[0].strip()
                for part in self.cookie_header.split(";")
                if "=" in part
            }
        )

    def redacted(self) -> dict:
        """Everything an operator needs to debug, and nothing they could replay."""
        return {
            "fingerprint": self.fingerprint,
            "cookie_names": self.cookie_names(),
            "cookie_length": len(self.cookie_header),
            "age_hours": round(self.age_seconds / 3600, 1),
            "is_stale": self.is_stale,
            "has_crumb": bool(self.crumb),
            "rotated_hours_ago": _hours_ago(self.rotated_at),
            "verified_hours_ago": _hours_ago(self.verified_at),
            "user_agent": self.user_agent[:80],
        }


def _hours_ago(when: float) -> float | None:
    return round((time.time() - when) / 3600, 1) if when else None


# The long-lived credentials the silent re-auth renews T and Y FROM. Only a
# re-issue of one of these makes the session younger: a fresh T says nothing
# about how long A3 has left, and A3's expiry is the one that needs a human.
ROOT_COOKIE_NAMES = frozenset({"A1", "A3"})

# One per process. The keepalive thread, the paste endpoint and the jobs all
# write through SessionStore; reentrant because save_refreshed calls save.
_STORE_LOCK = threading.RLock()


def parse_curl_command(raw: str) -> tuple[str, str]:
    """Extract (cookie_header, user_agent) from a devtools 'Copy as cURL' paste.

    This is the capture path that actually works reliably. Hunting for the
    Cookie line in the Headers pane fails in several ordinary situations — a
    cache-served request shows only provisional headers, and clicking a static
    asset from s.yimg.com yields a request that carries no auth cookies at all.
    "Copy as cURL" is one right-click and always contains the real header set.

    Handles both -H 'Cookie: ...' and the -b 'a=1; b=2' form, across the bash
    and cmd variants, including devtools' line continuations.
    """
    text = raw.replace("\\\n", " ").replace("^\n", " ").replace("`\n", " ")

    cookie = ""
    # -H 'Cookie: ...' / -H "cookie: ..."
    header_match = re.search(
        r"""-H\s+(['"])\s*cookie\s*:\s*(.*?)\1""", text, re.IGNORECASE | re.DOTALL
    )
    if header_match:
        cookie = header_match.group(2)
    else:
        # -b 'a=1; b=2' (curl's dedicated cookie flag)
        b_match = re.search(r"""(?:^|\s)-b\s+(['"])(.*?)\1""", text, re.DOTALL)
        if b_match:
            cookie = b_match.group(2)

    ua = ""
    ua_match = re.search(
        r"""-H\s+(['"])\s*user-agent\s*:\s*(.*?)\1""", text, re.IGNORECASE | re.DOTALL
    )
    if ua_match:
        ua = ua_match.group(2).strip()

    return parse_cookie_header(cookie), ua


def parse_capture(raw: str) -> tuple[str, str]:
    """Accept whatever the user pasted: a cURL command or a bare Cookie header."""
    if "curl " in raw[:400].lower():
        return parse_curl_command(raw)
    return parse_cookie_header(raw), ""


def parse_cookie_header(raw: str) -> str:
    """Normalize a pasted Cookie header.

    Accepts what a person actually copies: with or without a leading 'Cookie:',
    wrapped across lines by devtools, or with stray whitespace.
    """
    text = raw.strip()
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1]
    # Devtools wraps long headers; rejoin before splitting on ';'.
    text = re.sub(r"\s*\n\s*", " ", text).strip()

    pairs = []
    for part in text.split(";"):
        part = part.strip()
        if "=" in part and part.split("=", 1)[0].strip():
            pairs.append(part)
    return "; ".join(pairs)


def validate_capture(cookie_header: str) -> list[str]:
    """Return human-readable problems with a pasted session. Empty = usable."""
    problems: list[str] = []
    if not cookie_header:
        problems.append("No cookies found in the pasted value.")
        return problems

    names = {p.split("=", 1)[0].strip() for p in cookie_header.split(";") if "=" in p}
    if not any(all(c in names for c in pair) for pair in AUTH_COOKIE_SETS):
        wanted = " or ".join("+".join(pair) for pair in AUTH_COOKIE_SETS)
        problems.append(
            f"No Yahoo auth cookies found (need {wanted}); got: "
            f"{', '.join(sorted(names)) or 'nothing'}. These are HttpOnly, so "
            "copy(document.cookie) cannot see them — use the request's "
            "'Copy as cURL' instead."
        )
    if len(cookie_header) < 200:
        problems.append(
            f"Cookie header is only {len(cookie_header)} chars, which is far "
            "shorter than a real Yahoo session. It is probably truncated."
        )
    return problems


class SessionStore:
    """Session on the Railway volume, owner-readable only.

    Deliberately the same shape as FileTokenStore so the OAuth token and the
    browser session are managed identically.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> YahooSession | None:
        if not self.path.exists():
            return None
        try:
            return YahooSession(**json.loads(self.path.read_text()))
        except (json.JSONDecodeError, TypeError) as exc:
            log.error("session.load_failed", error=str(exc))
            return None

    def save(self, session: YahooSession) -> None:
        # Written to a fresh 0600 file and renamed into place. mkstemp creates it
        # owner-only from the first byte — writing then chmod-ing leaves the
        # whole session world-readable in between, and on the volume for good
        # if the process dies there. A unique name, so two saves never share a
        # half-written file; the rename means a reader sees one session whole.
        with _STORE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".session-")
            try:
                with os.fdopen(fd, "w") as handle:
                    handle.write(json.dumps(asdict(session), indent=2))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        log.info("session.saved", **session.redacted())

    def save_refreshed(self, loaded: YahooSession, updates: dict[str, str]) -> bool:
        """Fold a keepalive's rotated cookies into the session it started from.

        Refuses if the stored session is no longer the one the keepalive loaded:
        a fresh paste that landed mid-refresh is newer than anything the
        refresh learned, and overwriting it would restore a stale session. The
        check and the write hold one lock, so a paste cannot land between them.
        """
        with _STORE_LOCK:
            current = self.load()
            if current is None or current.fingerprint != loaded.fingerprint:
                log.warning("session.refresh_superseded")
                return False

            merged = {**current.cookies(), **updates}
            now = time.time()
            self.save(
                YahooSession(
                    cookie_header="; ".join(f"{n}={v}" for n, v in merged.items()),
                    user_agent=current.user_agent,
                    captured_at=current.captured_at,
                    crumb=current.crumb,
                    rotated_at=now if ROOT_COOKIE_NAMES & updates.keys() else current.rotated_at,
                    verified_at=now,
                )
            )
            return True

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
        log.info("session.cleared")
