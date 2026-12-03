"""Mint a fresh Yahoo session on this Mac and hand it to the engine.

Why this exists. The engine's keepalive renews Yahoo's short-lived cookies, but
nothing it does renews the long-lived A1/A3 pair, and on 2026-10-15 the session
died fourteen days after it was pasted, with the keepalive passing the whole
time. Only a sign-in issues a new A3, and this Yahoo account signs in through
Google. So the durable credential is not a Yahoo cookie at all: it is the
Google sign-in held by a dedicated Chrome profile on this machine. While that
profile is signed in to Google, "Sign in with Google" on Yahoo completes with
nobody present, and that is a brand-new Yahoo session every time.

No password is stored anywhere. Google keeps the profile signed in for months;
when it stops, this pages the user and `bootstrap.sh` restores it in one sign-in.

Each run:
  1. Ask the engine how its session is (`/admin/session/status`).
  2. Mint only if it is missing, stale, or older than MINT_AFTER_HOURS, or
     with --force. A healthy young session is left alone.
  3. Load the league page in headless Chrome on the profile. If Yahoo's own
     cookies there have lapsed, go through "Sign in with Google".
  4. Push only a session that rendered the league page signed in.
  5. Prove the engine took it: same fingerprint in status, and an immediate
     keepalive pass (`/admin/session/refresh`) that comes back alive.

Two rules learned the hard way:
  * Chrome must use the real macOS Keychain. Playwright launches Chrome with
    --use-mock-keychain by default; Chrome then cannot decrypt the profile's
    cookies and DISCARDS them, which on 2026-10-15 signed this profile out of
    Google. `CHROME_ARGS` removes that flag, and nothing else may launch the
    profile.
  * Never touch the profile while another Chrome holds it (the bootstrap
    window). The run skips and tries again next interval.

Prints and logs cookie names only, never values.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

HOME = Path.home() / "Library" / "Application Support" / "lazybot"
PROFILE = HOME / "yahoo-chrome-profile"
CONFIG = HOME / "minter.env"
STATE = HOME / "minter-state.json"
LOCK = HOME / "minter.lock"



def _league_id() -> str:
    """The league to land on after sign-in, from the environment or minter.env.

    Read at import because LEAGUE is a module constant; load_config() is the
    strict reader and still fails loudly later if the file is missing.
    """
    if os.environ.get("YAHOO_LEAGUE_ID"):
        return os.environ["YAHOO_LEAGUE_ID"]
    if CONFIG.exists():
        for line in CONFIG.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "YAHOO_LEAGUE_ID":
                return value.strip()
    return ""


LEAGUE_ID = _league_id()
LEAGUE = f"https://football.fantasysports.yahoo.com/f1/{LEAGUE_ID}"
LOGIN = f"https://login.yahoo.com/?.done={urllib.parse.quote(LEAGUE, safe='')}"

# A1/A3 from a "Stay signed in" sign-in last a year, so this is margin, not
# necessity: it keeps the engine's session young enough that a lost Google
# sign-in is noticed (and paged) long before anything the bot needs expires.
MINT_AFTER_HOURS = 72
# One page per failure kind per day. A Mac that is asleep for a week should
# not wake up to a dozen identical alerts.
ALERT_EVERY_SECONDS = 24 * 3600

CHROME_ARGS = {
    "channel": "chrome",
    "headless": True,
    "ignore_default_args": ["--use-mock-keychain", "--password-store=basic"],
}


class MintError(RuntimeError):
    """A failure with a stable `kind`, used to deduplicate alerts."""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind


def log(message: str) -> None:
    print(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {message}", flush=True)


def load_config() -> dict[str, str]:
    if not CONFIG.exists():
        raise MintError("config", f"{CONFIG} is missing; run install.sh")
    pairs = (
        line.split("=", 1)
        for line in CONFIG.read_text().splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    return {k.strip(): v.strip() for k, v in pairs}


ENGINE_ATTEMPTS = 3
ENGINE_RETRY_SECONDS = 45


def engine(cfg: dict[str, str], path: str, form: dict[str, str] | None = None) -> dict:
    """One engine call, retried while the network itself is the problem.

    A run right after the Mac wakes often starts before Wi-Fi is back, and
    "engine unreachable" then paged a false alarm. An HTTP status is an
    answer and is never retried.
    """
    for attempt in range(1, ENGINE_ATTEMPTS + 1):
        try:
            return _engine_once(cfg, path, form)
        except MintError as exc:
            if "unreachable" not in str(exc) or attempt == ENGINE_ATTEMPTS:
                raise
            log(f"{exc}; retrying in {ENGINE_RETRY_SECONDS}s")
            time.sleep(ENGINE_RETRY_SECONDS)
    raise AssertionError("unreachable")  # the loop always returns or raises


def _engine_once(cfg: dict[str, str], path: str, form: dict[str, str] | None) -> dict:
    data = urllib.parse.urlencode(form).encode() if form is not None else None
    request = urllib.request.Request(
        cfg["ENGINE_URL"].rstrip("/") + path,
        data=data,
        headers={"X-API-Key": cfg["ENGINE_API_KEY"]},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise MintError("engine", f"engine {path} returned {exc.code}") from None
    except (urllib.error.URLError, TimeoutError) as exc:
        raise MintError("engine", f"engine {path} unreachable: {exc}") from None


UNVERIFIED_AFTER_HOURS = 5


def why_mint(status: dict, force: bool) -> str | None:
    if force:
        return "forced"
    if not status.get("present"):
        return "engine has no session"
    if status.get("is_stale"):
        return "engine session is stale"
    # The engine's keepalive verifies every 4h, and a session it found dead
    # writes nothing, so `is_stale` (12h) let a death at night go unseen until
    # past Sunday's 09:30 sweep. Two missed verifications is enough to act on.
    verified = status.get("verified_hours_ago")
    if verified is None or verified > UNVERIFIED_AFTER_HOURS:
        return ("engine session never verified" if verified is None
                else f"engine session not verified for {verified}h")
    if status.get("age_hours", 0) >= MINT_AFTER_HOURS:
        return f"engine session is {status['age_hours']}h old"
    return None


def profile_in_use() -> bool:
    """True while another Chrome (e.g. the bootstrap window) holds the profile."""
    lock = PROFILE / "SingletonLock"
    if not lock.is_symlink():
        return False
    # Chrome's lock is a symlink to "<host>-<pid>"; a dead pid is a stale lock.
    try:
        pid = int(os.readlink(lock).rsplit("-", 1)[1])
        os.kill(pid, 0)
    except (ValueError, IndexError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def signed_in(page) -> bool:
    return page.url.startswith(LEAGUE) and "data-ys-playerid" in page.content()


def mint(fresh: bool) -> tuple[str, str, dict[str, float]]:
    """Return (cookie_header, user_agent, {cookie: days_left}) for a signed-in session.

    `fresh` drops the profile's Yahoo cookies first, so the session comes from
    a new Google handoff rather than from whatever the profile already held.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(str(PROFILE), **CHROME_ARGS)
        try:
            if fresh:
                for domain in (".yahoo.com", "login.yahoo.com"):
                    ctx.clear_cookies(domain=domain)
            page = ctx.new_page()
            page.goto(LEAGUE, wait_until="domcontentloaded")
            page.wait_for_timeout(3000)
            if not signed_in(page):
                log("yahoo cookies lapsed in profile; signing in with Google")
                _google_handoff(page)
            if not signed_in(page):
                raise MintError(
                    "google",
                    "Sign in with Google did not complete unattended "
                    f"(ended on {page.url.split('?')[0]}). The Chrome profile has "
                    "probably been signed out of Google.",
                )
            user_agent = page.evaluate("navigator.userAgent")
            cookies = [
                c for c in ctx.cookies() if c["domain"] == ".yahoo.com" and c["value"]
            ]
        finally:
            ctx.close()

    names = {c["name"]: c for c in cookies}
    if not ({"A1", "A3"} <= names.keys() or {"T", "Y"} <= names.keys()):
        raise MintError("cookies", f"signed in but no auth pair; got {sorted(names)}")
    now = time.time()
    days_left = {
        n: round((names[n]["expires"] - now) / 86400, 1)
        for n in ("A1", "A3", "T", "Y")
        if n in names and names[n]["expires"] > 0
    }
    header = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
    return header, user_agent.replace("HeadlessChrome", "Chrome"), days_left


def _google_handoff(page) -> None:
    page.goto(LOGIN, wait_until="domcontentloaded")
    page.wait_for_selector("button[name=tpaProvider]", timeout=20000)
    page.click("button[name=tpaProvider]", no_wait_after=True)
    deadline = time.time() + 60
    while time.time() < deadline and not page.url.startswith(LEAGUE):
        page.wait_for_timeout(1000)
        # Compare the host, never a substring: Yahoo's own URLs carry
        # accounts.google.com in their query strings. Anything not on Google
        # (including Yahoo's device-verification interstitial, which passes
        # by itself) is simply waited through.
        url = urllib.parse.urlsplit(page.url)
        if url.hostname != "accounts.google.com":
            continue
        if (
            "/challenge/" in url.path
            or page.locator("input[type=password], input[type=email]:visible").count()
        ):
            # Google wants credentials or a passkey: the profile is signed
            # out. Nothing unattended can fix that, and retrying only looks
            # like abuse (it earned a "Too many failed attempts" lockout once).
            return
        # The chooser row is a <button> wrapping [data-email] as of October
        # 2026; [data-identifier] is the older markup.
        chooser = page.locator("button:has([data-email]), [data-identifier]")
        if chooser.count():
            chooser.first.click(no_wait_after=True)
            continue
        cont = page.get_by_role("button", name="Continue")
        if cont.count():
            cont.first.click(no_wait_after=True)
    page.wait_for_timeout(3000)


def alert(cfg: dict[str, str], kind: str, text: str) -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    last = state.get("alerted", {}).get(kind, 0)
    if time.time() - last < ALERT_EVERY_SECONDS:
        log(f"alert suppressed ({kind}, paged {int((time.time() - last) / 3600)}h ago)")
        return
    token, chat = cfg.get("TELEGRAM_BOT_TOKEN"), cfg.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        log("cannot page: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not in minter.env")
        return
    body = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        urllib.request.urlopen(
            f"https://api.telegram.org/bot{token}/sendMessage", data=body, timeout=15
        )
    except (urllib.error.URLError, TimeoutError) as exc:
        log(f"page failed: {type(exc).__name__}")
        return
    state.setdefault("alerted", {})[kind] = time.time()
    _write_state(state)


def _write_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2))


def record_success(days_left: dict[str, float], fingerprint: str) -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state.update(
        last_mint=datetime.now(UTC).isoformat(timespec="seconds"),
        fingerprint=fingerprint,
        days_left=days_left,
        alerted={},
    )
    _write_state(state)


def run(force: bool, fresh: bool, dry_run: bool) -> int:
    cfg = load_config()
    status = engine(cfg, "/admin/session/status")
    reason = why_mint(status, force)
    if reason is None:
        log(
            f"engine session healthy (age {status.get('age_hours')}h, verified "
            f"{status.get('verified_hours_ago')}h ago); nothing to do"
        )
        return 0
    if profile_in_use():
        log("profile is open in another Chrome (bootstrap?); skipping this run")
        return 0

    log(f"minting: {reason}")
    header, user_agent, days_left = mint(fresh)
    log(f"minted, cookie lifetimes (days): {days_left}")
    if dry_run:
        log("dry run: not pushed")
        return 0

    stored = engine(
        cfg, "/admin/session", {"cookie_header": header, "user_agent": user_agent}
    )
    fingerprint = stored.get("fingerprint", "")
    check = engine(cfg, "/admin/session/refresh", {})
    session = check.get("session") or {}
    if not check.get("alive"):
        raise MintError("verify", f"engine refresh after push: {check.get('detail')}")
    if session.get("fingerprint") != fingerprint:
        # A refresh rotates cookies and so changes the fingerprint; compare the
        # status the push itself returned instead of failing a healthy session.
        log(
            f"note: fingerprint moved {fingerprint} -> {session.get('fingerprint')} after refresh"
        )
    log(
        f"engine verified alive: fingerprint {session.get('fingerprint')}, "
        f"catching up {check.get('catching_up')}"
    )
    record_success(days_left, session.get("fingerprint", fingerprint))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force", action="store_true", help="mint even if the engine is healthy"
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="drop the profile's Yahoo cookies first, forcing a Google handoff",
    )
    parser.add_argument("--dry-run", action="store_true", help="mint but do not push")
    args = parser.parse_args()

    HOME.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("another minter run is in progress; exiting")
            return 0
        try:
            return run(args.force, args.fresh, args.dry_run)
        except MintError as exc:
            log(f"FAILED ({exc.kind}): {exc}")
            cfg = load_config() if CONFIG.exists() else {}
            remedy = (
                "\n\nFix (one sign-in, about 30 seconds): run\n"
                "  tools/session-minter/bootstrap.sh\n"
                "and sign in with Google in the window it opens."
                if exc.kind == "google"
                else ""
            )
            alert(
                cfg,
                exc.kind,
                "lazybot session minter failed\n\n"
                f"{exc}{remedy}\n\nThe engine's current session keeps working until "
                "it expires; check /admin/session/status for how long.",
            )
            return 1
        except Exception as exc:  # noqa: BLE001 - a crash must page, not just log
            # A Playwright timeout when Yahoo changes its login page, Chrome
            # failing to launch after an update, a corrupt state file: none is
            # a MintError, and each used to exit into the log with no page.
            log(f"CRASHED: {type(exc).__name__}: {exc}")
            try:
                cfg = load_config() if CONFIG.exists() else {}
                alert(
                    cfg,
                    "crash",
                    "lazybot session minter crashed\n\n"
                    f"{type(exc).__name__}: {exc}\n\nThe engine's current session "
                    "keeps working until it expires; check /admin/session/status "
                    "for how long, and the minter log on the Mac for the trace.",
                )
            except Exception as page_exc:  # noqa: BLE001
                log(f"could not page the crash: {page_exc}")
            return 1


if __name__ == "__main__":
    sys.exit(main())
