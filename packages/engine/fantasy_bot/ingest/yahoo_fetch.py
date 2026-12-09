"""Fetching Yahoo pages with the stored browser session.

Every fetch is followed by verification. Nothing in this module returns data
that has not been checked against an invariant, because the two parse failures
that shipped both produced output that looked entirely reasonable — a full
roster of real NFL players, and a plausible team total.

Session death is the expected failure mode, not an exceptional one. Cookies
expire, Yahoo rotates them, and the user re-authorizes by hand. So an expired
session is a first-class result that pages the user, never a stack trace.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from http.cookiejar import Cookie

import httpx
import structlog

from fantasy_bot.ingest.verify import VerificationReport, verify_team_page
from fantasy_bot.ingest.yahoo_html import (
    ACTIVE_ROSTER_SIZE,
    IR_SLOTS,
    AvailablePlayer,
    ParsedLeagueWeek,
    ParsedMatchup,
    ParsedPlayer,
    PlayerPoints,
    Scoreboard,
    TeamRecord,
    game_not_started,
    game_started,
    parse_game_statuses,
    parse_ir_usage,
    parse_league_meta,
    parse_matchup,
    parse_page_week,
    parse_player_points,
    parse_projections,
    parse_roster,
    parse_scoreboard,
)
from fantasy_bot.yahoo.session import SessionStore, YahooSession

BASE = "https://football.fantasysports.yahoo.com/f1"
TIMEOUT = 45.0
log = structlog.get_logger(__name__)


class SessionExpiredError(RuntimeError):
    """The stored cookie no longer authenticates. A human must re-capture it."""


@dataclass(frozen=True, slots=True)
class TeamSnapshot:
    """One team's state for one week, verified."""

    team_id: str
    team_name: str
    league_name: str
    players: list[ParsedPlayer]
    projections: dict[str, float]
    matchup: ParsedMatchup
    report: VerificationReport
    # The week the PAGE says it rendered, which is not necessarily the week that
    # was asked for: Yahoo falls back to the current week without complaint.
    week: int | None = None
    points: dict[str, PlayerPoints] = field(default_factory=dict)
    game_statuses: dict[str, str] = field(default_factory=dict)
    # (used, total) IR slots as the page states them. None when absent.
    ir_usage: tuple[int, int] | None = None
    # Active spots (outside IR) with nobody in them, counted off a verified
    # read. None when not known, which every consumer treats as a full roster.
    open_roster_spots: int | None = None
    # Yahoo's own numbers, kept once `projections` has been blended with a
    # second source (`with_projections`). None while `projections` IS Yahoo's.
    yahoo_projections: dict[str, float] | None = None

    @property
    def starters(self) -> list[ParsedPlayer]:
        return [p for p in self.players if p.is_starter]

    @property
    def projected_total(self) -> float:
        return sum(self.projections.get(p.yahoo_id, 0.0) for p in self.starters)

    @property
    def published_total(self) -> float:
        """Our starters summed on YAHOO's numbers -- the scale Yahoo's two
        published totals are on. Equal to `projected_total` until a blend is
        applied, and the only correct thing to compare a published total with
        after one."""
        raw = self.projections if self.yahoo_projections is None else self.yahoo_projections
        return sum(raw.get(p.yahoo_id, 0.0) for p in self.starters)

    def with_projections(self, projections: dict[str, float]) -> TeamSnapshot:
        """This snapshot deciding on `projections`, with Yahoo's kept for the
        published-total arithmetic. Applied twice, Yahoo's are still the
        originals."""
        from dataclasses import replace

        original = self.projections if self.yahoo_projections is None else self.yahoo_projections
        return replace(self, projections=projections, yahoo_projections=original)

    @property
    def opponent_projection(self) -> float:
        """The published total that is NOT ours.

        Which is which is settled by summing our starters rather than trusting
        the page's order. Lives here rather than in a job because more than one
        caller needs it and each re-deriving it is how the labels got trusted
        before.

        Summed on Yahoo's numbers, never on blended ones and never on points
        scored: a blend moves our sum away from both published totals, and so
        would a Thursday starter's actual. A finished game keeps its projection
        cell, and Yahoo's total keeps counting that projection -- the ledger
        matched our projection sum to the cent on Fridays after a final Thursday
        game, Weeks 8-13 of 2026.

        Ours is the published total NEAREST that sum, not "the one within 0.05
        of it". The two agree whenever every projection cell parses. They differ
        while a starter's game is IN PROGRESS: his projection cell is missing,
        so he adds 0.0 to our sum while Yahoo's total still counts him, and
        nothing is within 0.05. The old rule then returned the first total,
        which on our own page is always ours. The Week 6 and Week 7 Sunday 09:30
        sweeps of 2026, both during a London game, recorded our own total as the
        opponent's. Nearest still misidentifies when the missing projections
        exceed half the gap between the teams, so a mismatch is logged.
        """
        totals = self.matchup.published_totals
        mine = self.published_total
        if len(totals) == 2:
            ours = min(range(2), key=lambda i: abs(totals[i] - mine))
            miss = abs(totals[ours] - mine)
            if miss > 0.05:
                # Expected only while a starter's game is in progress. Anything
                # else means the parse and the page disagree.
                log.warning(
                    "yahoo.opponent_total_inexact",
                    published_totals=list(totals),
                    our_sum=round(mine, 2),
                    miss=round(miss, 2),
                    gap=round(abs(totals[0] - totals[1]), 2),
                    started=sum(
                        game_started(self.game_statuses.get(p.yahoo_id, ""))
                        for p in self.starters
                    ),
                )
            return totals[1 - ours]
        others = [t for t in totals if abs(t - mine) > 0.05]
        return others[0] if others else mine

    @property
    def bye_starters(self) -> list[ParsedPlayer]:
        """Starters whose NFL team had no game this week.

        Leaving a player in through his bye is an ordinary manager mistake and
        it scores zero — but Yahoo renders the same en dash it renders for a
        game not yet played, forever. Without this distinction such a week is
        unscorable in both directions: the dash reads as "not final yet" and
        waits for a number that will never come, and if Yahoo instead prints
        0.00 the totals reconcile short and the parser gets blamed for what was
        actually a lineup error.
        """
        if self.week is None:
            return []
        return [
            p
            for p in self.starters
            if self.points.get(p.yahoo_id, PlayerPoints()).on_bye(self.week)
        ]

    @property
    def unscored_starters(self) -> list[ParsedPlayer]:
        """Starters with a dash in Fan Pts who had a game to play."""
        on_bye = {p.yahoo_id for p in self.bye_starters}
        return [
            p
            for p in self.starters
            if p.yahoo_id not in on_bye
            and self.points.get(p.yahoo_id, PlayerPoints()).actual is None
        ]

    @property
    def actual_total(self) -> float | None:
        """Sum of the starters' realized points, or None while any are unscored.

        None rather than a partial sum on purpose: this gets compared against
        Yahoo's published total, and a partial sum that matches nothing is far
        less dangerous than one that quietly does. A bye starter contributes
        0.0, which is what Yahoo scored him.
        """
        if self.unscored_starters:
            return None
        return sum(
            self.points.get(p.yahoo_id, PlayerPoints()).actual or 0.0 for p in self.starters
        )

    @property
    def games_pending(self) -> list[ParsedPlayer]:
        """Starters whose game has not kicked off, by the status line's shape."""
        return [
            p for p in self.starters if game_not_started(self.game_statuses.get(p.yahoo_id, ""))
        ]



def _get(client: httpx.Client, url: str) -> str:
    response = client.get(url)
    text = response.text
    # Yahoo answers an expired session with a login page, not a 401.
    if response.status_code != 200 or "login.yahoo.com" in str(response.url):
        raise SessionExpiredError(
            f"Yahoo returned {response.status_code} for {url} "
            f"(final URL {response.url}). The session cookie has probably expired."
        )
    if "data-ys-playerid" not in text and "Sign In" in text:
        raise SessionExpiredError(
            f"{url} rendered a signed-out page. Re-capture the session cookie."
        )
    return text


def fetch_team(
    *,
    session: YahooSession,
    league_id: str,
    team_id: str,
    expected_team_name: str,
    week: int | None,
    published_totals: ParsedMatchup | None = None,
) -> TeamSnapshot:
    """Fetch and verify one team's page, for a given week or the current one.

    `expected_team_name` is required, not optional. Reading the wrong team is the
    failure this signature exists to prevent, and a caller that cannot say whose
    roster it wants has no business fetching one.

    `week=None` asks for whatever Yahoo considers current and reports it back on
    the snapshot. A number asks for that week and is CHECKED against what the
    page says it rendered, because `?week=N` falls back to the current week in
    silence when N does not exist — which it does for week 1 in a league that
    starts scoring in week 2.

    `published_totals` is REQUIRED for any week that is not the current one. The
    team page carries Yahoo's two published totals in its ad block, and those
    describe the CURRENT week whatever week the table below them shows: the
    week-3 roster page publishes 106.64, week 2's figure, while its own starters
    project 103.65. Reconciling against them on a past week compares two
    different weeks — or, worse, coincidentally agrees. The scoreboard at
    `?matchup_week=N` publishes per-week totals and is the right source.
    """
    headers = {
        "Cookie": session.cookie_header,
        "User-Agent": session.user_agent,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = f"{BASE}/{league_id}/{team_id}"
    if week is not None:
        url = f"{url}?week={week}"
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        html = _get(client, url)

    roster = parse_roster(html)
    projections = parse_projections(html)
    matchup = published_totals if published_totals is not None else parse_matchup(html)
    meta = parse_league_meta(html)
    page_week = parse_page_week(html)
    points = parse_player_points(html)
    statuses = parse_game_statuses(html)

    report = verify_team_page(
        page_html=html,
        roster=roster,
        projections=projections,
        matchup=matchup,
        expected_team_name=expected_team_name,
        expected_week=week,
        on_bye=frozenset(
            pid
            for pid, player_points in points.items()
            if page_week is not None and player_points.on_bye(page_week)
        ),
        # A score on the row is the second signal: no unplayed page has one.
        started=frozenset(
            pid for pid in {*statuses, *points}
            if game_started(statuses.get(pid, ""))
            or (points.get(pid) is not None and points[pid].actual is not None)
        ),
    )

    structlog.get_logger(__name__).info(
        "yahoo.team_fetched",
        team_id=team_id,
        week=week,
        verified=report.passed,
        failures=report.failures,
    )
    return TeamSnapshot(
        team_id=team_id,
        team_name=meta.team_name,
        league_name=meta.league_name,
        players=roster.players,
        projections=projections,
        matchup=matchup,
        report=report,
        week=page_week,
        points=points,
        game_statuses=statuses,
        ir_usage=parse_ir_usage(html),
        open_roster_spots=max(
            0, ACTIVE_ROSTER_SIZE - sum(1 for p in roster.players if p.slot not in IR_SLOTS)
        ) if report.passed else None,
    )


# Seconds before the pre-flight retries an answer that was neither signed in
# nor signed out. Module-level so tests can zero it.
CHECK_RETRY_SECONDS = 30


def check_session(session: YahooSession, *, league_id: str) -> tuple[bool, str]:
    """Cheap liveness probe, run before any real work.

    Modeled on the newsletter pipeline's pre-flight: detecting a dead credential
    before doing the work is far cheaper than discovering it at a deadline.

    `(False, why)` is either a dead session or Yahoo not answering, and callers
    MUST tell them apart with `is_session_failure(why)`. Both used to page
    "Yahoo session expired", so one timeout or 503 told the user to re-capture a
    session that was fine. An unclear answer is retried once first.
    """
    alive, detail = _probe(session, league_id=league_id)
    if not alive and not is_session_failure(detail):
        time.sleep(CHECK_RETRY_SECONDS)
        alive, detail = _probe(session, league_id=league_id)
    if not alive:
        return False, detail
    return True, f"session alive (age {session.age_seconds / 3600:.0f}h)"


def _probe(session: YahooSession, *, league_id: str) -> tuple[bool, str]:
    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
            response = client.get(f"{BASE}/{league_id}")
    except httpx.HTTPError as exc:
        return False, f"could not reach Yahoo: {type(exc).__name__}: {exc}"
    alive, detail = _signed_in(response)
    if not alive and not is_session_failure(detail):
        detail = f"Yahoo answered {detail}, not a signed-in page"
    return alive, detail


def unreachable_message(why: str, consequence: str) -> str:
    """What to tell the user when the pre-flight could not reach Yahoo at all."""
    return (
        f"{why}\n\nThis is Yahoo not answering, not an expired session: nothing "
        f"needs re-capturing. {consequence}"
    )


def _signed_in(response: httpx.Response) -> tuple[bool, str]:
    """Did a page load end signed in? Shared by the probe and the refresh, so
    the two can never disagree about what "alive" means."""
    if "login.yahoo.com" in str(response.url):
        return False, "redirected to login — cookie expired"
    if response.status_code != 200:
        return False, f"HTTP {response.status_code}"
    if "data-ys-playerid" not in response.text and "Sign In" in response.text:
        return False, "signed-out page returned"
    return True, "signed in"


# What the jobs write when the session, and not something else, stopped them.
# `is_session_failure` reads breadcrumbs with these, so catch-up after a revival
# reruns exactly the jobs a dead cookie broke and never one that failed for its
# own reasons. tests/test_session_keepalive.py checks each against the message
# its producer actually writes.
SESSION_FAILURE_MARKERS = (
    "cookie expired",  # check_session, via the lineup and waiver pre-flights
    "cookie has probably expired",  # _get, a deeper page dying mid-job
    "signed-out page",  # check_session and _get, a 200 that rendered signed out
    "session_expired",  # run_week_outcomes, per week
    "no session stored",  # the lineup and outcome jobs, before any paste
    "Yahoo session is missing or expired",  # session-health and the keepalive
)


def is_session_failure(detail: str | None) -> bool:
    return any(marker in (detail or "") for marker in SESSION_FAILURE_MARKERS)


class UnsafeRedirectError(httpx.RequestError):
    """A request carrying the session was about to leave Yahoo, or leave TLS."""


def _yahoo_only(request: httpx.Request) -> None:
    """Refuse any request, redirect hops included, that is not https to Yahoo.

    httpx strips `Authorization` on a cross-origin redirect but NOT `Cookie`,
    so a client holding the session in a header would replay all of it — Mail
    included — to wherever a 302 pointed, and in cleartext if it pointed at
    http. Raised as a RequestError so every caller that already treats a
    transport failure as "could not read Yahoo" handles this one the same way.
    """
    host = request.url.host
    if request.url.scheme != "https" or not (host == "yahoo.com" or host.endswith(".yahoo.com")):
        raise UnsafeRedirectError(
            f"refused to send the Yahoo session to {request.url.scheme}://{host}",
            request=request,
        )


# Every client that carries the session uses this. Request hooks run for each
# redirect hop, which is the point.
YAHOO_ONLY = {"request": [_yahoo_only]}


@dataclass(frozen=True, slots=True)
class RefreshResult:
    """What one keepalive pass found. Names only — never a cookie value.

    `expired` is True only when Yahoo itself said so, by ending the chain on
    its sign-in page. A timeout, a 429 or a bot challenge is `alive=False,
    expired=False`: unknown, not dead, and never reported to the user as dead.
    """

    alive: bool
    detail: str
    rotated: tuple[str, ...] = ()
    saved: bool = False
    expired: bool = False


def _secure_cookie(name: str, value: str) -> Cookie:
    """A seeded cookie as Yahoo issues it: every Yahoo host, TLS only.

    `httpx.Cookies.set` cannot mark a cookie Secure, and an insecure jar
    cookie rides along on an http:// hop — the request guard refuses those
    hops anyway, and this makes the jar refuse them too.
    """
    return Cookie(
        version=0, name=name, value=value, port=None, port_specified=False,
        domain=".yahoo.com", domain_specified=True, domain_initial_dot=True,
        path="/", path_specified=True, secure=True, expires=None, discard=False,
        comment=None, comment_url=None, rest={},
    )


def refresh_session(
    store: SessionStore,
    *,
    league_id: str,
    transport: httpx.BaseTransport | None = None,
) -> RefreshResult:
    """Load the league page the way a browser would, and keep what Yahoo hands back.

    This is why the session used to die after about a week. Every fetch sent
    the captured `Cookie` header verbatim and discarded every `Set-Cookie` in
    the reply. When a short-lived cookie lapses, Yahoo does not log the browser
    out — it bounces through `login.yahoo.com/config/login?noPrompt=1`, re-issues
    the cookie from the long-lived `A1`/`A3`, and redirects back. A browser keeps
    the new cookie and stays signed in. A frozen header carries the old one into
    the next hop, lands on the sign-in page, and the session is declared dead
    while its credential was still good.

    Measured, not assumed: on 2026-10-13 the session every job had called dead
    since 10-08 came back signed in on the first pass of this function, and the
    cookie Yahoo had re-issued was `ucs` — not `T`, which is what this comment
    first guessed. Which cookie rotates is Yahoo's business; keeping whatever it
    sends is the fix.

    So this uses a real cookie jar, seeded Secure at `.yahoo.com`, with every
    hop refused unless it is https to a Yahoo host.

    Persists only from a chain that ended on the league page itself, and only
    cookies Yahoo scoped to `.yahoo.com`. A chain that ended anywhere else has
    nothing worth keeping, and a cookie set by any other host must never be
    replayed to Yahoo as if it were Yahoo's.
    """
    session = store.load()
    if session is None:
        return RefreshResult(False, "no Yahoo session stored", expired=True)

    seeded = session.cookies()
    jar = httpx.Cookies()
    for name, value in seeded.items():
        jar.jar.set_cookie(_secure_cookie(name, value))

    headers = {
        "User-Agent": session.user_agent,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        with httpx.Client(
            timeout=20.0,
            follow_redirects=True,
            headers=headers,
            cookies=jar,
            event_hooks=YAHOO_ONLY,
            transport=transport,
        ) as client:
            response = client.get(f"{BASE}/{league_id}")
            returned = list(client.cookies.jar)
    except httpx.HTTPError as exc:
        # The class name only. An httpx message can quote the URL, and nothing
        # about this request belongs in a breadcrumb or a page.
        return RefreshResult(False, f"could not reach Yahoo ({type(exc).__name__})")

    alive, detail = _signed_in(response)
    if not alive:
        return RefreshResult(False, detail, expired=_ended_signed_out(response))
    if response.url.host != "football.fantasysports.yahoo.com" or not (
        response.url.path.rstrip("/") == f"/f1/{league_id}" and league_id in response.text
    ):
        # A 200 somewhere other than the league — an interstitial, a consent
        # page. Not proof of life, and not proof of death either.
        return RefreshResult(False, f"ended on {response.url.host}{response.url.path}")

    # Updates and additions only, never removals: a cookie Yahoo expired in this
    # chain is one it no longer reads, but dropping one it still reads would kill
    # a working session. `.yahoo.com` only, which is where Yahoo issues every
    # auth cookie; a host-only copy on login.yahoo.com is never sent to the
    # fantasy hosts by a browser, so it must not be flattened into the header
    # that is.
    updates = {
        c.name: c.value
        for c in returned
        if c.domain == ".yahoo.com" and c.value and c.value != seeded.get(c.name)
    }
    rotated = tuple(sorted(updates))
    saved = store.save_refreshed(session, updates)
    log.info("yahoo.session_refreshed", rotated=list(rotated), saved=saved)
    return RefreshResult(True, detail, rotated, saved)


def _ended_signed_out(response: httpx.Response) -> bool:
    return "login.yahoo.com" in str(response.url) or (
        response.status_code == 200
        and "data-ys-playerid" not in response.text
        and "Sign In" in response.text
    )


# Positions queried separately. A single pos=O request sorted by rank returns
# 25 quarterbacks and nothing else, because Yahoo's rank ordering puts them
# first — a per-position sweep is the only way to see the whole wire.
SCAN_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DEF")


# A page holds 25 players, ranked by this week's projection. A role change is only
# priced for a player the listing returns, so with one page the waiver memo could
# not lift a receiver projected below about 6.0, the WR cutoff on 2026-11-01. These
# positions are where such a player lives. `count` is Yahoo's row offset.
_LISTING_OFFSETS = {"RB": (0, 25), "WR": (0, 25), "TE": (0, 25)}


def fetch_available(
    *,
    session: YahooSession,
    league_id: str,
    positions: tuple[str, ...] = SCAN_POSITIONS,
) -> list[AvailablePlayer]:
    """Every available player Yahoo will show us, across positions."""
    from fantasy_bot.ingest.yahoo_html import parse_available_players

    headers = {
        "Cookie": session.cookie_header,
        "User-Agent": session.user_agent,
        "Accept": "text/html,application/xhtml+xml",
    }
    found: dict[str, AvailablePlayer] = {}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        for position in positions:
            for offset in _LISTING_OFFSETS.get(position, (0,)):
                html = _get(
                    client,
                    f"{BASE}/{league_id}/players?status=A&pos={position}"
                    f"&sort=PTS&count={offset}",
                )
                for player in parse_available_players(html):
                    found.setdefault(player.yahoo_id, player)

    structlog.get_logger(__name__).info("yahoo.available_fetched", players=len(found))
    return list(found.values())


def fetch_league_settings(*, session: YahooSession, league_id: str):
    """League rules, read rather than assumed."""
    from fantasy_bot.ingest.league_settings import parse_league_settings

    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        return parse_league_settings(_get(client, f"{BASE}/{league_id}/settings"))


def fetch_waiver_priority(*, session: YahooSession, league_id: str, team_id: str) -> int | None:
    """Waiver position, which is printed on the team page."""
    from fantasy_bot.ingest.yahoo_html import parse_waiver_priority

    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        return parse_waiver_priority(_get(client, f"{BASE}/{league_id}/{team_id}"))


@dataclass(frozen=True, slots=True)
class TeamStanding:
    """Everything the team page says about where this team stands.

    Fetched as one page because Yahoo prints the record, the IR usage and the
    waiver position within a few hundred bytes of each other, and all three are
    inputs the waiver job previously either hardcoded or fetched separately.
    """

    record: TeamRecord | None
    waiver_priority: int | None
    ir_used: int | None
    ir_total: int | None


def fetch_team_standing(
    *, session: YahooSession, league_id: str, team_id: str
) -> TeamStanding:
    """Record, waiver position and IR usage, in one read of the team page."""
    from fantasy_bot.ingest.yahoo_html import (
        parse_ir_usage,
        parse_team_record,
        parse_waiver_priority,
    )

    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        page = _get(client, f"{BASE}/{league_id}/{team_id}")

    ir = parse_ir_usage(page)
    standing = TeamStanding(
        record=parse_team_record(page),
        waiver_priority=parse_waiver_priority(page),
        ir_used=ir[0] if ir else None,
        ir_total=ir[1] if ir else None,
    )
    structlog.get_logger(__name__).info(
        "yahoo.standing_fetched",
        record=None if standing.record is None else
        f"{standing.record.wins}-{standing.record.losses}-{standing.record.ties}",
        waiver_priority=standing.waiver_priority,
        ir=f"{standing.ir_used}/{standing.ir_total}",
    )
    return standing


def fetch_league_week(
    *, session: YahooSession, league_id: str, week: int
) -> ParsedLeagueWeek:
    """Every team's record and projected total for one week.

    This is where a real league scoring mean comes from. The alternative the
    waiver job used -- my own projected total -- is not a league mean at all,
    and it forces modelled win probability to 50% whatever the roster looks
    like. The /standings page cannot be used: it returns 200 but renders its
    table client-side, so the served HTML contains no team data.
    """
    from fantasy_bot.ingest.yahoo_html import parse_league_week

    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        return parse_league_week(_get(client, f"{BASE}/{league_id}?matchup_week={week}"))


def fetch_scoreboard(*, session: YahooSession, league_id: str, week: int) -> Scoreboard:
    """One week of published matchups: every team's actual and projected total.

    The only server-rendered source for what a team ACTUALLY scored in a given
    week. Like the team page it falls back to the current week without
    complaint, so the caller compares `Scoreboard.week` against what it asked
    for.
    """
    headers = {
        "Cookie": session.cookie_header,
        "User-Agent": session.user_agent,
        "Accept": "text/html,application/xhtml+xml",
    }
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        html = _get(
            client, f"{BASE}/{league_id}?matchup_week={week}&module=matchups&lhst=matchups"
        )
    board = parse_scoreboard(html)
    structlog.get_logger(__name__).info(
        "yahoo.scoreboard_fetched",
        requested_week=week,
        page_week=board.week,
        matchups=len(board.matchups),
    )
    return board


def fetch_current_week(*, session: YahooSession, league_id: str, team_id: str) -> int | None:
    """The week Yahoo currently considers live, in LEAGUE numbering.

    Asked rather than computed. A fantasy league's weeks are its own: this one
    plays weeks 2 through 17, so counting weeks from the NFL's opening Wednesday
    produces a week number that does not exist here.
    """
    headers = {"Cookie": session.cookie_header, "User-Agent": session.user_agent}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=headers,
                      event_hooks=YAHOO_ONLY) as client:
        return parse_page_week(_get(client, f"{BASE}/{league_id}/{team_id}"))
