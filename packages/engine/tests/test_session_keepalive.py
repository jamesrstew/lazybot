"""The session keepalive, and the catch-up that follows a revival.

The fake Yahoo here reproduces the redirect chain production logged on
2026-10-13 when the session "expired": the league page bounces to
`login.yahoo.com/config/login?noPrompt=1`, which re-issues a cookie from `A3`
and redirects back. The fake rotates `T`; the live one rotated `ucs`, and the
mechanism under test is the same either way. A client that keeps the re-issued
cookie comes back signed in; one that replays the captured header does not —
and the first test class pins that difference, so reverting to a header fails
here.
"""

from __future__ import annotations

import os
import stat
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings, get_settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import RunBreadcrumb
from fantasy_bot.ingest import yahoo_fetch
from fantasy_bot.ingest.yahoo_fetch import (
    YAHOO_ONLY,
    RefreshResult,
    SessionExpiredError,
    is_session_failure,
    refresh_session,
)
from fantasy_bot.jobs import scheduler as sched
from fantasy_bot.yahoo.session import SessionStore, YahooSession

LEAGUE = "424242"
LEAGUE_URL = f"https://football.fantasysports.yahoo.com/f1/{LEAGUE}"
ATS_URL = "https://login.yahoo.com/config/login?noPrompt=1&.done=" + LEAGUE_URL
SIGN_IN_URL = "https://login.yahoo.com/?.src=Fantasy"
SIGNED_IN_PAGE = f'<a href="/f1/{LEAGUE}/9">My Team</a><div data-ys-playerid="33393"></div>'
CAPTURED = (
    "A1=d=a1value; A3=d=a3value; T=z=OLD&sk=old; Y=v=1&n=y; "
    "GUC=guc; SPT=spt; F=f" + "; PAD=" + "x" * 200
)


class FakeYahoo:
    """Yahoo's silent re-auth, closely enough to matter.

    `t_valid` is the T value the league page accepts; anything else bounces to
    the noPrompt hop. That hop re-issues T (and A3, if `rotate_a3`) only while
    `a3_valid`.
    """

    def __init__(
        self, *, t_valid: str = "z=NEW&sk=new", a3_valid: bool = True, rotate_a3: bool = False
    ) -> None:
        self.t_valid = t_valid
        self.a3_valid = a3_valid
        self.rotate_a3 = rotate_a3
        self.cookies_seen: dict[str, str] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        sent = dict(
            part.strip().split("=", 1)
            for part in request.headers.get("cookie", "").split(";")
            if "=" in part
        )
        self.cookies_seen[f"{request.url.scheme}://{request.url.host}"] = request.headers.get(
            "cookie", ""
        )
        if request.url.host == "football.fantasysports.yahoo.com":
            if sent.get("T") == self.t_valid:
                return httpx.Response(200, text=SIGNED_IN_PAGE)
            return httpx.Response(302, headers={"location": ATS_URL})
        if request.url.host == "login.yahoo.com":
            if "noPrompt" in str(request.url) and self.a3_valid and "A3" in sent:
                cookies = [
                    ("set-cookie", f"T={self.t_valid}; Domain=.yahoo.com; Path=/; Secure"),
                    ("set-cookie", "Y=v=1&n=y2; Domain=.yahoo.com; Path=/; Secure"),
                ]
                if self.rotate_a3:
                    cookies.append(("set-cookie", "A3=d=a3new; Domain=.yahoo.com; Path=/; Secure"))
                return httpx.Response(302, headers=[("location", LEAGUE_URL), *cookies])
            if "noPrompt" in str(request.url):
                return httpx.Response(302, headers={"location": SIGN_IN_URL})
            return httpx.Response(200, text="<button>Sign In</button>")
        return httpx.Response(200, text="elsewhere")

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)


@pytest.fixture
def store(tmp_path) -> SessionStore:
    s = SessionStore(tmp_path / "yahoo_session.json")
    s.save(YahooSession(cookie_header=CAPTURED, user_agent="UA", captured_at=1000.0))
    return s


class TestTheFrozenHeaderWasTheBug:
    def test_a_frozen_header_lands_on_sign_in_against_the_same_yahoo(self):
        """The old transport, against the same fake: the re-issued T is thrown
        away and the chain ends signed out. This is the production incident."""
        with httpx.Client(
            headers={"Cookie": CAPTURED}, follow_redirects=True, transport=FakeYahoo().transport
        ) as client:
            response = client.get(LEAGUE_URL)
        assert "login.yahoo.com" in str(response.url)

    def test_the_jar_comes_back_signed_in(self, store):
        result = refresh_session(store, league_id=LEAGUE, transport=FakeYahoo().transport)
        assert result.alive


class TestTheRefreshKeepsWhatYahooRotates:
    def test_an_expired_t_is_renewed_through_the_silent_reauth(self, store):
        result = refresh_session(store, league_id=LEAGUE, transport=FakeYahoo().transport)

        assert result.alive
        assert result.rotated == ("T", "Y")
        assert result.saved
        cookies = store.load().cookies()
        assert cookies["T"] == "z=NEW&sk=new"
        assert cookies["Y"] == "v=1&n=y2"

    def test_the_next_pass_needs_no_reauth_at_all(self, store):
        yahoo = FakeYahoo()
        refresh_session(store, league_id=LEAGUE, transport=yahoo.transport)
        yahoo.cookies_seen.clear()

        again = refresh_session(store, league_id=LEAGUE, transport=yahoo.transport)

        assert again.alive and again.rotated == ()
        assert "https://login.yahoo.com" not in yahoo.cookies_seen

    def test_cookies_it_did_not_rotate_are_kept_verbatim(self, store):
        refresh_session(store, league_id=LEAGUE, transport=FakeYahoo().transport)
        cookies = store.load().cookies()
        original = YahooSession(CAPTURED, "", 0).cookies()
        for name in ("A1", "A3", "GUC", "SPT", "F", "PAD"):
            assert cookies[name] == original[name]

    def test_a_rotated_t_alone_does_not_make_the_session_younger(self, store):
        """T is renewed FROM A3, so A3 keeps aging; the age must keep saying so."""
        refresh_session(store, league_id=LEAGUE, transport=FakeYahoo().transport)
        after = store.load()
        assert after.rotated_at == 0.0
        assert time.time() - after.verified_at < 60

    def test_a_rotated_a3_does(self, store):
        refresh_session(store, league_id=LEAGUE, transport=FakeYahoo(rotate_a3=True).transport)
        after = store.load()
        assert after.age_seconds < 60
        assert after.captured_at == 1000.0


class TestADeadOrUnknownSessionIsNotSaved:
    def test_a_dead_a3_is_expired(self, store):
        before = store.load()
        result = refresh_session(
            store, league_id=LEAGUE, transport=FakeYahoo(a3_valid=False).transport
        )
        assert not result.alive and result.expired
        assert "cookie expired" in result.detail
        assert store.load() == before

    def test_a_transport_error_is_unknown_and_quotes_nothing(self, store):
        def boom(request):
            raise httpx.ConnectError(f"down {request.url}", request=request)

        result = refresh_session(store, league_id=LEAGUE, transport=httpx.MockTransport(boom))
        assert not result.alive and not result.expired
        assert result.detail == "could not reach Yahoo (ConnectError)"

    def test_a_rate_limit_is_unknown_not_expired(self, store):
        result = refresh_session(
            store,
            league_id=LEAGUE,
            transport=httpx.MockTransport(lambda r: httpx.Response(429, text="slow down")),
        )
        assert not result.alive and not result.expired

    def test_no_session_stored(self, tmp_path):
        result = refresh_session(SessionStore(tmp_path / "none.json"), league_id=LEAGUE)
        assert not result.alive and result.expired


class TestTheSessionNeverLeavesYahooOrTLS:
    def _redirecting_to(self, target: str, yahoo: FakeYahoo):
        def handler(request):
            if request.url.host == "football.fantasysports.yahoo.com":
                return httpx.Response(302, headers={"location": target})
            return yahoo.handler(request)

        return httpx.MockTransport(handler)

    def test_a_redirect_off_yahoo_is_refused_and_nothing_is_saved(self, store):
        before = store.load()
        yahoo = FakeYahoo()
        result = refresh_session(
            store, league_id=LEAGUE, transport=self._redirecting_to("https://evil.example/", yahoo)
        )
        assert "https://evil.example" not in yahoo.cookies_seen
        assert not result.alive and not result.expired
        assert store.load() == before

    def test_a_plain_http_hop_inside_yahoo_is_refused(self, store):
        yahoo = FakeYahoo()
        result = refresh_session(
            store,
            league_id=LEAGUE,
            transport=self._redirecting_to("http://login.yahoo.com/x", yahoo),
        )
        assert "http://login.yahoo.com" not in yahoo.cookies_seen
        assert not result.alive

    def test_a_cookie_another_host_sets_is_never_kept(self, store):
        """Only `.yahoo.com` cookies are merged. A host-only cookie on
        login.yahoo.com is not one a browser sends to the fantasy hosts."""

        def handler(request):
            if request.url.host == "login.yahoo.com":
                return httpx.Response(
                    302,
                    headers=[
                        ("location", LEAGUE_URL + "?x=1"),
                        ("set-cookie", "T=z=HOSTONLY; Path=/; Secure"),
                        ("set-cookie", "ZZ=junk; Path=/; Secure"),
                    ],
                )
            if "x=1" in str(request.url):
                return httpx.Response(200, text=SIGNED_IN_PAGE)
            return httpx.Response(302, headers={"location": ATS_URL})

        result = refresh_session(store, league_id=LEAGUE, transport=httpx.MockTransport(handler))
        assert result.rotated == ()
        assert "ZZ" not in store.load().cookies()
        assert store.load().cookies()["T"] == "z=OLD&sk=old"

    def test_a_200_somewhere_other_than_the_league_is_not_alive(self, store):
        def handler(request):
            if request.url.path == f"/f1/{LEAGUE}":
                return httpx.Response(302, headers={"location": "https://guce.yahoo.com/consent"})
            return httpx.Response(200, text="Please accept our cookies")

        result = refresh_session(store, league_id=LEAGUE, transport=httpx.MockTransport(handler))
        assert not result.alive and not result.expired and not result.saved

    @pytest.mark.parametrize(
        "target", ["https://evil.example/", "http://football.fantasysports.yahoo.com/"]
    )
    def test_the_old_header_fetchers_refuse_the_same_hops(self, target):
        """Every legacy fetcher carries the session in a header, which httpx
        does NOT strip on a cross-origin redirect. YAHOO_ONLY is what stops it."""
        seen: list[str] = []

        def handler(request):
            seen.append(f"{request.url.scheme}://{request.url.host}")
            if (
                request.url.host == "football.fantasysports.yahoo.com"
                and request.url.scheme == "https"
            ):
                return httpx.Response(302, headers={"location": target})
            return httpx.Response(200, text="")

        with (
            httpx.Client(
                headers={"Cookie": CAPTURED},
                follow_redirects=True,
                event_hooks=YAHOO_ONLY,
                transport=httpx.MockTransport(handler),
            ) as client,
            pytest.raises(httpx.RequestError),
        ):
            client.get(LEAGUE_URL)
        assert seen == ["https://football.fantasysports.yahoo.com"]

    def test_every_header_fetcher_is_guarded(self):
        import inspect

        source = inspect.getsource(yahoo_fetch)
        assert source.count("follow_redirects=True") == source.count("event_hooks=YAHOO_ONLY")


class TestTheStore:
    def test_the_file_is_owner_only_and_no_temp_file_is_left(self, store, tmp_path):
        mode = stat.S_IMODE(os.stat(tmp_path / "yahoo_session.json").st_mode)
        assert mode == 0o600
        assert [p.name for p in tmp_path.iterdir()] == ["yahoo_session.json"]

    def test_a_paste_mid_refresh_wins(self, store):
        yahoo = FakeYahoo()
        pasted = YahooSession(
            cookie_header=CAPTURED.replace("T=z=OLD", "T=z=PASTED"),
            user_agent="UA2",
            captured_at=time.time(),
        )

        def handler(request):
            if request.url.host == "login.yahoo.com" and store.load().user_agent == "UA":
                store.save(pasted)
            return yahoo.handler(request)

        result = refresh_session(store, league_id=LEAGUE, transport=httpx.MockTransport(handler))
        assert result.alive and not result.saved
        assert store.load() == pasted


class TestSessionFailuresAreRecognized:
    @pytest.mark.parametrize(
        "detail",
        [
            # Verbatim from production breadcrumbs, 2026-10-08 to 2026-10-13.
            "redirected to login — cookie expired",
            "weeks that could not be scored: {1: 'session_expired', 5: 'session_expired'}",
            "Yahoo session is missing or expired",
            # weekly.py and outcomes.py, before any paste.
            "no session stored",
        ],
    )
    def test_known_details(self, detail):
        assert is_session_failure(detail)

    @pytest.mark.parametrize(
        "page",
        [
            httpx.Response(200, text="<button>Sign In</button>"),
            httpx.Response(302, headers={"location": SIGN_IN_URL}),
        ],
    )
    def test_a_job_dying_on_a_deeper_page_is_recognized(self, page):
        """`_get`'s own message, produced rather than copied, so a reworded
        raise is caught here instead of silently dropping out of catch-up."""

        def handler(request):
            return page if request.url.host != "login.yahoo.com" else httpx.Response(200)

        with (
            httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as c,
            pytest.raises(SessionExpiredError) as raised,
        ):
            yahoo_fetch._get(c, LEAGUE_URL + "/9")
        assert is_session_failure(f"SessionExpiredError: {raised.value}")

    @pytest.mark.parametrize(
        "detail",
        [
            "starter_count: 8 starters, expected 9",
            "telegram unusable: 401",
            "keepalive could not confirm the session: could not reach Yahoo (ReadTimeout)",
            "",
            None,
        ],
    )
    def test_other_failures_are_not(self, detail):
        assert not is_session_failure(detail)


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.setattr(sched, "KEEPALIVE_RETRY_SECONDS", 0)
    s = Settings(
        _env_file=None,
        bot_enabled=True,
        bot_dry_run=True,
        data_dir=str(tmp_path),
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        yahoo_league_id=LEAGUE,
        yahoo_team_id="9",
    )
    SQLModel.metadata.create_all(get_engine(s))
    return s


def crumb(settings, job, status, detail, started):
    with Session(get_engine(settings)) as db:
        db.add(
            RunBreadcrumb(
                job=job,
                status=status,
                started_at=started,
                last_stage="x",
                stages=[],
                errors=[],
                detail=detail,
            )
        )
        db.commit()


EXPIRED = "redirected to login — cookie expired"


def pt(y, m, d, h, mi):
    return datetime(y, m, d, h, mi, tzinfo=sched.PACIFIC).astimezone(UTC)


class TestCatchUpPicksExactlyWhatTheSessionBroke:
    def test_todays_failures_in_running_order(self, settings):
        """2026-10-13 as it happened, checked that evening."""
        crumb(
            settings,
            "tuesday-outcomes",
            "failed",
            "{5: 'session_expired'}",
            pt(2026, 10, 13, 6, 20),
        )
        crumb(settings, "tuesday-waivers", "failed", EXPIRED, pt(2026, 10, 13, 6, 40))
        crumb(settings, "sunday-sweep", "failed", EXPIRED, pt(2026, 10, 11, 9, 30))
        crumb(settings, "friday-lineup", "failed", EXPIRED, pt(2026, 10, 9, 15, 25))

        due = sched.jobs_to_catch_up(settings, now=pt(2026, 10, 13, 17, 0))
        assert due == ["tuesday-outcomes", "tuesday-waivers"]

    def test_waivers_are_not_replayed_after_yahoos_claim_run(self, settings):
        crumb(settings, "tuesday-waivers", "failed", EXPIRED, pt(2026, 10, 13, 6, 40))
        assert sched.jobs_to_catch_up(settings, now=pt(2026, 10, 14, 0, 59)) == ["tuesday-waivers"]
        assert sched.jobs_to_catch_up(settings, now=pt(2026, 10, 14, 1, 0)) == []

    def test_the_sweep_is_not_replayed_after_the_lock(self, settings):
        crumb(settings, "sunday-sweep", "failed", EXPIRED, pt(2026, 10, 18, 9, 30))
        assert sched.jobs_to_catch_up(settings, now=pt(2026, 10, 18, 9, 50)) == ["sunday-sweep"]
        assert sched.jobs_to_catch_up(settings, now=pt(2026, 10, 18, 9, 56)) == []

    def test_outcomes_are_worth_rerunning_days_later(self, settings):
        crumb(
            settings,
            "tuesday-outcomes",
            "failed",
            "{5: 'session_expired'}",
            pt(2026, 10, 13, 6, 20),
        )
        assert sched.jobs_to_catch_up(settings, now=pt(2026, 10, 17, 12, 0)) == ["tuesday-outcomes"]

    def test_a_job_that_has_since_succeeded_is_left_alone(self, settings):
        crumb(
            settings, "tuesday-waivers", "failed", EXPIRED, datetime.now(UTC) - timedelta(hours=2)
        )
        crumb(settings, "tuesday-waivers", "success", "ok", datetime.now(UTC) - timedelta(hours=1))
        assert sched.jobs_to_catch_up(settings) == []

    def test_a_job_running_now_is_left_alone(self, settings):
        crumb(settings, "friday-lineup", "failed", EXPIRED, datetime.now(UTC) - timedelta(hours=2))
        crumb(settings, "friday-lineup", "running", "", datetime.now(UTC))
        assert sched.jobs_to_catch_up(settings) == []

    def test_a_failure_of_its_own_is_not_replayed(self, settings):
        crumb(settings, "friday-lineup", "failed", "starter_count: 8", datetime.now(UTC))
        assert sched.jobs_to_catch_up(settings) == []

    def test_only_one_catch_up_runs_at_a_time(self, settings, monkeypatch):
        monkeypatch.setattr(sched, "jobs_to_catch_up", lambda _s: ["friday-lineup"])
        assert sched._CATCH_UP_LOCK.acquire(blocking=False)
        try:
            assert sched.catch_up(settings) == []
        finally:
            sched._CATCH_UP_LOCK.release()


class FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple] = []

    def send(self, title, body, level=None):
        self.sent.append((title, body, level))


@pytest.fixture
def wired(settings, monkeypatch):
    notifier = FakeNotifier()
    ran: list[str] = []
    monkeypatch.setattr(sched, "TelegramNotifier", lambda *_a, **_k: notifier)
    monkeypatch.setattr(sched, "_catch_up_runner", lambda _s, job_id: lambda: ran.append(job_id))
    store = SessionStore(f"{settings.data_dir}/yahoo_session.json")
    store.save(YahooSession(CAPTURED, "UA", time.time() - 86400))
    return notifier, ran, store


def refresh_with(monkeypatch, yahoo: FakeYahoo | httpx.MockTransport):
    transport = yahoo.transport if isinstance(yahoo, FakeYahoo) else yahoo
    monkeypatch.setattr(
        sched,
        "refresh_session",
        lambda store, **kw: refresh_session(store, transport=transport, **kw),
    )


def latest(settings, job="session-keepalive") -> RunBreadcrumb:
    with Session(get_engine(settings)) as db:
        rows = db.exec(select(RunBreadcrumb).where(RunBreadcrumb.job == job)).all()
        return max(rows, key=lambda r: r.id)


class TestTheKeepaliveJob:
    def test_a_revival_reruns_what_was_missed_and_says_so(self, settings, wired, monkeypatch):
        notifier, ran, _ = wired
        crumb(settings, "tuesday-outcomes", "failed", "{5: 'session_expired'}", datetime.now(UTC))
        crumb(settings, "tuesday-waivers", "failed", EXPIRED, datetime.now(UTC))
        monkeypatch.setitem(
            sched.CATCH_UP_HORIZON, "tuesday-waivers", lambda s: s + timedelta(days=1)
        )
        refresh_with(monkeypatch, FakeYahoo())

        sched.session_keepalive(settings)

        assert ran == ["tuesday-outcomes", "tuesday-waivers"]
        assert "reran missed jobs" in notifier.sent[0][0]
        assert latest(settings).status == "success"

    def test_a_healthy_pass_is_silent(self, settings, wired, monkeypatch):
        notifier, ran, _ = wired
        refresh_with(monkeypatch, FakeYahoo())
        sched.session_keepalive(settings)
        assert ran == [] and notifier.sent == []

    def test_a_death_pages_once_not_every_pass(self, settings, wired, monkeypatch):
        notifier, ran, store = wired
        refresh_with(monkeypatch, FakeYahoo())
        sched.session_keepalive(settings)  # verified alive
        refresh_with(monkeypatch, FakeYahoo(t_valid="other", a3_valid=False))

        sched.session_keepalive(settings)
        assert [t for t, *_ in notifier.sent] == ["Yahoo session expired"]
        assert is_session_failure(latest(settings).detail)

        store.save(replace(store.load(), verified_at=time.time() - 9 * 3600))
        sched.session_keepalive(settings)
        assert len(notifier.sent) == 1
        assert ran == []

    def test_a_session_replaced_mid_check_is_not_called_expired(
        self, settings, wired, monkeypatch
    ):
        """The minter's push landing while this pass tested the old cookies:
        the death is of a session nobody uses any more."""
        notifier, _, store = wired
        refresh_with(monkeypatch, FakeYahoo())
        sched.session_keepalive(settings)  # verified alive
        refresh_with(monkeypatch, FakeYahoo(t_valid="other", a3_valid=False))
        dead = sched.refresh_session

        def push_lands(store_, **kw):
            result = dead(store_, **kw)
            store_.save(YahooSession("T=fresh; Y=fresh", "UA", time.time()))
            return result

        monkeypatch.setattr(sched, "refresh_session", push_lands)
        sched.session_keepalive(settings)

        assert notifier.sent == []
        assert latest(settings).status == "success"

    def test_a_bad_paste_pages_right_away(self, settings, wired, monkeypatch):
        notifier, _, store = wired
        store.save(YahooSession(CAPTURED, "UA", time.time()))  # just pasted
        refresh_with(monkeypatch, FakeYahoo(t_valid="other", a3_valid=False))
        sched.session_keepalive(settings)
        assert [t for t, *_ in notifier.sent] == ["Yahoo session expired"]

    def test_an_outage_is_retried_and_never_called_an_expiry(self, settings, wired, monkeypatch):
        notifier, ran, store = wired
        store.save(replace(store.load(), verified_at=time.time()))
        calls = []

        def down(request):
            calls.append(1)
            raise httpx.ReadTimeout("slow", request=request)

        refresh_with(monkeypatch, httpx.MockTransport(down))
        sched.session_keepalive(settings)

        assert len(calls) == 2  # retried once
        assert notifier.sent == []
        crumb_ = latest(settings)
        assert crumb_.status == "failed"
        assert not is_session_failure(crumb_.detail)
        assert ran == []


class TestTheRefreshEndpoint:
    @pytest.fixture
    def client(self, tmp_path, monkeypatch):
        from fantasy_bot.api import session_routes
        from fantasy_bot.api.app import create_app

        monkeypatch.setenv("ENGINE_API_KEY", "k")
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
        monkeypatch.setenv("DATA_DIR", str(tmp_path))
        monkeypatch.setenv("BOT_ENABLED", "false")
        monkeypatch.setenv("YAHOO_LEAGUE_ID", LEAGUE)
        get_settings.cache_clear()
        session_routes.get_session_store.cache_clear()
        SQLModel.metadata.create_all(get_engine(get_settings()))
        SessionStore(tmp_path / "yahoo_session.json").save(YahooSession(CAPTURED, "UA", 1000.0))
        with TestClient(create_app()) as c:
            yield c
        get_settings.cache_clear()
        session_routes.get_session_store.cache_clear()

    def test_it_needs_the_key(self, client):
        assert client.post("/admin/session/refresh").status_code == 401

    def test_it_reports_names_and_never_values(self, client, monkeypatch):
        transport = FakeYahoo().transport
        monkeypatch.setattr(
            yahoo_fetch,
            "refresh_session",
            lambda store, **kw: refresh_session(store, transport=transport, **kw),
        )
        response = client.post("/admin/session/refresh", headers={"X-API-Key": "k"})

        body = response.json()
        assert body["alive"] and body["rotated"] == ["T", "Y"]
        for secret in ("z=NEW", "a1value", "a3value", "n=y2"):
            assert secret not in response.text

    def test_a_dead_session_is_reported(self, client, monkeypatch):
        monkeypatch.setattr(
            yahoo_fetch,
            "refresh_session",
            lambda *_a, **_k: RefreshResult(
                False, "redirected to login — cookie expired", expired=True
            ),
        )
        body = client.post("/admin/session/refresh", headers={"X-API-Key": "k"}).json()
        assert body["alive"] is False and body["catching_up"] == []


class TestTheDailyHealthCheckAgreesWithTheKeepalive:
    def test_a_verified_session_past_the_old_age_threshold_is_quiet(
        self, settings, wired, monkeypatch
    ):
        """Production on 2026-10-13: 12.4 days old, alive, renewed. Before this,
        07:05 would have paged "getting old" every day from then on."""
        notifier, _, store = wired
        old = time.time() - (sched.SESSION_WARN_AFTER_DAYS + 1) * 86400
        store.save(replace(store.load(), captured_at=old, verified_at=time.time() - 3600))
        refresh_with(monkeypatch, FakeYahoo())

        assert sched._session_health(settings) is True
        assert notifier.sent == []

    def test_a_session_no_keepalive_has_verified_still_warns_by_age(
        self, settings, wired, monkeypatch
    ):
        notifier, _, store = wired
        old = time.time() - (sched.SESSION_WARN_AFTER_DAYS + 1) * 86400
        store.save(replace(store.load(), captured_at=old))
        refresh_with(monkeypatch, FakeYahoo())

        assert sched._session_health(settings) is True
        assert notifier.sent[0][0] == "Yahoo session is getting old"

    def test_an_unreachable_yahoo_is_not_called_an_expiry(self, settings, wired, monkeypatch):
        """Nor paged at all: the keepalive owns an unreachable Yahoo, and paging
        here doubled up with the watchdog for a single blip."""
        notifier, _, _ = wired
        calls = []

        def down(request):
            calls.append(request)
            raise httpx.ReadTimeout("slow", request=request)

        monkeypatch.setattr(sched, "KEEPALIVE_RETRY_SECONDS", 0)
        refresh_with(monkeypatch, httpx.MockTransport(down))

        assert sched._session_health(settings) is None
        assert notifier.sent == []
        assert len(calls) >= 2  # retried once before giving up

    def test_one_blip_then_an_answer_is_alive(self, settings, wired, monkeypatch):
        notifier, _, _ = wired
        healthy = FakeYahoo()
        calls = []

        def flaky(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ReadTimeout("slow", request=request)
            return healthy.handler(request)

        monkeypatch.setattr(sched, "KEEPALIVE_RETRY_SECONDS", 0)
        refresh_with(monkeypatch, httpx.MockTransport(flaky))

        assert sched._session_health(settings) is True
        assert notifier.sent == []

    def test_a_real_expiry_still_pages(self, settings, wired, monkeypatch):
        notifier, _, _ = wired
        refresh_with(monkeypatch, FakeYahoo(t_valid="other", a3_valid=False))
        assert sched._session_health(settings) is False
        assert notifier.sent[0][0] == "Yahoo session expired"


class TestThePreflightRetriesAnUnclearAnswer:
    def test_one_blip_is_retried_and_passes(self, monkeypatch):
        answers = iter([(False, "could not reach Yahoo: ReadTimeout"), (True, "signed in")])
        monkeypatch.setattr(yahoo_fetch, "_probe", lambda *_a, **_k: next(answers))
        monkeypatch.setattr(yahoo_fetch, "CHECK_RETRY_SECONDS", 0)
        session = YahooSession(cookie_header="A=1", user_agent="ua", captured_at=time.time())
        alive, _ = yahoo_fetch.check_session(session, league_id="1")
        assert alive is True

    def test_a_dead_cookie_is_not_retried(self, monkeypatch):
        calls = []

        def probe(*_a, **_k):
            calls.append(1)
            return False, "redirected to login — cookie expired"

        monkeypatch.setattr(yahoo_fetch, "_probe", probe)
        session = YahooSession(cookie_header="A=1", user_agent="ua", captured_at=time.time())
        alive, why = yahoo_fetch.check_session(session, league_id="1")
        assert (alive, len(calls)) == (False, 1)
        assert yahoo_fetch.is_session_failure(why)
