"""Transport behavior for the Yahoo API client.

The client had no tests at all, which is how the retry predicate stayed wrong:
`retry_if_exception_type(YahooAPIError)` caught every error, so a 400 or a 403
was hammered four times with exponential backoff while `_is_retryable` — the
function written to prevent exactly that — was consulted only to decide whether
to log.

That is harmless on a read and dangerous on a write. AGENTS.md: "Yahoo write
returns non-2xx -> do not retry blindly." A half-applied transaction retried is
how you end up with two claims.
"""

from __future__ import annotations

import httpx
import pytest
import respx
import tenacity

from fantasy_bot.config import Settings
from fantasy_bot.yahoo.client import BASE_URL, YahooAPIError, YahooClient, YahooWriteBlockedError
from fantasy_bot.yahoo.oauth import TokenStore, YahooAuth, YahooToken


class MemoryTokenStore(TokenStore):
    def __init__(self) -> None:
        self._token = YahooToken(
            access_token="access", refresh_token="refresh", expires_at=2**31
        )

    def load(self) -> YahooToken | None:
        return self._token

    def save(self, token: YahooToken) -> None:
        self._token = token


def build_client(**overrides) -> YahooClient:
    settings = Settings(_env_file=None, **overrides)
    return YahooClient(settings, YahooAuth(settings, MemoryTokenStore()))


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    """Keep the retry semantics, drop the sleeping.

    Patching the wait rather than the stop condition, so the test still measures
    how many attempts actually happen.
    """
    monkeypatch.setattr(YahooClient._request_with_retry.retry, "wait", tenacity.wait_none())


class TestRetryPolicy:
    @respx.mock
    def test_a_client_error_is_attempted_exactly_once(self):
        """A 4xx is a bug in our request. Repeating it cannot fix it."""
        route = respx.get(f"{BASE_URL}/game/nfl").mock(
            return_value=httpx.Response(400, text="<error>bad request</error>")
        )
        with build_client() as client, pytest.raises(YahooAPIError) as exc:
            client.get("game/nfl")

        assert exc.value.status == 400
        assert route.call_count == 1

    @respx.mock
    def test_an_auth_error_is_attempted_exactly_once(self):
        """401 means the credential died. Hammering it is how you get rate-limited."""
        route = respx.get(f"{BASE_URL}/game/nfl").mock(return_value=httpx.Response(401))
        with build_client() as client, pytest.raises(YahooAPIError):
            client.get("game/nfl")

        assert route.call_count == 1

    @respx.mock
    def test_a_transient_server_error_is_retried(self):
        route = respx.get(f"{BASE_URL}/game/nfl").mock(return_value=httpx.Response(503))
        with build_client() as client, pytest.raises(YahooAPIError):
            client.get("game/nfl")

        assert route.call_count == 4

    @respx.mock
    def test_a_rate_limit_is_retried(self):
        route = respx.get(f"{BASE_URL}/game/nfl").mock(return_value=httpx.Response(429))
        with build_client() as client, pytest.raises(YahooAPIError):
            client.get("game/nfl")

        assert route.call_count == 4

    @respx.mock
    def test_it_recovers_when_a_transient_error_clears(self):
        ok = "<fantasy_content><game><game_key>470</game_key></game></fantasy_content>"
        respx.get(f"{BASE_URL}/game/nfl").mock(
            side_effect=[httpx.Response(503), httpx.Response(200, text=ok)]
        )
        with build_client() as client:
            data = client.get("game/nfl")

        assert data["fantasy_content"]["game"]["game_key"] == "470"


class TestWritesAreNeverRetried:
    """A retried write is how you get two claims.

    Retrying a read costs a round trip. A 503 or a timeout on a PUT/POST may well
    arrive *after* Yahoo accepted the transaction, so resending it submits the
    move twice — the exact failure D3 names. The unique constraint on
    proposed_action does not protect against this: it guards a second row, not a
    second HTTP request from one row.
    """

    @pytest.mark.parametrize("status", [503, 500, 502, 504, 429])
    @respx.mock
    def test_a_put_is_sent_once_even_on_a_retryable_status(self, status):
        route = respx.put(f"{BASE_URL}/team/470.l.1.t.1/roster").mock(
            return_value=httpx.Response(status)
        )
        client = build_client(bot_enabled=True, bot_dry_run=False)
        with client, pytest.raises(YahooAPIError):
            client.put("team/470.l.1.t.1/roster", "<fantasy_content/>")

        assert route.call_count == 1

    @respx.mock
    def test_a_post_is_sent_once_even_on_a_transport_error(self):
        """The 'did it land?' case: the claim may already be in."""
        route = respx.post(f"{BASE_URL}/league/470.l.1/transactions").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        client = build_client(bot_enabled=True, bot_dry_run=False)
        with client, pytest.raises(httpx.ReadTimeout):
            client.post("league/470.l.1/transactions", "<fantasy_content/>")

        assert route.call_count == 1

    @respx.mock
    def test_reads_still_retry(self):
        """The asymmetry is the point, so pin both halves of it."""
        route = respx.get(f"{BASE_URL}/game/nfl").mock(return_value=httpx.Response(503))
        with build_client() as client, pytest.raises(YahooAPIError):
            client.get("game/nfl")

        assert route.call_count == 4


class TestWriteGate:
    """Writes are refused unless BOT_ENABLED and not BOT_DRY_RUN.

    Deliberately redundant with the gate in execute/: an accidental import of
    this client from a notebook or a test must not be able to touch the league.
    """

    @pytest.mark.parametrize(
        ("enabled", "dry_run"),
        [(False, True), (False, False), (True, True)],
    )
    @respx.mock
    def test_a_write_is_blocked_unless_both_switches_agree(self, enabled, dry_run):
        route = respx.put(f"{BASE_URL}/team/470.l.1.t.1/roster").mock(
            return_value=httpx.Response(200)
        )
        client = build_client(bot_enabled=enabled, bot_dry_run=dry_run)
        with client, pytest.raises(YahooWriteBlockedError):
            client.put("team/470.l.1.t.1/roster", "<fantasy_content/>")

        # The point: it never reached the network.
        assert route.call_count == 0

    @respx.mock
    def test_a_write_goes_through_when_both_switches_allow_it(self):
        route = respx.put(f"{BASE_URL}/team/470.l.1.t.1/roster").mock(
            return_value=httpx.Response(200, text="")
        )
        client = build_client(bot_enabled=True, bot_dry_run=False)
        with client:
            client.put("team/470.l.1.t.1/roster", "<fantasy_content/>")

        assert route.call_count == 1
