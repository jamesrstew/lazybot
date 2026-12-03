from __future__ import annotations

import logging

from fastapi.testclient import TestClient

from fantasy_bot.api.app import create_app
from fantasy_bot.config import get_settings


def test_health_reports_kill_switch_state():
    with TestClient(create_app()) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    # Defaults must be safe: nothing may write until both switches are set.
    assert body["writes_allowed"] is False


def test_auth_status_reports_disconnected_without_a_token():
    with TestClient(create_app()) as client:
        body = client.get("/auth/yahoo/status").json()
    assert body["connected"] is False


def test_http_clients_do_not_log_request_urls_with_their_secrets():
    # httpx logs each URL at INFO, and Telegram's contains the bot token.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)
    with TestClient(create_app()):
        # Their own level, not the effective one: under pytest the root logger
        # may already sit at WARNING, which would pass without the fix.
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING


class TestDeployIsIdentifiable:
    """A merge that built but never rolled out used to look exactly like one
    that did: /health reported the same body either way, and the only other
    public signal was the OpenAPI spec. This shipped after a deploy was assumed
    live and was not."""

    def test_health_reports_the_running_commit(self, monkeypatch):
        from fastapi.testclient import TestClient

        from fantasy_bot.api.app import create_app

        monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", "177ede7f5859834020c1859a")
        with TestClient(create_app()) as client:
            body = client.get("/health").json()
        assert body["commit"] == "177ede7f5859"

    def test_an_unknown_commit_is_empty_rather_than_invented(self, monkeypatch):
        from fastapi.testclient import TestClient

        from fantasy_bot.api.app import create_app

        for name in ("RAILWAY_GIT_COMMIT_SHA", "GIT_COMMIT_SHA", "SOURCE_COMMIT"):
            monkeypatch.delenv(name, raising=False)
        with TestClient(create_app()) as client:
            assert client.get("/health").json()["commit"] == ""


class TestSubmitStaysDocumented:
    def test_every_submission_model_is_in_the_spec(self):
        """The submit body is a dict so it can validate per job, which erases
        the request schema from /docs unless it is put back deliberately."""
        from fantasy_bot.api.app import create_app

        spec = create_app().openapi()
        schemas = spec["components"]["schemas"]
        for name in (
            "UsageAdjustmentSubmission",
            "WaiverMemoSubmission",
            "NarrativeSubmission",
            "TradeVerdict",
            "RoleChange",
        ):
            assert name in schemas, f"{name} missing from the OpenAPI spec"

    def test_the_request_body_references_only_schemas_that_exist(self):
        from fantasy_bot.api.app import create_app

        spec = create_app().openapi()
        body = spec["paths"]["/routines/{job}/submit"]["post"]["requestBody"]
        refs = [o["$ref"] for o in body["content"]["application/json"]["schema"]["oneOf"]]
        assert refs, "submit endpoint documents no request body"
        for ref in refs:
            assert ref.rsplit("/", 1)[-1] in spec["components"]["schemas"], ref

def test_health_still_serves_when_the_database_is_unreachable(monkeypatch):
    """The engine must degrade, not crash-loop, when Postgres is away.

    Everything this bot does today — session-cookie reads, the optimizer,
    Telegram advisories — needs no database at all. An earlier version chained
    uvicorn behind `alembic upgrade head &&`, so a Railway database blip on a
    Sunday morning would have taken down the lineup job for a reason unrelated
    to lineups. Serving with db_ok=false is the correct failure: the watchdog
    pages on a degraded engine, which is far more useful than one that never
    binds a port.
    """
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@nonexistent.invalid:5432/db")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["db_ok"] is False
    finally:
        get_settings.cache_clear()
