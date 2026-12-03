"""Engine HTTP surface.

Three audiences:
  - a human, once, for Yahoo consent (/auth/yahoo/*)
  - Claude Routines, for inputs and judgment submission (/routines/*)
  - the dashboard and the watchdog, for state (/api/*, /health)
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi

from fantasy_bot.api.auth_routes import router as auth_router
from fantasy_bot.api.routine_routes import router as routine_router
from fantasy_bot.api.run_routes import router as run_router
from fantasy_bot.api.session_routes import router as session_router
from fantasy_bot.api.veto_routes import router as veto_router
from fantasy_bot.config import get_settings
from fantasy_bot.logging import configure_logging

log = structlog.get_logger(__name__)


def _deployed_commit() -> str:
    """Short SHA of the running build, or "" when it cannot be determined.

    Railway sets RAILWAY_GIT_COMMIT_SHA on every deploy. The other names are
    accepted so a local run, a container built elsewhere, or a future host can
    populate it without another code change.
    """
    import os

    for name in ("RAILWAY_GIT_COMMIT_SHA", "GIT_COMMIT_SHA", "SOURCE_COMMIT"):
        value = os.environ.get(name, "").strip()
        if value:
            return value[:12]
    return ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings)
    scheduler = None
    log.info(
        "engine.start",
        environment=settings.environment,
        bot_enabled=settings.bot_enabled,
        bot_dry_run=settings.bot_dry_run,
        writes_allowed=settings.writes_allowed,
    )
    if settings.writes_allowed:
        log.warning("engine.writes_live", detail="Yahoo mutations are ENABLED")

    if settings.bot_enabled:
        from fantasy_bot.jobs.breadcrumbs import record_engine_start
        from fantasy_bot.jobs.scheduler import build_scheduler

        # Anchors "how long have we been watching" for /api/runs/health, so a
        # weekly job that has not come round yet is not mistaken for one that
        # stopped firing. Never raises; a dead database must not block startup.
        record_engine_start(settings)

        scheduler = build_scheduler(settings)
        scheduler.start()
    else:
        log.info("engine.scheduler_off", reason="BOT_ENABLED=false")

    yield

    if scheduler is not None:
        scheduler.shutdown(wait=False)
    log.info("engine.stop")


def _db_ok() -> bool:
    """Is the database reachable and migrated?

    Cheap enough to run on every /health call, and the only signal that
    distinguishes "serving normally" from "serving but unable to queue a write"
    now that a failed migration no longer stops the container.
    """
    try:
        from sqlalchemy import text

        from fantasy_bot.db import session_scope

        with session_scope() as session:
            session.exec(text("SELECT 1 FROM proposed_action LIMIT 1"))
        return True
    except Exception as exc:  # noqa: BLE001 - reported as a field, never raised
        log.warning("health.db_unreachable", error=str(exc))
        return False


def create_app() -> FastAPI:
    app = FastAPI(title="lazybot engine", version="0.1.0", lifespan=lifespan)
    app.include_router(auth_router)
    app.include_router(session_router)
    app.include_router(routine_router)
    app.include_router(run_router)
    app.include_router(veto_router)

    @app.get("/health", tags=["ops"])
    def health() -> dict:
        settings = get_settings()
        return {
            "status": "ok",
            "environment": settings.environment,
            "bot_enabled": settings.bot_enabled,
            "bot_dry_run": settings.bot_dry_run,
            "writes_allowed": settings.writes_allowed,
            # Which commit is actually serving. Until now there was no way to
            # answer "is the deployed code the code I pushed" without an API
            # key, so a merge that built but never rolled out looked exactly
            # like one that did. Railway injects this; empty means unknown,
            # which is honest rather than misleading.
            "commit": _deployed_commit(),
            # The engine now serves even when the migration failed, so something
            # has to say whether the database is actually usable. Without this,
            # "degrade rather than crash-loop" would just mean failing quietly.
            "db_ok": _db_ok(),
        }

    _document_submission_bodies(app)
    return app


def _document_submission_bodies(app: FastAPI) -> None:
    """Put the submit endpoint's request schemas back into the spec.

    `/routines/{job}/submit` takes its body as a dict so it can validate against
    a different model per job. That is the right behavior — three routines are
    specified and the endpoint used to accept only one of them — but FastAPI
    documents what the signature declares, so the models vanished from /docs.
    Merging them back keeps the contract discoverable by whoever writes the next
    routine, and generating them from the models means the docs cannot drift
    from what is actually enforced.
    """
    from fantasy_bot.api.routine_routes import submission_schemas

    def openapi() -> dict:
        if app.openapi_schema:
            return app.openapi_schema
        spec = get_openapi(
            title=app.title, version=app.version, routes=app.routes
        )
        body, components = submission_schemas()
        spec.setdefault("components", {}).setdefault("schemas", {}).update(components)
        operation = spec["paths"]["/routines/{job}/submit"]["post"]
        operation["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": body}},
        }
        app.openapi_schema = spec
        return spec

    app.openapi = openapi


app = create_app()
