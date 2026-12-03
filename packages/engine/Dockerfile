# Matches the local interpreter (3.14) so a dependency that resolves in dev
# resolves identically in deployment.
FROM python:3.14-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VERSION=2.2.1 \
    POETRY_VIRTUALENVS_CREATE=false

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# Dependency layer first so code edits don't reinstall the world.
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root

COPY fantasy_bot ./fantasy_bot
COPY routines ./routines
COPY alembic.ini ./
COPY migrations ./migrations
RUN poetry install --only main

# Written to by the engine; the Railway volume mounts over it.
RUN mkdir -p /data

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

# Migrate, then serve REGARDLESS. `alembic upgrade head` is a no-op when the
# schema is current, so running it every boot is safe.
#
# Note the `;` and not `&&`. Chaining on success looked more rigorous and was
# wrong: this engine's entire value today — session-cookie reads, the optimizer,
# Telegram advisories — needs no database at all. Gating uvicorn on Postgres
# meant a Railway database blip on a Sunday morning took down the lineup job for
# a reason unrelated to lineups, and with restartPolicy=on_failure that is a
# crash loop, not a degradation. AGENTS.md: "Data source down -> degrade to
# available sources. Never fail the whole job over one source."
#
# Failing closed is right for the WRITE path, not for the process. /health
# reports database reachability, and the watchdog pages on a degraded-but-serving
# engine — which is far more useful than a container that never binds a port.
# Postgres DDL is transactional and alembic stamps version_num in the same
# transaction, so an interrupted migration rolls back cleanly and reruns.
CMD ["sh", "-c", "alembic upgrade head || echo 'MIGRATION FAILED — serving anyway; /health will report db_ok=false' >&2; exec uvicorn fantasy_bot.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
