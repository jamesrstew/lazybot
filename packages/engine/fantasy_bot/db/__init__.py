"""Database access.

Everything else in this project persists to JSON on the Railway volume, and for
the calibration ledger and the token that is the right call — append-only files
are simple and survive a redeploy. The veto queue cannot live there.

D3 says a retry, a double-fire, or a redeploy mid-job must never produce a second
claim. That is a uniqueness guarantee, and a guarantee is only as good as the
thing enforcing it. A file store enforces it with a check-then-write, which two
overlapping Railway deploys can interleave. A UNIQUE index cannot be interleaved.
So the queue gets a real database, and the constraint — not application code — is
what makes D3 true.

`DATABASE_URL` has been declared in config since the beginning and read by
nothing. This is where it starts being used.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import structlog
from sqlalchemy import Engine
from sqlmodel import Session, create_engine

from fantasy_bot.config import Settings, get_settings

log = structlog.get_logger(__name__)


def _normalize(url: str) -> str:
    """Railway hands out `postgresql://`; psycopg 3 needs the driver named.

    Left alone, SQLAlchemy reaches for psycopg2, which is not installed, and the
    failure surfaces as an ImportError at first query rather than at startup.

    `postgres://` is handled too. Railway currently emits the longer form, but
    the short one is common (Heroku-style URLs, and plenty of copy-paste), and
    SQLAlchemy does not merely ignore it — it dies with
    "Can't load plugin: sqlalchemy.dialects:postgres". One unrecognized scheme
    should not be the difference between a running engine and a dead one.
    """
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


# Keyed on the URL, not on Settings: a pydantic settings object is not hashable,
# so caching on it raises TypeError the first time anything passes one in. Keying
# on the string also gives tests a clean way to get their own engine — point at a
# different URL and you get a different engine, with no cache to clear.
@lru_cache(maxsize=8)
def _engine_for(url: str) -> Engine:
    # pool_pre_ping: Railway drops idle Postgres connections, and a scheduler
    # that fires twice a week would otherwise meet a dead socket every time.
    return create_engine(url, pool_pre_ping=True, echo=False)


def get_engine(settings: Settings | None = None) -> Engine:
    return _engine_for(_normalize((settings or get_settings()).database_url))


@contextmanager
def session_scope(settings: Settings | None = None) -> Iterator[Session]:
    """A transaction that commits on success and rolls back on anything else."""
    session = Session(get_engine(settings))
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
