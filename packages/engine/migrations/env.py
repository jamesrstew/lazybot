"""Alembic environment.

The URL comes from Settings, not from alembic.ini. Keeping it out of the ini
means there is exactly one place DATABASE_URL is read and no second copy to
drift, and it keeps a live Postgres URL out of a tracked file.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from fantasy_bot.config import get_settings
from fantasy_bot.db import _normalize

# Importing the models is what populates SQLModel.metadata; without it
# autogenerate cheerfully produces an empty migration.
from fantasy_bot.db.models import (  # noqa: F401
    ProposedAction,
    RunBreadcrumb,
    SQLModel,
)

config = context.config

if config.config_file_name is not None and config.get_section("loggers"):
    fileConfig(config.config_file_name)

target_metadata = SQLModel.metadata

# NOT set_main_option(). That writes the URL into alembic's ConfigParser, which
# applies %-interpolation to it — so a '%' anywhere in the password (a literal
# one, or the percent-encoding that '@' ':' '/' require) raises
# "invalid interpolation syntax" and alembic exits non-zero. Behind
# `alembic upgrade head && exec uvicorn` plus restartPolicy=on_failure, that is a
# crash loop, and it echoes the full URL into the deploy log on the way down.
DATABASE_URL = _normalize(get_settings().database_url)


def run_migrations_offline() -> None:
    context.configure(
        url=DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    # create_engine directly, bypassing the ini — see the note on DATABASE_URL.
    connectable = create_engine(DATABASE_URL, poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
