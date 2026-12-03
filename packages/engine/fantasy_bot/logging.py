"""Structured logging. JSON in deployment, human-readable locally."""

from __future__ import annotations

import logging
import sys

import structlog

from fantasy_bot.config import Settings

# httpx logs every request URL at INFO. Telegram's URL contains the bot token
# and Yahoo's write URL contains the crumb, so at INFO both reach Railway's log
# store in the clear. Found there on 2026-11-01, after the token's rotation.
_URL_LOGGERS = ("httpx", "httpcore")


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        format="%(message)s", stream=sys.stdout, level=settings.log_level.upper()
    )
    for name in _URL_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    renderer = (
        structlog.processors.JSONRenderer()
        if settings.environment != "development"
        else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelName(settings.log_level.upper())
        ),
        cache_logger_on_first_use=True,
    )
