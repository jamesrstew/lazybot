"""Choosing the executor, in exactly one place.

`writes_allowed` is the switch between a bot that tells the user what to do and one
that does it. Before this module the choice did not exist — `jobs/weekly.py`
hardcoded `AdvisoryExecutor` and `SessionWriteExecutor` was imported by nothing
outside tests — so "is this thing autonomous" had two answers depending on which
file you read.

One place, so `is_autonomous` and the flags can never disagree.

**Flags, plural, and the kind decides which one applies.** Lineups answer to
`writes_allowed`; adds, drops and claims answer to `transaction_writes_allowed`,
which is strictly narrower. They are separate because the moves are not equally
recoverable: a lineup is re-derived from current state by the next scheduled
run, while a drop puts a player in the pool for nine other managers the instant
Yahoo accepts it. Splitting them is what lets lineups go autonomous first.

Still one place. Both flags are read here and nowhere else, and a kind that
matches no autonomous branch falls through to advisory rather than guessing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from fantasy_bot.config import Settings
from fantasy_bot.execute.advisory import AdvisoryExecutor
from fantasy_bot.execute.executor import ActionKind, Executor
from fantasy_bot.execute.session_write import SessionWriteExecutor
from fantasy_bot.execute.transactions import TRANSACTION_KINDS, TransactionExecutor
from fantasy_bot.yahoo.session import SessionStore, YahooSession

log = structlog.get_logger(__name__)


def session_provider(settings: Settings):
    """A callable that re-reads the cookie each time it is asked.

    A provider rather than a session because the cookie is recaptured out of
    band at `/admin/session/form`, and a worker that ran for a week holding one
    loaded at startup would keep using a dead one long after the user had fixed it.
    """

    def _load() -> YahooSession | None:
        return SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()

    return _load


def build_executor(
    settings: Settings,
    notifier: Any,
    *,
    kind: ActionKind,
    expected_slots: list[str],
    message_for: Any = None,
) -> Executor:
    """The executor this deployment is allowed to use for this kind of move.

    `kind` is REQUIRED rather than defaulting to SET_LINEUP. A default is
    exactly how a newly added kind silently inherits the lineup transport — and
    `SessionWriteExecutor` would then refuse it at the wire and report the
    refusal to the user in lineup language, which is the failure this argument
    exists to make impossible.

    Two flags, because two risks. A lineup is rewritten from current state by
    the next scheduled run; a drop is irreversible the moment Yahoo accepts it.
    `transaction_writes_allowed` is a conjunction with `writes_allowed`, so
    every switch that stops a lineup also stops a transaction.

    `expected_slots` is passed through rather than defaulted because both write
    transports refuse to be built without it, on purpose: the league's starting
    slots are what distinguishes a misparsed roster from a real one. A roster
    PUT replaces the whole week, so a slot we failed to read benches a real
    player; and for a transaction they are what makes "would this drop empty a
    position" answerable at all.

    `message_for` only reaches `AdvisoryExecutor`. It is how a caller supplies
    text richer than an `Action` can carry, and it has no meaning for a
    transport that submits rather than describes.
    """
    if kind is ActionKind.SET_LINEUP and settings.writes_allowed:
        log.info("executor.autonomous", kind=str(kind), reason="writes_allowed")
        return SessionWriteExecutor(
            settings,
            session_provider(settings),
            expected_slots=expected_slots,
            notifier=notifier,
        )

    if kind in TRANSACTION_KINDS and settings.transaction_writes_allowed:
        log.info(
            "executor.autonomous", kind=str(kind), reason="transaction_writes_allowed"
        )
        return TransactionExecutor(
            settings,
            session_provider(settings),
            required_slots=expected_slots,
            notifier=notifier,
        )

    log.info(
        "executor.advisory",
        kind=str(kind),
        bot_enabled=settings.bot_enabled,
        bot_dry_run=settings.bot_dry_run,
        bot_transactions_allowed=settings.bot_transactions_allowed,
    )
    return AdvisoryExecutor(notifier, message_for=message_for)
