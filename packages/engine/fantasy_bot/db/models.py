"""Tables.

Two of them, and both exist to make a claim in AGENTS.md true that currently is
not:

  ProposedAction  D3 (idempotency) and D4 (propose, then execute). The unique
                  constraints below are the actual guarantee; the application
                  code around them is a convenience.
  RunBreadcrumb   "Every scheduled job writes a breadcrumb." Nothing did, and
                  the watchdog has been polling /api/runs/latest — a route that
                  returns 404 — since it was written. A bot that has silently
                  stopped acting looks perfectly healthy from /health alone,
                  which is exactly the state autonomous writes must not run in.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import CheckConstraint, Column, DateTime, Index, text
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel


def _tz_column(**kwargs) -> Column:
    """A timezone-aware timestamp — on Postgres.

    SQLModel maps a bare `datetime` to DateTime *without* timezone, which on
    Postgres silently drops the offset on the way in. `execute_at` is compared
    against an aware `now()`, so a naive column would make the worker's "is this
    due yet?" query wrong by whatever the server's offset happens to be — and
    right on a UTC box, which is the worst way for it to be wrong.

    Be clear about the limit: **this buys nothing on SQLite.** SQLAlchemy's
    SQLite DATETIME drops the offset on bind and returns naive values on read,
    `timezone=True` or not. Production is Postgres, but `database_url` defaults
    to SQLite and every test runs on it, so the invariant cannot be enforced by
    the column type alone. Two things carry it instead: `utcnow()` below is the
    single source of "now" everywhere, and `require_utc()` normalizes anything
    read back before it is compared. Use both rather than trusting the column.
    """
    return Column(DateTime(timezone=True), **kwargs)


def utcnow() -> datetime:
    """The only "now" this package uses. Always aware, always UTC."""
    return datetime.now(UTC)


def require_utc(value: datetime) -> datetime:
    """Coerce a value read back from the database into an aware UTC datetime.

    SQLite returns naive datetimes even from a `timezone=True` column. Everything
    is *stored* as UTC, so attaching UTC is a correction rather than a guess —
    but comparing a naive value against an aware `utcnow()` raises TypeError, and
    comparing it against a naive local `now()` is silently wrong by the offset.
    """
    return value if value.tzinfo else value.replace(tzinfo=UTC)


class ActionStatus(StrEnum):
    PENDING = "pending"  # queued, waiting out its veto window
    EXECUTING = "executing"  # a worker has claimed it
    EXECUTED = "executed"  # confirmed live on Yahoo by read-back
    VETOED = "vetoed"  # killed by the one-tap link
    FAILED = "failed"  # submitted and rejected, or submitted and not reflected
    SUPERSEDED = "superseded"  # a later run replaced it before it ran
    EXPIRED = "expired"  # its deadline passed while it sat pending


# The states in which a row still intends to touch Yahoo. Used by the partial
# unique index below and by the worker's claim query.
OPEN_STATUSES = (ActionStatus.PENDING, ActionStatus.EXECUTING)

# States in which a decision is finished with and may be proposed again. A write
# that FAILED must be re-proposable — AGENTS.md: "leave the row failed, and let
# the next scheduled run reconsider from current state." So must a VETOED or
# SUPERSEDED one: veto Friday's lineup because a player is questionable, he
# clears Sunday, and the sweep re-derives the identical lineup. If the
# idempotency constraint covered every status, that re-proposal would collide
# and vanish silently — no alert, no correction, no lineup.
REPROPOSABLE_STATUSES = (
    ActionStatus.FAILED,
    ActionStatus.VETOED,
    ActionStatus.SUPERSEDED,
    ActionStatus.EXPIRED,
)

_OPEN_SQL = "('pending', 'executing')"
_REPROPOSABLE_SQL = "('failed', 'vetoed', 'superseded', 'expired')"


class ProposedAction(SQLModel, table=True):
    """One decision, queued for execution, with its full audit trail.

    The queue and the audit log are deliberately the same row. Splitting them
    invites the state where a write happened but the record of what was sent
    lives somewhere else, and answering "what did the bot do to my team?" is the
    whole point of keeping any of this.
    """

    __tablename__ = "proposed_action"
    __table_args__ = (
        # D3. A retry, a double-fire, or a redeploy mid-job collides here instead
        # of submitting a second claim.
        #
        # PARTIAL, scoped to statuses that are not finished. An unconditional
        # UNIQUE over all four columns looked stricter and was actively wrong: it
        # made every decision proposable exactly once for all time, so a FAILED
        # write could never be retried, and the Sunday sweep re-deriving Friday's
        # lineup — its entire purpose — collided and disappeared. Uniqueness is
        # needed against *concurrent and completed* work, not against ever
        # reaching the same conclusion twice.
        Index(
            "uq_action_idempotency",
            "league_key",
            "week",
            "kind",
            "decision_hash",
            unique=True,
            sqlite_where=text(f"status NOT IN {_REPROPOSABLE_SQL}"),
            postgresql_where=text(f"status NOT IN {_REPROPOSABLE_SQL}"),
        ),
        # At most one outstanding proposal per kind per week. A re-run supersedes
        # the old row rather than stacking a second one behind it — without this,
        # Friday's lineup proposal and Sunday's would both be sitting in the
        # queue, and both would fire.
        Index(
            "uq_action_one_open_per_kind",
            "league_key",
            "week",
            "kind",
            unique=True,
            sqlite_where=text(f"status IN {_OPEN_SQL}"),
            postgresql_where=text(f"status IN {_OPEN_SQL}"),
        ),
        Index("ix_action_due", "status", "execute_at"),
        # The spelling of `status` is load-bearing: both partial indexes above
        # match on string literals, so one row written as "Pending" would fall
        # silently out of the uniqueness guarantee rather than error. This makes
        # a typo a write failure instead of a lost invariant.
        CheckConstraint(
            "status IN ('" + "', '".join(s.value for s in ActionStatus) + "')",
            name="ck_action_status_vocabulary",
        ),
        # The comment on execute_at promises it is always clamped to the deadline.
        # A promise in a comment is not a constraint.
        CheckConstraint(
            "deadline IS NULL OR execute_at <= deadline",
            name="ck_action_execute_before_deadline",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)

    league_key: str = Field(index=True)
    week: int
    kind: str
    # blake2b of the canonical decision, NOT hash(). See decide/weekly.py:
    # any stable digest satisfies D3; what matters is that it is not hash(),
    # which CPython salts per process.
    decision_hash: str

    payload: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    summary: str = ""
    rationale: str = ""

    status: str = Field(default=ActionStatus.PENDING, index=True)
    # When the veto window closes. Always clamped to the action's real deadline:
    # a window that extends past kickoff is worse than no window at all.
    execute_at: datetime = Field(default_factory=utcnow, sa_column=_tz_column(nullable=False))
    deadline: datetime | None = Field(default=None, sa_column=_tz_column(nullable=True))

    created_at: datetime = Field(default_factory=utcnow, sa_column=_tz_column(nullable=False))
    updated_at: datetime = Field(default_factory=utcnow, sa_column=_tz_column(nullable=False))
    attempts: int = 0

    # A worker must commit its pending -> executing claim before making a 30s HTTP
    # call, or two workers would both send. That leaves a window where a crash
    # strands the row in `executing` — and because `executing` counts as open,
    # the one-open-per-kind index would then block every future proposal for that
    # week, permanently and silently. The lease is what lets a stranded claim be
    # reclaimed instead of wedging the queue.
    lease_expires_at: datetime | None = Field(default=None, sa_column=_tz_column(nullable=True))

    # Exactly what went over the wire, and exactly what came back.
    request_body: str = ""
    response_body: str = ""
    response_status: int | None = None

    # Roster state read immediately before and immediately after the write. The
    # after-state is what proves the write landed — a 200 does not.
    before_state: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    after_state: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))

    error: str = ""

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES


class RunBreadcrumb(SQLModel, table=True):
    """What a scheduled job did, so the watchdog can tell live from stuck.

    Shape is dictated by .github/workflows/watchdog.yml, which already reads
    `.status`, `.age_minutes` and `.last_stage` from /api/runs/latest. The route
    is being written to match the consumer rather than the other way around.
    """

    __tablename__ = "run_breadcrumb"
    __table_args__ = (Index("ix_breadcrumb_job_started", "job", "started_at"),)

    id: int | None = Field(default=None, primary_key=True)
    job: str = Field(index=True)
    status: str = Field(default="running")  # running | success | failed
    started_at: datetime = Field(
        default_factory=utcnow, sa_column=_tz_column(nullable=False, index=True)
    )
    finished_at: datetime | None = Field(default=None, sa_column=_tz_column(nullable=True))
    last_stage: str = ""
    stages: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    errors: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    detail: str = ""
