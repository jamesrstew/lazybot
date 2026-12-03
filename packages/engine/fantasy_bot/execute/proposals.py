"""Turning a decision into a queued proposal row.

D4 says decisions are proposed and then executed. The schema for that has been
in production since it was written, and until now nothing outside `tests/` had
ever inserted a row — so the one genuinely hard part of it had never run.

**Why an insert here is not an insert.** `proposed_action` carries two
overlapping partial unique indexes:

  uq_action_idempotency      (league_key, week, kind, decision_hash)
                             WHERE status NOT IN (failed, vetoed, superseded, expired)
  uq_action_one_open_per_kind(league_key, week, kind)
                             WHERE status IN (pending, executing)

The natural `ON CONFLICT (league_key, week, kind, decision_hash) DO NOTHING`
therefore does not do nothing — it still raises, from the *other* index, every
time an open row exists for the week with a different hash. Which is the normal
case, not an edge one: the Sunday sweep re-deriving Friday's lineup after an
injury report is exactly a new hash against an open row.

So every insert is a **supersede-then-insert in one transaction**, and it
pre-checks each index in the order the indexes themselves would fire:

  1. Same four columns, in a status the idempotency index still covers
     (pending, executing, executed)? Stop. D3: this decision is already
     outstanding or already done, and a second row would be a second claim.
  2. Some *other* decision open for this (league, week, kind)? Mark it
     `superseded`, FLUSH, then insert.
  3. Lost the race to another process? The index rejects us; adopt its row.

Step 2 flushes the supersede before building the insert. Read the comment there
before deleting it: no test fails without it today, and the reason is a private
ordering inside SQLAlchemy's unit of work rather than anything this module does.

Step 3 is what makes two concurrent runs safe. Application code cannot win that
race by checking first, however carefully; the index is the only thing that can
decide it. So the loser's job is to notice it lost and report the winner rather
than raise — and because the supersede and the insert share one transaction,
the loser's supersede rolls back with it and the winner's row stays open.

**Statuses are written as literal values.** Both partial indexes match on string
literals, so a row written as "Pending" would fall silently out of the
uniqueness guarantee rather than error. `ck_action_status_vocabulary` turns that
into a write failure, and using `.value` here means it never gets the chance.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import structlog
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from fantasy_bot.config import Settings, get_settings
from fantasy_bot.db import session_scope
from fantasy_bot.db.models import (
    OPEN_STATUSES,
    REPROPOSABLE_STATUSES,
    ActionStatus,
    ProposedAction,
    require_utc,
    utcnow,
)
from fantasy_bot.execute.executor import Action, ActionKind, ExecutionResult, Outcome

log = structlog.get_logger(__name__)

# Three attempts covers the only race that exists here: another run committing
# between our read and our insert. Losing repeatedly would mean a third run
# closed the second one's row in the same few milliseconds, at which point
# giving up beats spinning.
_MAX_ATTEMPTS = 3


class WriteInFlightError(RuntimeError):
    """A worker is mid-write for this (league, week, kind) right now.

    Superseding that row and inserting a replacement produces TWO Yahoo writes
    for one week: the in-flight PUT lands anyway, and the new row is executed on
    its own deadline. It also destroys the audit trail, because
    `record_worker_result` refuses to write its verdict onto a row something else
    has moved — so a write that actually landed is recorded as never having run.

    Refusing costs at most one cycle of staleness: the lease is minutes long, the
    row resolves to `executed` or `failed`, and the next scheduled run re-derives
    from the roster as it then is. That is the direction to fail in.
    """

# The two index predicates, spelled the same way the indexes spell them.
_OPEN_VALUES = [s.value for s in OPEN_STATUSES]
_COVERED_VALUES = [s.value for s in ActionStatus if s not in REPROPOSABLE_STATUSES]


@dataclass(frozen=True, slots=True)
class Proposal:
    """What happened to the row, in plain values.

    Plain values rather than the ORM object on purpose: the session is closed by
    the time a caller sees this, and touching an attribute on a detached row
    raises instead of answering.
    """

    row_id: int | None
    status: str
    # False when this exact decision was already on the queue, so no new row was
    # written. NOT a failure — it is D3 working.
    created: bool
    superseded_id: int | None = None
    # When the row will actually be executed, read off the ROW rather than from
    # whatever the caller computed. An adopted row was written by an earlier run
    # with an earlier window, and announcing the local variable instead told
    # the user a move would happen at a time it would not — or, for a row already
    # `executed`, that a move was still to come which had already been made.
    execute_at: datetime | None = None

    # `persisted` used to live here and was read by nothing — a review flagged it
    # as surface with no reader, and it still had none a stream later. Callers
    # that care test `row_id is not None` directly, which is the same check
    # without a second name for it. Removed rather than given a contrived caller.

    @property
    def already_done(self) -> bool:
        """The adopted row is finished; there is nothing left to veto."""
        return self.status == ActionStatus.EXECUTED.value

    @property
    def open_for_veto(self) -> bool:
        return self.status == ActionStatus.PENDING.value


def propose(
    action: Action,
    *,
    league_key: str,
    settings: Settings | None = None,
    execute_at: datetime | None = None,
    deadline: datetime | None = None,
    extra_payload: dict | None = None,
    before_state: dict | None = None,
) -> Proposal:
    """Queue a decision, superseding whatever it replaces. Raises on a dead DB.

    `league_key` is passed explicitly rather than read off the action because it
    is the partition both uniqueness constraints are scoped to. If it ever
    disagreed with what the idempotency key was built from, the queue would
    quietly split in two and every supersede would miss — so the two are checked
    against each other instead of one being trusted.
    """
    if action.league_key and action.league_key != league_key:
        raise ValueError(
            f"league_key mismatch: the row would be written under {league_key!r} but the "
            f"idempotency key was built from {action.league_key!r}"
        )

    execute_at = execute_at or utcnow()
    if deadline is not None and execute_at > deadline:
        # The column comment promises execute_at is always clamped to the real
        # deadline, and ck_action_execute_before_deadline enforces it. A veto
        # window running past kickoff is worse than no window, so shorten it
        # loudly rather than let the insert fail and leave no proposal at all.
        log.warning(
            "proposal.window_clamped",
            week=action.week,
            execute_at=execute_at.isoformat(),
            deadline=deadline.isoformat(),
        )
        execute_at = deadline

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            with session_scope(settings) as session:
                return _propose_in_session(
                    session,
                    action,
                    league_key=league_key,
                    execute_at=execute_at,
                    deadline=deadline,
                    extra_payload=extra_payload,
                    before_state=before_state,
                )
        except IntegrityError as exc:
            # Another process committed between our read and our write. The
            # index decided; find out what it decided and report that. Our own
            # supersede went back with the rolled-back transaction.
            #
            # The exception text is captured and logged at WARNING, because this
            # `except` cannot tell a lost race from a genuine constraint bug -- a
            # CHECK violation, a NOT NULL, a type mismatch, a future migration
            # drift. Swallowing those at INFO with no detail meant a real bug
            # would show up in production as three cheerful lines a week and
            # nothing else: no constraint name, no statement, no params.
            # Both halves: `orig` is the DBAPI error (where Postgres puts the
            # constraint name) and `str(exc)` is SQLAlchemy's wrapper (where the
            # statement and SQLite's message land). Reading only one of them
            # produced an empty string against a driver that fills the other,
            # which silently turned the check below into "never a race".
            detail = f"{getattr(exc, 'orig', '') or ''} {exc}".strip()
            log.warning(
                "proposal.integrity_error",
                week=action.week,
                attempt=attempt,
                error=detail,
            )
            winner = _winner_for(
                action, league_key=league_key, settings=settings, strict=_is_race(detail)
            )
            if winner is not None:
                return winner
            # The winner's row closed in the meantime, so the slot is free
            # again. Go round once more rather than reporting a failure.

    raise RuntimeError(
        f"could not queue {action.kind} for week {action.week} after {_MAX_ATTEMPTS} attempts"
    )


def record_proposal(
    action: Action,
    *,
    league_key: str,
    settings: Settings | None = None,
    execute_at: datetime | None = None,
    deadline: datetime | None = None,
    extra_payload: dict | None = None,
    before_state: dict | None = None,
) -> Proposal | None:
    """`propose`, for a caller that must not die because Postgres did.

    A lineup recommendation that reaches the user is worth far more than the row
    recording that it was made. Degrading to "advised but not persisted" is the
    correct failure; taking the Friday job down because the database is
    unreachable is not. Same shape as `api/app.py::_db_ok` and the breadcrumb
    recorder — the problem is reported as a value, never raised.

    Returns None when nothing was written, which every caller must treat as a
    normal state rather than an error.
    """
    try:
        return propose(
            action,
            league_key=league_key,
            settings=settings,
            execute_at=execute_at,
            deadline=deadline,
            extra_payload=extra_payload,
            before_state=before_state,
        )
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error(
            "proposal.write_failed",
            kind=str(action.kind),
            week=action.week,
            error=str(exc),
        )
        return None


@dataclass(frozen=True, slots=True)
class VetoedMove:
    add_id: str
    drop_id: str
    summary: str


def retire_lost_claim(
    row_id: int, *, processed_after, now: datetime, settings: Settings | None = None
) -> bool:
    """Mark an executed claim row FAILED once Yahoo's claim run has passed.

    For a claim, `executed` only ever meant *queued* (AGENTS.md). The caller
    has seen the player still absent from the roster; if Yahoo's run after the
    row was written (`processed_after(row.updated_at)`) is behind us too, the
    claim was not granted. Left `executed`, the row covers the same move for
    the rest of the week, and a player who cleared to free agency could never
    be added. FAILED is re-proposable. False when the row is not a queued
    claim, its run has not happened yet, or the row cannot be read.
    """
    try:
        with session_scope(settings) as session:
            row = session.get(ProposedAction, row_id)
            if row is None or row.status != ActionStatus.EXECUTED.value:
                return False
            if not any(".w.c." in str(k) for k in (row.after_state or {})):
                return False  # an immediate add, not a claim
            if processed_after(require_utc(row.updated_at)) > now:
                return False
            row.status = ActionStatus.FAILED.value
            row.error = (
                "claim not granted: the player was not on the roster after "
                "Yahoo's waiver run"
            )
            row.updated_at = now
            session.add(row)
            session.commit()
            log.info("proposal.claim_lost", row_id=row_id)
            return True
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("proposal.retire_lost_claim_failed", row_id=row_id, error=str(exc))
        return False


def was_vetoed(
    action: Action, *, league_key: str, settings: Settings | None = None
) -> bool:
    """Whether this exact decision was vetoed this week. False on error: a
    lineup is the one write the next run corrects, so an unreadable record
    must not stop one."""
    try:
        with session_scope(settings) as session:
            return session.exec(
                select(ProposedAction.id).where(
                    ProposedAction.league_key == league_key,
                    ProposedAction.week == action.week,
                    ProposedAction.kind == str(action.kind),
                    ProposedAction.decision_hash == action.decision_hash,
                    ProposedAction.status == ActionStatus.VETOED.value,
                )
            ).first() is not None
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("proposal.veto_check_failed", error=str(exc))
        return False


# The status Yahoo answers when it understood a move and will not make it.
YAHOO_REFUSED = 400


def vetoed_moves(
    *, league_key: str, kind: ActionKind, since: datetime, settings: Settings | None = None
) -> list[VetoedMove] | None:
    """The moves of `kind` the user vetoed at or after `since`. None on error.

    VETOED is re-proposable, and for a lineup that is right: Sunday re-derives
    the lineup Friday's veto rejected, and that is the sweep's purpose. For a
    transaction it is not. The waiver scan runs Tuesday AND Wednesday, and
    without this a drop the user killed on Tuesday came back Wednesday morning
    with a fresh window -- a veto that has to be repeated until it loses.

    By the time of the veto (`updated_at`), not by league week: the caller
    passes the start of the waiver cycle, and a week number that differs
    between Tuesday and Wednesday cannot then split the cycle in two.

    None, not an empty list, when the table cannot be read, so the caller has
    to decide what an unknown answer means rather than inherit "nothing was
    vetoed" by accident.
    """
    try:
        with session_scope(settings) as session:
            rows = session.exec(
                select(ProposedAction).where(
                    ProposedAction.league_key == league_key,
                    ProposedAction.kind == str(kind),
                    ProposedAction.status == ActionStatus.VETOED.value,
                    col(ProposedAction.updated_at) >= since,
                )
            ).all()
            return [
                VetoedMove(
                    add_id=str((row.payload or {}).get("add_id") or ""),
                    drop_id=str((row.payload or {}).get("drop_id") or ""),
                    summary=row.summary,
                )
                for row in rows
            ]
    except Exception as exc:  # noqa: BLE001 - reported as None, see docstring
        log.error("proposal.veto_lookup_failed", since=since.isoformat(), error=str(exc))
        return None


def refused_moves(
    *, league_key: str, kind: ActionKind, since: datetime, settings: Settings | None = None
) -> list[VetoedMove]:
    """The moves of `kind` Yahoo answered with a 400 at or after `since`.

    A 400 means Yahoo read the move and will not make it: a player on its
    can't-cut list, for one. A session failure is not in here, since that says
    nothing about the move. Empty on error, because the worst that follows is
    one more refusal at the wire.
    """
    try:
        with session_scope(settings) as session:
            rows = session.exec(
                select(ProposedAction).where(
                    ProposedAction.league_key == league_key,
                    ProposedAction.kind == str(kind),
                    ProposedAction.status == ActionStatus.FAILED.value,
                    ProposedAction.response_status == YAHOO_REFUSED,
                    col(ProposedAction.updated_at) >= since,
                )
            ).all()
            return [
                VetoedMove(
                    add_id=str((row.payload or {}).get("add_id") or ""),
                    drop_id=str((row.payload or {}).get("drop_id") or ""),
                    summary=row.summary,
                )
                for row in rows
            ]
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("proposal.refused_lookup_failed", since=since.isoformat(), error=str(exc))
        return []


def record_result(
    proposal: Proposal | None,
    result: ExecutionResult,
    *,
    settings: Settings | None = None,
) -> None:
    """Note what the executor did to the row it was handed. Never raises.

    A proposal whose instruction was never delivered must not sit in the queue
    reading `pending`, because `pending` asserts that it is still going to
    happen. Marking it `failed` is both honest and useful: `failed` is
    re-proposable, so the next scheduled run reaches the same conclusion and
    gets a fresh attempt at an alert. That is AGENTS.md's rule for a rejected
    write, applied to a rejected message.

    A delivered advisory instruction is deliberately left `pending`. Nothing was
    written to Yahoo, so `executed` would be a lie, and no status means "a human
    was told" — adding one needs a migration against the production check
    constraint and is Stream B's call, not this one's.
    """
    if proposal is None or proposal.row_id is None:
        return
    try:
        with session_scope(settings) as session:
            row = session.get(ProposedAction, proposal.row_id)
            if row is None:
                return

            # Only touch a row this run is actually responsible for.
            #
            # `propose` can hand back a row it did NOT create: `_covered_row`
            # matches `executed` as well as the open statuses, and `_winner_for`
            # returns another process's row after a lost race. Mutating those
            # unconditionally is the D3 violation this module exists to prevent.
            #
            # `executed` means "confirmed live on Yahoo by read-back". One failed
            # alert on a Sunday sweep rewrote that terminal state to `failed`;
            # `failed` is re-proposable BY DESIGN, so the next run queued the
            # same decision again and a worker would submit a second Yahoo write
            # for a move already made. The `_winner_for` path was the same shape:
            # a loser whose own alert failed marked the WINNER's row failed,
            # though the winner had delivered.
            #
            # `attempts` is guarded too, not just the status: it is what lease
            # reclamation and retry budgets will read, and bumping it on a
            # completed row corrupts that count every sweep.
            if not proposal.created:
                log.info(
                    "proposal.result_skipped_adopted_row",
                    row_id=row.id,
                    status=row.status,
                    outcome=str(result.outcome),
                )
                return

            row.attempts += 1
            row.updated_at = utcnow()
            if result.outcome is Outcome.FAILED:
                if row.status in _OPEN_VALUES:
                    row.status = ActionStatus.FAILED.value
                    row.error = result.detail
                else:
                    # Belt and braces: even for a row we created, never downgrade
                    # a state something else has since moved on from.
                    log.warning(
                        "proposal.refused_to_downgrade",
                        row_id=row.id,
                        status=row.status,
                    )
            session.add(row)
    except Exception as exc:  # noqa: BLE001 - recording must not break the job
        log.error("proposal.result_write_failed", row_id=proposal.row_id, error=str(exc))


def _propose_in_session(
    session: Session,
    action: Action,
    *,
    league_key: str,
    execute_at: datetime,
    deadline: datetime | None,
    extra_payload: dict | None = None,
    before_state: dict | None = None,
) -> Proposal:
    """Supersede-then-insert. The caller owns the transaction; this never commits."""
    kind = str(action.kind)
    decision_hash = action.decision_hash

    duplicate = _covered_row(
        session, league_key=league_key, week=action.week, kind=kind, decision_hash=decision_hash
    )
    if duplicate is not None:
        # D3. The identical decision is already queued, being executed, or done.
        log.info(
            "proposal.already_covered",
            week=action.week,
            kind=kind,
            row_id=duplicate.id,
            status=duplicate.status,
        )
        return Proposal(
            row_id=duplicate.id,
            status=duplicate.status,
            created=False,
            execute_at=duplicate.execute_at,
        )

    superseded_id: int | None = None
    open_row = _open_row(session, league_key=league_key, week=action.week, kind=kind)
    if open_row is not None and open_row.status == ActionStatus.EXECUTING.value:
        # See WriteInFlightError. `_open_row` matches both OPEN statuses, and
        # superseding the `executing` one is the one case where this function's
        # normal behavior would produce a second write rather than prevent one.
        log.error(
            "proposal.refused_write_in_flight",
            week=action.week,
            kind=kind,
            row_id=open_row.id,
            in_flight_hash=open_row.decision_hash,
            rejected_hash=decision_hash,
        )
        raise WriteInFlightError(
            f"a write for week {action.week} ({kind}) is in flight as row "
            f"{open_row.id}; refusing to queue a second decision behind it"
        )

    if open_row is not None:
        previous_hash = open_row.decision_hash
        open_row.status = ActionStatus.SUPERSEDED.value
        open_row.updated_at = utcnow()
        session.add(open_row)
        # Flush the UPDATE before the INSERT is even built, so the old row is
        # closed on the wire before the new one is offered.
        #
        # Checked rather than assumed: SQLAlchemy's `save_obj` emits
        # `_emit_update_statements` before `_emit_insert_statements` for a given
        # mapper, so a single implicit flush already orders these correctly and
        # removing this line breaks no test. That ordering is an implementation
        # detail of the unit of work, not a documented contract, and the entire
        # one-open-per-kind guarantee rests on it — an INSERT ahead of the UPDATE
        # submits a second pending row for the week. Making it explicit costs one
        # round trip and stops the guarantee being inherited from a private
        # function's statement order.
        session.flush()
        superseded_id = open_row.id
        log.info(
            "proposal.superseded",
            week=action.week,
            kind=kind,
            row_id=superseded_id,
            was=previous_hash,
            now=decision_hash,
        )

    # `extra_payload` is merged UNDER the action's own payload, never over it:
    # the action's payload is the decision, and a caller's annotation must not be
    # able to overwrite a slot assignment by picking a colliding key.
    payload = dict(extra_payload or {})
    payload.update(action.payload)

    row = ProposedAction(
        league_key=league_key,
        week=action.week,
        kind=kind,
        decision_hash=decision_hash,
        payload=payload,
        before_state=dict(before_state) if before_state is not None else None,
        summary=action.summary,
        rationale=action.rationale,
        status=ActionStatus.PENDING.value,
        execute_at=execute_at,
        deadline=deadline,
    )
    session.add(row)
    session.flush()
    log.info("proposal.queued", week=action.week, kind=kind, row_id=row.id)
    return Proposal(
        row_id=row.id,
        status=ActionStatus.PENDING.value,
        created=True,
        superseded_id=superseded_id,
        execute_at=row.execute_at,
    )


def _covered_row(
    session: Session, *, league_key: str, week: int, kind: str, decision_hash: str
) -> ProposedAction | None:
    """The row, if any, that `uq_action_idempotency` would reject us against."""
    return session.exec(
        select(ProposedAction)
        .where(
            ProposedAction.league_key == league_key,
            ProposedAction.week == week,
            ProposedAction.kind == kind,
            ProposedAction.decision_hash == decision_hash,
            col(ProposedAction.status).in_(_COVERED_VALUES),
        )
        .with_for_update()
    ).first()


def _open_row(
    session: Session, *, league_key: str, week: int, kind: str
) -> ProposedAction | None:
    """The row, if any, that `uq_action_one_open_per_kind` would reject us against.

    `with_for_update` is a no-op on SQLite and a real row lock on Postgres.

    Note precisely what it does NOT do, since an earlier version of this comment
    claimed otherwise: `SELECT ... FOR UPDATE` locks the rows it *finds*, so when
    two runs both find nothing open there is nothing to lock and both proceed.
    It therefore does not prevent the collision this function exists to detect —
    it only serializes the case where a row already exists. The index is the
    only arbiter, and step 3 of the module docstring is what actually makes
    concurrency safe.
    """
    return session.exec(
        select(ProposedAction)
        .where(
            ProposedAction.league_key == league_key,
            ProposedAction.week == week,
            ProposedAction.kind == kind,
            col(ProposedAction.status).in_(_OPEN_VALUES),
        )
        .with_for_update()
    ).first()


def _is_race(detail: str) -> bool:
    """Whether an IntegrityError names one of the two indexes that arbitrate here.

    Matched on the index names rather than on the exception type, because
    `IntegrityError` covers every constraint on the table. Postgres and SQLite
    both put the index or constraint name in the message.
    """
    lowered = detail.lower()
    # Spelled in full. "uq_action_idempotent" is NOT a prefix of
    # "uq_action_idempotency" — they diverge at the final character — so the
    # abbreviated form never matched, and this guard silently covered one
    # index instead of two.
    return (
        "uq_action_one_open_per_kind" in lowered
        or "uq_action_idempotency" in lowered
    )


def _winner_for(
    action: Action, *, league_key: str, settings: Settings | None, strict: bool = False
) -> Proposal | None:
    """Read back whichever row won the race, in its own fresh transaction.

    `_covered_row` is safe to adopt unconditionally: it matches the same four
    columns, so by definition it IS the idempotency winner for this decision.

    The `_open_row` fallback is not. It returns any open row for the
    (league, week, kind) partition regardless of hash, so on an IntegrityError
    that was NOT a race — a CHECK violation, a NOT NULL, a migration drift — it
    hands back an unrelated decision's row and `propose` reports success
    pointing at it. That id then reaches `JobResult.proposal_id` and
    `record_result`. `strict=True` (the error named one of our two indexes)
    keeps the fallback; otherwise the error is allowed to surface as itself.
    """
    kind = str(action.kind)
    with session_scope(settings) as session:
        row = _covered_row(
            session,
            league_key=league_key,
            week=action.week,
            kind=kind,
            decision_hash=action.decision_hash,
        )
        if row is None and strict:
            row = _open_row(session, league_key=league_key, week=action.week, kind=kind)
        if row is None:
            return None
        return Proposal(
            row_id=row.id,
            status=row.status,
            created=False,
            execute_at=row.execute_at,
        )


# ---------------------------------------------------------------------------
# The veto window: claiming, reclaiming, expiring, vetoing
#
# Everything below is the worker's half of D4. `propose` writes a row and walks
# away; these move it. Each runs in its own committed transaction, because the
# ordering rule that matters is that a claim is DURABLE before the network call
# it authorizes — see `claim_due`.
# ---------------------------------------------------------------------------


# Defense in depth, and the first reader `attempts` has ever had. Nothing should
# be able to claim a row twice: `reclaim_stranded` retires a crashed claim to
# `failed` rather than back to `pending`, so there is no loop to bound. If one
# appears, this stops it costing a Yahoo write per pass.
MAX_ATTEMPTS = 2

# Where the proposing job stashes the text it rendered for the user. The worker
# holds an Action, not a TeamSnapshot, so it cannot re-derive the instruction —
# and the degraded path (write refused, tell him what to do by hand) needs it.
INSTRUCTION_KEY = "instruction_text"

# Where a hole-fill add names the lineup job the worker must run once the add
# lands. A player bought for an empty slot sits on the bench until a lineup run
# starts him, and after Wednesday no scheduled run is guaranteed to come first.
FOLLOW_UP_KEY = "follow_up_lineup"


@dataclass(frozen=True, slots=True)
class ClaimedAction:
    """A row this worker now owns, with everything needed to act on it.

    Plain values for the same reason `Proposal` uses them: the session is closed
    before the executor runs, and it must be — holding a transaction open across
    a 30s HTTP call turns one slow Yahoo response into a stuck database.
    """

    row_id: int
    action: Action
    league_key: str
    execute_at: datetime
    deadline: datetime | None
    attempts: int
    instruction: str


@dataclass(frozen=True, slots=True)
class VetoOutcome:
    """The answer to a tapped kill link, in terms the user can be told."""

    accepted: bool
    status: str
    detail: str
    week: int | None = None
    summary: str = ""


def _claimed(row: ProposedAction) -> ClaimedAction:
    return ClaimedAction(
        row_id=row.id or 0,
        action=_row_to_action(row),
        league_key=row.league_key,
        execute_at=row.execute_at,
        deadline=row.deadline,
        attempts=row.attempts,
        instruction=str((row.payload or {}).get(INSTRUCTION_KEY, "")),
    )


def _row_to_action(row: ProposedAction) -> Action:
    """Rebuild the Action from the row, not from anything held in memory.

    D1: every decision must be reproducible from the stored inputs alone. The
    worker runs in a different process from the job that proposed — often a
    different container, minutes or hours later — so this is not a nicety, it is
    the only way it could work at all.
    """
    return Action(
        kind=ActionKind(row.kind),
        week=row.week,
        summary=row.summary,
        payload=dict(row.payload or {}),
        idempotency_key=f"{row.league_key}|{row.week}|{row.decision_hash}",
        rationale=row.rationale,
    )


def _claim_or_retire(session, row: ProposedAction, now: datetime) -> ClaimedAction | None:
    """Rebuild the row's `Action`, or fail the row and return None.

    `_row_to_action` does `ActionKind(row.kind)`, which raises on a string no
    version of this code recognises — a kind written by a newer deploy and rolled
    back, or a hand-edited row. Uncaught inside any of the sweeps' FOR UPDATE
    transactions it propagates out, rolls the whole transaction back, and takes
    every OTHER row with it: one unreadable row stops the queue for every kind
    and every week until somebody deletes it by hand.

    Shared by all three sweeps rather than written at each call site. It was
    guarded in `claim_due` alone, which left the same hazard in `expire_overdue`
    — and that one runs FIRST in the worker's pass, so a single overdue row with
    a bad kind wedged the whole worker before it ever reached the claims.
    """
    try:
        return _claimed(row)
    except ValueError:
        log.error(
            "proposal.unknown_kind", row_id=row.id, week=row.week, kind=row.kind
        )
        row.status = ActionStatus.FAILED.value
        row.error = f"unrecognized action kind {row.kind!r}"
        row.lease_expires_at = None
        row.updated_at = now
        session.add(row)
        return None


def claim_due(
    *,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> list[ClaimedAction]:
    """Take ownership of every proposal whose veto window has closed.

    **The claim is committed before this returns, and that is the whole point.**
    D4 says the worker commits `pending -> executing` before the HTTP call. Were
    the call made first, a crash mid-flight would leave a row reading `pending`
    for a write that may well have landed, and the next pass would submit it
    again — the double write D3 exists to prevent.

    That ordering buys the opposite failure: a crash after the claim strands the
    row in `executing`, which is an OPEN status and therefore blocks every later
    proposal for that (league, week, kind). `reclaim_stranded` is what makes it
    survivable, which is why the worker runs it first.

    Ordered by `execute_at` so the oldest window is honored first, matching
    `ix_action_due` on (status, execute_at).
    """
    now = now or utcnow()
    settings = settings or get_settings()
    lease = timedelta(minutes=settings.veto_lease_minutes)

    claimed: list[ClaimedAction] = []
    with session_scope(settings) as session:
        rows = session.exec(
            select(ProposedAction)
            .where(col(ProposedAction.status) == ActionStatus.PENDING.value)
            .where(col(ProposedAction.execute_at) <= now)
            # A row with no deadline was proposed before the veto window
            # existed, so it was never announced with one and no kill link was
            # ever minted for it. Executing it would be a Yahoo write the user had
            # no opportunity to stop, which is the thing D4 exists to prevent.
            # Migration b17c4e90a2d1 closes the ones already in production; this
            # is the guard that does not depend on the migration having run.
            .where(col(ProposedAction.deadline).is_not(None))
            .order_by(col(ProposedAction.execute_at))
            # FOR UPDATE, unlike in `_open_row`, genuinely settles the race here.
            # There the two runs both find NOTHING and so lock nothing, which is
            # why the index has to arbitrate. Here the row exists, so Postgres
            # serializes the claim: the loser blocks, re-evaluates the predicate
            # after the lock under READ COMMITTED, sees `executing`, and takes
            # nothing. Without it this is a check-then-write in application code
            # — exactly what db/__init__.py's docstring warns produces a second
            # claim across two overlapping Railway deploys, which is a second
            # roster PUT.
            .with_for_update()
        ).all()

        for row in rows:
            if row.attempts >= MAX_ATTEMPTS:
                # Unreachable by design; see MAX_ATTEMPTS. Loud rather than
                # silent, because if it ever fires the design is wrong.
                log.error(
                    "proposal.claim_refused_attempts", row_id=row.id, attempts=row.attempts
                )
                row.status = ActionStatus.FAILED.value
                row.error = f"refused a {row.attempts + 1}th attempt"
                row.updated_at = now
                session.add(row)
                continue

            claim = _claim_or_retire(session, row, now)
            if claim is None:
                continue

            row.status = ActionStatus.EXECUTING.value
            row.lease_expires_at = now + lease
            row.attempts += 1
            row.updated_at = now
            session.add(row)
            claimed.append(claim)
            log.info("proposal.claimed", row_id=row.id, week=row.week, kind=row.kind)

    return claimed


def reclaim_stranded(
    *,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> list[ClaimedAction]:
    """Retire claims whose worker never came back. Returns what was retired.

    **These go to `failed`, never back to `pending`.** A lease expires because a
    worker died holding it, and the one thing we do not know is whether it died
    before or after the PUT. `SessionWriteExecutor` already treats that state as
    "submitted but unverified — DO NOT resubmit", and AGENTS.md's rule for an
    uncertain write is to log, alert, leave the row failed, and let the next
    scheduled run reconsider from current state. Re-queueing would be a blind
    retry of a write that may already have landed.

    `failed` is re-proposable, so the week is unblocked rather than wedged: the
    next Friday or Sunday run re-derives the decision from the roster as it
    actually is now and queues a fresh row.
    """
    now = now or utcnow()
    retired: list[ClaimedAction] = []
    with session_scope(settings) as session:
        rows = session.exec(
            select(ProposedAction)
            .where(col(ProposedAction.status) == ActionStatus.EXECUTING.value)
            .where(col(ProposedAction.lease_expires_at).is_not(None))
            .where(col(ProposedAction.lease_expires_at) < now)
            .with_for_update()
        ).all()

        for row in rows:
            row.status = ActionStatus.FAILED.value
            row.error = (
                "lease expired while executing; the worker did not report back. "
                "Whether the write reached Yahoo is UNKNOWN — check the roster by "
                "hand before assuming either way."
            )
            row.lease_expires_at = None
            row.updated_at = now
            session.add(row)
            stranded = _claim_or_retire(session, row, now)
            if stranded is None:
                continue
            retired.append(stranded)
            log.error("proposal.lease_stranded", row_id=row.id, week=row.week)

    return retired


def expire_overdue(
    *,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> list[ClaimedAction]:
    """Kill pending proposals whose hard deadline has passed.

    This is what `deadline` is for, and until now nothing read it. `execute_at`
    is when the veto window closes; `deadline` is the point past which acting is
    pointless or harmful — kickoff, for a lineup. A proposal that sat unexecuted
    through its deadline (the engine was down, the database unreachable, the
    worker not running) must not fire late and set a lineup for games already
    under way.
    """
    now = now or utcnow()
    expired: list[ClaimedAction] = []
    with session_scope(settings) as session:
        rows = session.exec(
            select(ProposedAction)
            .where(col(ProposedAction.status) == ActionStatus.PENDING.value)
            .where(col(ProposedAction.deadline).is_not(None))
            .where(col(ProposedAction.deadline) < now)
            .with_for_update()
        ).all()

        for row in rows:
            # Rebuilt BEFORE the row is mutated: an unreadable kind is failed by
            # the helper rather than marked expired, and either way the sweep
            # keeps going instead of rolling back every other overdue row.
            overdue = _claim_or_retire(session, row, now)
            if overdue is None:
                continue
            row.status = ActionStatus.EXPIRED.value
            row.error = "deadline passed before the proposal was executed"
            row.updated_at = now
            session.add(row)
            expired.append(overdue)
            log.warning("proposal.expired", row_id=row.id, week=row.week)

    return expired


def veto(
    row_id: int,
    decision_hash: str,
    *,
    settings: Settings | None = None,
) -> VetoOutcome:
    """Cancel a pending proposal on the user's say-so. Never raises.

    Every refusal names itself, because the entire value of this endpoint is
    that its answer is true. "Nothing happened" and "it already went out" are
    opposite facts and must never share a message — a user who taps a kill link,
    sees a bland acknowledgment, and finds the move made anyway is precisely the
    failure AGENTS.md puts above all others.

    `decision_hash` is checked, not just the id: a stale link from a superseded
    proposal must not cancel the decision that replaced it.
    """
    try:
        with session_scope(settings) as session:
            # with_for_update: a veto and a claim contend for exactly this
            # row, and "cancelled" vs "too late, it is in flight" are opposite
            # answers. Reading it unlocked lets both run and report success.
            row = session.exec(
                select(ProposedAction)
                .where(col(ProposedAction.id) == row_id)
                .with_for_update()
            ).first()
            if row is None:
                return VetoOutcome(False, "unknown", "No such proposal.")

            if row.decision_hash != decision_hash:
                return VetoOutcome(
                    False,
                    row.status,
                    "This link is for an earlier version of this decision, which has "
                    "already been replaced. Open the most recent alert instead.",
                    week=row.week,
                )

            if row.status == ActionStatus.VETOED.value:
                return VetoOutcome(
                    True,
                    row.status,
                    "Already cancelled. Nothing was sent to Yahoo.",
                    week=row.week,
                    summary=row.summary,
                )
            if row.status == ActionStatus.EXECUTED.value:
                return VetoOutcome(
                    False,
                    row.status,
                    "Too late — this is already live on Yahoo. Change it in the Yahoo "
                    "app if you want it undone.",
                    week=row.week,
                    summary=row.summary,
                )
            if row.status == ActionStatus.EXECUTING.value:
                return VetoOutcome(
                    False,
                    row.status,
                    "Too late — the write is in flight right now. Check the roster on "
                    "Yahoo in a moment to see what landed.",
                    week=row.week,
                    summary=row.summary,
                )
            if row.status != ActionStatus.PENDING.value:
                return VetoOutcome(
                    False,
                    row.status,
                    f"Nothing to cancel: this proposal is already {row.status}.",
                    week=row.week,
                    summary=row.summary,
                )

            row.status = ActionStatus.VETOED.value
            row.updated_at = utcnow()
            row.error = "vetoed by the user through the kill link"
            session.add(row)
            log.info("proposal.vetoed", row_id=row.id, week=row.week)
            return VetoOutcome(
                True,
                ActionStatus.VETOED.value,
                "Cancelled. Nothing will be sent to Yahoo for this decision.",
                week=row.week,
                summary=row.summary,
            )
    except Exception as exc:  # noqa: BLE001 - the route must answer, not 500
        log.error("proposal.veto_failed", row_id=row_id, error=str(exc))
        return VetoOutcome(
            False,
            "error",
            "Could not reach the database to cancel this. Nothing is confirmed — "
            "watch Telegram for what the bot reports next.",
        )


def record_worker_result(
    claimed: ClaimedAction,
    result: ExecutionResult,
    *,
    observed_mode: str | None = None,
    request_body: str = "",
    response_status: int | None = None,
    after_state: dict | None = None,
    settings: Settings | None = None,
) -> None:
    """Close out a row the worker owns. Never raises.

    Separate from `record_result` on purpose. That one refuses to touch a row it
    did not create, which is right for a proposing job that may have adopted
    another run's row — but the worker's whole job is finishing rows it did not
    create, so it gets its own door rather than a flag that weakens the other's
    guard.

    `request_body` is recorded because the body actually submitted to Yahoo was
    stored nowhere (review finding A#13). When a read-back disagrees with what we
    meant to send, the only way to tell a bad write from a bad parse is to have
    kept what went out.
    """
    try:
        with session_scope(settings) as session:
            row = session.exec(
                select(ProposedAction)
                .where(col(ProposedAction.id) == claimed.row_id)
                .with_for_update()
            ).first()
            if row is None:
                return
            if row.status != ActionStatus.EXECUTING.value:
                # Something else moved it while we held it — a veto that raced
                # the claim, or a reclaim that decided we were dead. Do not
                # overwrite that verdict with ours.
                log.warning(
                    "proposal.worker_result_skipped",
                    row_id=row.id,
                    status=row.status,
                    outcome=str(result.outcome),
                )
                return

            row.updated_at = utcnow()
            row.lease_expires_at = None
            row.request_body = request_body
            row.response_status = response_status
            if after_state is not None:
                row.after_state = after_state

            if result.outcome is Outcome.EXECUTED:
                row.status = ActionStatus.EXECUTED.value
                row.error = ""
                # `response_body` had no writer at all, and the detail was
                # discarded on success -- so WHAT YAHOO ACTUALLY DID existed
                # nowhere but the one Telegram message, which is the place it is
                # least recoverable from. A claim Yahoo queued and an add Yahoo
                # applied both land here as `executed`, and which one happened is
                # the whole question afterwards.
                row.response_body = f"{observed_mode or 'unknown'}: {result.detail}"[:4000]
            else:
                # INSTRUCTED included. A human being told what to do is not the
                # decision having happened, and `executed` means "confirmed live
                # on Yahoo by read-back". `failed` is re-proposable, so the next
                # scheduled run reconsiders from current state.
                row.status = ActionStatus.FAILED.value
                row.error = f"{result.outcome}: {result.detail}"
            session.add(row)
    except Exception as exc:  # noqa: BLE001 - recording must not break the worker
        log.error(
            "proposal.worker_result_write_failed", row_id=claimed.row_id, error=str(exc)
        )
