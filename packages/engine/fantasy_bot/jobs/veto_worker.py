"""The worker at the end of the veto window.

D4: a decision is proposed, the user gets a window to kill it, and if they say
nothing the worker executes it on the deadline. The proposing job writes the row
and sends the alert; everything after that happens here.

One pass, in a fixed order, and the order is load-bearing:

  1. `reclaim_stranded` — retire claims whose worker died. `executing` is an
     OPEN status, so a stranded row blocks every later proposal for that week.
     It runs first so a crash from the previous pass cannot wedge this one.
  2. `expire_overdue` — kill pending rows past their hard deadline, before they
     can be claimed. A lineup submitted after kickoff is worse than none.
  3. `claim_due` — take the rows whose window has closed, then execute each.

**Nothing here decides anything.** It executes decisions already made and
already recorded, rebuilt from the row rather than from memory (D1). If the
executor cannot write, the fallback is to tell the user exactly what to do by hand
— going quiet about a move we could not make is the failure mode this whole
system is built to avoid.

**It carries every kind, so none of its text may assume one.** The queue holds
lineups, adds, drops and waiver claims; `claim_due` does not filter by kind and
should not, since one worker draining one queue in deadline order is the whole
design. What differs per kind is which executor the move goes to — resolved in
`execute/factory.py` from `row.action.kind` — and what a result honestly claims.
`executed` means live and verified for a lineup and *queued* for a waiver claim,
and those cannot share a sentence: telling the user a claim is "live on Yahoo now"
would have him believing he has a player Yahoo has not given him.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from fantasy_bot.config import Settings
from fantasy_bot.execute.advisory import AdvisoryMessage
from fantasy_bot.execute.executor import ActionKind, ExecutionResult, Executor, Outcome
from fantasy_bot.execute.factory import build_executor
from fantasy_bot.execute.proposals import (
    FOLLOW_UP_KEY,
    YAHOO_REFUSED,
    ClaimedAction,
    claim_due,
    expire_overdue,
    reclaim_stranded,
    record_worker_result,
)
from fantasy_bot.execute.transactions import (
    MODE_APPLIED,
    MODE_QUEUED,
    TRANSACTION_ALERTED_PREFIXES,
    TRANSACTION_KINDS,
)
from fantasy_bot.jobs.weekly import SLOTS
from fantasy_bot.notify.telegram import Level, TelegramNotifier

log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerPass:
    """What one pass did. `touched` is what decides whether to leave a breadcrumb."""

    reclaimed: int = 0
    expired: int = 0
    executed: int = 0
    # Counted apart from `executed` on purpose. An advisory instruction that
    # reached the user is a successful pass, but it is NOT the decision having
    # happened — the row is written `failed` precisely because nothing went to
    # Yahoo. Folding the two together made the breadcrumb, and therefore
    # /api/runs and the watchdog, report "executed 1" for a move nobody made.
    instructed: int = 0
    failed: int = 0

    @property
    def touched(self) -> int:
        return (
            self.reclaimed + self.expired + self.executed + self.instructed + self.failed
        )


def run_veto_worker(
    settings: Settings,
    *,
    notifier: TelegramNotifier | None = None,
    executor: Executor | None = None,
) -> WorkerPass:
    """One pass over the queue. Never raises — a worker that dies stops the bot.

    That is enforced here rather than asserted: `reclaim_stranded`,
    `expire_overdue` and `claim_due` each open their own transaction and will
    raise if Postgres is unreachable, so the sweep is wrapped. An earlier version
    of this docstring made the promise without the try, which is the class of
    claim defect this repo keeps finding — a comment asserting something the code
    does not do.
    """
    if not settings.bot_enabled:
        log.info("veto_worker.skipped", reason="BOT_ENABLED=false")
        return WorkerPass()

    notifier = notifier or TelegramNotifier(settings)
    try:
        return _sweep(settings, notifier, executor)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("veto_worker.pass_failed", error=f"{type(exc).__name__}: {exc}")
        return WorkerPass(failed=1)


def _sweep(
    settings: Settings, notifier: TelegramNotifier, executor: Executor | None
) -> WorkerPass:
    retired = reclaim_stranded(settings=settings)
    for row in retired:
        # CRITICAL, and worded for the one thing that matters: we do not know
        # whether the write landed. Saying "failed" alone would imply it did not.
        _alert(
            notifier,
            "Proposal stranded mid-write",
            f"Week {row.action.week}: a worker claimed this move and never reported "
            f"back.\n\n{row.action.summary}\n\n"
            "WHETHER IT REACHED YAHOO IS UNKNOWN. Check the roster by hand before "
            "assuming either way. The bot will not retry it; the next scheduled run "
            "will reconsider from whatever the roster actually says.",
            Level.CRITICAL,
        )

    dropped = expire_overdue(settings=settings)
    for row in dropped:
        _alert(
            notifier,
            "Proposal expired unexecuted",
            f"Week {row.action.week}: the deadline passed before this could be "
            f"executed, so nothing was sent.\n\n{row.action.summary}\n\n"
            f"{_instruction_for(row)}".strip(),
            Level.CRITICAL,
        )

    claimed = claim_due(settings=settings)
    executed = instructed = failed = 0
    for row in claimed:
        outcome = _execute_one(settings, row, notifier=notifier, executor=executor)
        if outcome is Outcome.EXECUTED:
            executed += 1
        elif outcome is Outcome.INSTRUCTED:
            instructed += 1
        else:
            failed += 1

    result = WorkerPass(
        reclaimed=len(retired),
        expired=len(dropped),
        executed=executed,
        instructed=instructed,
        failed=failed,
    )
    if result.touched:
        log.info(
            "veto_worker.pass",
            reclaimed=result.reclaimed,
            expired=result.expired,
            executed=result.executed,
            instructed=result.instructed,
            failed=result.failed,
        )
    return result


def _execute_one(
    settings: Settings,
    row: ClaimedAction,
    *,
    notifier: TelegramNotifier,
    executor: Executor | None,
) -> Outcome:
    """Execute one claimed row and close it out. Returns what actually happened.

    The Outcome rather than a bool, because "it worked" collapses two different
    facts — a move made on Yahoo and a human told to make one — and the caller
    reports them to the watchdog.
    """
    executor = executor or build_executor(
        settings,
        notifier,
        kind=row.action.kind,
        expected_slots=SLOTS,
        # A real message, not a placeholder. `AdvisoryExecutor` treats any
        # non-None hook as authoritative and dereferences what it returns, so a
        # `lambda: None` here does not mean "no override" — it means
        # `None.title`, which the executor's broad except then reports to the user
        # as "could not submit your lineup: 'NoneType' object has no attribute
        # 'title'". That is the advisory path, which is what production runs
        # today, so it would have fired on the first Friday after deploy.
        message_for=lambda _action: AdvisoryMessage(
            title=f"{_do_it_yourself(row.action.kind)} — week {row.action.week}",
            body=_instruction_for(row),
        ),
    )

    try:
        result = executor.execute(row.action)
    except Exception as exc:  # noqa: BLE001 - Executor.execute is contracted not to raise
        log.error("veto_worker.executor_raised", row_id=row.row_id, error=str(exc))
        result = ExecutionResult(
            row.action, Outcome.FAILED, f"executor raised {type(exc).__name__}: {exc}"
        )

    # The body is taken from the executor AFTER the call, so it is the body that
    # was actually sent rather than one built by a second, speculative read.
    # Recording a body we never submitted would be a false record in the exact
    # place a false record is most expensive: when a read-back disagrees, this is
    # what you diff against (review finding A#13).
    # What the executor OBSERVED Yahoo do, which is not always what the decision
    # predicted -- the same body produces an immediate add or a pending claim
    # depending on the player's status, and that status can flip between the
    # Tuesday scan and the write twelve hours later.
    observed_mode = getattr(executor, "last_observed_mode", None)

    record_worker_result(
        row,
        result,
        observed_mode=observed_mode,
        request_body=getattr(executor, "last_request_body", ""),
        response_status=getattr(executor, "last_response_status", None),
        # The read-back, which `db/models.py` calls the only proof a write
        # landed. The executor already performs it to verify; without passing it
        # through, the column stayed NULL for every row ever written.
        after_state=getattr(executor, "last_after_state", None),
        settings=settings,
    )

    if result.outcome is Outcome.EXECUTED:
        _alert(
            notifier,
            f"Done — week {row.action.week}",
            f"{row.action.summary}\n\n"
            f"{_what_executed_means(row.action.kind, observed=observed_mode)}\n\n"
            f"{result.detail}".strip(),
        )
        follow_up = row.action.payload.get(FOLLOW_UP_KEY)
        if follow_up and observed_mode == MODE_APPLIED:
            _follow_up(settings, str(follow_up))
        return Outcome.EXECUTED

    if result.outcome is Outcome.INSTRUCTED:
        # Advisory mode. `AdvisoryExecutor` has already sent the instruction —
        # that IS its execute() — so nothing is sent here. A second message would
        # be a duplicate, and writing one that restates the decision is how the
        # two copies drift into disagreeing.
        log.info("veto_worker.instructed", row_id=row.row_id, week=row.action.week)
        return Outcome.INSTRUCTED

    if (
        row.action.kind in TRANSACTION_KINDS
        and result.detail.startswith(TRANSACTION_ALERTED_PREFIXES)
    ):
        # The executor has already told the user exactly what happened. The degraded
        # message below would repeat it and then contradict it: "make this move
        # by hand" is the drop a guard exists to stop, a move Yahoo just refused,
        # or a second drop after "submitted but unverified".
        log.warning("veto_worker.already_alerted", row_id=row.row_id, detail=result.detail)
        if getattr(executor, "last_response_status", None) == YAHOO_REFUSED:
            _next_best(settings, row)
        return result.outcome

    # BLOCKED or FAILED. Degraded mode: the bot could not write, so it must still
    # say exactly what to do rather than going quiet.
    _alert(
        notifier,
        f"{_could_not(row.action.kind)} — week {row.action.week}",
        f"The bot decided this and could NOT submit it:\n\n{row.action.summary}\n\n"
        f"Reason: {result.detail}\n\n"
        f"{_instruction_for(row)}\n\n{_by_hand(row.action.kind)}".strip(),
        Level.CRITICAL,
    )
    return result.outcome


# The worker carries every kind, so none of its text may assume one. Each of
# these was a hardcoded lineup string, which for a waiver claim meant telling
# the user their lineup had failed when what failed was a claim -- and, worse, the
# success case asserting a roster read-back that a claim can never have.

_DO_IT_YOURSELF = {
    ActionKind.SET_LINEUP: "Set this yourself",
    ActionKind.ADD_DROP: "Make this move yourself",
    ActionKind.WAIVER_CLAIM: "Put this claim in yourself",
    ActionKind.TRADE_RESPONSE: "Answer this trade yourself",
}

_COULD_NOT = {
    ActionKind.SET_LINEUP: "Could not set your lineup",
    ActionKind.ADD_DROP: "Could not make your add/drop",
    ActionKind.WAIVER_CLAIM: "Could not submit your waiver claim",
    ActionKind.TRADE_RESPONSE: "Could not answer that trade",
}


# The degraded path's closing line. "by hand" is the load-bearing phrase and
# stays in every variant: this message is sent precisely when the bot could not
# make the move, so the one thing it has to convey is that nobody will make it
# unless the user does.
_BY_HAND = {
    ActionKind.SET_LINEUP: "Set it by hand on Yahoo.",
    ActionKind.ADD_DROP: "Make this move by hand on Yahoo.",
    ActionKind.WAIVER_CLAIM: "Put this claim in by hand on Yahoo.",
    ActionKind.TRADE_RESPONSE: "Answer it by hand on Yahoo.",
}


def _next_best(settings: Settings, row: ClaimedAction) -> None:
    """Look again after Yahoo refuses a move, since the scan chose only one.

    The refused move is held for the cycle (`refused_moves`), so this settles on
    something else or on nothing. A fill goes back through the lineup job that
    asked for it. Never raises: this pass still has rows to close out.
    """
    follow_up = row.action.payload.get(FOLLOW_UP_KEY)
    if follow_up:
        _follow_up(settings, str(follow_up))
        return
    if not row.action.payload.get("add_id"):
        return  # A room-making drop has its own path, and no alternative to rank.
    from fantasy_bot.jobs.waivers import run_waiver_scan

    try:
        run_waiver_scan(settings, week=row.action.week, free_agents_only=True)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("veto_worker.next_best_failed", week=row.action.week, error=str(exc))


def _follow_up(settings: Settings, job_id: str) -> None:
    """Run the lineup job a hole-fill add asked for, now that the add is live.

    Only for an add Yahoo APPLIED: a queued claim is not on the roster yet, and
    a lineup run then would find the same hole and ask for the same fill. The
    run proposes its lineup through the queue like any other, so the user still
    gets its window. Never raises: the add has already happened, and this pass
    still has rows to close out.
    """
    from fantasy_bot.jobs.scheduler import lineup_job

    try:
        lineup_job(settings, job_id=job_id)
    except Exception as exc:  # noqa: BLE001 - see docstring
        log.error("veto_worker.follow_up_failed", job=job_id, error=str(exc))


def _do_it_yourself(kind: ActionKind) -> str:
    return _DO_IT_YOURSELF.get(kind, "Do this yourself")


def _by_hand(kind: ActionKind) -> str:
    return _BY_HAND.get(kind, "Do it by hand on Yahoo.")


def _could_not(kind: ActionKind) -> str:
    return _COULD_NOT.get(kind, "Could not submit this move")


def _what_executed_means(kind: ActionKind, *, observed: str | None = None) -> str:
    """What `executed` is actually claiming, which is not the same for each kind.

    For a lineup it means live and verified. For a WAIVER CLAIM it can only ever
    mean *queued* — AGENTS.md fixes that meaning, and the roster will correctly
    show the player absent until Yahoo's weekly run. Saying "this is live on
    Yahoo now" about a claim would be the exact failure this project rates
    worst: The user believing they have a player they do not have.

    **`observed` wins over `kind`, and that is the whole point.** The decision
    classifies free-agent-versus-waiver at the Tuesday scan; the write lands
    around twelve hours later, and a player's status flips in that window
    whenever another manager drops someone. `TransactionExecutor._confirm`
    deliberately reads back what Yahoo actually did rather than trusting the
    decision — and describing the move by `kind` anyway threw that away, in both
    directions: an ADD_DROP that Yahoo queued was announced as live on the
    roster, and a WAIVER_CLAIM Yahoo applied at once was announced as not yours
    yet, so the player would sit unstarted in a lineup that already owned him.
    """
    if observed == MODE_QUEUED:
        return _QUEUED_MEANS
    if observed == MODE_APPLIED:
        return _APPLIED_MEANS
    if kind is ActionKind.WAIVER_CLAIM:
        return _QUEUED_MEANS
    if kind is ActionKind.ADD_DROP:
        return _APPLIED_MEANS
    return "This is live on Yahoo now; the change was confirmed by reading the roster back."


_QUEUED_MEANS = (
    "This claim is QUEUED with Yahoo — it is not yours yet. Claims are "
    "processed around 1:00 AM PT Wednesday, and your roster will correctly not "
    "show the player until then. You can still cancel it in the Yahoo app "
    "before it runs."
)

_APPLIED_MEANS = "This is live on Yahoo now; confirmed by reading the roster back."


def _instruction_for(row: ClaimedAction) -> str:
    """What to tell the user to do by hand.

    The proposing job stored the text it rendered, because the worker holds an
    `Action` and not the `TeamSnapshot` that text was built from. A row written
    before that field existed — or by a job that could not persist it — falls
    back to the decision itself rather than to an empty message, since an empty
    body is the one thing that must never reach the notifier.
    """
    if row.instruction:
        return row.instruction
    parts = [row.action.summary, row.action.rationale]
    return "\n\n".join(p for p in parts if p) or "See the Yahoo app."


def _alert(
    notifier: TelegramNotifier, title: str, body: str, level: Level = Level.INFO
) -> None:
    """Send, and record a send that failed. Never raises.

    `notifier.send` returns a result rather than raising, and an alert that was
    never delivered used to be indistinguishable from one that was.
    """
    try:
        sent = notifier.send(title, body, level)
    except Exception as exc:  # noqa: BLE001
        log.error("veto_worker.alert_raised", title=title, error=str(exc))
        return
    if not getattr(sent, "delivered", True):
        log.error("veto_worker.alert_not_delivered", title=title, detail=sent.detail)
