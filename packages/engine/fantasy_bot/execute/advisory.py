"""Advisory execution: decide everything, instruct precisely, execute nothing.

With Yahoo write access unavailable, this is the working product rather than a
consolation prize. The analysis — projections, availability-aware simulation,
win-probability optimization — is unchanged and is where nearly all the value
sits. What changes is the last hundred feet.

That makes the *message* the deliverable, so it is built to a standard: The user
should be able to act on it from his phone, in under a minute, without opening
the dashboard and without re-deriving anything. Concretely that means naming
both sides of every swap, leading with the deadline, and stating the cost of
doing nothing so a marginal move can be skipped guilt-free.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from fantasy_bot.execute.executor import (
    Action,
    ActionKind,
    ExecutionResult,
    Executor,
    Outcome,
)
from fantasy_bot.notify.telegram import redact_token

log = structlog.get_logger(__name__)

_HEADLINE = {
    ActionKind.SET_LINEUP: "Lineup change",
    ActionKind.ADD_DROP: "Add / drop",
    ActionKind.WAIVER_CLAIM: "Waiver claim",
    ActionKind.TRADE_RESPONSE: "Trade response",
}


@dataclass(frozen=True, slots=True)
class AdvisoryMessage:
    title: str
    body: str

    def as_text(self) -> str:
        return f"{self.title}\n\n{self.body}"


def render(action: Action, *, deadline: str = "", cost_of_inaction: str = "") -> AdvisoryMessage:
    """Build the instruction the user actually receives."""
    title = f"{_HEADLINE.get(action.kind, 'Action')} — Week {action.week}"

    lines: list[str] = []
    if deadline:
        # Deadline leads. Everything else is useless after it passes.
        lines.append(f"By {deadline}")
        lines.append("")
    lines.append(action.summary)

    if action.rationale:
        lines.append("")
        lines.append(action.rationale)

    if cost_of_inaction:
        lines.append("")
        # Stating the downside lets a marginal move be skipped without guilt,
        # and stops every alert reading as equally urgent.
        lines.append(f"If you skip it: {cost_of_inaction}")

    return AdvisoryMessage(title=title, body="\n".join(lines))


class AdvisoryExecutor(Executor):
    """Sends the instruction. Never touches Yahoo."""

    def __init__(self, notifier, *, deadline_for=None, cost_for=None, message_for=None) -> None:
        # `notifier` needs only .send(title, body); Telegram in production, a
        # capturing fake in tests.
        self._notifier = notifier
        self._deadline_for = deadline_for or (lambda action: "")
        self._cost_for = cost_for or (lambda action: "")
        # `message_for(action) -> AdvisoryMessage` replaces `render` outright.
        #
        # It exists because the weekly job's instruction is composed from more
        # than the decision — the current and opponent projections come off the
        # Yahoo snapshot, and an Action does not carry one. Routing that job
        # through this executor without the hook would silently change the
        # message the user has been receiving, which is the one thing wiring the
        # executor in is not allowed to do. Everything else here still applies:
        # one send, honest outcome, never autonomous.
        self._message_for = message_for

    @property
    def name(self) -> str:
        return "advisory"

    @property
    def is_autonomous(self) -> bool:
        # The honest answer, and it is surfaced everywhere. The user must never
        # believe a lineup was set when it was only recommended.
        return False

    def execute(self, action: Action) -> ExecutionResult:
        message = (
            self._message_for(action)
            if self._message_for is not None
            else render(
                action,
                deadline=self._deadline_for(action),
                cost_of_inaction=self._cost_for(action),
            )
        )
        try:
            result = self._notifier.send(message.title, message.body)
        except Exception as exc:  # noqa: BLE001 - a failed alert must be visible
            log.error("advisory.send_failed", kind=action.kind, error=str(exc))
            return ExecutionResult(
                action, Outcome.FAILED, redact_token(f"notify failed: {exc}")
            )

        # TelegramNotifier REPORTS a failure, it does not raise one -- its own
        # docstring says so: "Never raises -- a failed alert is reported, not
        # thrown." Catching only exceptions therefore made Outcome.FAILED
        # unreachable through the real notifier, and a 429, a transient 5xx, a
        # timeout mid-send, or a chat blocked after the pre-flight verify() all
        # returned INSTRUCTED for a message nobody received.
        #
        # That is the failure this whole file exists to prevent: a user who
        # believes his lineup was set and finds out Monday that it wasn't.
        #
        # None is treated as delivered so notifier fakes that return nothing
        # keep working; only an explicit delivered=False is a failure.
        if not getattr(result, "delivered", True):
            detail = getattr(result, "detail", "") or "notifier reported no delivery"
            log.error("advisory.not_delivered", kind=action.kind, detail=detail)
            return ExecutionResult(
                action, Outcome.FAILED, redact_token(f"notify failed: {detail}")
            )

        log.info("advisory.sent", kind=action.kind, key=action.idempotency_key)
        return ExecutionResult(action, Outcome.INSTRUCTED, "instruction delivered")
