"""Transport for acting on a decision.

Yahoo shut write access off. Verified empirically on 2026-09-13 against the
live OAuth endpoint with this app's client_id:

    scope=fspt-w  -> error=invalid_scope
    scope=fspt-r  -> error=invalid_scope
    scope=openid  -> accepted

and Yahoo's own developer portal now states: "The Yahoo Fantasy Sports API
currently provides read access only. Write access is not available at this
time." API access at all now requires a human-reviewed application.

So the transport is no longer a settled detail — it is the part of the system
most likely to change, possibly more than once. Everything upstream (crosswalk,
projections, simulation, optimization) is transport-independent and stays
untouched across these options:

  AdvisoryExecutor  -- decides everything, executes nothing. Sends the user an
                       instruction precise enough to action in under a minute.
                       Works today, zero platform risk. Currently the default.
  YahooApiExecutor  -- the original design. Reactivate if Yahoo restores write.
  BrowserExecutor   -- drives the Yahoo UI directly. Fully autonomous, but
                       carries genuine terms-of-service and account risk and is
                       not built without an explicit decision to accept that.

Keeping this behind one interface means the brain is never rewritten to chase
the transport.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum


class ActionKind(StrEnum):
    SET_LINEUP = "set_lineup"
    ADD_DROP = "add_drop"
    WAIVER_CLAIM = "waiver_claim"
    TRADE_RESPONSE = "trade_response"


class Outcome(StrEnum):
    EXECUTED = "executed"  # the change is live on Yahoo
    INSTRUCTED = "instructed"  # a human was told exactly what to do
    BLOCKED = "blocked"  # kill switch, veto, or dry run
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Action:
    """A decision, ready to act on, independent of how it gets there."""

    kind: ActionKind
    week: int
    # Human-readable summary used verbatim in advisory mode, so it must be
    # precise enough to follow without the dashboard open.
    summary: str
    # Structured payload for API/browser transports.
    payload: dict
    # Stable across retries and across processes: blake2b, never hash(), which
    # CPython salts per process. Formatted "{league_key}|{week}|{decision_hash}".
    #
    # The enforcing constraint is on FOUR columns — (league_key, week, kind,
    # decision_hash) on proposed_action — because `kind` is not in this string
    # but is carried alongside it on the Action. Whoever wires the executor must
    # pass both; the key on its own does not identify a row.
    idempotency_key: str
    rationale: str = ""

    @property
    def league_key(self) -> str:
        """The league half of the key.

        Raises rather than returning "" for a key that is not in the documented
        three-part shape. `propose()` guards on `if action.league_key and ...`,
        so an empty string there did not fail the cross-check -- it SKIPPED it,
        turning the one thing that stops the queue silently splitting in two
        into a no-op. A guard that disables itself on malformed input is worse
        than no guard, because it reads as protection.
        """
        parts = self.idempotency_key.split("|")
        if len(parts) != 3 or not parts[0]:
            raise ValueError(
                f"idempotency_key {self.idempotency_key!r} is not "
                "'{league_key}|{week}|{hash}'; refusing to guess the league"
            )
        return parts[0]

    @property
    def decision_hash(self) -> str:
        """The decision fingerprint on its own — the `decision_hash` column.

        Taking the key apart lives here rather than in every caller so the
        format is stated in one place. `rsplit` rather than `split` because the
        league key is the part most likely to grow a separator one day, and the
        fingerprint is always last.
        """
        return self.idempotency_key.rsplit("|", 1)[-1]


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    action: Action
    outcome: Outcome
    detail: str = ""

    @property
    def succeeded(self) -> bool:
        return self.outcome in (Outcome.EXECUTED, Outcome.INSTRUCTED)


class Executor(ABC):
    """How a decision reaches the league."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def is_autonomous(self) -> bool:
        """True when no human action is needed to complete the move.

        Surfaced in the dashboard and in every alert. The user must never be
        left believing a lineup was set when it was only recommended.
        """

    @abstractmethod
    def execute(self, action: Action) -> ExecutionResult: ...
