"""The worker at the end of the veto window, and the queue moves it makes.

`test_proposals.py` covers getting a row onto the queue. This covers taking it
off again, which is where the irreversible thing happens.

The properties, in the order they matter:

  * a claim is DURABLE before the executor is called (D4). Everything else in
    this file is survivable; getting this wrong means a crash mid-write leaves a
    row reading `pending` and the next pass submits the same lineup twice,
  * a stranded claim is retired to `failed`, never retried, because whether the
    write landed is unknown,
  * a vetoed row is never executed, and a veto that arrives too late says so
    rather than reporting a success it did not cause,
  * a decision that could not be written still reaches the user as an instruction.
    Going quiet about a lineup we failed to set is the worst outcome here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ActionStatus, ProposedAction, utcnow
from fantasy_bot.execute.executor import (
    Action,
    ActionKind,
    ExecutionResult,
    Executor,
    Outcome,
)
from fantasy_bot.execute.proposals import (
    INSTRUCTION_KEY,
    ClaimedAction,
    claim_due,
    expire_overdue,
    propose,
    reclaim_stranded,
    record_worker_result,
    veto,
)
from fantasy_bot.execute.transactions import MODE_APPLIED, MODE_QUEUED
from fantasy_bot.jobs.veto_worker import _execute_one, run_veto_worker

LEAGUE = "470.l.424242"
INSTRUCTION = "Start QB One over QB Two."


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'q.db'}",
        bot_enabled=True,
        veto_token_secret="secret",
    )
    SQLModel.metadata.create_all(get_engine(s))
    return s


def an_action(
    lineup: str = "a", *, week: int = 2, kind: ActionKind = ActionKind.SET_LINEUP
) -> Action:
    """A lineup by default, because most of this file is about one.

    `kind` is a parameter because the worker carries every kind and none of its
    text may assume one -- see TestTheWorkerDoesNotCallEverythingALineup.
    """
    if kind is not ActionKind.SET_LINEUP:
        return Action(
            kind=kind,
            week=week,
            summary=f"Claim player {lineup}, drop someone.",
            payload={"add_id": lineup, "drop_id": "old", "add_name": "New Guy"},
            idempotency_key=f"{LEAGUE}|{week}|{lineup}",
            rationale="because",
        )
    return Action(
        kind=kind,
        week=week,
        summary=f"Start lineup {lineup}.",
        payload={"slots": [{"index": 0, "slot": "QB", "player_id": lineup}]},
        idempotency_key=f"{LEAGUE}|{week}|{lineup}",
        rationale="because",
    )


def queue(settings: Settings, *, due: bool = True, **kw):
    """A pending row, due by default."""
    offset = timedelta(minutes=-1 if due else 60)
    return propose(
        an_action(kw.pop("lineup", "a"), kind=kw.pop("kind", ActionKind.SET_LINEUP)),
        league_key=LEAGUE,
        settings=settings,
        execute_at=utcnow() + offset,
        deadline=utcnow() + timedelta(days=1),
        extra_payload={INSTRUCTION_KEY: INSTRUCTION},
        **kw,
    )


def row_of(settings: Settings, row_id: int) -> ProposedAction:
    with Session(get_engine(settings)) as s:
        found = s.get(ProposedAction, row_id)
        assert found is not None
        return found


def all_rows(settings: Settings) -> list[ProposedAction]:
    with Session(get_engine(settings)) as s:
        return list(s.exec(select(ProposedAction)).all())


@dataclass
class Sent:
    title: str
    body: str
    level: object


class FakeNotifier:
    def __init__(self, delivered: bool = True) -> None:
        self.sent: list[Sent] = []
        self._delivered = delivered

    def verify(self):
        return type("R", (), {"delivered": True, "detail": ""})()

    def send(self, title, body, level=None):
        self.sent.append(Sent(title, body, level))
        return type("R", (), {"delivered": self._delivered, "detail": ""})()


class StubExecutor(Executor):
    def __init__(self, outcome: Outcome, detail: str = "", *, on_execute=None) -> None:
        self._outcome = outcome
        self._detail = detail
        self._on_execute = on_execute
        self.calls: list[Action] = []

    @property
    def name(self) -> str:
        return "stub"

    @property
    def is_autonomous(self) -> bool:
        return self._outcome is Outcome.EXECUTED

    def execute(self, action: Action) -> ExecutionResult:
        self.calls.append(action)
        if self._on_execute is not None:
            self._on_execute()
        return ExecutionResult(action, self._outcome, self._detail)


class TestTheClaimIsCommittedBeforeTheWriteIsAttempted:
    """D4's one ordering rule, and the only one here that is not recoverable.

    Checked by breaking it: make `claim_due` set the status without committing
    and this test still sees `pending` from the second connection, because the
    uncommitted UPDATE is invisible outside its transaction.
    """

    def test_the_row_reads_executing_from_another_connection_during_execute(self, settings):
        proposal = queue(settings)
        seen: list[str] = []

        def peek() -> None:
            # A genuinely separate session, which is what a crashed worker's
            # replacement would use.
            seen.append(row_of(settings, proposal.row_id).status)

        executor = StubExecutor(Outcome.EXECUTED, "done", on_execute=peek)
        run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)

        assert seen == [ActionStatus.EXECUTING.value]

    def test_attempts_is_incremented_by_the_claim(self, settings):
        proposal = queue(settings)
        claimed = claim_due(settings=settings)
        assert [c.row_id for c in claimed] == [proposal.row_id]
        assert row_of(settings, proposal.row_id).attempts == 1


class TestOnlyDueRowsAreClaimed:
    def test_a_window_still_open_is_left_alone(self, settings):
        proposal = queue(settings, due=False)
        assert claim_due(settings=settings) == []
        assert row_of(settings, proposal.row_id).status == ActionStatus.PENDING.value

    def test_a_vetoed_row_is_never_claimed(self, settings):
        proposal = queue(settings)
        veto(proposal.row_id, "a", settings=settings)

        executor = StubExecutor(Outcome.EXECUTED)
        run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)

        assert executor.calls == []
        assert row_of(settings, proposal.row_id).status == ActionStatus.VETOED.value


class TestAStrandedClaimIsRetiredRatherThanRetried:
    """A lease expires because a worker died holding it.

    The one thing not known is whether it died before or after the PUT, so
    re-queueing would be a blind retry of a write that may already have landed.
    AGENTS.md's rule for an uncertain write is to fail the row and let the next
    scheduled run reconsider from current state.
    """

    def test_it_becomes_failed_and_not_pending(self, settings):
        proposal = queue(settings)
        claim_due(settings=settings)
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, proposal.row_id)
            row.lease_expires_at = utcnow() - timedelta(minutes=1)
            s.add(row)
            s.commit()

        retired = reclaim_stranded(settings=settings)

        assert len(retired) == 1
        assert row_of(settings, proposal.row_id).status == ActionStatus.FAILED.value

    def test_the_alert_says_the_outcome_is_unknown(self, settings):
        """"Failed" alone would read as "nothing happened", which is not known."""
        proposal = queue(settings)
        claim_due(settings=settings)
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, proposal.row_id)
            row.lease_expires_at = utcnow() - timedelta(minutes=1)
            s.add(row)
            s.commit()

        notifier = FakeNotifier()
        run_veto_worker(settings, notifier=notifier, executor=StubExecutor(Outcome.EXECUTED))

        assert any("UNKNOWN" in s.body for s in notifier.sent)

    def test_a_live_lease_is_left_alone(self, settings):
        proposal = queue(settings)
        claim_due(settings=settings)
        assert reclaim_stranded(settings=settings) == []
        assert row_of(settings, proposal.row_id).status == ActionStatus.EXECUTING.value


class TestAnOverdueProposalExpiresInsteadOfFiringLate:
    def test_a_pending_row_past_its_deadline_is_expired(self, settings):
        proposal = propose(
            an_action(),
            league_key=LEAGUE,
            settings=settings,
            execute_at=utcnow() - timedelta(hours=3),
            deadline=utcnow() - timedelta(hours=2),
            extra_payload={INSTRUCTION_KEY: INSTRUCTION},
        )
        assert expire_overdue(settings=settings)
        assert row_of(settings, proposal.row_id).status == ActionStatus.EXPIRED.value

    def test_the_worker_expires_before_it_claims(self, settings):
        """Order matters: expiry runs first, so an overdue row is never executed.

        Both conditions are true of the same row here — its window closed AND
        its deadline passed — so a worker that claimed first would set a lineup
        for games already under way.
        """
        propose(
            an_action(),
            league_key=LEAGUE,
            settings=settings,
            execute_at=utcnow() - timedelta(hours=3),
            deadline=utcnow() - timedelta(hours=2),
            extra_payload={INSTRUCTION_KEY: INSTRUCTION},
        )
        executor = StubExecutor(Outcome.EXECUTED)
        outcome = run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)

        assert executor.calls == []
        assert outcome.expired == 1


class TestTheVetoTellsTheTruthAboutWhatItDid:
    def test_a_pending_row_is_cancelled(self, settings):
        proposal = queue(settings)
        outcome = veto(proposal.row_id, "a", settings=settings)
        assert outcome.accepted
        assert row_of(settings, proposal.row_id).status == ActionStatus.VETOED.value

    def test_vetoing_twice_is_idempotent_and_still_reports_success(self, settings):
        proposal = queue(settings)
        veto(proposal.row_id, "a", settings=settings)
        second = veto(proposal.row_id, "a", settings=settings)
        assert second.accepted
        assert "Already cancelled" in second.detail

    def test_an_executed_row_refuses_and_says_it_is_already_live(self, settings):
        """The failure this project rates worst, inverted.

        A user who taps a kill link, is told "cancelled", and finds the move made
        anyway is exactly what AGENTS.md puts above everything else.
        """
        proposal = queue(settings)
        claimed = claim_due(settings=settings)
        record_worker_result(
            claimed[0], ExecutionResult(an_action(), Outcome.EXECUTED, "done"), settings=settings
        )

        outcome = veto(proposal.row_id, "a", settings=settings)
        assert not outcome.accepted
        assert "already live" in outcome.detail

    def test_a_row_being_written_right_now_refuses(self, settings):
        proposal = queue(settings)
        claim_due(settings=settings)
        outcome = veto(proposal.row_id, "a", settings=settings)
        assert not outcome.accepted
        assert "in flight" in outcome.detail

    def test_a_link_to_a_superseded_proposal_refuses(self, settings):
        """Friday's link, tapped after Sunday's sweep replaced the decision.

        The guard that fires here is the STATUS check, not the hash check —
        superseding moves the row out of `pending`, so it is already
        uncancellable by the time the stale link arrives. Worth being precise
        about: an earlier version of this test claimed to cover the hash binding
        and passed with that binding deleted, which is the "test that cannot
        fail" pattern the project's incident notes lists. The hash binding is covered below.
        """
        first = queue(settings, lineup="a")
        queue(settings, lineup="b")  # supersedes the first

        outcome = veto(first.row_id, "a", settings=settings)
        assert not outcome.accepted
        assert row_of(settings, first.row_id).status == ActionStatus.SUPERSEDED.value

    def test_a_claim_naming_the_wrong_hash_refuses_even_on_a_pending_row(self, settings):
        """The hash binding itself, on the one state where it can decide.

        Defense in depth rather than a reachable production state: a row's
        `decision_hash` never changes after insert, and the token is HMAC-signed,
        so (row_id, hash) cannot normally disagree. It matters if row ids are
        ever reused, if a token is minted from the wrong proposal, or if the
        signing key is shared with something that means a different row — and
        the cost of keeping it is one comparison.
        """
        proposal = queue(settings, lineup="a")
        outcome = veto(proposal.row_id, "not-the-hash", settings=settings)

        assert not outcome.accepted
        assert "already been replaced" in outcome.detail
        assert row_of(settings, proposal.row_id).status == ActionStatus.PENDING.value

    def test_an_unknown_row_refuses(self, settings):
        assert not veto(9999, "a", settings=settings).accepted


class TestClosingOutTheRow:
    def test_executed_means_executed(self, settings):
        proposal = queue(settings)
        claimed = claim_due(settings=settings)
        record_worker_result(
            claimed[0],
            ExecutionResult(an_action(), Outcome.EXECUTED, "confirmed"),
            request_body="<fantasy_content/>",
            response_status=200,
            settings=settings,
        )
        row = row_of(settings, proposal.row_id)
        assert row.status == ActionStatus.EXECUTED.value
        assert row.request_body == "<fantasy_content/>"
        assert row.response_status == 200
        assert row.lease_expires_at is None

    def test_an_instructed_row_is_not_recorded_as_executed(self, settings):
        """A human being told what to do is not the decision having happened.

        `executed` means "confirmed live on Yahoo by read-back". Recording an
        advisory instruction as executed is the lie this whole system is built
        to avoid, and it would also make the row terminal so the next run would
        not re-derive it.
        """
        proposal = queue(settings)
        claimed = claim_due(settings=settings)
        record_worker_result(
            claimed[0],
            ExecutionResult(an_action(), Outcome.INSTRUCTED, "told him"),
            settings=settings,
        )
        assert row_of(settings, proposal.row_id).status == ActionStatus.FAILED.value

    def test_it_refuses_to_overwrite_a_row_something_else_moved(self, settings):
        """A veto that raced the claim must not be overwritten by our verdict."""
        proposal = queue(settings)
        claimed = claim_due(settings=settings)
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, proposal.row_id)
            row.status = ActionStatus.VETOED.value
            s.add(row)
            s.commit()

        record_worker_result(
            claimed[0], ExecutionResult(an_action(), Outcome.EXECUTED, "done"), settings=settings
        )
        assert row_of(settings, proposal.row_id).status == ActionStatus.VETOED.value


class TestAWriteThatFailedStillReachesJames:
    """Degraded mode. Under autonomy a dead cookie means the lineup is not set,
    and the bot going quiet about that is worse than never having been
    autonomous at all."""

    def test_a_blocked_write_sends_the_stored_instruction(self, settings):
        queue(settings)
        notifier = FakeNotifier()
        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.BLOCKED, "writes disabled"),
        )
        bodies = "\n".join(s.body for s in notifier.sent)
        assert INSTRUCTION in bodies
        assert "by hand" in bodies

    def test_a_failed_write_marks_the_row_failed(self, settings):
        proposal = queue(settings)
        run_veto_worker(
            settings, notifier=FakeNotifier(), executor=StubExecutor(Outcome.FAILED, "500")
        )
        assert row_of(settings, proposal.row_id).status == ActionStatus.FAILED.value

    def test_an_executor_that_raises_is_caught_and_recorded(self, settings):
        """`Executor.execute` is contracted never to raise, but a contract is not
        a mechanism — and a worker that dies mid-pass strands its own claim."""

        class Exploding(StubExecutor):
            def execute(self, action):
                raise RuntimeError("boom")

        proposal = queue(settings)
        outcome = run_veto_worker(
            settings, notifier=FakeNotifier(), executor=Exploding(Outcome.EXECUTED)
        )
        assert outcome.failed == 1
        assert row_of(settings, proposal.row_id).status == ActionStatus.FAILED.value


class TestTheWorkerIsSafeToRunConstantly:
    def test_an_idle_pass_touches_nothing_and_reports_nothing(self, settings):
        notifier = FakeNotifier()
        outcome = run_veto_worker(
            settings, notifier=notifier, executor=StubExecutor(Outcome.EXECUTED)
        )
        assert outcome.touched == 0
        assert notifier.sent == []

    def test_a_disabled_bot_does_nothing_at_all(self, settings):
        queue(settings)
        off = settings.model_copy(update={"bot_enabled": False})
        executor = StubExecutor(Outcome.EXECUTED)
        assert run_veto_worker(off, notifier=FakeNotifier(), executor=executor).touched == 0
        assert executor.calls == []

    def test_a_second_pass_does_not_execute_the_same_row_again(self, settings):
        """D3 at the queue level: one decision, one write."""
        queue(settings)
        executor = StubExecutor(Outcome.EXECUTED, "done")
        run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)
        run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)
        assert len(executor.calls) == 1
        assert len(all_rows(settings)) == 1


class TestTheRealExecutorPathNotAStub:
    """The gap that let a CRITICAL through.

    Every other test in this file injects `executor=StubExecutor(...)`, so
    `build_executor` — the thing production actually runs — was never called by
    any of them. It was broken: the worker passed `message_for=lambda _a: None`,
    `AdvisoryExecutor` treats any non-None hook as authoritative and dereferences
    what it returns, and `None.title` became, via a broad except, a CRITICAL
    Telegram alert reading "could not set your lineup: 'NoneType' object has no
    attribute 'title'" — for a lineup it was never going to submit.

    So these call `run_veto_worker` with NO executor argument.
    """

    def test_advisory_mode_delivers_the_instruction_and_does_not_cry_failure(self, settings):
        advisory = settings.model_copy(update={"bot_dry_run": True})
        assert advisory.writes_allowed is False

        queue(advisory)
        notifier = FakeNotifier()
        # The notifier the factory hands to AdvisoryExecutor is the one we pass.
        outcome = run_veto_worker(advisory, notifier=notifier)

        assert outcome.failed == 0, "advisory delivery is not a failure"
        # `instructed`, never `executed`. The breadcrumb this feeds is what the
        # watchdog reads, and "executed 1" for a move nobody made is the same
        # lie as reporting a recommendation as a write.
        assert outcome.instructed == 1
        assert outcome.executed == 0
        bodies = "\n".join(s.body for s in notifier.sent)
        assert "NoneType" not in bodies
        assert "could NOT submit" not in bodies
        assert INSTRUCTION in bodies

    def test_advisory_mode_never_records_the_row_as_executed(self, settings):
        """INSTRUCTED is not EXECUTED. `executed` means confirmed live on Yahoo,
        and the advisory path submits nothing."""
        advisory = settings.model_copy(update={"bot_dry_run": True})
        proposal = queue(advisory)
        run_veto_worker(advisory, notifier=FakeNotifier())

        assert row_of(advisory, proposal.row_id).status == ActionStatus.FAILED.value

    def test_exactly_one_message_reaches_james_in_advisory_mode(self, settings):
        """AdvisoryExecutor.execute IS the send. A second alert from the worker
        would be a duplicate, and two copies of the same instruction are how the
        two drift into disagreeing."""
        advisory = settings.model_copy(update={"bot_dry_run": True})
        queue(advisory)
        notifier = FakeNotifier()
        run_veto_worker(advisory, notifier=notifier)

        assert len(notifier.sent) == 1


class TestAProposalWithNoDeadlineIsNeverExecuted:
    """Rows written before the veto window existed.

    Between C1 and this branch `jobs/weekly.py` proposed with no `execute_at`
    and no `deadline`, so production has been accumulating rows that are
    permanently `pending` and permanently due. Executing one would be a Yahoo
    write announced in a message that never offered a veto window and for which
    no kill link was ever minted.
    """

    def test_it_is_not_claimed(self, settings):
        proposal = propose(
            an_action(),
            league_key=LEAGUE,
            settings=settings,
            execute_at=utcnow() - timedelta(days=2),
            deadline=None,
        )
        executor = StubExecutor(Outcome.EXECUTED)
        run_veto_worker(settings, notifier=FakeNotifier(), executor=executor)

        assert executor.calls == []
        assert row_of(settings, proposal.row_id).status == ActionStatus.PENDING.value

    def test_claim_due_refuses_it_directly(self, settings):
        propose(
            an_action(),
            league_key=LEAGUE,
            settings=settings,
            execute_at=utcnow() - timedelta(days=2),
            deadline=None,
        )
        assert claim_due(settings=settings) == []


class TestTheWorkerDoesNotCallEverythingALineup:
    """One worker drains one queue, and the queue now holds more than lineups.

    `claim_due` does not filter by kind and should not -- one worker taking
    every row in deadline order is the design. What must differ is which
    transport the row goes to and what the resulting message honestly claims.
    Before this, a waiver claim was handed to SessionWriteExecutor, refused at
    the wire, and reported to the user as "Could not set your lineup".

    These go through the REAL `build_executor`, with no stub, for the reason
    TestTheRealExecutorPathNotAStub gives.
    """

    def test_a_claim_is_not_described_as_a_lineup(self, settings):
        advisory = settings.model_copy(update={"bot_dry_run": True})
        queue(advisory, kind=ActionKind.WAIVER_CLAIM)
        notifier = FakeNotifier()

        outcome = run_veto_worker(advisory, notifier=notifier)

        assert outcome.instructed == 1
        blob = "\n".join(f"{s.title}\n{s.body}" for s in notifier.sent)
        assert "lineup" not in blob.lower()
        assert "claim" in blob.lower()

    def test_a_failed_claim_says_what_actually_failed(self, settings):
        notifier = FakeNotifier()
        queue(settings, kind=ActionKind.WAIVER_CLAIM)

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.BLOCKED, "writes disabled"),
        )

        titles = [s.title for s in notifier.sent]
        assert any("waiver claim" in t.lower() for t in titles)
        assert not any("lineup" in t.lower() for t in titles)

    def test_the_degraded_path_still_says_by_hand(self, settings):
        """The one thing this message has to convey is that nobody will make
        the move unless the user does."""
        notifier = FakeNotifier()
        queue(settings, kind=ActionKind.WAIVER_CLAIM)

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.BLOCKED, "writes disabled"),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "by hand" in bodies

    def test_an_executed_claim_is_reported_as_queued_never_as_live(self, settings):
        """AGENTS.md fixes this: `executed` for a WAIVER_CLAIM can only mean
        queued. Telling the user a claim is live on Yahoo would have them believing
        he owns a player Yahoo has not given him -- the worst failure this
        system can produce.
        """
        notifier = FakeNotifier()
        queue(settings, kind=ActionKind.WAIVER_CLAIM)

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.EXECUTED, "claim QUEUED"),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "QUEUED" in bodies
        assert "not yours yet" in bodies
        assert "live on Yahoo now" not in bodies

    def test_an_executed_lineup_still_says_live_and_confirmed(self, settings):
        """The other half of the same guard: making the claim wording correct
        must not make the lineup wording vague."""
        notifier = FakeNotifier()
        queue(settings)

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.EXECUTED, "confirmed by read-back"),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "live on Yahoo now" in bodies

    def test_a_lineup_and_a_claim_coexist_in_one_week(self, settings):
        """`uq_action_one_open_per_kind` is scoped by kind, so these are two
        open rows rather than one superseding the other."""
        queue(settings, lineup="a")
        queue(settings, lineup="b", kind=ActionKind.WAIVER_CLAIM)

        outcome = run_veto_worker(
            settings,
            notifier=FakeNotifier(),
            executor=StubExecutor(Outcome.EXECUTED, "done"),
        )

        assert outcome.executed == 2


class TestOneUnreadableRowCannotStopTheQueue:
    def test_an_unknown_kind_fails_its_own_row_and_no_others(self, settings):
        """`_row_to_action` does `ActionKind(row.kind)` INSIDE the FOR UPDATE
        transaction, so an unrecognized string used to roll back the whole
        claim -- taking every other row, of every kind and every week, with it
        until someone deleted the bad one by hand.
        """
        good = queue(settings, lineup="a")
        bad = queue(settings, lineup="b", kind=ActionKind.WAIVER_CLAIM)
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, bad.row_id)
            row.kind = "teleport_player"
            s.add(row)
            s.commit()

        outcome = run_veto_worker(
            settings,
            notifier=FakeNotifier(),
            executor=StubExecutor(Outcome.EXECUTED, "done"),
        )

        assert outcome.executed == 1, "the readable row was still executed"
        assert row_of(settings, good.row_id).status == ActionStatus.EXECUTED.value
        failed = row_of(settings, bad.row_id)
        assert failed.status == ActionStatus.FAILED.value
        assert "teleport_player" in failed.error


class TestAnUnreadableRowCannotWedgeAnySweep:
    """`ActionKind(row.kind)` raises on a string no version of this code knows.

    It was guarded in `claim_due` alone. The same call sat unguarded in
    `expire_overdue` and `reclaim_stranded` — and `_sweep` runs `expire_overdue`
    FIRST, so a single overdue row with a bad kind rolled back that transaction
    and took the whole worker pass with it, before it ever reached the claims.
    Every week, every kind, until somebody deleted the row by hand.
    """

    def _corrupt(self, settings, row_id):
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, row_id)
            row.kind = "teleport_player"
            s.add(row)
            s.commit()

    def test_an_overdue_row_with_a_bad_kind_does_not_stop_the_pass(self, settings):
        past = utcnow() - timedelta(hours=2)
        bad = propose(
            an_action("bad", week=9),
            league_key=LEAGUE,
            settings=settings,
            execute_at=past,
            deadline=past,
        )
        self._corrupt(settings, bad.row_id)
        good = queue(settings, lineup="good")

        outcome = run_veto_worker(
            settings,
            notifier=FakeNotifier(),
            executor=StubExecutor(Outcome.EXECUTED, "done"),
        )

        assert outcome.executed == 1, "the readable row never got executed"
        assert row_of(settings, good.row_id).status == ActionStatus.EXECUTED.value
        failed = row_of(settings, bad.row_id)
        assert failed.status == ActionStatus.FAILED.value
        assert "teleport_player" in failed.error

    def test_a_stranded_row_with_a_bad_kind_does_not_stop_the_pass(self, settings):
        """`reclaim_stranded` runs before both of the others."""
        bad = queue(settings, lineup="bad")
        with Session(get_engine(settings)) as s:
            row = s.get(ProposedAction, bad.row_id)
            row.status = ActionStatus.EXECUTING.value
            row.lease_expires_at = utcnow() - timedelta(hours=1)
            row.kind = "teleport_player"
            s.add(row)
            s.commit()
        # Same week is fine: the corrupted row no longer reads as set_lineup,
        # so it does not occupy the one-open-row-per-kind slot.
        good = queue(settings, lineup="good")

        outcome = run_veto_worker(
            settings,
            notifier=FakeNotifier(),
            executor=StubExecutor(Outcome.EXECUTED, "done"),
        )

        assert outcome.executed == 1
        assert row_of(settings, good.row_id).status == ActionStatus.EXECUTED.value
        assert row_of(settings, bad.row_id).status == ActionStatus.FAILED.value


class ModeReportingExecutor(StubExecutor):
    """A stub that reports what Yahoo DID, the way the real executor does.

    The two existing "queued never live" tests use a plain `StubExecutor`, which
    exposes no `last_observed_mode` — so they can only ever exercise the `kind`
    branch and could not detect a disagreement between the decision and the
    observation by construction. That is the gap this class closes.
    """

    def __init__(self, outcome, detail, *, observed):
        super().__init__(outcome, detail)
        self.last_observed_mode = observed


class TestTheAlertDescribesWhatHappenedNotWhatWasDecided:
    """The decision classifies free-agent-versus-waiver at the Tuesday scan; the
    write lands about twelve hours later, and a player's status flips in that
    window whenever another manager drops someone.

    `TransactionExecutor._confirm` deliberately reads back what Yahoo actually
    did. The worker used to throw that away and describe the move by
    `action.kind`, which produced AGENTS.md's stated worst failure verbatim.
    """

    def test_an_add_drop_that_yahoo_queued_is_not_called_live(self, settings):
        """The dangerous direction. The decision said free agent, Yahoo made it
        a pending claim, and the old message said the player was on the roster —
        so the user starts a player they do not have."""
        queue(settings, kind=ActionKind.ADD_DROP)
        notifier = FakeNotifier()

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=ModeReportingExecutor(
                Outcome.EXECUTED, "claim QUEUED", observed=MODE_QUEUED
            ),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "QUEUED" in bodies
        assert "not yours yet" in bodies
        assert "live on Yahoo now" not in bodies

    def test_a_claim_that_yahoo_applied_at_once_is_not_called_pending(self, settings):
        """The other direction, and not harmless: the drop already happened and
        the add is live, but the user is told not to expect the player — so they
        leave the player out of a lineup that already owns him."""
        queue(settings, kind=ActionKind.WAIVER_CLAIM)
        notifier = FakeNotifier()

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=ModeReportingExecutor(
                Outcome.EXECUTED, "applied immediately", observed=MODE_APPLIED
            ),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "live on Yahoo now" in bodies
        assert "not yours yet" not in bodies

    def test_the_kind_is_the_fallback_when_nothing_was_observed(self, settings):
        """`SessionWriteExecutor` and `AdvisoryExecutor` expose no observed mode,
        so the lineup path must keep working off `kind` alone."""
        queue(settings, kind=ActionKind.WAIVER_CLAIM)
        notifier = FakeNotifier()

        run_veto_worker(
            settings,
            notifier=notifier,
            executor=StubExecutor(Outcome.EXECUTED, "claim queued"),
        )

        bodies = "\n".join(s.body for s in notifier.sent)
        assert "not yours yet" in bodies

    def test_what_yahoo_did_is_written_to_the_row(self, settings):
        """It used to survive only in the Telegram message. `record_worker_result`
        cleared `error` on success and never stored the detail, so a claim Yahoo
        queued and an add Yahoo applied were indistinguishable afterwards."""
        proposal = queue(settings, kind=ActionKind.ADD_DROP)

        run_veto_worker(
            settings,
            notifier=FakeNotifier(),
            executor=ModeReportingExecutor(
                Outcome.EXECUTED, "claim QUEUED (key=...)", observed=MODE_QUEUED
            ),
        )

        row = row_of(settings, proposal.row_id)
        assert row.status == ActionStatus.EXECUTED.value
        assert MODE_QUEUED in row.response_body
        assert "claim QUEUED" in row.response_body


class _CapturingNotifier:
    def __init__(self):
        self.messages = []

    def send(self, title, body, *_args, **_kwargs):
        self.messages.append((title, body))


class FailingExecutor:
    """Fails the way `TransactionExecutor` does, having alerted on its own."""

    last_observed_mode = None
    last_request_body = ""
    last_after_state = None

    def __init__(self, detail, status):
        self.detail = detail
        self.last_response_status = status

    def execute(self, action):
        return ExecutionResult(action, Outcome.FAILED, self.detail)


def transaction_failure(kind=ActionKind.ADD_DROP):
    row = ClaimedAction(
        row_id=1,
        action=replace(an_action(kind=kind), payload={"add_id": "1", "drop_id": "2"}),
        league_key=LEAGUE,
        execute_at=utcnow(),
        deadline=None,
        attempts=1,
        instruction=INSTRUCTION,
    )
    return Settings(_env_file=None), row, _CapturingNotifier()


class TestATransactionFailureIsReportedOnce:
    @pytest.fixture(autouse=True)
    def no_database(self, monkeypatch):
        monkeypatch.setattr(
            "fantasy_bot.jobs.veto_worker.record_worker_result", lambda *a, **k: None
        )

    """The executor alerts on these itself. On 2026-10-28 the worker followed with
    a second message that said "make this move by hand" about a drop Yahoo had
    just refused, and it would say the same after "submitted but unverified"."""

    @pytest.mark.parametrize(
        "detail",
        [
            "nothing sent: POST returned HTTP 400",
            "no answer from Yahoo, delivery UNKNOWN: timeout",
            "submitted but unverified: read failed",
            "refused before sending: no session",
            "refused by a safety guard, nothing sent: protected",
        ],
    )
    def test_no_second_message_tells_james_to_do_it_by_hand(self, detail):
        settings, row, notifier = transaction_failure()
        executor = FailingExecutor(detail, status=None)
        _execute_one(settings, row, notifier=notifier, executor=executor)
        assert notifier.messages == []

    def test_a_lineup_failure_still_gets_its_message(self):
        settings, row, notifier = transaction_failure(kind=ActionKind.SET_LINEUP)
        executor = FailingExecutor("nothing sent: POST returned HTTP 400", status=None)
        _execute_one(settings, row, notifier=notifier, executor=executor)
        assert len(notifier.messages) == 1

    def test_a_refusal_looks_for_the_next_best_move(self, monkeypatch):
        settings, row, notifier = transaction_failure()
        scans = []
        monkeypatch.setattr(
            "fantasy_bot.jobs.waivers.run_waiver_scan",
            lambda _settings, *, week, free_agents_only: scans.append((week, free_agents_only)),
        )
        executor = FailingExecutor("nothing sent: HTTP 400", status=400)
        _execute_one(settings, row, notifier=notifier, executor=executor)
        assert scans == [(row.action.week, True)]

    def test_a_session_failure_says_nothing_about_the_move(self, monkeypatch):
        settings, row, notifier = transaction_failure()
        scans = []
        monkeypatch.setattr(
            "fantasy_bot.jobs.waivers.run_waiver_scan",
            lambda *a, **k: scans.append(1),
        )
        executor = FailingExecutor("nothing sent: HTTP 401", status=401)
        _execute_one(settings, row, notifier=notifier, executor=executor)
        assert scans == []

    def test_a_scan_that_raises_cannot_cost_the_pass(self, monkeypatch):
        settings, row, notifier = transaction_failure()

        def boom(*_a, **_k):
            raise RuntimeError("no")

        monkeypatch.setattr("fantasy_bot.jobs.waivers.run_waiver_scan", boom)
        executor = FailingExecutor("nothing sent: HTTP 400", status=400)
        result = _execute_one(settings, row, notifier=notifier, executor=executor)
        assert result is Outcome.FAILED
