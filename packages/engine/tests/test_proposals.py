"""The insert helper, which is the part of the veto spine that had never run.

`tests/test_db_models.py` proves the two partial unique indexes reject what they
should. This file proves the code in front of them never lets them fire in
normal operation, and does the right thing when they do anyway.

The three properties, in the order they matter:

  * the same decision proposed twice does not produce two rows (D3),
  * a different decision for the same week SUPERSEDES rather than colliding,
  * two runs racing produce one row, not two, and the loser's supersede goes
    back with its transaction.

Each test below is aimed at a specific wrong implementation, and was checked by
writing that implementation and watching it fail. `ON CONFLICT DO NOTHING` on
the idempotency columns passes the first property and fails the second, because
the one-open-per-kind index rejects it. Dropping the "have I already seen this
decision" pre-check fails the first. Superseding unconditionally passes both
counts and fails `test_it_does_not_supersede_the_row_it_matched`.

One thing here is deliberately NOT covered, rather than covered badly: removing
the explicit `session.flush()` between the supersede and the insert breaks
nothing, because SQLAlchemy already emits UPDATEs before INSERTs within a flush.
Making a test fail for it would mean reaching into the unit of work. The comment
at that line carries the reasoning instead.
"""

from __future__ import annotations

import threading
from datetime import timedelta

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ActionStatus, ProposedAction, utcnow
from fantasy_bot.execute import proposals
from fantasy_bot.execute.executor import (
    Action,
    ActionKind,
    ExecutionResult,
    Outcome,
)
from fantasy_bot.execute.proposals import propose, record_proposal, record_result

LEAGUE = "470.l.424242"


@pytest.fixture
def settings(tmp_path) -> Settings:
    # A file-backed SQLite database, not ":memory:": the concurrency test below
    # needs two real connections, and an in-memory engine hands the same one to
    # every session in the thread, which would make the race untestable.
    s = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'q.db'}")
    SQLModel.metadata.create_all(get_engine(s))
    return s


def action(lineup: str = "a", *, week: int = 2, kind: ActionKind = ActionKind.SET_LINEUP) -> Action:
    """An Action whose idempotency key is shaped the way `to_action` shapes it."""
    return Action(
        kind=kind,
        week=week,
        summary=f"Start lineup {lineup}.",
        payload={"slots": [{"index": 0, "slot": "QB", "player_id": lineup}]},
        idempotency_key=f"{LEAGUE}|{week}|{lineup}",
        rationale="because",
    )


def rows(settings: Settings) -> list[ProposedAction]:
    with Session(get_engine(settings)) as s:
        return list(s.exec(select(ProposedAction).order_by(ProposedAction.id)).all())


def instructed(a: Action) -> ExecutionResult:
    return ExecutionResult(a, Outcome.INSTRUCTED, "instruction delivered")


class TestTheSameDecisionTwice:
    def test_a_second_proposal_of_the_same_decision_writes_no_second_row(self, settings):
        """D3. A retry, a double-fire or a redeploy mid-job must not queue twice."""
        first = propose(action("a"), league_key=LEAGUE, settings=settings)
        second = propose(action("a"), league_key=LEAGUE, settings=settings)

        assert first.created is True
        assert second.created is False
        assert second.row_id == first.row_id
        assert len(rows(settings)) == 1

    def test_it_does_not_supersede_the_row_it_matched(self, settings):
        """The subtle way to get this wrong: supersede unconditionally, then
        insert an identical row. Row count stays sane per-run but the queue
        churns, the alert fires twice, and `superseded` stops meaning anything."""
        propose(action("a"), league_key=LEAGUE, settings=settings)
        second = propose(action("a"), league_key=LEAGUE, settings=settings)

        assert second.superseded_id is None
        (row,) = rows(settings)
        assert row.status == ActionStatus.PENDING

    def test_an_already_executed_decision_is_not_queued_again(self, settings):
        """`executed` is not re-proposable and the idempotency index covers it.

        The pre-check is what makes this a read rather than a failed INSERT
        followed by a recovery read — the outcome is the same either way, which
        is why this test alone does not pin the pre-check down. It pins the
        answer: a decision already carried out is never queued a second time.
        """
        first = propose(action("a"), league_key=LEAGUE, settings=settings)
        _set_status(settings, first.row_id, ActionStatus.EXECUTED)

        again = propose(action("a"), league_key=LEAGUE, settings=settings)
        assert again.created is False
        assert again.status == ActionStatus.EXECUTED
        assert len(rows(settings)) == 1

    def test_a_vetoed_decision_can_be_proposed_again(self, settings):
        """Veto Friday's lineup; the player clears; Sunday re-derives the same
        lineup. That must reach the queue rather than be swallowed as a
        duplicate — `vetoed` is re-proposable and the pre-check must respect
        that, not just look for "have I seen this hash"."""
        first = propose(action("a"), league_key=LEAGUE, settings=settings)
        _set_status(settings, first.row_id, ActionStatus.VETOED)

        again = propose(action("a"), league_key=LEAGUE, settings=settings)
        assert again.created is True
        assert again.row_id != first.row_id
        assert len(rows(settings)) == 2


class TestADifferentDecisionSupersedes:
    def test_a_new_decision_replaces_the_open_one_instead_of_colliding(self, settings):
        """The case `ON CONFLICT (…, decision_hash) DO NOTHING` gets wrong.

        Different hash, so the idempotency index does not apply — but the old row
        is still open, so uq_action_one_open_per_kind rejects the insert unless
        the old row is closed first, in the same transaction.
        """
        friday = propose(action("friday"), league_key=LEAGUE, settings=settings)
        sunday = propose(action("sunday"), league_key=LEAGUE, settings=settings)

        assert sunday.created is True
        assert sunday.superseded_id == friday.row_id

        old, new = rows(settings)
        assert old.status == ActionStatus.SUPERSEDED
        assert new.status == ActionStatus.PENDING
        assert new.decision_hash == "sunday"

    def test_only_one_proposal_is_ever_open_for_a_week(self, settings):
        """Friday's lineup and Sunday's must not both sit in the queue and both
        fire. Four runs, four different lineups, one open row."""
        for lineup in ("a", "b", "c", "d"):
            propose(action(lineup), league_key=LEAGUE, settings=settings)

        open_rows = [r for r in rows(settings) if r.is_open]
        assert len(open_rows) == 1
        assert open_rows[0].decision_hash == "d"
        assert len(rows(settings)) == 4

    def test_a_claimed_row_is_never_superseded(self, settings):
        """This reverses what this test asserted before a worker existed.

        The original rationale was that `executing` counts as open, so a claimed
        row blocks the slot and the supersede must reach it too. That was right
        when nothing ever set `executing` and the only risk was a wedged week.

        It is wrong now. `executing` means a worker is mid-PUT, so superseding it
        and inserting a replacement yields TWO Yahoo writes for one week: the
        in-flight call lands anyway and the new row fires on its own deadline. It
        also destroys the audit trail, because `record_worker_result` refuses to
        write its verdict onto a row something else has moved — so a write that
        really landed is recorded as never having run.

        The wedged-week worry is now handled by the thing that should handle it:
        `reclaim_stranded` retires a lease that expired, within minutes.
        """
        claimed = propose(action("friday"), league_key=LEAGUE, settings=settings)
        _set_status(settings, claimed.row_id, ActionStatus.EXECUTING)

        with pytest.raises(proposals.WriteInFlightError):
            propose(action("sunday"), league_key=LEAGUE, settings=settings)

        # The in-flight row is untouched and no second row was written.
        by_id = {r.id: r for r in rows(settings)}
        assert by_id[claimed.row_id].status == ActionStatus.EXECUTING
        assert len(rows(settings)) == 1

    def test_the_job_degrades_rather_than_dying_when_a_write_is_in_flight(self, settings):
        """`record_proposal` is the door every job uses, and it must not raise.

        A lineup recommendation that reaches the user is worth more than the row
        recording it, and that holds for this refusal too.
        """
        claimed = propose(action("friday"), league_key=LEAGUE, settings=settings)
        _set_status(settings, claimed.row_id, ActionStatus.EXECUTING)

        assert record_proposal(action("sunday"), league_key=LEAGUE, settings=settings) is None

    def test_another_kind_in_the_same_week_is_untouched(self, settings):
        """The constraint is on four columns; `kind` is one of them and is
        carried on the Action rather than inside the idempotency key."""
        waiver = propose(
            action("w", kind=ActionKind.WAIVER_CLAIM), league_key=LEAGUE, settings=settings
        )
        propose(action("friday"), league_key=LEAGUE, settings=settings)
        lineup = propose(action("sunday"), league_key=LEAGUE, settings=settings)

        assert lineup.superseded_id != waiver.row_id
        by_id = {r.id: r for r in rows(settings)}
        assert by_id[waiver.row_id].status == ActionStatus.PENDING

    def test_another_week_is_untouched(self, settings):
        week2 = propose(action("a", week=2), league_key=LEAGUE, settings=settings)
        week3 = propose(action("b", week=3), league_key=LEAGUE, settings=settings)

        assert week3.superseded_id is None
        by_id = {r.id: r for r in rows(settings)}
        assert by_id[week2.row_id].status == ActionStatus.PENDING


class TestLosingTheRace:
    def test_the_loser_adopts_the_winners_row_and_rolls_its_own_work_back(
        self, settings, monkeypatch
    ):
        """The half of concurrency that application code owns.

        The index decides who wins — `test_db_models.py` covers that. What has to
        be true here is what the loser does: it must report the winner's row
        rather than raise, and its own supersede must go back with the
        transaction. If supersede and insert were not one transaction, the
        winner's row would be left marked `superseded` by a run that then wrote
        nothing, and the week would have no open proposal at all.

        Simulated rather than threaded so it is exercised every run: the real
        work is done and then the commit is failed, which is precisely what a
        lost race looks like from inside.
        """
        winner = propose(action("friday"), league_key=LEAGUE, settings=settings)

        real = proposals._propose_in_session
        calls = {"n": 0}

        def loses_once(*args, **kwargs):
            calls["n"] += 1
            result = real(*args, **kwargs)
            if calls["n"] == 1:
                raise IntegrityError(
                    "INSERT INTO proposed_action",
                    {},
                    Exception("UNIQUE constraint failed: uq_action_one_open_per_kind"),
                )
            return result

        monkeypatch.setattr(proposals, "_propose_in_session", loses_once)

        loser = propose(action("sunday"), league_key=LEAGUE, settings=settings)

        assert calls["n"] == 1, "recovery must not re-run the insert blindly"
        assert loser.created is False
        assert loser.row_id == winner.row_id

        (row,) = rows(settings)
        assert row.decision_hash == "friday"
        # The supersede was staged before the failure and must not have survived.
        assert row.status == ActionStatus.PENDING

    def test_concurrent_runs_never_leave_two_open_proposals(self, settings):
        """Eight threads, eight different lineups, one open row at the end.

        Whatever order the database serializes them into — and whichever of them
        lose and adopt — the invariant the veto queue depends on is that a week
        never has two proposals waiting to fire. `record_proposal` is used rather
        than `propose` because a loser that meets SQLite's writer lock instead of
        the unique index degrades to "not persisted", and that must not break the
        invariant either.
        """
        results: list[proposals.Proposal | None] = []
        lock = threading.Lock()
        start = threading.Barrier(8)

        def run(lineup: str) -> None:
            start.wait()
            outcome = record_proposal(action(lineup), league_key=LEAGUE, settings=settings)
            with lock:
                results.append(outcome)

        threads = [
            threading.Thread(target=run, args=(f"lineup{i}",)) for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert len(results) == 8
        assert any(r is not None for r in results), "no run managed to persist anything"

        open_rows = [r for r in rows(settings) if r.is_open]
        assert len(open_rows) == 1, f"two runs both landed: {[r.decision_hash for r in open_rows]}"

        # And nothing was invented: every row written came from a real proposal.
        assert len(rows(settings)) <= 8


class TestADeadDatabaseDoesNotCostALineup:
    def test_record_proposal_reports_a_failure_instead_of_raising(self, settings, monkeypatch):
        """Reported as a value, the way api/app.py::_db_ok reports it. Failing
        the Friday job because Postgres is unreachable would trade an
        observability row for a missed lineup."""

        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(proposals, "session_scope", explode)

        assert record_proposal(action("a"), league_key=LEAGUE, settings=settings) is None

    def test_propose_itself_still_raises(self, settings, monkeypatch):
        """The swallowing belongs to the wrapper, not the helper. A worker that
        cannot reach the database must not read that as 'nothing to do'."""

        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(proposals, "session_scope", explode)

        with pytest.raises(RuntimeError, match="postgres is down"):
            propose(action("a"), league_key=LEAGUE, settings=settings)


class TestTheRowMatchesTheDecision:
    def test_the_four_constrained_columns_come_from_the_action_and_the_caller(self, settings):
        """`idempotency_key` is three fields and the constraint is four. `kind`
        is carried alongside the string, so both have to be read."""
        propose(action("abc123"), league_key=LEAGUE, settings=settings)

        (row,) = rows(settings)
        assert row.league_key == LEAGUE
        assert row.week == 2
        assert row.kind == "set_lineup"
        assert row.decision_hash == "abc123"

    def test_the_instruction_is_stored_with_the_row(self, settings):
        """The queue and the audit log are the same row; answering "what did the
        bot decide?" months later is the point of keeping any of it."""
        propose(action("a"), league_key=LEAGUE, settings=settings)

        (row,) = rows(settings)
        assert row.summary == "Start lineup a."
        assert row.rationale == "because"
        assert row.payload["slots"][0]["slot"] == "QB"

    def test_a_league_key_that_disagrees_with_the_action_is_refused(self, settings):
        """A silent mismatch would partition the queue in two: nothing would
        ever find the open row, so nothing would ever supersede it."""
        with pytest.raises(ValueError, match="league_key mismatch"):
            propose(action("a"), league_key="470.l.000000", settings=settings)

        assert rows(settings) == []

    def test_a_window_past_its_deadline_is_shortened_not_rejected(self, settings):
        """ck_action_execute_before_deadline would reject this outright, leaving
        no proposal at all. A shorter veto window is never the dangerous
        direction; one that runs past kickoff is."""
        now = utcnow()
        propose(
            action("a"),
            league_key=LEAGUE,
            settings=settings,
            execute_at=now + timedelta(hours=2),
            deadline=now,
        )

        (row,) = rows(settings)
        assert row.execute_at is not None


class TestRecordingWhatTheExecutorDid:
    def test_a_delivered_instruction_leaves_the_row_pending(self, settings):
        """Advisory mode instructs a human; nothing was written to Yahoo. Marking
        the row `executed` here is the exact lie this project treats as its worst
        possible failure."""
        proposal = propose(action("a"), league_key=LEAGUE, settings=settings)
        record_result(proposal, instructed(action("a")), settings=settings)

        (row,) = rows(settings)
        assert row.status == ActionStatus.PENDING
        assert row.attempts == 1

    def test_an_undelivered_instruction_marks_the_row_failed(self, settings):
        """`failed` is re-proposable, so the next run reaching the same lineup
        gets a fresh attempt at an alert rather than colliding with a `pending`
        row whose message never arrived."""
        proposal = propose(action("a"), league_key=LEAGUE, settings=settings)
        result = ExecutionResult(action("a"), Outcome.FAILED, "notify failed: telegram down")
        record_result(proposal, result, settings=settings)

        (row,) = rows(settings)
        assert row.status == ActionStatus.FAILED
        assert "telegram down" in row.error

        # And it really is re-proposable: the identical decision queues again.
        again = propose(action("a"), league_key=LEAGUE, settings=settings)
        assert again.created is True

    def test_recording_is_a_no_op_when_nothing_was_persisted(self, settings):
        """The degraded path. `proposal is None` must not raise here, or a dead
        database would take the job down one line later than it used to."""
        record_result(None, instructed(action("a")), settings=settings)

    def test_a_database_failure_while_recording_does_not_raise(self, settings, monkeypatch):
        proposal = propose(action("a"), league_key=LEAGUE, settings=settings)

        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(proposals, "session_scope", explode)
        record_result(proposal, instructed(action("a")), settings=settings)


def _set_status(settings: Settings, row_id: int | None, status: ActionStatus) -> None:
    with Session(get_engine(settings)) as s:
        row = s.get(ProposedAction, row_id)
        assert row is not None
        row.status = status.value
        s.add(row)
        s.commit()


def _failed(a: Action) -> ExecutionResult:
    return ExecutionResult(a, Outcome.FAILED, "telegram returned 429")


class TestTheLeagueCrossCheckCannotDisableItself:
    """`propose` guards on `if action.league_key and ...`, so a league_key that
    returned "" for a malformed key did not fail the cross-check -- it skipped
    it, turning the one thing that stops the queue silently splitting in two
    into a no-op."""

    def test_a_malformed_key_raises_rather_than_returning_empty(self):
        bad = Action(
            kind=ActionKind.SET_LINEUP, week=2, summary="", payload={},
            idempotency_key="not-a-key",
        )
        with pytest.raises(ValueError, match="refusing to guess"):
            _ = bad.league_key

    def test_a_mismatched_league_is_still_refused(self, settings):
        a = action()
        with pytest.raises(ValueError, match="league_key mismatch"):
            propose(a, league_key="470.l.999999", settings=settings)


class TestATerminalRowIsNotDowngraded:
    """`propose` can hand back a row it did NOT create -- `_covered_row` matches
    `executed`, and `_winner_for` returns another process's row.

    Mutating those unconditionally is the D3 violation this module exists to
    prevent: `executed` means "confirmed live on Yahoo by read-back", `failed`
    is re-proposable by design, so one dropped alert turned a completed decision
    into a second Yahoo write for a move already made.
    """

    def test_an_executed_decision_stays_executed(self, settings):
        a = action()
        first = propose(a, league_key="470.l.424242", settings=settings)
        _set_status(settings, first.row_id, ActionStatus.EXECUTED)

        again = propose(a, league_key="470.l.424242", settings=settings)
        assert again.created is False
        assert again.row_id == first.row_id

        record_result(again, _failed(a), settings=settings)

        after = rows(settings)
        assert len(after) == 1
        assert after[0].status == ActionStatus.EXECUTED.value

    def test_an_adopted_row_keeps_its_attempt_count(self, settings):
        """`attempts` is what lease reclamation and retry budgets will read."""
        a = action()
        first = propose(a, league_key="470.l.424242", settings=settings)
        _set_status(settings, first.row_id, ActionStatus.EXECUTED)
        again = propose(a, league_key="470.l.424242", settings=settings)

        record_result(again, _failed(a), settings=settings)
        record_result(again, _failed(a), settings=settings)

        assert rows(settings)[0].attempts == 0

    def test_a_row_we_created_is_still_marked_failed(self, settings):
        """The guard must not make the honest case unreachable."""
        a = action()
        mine = propose(a, league_key="470.l.424242", settings=settings)
        record_result(mine, _failed(a), settings=settings)

        after = rows(settings)
        assert after[0].status == ActionStatus.FAILED.value
        assert after[0].attempts == 1


class TestAnUnrelatedIntegrityErrorIsNotLaundered:
    """The `except IntegrityError` cannot tell a lost race from a genuine
    constraint bug, and `_open_row` returns ANY open row for the partition
    regardless of hash -- so a CHECK violation returned a different decision's
    row and `propose` reported success pointing at it."""

    def test_a_non_race_error_is_not_reported_as_a_win(self, settings, monkeypatch):
        propose(action("friday"), league_key="470.l.424242", settings=settings)

        def boom(*args, **kwargs):
            raise IntegrityError("CHECK constraint failed: ck_action_kind", {}, Exception())

        monkeypatch.setattr(proposals, "_propose_in_session", boom)
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            propose(action("sunday"), league_key="470.l.424242", settings=settings)

    def test_a_real_race_still_adopts_the_winner(self, settings, monkeypatch):
        """Strictness must not break the path it guards."""
        first = propose(action("friday"), league_key="470.l.424242", settings=settings)
        calls = {"n": 0}
        real = proposals._propose_in_session

        def once(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise IntegrityError(
                    "UNIQUE constraint failed: uq_action_one_open_per_kind", {}, Exception()
                )
            return real(*args, **kwargs)

        monkeypatch.setattr(proposals, "_propose_in_session", once)
        adopted = propose(action("sunday"), league_key="470.l.424242", settings=settings)
        assert adopted.created is False
        assert adopted.row_id == first.row_id

    def test_exhaustion_degrades_to_none_rather_than_raising(self, settings, monkeypatch):
        """record_proposal must not take the lineup job down with it. This path
        had no test at all."""

        def boom(*args, **kwargs):
            raise IntegrityError("CHECK constraint failed: ck_whatever", {}, Exception())

        monkeypatch.setattr(proposals, "_propose_in_session", boom)
        assert (
            record_proposal(action("x"), league_key="470.l.424242", settings=settings)
            is None
        )
