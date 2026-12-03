"""The constraints are the guarantee, so the constraints get tested.

D3 promises that a retry, a double-fire, or a redeploy mid-job cannot produce a
second claim. Application code cannot promise that — two overlapping Railway
deploys can interleave a check-then-write. Only the database can, and only if
the index is actually there.

A note on how these assert, because the obvious version of this file was
worthless. Two partial unique indexes cover overlapping columns, so inserting
two identical PENDING rows violates BOTH — and a bare `pytest.raises(
IntegrityError)` passes even with the idempotency index deleted outright,
satisfied by the other one. Verified: removing it entirely left the suite green.
So every test below pins WHICH constraint fired, via the column list SQLite
names in the message (`decision_hash` appears only in the idempotency index).
"""

from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, SQLModel, create_engine, select

from fantasy_bot.db.models import ActionStatus, ProposedAction, RunBreadcrumb


@pytest.fixture
def engine():
    engine = create_engine("sqlite://")
    SQLModel.metadata.create_all(engine)
    return engine


@pytest.fixture
def session(engine):
    with Session(engine) as s:
        yield s


def an_action(**overrides) -> ProposedAction:
    defaults = dict(
        league_key="470.l.424242",
        week=2,
        kind="set_lineup",
        decision_hash="abc123",
        payload={"slots": []},
    )
    return ProposedAction(**{**defaults, **overrides})


def insert(engine, action: ProposedAction) -> None:
    with Session(engine) as s:
        s.add(action)
        s.commit()


def expect_violation(engine, action: ProposedAction) -> str:
    with Session(engine) as s, pytest.raises(IntegrityError) as exc:
        s.add(action)
        s.commit()
    return str(exc.value.orig)


class TestIdempotency:
    def test_an_executed_decision_cannot_be_submitted_again(self, engine):
        """D3, isolated from the one-open-per-kind index.

        The prior row is EXECUTED, so it is not open — only the idempotency index
        can reject this. Asserting on `decision_hash` in the message is what makes
        that distinction, and what makes the test capable of failing.
        """
        insert(engine, an_action(status=ActionStatus.EXECUTED))
        assert "decision_hash" in expect_violation(engine, an_action())

    def test_a_failed_write_can_be_reconsidered(self, engine):
        """AGENTS.md: leave the row failed, "let the next scheduled run
        reconsider from current state."

        An unconditional UNIQUE made that impossible — the next run reached the
        same lineup and the insert raised. A write that did not happen must be
        re-proposable.
        """
        insert(engine, an_action(status=ActionStatus.FAILED))
        insert(engine, an_action())
        with Session(engine) as s:
            assert len(s.exec(select(ProposedAction)).all()) == 2

    def test_a_vetoed_decision_can_be_proposed_again_later(self, engine):
        """Veto Friday's lineup because a player is questionable; he clears on
        Sunday; the sweep re-derives the identical lineup. That must reach the
        queue, not collide and vanish."""
        insert(engine, an_action(status=ActionStatus.VETOED))
        insert(engine, an_action())
        with Session(engine) as s:
            assert len(s.exec(select(ProposedAction)).all()) == 2

    def test_a_different_decision_is_always_allowed(self, engine):
        insert(engine, an_action(decision_hash="first", status=ActionStatus.EXECUTED))
        insert(engine, an_action(decision_hash="second"))
        with Session(engine) as s:
            assert len(s.exec(select(ProposedAction)).all()) == 2


class TestOnlyOneOpenProposal:
    def test_two_open_proposals_for_the_same_kind_and_week_collide(self, engine):
        """Friday's lineup and Sunday's must not both sit in the queue and both fire.

        Different hashes, so the idempotency index does not apply — the message
        must NOT mention decision_hash, proving it was this index that fired.
        """
        insert(engine, an_action(decision_hash="friday"))
        message = expect_violation(engine, an_action(decision_hash="sunday"))
        assert "kind" in message
        assert "decision_hash" not in message

    def test_a_superseded_proposal_frees_the_slot(self, engine):
        insert(engine, an_action(decision_hash="friday"))
        with Session(engine) as s:
            row = s.exec(select(ProposedAction)).one()
            row.status = ActionStatus.SUPERSEDED
            s.add(row)
            s.commit()
        insert(engine, an_action(decision_hash="sunday"))
        with Session(engine) as s:
            assert len(s.exec(select(ProposedAction)).all()) == 2

    def test_different_kinds_in_the_same_week_coexist(self, engine):
        insert(engine, an_action(kind="set_lineup", decision_hash="a"))
        insert(engine, an_action(kind="waiver_claim", decision_hash="b"))
        with Session(engine) as s:
            assert len(s.exec(select(ProposedAction)).all()) == 2


class TestStatusVocabulary:
    def test_a_misspelled_status_is_rejected(self, engine):
        """Both partial indexes match on string literals.

        A row written as "Pending" would fall silently OUT of the uniqueness
        guarantee rather than error — the invariant would be gone with nothing to
        show for it. The check constraint turns that into a write failure.
        """
        assert "ck_action_status_vocabulary" in expect_violation(
            engine, an_action(status="Pending")
        )

    def test_every_enum_member_is_accepted(self, engine):
        """The constraint is generated from ActionStatus; this pins them together.

        A distinct week per status, because PENDING and EXECUTING are both open
        and would otherwise collide on uq_action_one_open_per_kind — which would
        make this test fail for a reason that has nothing to do with vocabulary.
        """
        for i, status in enumerate(ActionStatus):
            insert(engine, an_action(week=i + 1, decision_hash=f"h{i}", status=status))


class TestDeadlineClamp:
    def test_execute_at_cannot_be_later_than_the_deadline(self, engine):
        """A veto window extending past kickoff is worse than no window at all."""
        from datetime import UTC, datetime, timedelta

        now = datetime.now(UTC)
        assert "ck_action_execute_before_deadline" in expect_violation(
            engine, an_action(execute_at=now + timedelta(hours=2), deadline=now)
        )


class TestAuditTrail:
    def test_it_carries_what_was_sent_and_what_came_back(self, session):
        """Answering 'what did the bot do to my team?' is the point of the row."""
        session.add(
            an_action(
                status=ActionStatus.EXECUTED,
                request_body="<fantasy_content/>",
                response_body='{"confirmation":{"status":"success"}}',
                response_status=200,
                before_state={"qb1": "BN"},
                after_state={"qb1": "QB"},
            )
        )
        session.commit()
        row = session.exec(select(ProposedAction)).one()
        assert row.before_state != row.after_state
        assert row.response_status == 200
        assert not row.is_open


class TestBreadcrumb:
    def test_it_records_the_shape_the_watchdog_reads(self, session):
        """Field names are dictated by .github/workflows/watchdog.yml."""
        session.add(
            RunBreadcrumb(
                job="friday-lineup",
                status="success",
                last_stage="notify",
                stages=["session", "fetch", "decide", "notify"],
                errors=[],
            )
        )
        session.commit()
        row = session.exec(select(RunBreadcrumb)).one()
        assert row.status == "success"
        assert row.last_stage == "notify"
        assert row.stages[-1] == "notify"
        assert row.errors == []
