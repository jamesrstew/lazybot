"""`/veto/{token}` — the only unauthenticated route that can change a decision.

Two properties carry everything here:

  * a GET never mutates. Telegram is sent `disable_web_page_preview: True`, but
    "no preview should fetch it" is a configuration, not a safety property, and
    a mutating GET is one crawler or one forwarded message away from cancelling
    a lineup nobody meant to cancel.
  * the page says what actually happened. A kill link that answers blandly while
    the move goes out anyway is the failure AGENTS.md puts above all others, so
    "cancelled" and "too late" must never look alike.
"""

from __future__ import annotations

import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel

from fantasy_bot.api.app import create_app
from fantasy_bot.config import get_settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ActionStatus, ProposedAction, utcnow
from fantasy_bot.execute.executor import Action, ActionKind
from fantasy_bot.execute.proposals import propose
from fantasy_bot.execute.veto_token import sign_veto_token

LEAGUE = "470.l.424242"
SECRET = "a-real-secret"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'veto.db'}")
    monkeypatch.setenv("VETO_TOKEN_SECRET", SECRET)
    monkeypatch.setenv("BOT_ENABLED", "false")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    get_settings.cache_clear()
    SQLModel.metadata.create_all(get_engine(get_settings()))
    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()


def queued(lineup: str = "a", *, week: int = 2) -> int:
    settings = get_settings()
    proposal = propose(
        Action(
            kind=ActionKind.SET_LINEUP,
            week=week,
            summary=f"Start lineup {lineup}.",
            payload={"slots": []},
            idempotency_key=f"{LEAGUE}|{week}|{lineup}",
            rationale="because",
        ),
        league_key=LEAGUE,
        settings=settings,
        execute_at=utcnow() + timedelta(hours=1),
        deadline=utcnow() + timedelta(days=1),
    )
    return proposal.row_id


def token_for(row_id: int, decision_hash: str = "a") -> str:
    return sign_veto_token(
        row_id=row_id,
        decision_hash=decision_hash,
        expires_at=int(time.time()) + 3600,
        settings=get_settings(),
    )


def status_of(row_id: int) -> str:
    with Session(get_engine(get_settings())) as s:
        return s.get(ProposedAction, row_id).status


class TestAGetNeverMutates:
    def test_opening_the_link_leaves_the_row_pending(self, client):
        row_id = queued()
        response = client.get(f"/veto/{token_for(row_id)}")

        assert response.status_code == 200
        assert status_of(row_id) == ActionStatus.PENDING.value

    def test_the_confirm_page_offers_a_post(self, client):
        row_id = queued()
        body = client.get(f"/veto/{token_for(row_id)}").text
        assert 'method="post"' in body


class TestThePostCancels:
    def test_a_pending_proposal_becomes_vetoed(self, client):
        row_id = queued()
        response = client.post(f"/veto/{token_for(row_id)}")

        assert response.status_code == 200
        assert "Cancelled" in response.text
        assert status_of(row_id) == ActionStatus.VETOED.value

    def test_posting_twice_is_idempotent(self, client):
        row_id = queued()
        token = token_for(row_id)
        client.post(f"/veto/{token}")
        second = client.post(f"/veto/{token}")

        assert second.status_code == 200
        assert "Already cancelled" in second.text
        assert status_of(row_id) == ActionStatus.VETOED.value


class TestItRefusesWhatItCannotCancel:
    def test_a_garbage_token_is_a_400_that_says_nothing_was_cancelled(self, client):
        response = client.post("/veto/not-a-real-token")
        assert response.status_code == 400
        assert "Nothing has been cancelled" in response.text

    def test_a_token_for_another_secret_is_refused(self, client, monkeypatch):
        row_id = queued()
        token = token_for(row_id)
        # Re-sign under a different key, the way a forgery would be built.
        monkeypatch.setenv("VETO_TOKEN_SECRET", "someone-elses-secret")
        get_settings.cache_clear()
        forged = token_for(row_id)
        monkeypatch.setenv("VETO_TOKEN_SECRET", SECRET)
        get_settings.cache_clear()

        assert client.post(f"/veto/{forged}").status_code == 400
        assert status_of(row_id) == ActionStatus.PENDING.value
        # The genuine one still works, so the refusal was the signature and not
        # something incidental about the row.
        assert client.post(f"/veto/{token}").status_code == 200

    def test_an_executed_row_says_it_is_already_live(self, client):
        row_id = queued()
        with Session(get_engine(get_settings())) as s:
            row = s.get(ProposedAction, row_id)
            row.status = ActionStatus.EXECUTED.value
            s.add(row)
            s.commit()

        response = client.post(f"/veto/{token_for(row_id)}")
        assert "Not cancelled" in response.text
        assert "already live" in response.text
        assert status_of(row_id) == ActionStatus.EXECUTED.value


class TestAnUnsetSecretIsOurFaultNotTheirs:
    def test_it_answers_503_and_not_400(self, client, monkeypatch):
        """A 400 would tell the user their link is bad when the truth is the kill
        switch is not wired. He would stop trying instead of going to Yahoo."""
        row_id = queued()
        token = token_for(row_id)
        monkeypatch.setenv("VETO_TOKEN_SECRET", "")
        get_settings.cache_clear()

        response = client.post(f"/veto/{token}")
        assert response.status_code == 503
        assert "not configured" in response.text
        assert status_of(row_id) == ActionStatus.PENDING.value


class TestItIsReachableWithoutTheApiKey:
    def test_no_api_key_is_required(self, client):
        """Deliberate, and the reason is worth keeping written down: the link is
        tapped from Telegram on a phone, and a browser following a URL cannot
        set a header. The HMAC is the authentication."""
        row_id = queued()
        assert client.get(f"/veto/{token_for(row_id)}").status_code == 200
