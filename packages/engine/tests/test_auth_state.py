"""The OAuth state signature in `api/auth_routes.py`.

Same HMAC scheme as the veto token. With `VETO_TOKEN_SECRET` unset it used to
verify against an empty key, so anyone who knew the scheme could forge a state
that passed. It must refuse instead.
"""

from __future__ import annotations

import hashlib
import hmac
import time

import pytest

from fantasy_bot.api import auth_routes
from fantasy_bot.config import Settings


def use(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    monkeypatch.setattr(auth_routes, "get_settings", lambda: settings)


def forged_with_empty_key() -> str:
    nonce = f"{int(time.time())}.anything"
    mac = hmac.new(b"", nonce.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{nonce}.{mac}"


def test_a_signed_state_verifies(monkeypatch):
    use(monkeypatch, Settings(_env_file=None, veto_token_secret="a-real-secret"))
    assert auth_routes._verify_state(auth_routes._sign_state())


def test_an_unset_secret_refuses_a_state_forged_with_an_empty_key(monkeypatch):
    use(monkeypatch, Settings(_env_file=None, veto_token_secret=""))
    assert not auth_routes._verify_state(forged_with_empty_key())


def test_a_state_signed_with_another_secret_is_refused(monkeypatch):
    use(monkeypatch, Settings(_env_file=None, veto_token_secret="attacker"))
    state = auth_routes._sign_state()
    use(monkeypatch, Settings(_env_file=None, veto_token_secret="a-real-secret"))
    assert not auth_routes._verify_state(state)
