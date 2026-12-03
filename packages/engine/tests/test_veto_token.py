"""The kill link's signature.

This is the only authentication on `/veto/{token}` — the link is tapped from
Telegram on a phone and cannot carry an `X-API-Key` header — so a weakness here
is a stranger able to cancel the user's lineup, or a stale link able to cancel the
decision that replaced the one it names.

`api/auth_routes.py` has the same HMAC scheme and no tests at all. That is the
gap this file closes for the copy that guards a write.
"""

from __future__ import annotations

import time

import pytest

from fantasy_bot.config import Settings
from fantasy_bot.execute.veto_token import (
    VetoSecretMissingError,
    sign_veto_token,
    verify_veto_token,
)

HASH = "abc123def456"


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, veto_token_secret="a-real-secret")


def a_token(settings: Settings, *, row_id: int = 7, hash_: str = HASH, ttl: int = 3600) -> str:
    return sign_veto_token(
        row_id=row_id,
        decision_hash=hash_,
        expires_at=int(time.time()) + ttl,
        settings=settings,
    )


class TestARoundTrip:
    def test_a_signed_token_verifies_to_what_was_signed(self, settings):
        claim = verify_veto_token(a_token(settings), settings=settings)
        assert claim is not None
        assert claim.row_id == 7
        assert claim.decision_hash == HASH


class TestATamperedTokenIsRefused:
    """Each of these is a real attack on the URL, not a shape test."""

    def test_a_different_row_id_does_not_verify(self, settings):
        token = a_token(settings, row_id=7)
        forged = token.replace("7.", "8.", 1)
        assert verify_veto_token(forged, settings=settings) is None

    def test_a_truncated_mac_does_not_verify(self, settings):
        token = a_token(settings)
        assert verify_veto_token(token[:-1], settings=settings) is None

    def test_a_token_signed_with_another_secret_does_not_verify(self, settings):
        other = Settings(_env_file=None, veto_token_secret="a-different-secret")
        assert verify_veto_token(a_token(other), settings=settings) is None

    def test_a_pushed_out_expiry_does_not_verify(self, settings):
        """The expiry is inside the signed payload, so moving it breaks the MAC."""
        token = a_token(settings, ttl=60)
        row_id, hash_, expires, mac = token.split(".")
        forged = f"{row_id}.{hash_}.{int(expires) + 10_000}.{mac}"
        assert verify_veto_token(forged, settings=settings) is None

    def test_a_token_with_the_wrong_number_of_parts_does_not_verify(self, settings):
        assert verify_veto_token("nonsense", settings=settings) is None
        assert verify_veto_token("a.b.c", settings=settings) is None


class TestExpiry:
    def test_an_expired_token_does_not_verify_even_though_it_is_genuine(self, settings):
        token = sign_veto_token(
            row_id=7, decision_hash=HASH, expires_at=int(time.time()) - 1, settings=settings
        )
        assert verify_veto_token(token, settings=settings) is None


class TestTheTokenIsBoundToOneDecision:
    def test_the_hash_travels_in_the_token_so_a_stale_link_is_detectable(self, settings):
        """A Friday link must not be able to cancel Sunday's replacement.

        The binding is enforced in `proposals.veto`, which compares this hash
        against the row's. What is asserted here is the half that makes that
        possible: the hash is carried, and it is covered by the signature.
        """
        claim = verify_veto_token(a_token(settings, hash_="friday"), settings=settings)
        assert claim is not None and claim.decision_hash == "friday"

        token = a_token(settings, hash_="friday")
        forged = token.replace("friday", "sunday", 1)
        assert verify_veto_token(forged, settings=settings) is None


class TestAnUnsetSecretRefusesRatherThanSigningWithAnEmptyKey:
    """The failure `auth_routes._verify_state` still has.

    HMAC with an empty key does not raise; it produces a perfectly valid
    signature that anyone who knows the scheme can reproduce. So an unset secret
    would silently turn the kill link into a URL anyone could forge — and
    nothing would look wrong.
    """

    def test_signing_refuses(self):
        blank = Settings(_env_file=None, veto_token_secret="")
        with pytest.raises(VetoSecretMissingError):
            sign_veto_token(row_id=1, decision_hash=HASH, expires_at=9999999999, settings=blank)

    def test_verifying_refuses(self, settings):
        blank = Settings(_env_file=None, veto_token_secret="")
        with pytest.raises(VetoSecretMissingError):
            verify_veto_token(a_token(settings), settings=blank)


class TestTheSignerRefusesInputItCannotEncodeUnambiguously:
    def test_a_hash_containing_a_dot_is_refused(self, settings):
        """The payload is dot-delimited, so a dot in the hash shifts every field.

        Without this, `sign(row_id=1, hash="a.b")` and a token claiming row 1,
        hash "a", expiry "b" would be the same four parts — one token verifying
        as a different claim.
        """
        with pytest.raises(ValueError, match="must not contain"):
            sign_veto_token(
                row_id=1, decision_hash="a.b", expires_at=9999999999, settings=settings
            )

    def test_a_missing_row_is_refused(self, settings):
        with pytest.raises(ValueError):
            sign_veto_token(row_id=0, decision_hash=HASH, expires_at=1, settings=settings)
