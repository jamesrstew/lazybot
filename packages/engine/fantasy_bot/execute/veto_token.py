"""Signed kill links for the veto window.

D4 gives the user a window to stop a decision before it executes. The link arrives
in Telegram and is tapped on a phone, so it cannot carry an `X-API-Key` header —
the signature in the URL is the whole of the authentication. That makes this
module the security boundary for the one endpoint that can cancel a write.

The scheme is the one already in `api/auth_routes.py`: an HMAC-SHA256 over a
payload, truncated to 32 hex characters, compared with `hmac.compare_digest`,
with the expiry carried inside the signed payload rather than alongside it. Two
things are deliberately different here.

**The token is bound to the row AND to its decision hash.** A veto link names
one decision, not one week. The Sunday sweep supersedes Friday's proposal all
the time, and a Friday link that could kill Sunday's replacement would be a
worse failure than no link: The user would believe they had canceled the thing they
were looking at.

**An unset secret refuses instead of signing.** HMAC with an empty key does not
fail — it just makes every signature forgeable by anyone who knows the scheme.
Both halves refuse here, as `_verify_state` in auth_routes does.
"""

from __future__ import annotations

import hmac
import time
from dataclasses import dataclass
from hashlib import sha256

import structlog

from fantasy_bot.config import Settings, get_settings

log = structlog.get_logger(__name__)

# 128 bits of tag. Matches auth_routes so the two cannot drift apart visually
# and invite someone to "fix" one of them.
_MAC_CHARS = 32


class VetoSecretMissingError(RuntimeError):
    """`VETO_TOKEN_SECRET` is unset, so nothing can be signed or trusted."""


@dataclass(frozen=True, slots=True)
class VetoClaim:
    """What a valid token asserts."""

    row_id: int
    decision_hash: str
    expires_at: int


def _secret(settings: Settings | None) -> bytes:
    settings = settings or get_settings()
    raw = settings.veto_token_secret.get_secret_value()
    if not raw:
        raise VetoSecretMissingError(
            "VETO_TOKEN_SECRET is not configured; refusing to sign or verify a veto "
            "token. An empty key does not fail, it makes every signature forgeable."
        )
    return raw.encode()


def _mac(payload: str, settings: Settings | None) -> str:
    return hmac.new(_secret(settings), payload.encode(), sha256).hexdigest()[:_MAC_CHARS]


def sign_veto_token(
    *,
    row_id: int,
    decision_hash: str,
    expires_at: int,
    settings: Settings | None = None,
) -> str:
    """A token authorizing the veto of exactly this row, until `expires_at`.

    `expires_at` is a unix timestamp and should outlive the row's `deadline` —
    a link that expires while the window is still open is a kill switch that
    does not work, which is worse than an obviously absent one.
    """
    if row_id <= 0:
        raise ValueError("row_id must be a real row; a veto link needs something to cancel")
    if not decision_hash:
        raise ValueError("decision_hash is required; it is what binds the link to one decision")
    if "." in decision_hash:
        # The payload is dot-delimited, so a hash containing a dot would shift
        # every field right and let one token verify as a different claim.
        raise ValueError("decision_hash must not contain '.'")

    payload = f"{row_id}.{decision_hash}.{expires_at}"
    return f"{payload}.{_mac(payload, settings)}"


def verify_veto_token(token: str, *, settings: Settings | None = None) -> VetoClaim | None:
    """The claim this token carries, or None if it is not one we issued.

    Returns None rather than raising for every bad-token case, because the
    caller is an HTTP route and all of them are the same 400 to a stranger. A
    missing secret is the exception: that is our misconfiguration, not their bad
    link, and it raises so the route can answer 503 instead of pretending the
    token was forged.
    """
    # `hmac.compare_digest` raises TypeError on a non-ASCII str rather than
    # returning False, and this is reached straight from a public URL path. The
    # function is contracted to answer None for every bad token, so a token that
    # made it raise turned a forged link into an unhandled 500.
    if not token.isascii():
        return None

    parts = token.split(".")
    if len(parts) != 4:
        return None
    row_id_raw, decision_hash, expires_raw, mac = parts

    payload = f"{row_id_raw}.{decision_hash}.{expires_raw}"
    if not hmac.compare_digest(mac, _mac(payload, settings)):
        return None

    # Parsed only after the signature checks out, so a forged token cannot
    # choose which parse error it provokes.
    try:
        row_id = int(row_id_raw)
        expires_at = int(expires_raw)
    except ValueError:
        return None

    if time.time() > expires_at:
        log.info("veto_token.expired", row_id=row_id, expires_at=expires_at)
        return None

    return VetoClaim(row_id=row_id, decision_hash=decision_hash, expires_at=expires_at)


# How long a kill link stays valid. Comfortably longer than any veto window and
# longer than the gap to the next deadline, because a link that expires while
# the window is still open is a kill switch that does not work — and the user
# discovers that at the moment he needs it.
TOKEN_TTL_SECONDS = 10 * 24 * 3600


def kill_link(
    settings: Settings, row_id: int | None, decision_hash: str, *, by_hand: str
) -> str:
    """The line that makes a veto window real, or an honest line saying it is not.

    Shared by every job that proposes, so the two cannot drift into offering
    different guarantees. `by_hand` is what to tell the user to do instead when
    there is no link — it differs by move, and a lineup instruction attached to
    a waiver claim is the kind of small wrongness that teaches a reader to skip
    the line that matters.

    Never raises. This sits between a decision and the only message carrying it:
    a link that cannot be minted is a degraded alert, while a link that RAISES
    would cost the user the recommendation entirely.
    """
    if row_id is None:
        return (
            "NO KILL LINK: the proposal could not be recorded, so there is nothing "
            f"to cancel and nothing queued. {by_hand}"
        )
    try:
        token = sign_veto_token(
            row_id=row_id,
            decision_hash=decision_hash,
            expires_at=int(time.time()) + TOKEN_TTL_SECONDS,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 - see docstring
        # VetoSecretMissingError and ValueError are the expected cases; the
        # breadth is deliberate, because nothing gets to escape here.
        log.error(
            "veto_token.kill_link_unavailable", error=f"{type(exc).__name__}: {exc}"
        )
        return (
            "NO KILL LINK: veto is not configured on the engine, so this cannot be "
            "cancelled from your phone. Stop it in the Yahoo app if you need to."
        )
    return f"To cancel: {settings.engine_public_url}/veto/{token}"
