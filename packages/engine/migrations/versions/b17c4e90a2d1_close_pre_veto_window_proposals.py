"""close pre-veto-window proposals

Revision ID: b17c4e90a2d1
Revises: c9286ab64f01
Create Date: 2026-09-16

Rows written before the veto worker existed must never be executed by it.

Between C1 (2026-09-14) and this branch, `jobs/weekly.py` called
`record_proposal` with no `execute_at` and no `deadline`, so every row landed
with `execute_at = utcnow()` — immediately due — and `deadline = NULL`. A
delivered advisory instruction was then deliberately left at `pending`, because
no status meant "a human was told". So production has been accumulating one
permanently-`pending`, permanently-due row per lineup run since 2026-09-14.

`claim_due` selects exactly that shape. Without this migration the worker's first
pass after deploy would claim every one of them and execute it: under
`writes_allowed` that is a Yahoo roster PUT of a lineup decided days earlier,
announced in a message that never mentioned a veto window, with no kill link ever
minted for it. A write the user had no opportunity to stop is precisely what D4
exists to prevent, so these are closed before the worker can ever see them.

They go to `expired`, which is the honest status: the decision was made and the
window for acting on it passed. `expired` is also in REPROPOSABLE_STATUSES, so
the next scheduled run re-derives the week from the roster as it actually is and
queues a fresh row with a real window — which is what should happen.

`deadline IS NULL` is the discriminator because it is exactly the legacy shape:
every row written by the veto spine carries a deadline (`jobs/weekly.py` passes
`next_lock()`), and `claim_due` now refuses a deadline-less row outright as a
second line of defense.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "b17c4e90a2d1"
down_revision: str | None = "c9286ab64f01"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# `executing` is included deliberately. Nothing has ever written that status in
# production — no worker existed — so any row carrying it predates this code
# just as surely, and leaving one would block its week forever: `executing` is an
# OPEN status and `uq_action_one_open_per_kind` would reject every later proposal
# for that (league, week, kind).
#
# The error text is ONE literal. Python's adjacent-string-literal concatenation
# is not SQL: split across lines the way this was first written, both SQLite and
# Postgres reject it as a syntax error at the second fragment. Running the
# migration is what found that; reading it did not.
_ERROR = (
    "closed by migration b17c4e90a2d1: proposed before the veto window existed, "
    "so it was never announced with a deadline or a kill link and must not be executed"
)

_CLOSE = f"""
    UPDATE proposed_action
       SET status = 'expired',
           error = '{_ERROR}',
           lease_expires_at = NULL,
           updated_at = CURRENT_TIMESTAMP
     WHERE status IN ('pending', 'executing')
       AND deadline IS NULL
"""


def upgrade() -> None:
    # CURRENT_TIMESTAMP is the one spelling both SQLite and Postgres accept;
    # `now()` is not valid SQLite, and this runs against both — SQLite in tests,
    # Postgres in production.
    op.execute(_CLOSE)


def downgrade() -> None:
    # Deliberately not reversible. Reopening these rows would hand the worker
    # exactly the set of un-announced proposals this migration exists to keep
    # away from it, and the rows carry no record of which status they held — a
    # delivered advisory and an undelivered one were both `pending`.
    pass
