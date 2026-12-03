"""Storage for routine submissions.

The idempotency key is `(job, week, slot)` — **not** `(job, week)`.

That distinction is the whole reason this module has a slot concept. The
news-usage-adjustments job runs twice a week: once Friday after final practice
reports, once Sunday after inactives. Keyed on `(job, week)` alone, the Friday
submission would land and the Sunday one would be rejected as a duplicate every
single week — meaning the run closest to kickoff, carrying the most decisive
information of the week, could never contribute anything. The engine would
permanently use the earlier, less-informed numbers.

Re-firing the *same* slot is still idempotent, which is what the guard is
actually for: a retry or a manual re-run must not stack two adjustments.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)


class Slot(StrEnum):
    """Which scheduled run produced a submission.

    Ordered by how much each knows: Sunday sees official inactives, Friday sees
    only the final practice report.
    """

    FRIDAY = "friday"
    SUNDAY = "sunday"
    MANUAL = "manual"


# Later slots supersede earlier ones when both are fresh.
_SLOT_RANK = {Slot.FRIDAY: 1, Slot.SUNDAY: 2, Slot.MANUAL: 3}


class DuplicateSubmissionError(RuntimeError):
    """This (job, week, slot) already has a submission."""


@dataclass(frozen=True, slots=True)
class StoredSubmission:
    job: str
    week: int
    slot: str
    payload: dict
    stored_at: float
    expires_at: float

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at

    @property
    def age_hours(self) -> float:
        return (time.time() - self.stored_at) / 3600.0

    def freshness(self) -> str:
        """What the decision log records about the judgment layer."""
        return "stale" if self.is_expired else "fresh"


class SubmissionStore:
    """One JSON file per (job, week, slot) on the Railway volume."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, job: str, week: int, slot: str) -> Path:
        return self.root / "routines" / job / f"week{week:02d}-{slot}.json"

    def save(self, submission: StoredSubmission, *, replace: bool = False) -> None:
        path = self._path(submission.job, submission.week, submission.slot)
        if path.exists() and not replace:
            raise DuplicateSubmissionError(
                f"{submission.job} week {submission.week} slot {submission.slot} "
                "already has a submission. This is expected on a re-fire; pass "
                "replace to overwrite deliberately."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(submission), indent=2))
        log.info(
            "routine.submission.stored",
            job=submission.job,
            week=submission.week,
            slot=submission.slot,
        )

    def get(self, job: str, week: int, slot: str) -> StoredSubmission | None:
        path = self._path(job, week, slot)
        if not path.exists():
            return None
        return StoredSubmission(**json.loads(path.read_text()))

    def latest(self, job: str, week: int) -> StoredSubmission | None:
        """Freshest usable submission for the week, across slots.

        Prefers a non-expired submission from the latest slot. Falls back to an
        expired one so the caller can stamp the decision `llm_input: stale`
        rather than silently behaving as if nothing was ever submitted — those
        are different situations and the decision log should distinguish them.
        """
        found = [
            s
            for slot in Slot
            if (s := self.get(job, week, slot.value)) is not None
        ]
        if not found:
            return None
        fresh = [s for s in found if not s.is_expired]
        pool = fresh or found
        return max(pool, key=lambda s: (_SLOT_RANK.get(Slot(s.slot), 0), s.stored_at))

    def delete(self, job: str, week: int, slot: str) -> bool:
        path = self._path(job, week, slot)
        if not path.exists():
            return False
        path.unlink()
        log.info("routine.submission.deleted", job=job, week=week, slot=slot)
        return True
