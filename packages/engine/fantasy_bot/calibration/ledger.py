"""Record every prediction, then score it against what happened.

Without this the bot cannot be evaluated, only admired. Each component so far
was validated against historical data at build time — but nothing checks whether
it is still right on THIS league, THIS season, against THIS opponent set.

Three things get scored, and they fail in different ways:

  **Projections.** MAE against realized points. The baseline to beat is Yahoo's
  own number, which we consume; if our adjustments make it worse we should stop
  adjusting.

  **Play probabilities.** Brier score and a reliability curve against whether
  the player actually played. This is the one that matters most, because
  availability is the largest measured edge (+6.1pp on a doubtful starter) and
  because an LLM routine feeds it. Override logging shows how far Claude moved a
  number; only this shows whether Claude was RIGHT.

  **Decisions.** Did the recommended lineup outscore the one already set? This is
  the only number that answers "is the bot worth running", and it is the honest
  scoreboard: a week where we recommended a change and the change lost is a loss,
  recorded as such.

Written as an append-only JSONL ledger on the volume. Append-only on purpose —
a calibration record that can be revised is worthless, and the temptation to
quietly drop an embarrassing week is exactly what it exists to resist.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """What we believed, before we knew."""

    week: int
    player_id: str
    player_name: str
    position: str
    projection: float
    play_probability: float
    # Where the play probability came from, so routine performance is separable
    # from the engine's own priors.
    probability_source: str = "prior"  # prior | routine
    routine_confidence: str = ""
    # The measured prior the routine displaced, i.e. what the engine would have
    # used had no routine run. Without it "was Claude right" is unanswerable:
    # `play_probability` is already the BLEND, so scoring it alone measures the
    # blend against a base rate and never against the thing it replaced.
    #
    # None on rows written before this field existed, and on rows where nothing
    # was overridden (there the prior IS `play_probability`). Scorers skip a
    # missing value rather than defaulting it — a default here would invent a
    # counterfactual and then score the routine against it.
    prior_probability: float | None = None
    recorded_at: float = field(default_factory=time.time)
    # Yahoo's own projection and the consensus weight in force. `projection` is
    # what the decision used, which differs from Yahoo's once a blend has been
    # earned (projections/consensus.py). None / 0.0 on rows written before these
    # fields existed, when the two were the same number.
    yahoo_projection: float | None = None
    consensus_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """What we told the user to do."""

    week: int
    recommended_ids: list[str]
    current_ids: list[str]
    recommended_projection: float
    current_projection: float
    opponent_projection: float
    win_probability: float
    recorded_at: float = field(default_factory=time.time)

    @property
    def recommended_a_change(self) -> bool:
        return set(self.recommended_ids) != set(self.current_ids)


@dataclass(frozen=True, slots=True)
class OutcomeRecord:
    """What actually happened. Written after the games."""

    week: int
    # player_id -> realized points
    actual_points: dict[str, float]
    # player_id -> did they take a snap
    actually_played: dict[str, bool]
    my_actual_total: float
    opponent_actual_total: float
    recorded_at: float = field(default_factory=time.time)

    @property
    def won(self) -> bool:
        return self.my_actual_total > self.opponent_actual_total

    @property
    def tied(self) -> bool:
        """A separate state, not a loss.

        Rare under fractional half-PPR scoring but not impossible, and it is a
        half-win in the standings — `SeasonState` already weights it that way.
        Folding it into `not won` would report a tie to the user as a LOSS and
        drop half a win out of every playoff valuation for the rest of the
        season.
        """
        return self.my_actual_total == self.opponent_actual_total


class Ledger:
    """Append-only JSONL, one file per kind."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root) / "calibration"

    def _path(self, kind: str) -> Path:
        return self.root / f"{kind}.jsonl"

    def append(self, kind: str, record: object) -> None:
        path = self._path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Start on a fresh line if the previous write was cut off mid-record.
        # Without this a torn tail takes the NEXT record down with it: the two
        # concatenate into one unparseable line, so a crash that damaged one
        # week silently costs two. Cheap to check, and the alternative is
        # losing a row that can never be regenerated.
        needs_newline = path.exists() and path.stat().st_size > 0
        if needs_newline:
            with path.open("rb") as handle:
                handle.seek(-1, 2)
                needs_newline = handle.read(1) != b"\n"
        with path.open("a") as handle:
            if needs_newline:
                handle.write("\n")
                log.warning("calibration.repaired_torn_tail", kind=kind)
            handle.write(json.dumps(asdict(record)) + "\n")  # type: ignore[call-overload]
        log.info("calibration.recorded", kind=kind)

    def read(self, kind: str) -> list[dict]:
        """Every record of this kind, skipping any line that will not parse.

        A container killed mid-append leaves a truncated final line. Letting
        that raise would be the worst possible response: `has_outcome` is the
        first thing the outcome job calls, so one torn byte would crash the job
        before its idempotency check on every subsequent run — permanently, and
        for a file whose entire purpose is to be readable later.

        Skipping is safe here because the file is append-only and a partial line
        is a partial WRITE, never a partial fact. It is logged loudly rather than
        swallowed: a ledger quietly dropping rows is how a calibration record
        stops meaning anything.
        """
        path = self._path(kind)
        if not path.exists():
            return []

        records, damaged = [], 0
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                damaged += 1
                log.error("calibration.unreadable_line", kind=kind, line=number)
        if damaged:
            log.error("calibration.damaged", kind=kind, lines=damaged, kept=len(records))
        return records

    def record_predictions(self, records: list[PredictionRecord]) -> None:
        for record in records:
            self.append("predictions", record)

    def record_decision(self, record: DecisionRecord) -> None:
        self.append("decisions", record)

    def record_outcome(self, record: OutcomeRecord) -> None:
        self.append("outcomes", record)

    def has_outcome(self, week: int) -> bool:
        """Whether this week has already been scored.

        The ledger is append-only, so a week written twice stays written twice
        and every running total double-counts it. The outcome job runs on a
        schedule and can be re-run by hand after a failure, so it asks this
        first — the same idempotency rule D3 puts on Yahoo writes, applied to
        the only file here that cannot be corrected after the fact.
        """
        return any(record.get("week") == week for record in self.read("outcomes"))
