"""The contract between Claude Routines and the engine.

Routines submit *numeric adjustments and narrative*, never decisions (AGENTS.md D1).
Anything a routine sends is validated against these models before it can influence
an optimization; a submission that doesn't parse is rejected whole, so a malformed
run degrades to "no adjustment" rather than to a wrong adjustment.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

RoutineJob = Literal[
    "news-usage-adjustments",
    "waiver-memo",
    "trade-evaluation",
    "weekly-narrative",
]

Confidence = Literal["low", "medium", "high"]


class UsageAdjustment(BaseModel):
    """One player's week, revised from qualitative reporting.

    Two independent dials, deliberately separated because they enter the
    simulation in completely different ways:

    `volume_multiplier` scales the projection conditional on the player suiting
    up. Bounds are tight — a routine nudges a projection, it does not replace it.

    `play_probability` gates whether they suit up at all, and is the single
    highest-value field in this schema. Measured on 2022-2025 data, benching a
    16-point stud who is 25% to play is worth +6.1pp of win probability, and
    +3.1pp at 40%. Yahoo publishes a *designation* (Questionable, Doubtful) but
    never a probability, and its projection is not discounted for injury at all
    — a doubtful player still shows his full number. Turning beat reporting into
    a calibrated number is the most valuable judgment a human reader supplies.
    """

    player_key: str = Field(
        description="Yahoo player id exactly as served by /inputs, e.g. 12345 "
        "(the long form 470.p.12345 is accepted too)"
    )
    player_name: str = Field(description="For the audit log; not used for matching")
    volume_multiplier: float = Field(
        default=1.0,
        # Floor was 0.5, which could not express a real role loss: a lead back
        # demoted to change-of-pace goes from ~19 touches to ~7, a 0.37
        # multiplier. The prompt's own worked example implied 0.4 and would have
        # been rejected. 0.4 allows a genuine demotion while still preventing
        # wholesale replacement of the projection -- zeroing a player is what
        # play_probability is for, not this field.
        ge=0.4,
        le=1.5,
        description="Scales projected touches/targets, GIVEN the player suits up. 1.0 = no change",
    )
    play_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Probability the player takes a meaningful snap. None = leave the "
            "engine's own injury-feed estimate alone. Only override when reporting "
            "genuinely says more than the official designation does."
        ),
    )
    confidence: Confidence
    rationale: str = Field(min_length=20, max_length=600)
    sources: list[str] = Field(
        # min_length=1 because the prompt says "never submit a number you cannot
        # attribute to a specific report" and, until now, the contract did not
        # enforce it — an unsourced submission was well-formed and accepted.
        min_length=1,
        max_length=6,
        description="URLs or outlet names behind the call. At least one is required.",
    )

    @field_validator("rationale")
    @classmethod
    def _must_be_specific(cls, value: str) -> str:
        # A rationale that cites nothing observable is not usable in an audit log.
        if value.strip().lower() in {"injury", "news", "matchup", "usage"}:
            raise ValueError("rationale must describe what was reported, not just a category")
        return value.strip()

    @model_validator(mode="after")
    def _must_change_something(self) -> UsageAdjustment:
        """Reject a no-op. An entry that moves neither dial is noise in the audit
        log and suggests the routine misunderstood the task."""
        if self.play_probability is None and self.volume_multiplier == 1.0:
            raise ValueError(
                "adjustment changes nothing: set volume_multiplier or play_probability"
            )
        return self


class UsageAdjustmentSubmission(BaseModel):
    job: Literal["news-usage-adjustments"] = "news-usage-adjustments"
    week: int = Field(ge=1, le=18)
    adjustments: list[UsageAdjustment] = Field(default_factory=list, max_length=40)
    no_change_note: str = Field(
        default="",
        max_length=400,
        description="Why nothing moved, when adjustments is empty. Keeps a quiet run auditable.",
    )
    # 72h, not 48h. A Friday 3:10 PM PT run with a 48h TTL expires Sunday
    # 3:10 PM PT — after the early window but before the late one, and the old
    # Thursday slot expired Saturday morning, before any game kicked off at all.
    # 72h carries a Friday submission through Monday night.
    ttl_hours: int = Field(default=72, ge=1, le=168)

    @property
    def expires_at(self) -> datetime:
        return datetime.now(UTC) + timedelta(hours=self.ttl_hours)


class NarrativeSubmission(BaseModel):
    """Prose for the dashboard. Influences nothing the optimizer does."""

    job: Literal["waiver-memo", "weekly-narrative"]
    week: int = Field(ge=1, le=18)
    headline: str = Field(min_length=5, max_length=120)
    body_markdown: str = Field(min_length=50, max_length=8000)


class RoleChange(BaseModel):
    """A free agent whose usage is about to change, as a number.

    The waiver memo used to be pure prose, and `NarrativeSubmission` says so in
    its own docstring: "influences nothing the optimizer does". That made the
    single most valuable thing the prompt asks for — "the starter tore an ACL on
    Sunday night, the backup is still rostered at 3% and projects like a backup"
    — unactionable by construction, because there was no numeric field for it to
    land in and the engine reads only numbers (D1).

    It matters more than it sounds. The engine's own ranking surfaces 6.4% of the
    available players who went on to beat the starter they would have replaced
    (1.5% excluding quarterbacks), measured on 2022-2025, because a breakout's
    value is not yet in the projection being ranked. This field is the channel
    for the rest, and it is a MULTIPLIER on the engine's projection rather than a
    replacement for it: the routine says how much more work the player will get,
    the engine re-ranks deterministically from the adjusted number.
    """

    player_key: str = Field(description="Yahoo player id, as served in free_agents")
    player_name: str = Field(description="For the audit log; not used for matching")
    # Same bounds and meaning as UsageAdjustment.volume_multiplier, and shrunk
    # toward 1.0 by `confidence` the same way. A lead back inheriting a full
    # workload is roughly 1.5; the ceiling is deliberately not higher, because
    # this nudges a projection rather than replacing it.
    volume_multiplier: float = Field(ge=0.4, le=1.5)
    confidence: Confidence
    what_changed: str = Field(
        min_length=20,
        max_length=600,
        description="The event, and when it happened. Not an opinion about the player.",
    )
    sources: list[str] = Field(min_length=1, max_length=6)

    @field_validator("what_changed")
    @classmethod
    def _must_cite_an_event(cls, value: str) -> str:
        if value.strip().lower() in {"injury", "news", "usage", "role change", "breakout"}:
            raise ValueError("what_changed must describe the event, not name a category")
        return value.strip()


class WaiverMemoSubmission(BaseModel):
    """The waiver memo: prose for the user, plus role changes for the engine.

    Deliberately carries both. The prose is what the user reads on a Tuesday
    morning; the role changes are what actually move the ranking.
    """

    job: Literal["waiver-memo"] = "waiver-memo"
    week: int = Field(ge=1, le=18)
    headline: str = Field(min_length=5, max_length=120)
    body_markdown: str = Field(min_length=50, max_length=8000)
    role_changes: list[RoleChange] = Field(default_factory=list, max_length=10)
    # Matches the waiver run's cadence: claims process Tuesday, so a Tuesday
    # submission must not still be influencing the following week's scan.
    ttl_hours: int = Field(default=48, ge=1, le=168)

    @property
    def expires_at(self) -> datetime:
        return datetime.now(UTC) + timedelta(hours=self.ttl_hours)


class TradeVerdict(BaseModel):
    job: Literal["trade-evaluation"] = "trade-evaluation"
    transaction_key: str
    recommendation: Literal["accept", "reject", "counter", "escalate"]
    # The engine computes the title-odds delta itself; this is Claude's read of the
    # things the model can't see — a rebuild, a bye-week squeeze, league politics.
    qualitative_note: str = Field(min_length=20, max_length=2000)
    confidence: Confidence


class SubmissionReceipt(BaseModel):
    accepted: bool
    job: RoutineJob
    week: int
    stored_at: datetime
    expires_at: datetime | None = None
    detail: str = ""


# ---------------------------------------------------------------------------
# Server-side validation against what the engine actually served
# ---------------------------------------------------------------------------
#
# Confidence-weighted shrinkage narrows the blast radius of a bad submission; it
# does not remove it. A hallucinated play_probability of 0.0 on a healthy,
# undesignated 20-point receiver still lands at 0.23 after 75% shrinkage — low
# enough to bench him outright, unsupervised, at a measured cost of 6-8pp of win
# probability on a single decision.
#
# The schema's stated guarantee — that a bad run degrades to "no adjustment"
# rather than to a wrong one — did not hold for that case, because the
# submission is not malformed. It is well-formed and wrong.
#
# These checks run against the roster the ENGINE served, not against anything
# the routine echoes back, so a routine cannot talk its way past them by
# misreporting a designation.


class SubmissionRejectedError(ValueError):
    """A well-formed submission that contradicts the engine's own inputs."""


# A routine may move a player within their designation band. It may not invent an
# injury for someone the league has not designated, nor resurrect one who is out.
MIN_PROBABILITY_WITHOUT_DESIGNATION = 0.85
MAX_PROBABILITY_WHEN_RULED_OUT = 0.10


def _bare_id(player_key: str) -> str:
    """`470.p.12345` and `12345` are the same player."""
    return str(player_key).strip().rsplit(".", 1)[-1]


def validate_against_roster(
    submission: UsageAdjustmentSubmission,
    designations: dict[str, str],
) -> list[str]:
    """Check a submission against the designations the engine served.

    `designations` maps player_key -> designation string ("none", "questionable",
    "doubtful", "out", "ir"). Returns human-readable rejections; empty means the
    submission is usable.
    """
    problems: list[str] = []
    # Keys compared on the bare Yahoo id, both sides, the way the weekly reader
    # already matches them. The route serves `12345`; a routine that writes
    # `470.p.12345` (the form Yahoo's own API uses) was otherwise looked up as
    # "no designation", and every Questionable discount 422'd the submission.
    by_id = {_bare_id(key): value for key, value in designations.items()}
    for adjustment in submission.adjustments:
        if adjustment.play_probability is None:
            continue

        designation = by_id.get(_bare_id(adjustment.player_key), "none").strip().lower()
        probability = adjustment.play_probability

        if designation in ("", "none") and probability < MIN_PROBABILITY_WITHOUT_DESIGNATION:
            problems.append(
                f"{adjustment.player_name} ({adjustment.player_key}): submitted "
                f"play_probability {probability:.2f} but the league lists no injury "
                f"designation. A routine may move a player within their designation "
                f"band, not invent an injury. Minimum without a designation is "
                f"{MIN_PROBABILITY_WITHOUT_DESIGNATION}."
            )

        if designation in ("out", "ir") and probability > MAX_PROBABILITY_WHEN_RULED_OUT:
            problems.append(
                f"{adjustment.player_name} ({adjustment.player_key}): submitted "
                f"play_probability {probability:.2f} for a player listed {designation.upper()}. "
                f"Maximum is {MAX_PROBABILITY_WHEN_RULED_OUT}."
            )

    return problems
