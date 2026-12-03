"""Endpoints Claude Routines talk to.

These were documented in the prompts and in routines/README.md before they
existed, so every routine run would have failed on a 404 — safely, since the
prompts say to stop and report rather than invent inputs, but it also meant the
judgment layer had never contributed anything.

Two properties worth preserving as this grows:

  * Idempotency is keyed on `(job, week, slot)`. See routines_io/store.py for
    why `(job, week)` would have silently discarded the Sunday run every week.
  * A submission is validated against the roster the ENGINE served, never
    against anything the routine reports back, so a routine cannot get past the
    guards by misstating a designation.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import httpx
import structlog
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, ValidationError

from fantasy_bot.api.deps import require_api_key
from fantasy_bot.config import get_settings
from fantasy_bot.projections.availability import parse_designation
from fantasy_bot.routines_io.schemas import (
    NarrativeSubmission,
    TradeVerdict,
    UsageAdjustmentSubmission,
    WaiverMemoSubmission,
    validate_against_roster,
)
from fantasy_bot.routines_io.store import (
    DuplicateSubmissionError,
    Slot,
    StoredSubmission,
    SubmissionStore,
)

log = structlog.get_logger(__name__)
PACIFIC = ZoneInfo("America/Los_Angeles")
router = APIRouter(prefix="/routines", tags=["routines"], dependencies=[Depends(require_api_key)])

SUPPORTED_JOBS = frozenset(
    {"news-usage-adjustments", "waiver-memo", "trade-evaluation", "weekly-narrative"}
)


@lru_cache(maxsize=1)
def get_submission_store() -> SubmissionStore:
    return SubmissionStore(Path(get_settings().data_dir))


def _fetch_roster(week: int):
    """The engine's own view of the roster, or None if it cannot be read.

    The roster feed DOES exist — ingest/yahoo_fetch.fetch_team returns a
    verified snapshot and the jobs have been using it all along. This module
    was returning `roster: []` with the message "Roster ingest is not built yet
    (fantasy_bot/ingest/ is empty)", which stopped being true some time ago.
    The consequence was not a crash: the prompts correctly instruct a routine to
    stop rather than invent players against an empty roster, so the judgment
    layer obediently did nothing, every week, while looking healthy.
    """
    from fantasy_bot.ingest.yahoo_fetch import SessionExpiredError, fetch_team
    from fantasy_bot.yahoo.session import SessionStore

    settings = get_settings()
    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        return None
    try:
        snapshot = fetch_team(
            session=session,
            league_id=settings.yahoo_league_id,
            team_id=settings.yahoo_team_id,
            expected_team_name=settings.yahoo_team_name,
            week=week,
        )
    except SessionExpiredError:
        log.warning("routines.inputs.session_expired", week=week)
        return None
    except httpx.HTTPError as exc:
        # A timeout is "the feed is unavailable", which the response already
        # has a field for, not a 500 the routine has to interpret.
        log.warning("routines.inputs.fetch_failed", week=week, error=str(exc))
        return None
    if not snapshot.report.passed:
        log.warning("routines.inputs.unverified", week=week)
        return None
    return snapshot


def _designations_for(week: int) -> dict[str, str] | None:
    """Engine-side injury designations for the week.

    Returns None when the roster feed is unavailable — distinct from an empty
    dict, which would mean "checked, nobody is designated". The distinction is
    what lets submit() refuse a play_probability it cannot check instead of
    validating against an empty dict and rejecting everything.
    """
    snapshot = _fetch_roster(week)
    if snapshot is None:
        return None
    # Normalized, because the guard in routines_io/schemas.py compares against
    # "out" / "ir" / "none" while Yahoo's codes are "O", "IR-R", "SUSP"... Raw,
    # an Out player slipped past the ruled-out ceiling and an unknown code
    # removed the no-designation floor. The /inputs payload keeps the raw code
    # for the routine to read.
    return {p.yahoo_id: parse_designation(p.injury).value for p in snapshot.players}


def _resolve_week() -> tuple[int, str]:
    """The week the engine's jobs will read, and whether Yahoo confirmed it.

    Imported here: the scheduler module pulls in every job, and the API's
    import graph should not depend on all of them.
    """
    from fantasy_bot.jobs.scheduler import resolve_nfl_week

    return resolve_nfl_week(get_settings())


def _default_slot(now: datetime | None = None) -> Slot:
    """The slot a submission belongs to when the caller names none.

    From the Pacific weekday, because that is what the slots mean: Friday's run
    sees the final practice report, Sunday's sees inactives. Defaulting to
    MANUAL instead filed an unslotted Friday run in the slot that OUTRANKS
    Sunday in `SubmissionStore.latest`, so Sunday's post-inactives submission
    was accepted and then ignored for the rest of the week.
    """
    local = (now or datetime.now(UTC)).astimezone(PACIFIC)
    return {4: Slot.FRIDAY, 6: Slot.SUNDAY}.get(local.weekday(), Slot.MANUAL)


def _require_job(job: str) -> str:
    if job not in SUPPORTED_JOBS:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Unknown job {job!r}. Supported: {', '.join(sorted(SUPPORTED_JOBS))}",
        )
    return job


@router.get("/{job}/inputs")
def inputs(job: str, week: Annotated[int | None, Query(ge=1, le=18)] = None) -> dict:
    """What the routine needs in order to reason.

    Serves the real roster, its projections and the official designations. A
    routine receiving `roster: []` must stop rather than invent players — the
    prompts already say so, and `roster_available: false` makes that
    unambiguous rather than looking like a week where nobody is hurt. That path
    now means what it says: until this change it was the ONLY path, so the
    prompts' own stop-and-report instruction fired every single run.

    **`week` is optional, and defaults to the week the engine's own jobs use.**
    Every routine prompt calls this route bare and expects to be TOLD the week
    -- it is the first field they read back -- while the route required it, so
    each routine's first call answered 422 and nothing downstream ever ran.
    Nobody noticed because no routine had ever been registered. The default is
    the league's own week read off Yahoo's page, the one the jobs read. When
    that page cannot be read the week would be a date calculation, which CAN
    disagree with the job that later reads the submission, so the routine is
    told to stop instead (`week_source: arithmetic`), and `submit` refuses a
    week other than the confirmed one.
    """
    _require_job(job)
    settings = get_settings()
    week_source = "requested"
    if week is None:
        week, week_source = _resolve_week()
    if week_source == "arithmetic":
        # Yahoo's page could not be read, so this week is a date calculation.
        # A submission filed under a guessed week is read back by a job that
        # resolves the week again -- disagree, and it is filed where nothing
        # looks. Stop the routine rather than let it do an hour's work into
        # the wrong slot.
        return {
            "job": job,
            "week": week,
            "week_source": week_source,
            "league_id": getattr(settings, "yahoo_league_id", "") or "",
            "roster": [],
            "free_agents": [],
            "roster_available": False,
            "detail": (
                "Yahoo's page could not be read to confirm the week, so the "
                "week above is a date calculation. Stop and report this rather "
                "than submitting."
            ),
        }
    league_id = getattr(settings, "yahoo_league_id", "") or ""
    snapshot = _fetch_roster(week)
    if snapshot is None:
        return {
            "job": job,
            "week": week,
            "week_source": week_source,
            "league_id": league_id,
            "roster": [],
            "free_agents": [],
            # Explicit rather than implied: an empty roster is a missing feed,
            # not a healthy team.
            "roster_available": False,
            "detail": (
                "The Yahoo session could not be used, or the roster failed "
                "verification. Stop and report this rather than submitting "
                "against invented players."
            ),
        }

    return {
        "job": job,
        "week": week,
        # "yahoo" when read off Yahoo's page, "requested" when the caller named
        # it. Copy `week` from here into the submission; never from an example.
        "week_source": week_source,
        "league_id": league_id,
        "team_name": snapshot.team_name,
        "roster_available": True,
        "roster": [
            {
                "player_key": p.yahoo_id,
                "name": p.name,
                "position": p.position,
                "team": p.team,
                "slot": p.slot,
                "starting": p.is_starter,
                "projection": snapshot.projections.get(p.yahoo_id, 0.0),
                # The official designation, so the routine knows what it is
                # being asked to move OFF rather than guessing it.
                "designation": p.injury or "",
            }
            for p in snapshot.players
        ],
        "opponent_projection": snapshot.opponent_projection,
        # Free agents are fetched only for the job that acts on them: the
        # per-position sweep is six page loads and the lineup routine has no
        # use for it.
        "free_agents": _free_agents(league_id) if job == "waiver-memo" else [],
    }


def _free_agents(league_id: str) -> list[dict]:
    from fantasy_bot.ingest.yahoo_fetch import SessionExpiredError, fetch_available
    from fantasy_bot.yahoo.session import SessionStore

    settings = get_settings()
    session = SessionStore(Path(settings.data_dir) / "yahoo_session.json").load()
    if session is None:
        return []
    try:
        available = fetch_available(session=session, league_id=league_id)
    except (SessionExpiredError, httpx.HTTPError) as exc:
        log.warning("routines.inputs.free_agents_failed", error=str(exc))
        return []
    return [
        {
            "player_key": p.yahoo_id,
            "name": p.name,
            "position": p.position,
            "team": p.team,
            "projection": p.projection,
            "designation": p.injury or "",
            "percent_rostered": p.percent_rostered,
            "on_waivers": p.on_waivers,
        }
        for p in available
    ]


# Which model validates which job's body. Until now `submit` was typed to
# UsageAdjustmentSubmission alone, so the waiver-memo and trade-evaluation
# prompts — both of which document a POST to this exact URL — could only ever
# get a 422. Three routines were specified, one could submit.
_SUBMISSION_MODELS: dict[str, type[BaseModel]] = {
    "news-usage-adjustments": UsageAdjustmentSubmission,
    "waiver-memo": WaiverMemoSubmission,
    "weekly-narrative": NarrativeSubmission,
    "trade-evaluation": TradeVerdict,
}


# Taking the body as a dict lets one URL validate against a different model per
# job, but it also erases the request schema from /docs — FastAPI documents what
# the signature declares, and `dict` says nothing. `submission_schemas()` puts
# the alternatives back; see api/app.py, which merges them into the spec.
def submission_schemas() -> tuple[dict, dict]:
    """(oneOf schema for the request body, component schemas it references).

    Generated from the models themselves so the docs cannot drift from the
    validation. `dict.fromkeys` deduplicates while keeping declaration order.
    """
    models = list(dict.fromkeys(_SUBMISSION_MODELS.values()))
    components: dict = {}
    for model in models:
        schema = model.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )
        components.update(schema.pop("$defs", {}))
        components[model.__name__] = schema
    body = {
        "oneOf": [{"$ref": f"#/components/schemas/{m.__name__}"} for m in models],
        "description": "Validated against the model for the job in the path.",
    }
    return body, components


@router.post("/{job}/submit")
def submit(
    job: str,
    body: Annotated[dict, Body()],
    slot: Annotated[Slot | None, Query()] = None,
    replace: Annotated[bool, Query()] = False,
) -> dict:
    """Store a validated submission for one (job, week, slot).

    The body is validated against the model for THIS job rather than a single
    fixed model, so each routine can submit the shape its prompt describes.
    """
    _require_job(job)

    # Checked before model validation on purpose. A body for a different job
    # fails the target model's own `job` Literal anyway, but it fails alongside
    # every other field it happens to be missing, and "waiver-memo requires
    # headline" is a much worse explanation than "you posted a
    # news-usage-adjustments body to the waiver-memo endpoint".
    body_job = body.get("job")
    if body_job is not None and body_job != job:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Body job {body_job!r} does not match path job {job!r}",
        )

    model = _SUBMISSION_MODELS[job]
    try:
        submission = model.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, detail=exc.errors()
        ) from exc

    slot = slot or _default_slot()

    # The week is the engine's to say, not the routine's. A submission filed
    # under any other week than the one the jobs will read is accepted,
    # stored, and never looked at -- `llm_input: absent` with no error
    # anywhere. The prompts' examples carry a literal week, which is exactly
    # how that happens. Checked only against a week Yahoo confirmed: refusing
    # on a date calculation would reject good submissions whenever the page
    # hiccups.
    current, source = _resolve_week()
    if source == "yahoo" and submission.week != current:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=[
                f"Submission is for week {submission.week}, but the current week "
                f"is {current}. Copy `week` from the /inputs response."
            ],
        )

    # Only the usage-adjustment job can bench a player, so only it runs the
    # designation guard. A narrative or a role-change multiplier cannot zero
    # anyone out.
    if not isinstance(submission, UsageAdjustmentSubmission):
        return _store(job, submission, slot, replace)

    # Designations come from the engine's own view of the roster, and the
    # distinction matters: "this player has no injury designation" and "we
    # cannot check whether this player has one" are different claims, and only
    # the first justifies rejecting a submission on the grounds that the routine
    # invented an injury.
    #
    # When the feed is unreachable we cannot validate a play_probability at all,
    # so we refuse it outright rather than validate against an empty dict —
    # which would reject every submission with a misleading reason. Volume-only
    # adjustments are unaffected: they carry no power to bench a healthy player.
    designations = _designations_for(submission.week)
    if designations is None:
        unverifiable = [
            a.player_name for a in submission.adjustments if a.play_probability is not None
        ]
        if unverifiable:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=[
                    "Cannot accept play_probability while the roster feed is "
                    "unavailable — there is no engine-side designation to validate "
                    "against, and an unvalidated probability can bench a healthy "
                    f"starter. Affected: {', '.join(unverifiable)}. "
                    "Volume-only adjustments are still accepted."
                ],
            )
        designations = {}

    problems = validate_against_roster(submission, designations)
    if problems:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=problems)

    return _store(job, submission, slot, replace)


def _store(job: str, submission, slot: Slot, replace: bool) -> dict:
    now = time.time()
    # A narrative carries no TTL of its own; it is read on the day and never
    # feeds an optimization, so it does not go stale in a way that matters.
    ttl_hours = getattr(submission, "ttl_hours", 72)
    stored = StoredSubmission(
        job=job,
        week=submission.week,
        slot=slot.value,
        payload=submission.model_dump(mode="json"),
        stored_at=now,
        expires_at=now + ttl_hours * 3600,
    )
    try:
        get_submission_store().save(stored, replace=replace)
    except DuplicateSubmissionError as exc:
        # 409 on a re-fire of the SAME slot. Friday and Sunday are separate
        # slots and never collide.
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    return {
        "accepted": True,
        "job": job,
        "week": submission.week,
        "slot": slot.value,
        "adjustments": len(getattr(submission, "adjustments", [])),
        "role_changes": len(getattr(submission, "role_changes", [])),
        "expires_at": stored.expires_at,
    }


@router.get("/{job}/latest")
def latest(job: str, week: Annotated[int | None, Query(ge=1, le=18)] = None) -> dict:
    """Freshest usable submission across slots, with its staleness."""
    _require_job(job)
    if week is None:
        week = _resolve_week()[0]
    found = get_submission_store().latest(job, week)
    if found is None:
        return {"present": False, "job": job, "week": week, "freshness": "absent"}
    return {
        "present": True,
        "job": job,
        "week": week,
        "slot": found.slot,
        "freshness": found.freshness(),
        "age_hours": round(found.age_hours, 1),
        "payload": found.payload,
    }


@router.delete("/{job}/submission")
def delete(
    job: str,
    week: Annotated[int, Query(ge=1, le=18)],
    slot: Annotated[Slot, Query()],
) -> dict:
    _require_job(job)
    return {"deleted": get_submission_store().delete(job, week, slot.value)}
