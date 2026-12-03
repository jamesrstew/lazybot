"""The weekly self-check: grade both projection sources, refit the blend.

Runs Tuesday 6:30 AM PT, after every game of the week is final and before the
waiver scan at 6:40, so the scan prices the wire on the newest fit. It touches
nothing at Yahoo -- the archive is on the volume, the outcomes come from
Sleeper, and which weeks are final comes from the calendar -- so a dead cookie,
the most common failure this engine has had, cannot stop it or make it skip the
week just played.

Each run refits on EVERY archived week of the season, not only the newest, and
replaces the model outright. That is what makes the loop self-correcting
rather than self-reinforcing: a weight is never carried forward on its own
authority, it is re-earned against all the evidence every week, and it falls
back to zero the first Tuesday the evidence stops supporting it.

The user gets one message either way. A self-improving component that improves
silently is indistinguishable from one that has stopped running.

**Statuses.** `ok` refit and reported. `kept_previous` could not grade anything
because Sleeper's box scores were unreadable; the previous fit stays in force
until its own TTL, a warning is sent, and the run counts as a SUCCESS for the
watchdog -- the engine keeps deciding correctly on Yahoo, and a week of daily
"set your lineup manually" pages over an optional input would be a lie that
teaches the user to ignore the page. `error` is reserved for a Telegram channel
that cannot carry the report; a bug raises, and the breadcrumb records it.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import structlog

from fantasy_bot.config import Settings
from fantasy_bot.decide.strategy import LAST_PLAYOFF_WEEK as LAST_LEAGUE_WEEK
from fantasy_bot.ingest import sleeper
from fantasy_bot.notify.telegram import Level, TelegramNotifier
from fantasy_bot.projections.consensus import (
    MAX_SHIFT,
    MIN_ROWS,
    MIN_WEEK_ROWS,
    MIN_WEEKS,
    PACIFIC,
    CaptureLog,
    ConsensusModel,
    Observation,
    ProjectionArchive,
    fit_consensus,
    load_model,
    observations,
    save_model,
)

log = structlog.get_logger(__name__)

# Wednesday of each season's Week 1, Pacific. The same date `resolve_nfl_week`'s
# arithmetic fallback counts from. Add next season's when its schedule is out;
# an unknown season grades nothing and says so rather than guessing.
SEASON_OPENERS = {2026: datetime(2026, 9, 9, tzinfo=PACIFIC)}

# A week is final by the Tuesday after it, 06:00 PT: Monday night ends about
# 21:00 PT. A rare Tuesday game is graded the following week, when every week
# is regraded anyway.
FINAL_AFTER = timedelta(days=6, hours=6)

# Statuses that mean "the job did its job", for the breadcrumb.
CALIBRATION_SUCCESS = frozenset({"ok", "kept_previous"})


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    status: str  # ok | kept_previous | disabled | error
    detail: str = ""
    model: ConsensusModel | None = None


def last_final_week(season: int, now: datetime) -> int | None:
    """The last week of `season` whose games are all final at `now`, 0 before
    Week 1 is, or None for a season whose calendar is not known."""
    opener = SEASON_OPENERS.get(season)
    if opener is None:
        return None
    first_final = opener + FINAL_AFTER
    if now < first_final:
        return 0
    return min(18, (now - first_final).days // 7 + 1)


def run_projection_calibration(
    settings: Settings, *, now: datetime | None = None
) -> CalibrationResult:
    """Grade every final archived week of the season and refit."""
    now = now or datetime.now(UTC)
    if not settings.bot_enabled:
        return CalibrationResult("disabled", "BOT_ENABLED is false")

    notifier = TelegramNotifier(settings)
    check = notifier.verify()
    if not check.delivered:
        return CalibrationResult("error", f"telegram unusable: {check.detail}")

    season = sleeper.season_for(now)
    final = last_final_week(season, now)
    previous = load_model(settings.data_dir)
    rows = [r for r in ProjectionArchive(settings.data_dir).rows() if r.get("season") == season]
    if final is not None and final > LAST_LEAGUE_WEEK:
        # The league's season is over: the last refit already graded its final
        # week, and January's weekly message would say nothing new.
        log.info("calibrate.season_over", season=season, final=final)
        return CalibrationResult("kept_previous", "season over", previous)
    if final is None and not rows:
        # The offseason before a new season's calendar is added: nothing has
        # been captured, so there is nothing to grade and nothing to say. A
        # warning every Tuesday from March to September would teach the user to
        # ignore this job.
        log.info("calibrate.offseason", season=season)
        return CalibrationResult("kept_previous", f"no calendar or captures for {season}",
                                 previous)
    if final is None:
        notifier.send(
            "Projection check — season calendar unknown",
            f"There is no Week 1 date for the {season} season in jobs/calibrate.py "
            "(SEASON_OPENERS), so no week could be known to be final and nothing "
            f"was graded. {previous.describe(now)}.",
            Level.WARNING,
        )
        return CalibrationResult("kept_previous", f"no calendar for {season}", previous)

    weeks = sorted({int(r["week"]) for r in rows if 0 < int(r.get("week", 0)) <= final})

    results: dict[int, dict] = {}
    unreadable: list[int] = []
    for graded in weeks:
        try:
            results[graded] = sleeper.fetch_results(season, graded)
        except sleeper.SleeperUnavailableError as exc:
            log.warning("calibrate.results_unavailable", week=graded, detail=str(exc))
            unreadable.append(graded)

    if weeks and not results:
        # Nothing could be graded. Keep the previous fit rather than replace it
        # with an empty one: it still expires on its own TTL, so an outage that
        # outlasts a fortnight returns the engine to Yahoo alone.
        notifier.send(
            "Projection check — Sleeper unreachable",
            f"Could not read Sleeper's box scores for weeks {unreadable}, so the "
            "blend was not refit. The engine is unaffected beyond that: "
            f"{previous.describe(now)}.",
            Level.WARNING,
        )
        return CalibrationResult(
            "kept_previous", f"no box scores for weeks {unreadable}", previous
        )

    obs = observations(rows, results, season=season)
    model = fit_consensus(obs, now=now)
    if model.status == "adopted" and not settings.consensus_half_ppr:
        model = replace(
            model,
            status="not_half_ppr",
            detail="the Sleeper blend is graded on half-PPR points; set "
            "CONSENSUS_HALF_PPR=true only if this league scores 0.5 per reception",
        )
    save_model(settings.data_dir, model)

    captures = [
        c for c in CaptureLog(settings.data_dir).rows()
        if c.get("season") == season and isinstance(c.get("week"), int)
    ]
    title, body = _report(
        model, previous, obs, upcoming=final + 1, now=now,
        unreadable=unreadable, captures=captures,
    )
    sent = notifier.send(title, body, Level.INFO)
    log.info(
        "calibrate.done",
        status=model.status, weight=model.weight, rows=model.rows, weeks=list(model.weeks),
    )
    if not getattr(sent, "delivered", True):
        return CalibrationResult("error", "report not delivered", model)
    return CalibrationResult("ok", f"{model.status} weight={model.weight}", model)


def _mae(pairs: list[tuple[float, float]]) -> float:
    return sum(abs(a - b) for a, b in pairs) / len(pairs)


def _capture_lines(captures: list[dict], upcoming: int) -> list[str]:
    """How many runs reached Sleeper, per recent week. The difference between
    "nothing to grade yet" and "Sleeper has been unreachable for a week"."""
    by_week: dict[int, Counter] = defaultdict(Counter)
    for capture in captures:
        by_week[capture["week"]][str(capture.get("status", ""))] += 1
    lines = []
    for week in sorted(w for w in by_week if w >= upcoming - 2):
        counts = by_week[week]
        missed = sum(n for status, n in counts.items() if status != "ok")
        lines.append(
            f"Week {week}: {counts['ok']} run(s) archived both projections"
            + (f", {missed} could not ({', '.join(sorted(s for s in counts if s != 'ok'))})"
               if missed else "")
            + "."
        )
    return lines


def _report(
    model: ConsensusModel,
    previous: ConsensusModel,
    obs: list[Observation],
    *,
    upcoming: int,
    now: datetime,
    unreadable: list[int],
    captures: list[dict],
) -> tuple[str, str]:
    lines: list[str] = []
    if obs:
        roster = [o for o in obs if o.context == "roster"]
        lines.append(
            f"Graded {len(obs)} player-weeks across weeks "
            f"{', '.join(str(w) for w in model.weeks)}: players who played, whom "
            "neither source listed as injured."
        )
        lines.append(
            f"Average miss — Yahoo {_mae([(o.yahoo, o.actual) for o in obs]):.2f} pts, "
            f"Sleeper {_mae([(o.sleeper, o.actual) for o in obs]):.2f} pts."
        )
        if model.bias_yahoo is not None and model.bias_sleeper is not None:
            lines.append(
                f"Average lean (projection minus actual) — Yahoo {model.bias_yahoo:+.2f}, "
                f"Sleeper {model.bias_sleeper:+.2f}. The blend removes the gap between "
                "them, so it never moves a position's average."
            )
        if roster:
            lines.append(
                f"On your own roster ({len(roster)}): Yahoo "
                f"{_mae([(o.yahoo, o.actual) for o in roster]):.2f}, Sleeper "
                f"{_mae([(o.sleeper, o.actual) for o in roster]):.2f}."
            )
        if model.oos_mse_yahoo is not None and model.oos_mse_blend is not None:
            lines.append(
                f"Held out week by week, the blend's squared error is "
                f"{model.oos_mse_blend:.1f} against Yahoo's {model.oos_mse_yahoo:.1f} "
                f"({model.held_out_wins} weeks better, {model.held_out_losses} worse)."
            )
    else:
        lines.append("Nothing to grade yet: no final week has both projections archived.")
    if unreadable:
        lines.append(f"Sleeper's box scores were unreadable for weeks {unreadable}; skipped.")
    lines += _capture_lines(captures, upcoming)

    lines.append("")
    before = previous.effective_weight(now)
    after = model.effective_weight(now)
    if model.status == "adopted":
        lines.append(
            f"Verdict: blending earned. Week {upcoming} decisions move Yahoo's numbers "
            f"{after:.0%} of the way toward Sleeper's, for healthy players only and at "
            f"most {MAX_SHIFT:.0f} points each. The blend never makes a player "
            "droppable that Yahoo's own numbers would protect."
        )
    elif model.status == "insufficient":
        lines.append(
            f"Verdict: not enough evidence yet ({model.rows} of {MIN_ROWS} player-weeks; "
            f"{MIN_WEEKS} weeks with {MIN_WEEK_ROWS}+ needed). Yahoo alone."
        )
    else:
        lines.append(f"Verdict: {model.detail}. Yahoo alone.")
    if abs(before - after) > 1e-9:
        lines.append(f"Changed from {before:.0%} last week to {after:.0%} now.")
    return f"Projection check — Week {upcoming}", "\n".join(lines)
