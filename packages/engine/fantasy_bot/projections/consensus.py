"""A second projection, blended in only as far as the evidence has earned.

**Why this exists.** Every decision the engine makes reduces to one number per
player, and that number was Yahoo's alone. A forecast is usually improved by
combining it with an independent one, and Sleeper publishes one (Rotowire's)
for free. What could NOT be done is decide the blend offline: no history of
Yahoo's projections exists anywhere -- the repository holds thirteen usable
player-weeks -- and D7 forbids assuming the weight. So the engine collects the
evidence itself:

  1. Every lineup run and waiver scan fetches Sleeper's projection for the same
     week, matches players conservatively, and appends BOTH numbers to an
     archive on the volume (`ProjectionArchive`), plus one line per run to a
     capture log, so a run that could not reach Sleeper is visible too.
  2. Every Tuesday `fit_consensus` grades both against what the players actually
     scored, choosing the blend weight leave-one-week-out so the weight is never
     scored on the week it was chosen on (D6).
  3. The weight is adopted only if the out-of-sample error beats Yahoo alone, by
     a margin, in more held-out weeks than it loses, on enough rows. Otherwise
     it is zero and every decision is what it was before this module existed.

Refit weekly on everything archived so far, so the weight follows the evidence
for the rest of the season with nobody touching it -- including back to zero if
the second source stops helping.

**What the blend is, and who it never touches.**

    blended = yahoo + clamp(w * ((sleeper - yahoo) - gap[position]), +-MAX_SHIFT)

* **Level-neutral.** `gap` is the average Sleeper-minus-Yahoo difference at the
  position, so blending moves players relative to one another and leaves a
  position's average where Yahoo put it -- on average over the population the
  gap was estimated on, before the clamp. Not exactly for any one run's players,
  and not on a Tuesday if Rotowire's Tuesday level differs from its late-week
  one (the gap is fitted on the last pre-game capture). That matters because
  most of the board stays on Yahoo's scale -- kickers, defenses, unmatched
  players, the league mean, the opponent's published total -- and a blend that
  shifted matched players' level would tilt every comparison against those.
  It also means the adoption gate cannot be passed by a level difference
  alone, only by Sleeper ranking players better.
* **Healthy players only.** A player either source flags with an injury status
  is held at Yahoo's number. Yahoo's number for an injured player is his
  HEALTHY level, which the engine discounts itself; Sleeper projects injured
  players inconsistently, sometimes near zero. Blending the two would discount
  the absence twice and could make an injured player look like a free drop.
  The fit grades the same population the blend touches, so it never vouches for
  players it cannot see.
* **Not a player the routine adjusted.** Its multipliers were judged against
  Yahoo's number; applied on top of a blend that may already contain the same
  news, they would count it twice.
* **Never a zero.** A bye, or a player Yahoo or Sleeper does not expect to see
  the field, keeps Yahoo's number; and a blend that would carry a positive
  projection to zero or below is not applied.
* **Never makes a player droppable that Yahoo alone would protect.** The drop
  guard reads the cut player at the higher of his blended and Yahoo numbers and
  the wire at the lower, and a displaced starter may be the cut only if the
  move is still an upgrade read that way (`jobs/waivers.py`). A blend can still
  surface a pickup Yahoo alone would not, and that move may carry a bench cut --
  but only of a player Yahoo's own numbers already call replaceable.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog

from fantasy_bot.crosswalk.resolver import MatchMethod, PlayerCrosswalk, PlayerIdentity
from fantasy_bot.ingest.sleeper import SKILL_POSITIONS, SleeperLine

log = structlog.get_logger(__name__)

PACIFIC = ZoneInfo("America/Los_Angeles")

# Yahoo keeps at least half of every projection. Not fitted, and on purpose: a
# weight estimated from a few hundred rows over a handful of weeks is noisy, and
# in forecast combination the estimated-optimal weight routinely does worse out
# of sample than a capped one. The fit chooses inside this bound.
MAX_WEIGHT = 0.5
WEIGHT_GRID = tuple(round(i * 0.05, 2) for i in range(int(MAX_WEIGHT / 0.05) + 1))

# The most the second source may move one player's number, in points. A safety
# bound, not a fitted constant: it caps the damage of a wrong match or a stale
# feed, which the average-error fit cannot see, while leaving every ordinary
# disagreement (Henry 14.9 vs 17.3 in Week 5) fully inside it.
MAX_SHIFT = 4.0

# The adoption gate. Rows are healthy skill player-weeks with both projections
# and a realized score; a held-out week must carry MIN_WEEK_ROWS to count as a
# vote, and a position needs MIN_POSITION_ROWS before its own gap is trusted
# over the pooled one.
MIN_ROWS = 200
MIN_WEEKS = 3
MIN_WEEK_ROWS = 20
MIN_POSITION_ROWS = 20
# The out-of-sample squared error must fall by at least this share. Below it the
# gain is inside the noise of a few hundred rows and not worth a moving part.
MIN_IMPROVEMENT = 0.01

# A fit older than this is ignored. The job refits every Tuesday; this lets one
# missed Tuesday pass without reverting, and no more.
MODEL_TTL = timedelta(days=15)

MODEL_FILE = "projection_consensus.json"
MODEL_HISTORY_FILE = "projection_consensus_history.jsonl"
ARCHIVE_FILE = "projection_archive.jsonl"
CAPTURE_LOG_FILE = "projection_captures.jsonl"


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


# --------------------------------------------------------------------------
# The fitted model, as persisted
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConsensusModel:
    weight: float = 0.0
    # adopted | insufficient | not_better | absent
    status: str = "absent"
    fitted_at: str = ""
    rows: int = 0
    weeks: tuple[int, ...] = ()
    # Position -> average Sleeper-minus-Yahoo, removed before blending.
    gaps: dict[str, float] = field(default_factory=dict)
    mse_yahoo: float | None = None
    mse_sleeper: float | None = None
    # Average projection minus actual: positive means the source projects high.
    bias_yahoo: float | None = None
    bias_sleeper: float | None = None
    # Out of sample: each held-out week scored with the weight chosen without it.
    oos_mse_yahoo: float | None = None
    oos_mse_blend: float | None = None
    held_out_wins: int = 0
    held_out_losses: int = 0
    detail: str = ""

    def fitted_time(self) -> datetime | None:
        try:
            moment = datetime.fromisoformat(self.fitted_at)
        except (TypeError, ValueError):
            return None
        return moment if moment.tzinfo else moment.replace(tzinfo=UTC)

    def effective_weight(self, now: datetime | None = None) -> float:
        """The weight decisions use: zero unless adopted, sane, and fresh (D2)."""
        if self.status != "adopted" or not _finite(self.weight) or self.weight <= 0:
            return 0.0
        fitted = self.fitted_time()
        if fitted is None or (now or datetime.now(UTC)) - fitted > MODEL_TTL:
            return 0.0
        return min(float(self.weight), MAX_WEIGHT)

    def gap(self, position: str) -> float:
        value = self.gaps.get(position, 0.0)
        return float(value) if _finite(value) else 0.0

    def describe(self, now: datetime | None = None) -> str:
        weight = self.effective_weight(now)
        if weight > 0:
            return (
                f"Yahoo moved {weight:.0%} toward Sleeper on players both list as "
                f"healthy, earned out of sample on {self.rows} player-weeks"
            )
        if self.status == "adopted":
            return "Yahoo only (the consensus fit is stale)"
        if self.detail:
            return f"Yahoo only ({self.detail})"
        if self.status == "absent":
            return "Yahoo only (no consensus fit yet)"
        return f"Yahoo only ({self.status})"


def load_model(data_dir: str | Path) -> ConsensusModel:
    """The persisted fit, or an absent one. Never raises: a missing or corrupt
    file means Yahoo alone, which is a normal state (D2) -- but a corrupt one
    says so, rather than reading as "no fit yet"."""
    path = Path(data_dir) / MODEL_FILE
    try:
        raw = json.loads(path.read_text())
        raw["weeks"] = tuple(int(w) for w in raw.get("weeks", ()))
        raw["gaps"] = {str(k): float(v) for k, v in (raw.get("gaps") or {}).items()}
        model = ConsensusModel(**raw)
        if not _finite(model.weight) or not 0 <= model.weight <= 1:
            raise ValueError(f"weight {model.weight!r}")
        if not all(math.isfinite(v) for v in model.gaps.values()):
            raise ValueError("non-finite gap")
        return model
    except FileNotFoundError:
        return ConsensusModel()
    except Exception as exc:  # noqa: BLE001 - a bad file must never cost a lineup
        log.error("consensus.model_unreadable", error=type(exc).__name__, detail=str(exc))
        return ConsensusModel(detail="the fit file is unreadable")


def save_model(data_dir: str | Path, model: ConsensusModel) -> None:
    """Atomic and durable, so a crash leaves the previous fit rather than half of
    one; and every fit is also appended to a history, so which weight was in
    force on any past date can be answered (D1)."""
    path = Path(data_dir) / MODEL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(model)
    payload["weeks"] = list(model.weeks)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".consensus-")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    if not _append_jsonl(Path(data_dir) / MODEL_HISTORY_FILE, [payload]):
        log.warning("consensus.history_write_failed")


# --------------------------------------------------------------------------
# Append-only files
# --------------------------------------------------------------------------


def _append_jsonl(path: Path, rows: list[dict]) -> bool:
    """Append rows as ONE locked write. Never raises.

    One write under an exclusive lock, so two jobs appending at once (a
    catch-up run overlapping a scheduled one) cannot interleave halves of their
    lines. And a final line left without its newline by a crash is closed first,
    so the next good row is not glued onto the torn one and lost with it.
    """
    if not rows:
        return True
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Read-write, not write-only: the torn-line check reads the last byte.
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                data = b"\n" + data
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
        finally:
            os.close(fd)  # releases the lock
        return True
    except OSError as exc:
        log.warning("consensus.append_failed", file=path.name, error=type(exc).__name__)
        return False


def _read_jsonl(path: Path) -> list[dict]:
    try:
        text = path.read_text()
    except FileNotFoundError:
        return []
    except OSError as exc:
        log.error("consensus.read_failed", file=path.name, error=type(exc).__name__)
        return []
    out: list[dict] = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            # A torn line from a crash mid-append. Skip it, keep the rest.
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


class ProjectionArchive:
    """Append-only JSONL of every pair of projections a decision saw.

    Append-only for the calibration ledger's reason: the record a fit learns
    from must not be revisable. Writes never raise -- losing a row costs a
    little evidence -- but a failed write with a live weight stops the blend
    for that run (see `prepare_consensus`), because an unrecorded blend is an
    unreproducible decision.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.path = Path(data_dir) / ARCHIVE_FILE

    def append(self, rows: list[dict]) -> bool:
        return _append_jsonl(self.path, rows)

    def rows(self) -> list[dict]:
        return _read_jsonl(self.path)


class CaptureLog:
    """One line per run that asked Sleeper: did it get an answer, and what did
    it archive. Without it, a Sleeper that was unreachable all week and a week
    that simply had nothing to grade read the same on Tuesday."""

    def __init__(self, data_dir: str | Path) -> None:
        self.path = Path(data_dir) / CAPTURE_LOG_FILE

    def append(self, row: dict) -> bool:
        return _append_jsonl(self.path, [row])

    def rows(self) -> list[dict]:
        return _read_jsonl(self.path)


# --------------------------------------------------------------------------
# Matching Yahoo players to Sleeper lines
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class YahooRef:
    """What the Yahoo pages tell us about a player, and his Yahoo projection."""

    yahoo_id: str
    name: str
    position: str
    team: str
    projection: float
    context: str  # roster | available
    injury: str = ""


def primary_position(position: str) -> str:
    """Yahoo lists multi-eligible players as "WR,TE"; the first is his own."""
    return position.split(",")[0].strip().upper() if position else ""


def match_lines(
    players: Iterable[YahooRef], lines: dict[str, SleeperLine]
) -> dict[str, tuple[SleeperLine, MatchMethod]]:
    """Yahoo id -> his Sleeper line, by `crosswalk/`'s conservative rules.

    The crosswalk is built from EVERY player in Sleeper's payload, projected or
    not, so a name is matched only when it is unique among all of them -- two
    Justin Jeffersons stay ambiguous even when Rotowire projects only one. A
    match must be unique on name+position+team, or on name+position when the
    two sources disagree on a team mid-season. And one Sleeper line may answer
    for one Yahoo player only: a line two Yahoo players resolve to is refused
    for both. Anything ambiguous is no match, and an unmatched player keeps his
    Yahoo number -- never a guess. Sleeper's player payload carries no Yahoo
    id, so names are the only join available.
    """
    crosswalk = PlayerCrosswalk(
        PlayerIdentity(
            gsis_id=line.sleeper_id,
            name=line.name,
            position=line.position,
            team=line.team,
            sleeper_id=line.sleeper_id,
        )
        for line in lines.values()
    )
    found: dict[str, tuple[SleeperLine, MatchMethod]] = {}
    for player in players:
        if primary_position(player.position) not in SKILL_POSITIONS:
            continue
        result = crosswalk.resolve_yahoo(
            yahoo_id=None,
            name=player.name,
            position=primary_position(player.position),
            team=player.team,
        )
        if result.matched and result.gsis_id in lines:
            found[player.yahoo_id] = (lines[result.gsis_id], result.method)

    claims = Counter(line.sleeper_id for line, _ in found.values())
    shared = {sid for sid, n in claims.items() if n > 1}
    if shared:
        log.warning("consensus.line_claimed_twice", sleeper_ids=sorted(shared))
    return {yid: hit for yid, hit in found.items() if hit[0].sleeper_id not in shared}


def blend(yahoo: float, other: float | None, weight: float, gap: float = 0.0) -> float:
    """Yahoo, moved `weight` of the way toward the second source's view of how
    this player differs from his position's usual gap, by at most MAX_SHIFT.

    Yahoo is returned untouched whenever either side says nothing usable: a zero
    or missing Yahoo projection is a bye or an absence that the rest of the
    engine reads as exactly that, and must keep reading; and a non-finite input
    from anywhere is no input at all.
    """
    if not (_finite(yahoo) and _finite(weight) and _finite(gap)):
        return yahoo
    if weight <= 0 or other is None or not _finite(other) or yahoo <= 0:
        return yahoo
    shift = max(-MAX_SHIFT, min(MAX_SHIFT, weight * ((other - yahoo) - gap)))
    # Removing the gap can carry a low projection to zero or below (Yahoo 1.0,
    # Sleeper 0.5, gap 1.5). Downstream, zero means a bye or no read, and a
    # negative number is nonsense; such a player keeps Yahoo's number.
    return yahoo + shift if yahoo + shift > 0 else yahoo


@dataclass(frozen=True, slots=True)
class Consensus:
    """The second opinion for one run, ready to apply."""

    weight: float = 0.0
    note: str = "Yahoo only"
    # Yahoo id -> (Sleeper's projection, the level gap for his position), for
    # the players eligible to be blended. Everyone else keeps Yahoo's number.
    other: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Yahoo id -> Sleeper's projection for everyone matched, injured or not, None
    # when Sleeper has no number for him. Read by a guard, never blended, so this
    # works at weight zero. Empty when Sleeper could not be read: no evidence.
    opinions: dict[str, float | None] = field(default_factory=dict)
    matched: int = 0
    considered: int = 0
    held: int = 0

    def projection(self, yahoo_id: str, yahoo: float) -> float:
        hit = self.other.get(yahoo_id)
        if hit is None:
            return yahoo
        return blend(yahoo, hit[0], self.weight, hit[1])

    def apply(self, projections: dict[str, float]) -> dict[str, float]:
        return {pid: self.projection(pid, value) for pid, value in projections.items()}


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Observation:
    week: int
    position: str
    yahoo: float
    sleeper: float
    actual: float
    context: str = ""


def _captured_after_game(row: dict) -> bool:
    """Whether this capture was taken on a later Pacific date than his game.

    The Sunday sweep re-captures a Thursday player three days after he played,
    and "latest capture wins" would otherwise grade that one. Neither source has
    been seen to turn a projection into an actual after the game, but the fit
    should not rest on that holding. Same-day captures are kept: every engine
    run on a game day precedes its kickoffs, London aside.
    """
    game_date = str(row.get("game_date") or "")
    try:
        captured = datetime.fromisoformat(str(row.get("captured_at"))).astimezone(PACIFIC)
    except (TypeError, ValueError):
        return False
    return bool(game_date) and captured.date().isoformat() > game_date


def observations(
    rows: Iterable[dict], results_by_week: dict[int, dict], *, season: int
) -> list[Observation]:
    """Join archived pairs to what happened.

    One observation per player-week: the LATEST capture taken no later than his
    game date, which is the one closest to kickoff. Only the population the
    blend actually touches -- players neither source flagged and the routine did
    not adjust (`held` empty), who played, with both projections positive. Both
    projections describe a player expected to play; an inactive's 0.0 is
    graded by the availability model, not here.
    """
    latest: dict[tuple[int, str], dict] = {}
    for row in rows:
        try:
            if int(row.get("season", 0)) != season:
                continue
            key = (int(row["week"]), str(row["yahoo_id"]))
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("held") or _captured_after_game(row):
            continue
        if key not in latest or str(row.get("captured_at", "")) >= str(
            latest[key].get("captured_at", "")
        ):
            latest[key] = row

    out: list[Observation] = []
    for (week, _), row in sorted(latest.items()):
        results = results_by_week.get(week)
        if not results:
            continue
        result = results.get(str(row.get("sleeper_id", "")))
        if result is None or not result.played:
            continue
        yahoo, sleeper = row.get("yahoo"), row.get("sleeper")
        if not (_finite(yahoo) and _finite(sleeper)) or yahoo <= 0 or sleeper <= 0:
            continue
        out.append(
            Observation(
                week, str(row.get("position", "")), float(yahoo), float(sleeper),
                result.points, str(row.get("context", "")),
            )
        )
    return out


def _gaps(obs: list[Observation]) -> dict[str, float]:
    """Average Sleeper-minus-Yahoo by position; the pooled average where a
    position has too few rows to trust its own."""
    if not obs:
        return {}
    pooled = sum(o.sleeper - o.yahoo for o in obs) / len(obs)
    gaps: dict[str, float] = {}
    for position in SKILL_POSITIONS:
        at = [o.sleeper - o.yahoo for o in obs if o.position == position]
        gaps[position] = sum(at) / len(at) if len(at) >= MIN_POSITION_ROWS else pooled
    return gaps


def _sse(obs: Iterable[Observation], weight: float, gaps: dict[str, float]) -> float:
    return sum(
        (blend(o.yahoo, o.sleeper, weight, gaps.get(o.position, 0.0)) - o.actual) ** 2
        for o in obs
    )


def _best_weight(obs: list[Observation], gaps: dict[str, float]) -> float:
    # Ties go to the smaller weight: the less the second source moves anything,
    # the less there is to be wrong about.
    return min(WEIGHT_GRID, key=lambda w: (round(_sse(obs, w, gaps), 9), w))


def fit_consensus(obs: list[Observation], *, now: datetime | None = None) -> ConsensusModel:
    """Choose a weight, and adopt it only if it survives being held out (D6).

    Each held-out week is scored with a weight AND gaps estimated without it.
    """
    now = now or datetime.now(UTC)
    by_week: dict[int, list[Observation]] = defaultdict(list)
    for o in obs:
        by_week[o.week].append(o)
    weeks = tuple(sorted(by_week))
    n = len(obs)
    base: dict = dict(fitted_at=now.isoformat(), rows=n, weeks=weeks)
    if n == 0:
        return ConsensusModel(status="insufficient", detail="no graded player-weeks yet", **base)

    gaps = _gaps(obs)
    base.update(
        gaps=gaps,
        mse_yahoo=round(_sse(obs, 0.0, gaps) / n, 3),
        mse_sleeper=round(sum((o.sleeper - o.actual) ** 2 for o in obs) / n, 3),
        bias_yahoo=round(sum(o.yahoo - o.actual for o in obs) / n, 3),
        bias_sleeper=round(sum(o.sleeper - o.actual for o in obs) / n, 3),
    )

    voting = [w for w in weeks if len(by_week[w]) >= MIN_WEEK_ROWS]
    oos_yahoo = oos_blend = 0.0
    wins = losses = 0
    for held in voting:
        train = [o for o in obs if o.week != held]
        train_gaps = _gaps(train)
        chosen = _best_weight(train, train_gaps)
        test = by_week[held]
        y, b = _sse(test, 0.0, train_gaps), _sse(test, chosen, train_gaps)
        oos_yahoo += y
        oos_blend += b
        wins += b < y
        losses += b > y
    held_rows = sum(len(by_week[w]) for w in voting)
    if held_rows:
        base.update(
            oos_mse_yahoo=round(oos_yahoo / held_rows, 3),
            oos_mse_blend=round(oos_blend / held_rows, 3),
        )
    base.update(held_out_wins=wins, held_out_losses=losses)

    if n < MIN_ROWS or len(voting) < MIN_WEEKS:
        return ConsensusModel(
            status="insufficient",
            detail=(
                f"evidence still accruing: {n} of {MIN_ROWS} player-weeks, "
                f"{len(voting)} of {MIN_WEEKS} weeks with {MIN_WEEK_ROWS}+"
            ),
            **base,
        )

    weight = _best_weight(obs, gaps)
    improved = oos_blend <= oos_yahoo * (1 - MIN_IMPROVEMENT)
    if weight <= 0 or not improved or wins <= losses:
        return ConsensusModel(
            status="not_better",
            detail=(
                "blending did not beat Yahoo out of sample "
                f"(held-out MSE {oos_blend / held_rows:.2f} vs {oos_yahoo / held_rows:.2f}, "
                f"{wins} weeks better, {losses} worse)"
            ),
            **base,
        )
    return ConsensusModel(weight=weight, status="adopted", detail="", **base)


# --------------------------------------------------------------------------
# The one call a job makes
# --------------------------------------------------------------------------


def prepare_consensus(
    data_dir: str | Path,
    *,
    week: int,
    players: list[YahooRef],
    job: str,
    hold: Iterable[str] = (),
    now: datetime | None = None,
) -> Consensus:
    """Fetch the second opinion, archive it, and return what to apply.

    `hold` names players the caller has already adjusted by other means (the
    routine's multipliers); they are archived but never blended.

    Never raises and never blocks a decision (D2): any failure -- Sleeper down,
    a payload that changed shape, a corrupt fit file -- returns a Yahoo-only
    `Consensus` with a note, and the run proceeds exactly as before. The archive
    is written even while the weight is zero, because accumulating that evidence
    is how a weight is ever earned. When the weight is live and the archive
    cannot be written, the blend is withheld for the run: a decision on numbers
    stored nowhere could not be reproduced (D1).
    """
    from fantasy_bot.ingest.sleeper import SleeperUnavailableError, fetch_projections, season_for

    now = now or datetime.now(UTC)
    captures = CaptureLog(data_dir)
    stamp = {"captured_at": now.isoformat(), "week": week, "job": job}
    try:
        season = season_for(now)
        stamp["season"] = season
        model = load_model(data_dir)
        weight = model.effective_weight(now)
        try:
            lines = fetch_projections(season, week)
        except SleeperUnavailableError as first:
            # One retry. A slow first response has been seen against the live
            # API with the next three answering in 0.2s, and losing a run's
            # capture loses evidence (and, once live, its blend). Bounded: two
            # requests at FETCH_DEADLINE_SECONDS each, inside every job's window.
            log.info("consensus.sleeper_retry", job=job, week=week, detail=str(first))
            lines = fetch_projections(season, week)
        matched = match_lines(players, lines)
        held_ids = set(hold)

        skill = [p for p in players if primary_position(p.position) in SKILL_POSITIONS]
        other: dict[str, tuple[float, float]] = {}
        rows: list[dict] = []
        held_count = 0
        for player in skill:
            hit = matched.get(player.yahoo_id)
            if hit is None:
                continue
            line, method = hit
            position = primary_position(player.position)
            if player.injury.strip() or line.injury_status:
                held = "injury"
            elif player.yahoo_id in held_ids:
                held = "routine"
            else:
                held = ""
            held_count += bool(held)
            gap = model.gap(position) if weight > 0 else 0.0
            if not held and line.points is not None and line.points > 0 and player.projection > 0:
                other[player.yahoo_id] = (line.points, gap)
            rows.append(
                {
                    "season": season,
                    "week": week,
                    "job": job,
                    "captured_at": now.isoformat(),
                    "context": player.context,
                    "yahoo_id": player.yahoo_id,
                    "name": player.name,
                    "position": position,
                    "yahoo": round(player.projection, 2),
                    "yahoo_injury": player.injury.strip(),
                    "sleeper_id": line.sleeper_id,
                    "sleeper": None if line.points is None else round(line.points, 2),
                    "sleeper_injury": line.injury_status,
                    "game_date": line.game_date,
                    "match": str(method),
                    "held": held,
                    "weight": weight,
                    "gap": round(gap, 4),
                }
            )

        archived = ProjectionArchive(data_dir).append(rows)
        if not archived and weight > 0:
            log.error("consensus.archive_unwritable_blend_withheld", job=job, week=week)
            captures.append({**stamp, "status": "archive_unwritable", "matched": len(matched)})
            return Consensus(
                note="Yahoo only (the projection archive could not be written, so a "
                "blend would not be reproducible)"
            )
    except SleeperUnavailableError as exc:
        log.warning("consensus.sleeper_unavailable", job=job, week=week, detail=str(exc))
        captures.append({**stamp, "status": "unavailable", "detail": str(exc)[:200]})
        return Consensus(note="Yahoo only (Sleeper unavailable this run)")
    except Exception as exc:  # noqa: BLE001 - a second opinion must never cost a decision
        log.error("consensus.failed", job=job, week=week, error=type(exc).__name__,
                  exc_info=True)
        captures.append({**stamp, "status": "failed", "detail": type(exc).__name__})
        return Consensus(note="Yahoo only (the consensus failed this run)")

    captures.append(
        {
            **stamp,
            "status": "ok" if archived else "archive_unwritable",
            "matched": len(matched),
            "considered": len(skill),
            "held": held_count,
            "blendable": len(other),
            "weight": weight,
        }
    )
    log.info(
        "consensus.prepared",
        job=job, week=week, weight=weight, status=model.status,
        matched=len(matched), skill_players=len(skill), held=held_count, blendable=len(other),
    )
    if weight > 0 and other:
        note = (
            f"{model.describe(now)}; {len(other)} of {len(skill)} skill players "
            "eligible this run"
        )
    elif weight > 0:
        note = "Yahoo only (no healthy player matched Sleeper this run)"
    else:
        note = model.describe(now)
    return Consensus(
        weight=weight,
        note=note,
        other=other,
        opinions={
            yahoo_id: hit[0].points for yahoo_id, hit in matched.items()
        },
        matched=len(matched),
        considered=len(skill),
        held=held_count,
    )
