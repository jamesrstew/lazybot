"""Sleeper's public projections and box scores: a second opinion on Yahoo.

Every lineup and waiver decision this engine makes rests on one number per
player, and until now that number was Yahoo's alone. A single source cannot be
checked against anything, so nothing could ever tell whether it was the weak
link. Sleeper publishes a second, independently produced projection (its
`company` field reads `rotowire`) and the realized box score, both keyed by the
same Sleeper player id, both free, both without authentication:

    GET api.sleeper.app/projections/nfl/{season}/{week}?season_type=regular&position[]=QB...
    GET api.sleeper.app/stats/nfl/{season}/{week}?season_type=regular&position[]=QB...

**Scoring is this league's, measured rather than assumed.** On 2026-10-13 every
Week 5 player on this team who played scored exactly Sleeper's `pts_half_ppr`
on Yahoo (Allen 31.5, McCaffrey 15.8, Adams 19.6, Egbuka 14.2, Henry 20.5,
Ferguson 3.4): six of six to the hundredth. So the realized points here grade
Yahoo's projection and Sleeper's on the league's own scale.

**What Sleeper's projection is NOT.** It is not conditional on playing in any
way this code can undo: `gp` reads 1.0 on every projected row (1,370 of 1,370
checked across four weeks of 2024-2026), while players listed Out are projected
inconsistently -- some at a healthy level, some near zero. Yahoo's number for an
injured player is his HEALTHY level, which the engine discounts itself. So the
two are comparable only for players neither source flags, and the consensus
never blends anyone else (`projections/consensus.py`). `injury_status` is
carried for exactly that.

**Fails closed.** An empty payload, rows for a different week or season, a
non-finite number, or a box score in which almost nobody who played carries a
points field (Sleeper omits zero-valued stats, so some missing points are
normal -- about 30% of players who appeared) all raise
`SleeperUnavailableError`, and every caller treats that as "Yahoo alone", which
is how the engine ran before this module existed (D2).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime

import httpx
import structlog

log = structlog.get_logger(__name__)

BASE = "https://api.sleeper.app"
TIMEOUT = 15.0
# Total wall-clock budget for one request, body included. httpx's timeout is per
# phase, so a server that drips bytes could otherwise hold a lineup job for as
# long as it liked. The payloads are 0.5-2 MB.
FETCH_DEADLINE_SECONDS = 25.0

# The positions both sources project on comparable scoring. Kickers and
# defenses are left out: their scoring varies most between platforms and the
# realized-points check above covered skill players only.
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")

# A box score where fewer of the players who appeared carry a points field than
# this has changed shape, not had a quiet week. About 70% do today; the gap is
# Sleeper omitting zeros. A smoke alarm, not a fitted constant.
MIN_SCORED_SHARE = 0.25


class SleeperUnavailableError(RuntimeError):
    """Sleeper could not be read, or what it sent cannot be trusted. Callers
    fall back to Yahoo alone."""


@dataclass(frozen=True, slots=True)
class SleeperLine:
    """One player as Sleeper's projection payload describes him for one week.

    Every skill player in the payload becomes a line, projected or not: the
    unprojected ones still matter as IDENTITIES, because a name is only safe
    to match when it is unique among everyone Sleeper lists, not merely among
    the few hundred Rotowire happened to project.
    """

    sleeper_id: str
    name: str
    position: str
    team: str
    points: float | None  # pts_half_ppr; None when Sleeper does not project him
    injury_status: str = ""
    game_date: str = ""  # Sleeper's `date` for his game, YYYY-MM-DD, local


@dataclass(frozen=True, slots=True)
class SleeperResult:
    """What one player actually did in one week."""

    sleeper_id: str
    points: float
    played: bool
    # Whether the row carried a points field at all. Sleeper omits zero-valued
    # stats, so a player who appeared and did nothing has none -- normal for a
    # few, a changed schema for most.
    reported: bool = True


def season_for(moment: datetime) -> int:
    """The NFL season a date belongs to. January and February games are the
    previous year's season."""
    return moment.year if moment.month >= 3 else moment.year - 1


def _number(value: object) -> float | None:
    """A finite float, or None. "NaN" and "inf" parse as floats and would pass
    straight through every comparison downstream."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _get(path: str, season: int, week: int, client: httpx.Client | None) -> list[dict]:
    params = [("season_type", "regular")] + [("position[]", p) for p in SKILL_POSITIONS]
    url = f"{BASE}/{path}/nfl/{season}/{week}"
    what = f"{path} {season} week {week}"
    deadline = time.monotonic() + FETCH_DEADLINE_SECONDS
    own = client is None
    http = httpx.Client(timeout=TIMEOUT) if own else client
    try:
        with http.stream("GET", url, params=params) as response:
            if response.status_code != 200:
                raise SleeperUnavailableError(f"{what}: HTTP {response.status_code}")
            chunks: list[bytes] = []
            for chunk in response.iter_bytes():
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    raise SleeperUnavailableError(
                        f"{what}: exceeded {FETCH_DEADLINE_SECONDS:.0f}s"
                    )
    except httpx.HTTPError as exc:
        raise SleeperUnavailableError(f"{what}: {type(exc).__name__}") from exc
    finally:
        if own:
            http.close()
    try:
        body = json.loads(b"".join(chunks))
    except ValueError as exc:
        raise SleeperUnavailableError(f"{what}: not JSON") from exc
    if not isinstance(body, list):
        raise SleeperUnavailableError(f"{what}: unexpected {type(body).__name__}")
    # Every row names its own week and season. One that names another is a
    # changed endpoint, and its numbers would be graded against the wrong games.
    for row in body:
        if not isinstance(row, dict):
            continue
        if "week" in row and _number(row.get("week")) != week:
            raise SleeperUnavailableError(f"{what}: a row is for week {row.get('week')}")
        if "season" in row and str(row.get("season")) != str(season):
            raise SleeperUnavailableError(f"{what}: a row is for season {row.get('season')}")
    return body


def parse_projections(rows: list[dict]) -> dict[str, SleeperLine]:
    """Sleeper's projection payload, keyed by Sleeper id. Every skill-position
    row with an id becomes a line; `points` is None where Sleeper does not
    project him."""
    lines: dict[str, SleeperLine] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sleeper_id = str(row.get("player_id") or "")
        player = row.get("player") or {}
        stats = row.get("stats") or {}
        if not isinstance(player, dict) or not isinstance(stats, dict):
            continue
        position = str(player.get("position") or "")
        if not sleeper_id or position not in SKILL_POSITIONS:
            continue
        name = f"{player.get('first_name') or ''} {player.get('last_name') or ''}".strip()
        lines[sleeper_id] = SleeperLine(
            sleeper_id=sleeper_id,
            name=name,
            position=position,
            team=str(row.get("team") or player.get("team") or ""),
            points=_number(stats.get("pts_half_ppr")),
            injury_status=str(player.get("injury_status") or "").strip(),
            game_date=str(row.get("date") or ""),
        )
    return lines


def parse_results(rows: list[dict]) -> dict[str, SleeperResult]:
    """Sleeper's box scores, keyed by Sleeper id.

    Played means a game played or an offensive snap taken. A row with neither is
    a player who was listed and did not appear, and his 0.0 is not a
    projection error: the players graded are the ones both sources expected to
    play, and an inactive is graded by the availability model instead.
    """
    results: dict[str, SleeperResult] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        sleeper_id = str(row.get("player_id") or "")
        stats = row.get("stats") or {}
        if not sleeper_id or not isinstance(stats, dict):
            continue
        games = _number(stats.get("gp")) or 0
        snaps = _number(stats.get("off_snp")) or 0
        points = _number(stats.get("pts_half_ppr"))
        results[sleeper_id] = SleeperResult(
            sleeper_id=sleeper_id,
            points=points or 0.0,
            played=games > 0 or snaps > 0,
            reported=points is not None,
        )
    return results


def fetch_projections(
    season: int, week: int, *, client: httpx.Client | None = None
) -> dict[str, SleeperLine]:
    lines = parse_projections(_get("projections", season, week, client))
    projected = sum(1 for line in lines.values() if line.points is not None)
    if not projected:
        # An empty 200 is indistinguishable from "Sleeper changed its shape",
        # and blending against nothing is the same as not blending, so it is
        # reported as unavailable rather than as a valid empty week.
        raise SleeperUnavailableError(f"projections {season} week {week}: none projected")
    log.info(
        "sleeper.projections_fetched", season=season, week=week,
        players=len(lines), projected=projected,
    )
    return lines


def fetch_results(
    season: int, week: int, *, client: httpx.Client | None = None
) -> dict[str, SleeperResult]:
    """A completed week's box scores. Raises rather than return a week that
    cannot be graded honestly: nobody played (wrong week, or a payload that
    lost its stats), or almost nobody who played carries a points field (a
    renamed field would otherwise grade every player at 0.0, and squared error
    against zeros rewards whichever source projects lower)."""
    results = parse_results(_get("stats", season, week, client))
    played = [r for r in results.values() if r.played]
    if not played:
        raise SleeperUnavailableError(f"stats {season} week {week}: nobody played")
    share = sum(r.reported for r in played) / len(played)
    if share < MIN_SCORED_SHARE:
        raise SleeperUnavailableError(
            f"stats {season} week {week}: only {share:.0%} of {len(played)} players "
            "who appeared carry points"
        )
    log.info(
        "sleeper.results_fetched", season=season, week=week,
        played=len(played), scored_share=round(share, 3),
    )
    return results
