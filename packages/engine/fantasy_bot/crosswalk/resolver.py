"""Resolve a player across Yahoo, nflverse, and Sleeper to one canonical identity.

`gsis_id` is the primary key: on the 2026 nflverse roster it is present for 100%
of active players and is unique. Yahoo IDs are present for only ~66% of startable
players, and 93% of the gap is rookies and second-year players — precisely the
group that produces mid-season breakouts and becomes the top waiver target. So a
name-based fallback is mandatory, and it must be conservative.

The governing rule (AGENTS.md, decision rules): an unmapped player is skipped and
reported. A *wrongly* mapped player silently starts the wrong body. Ambiguity is
therefore always resolved as "no match", never as a best guess.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import structlog

from fantasy_bot.crosswalk.names import normalize_name, normalize_position, normalize_team

log = structlog.get_logger(__name__)


class MatchMethod(StrEnum):
    """How a link was established, strongest first. Stored on every mapping so a
    bad decision can be traced back to the evidence that produced it."""

    YAHOO_ID = "yahoo_id"  # exact, from nflverse's own yahoo_id column
    NAME_POS_TEAM = "name_pos_team"  # unique on all three
    NAME_POS = "name_pos"  # unique on name+position; team disagreed or was absent
    UNMATCHED = "unmatched"


# Only these ever occupy a fantasy lineup slot. Punters and offensive linemen
# appear on rosters and would otherwise dilute the coverage metric.
STARTABLE_POSITIONS = frozenset({"QB", "RB", "WR", "TE", "K", "DEF"})


@dataclass(frozen=True, slots=True)
class PlayerIdentity:
    """One player, as nflverse knows them."""

    gsis_id: str
    name: str
    position: str
    team: str
    yahoo_id: str | None = None
    sleeper_id: str | None = None


@dataclass(frozen=True, slots=True)
class MatchResult:
    gsis_id: str | None
    method: MatchMethod
    detail: str = ""

    @property
    def matched(self) -> bool:
        return self.gsis_id is not None


def _blank(value: object) -> bool:
    """Sources encode missing values as '', 'NA', 'NULL', or the string 'nan'."""
    return value is None or str(value).strip() in ("", "NA", "NULL", "nan", "None")


class PlayerCrosswalk:
    """Immutable lookup built once per data refresh."""

    def __init__(self, identities: Iterable[PlayerIdentity]) -> None:
        self._by_gsis: dict[str, PlayerIdentity] = {}
        self._by_yahoo: dict[str, str] = {}
        self._by_name_pos_team: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        self._by_name_pos: dict[tuple[str, str], list[str]] = defaultdict(list)

        for identity in identities:
            if _blank(identity.gsis_id):
                continue
            self._by_gsis[identity.gsis_id] = identity

            if not _blank(identity.yahoo_id):
                # A duplicate yahoo_id would mean two players share one Yahoo
                # identity — impossible, so it signals corrupt source data.
                existing = self._by_yahoo.get(str(identity.yahoo_id))
                if existing and existing != identity.gsis_id:
                    log.warning(
                        "crosswalk.duplicate_yahoo_id",
                        yahoo_id=identity.yahoo_id,
                        gsis_ids=[existing, identity.gsis_id],
                    )
                    continue
                self._by_yahoo[str(identity.yahoo_id)] = identity.gsis_id

            name = normalize_name(identity.name)
            position = normalize_position(identity.position)
            team = normalize_team(identity.team)
            if name and position:
                self._by_name_pos_team[(name, position, team)].append(identity.gsis_id)
                self._by_name_pos[(name, position)].append(identity.gsis_id)

    def __len__(self) -> int:
        return len(self._by_gsis)

    def get(self, gsis_id: str) -> PlayerIdentity | None:
        return self._by_gsis.get(gsis_id)

    def resolve_yahoo(
        self,
        *,
        yahoo_id: str | None,
        name: str,
        position: str | None = None,
        team: str | None = None,
    ) -> MatchResult:
        """Map a Yahoo player to a gsis_id, or explain why we refused.

        Tried strongest-first. Each fallback is only accepted when it identifies
        exactly one player.
        """
        # 1. Exact ID. nflverse carries Yahoo's own id for ~66% of startables.
        if not _blank(yahoo_id):
            gsis_id = self._by_yahoo.get(str(yahoo_id))
            if gsis_id:
                return MatchResult(gsis_id, MatchMethod.YAHOO_ID)

        norm_name = normalize_name(name)
        norm_pos = normalize_position(position)
        norm_team = normalize_team(team)

        if not norm_name or not norm_pos:
            return MatchResult(
                None, MatchMethod.UNMATCHED, "insufficient identifying fields"
            )

        # 2. Name + position + team. Strongest fallback available.
        candidates = self._by_name_pos_team.get((norm_name, norm_pos, norm_team), [])
        if len(candidates) == 1:
            return MatchResult(candidates[0], MatchMethod.NAME_POS_TEAM)
        if len(candidates) > 1:
            return MatchResult(
                None,
                MatchMethod.UNMATCHED,
                f"ambiguous: {len(candidates)} players share name+position+team",
            )

        # 3. Name + position only. Covers an in-season team change where one
        #    source hasn't refreshed. Two same-named players at the same position
        #    genuinely exist (two Justin Jeffersons in 2026), so uniqueness is
        #    still required.
        candidates = self._by_name_pos.get((norm_name, norm_pos), [])
        if len(candidates) == 1:
            return MatchResult(
                candidates[0], MatchMethod.NAME_POS, f"team mismatch or missing: {norm_team!r}"
            )
        if len(candidates) > 1:
            return MatchResult(
                None,
                MatchMethod.UNMATCHED,
                f"ambiguous: {len(candidates)} players share name+position",
            )

        return MatchResult(None, MatchMethod.UNMATCHED, "no candidate found")


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Emitted after every refresh. The watchdog alerts on a regression here —
    a silent drop in coverage means the bot has gone partially blind."""

    total: int
    matched: int
    by_method: dict[str, int]
    unmatched: list[tuple[str, str, str]]  # (name, position, team)

    @property
    def rate(self) -> float:
        return self.matched / self.total if self.total else 1.0

    def format_summary(self) -> str:
        methods = ", ".join(f"{k}={v}" for k, v in sorted(self.by_method.items()))
        return (
            f"{self.matched}/{self.total} matched ({self.rate:.1%}) [{methods}]; "
            f"{len(self.unmatched)} unmatched"
        )
