"""League settings, read from Yahoo rather than assumed.

Every constant in here was previously a guess, and four of the guesses were
wrong for this league:

    waiver type    assumed FAAB budget      actually a rolling priority list
    waiver type    classified as continual  actually resets weekly on standings
    playoff teams  assumed 6                actually 8
    league teams   read "Max Teams" = 12    actually 10 teams in the league
    trade review   assumed accept/reject    actually a league vote

The playoff one silently distorted everything downstream: the season simulator
derives the win rate needed to qualify from playoff_teams / league_teams, so an
8-of-12 league has a far lower bar than a 6-of-12 one, and every waiver and
trade valuation was computed against the wrong threshold.

The team-count one is the same failure wearing different clothes, and it was
live until 2026-09-14. "Max Teams" is the league's CAPACITY. League 424242 has
a max of 12 and ten actual teams, which its league page states directly as
`varPRLeagueNumTeams: 10`. Eight playoff spots out of ten is an 80.0%
qualifying rate for an average team; out of twelve it is 66.7%. Nothing failed,
the number was simply wrong.

The waiver one invalidated a whole module. FAAB bidding is meaningless in a
league that has no budget.

So this parses settings instead of defaulting them, and `WaiverType.UNKNOWN`
exists so a page we cannot read produces a refusal rather than a plausible
default. `playoff_teams` and `league_teams` are `None` rather than defaulted for
the same reason.
"""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass, replace
from enum import StrEnum

import structlog

log = structlog.get_logger(__name__)


class WaiverType(StrEnum):
    # Yahoo's "Continual rolling list": a claim sends you to the back and you
    # stay there until claims by others move you up.
    ROLLING_PRIORITY = "rolling_priority"
    # Yahoo's "Weekly rolling list based on standings" — what league 424242
    # actually uses, read off its settings page. The order is recomputed each
    # week from the standings, so the durable cost of a claim is bounded by one
    # week rather than by the rest of the season.
    REVERSE_STANDINGS = "reverse_standings"
    # Blind bidding against a budget.
    FAAB = "faab"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class LeagueSettings:
    waiver_type: WaiverType = WaiverType.UNKNOWN
    waiver_day: str = ""
    # CAPACITY, from the settings page's "Max Teams". This is NOT how many teams
    # are in the league. League 424242 reads "Max Teams: 12" while its league
    # page reports varPRLeagueNumTeams: 10 and lists exactly ten teams, so
    # reading this field as the team count gave the simulator a twelve-team
    # league that does not exist -- and with 8 playoff spots that is the
    # difference between a 66.7% and an 80.0% qualifying rate for an average
    # team. The real count comes from the league page; see league_teams below.
    max_teams: int | None = None
    # How many teams are actually in the league. None until the league page has
    # been read. Deliberately not defaulted: the last three times this engine
    # defaulted a league constant it produced confident wrong output.
    league_teams: int | None = None
    playoff_teams: int | None = None
    # The weeks the playoffs are played, from the same "Playoffs" row. Empty when
    # the row is missing or names no weeks; never defaulted.
    playoff_weeks: tuple[int, ...] = ()
    scoring_type: str = ""
    first_scoring_week: int = 1
    trade_review: str = ""
    max_acquisitions_per_week: int | None = None  # None = no maximum

    @property
    def uses_budget(self) -> bool:
        return self.waiver_type is WaiverType.FAAB

    @property
    def priority_resets_weekly(self) -> bool:
        """True when a claim does not durably cost queue position.

        Yahoo recomputes a "weekly rolling list based on standings" from the
        standings each week, so the claim cost is bounded by one week. The
        option-value model in decide/waiver_priority assumes the continual
        variant, where position is lost until others claim past you.
        """
        return self.waiver_type is WaiverType.REVERSE_STANDINGS

    @property
    def understood(self) -> bool:
        """False when the league's shape is not fully known.

        Waiver type governs what an acquisition costs; playoff_teams and
        league_teams together govern the qualifying bar that every valuation is
        measured against. A recommendation computed with any of them missing is
        guesswork, so this refuses rather than defaulting.
        """
        return (
            self.waiver_type is not WaiverType.UNKNOWN
            and self.playoff_teams is not None
            and self.league_teams is not None
        )

    def with_team_count(self, league_teams: int | None) -> LeagueSettings:
        """Settings plus the real team count, read from the league page."""
        if league_teams is None or league_teams <= 0:
            return self
        return replace(self, league_teams=league_teams)


_LABELS = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)
_ROWS = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_MARKUP_IN_ATTR = re.compile(r"""(\w[\w-]*)=(["'])((?:(?!\2).)*?<(?:(?!\2).)*?)\2""", re.S)


def _cells(row: str) -> list[str]:
    out = []
    for cell in _LABELS.findall(row):
        text = html_lib.unescape(re.sub(r"<[^>]+>", " ", cell))
        text = re.sub(r"\s+", " ", text).strip().rstrip(":")
        if text:
            out.append(text)
    return out


def parse_league_settings(page_html: str) -> LeagueSettings:
    """Parse /f1/<league>/settings."""
    if not page_html:
        return LeagueSettings()

    cleaned = _MARKUP_IN_ATTR.sub(lambda m: f'{m.group(1)}=""', page_html)
    fields: dict[str, str] = {}
    for row in _ROWS.findall(cleaned):
        cells = _cells(row)
        if len(cells) >= 2 and len(cells[0]) < 48:
            fields.setdefault(cells[0].lower(), cells[1])

    def get(*names: str, default: str = "") -> str:
        for name in names:
            if name in fields:
                return fields[name]
        return default

    settings = LeagueSettings(
        waiver_type=_waiver_type(get("waiver type")),
        waiver_day=get("weekly waivers", "waiver time"),
        max_teams=_int_or_none(get("max teams")),
        playoff_teams=_playoff_teams(get("playoffs")),
        playoff_weeks=_playoff_weeks(get("playoffs")),
        scoring_type=get("scoring type"),
        first_scoring_week=_int(re.sub(r"\D", "", get("start scoring on")), 1),
        trade_review=get("trade review"),
        max_acquisitions_per_week=_max(get("max acquisitions per week")),
    )
    log.info(
        "league.settings_parsed",
        waiver_type=settings.waiver_type,
        playoff_teams=settings.playoff_teams,
        league_teams=settings.league_teams,
    )
    return settings


def _waiver_type(text: str) -> WaiverType:
    """Classify Yahoo's waiver-type string.

    Order matters and was previously wrong. This league's setting reads
    "Weekly rolling list based on standings", which contains both "rolling" and
    "standings"; testing "rolling" first classified it as a continual rolling
    list and made REVERSE_STANDINGS unreachable for every string Yahoo actually
    uses for it. Standings is the more specific token, so it is tested first.
    """
    lowered = text.lower()
    if not lowered:
        return WaiverType.UNKNOWN
    if "budget" in lowered or "faab" in lowered or "bid" in lowered:
        return WaiverType.FAAB
    if "standings" in lowered or "reverse" in lowered:
        return WaiverType.REVERSE_STANDINGS
    if "rolling" in lowered:
        return WaiverType.ROLLING_PRIORITY
    return WaiverType.UNKNOWN


def _playoff_teams(text: str) -> int | None:
    """'8 teams - Week 15, 16 and 17' -> 8. None when the row is missing.

    Previously defaulted to 6, which is how "assumed 6 playoff teams; it is 8"
    shipped silently: SeasonState derives the qualifying bar from
    playoff_teams / league_teams, so a wrong default distorts every valuation
    without ever failing.
    """
    match = re.search(r"(\d+)\s*teams?", text, re.I)
    return int(match.group(1)) if match else None


def _playoff_weeks(text: str) -> tuple[int, ...]:
    """'8 teams - Week 15, 16 and 17' -> (15, 16, 17). Empty when no weeks."""
    _, found, weeks = text.partition("Week")
    if not found:
        _, found, weeks = text.lower().partition("week")
    return tuple(int(w) for w in re.findall(r"\d+", weeks)) if found else ()


def _int_or_none(text: str) -> int | None:
    digits = re.sub(r"\D", "", text or "")
    return int(digits) if digits else None


def _int(text: str, default: int) -> int:
    digits = re.sub(r"\D", "", text or "")
    return int(digits) if digits else default


def _max(text: str) -> int | None:
    if not text or "no maximum" in text.lower():
        return None
    return _int(text, 0) or None
