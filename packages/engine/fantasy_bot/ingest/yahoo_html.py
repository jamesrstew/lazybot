"""Parse Yahoo's fantasy web pages.

Yahoo's API is unavailable — both `fspt-r` and `fspt-w` return `invalid_scope`,
and access now requires a human-reviewed application. An authenticated browser
session can still fetch the ordinary web pages, so the roster is read by parsing
HTML.

Written against a real authenticated page for league 424242, not against guessed
markup. The selectors and what breaks if Yahoo changes them:

  `data-ys-playerid`   Yahoo's own player id, on the player anchor. The most
                       stable thing on the page — it is a data attribute Yahoo's
                       own JavaScript depends on, so it is unlikely to churn.
                       Losing it means falling back to name matching, which the
                       crosswalk deliberately refuses to do when ambiguous.
  `data-pos`           The roster SLOT (QB, W/R/T, BN, IR), not the player's
                       position. Slot and position differ and the distinction
                       matters for lineup legality.
  `title=` on the name anchor  Full player name, already unescaped by Yahoo.
                       Preferred over the anchor's inner text, which carries
                       injury superscripts.
  `LAC - QB` span      Team and eligible position. Split on " - ".

Every function returns partial results rather than raising: Yahoo changes markup
without notice, and a parser crash on a Sunday morning must not take down the
lineup job. A caller seeing an empty roster should treat it as a parse failure,
never as a team with no players — `parse_roster` returning [] and a real bye week
look identical otherwise.
"""

from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import structlog

log = structlog.get_logger(__name__)

# Slots that are not active lineup positions.
BENCH_SLOTS = frozenset({"BN", "IR", "IL"})

# The injured-reserve slots specifically. They do NOT consume an active roster
# spot, so anything counting the roster has to hold them apart from the bench —
# a filled IR slot makes the roster table one row longer without changing what
# the team may start.
IR_SLOTS = frozenset({"IR", "IL"})
# Players outside the IR slots this league allows: 9 starters and 5 bench.
ACTIVE_ROSTER_SIZE = 14


# Yahoo embeds an AccuWeather forecast as a complete HTML table inside a title=
# attribute, and that string contains its own <tr> and </tr>. Any row splitting
# done before stripping it is wrong in both directions: matching to </tr>
# truncates the row, and splitting on <tr> invents extra ones.
#
# The failure was position-dependent and therefore very easy to miss. Only
# players in OUTDOOR games carry a weather tooltip, so Josh Allen's row (Buffalo)
# lost its projection while Justin Herbert's (SoFi, a dome) parsed perfectly.
# The result looked like "one odd row" rather than a systematic bug.
# Matches ANY attribute whose value contains markup, in either quote style.
# Yahoo puts the forecast in `data-tooltip`, not `title` — an earlier version of
# this stripped only title= and therefore did nothing at all.
_MARKUP_IN_ATTR = re.compile(r"""(\w[\w-]*)=(["'])((?:(?!\2).)*?<(?:(?!\2).)*?)\2""", re.S)
_ROW_SPLIT = re.compile(r"<tr[\s>]", re.I)
_PLAYER_ID = re.compile(r'data-ys-playerid="(\d+)"')
_SLOT = re.compile(r'data-pos="([^"]+)"')
_NAME = re.compile(r'class="Nowrap name F-link playernote"[^>]*title="([^"]+)"')
_TEAM_POS = re.compile(r'<span class="Fz-xxs">\s*([A-Za-z]{2,3})\s*-\s*([A-Za-z/]+)\s*</span>')
# The designation sits in an INNER span on every player row Yahoo renders:
#   <span class="ysf-player-status Nowrap F-injury Fz-xxs">
#     <span class="Pstart-sm" title="IR" alt="IR">IR</span></span>
# The first version expected the text directly after the outer span and so
# matched no player row ever -- every designation on every page read as "",
# from launch until 2026-10-14, while Reed, Pierce and Price sat on the bench on
# IR with both IR slots empty. Only the page's status LEGEND puts the code
# directly inside F-injury, which is why the pattern looked right. The inner
# span is optional so both shapes parse. Codes run past three letters
# (SUSP, IR-R, NFI-R, PUP-R).
_INJURY = re.compile(
    r'class="[^"]*F-injury[^"]*"[^>]*>\s*(?:<span[^>]*>\s*)?([A-Za-z][A-Za-z0-9-]{0,9})\s*<'
)


def _injury(row: str, yahoo_id: str) -> str:
    """The row's designation code, upper-cased, or "".

    Only a designated player's row carries an F-injury element at all (checked
    on every captured page), so a row that has one and yields no code is the
    parser going blind again -- the state it was in, silently, for a month.
    That is logged at ERROR where it happens, because downstream it looks
    exactly like a healthy player.
    """
    matches = _INJURY.findall(row)
    if len(matches) > 1:
        # One player, one status. Two means something else in the row -- the
        # status legend, say -- now looks like a designation, and since the
        # legend's codes map to Out, a misread would bench a healthy player.
        log.error("yahoo_html.injury_ambiguous", yahoo_id=yahoo_id, codes=matches)
    if matches:
        return matches[0].strip().upper()
    if "F-injury" in row:
        log.error("yahoo_html.injury_unreadable", yahoo_id=yahoo_id)
    return ""
# Yahoo's own marker for a slot with nobody in it. Measured against the live
# league on 2026-10-13, an unfilled TE slot: the row keeps its `data-pos` but has
# no player id, a `--empty--` silhouette, and `<div class="... emptyplayer ...">
# <span>(Empty)</span>`. Matching the class rather than the absence of an id is
# the point -- a row that merely failed to parse must not read as "empty".
_EMPTY_PLAYER = re.compile(r'class="[^"]*\bemptyplayer\b[^"]*"')


def _split_rows(page_html: str) -> list[str]:
    """Table rows, with attribute-embedded markup stripped first.

    Stripping only title attributes that actually CONTAIN markup keeps the
    player-name titles, which never do.
    """
    cleaned = _MARKUP_IN_ATTR.sub(lambda m: f'{m.group(1)}=""', page_html)
    parts = _ROW_SPLIT.split(cleaned)
    return parts[1:] if len(parts) > 1 else []


@dataclass(frozen=True, slots=True)
class ParsedPlayer:
    yahoo_id: str
    name: str
    slot: str
    team: str = ""
    position: str = ""
    injury: str = ""

    @property
    def is_starter(self) -> bool:
        return self.slot not in BENCH_SLOTS


@dataclass(frozen=True, slots=True)
class ParsedRoster:
    players: list[ParsedPlayer]
    # False when the page did not look like a roster page at all, so a caller can
    # distinguish a parse failure from a genuinely empty result.
    parsed: bool
    # Slot codes of rows Yahoo positively marks `(Empty)`, one entry per slot.
    # A player dropped and not replaced, or a lineup set short, leaves one.
    empty_slots: list[str] = field(default_factory=list)

    @property
    def starters(self) -> list[ParsedPlayer]:
        return [p for p in self.players if p.is_starter]

    @property
    def bench(self) -> list[ParsedPlayer]:
        return [p for p in self.players if not p.is_starter]

    @property
    def empty_starting_slots(self) -> list[str]:
        return [slot for slot in self.empty_slots if slot not in BENCH_SLOTS]


def parse_roster(page_html: str) -> ParsedRoster:
    """Extract the roster from a team page."""
    if not page_html or "data-ys-playerid" not in page_html:
        log.warning("yahoo_html.no_player_markup", bytes=len(page_html or ""))
        return ParsedRoster([], parsed=False)

    players: list[ParsedPlayer] = []
    empty_slots: list[str] = []
    seen: set[str] = set()

    for row in _split_rows(page_html):
        id_match = _PLAYER_ID.search(row)
        if id_match is None:
            slot_match = _SLOT.search(row)
            if slot_match and _EMPTY_PLAYER.search(row):
                empty_slots.append(slot_match.group(1).strip())
            continue
        yahoo_id = id_match.group(1)
        # A player id appears several times per row (anchor, note link, video).
        if yahoo_id in seen:
            continue

        name_match = _NAME.search(row)
        if name_match is None:
            log.warning("yahoo_html.row_without_name", yahoo_id=yahoo_id)
            continue

        slot_match = _SLOT.search(row)
        team_pos = _TEAM_POS.search(row)
        injury = _injury(row, yahoo_id)

        seen.add(yahoo_id)
        players.append(
            ParsedPlayer(
                yahoo_id=yahoo_id,
                name=html_lib.unescape(name_match.group(1)).strip(),
                slot=slot_match.group(1).strip() if slot_match else "",
                team=team_pos.group(1).strip() if team_pos else "",
                position=team_pos.group(2).strip() if team_pos else "",
                injury=injury,
            )
        )

    log.info("yahoo_html.roster_parsed", players=len(players), empty_slots=empty_slots)
    return ParsedRoster(players, parsed=True, empty_slots=empty_slots)


_WAIVER_PRIORITY = re.compile(r"[Ww]aiver [Pp]riority:?\s*(\d{1,2})")


def parse_waiver_priority(page_html: str) -> int | None:
    """Waiver position from a team page, e.g. 'Waiver Priority: 5th'.

    None when absent — a league with no waiver order, or a page we could not
    read. Callers must not default it to a number; the whole claim decision
    turns on it.
    """
    match = _WAIVER_PRIORITY.search(page_html or "")
    return int(match.group(1)) if match else None


# Team page, league 424242. Yahoo renders the place marker TWO ways and the
# difference is not cosmetic — it cost a Tuesday's waiver scan.
#
#   2026-09-14, 0-0-0 and 4th:
#     <span class="Fw-b Fz-xxl">0-0-0</span>
#     <em class="Block F-shade Fz-xs">(4<sup>th</sup> Place)</em>
#
#   2026-09-22, 1-0-0 and 1st:
#     <span class="Fw-b Fz-xxl">1-0-0</span>
#     <em class="Block F-shade Fz-xs">1<sup>st</sup> Place</em>
#
# No parentheses in the second. The original regex REQUIRED them, because it
# was fitted to a capture taken while the team sat mid-table — so the parser
# worked until the team reached a position Yahoo formats differently, then
# returned None, and `run_waiver_scan` correctly refused to value anything
# without a record. Loudly, which is the one good thing about it: CRITICAL
# alert, failed breadcrumb, nothing guessed.
#
# The parens are optional now. The anchor that matters was never them — it is
# `<sup>xx</sup> Place` following a W-L-T, which is what keeps this off the
# score ranges in the medals table above it. "0-0-0" alone is not distinctive
# on a Yahoo page.
_TEAM_RECORD = re.compile(
    r"(\d{1,2})-(\d{1,2})-(\d{1,2})\s*</span>\s*"
    r"<em[^>]*>\s*\(?\s*(\d{1,2})<sup>[a-z]{2}</sup>\s*Place\)?"
)

# Team page: "You have used <span>0</span> of <span>2</span> IR positions".
_IR_USAGE = re.compile(
    r"You have used\s*<span[^>]*>(\d+)</span>\s*of\s*<span[^>]*>(\d+)</span>\s*IR positions"
)


@dataclass(frozen=True, slots=True)
class TeamRecord:
    """Record and standing, read off the team page rather than assumed.

    The waiver job previously hardcoded 0-0 with the comment "assume even until
    standings are parsed". That is not a neutral assumption: an even record sits
    at the steepest part of the playoff-odds curve, so it prices every upgrade at
    close to the maximum the model can produce. Measured at Week 9 on a +2.0
    point add held four weeks, 0-0 reports +3.50pp where a real 5-3 team gets
    +0.64pp and a real 7-1 team gets +0.00pp.
    """

    wins: int
    losses: int
    ties: int
    place: int

    @property
    def games_played(self) -> int:
        return self.wins + self.losses + self.ties


def parse_team_record(page_html: str) -> TeamRecord | None:
    """W-L-T and league place from a team page.

    None when the page does not carry it. Callers must treat that as "unknown"
    and say so, never as 0-0.
    """
    match = _TEAM_RECORD.search(page_html or "")
    if match is None:
        return None
    return TeamRecord(
        wins=int(match.group(1)),
        losses=int(match.group(2)),
        ties=int(match.group(3)),
        place=int(match.group(4)),
    )


def parse_ir_usage(page_html: str) -> tuple[int, int] | None:
    """(used, total) IR slots, from the team page. None when absent.

    STRATEGY.md holds that both IR slots should almost always be full, and this
    is the only place Yahoo states how many are actually in use.
    """
    match = _IR_USAGE.search(page_html or "")
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


# League page SmartAd block, verbatim:
#   "varPRLeagueNumTeams" : 10,
# This is the number of teams IN the league. It is NOT the same as the settings
# page's "Max Teams: 12", which is the league's capacity -- reading that field
# was giving the simulator a 12-team league that does not exist.
_NUM_TEAMS = re.compile(r'"varPRLeagueNumTeams"\s*:\s*(\d{1,2})')

# Matchup list on the league page. Each side is "<name>|<W>-<L>-<T>" followed by
# a live score and a projected total.
# The league page after tag-stripping, live on 2026-09-22:
#
#   |Lazy Sunday Legends|1-0-0 | 1st|0.00|113.84|vs|0.00|98.61|Avery's Adequate…
#
# The standing Yahoo now appends to the record ("| 1st") contains a LITERAL
# pipe, which lands in the same stream as the pipes this parser substitutes for
# tags. `_MATCHUP_SIDE` required the totals to follow the W-L-T immediately, so
# every LEFT-hand team stopped matching while every right-hand one kept working
# — `teams_seen=5` of 10, exactly one per matchup, with no error anywhere.
#
# Two consequences, both silent and both wrong in the same direction: the league
# scoring mean was computed from half the league, and `find(my_team)` returned
# None because this team is on the left of its own matchup. The mean feeds win
# probability, which feeds every `odds_gain`, which is what decides whether a
# claim clears its bar — so the waiver scan was ranking against a league that
# did not exist.
#
# The optional group absorbs the standing when present and costs nothing when
# it is not. It is non-capturing, so the group numbering the callers index by
# is unchanged.
_MATCHUP_SIDE = re.compile(
    r"\|([^|]{2,45}?)\|\s*(\d{1,2})-(\d{1,2})-(\d{1,2})\s*"
    r"(?:\|\s*\d{1,2}(?:st|nd|rd|th)\b[^|]{0,8})?\|([\d.]+)\|([\d.]+)\|"
)
# The right-hand form survived the change by accident — it ends at the W-L-T,
# and `\s*\|` happens to match the " |" that opens the standing. Made explicit
# rather than left to luck, since the next thing Yahoo appends may not start
# with a pipe.
_MATCHUP_SIDE_RIGHT = re.compile(
    r"\|([\d.]+)\|([\d.]+)\|([^|]{2,45}?)\|\s*(\d{1,2})-(\d{1,2})-(\d{1,2})\s*"
    r"(?:\|\s*\d{1,2}(?:st|nd|rd|th)\b[^|]{0,8})?(?:\||$)"
)


@dataclass(frozen=True, slots=True)
class LeagueTeam:
    name: str
    wins: int
    losses: int
    ties: int
    projected: float


# No fantasy team in this format projects anywhere near this in one week; a
# number above it is a season figure or a misparse.
MAX_WEEK_TOTAL = 220.0


@dataclass(frozen=True, slots=True)
class ParsedLeagueWeek:
    """Every team the league page shows for one week.

    Exists to supply a real league scoring mean. The waiver job used to pass
    `league_mean=snapshot.projected_total` -- my own projected total as the
    opponent's expected score -- which pins weekly win probability near 50% by
    construction and prices every upgrade at the point of maximum sensitivity.
    Read live on 2026-09-14: the league's mean was 103.48 while this team
    projected 106.64, so the assumption was wrong by +3.16 points that week.
    """

    teams: tuple[LeagueTeam, ...] = ()
    num_teams: int | None = None

    @property
    def mean_projected(self) -> float | None:
        """Over teams whose total is plausible for ONE week. A season figure
        read in its place (see `parse_league_week`) is left out, not averaged
        in; None when no team is left."""
        plausible = [t.projected for t in self.teams if 0 < t.projected <= MAX_WEEK_TOTAL]
        if len(plausible) < len(self.teams):
            log.error(
                "yahoo_html.implausible_team_totals",
                totals=sorted(
                    t.projected for t in self.teams
                    if not 0 < t.projected <= MAX_WEEK_TOTAL
                ),
            )
        if not plausible:
            return None
        return sum(plausible) / len(plausible)

    @property
    def sd_projected(self) -> float | None:
        """Spread of TEAM strength, which is not the spread of a weekly score.

        Kept distinct because conflating the two is a live bug elsewhere: a
        lineup's week-to-week sd is ~24 points, while the cross-team spread of
        projected totals measured 3.23. Anything scaled by "how much better than
        average a good team is" needs this number, not the weekly one.
        """
        if len(self.teams) < 2:
            return None
        mean = self.mean_projected or 0.0
        var = sum((t.projected - mean) ** 2 for t in self.teams) / len(self.teams)
        return var**0.5

    def find(self, team_name: str) -> LeagueTeam | None:
        for team in self.teams:
            if team.name == team_name:
                return team
        return None


def parse_league_week(page_html: str) -> ParsedLeagueWeek:
    """Teams, records and projected totals from the league page."""
    if not page_html:
        return ParsedLeagueWeek()

    stripped = re.sub(r"<script.*?</script>", "", page_html, flags=re.S)
    text = html_lib.unescape(re.sub(r"<[^>]+>", "|", stripped))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\|( \|)+", "|", text)
    text = re.sub(r"\|+", "|", text)

    # The matchups block only. The standings table below it has the same
    # `|name|W-L-T|number|number|` shape -- PF and PA -- and the left-hand
    # pattern matched it first for every team on the RIGHT of a matchup, so
    # five of ten teams carried their season points-against as this week's
    # projection. Invisible in Week 2, when PA was one game's score; by Week 6
    # it read 416 to 469 and put the league mean at 277 against a real 103,
    # which priced every waiver move at zero.
    start = text.find("View Matchup")
    if start >= 0:
        end = text.find("Current Standings", start)
        text = text[start: end if end > 0 else None]

    found: dict[str, LeagueTeam] = {}
    for m in _MATCHUP_SIDE.finditer(text):
        name = m.group(1).strip()
        found.setdefault(
            name,
            LeagueTeam(name, int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(6))),
        )
    for m in _MATCHUP_SIDE_RIGHT.finditer(text):
        name = m.group(3).strip()
        found.setdefault(
            name,
            LeagueTeam(name, int(m.group(4)), int(m.group(5)), int(m.group(6)), float(m.group(2))),
        )

    num = _NUM_TEAMS.search(page_html)
    parsed = ParsedLeagueWeek(
        teams=tuple(found.values()),
        num_teams=int(num.group(1)) if num else None,
    )
    log.info(
        "yahoo_html.league_week_parsed",
        teams_seen=len(parsed.teams),
        num_teams=parsed.num_teams,
        mean_projected=round(parsed.mean_projected or 0.0, 2),
    )
    return parsed


@dataclass(frozen=True, slots=True)
class ParsedLeague:
    league_id: str = ""
    league_name: str = ""
    team_name: str = ""
    week: int | None = None


def parse_league_meta(page_html: str) -> ParsedLeague:
    """Pull league and team identity off any authenticated fantasy page."""
    if not page_html:
        return ParsedLeague()

    def first(pattern: str) -> str:
        m = re.search(pattern, page_html)
        return html_lib.unescape(m.group(1)).strip() if m else ""

    week_text = first(r"<title>[^<]*Week (\d+)")
    return ParsedLeague(
        league_id=first(r"/f1/(\d+)"),
        league_name=first(r"<title>([^|<]+?)\s*-"),
        # From the <title>, which names the team whose page this IS. The site
        # chrome prints the logged-in user's team name on every page, so any
        # body-text match identifies the viewer rather than the page.
        team_name=first(r"<title>[^<]*?-\s*([^|<]+?)\s*\|"),
        week=int(week_text) if week_text.isdigit() else None,
    )


# ---------------------------------------------------------------------------
# Matchup and projections
# ---------------------------------------------------------------------------
#
# Yahoo's own projections are server-rendered on the matchup page, which matters
# more than it sounds: the ranked gap list had "an external consensus projection"
# as the single highest-value missing input, worth ~1.2pp of win probability per
# projected point. Yahoo's number IS a consensus projection, and it is already
# in a page we can fetch.
#
# Two different shapes on the same page:
#
#   Team totals live in a JavaScript config object as
#   `"varPRCurrTeamWeekProjectedPts" : 106.58`. Semantically labeled and stable
#   to parse — far better than positional table scraping.
#
#   Per-player projections live in a table cell carrying the classes
#   `Alt Ta-end F-shade Va-top`, keyed to the player id in the same row.
#
# **Do not parse rosters from the matchup page.** The two teams are INTERLEAVED
# there: Yahoo renders side-by-side rows each containing one player from each
# team, so on a real page Herbert (mine) appeared at byte 928k, McCaffrey
# (theirs) at 931k, Henry (theirs) at 936k, and Chase (mine) at 944k. A
# row-based parser silently returns a mixture of both rosters, which would mean
# optimizing a lineup built partly from the opponent's players — wrong, and
# invisible.
#
# Rosters are therefore read from each team's OWN page (`/f1/<league>/<team_id>`),
# where there is exactly one team and no ambiguity. The matchup page is used only
# for the two cleanly-labeled team totals. `parse_matchup` enforces this by
# returning totals only.

# Yahoo exposes the two projected team totals in a JavaScript object.
# `varPRCurrTeamWeekProjectedPts` is the LOGGED-IN USER'S team and is correct.
#
# An earlier version of this comment claimed the labels were inverted. They are
# not. What was actually wrong was the team id: this league's owner is team 9,
# and team 1 belongs to another manager. Because Yahoo prints the logged-in
# user's team name in the site chrome of EVERY page, checking `"<my team
# name>" in html` returned True on a stranger's roster page.
#
# The lesson is the one worth keeping: a reconciliation check failed, and the
# first explanation reached for was "the data source is mislabeled" rather than
# "my assumption about which team this is might be wrong." Identify the team from
# the page <title>, which names the team whose page it actually is, and keep
# computing totals by summing starters — that sum is what exposed the error.
_TOTAL_A = re.compile(r'"varPRCurrTeamWeekProjectedPts"\s*:\s*([\d.]+)')
_TOTAL_B = re.compile(r'"varPROppTeamWeekProjectedPts"\s*:\s*([\d.]+)')
_PROJ_CELL = re.compile(r'class="Alt Ta-end F-shade Va-top"[^>]*>\s*<div[^>]*>\s*([\d.]+)\s*<')


@dataclass(frozen=True, slots=True)
class ParsedMatchup:
    """The two published totals, UNLABELED.

    Deliberately not named my/opponent: the page's own labels are inverted (see
    above). Which is which must be settled by summing each team's starters.
    """

    published_totals: tuple[float, ...] = ()

    @property
    def complete(self) -> bool:
        return len(self.published_totals) == 2

    def matches_either(self, total: float, *, tolerance: float = 0.5) -> bool:
        return any(abs(total - t) <= tolerance for t in self.published_totals)


def parse_matchup(page_html: str) -> ParsedMatchup:
    """The two projected team totals from a matchup page.

    Totals only, on purpose. Both rosters are interleaved on this page and any
    per-player parse of it risks attributing opponent players to us.
    """
    if not page_html:
        return ParsedMatchup()
    a = _TOTAL_A.search(page_html)
    b = _TOTAL_B.search(page_html)
    result = ParsedMatchup(
        published_totals=tuple(
            float(m.group(1)) for m in (a, b) if m is not None
        ),
    )
    log.info("yahoo_html.matchup_parsed", complete=result.complete)
    return result


# Points appear two ways depending on the page: bare in a div on a team page,
# and wrapped in a bold span on the players listing. Matching only the first
# form silently returned 0.00 for every free agent.
_POINTS_DIV = re.compile(r"<div\s*>(?:<span[^>]*>)?(-?[\d]+\.[\d]{2})(?:</span>)?</div>")

# A roster table's columns, in the order Yahoo renders them:
#
#   Pos | Edit | Player | Bye | **Fan Pts** | **Proj Pts** | % Start | % Ros | stats...
#
# Identical across all three roster tables (offense, kickers, defense), verified
# against a live page for weeks 2 and 3.
#
# **Fan Pts comes BEFORE Proj Pts, and that ordering is a trap.** Reading
# whichever number happens to come first in the row works only while Fan Pts is
# still an en dash — that is, only before the player's game has kicked off.
#
# What the previous implementation actually did, measured rather than assumed:
# it paired the row's player ids against the row's two-decimal numbers and
# skipped the row when the counts disagreed. So a played row — two numbers, one
# id — was DROPPED, not mislabeled. Running that code against the played fixture
# returns 0 projections and skips all 14 rows, against 14 and 0 for an unplayed
# page.
#
# That is a failure, just a loud one rather than a silent one, and it was about
# to fire: Josh Allen plays Thursday in week 2, so the Friday lineup job would
# have found his row dropped, failed `every_starter_projected`, and refused to
# recommend a lineup at all. Every Friday and Sunday job from the first
# Thursday-night game onward.
#
# (An earlier version of this comment claimed the old code returned realized
# scores labeled as projections. It did not, and the claim was never checked
# against the old code. The distinction matters: a silent wrong number and a
# dropped row call for different fixes, and in a module whose defense against
# repeat parse failures IS this comment record, a comment describing a bug that
# never existed is worse than no comment.)
#
# Either way the fix is the same: identify the two columns by markup, never by
# position among the numbers. Yahoo puts a `pts` class on the Fan Pts cell and
# nothing equivalent on any other, and the projection is the cell immediately
# after it. The Bye Week cell is immediately BEFORE it, which is how a player on
# a bye is told apart from one whose game has not been scored yet.
_PTS_CELL_CLASS = re.compile(r'class="[^"]*\bpts\b[^"]*"')
_TD = re.compile(r"<td[^>]*>.*?</td>", re.S)
_SPACER_CELL = re.compile(r'class="[^"]*\bSpacer\b[^"]*"')
_TAGS = re.compile(r"<[^>]+>")
_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")
# Present on team pages, absent from the free-agent listing, which shows one
# selected stat and no projection beside it.
_PROJECTED_HEADER = re.compile(r'<th[^>]*title="Projected Points"')


def _cell_text(cell: str) -> str:
    return html_lib.unescape(_TAGS.sub("", cell)).strip()


def _cell_number(cell: str) -> float | None:
    """The number in a table cell, or None when it holds a placeholder.

    Yahoo renders an en dash (`&#8211;`) for a stat that does not exist yet — a
    game not played, a category the position cannot record. None and 0.0 are
    different facts and conflating them is what would turn "has not played" into
    "scored nothing."
    """
    text = _cell_text(cell)
    return float(text) if _NUMERIC.match(text) else None


@dataclass(frozen=True, slots=True)
class PlayerPoints:
    """One player's two numbers for one week, read from their own columns."""

    # None until the player's game has been scored. Never defaulted to 0.0.
    actual: float | None = None
    projected: float | None = None
    # True when the player recorded at least one counting stat. None when the
    # week has not been scored, so "did not play" is never inferred from silence.
    played: bool | None = None
    # The week this player's NFL team is on bye. None when the cell is unreadable.
    bye_week: int | None = None

    @property
    def scored(self) -> bool:
        return self.actual is not None

    def on_bye(self, week: int) -> bool:
        return self.bye_week == week


def parse_player_points(page_html: str) -> dict[str, PlayerPoints]:
    """yahoo_id -> that player's actual and projected points, from a team page.

    Works off the `pts` class rather than column counting, so it is unaffected by
    Yahoo adding a column and — more importantly — by whether the games have been
    played. A page for an unplayed week yields `actual=None` for everyone, which
    is the correct answer, not a parse failure.

    `played` is inferred from the counting-stat cells: a player who took a snap
    has numbers in them, one who did not has en dashes all the way across. It
    stays None whenever the week is unscored, because a row of dashes before
    kickoff means "not yet", not "did not play".
    """
    if not _PROJECTED_HEADER.search(page_html or ""):
        # The free-agent listing has a `pts` column too, but it holds whichever
        # single stat is selected and there is no projection beside it. Reading
        # this function's column pair off that page returns the player's RANK as
        # his projection, so refuse rather than return a plausible number.
        log.warning("yahoo_html.not_a_roster_page", bytes=len(page_html or ""))
        return {}

    points: dict[str, PlayerPoints] = {}

    for row in _split_rows(page_html or ""):
        id_match = _PLAYER_ID.search(row)
        if id_match is None or _NAME.search(row) is None:
            continue
        yahoo_id = id_match.group(1)
        if yahoo_id in points:
            continue

        cells = _TD.findall(row)
        index = next(
            (i for i, cell in enumerate(cells) if _PTS_CELL_CLASS.search(cell.split(">", 1)[0])),
            None,
        )
        if index is None:
            continue

        actual = _cell_number(cells[index])
        projected = _cell_number(cells[index + 1]) if index + 1 < len(cells) else None
        # The Bye Week cell sits immediately before Fan Pts. It is the only way
        # to tell "this player has no game this week" from "this player's game
        # has not been scored yet" — both render an en dash in Fan Pts forever.
        bye = _cell_number(cells[index - 1]) if index >= 1 else None

        # Everything past the projection except the percentage columns and the
        # trailing spacer. Shared by all three roster tables, whose stat columns
        # differ entirely (receptions, field goals, sacks) but whose layout up to
        # this point does not.
        stats = [
            cell
            for cell in cells[index + 2 :]
            if not _SPACER_CELL.search(cell.split(">", 1)[0])
            and not _cell_text(cell).endswith("%")
            and _cell_text(cell)
        ]
        played: bool | None = None
        # An empty or malformed stat slice is unknown, even when points are
        # positive. Numeric cells and Yahoo's dash placeholders are readable;
        # a legitimate inactive row consists entirely of placeholders.
        stats_readable = bool(stats) and all(
            _cell_number(cell) is not None or _cell_text(cell) in {"-", "–", "—"} for cell in stats
        )
        if actual is not None and stats_readable:
            played = actual != 0.0 or any(_cell_number(cell) is not None for cell in stats)

        points[yahoo_id] = PlayerPoints(
            actual=actual,
            projected=projected,
            played=played,
            bye_week=int(bye) if bye is not None else None,
        )

    log.info(
        "yahoo_html.player_points_parsed",
        players=len(points),
        scored=sum(p.scored for p in points.values()),
    )
    return points


def parse_projections(page_html: str, *, keep_ids: set[str] | None = None) -> dict[str, float]:
    """yahoo_id -> projected points, parsed from a team page.

    Reads the labeled Proj Pts column when the page has one. Only a page without
    it — the free-agent listing, which shows a single selected stat — falls back
    to pairing player ids against the numbers in their row, and that fallback is
    used only when the counts match, so its failure mode is "missing projections"
    rather than "somebody else's number attached to my player".

    Pass `keep_ids` (the yahoo_ids from your OWN team page) to keep only your
    players. Always verify the kept values sum to Yahoo's published team total —
    that check is what proves the read was right.
    """
    if _PROJECTED_HEADER.search(page_html or ""):
        return {
            yahoo_id: p.projected
            for yahoo_id, p in parse_player_points(page_html).items()
            if p.projected is not None and (keep_ids is None or yahoo_id in keep_ids)
        }

    projections: dict[str, float] = {}
    skipped = 0

    for row in _split_rows(page_html or ""):
        ids = list(dict.fromkeys(_PLAYER_ID.findall(row)))
        numbers = _POINTS_DIV.findall(row)
        if not ids:
            continue
        if len(ids) != len(numbers):
            skipped += 1
            continue
        for yahoo_id, value in zip(ids, numbers, strict=True):
            if keep_ids is None or yahoo_id in keep_ids:
                projections.setdefault(yahoo_id, float(value))

    if skipped:
        log.info("yahoo_html.projection_rows_skipped", rows=skipped)
    return projections


def team_total(projections: dict[str, float], starter_ids: list[str]) -> float:
    """Authoritative projected total: the sum of that team's own starters.

    Computed rather than read, because Yahoo's published labels are inverted.
    """
    return sum(projections.get(pid, 0.0) for pid in starter_ids)


def reconciles(
    computed: float, matchup: ParsedMatchup, *, tolerance: float = 0.5
) -> bool:
    """Does a computed team total match one of the two published numbers?

    The integrity check. A computed total that matches neither means a
    projection was dropped — on a real page both quarterbacks' rows carried no
    number — and the projections must not be used until that is resolved. A
    lineup optimized against a wrong opponent total is worse than none.
    """
    return matchup.matches_either(computed, tolerance=tolerance)


# ---------------------------------------------------------------------------
# Free agents and waivers
# ---------------------------------------------------------------------------
#
# `/players?status=A` lists everyone available — both true free agents and
# players still on waivers. The distinction matters for what you can do about
# them: a free agent can be added immediately, a waiver player needs a claim
# that processes on the league's waiver day, and only claims carry a FAAB bid.
#
# Yahoo marks the difference with a roster-status cell reading `W (Sep 16)` for
# a player on waivers and `FA` for one who is free. Parsing that string is the
# only way to tell them apart from the combined list.

_WAIVER_UNTIL = re.compile(r"W\s*\(([^)]+)\)")
_PERCENT_ROSTERED = re.compile(r">(\d{1,3})%<")


@dataclass(frozen=True, slots=True)
class AvailablePlayer:
    yahoo_id: str
    name: str
    position: str
    team: str
    projection: float
    percent_rostered: int
    # None when the player is a free agent and can be added outright.
    waiver_until: str | None = None
    injury: str = ""
    # Yahoo's own number, kept when `projection` has been blended with a second
    # source (projections/consensus.py). None while `projection` IS Yahoo's.
    # The drop guard reads it: a blend may only ever make a cut harder to
    # justify, never easier.
    yahoo_projection: float | None = None
    # The line under his name: a kickoff ("Sun 1:00 pm vs LAC") until his game
    # starts. "" when the row carried none.
    game_status: str = ""

    @property
    def on_waivers(self) -> bool:
        return self.waiver_until is not None

    @property
    def widely_available(self) -> bool:
        """Rostered in few leagues. A high projection here is usually a role
        change nobody has priced yet — or a projection artifact."""
        return self.percent_rostered < 25


def parse_available_players(page_html: str) -> list[AvailablePlayer]:
    """Parse a `/players?status=...` listing page.

    Returns [] rather than raising on unfamiliar markup; the caller checks the
    count. A row missing a name or an id is skipped rather than guessed at.
    """
    players: list[AvailablePlayer] = []
    seen: set[str] = set()
    statuses = parse_game_statuses(page_html)

    for row in _split_rows(page_html or ""):
        id_match = _PLAYER_ID.search(row)
        name_match = _NAME.search(row)
        if id_match is None or name_match is None:
            continue
        yahoo_id = id_match.group(1)
        if yahoo_id in seen:
            continue
        seen.add(yahoo_id)

        team_pos = _TEAM_POS.search(row)
        numbers = _POINTS_DIV.findall(row)
        percent = _PERCENT_ROSTERED.search(row)
        waiver = _WAIVER_UNTIL.search(row)

        players.append(
            AvailablePlayer(
                yahoo_id=yahoo_id,
                name=html_lib.unescape(name_match.group(1)).strip(),
                position=team_pos.group(2).strip() if team_pos else "",
                team=team_pos.group(1).strip() if team_pos else "",
                # First 2dp number in the row is the week projection, same
                # column position as on a team page.
                projection=float(numbers[0]) if numbers else 0.0,
                percent_rostered=int(percent.group(1)) if percent else 0,
                waiver_until=waiver.group(1).strip() if waiver else None,
                injury=_injury(row, yahoo_id),
                game_status=statuses.get(yahoo_id, ""),
            )
        )

    log.info(
        "yahoo_html.available_parsed",
        players=len(players),
        on_waivers=sum(p.on_waivers for p in players),
    )
    return players


# ---------------------------------------------------------------------------
# Which week a page is actually for
# ---------------------------------------------------------------------------
#
# `/f1/<league>/<team>?week=N` renders that week's roster and points, and
# `/f1/<league>?matchup_week=N` that week's scoreboard. Both were verified
# against the live league. Both also silently FALL BACK to the current week when
# N does not exist — asking for week 1 in a league that starts scoring in week 2
# returns week 2 with no error of any kind.
#
# That fallback is why nothing here trusts the requested week. Every page states
# the week it actually rendered, and callers compare. Recording week 2's numbers
# under week 1 would poison the calibration ledger permanently: it is
# append-only, so a wrong row cannot be revised out.
_GAME_DATA_WEEK = re.compile(r'gameData:\s*\{[^}]*"week"\s*:\s*"(\d+)"')
_SCOREBOARD_WEEK = re.compile(r"Week (\d+) Matchups")

# The second way a team page states its week, and the only way a PAST week's
# page states it at all. Measured 2026-09-22:
#
#   /f1/424242/9?week=3  ->  gameData present, "week":"3"
#   /f1/424242/9?week=2  ->  NO gameData object anywhere on the page
#
# Yahoo emits the config object only for the current week, so `gameData` alone
# could never confirm the week for any page the outcome sweep reads — every
# week it scores is a past one. The team's own matchup link survives on both,
# appears exactly twice, and tracks what was RENDERED rather than what was
# asked: requesting week 1 in this league returns `matchup?week=2`, correctly
# reporting the silent fallback this check exists to catch.
# Anchored on `mid1=`, which only THIS team's own matchup link carries.
# A bare `matchup?week=N` also appears in week-selector navigation, where
# every other week of the season is a valid link — reading one of those as
# "the week this page rendered" would put a week's numbers in the wrong row
# of an append-only ledger.
_MATCHUP_LINK_WEEK = re.compile(r"matchup\?week=(\d+)&(?:amp;)?mid1=\d+")


def parse_page_week(page_html: str) -> int | None:
    """The week a team page says it rendered.

    None when the page does not state one, which a caller must treat as "cannot
    confirm" rather than "the week I asked for". Recording one week's numbers
    under another would poison the calibration ledger permanently — it is
    append-only, so a wrong row cannot be revised out.

    Two sources, in order of directness. `gameData` is Yahoo's own config object
    and is preferred; it is absent from past-week pages, so the matchup link is
    what actually answers for every week this is asked about in anger. Both
    report the rendered week, not the requested one.
    """
    html = page_html or ""
    match = _GAME_DATA_WEEK.search(html)
    if match:
        return int(match.group(1))

    # Every occurrence must agree. The link appears twice on a real page, and a
    # page carrying two different weeks is one this cannot speak for — refusing
    # is the whole point of returning None.
    weeks = set(_MATCHUP_LINK_WEEK.findall(html))
    if len(weeks) == 1:
        return int(weeks.pop())
    return None


# Kickoff times, e.g. "Sun 1:00 pm vs LAC" or "Thu 8:15 pm @ Buf". A status still
# in this shape means the player's game has not started.
_GAME_STATUS = re.compile(r'class="ysf-game-status[^"]*"\s*>(.*?)</span>\s*</div>', re.S)
_SCHEDULED = re.compile(r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\d{1,2}:\d{2}\s*(am|pm)", re.I)


def parse_game_statuses(page_html: str) -> dict[str, str]:
    """yahoo_id -> the game-status line under the player's name."""
    statuses: dict[str, str] = {}
    for row in _split_rows(page_html or ""):
        id_match = _PLAYER_ID.search(row)
        status = _GAME_STATUS.search(row)
        if id_match is None or status is None or id_match.group(1) in statuses:
            continue
        text = html_lib.unescape(_TAGS.sub(" ", status.group(1)))
        statuses[id_match.group(1)] = re.sub(r"\s+", " ", text).strip()
    return statuses


def game_not_started(status: str) -> bool:
    """True when the status still reads as a scheduled kickoff.

    Deliberately asserts only the shape that has been observed on a live page.
    The post-game string has never been seen by this code, so a week counts as
    complete only when NO starter's status still looks scheduled. An unfamiliar
    format therefore makes the outcome job refuse, which is the safe direction.
    """
    return bool(_SCHEDULED.match(status.strip()))


# Yahoo prints kickoffs in Eastern time: the main Sunday window reads "Sun 1:00
# pm" and London's 6:30 AM PT game "Sun 9:30 am" on the live Week 6 page.
_KICKOFF_ZONE = ZoneInfo("America/New_York")
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def scheduled_kickoff(status: str, now: datetime) -> datetime | None:
    """The kickoff a scheduled status names, as an aware UTC datetime.

    The status carries a weekday and a time but no date, so this is the first
    such moment no more than half a day before `now`. Not strictly after: a
    page can still read "Sun 9:30 am" a while after that kickoff, and rolling
    it forward to next Sunday would call a game under way a week off. None for
    anything else -- a final, a bye, an unfamiliar string -- and the caller must
    treat None as "unknown", never as "far off".
    """
    match = _SCHEDULED.match(status.strip())
    if match is None:
        return None
    clock = re.match(r"\w+\s+(\d{1,2}):(\d{2})\s*(am|pm)", status.strip(), re.I)
    if clock is None:  # pragma: no cover - _SCHEDULED already matched this shape
        return None
    hour = int(clock.group(1)) % 12 + (12 if clock.group(3).lower() == "pm" else 0)
    weekday = _WEEKDAYS.index(match.group(1).lower())
    local_now = now.astimezone(_KICKOFF_ZONE)
    for days in range(-1, 8):
        day = (local_now + timedelta(days=days)).date()
        if day.weekday() != weekday:
            continue
        kickoff = datetime(day.year, day.month, day.day, hour, int(clock.group(2)),
                           tzinfo=_KICKOFF_ZONE)
        if kickoff >= local_now - timedelta(hours=12):
            return kickoff.astimezone(UTC)
    return None


def game_started(status: str) -> bool:
    """True when the player's game has kicked off, so Yahoo has locked him.

    The converse of `game_not_started` for every status except the two that
    say nothing about a kickoff: a bye, and no status at all. An unfamiliar
    string -- a live score, a postponement -- counts as started, because a
    lineup that wrongly treats a player as locked only declines to move him,
    while one that wrongly treats him as open asks Yahoo for a move it rejects.
    """
    text = status.strip()
    return bool(text) and text.lower() != "bye" and not game_not_started(text)


# ---------------------------------------------------------------------------
# The scoreboard
# ---------------------------------------------------------------------------
#
# `/f1/<league>?matchup_week=N&module=matchups` is the only server-rendered page
# that gives, for a chosen week, every team's ACTUAL score. It is what makes a
# calibration outcome checkable rather than self-reported: our own sum of a
# roster's realized points has to reproduce Yahoo's published team total — the
# same invariant that caught the dropped projection.
#
# Each matchup is one <li> whose data-target names both team ids and the week,
# then, in document order: team A's name and record, A's actual and projected,
# team B's actual and projected, B's name and record. The scores run in
# mid1/mid2 order while the names bracket them, so the ids in the two name links
# are checked against mid1 and mid2 rather than trusting that layout. A matchup
# that fails the check is dropped, never reordered to fit.
_MATCHUP_ITEM = re.compile(
    r"data-target='/f1/\d+/matchup\?week=(\d+)&mid1=(\d+)&mid2=(\d+)'(.*?)</li>", re.S
)
# The record div carried the record and nothing else when this was written. On
# 2026-09-22 the live page reads:
#
#   <div class='Fz-xxs F-shade'>1-0-0 | 1st</div>
#
# Yahoo appends the standing. Requiring the div to END after the W-L-T dropped
# every matchup on the board -- `items=5` dropped out of 5 in a ten-team league
# -- and an empty board is indistinguishable from an unplayed week, so the
# outcome sweep reported `not_played` for a week that had been played and
# stopped there. `[^<]*` absorbs whatever Yahoo appends next; the anchor that
# matters is the class and the W-L-T shape, not what follows them.
_MATCHUP_TEAM = re.compile(
    r'<a class="F-link" href="[^"]*/f1/\d+/(\d+)">([^<]+)</a>.*?'
    # `\d{1,2}` and a trailing guard, matching `_TEAM_RECORD`. Unbounded `\d+`
    # let a div carrying a DATE — "2026-09-22 …" — parse as a 2026-9-22 record,
    # and the negative lookahead stops a longer run of digits or another hyphen
    # being read as a two-digit record with rubbish after it.
    r"<div class='Fz-xxs F-shade'>\s*(\d{1,2}-\d{1,2}-\d{1,2})(?![\d-])[^<]*</div>",
    re.S,
)
_MATCHUP_SCORES = re.compile(
    r"<div class='Fz-lg[^']*'>\s*([\d.]+)\s*</div>\s*"
    r"<div class='F-shade[^']*'>\s*([\d.]+)\s*</div>",
    re.S,
)


@dataclass(frozen=True, slots=True)
class TeamScore:
    team_id: str
    team_name: str
    record: str  # "3-1-0"
    actual: float
    projected: float

    @property
    def wins(self) -> int:
        return int(self.record.split("-")[0])

    @property
    def losses(self) -> int:
        return int(self.record.split("-")[1])

    @property
    def ties(self) -> int:
        return int(self.record.split("-")[2])


@dataclass(frozen=True, slots=True)
class ScoreboardMatchup:
    week: int
    teams: tuple[TeamScore, TeamScore]

    def find(self, team_id: str) -> TeamScore | None:
        return next((t for t in self.teams if t.team_id == team_id), None)

    def opponent_of(self, team_id: str) -> TeamScore | None:
        return next((t for t in self.teams if t.team_id != team_id), None)


@dataclass(frozen=True, slots=True)
class Scoreboard:
    """One week of matchups, as Yahoo published them."""

    week: int | None = None
    matchups: list[ScoreboardMatchup] = field(default_factory=list)

    def for_team(self, team_id: str) -> ScoreboardMatchup | None:
        return next((m for m in self.matchups if m.find(team_id) is not None), None)

    @property
    def teams(self) -> list[TeamScore]:
        return [team for matchup in self.matchups for team in matchup.teams]

    @property
    def any_points_scored(self) -> bool:
        """False before the week's first kickoff — every published total is 0.00."""
        return any(team.actual > 0 for team in self.teams)


def parse_scoreboard(page_html: str) -> Scoreboard:
    """Parse `/f1/<league>?matchup_week=N&module=matchups`.

    Returns only matchups whose two name links agree with the ids in the item's
    own data-target. Partial results beat wrong ones: a dropped matchup shows up
    downstream as a missing team, while a mispaired one would record a score
    against the wrong manager.
    """
    if not page_html:
        return Scoreboard()

    header = _SCOREBOARD_WEEK.search(page_html)
    matchups: list[ScoreboardMatchup] = []
    dropped = 0

    for week_text, mid1, mid2, body in _MATCHUP_ITEM.findall(page_html):
        names = _MATCHUP_TEAM.findall(body)
        scores = _MATCHUP_SCORES.findall(body)
        if len(names) != 2 or len(scores) != 2 or [names[0][0], names[1][0]] != [mid1, mid2]:
            dropped += 1
            continue
        matchups.append(
            ScoreboardMatchup(
                week=int(week_text),
                teams=(
                    TeamScore(
                        team_id=names[0][0],
                        team_name=html_lib.unescape(names[0][1]).strip(),
                        record=names[0][2],
                        actual=float(scores[0][0]),
                        projected=float(scores[0][1]),
                    ),
                    TeamScore(
                        team_id=names[1][0],
                        team_name=html_lib.unescape(names[1][1]).strip(),
                        record=names[1][2],
                        actual=float(scores[1][0]),
                        projected=float(scores[1][1]),
                    ),
                ),
            )
        )

    if dropped:
        log.warning("yahoo_html.scoreboard_items_dropped", items=dropped)
    if not matchups:
        # Distinguishable from "the page had no matchups" only by saying so. A
        # total parse miss returns the same empty Scoreboard as a genuinely
        # empty week, and the caller's refusal message would blame the week.
        log.error("yahoo_html.scoreboard_no_matchups", bytes=len(page_html))

    # A team may appear in exactly one matchup. Two would mean the item regex is
    # matching across <li> boundaries, which would silently attribute one team's
    # score to another's week — the interleaving failure this module already has
    # a scar from, in a different place.
    seen = [team.team_id for matchup in matchups for team in matchup.teams]
    if len(seen) != len(set(seen)):
        duplicates = sorted({t for t in seen if seen.count(t) > 1})
        log.error("yahoo_html.scoreboard_duplicate_teams", teams=duplicates)
        return Scoreboard(week=int(header.group(1)) if header else None)

    result = Scoreboard(week=int(header.group(1)) if header else None, matchups=matchups)
    log.info("yahoo_html.scoreboard_parsed", week=result.week, matchups=len(matchups))
    return result
