"""The team page with an empty starting slot -- real markup, not a fixture
fitted to the parser.

`mine_team9_week5_empty_te.html` is this team's Week 5 page, read from the live
league on 2026-10-13. The Week 5 waiver claim dropped Harold Fannin Jr., the
starting TE, for Thomas Fidone II; Yahoo put Fidone on the bench and left the TE
slot empty. Yahoo renders that slot as its own row: `data-pos="TE"`, no player
id, and `<div class="... emptyplayer ..."><span>(Empty)</span>`. Chuba Hubbard
is also on bye in Week 5, so the page carries both kinds of hole.

`starter_count` used to demand nine FILLED starters. A slot with nobody in it
has no player id, so `parse_roster` never saw it, the count came up 8, and every
job that reads the team page refused: the outcomes sweep, both waiver passes,
and the lineup job -- the one job that would have started Jake Ferguson, who
sat on the bench next to the hole.

The page's ad-block totals are the CURRENT week's, not Week 5's (`fetch_team`
documents this), so these tests pass an empty ParsedMatchup, which skips
`total_reconciles`. Scrubbed like the Week 7 fixture: the owner's email, name,
profile handle, account GUID and every crumb; every parser returns the same
output on the scrubbed page as on the raw one.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from fantasy_bot.decide.weekly import decide_week
from fantasy_bot.ingest.verify import VerificationReport, verify_team_page
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
from fantasy_bot.ingest.yahoo_html import (
    ParsedMatchup,
    ParsedRoster,
    parse_league_meta,
    parse_page_week,
    parse_player_points,
    parse_projections,
    parse_roster,
)
from fantasy_bot.jobs.weekly import SLOTS, _to_player_weeks

PAGE = (Path(__file__).parent / "fixtures" / "mine_team9_week5_empty_te.html").read_text()
TEAM = "Lazy Sunday Legends"
FERGUSON = "34085"


def on_bye(html: str) -> frozenset[str]:
    week = parse_page_week(html)
    return frozenset(
        pid for pid, points in parse_player_points(html).items() if points.on_bye(week)
    )


def verify(roster: ParsedRoster | None = None, *, page: str = PAGE):
    return verify_team_page(
        page_html=page,
        roster=parse_roster(page) if roster is None else roster,
        projections=parse_projections(page),
        matchup=ParsedMatchup(published_totals=()),
        expected_team_name=TEAM,
        expected_week=5,
        on_bye=on_bye(page),
    )


class TestTheRealPage:
    def test_yahoo_marks_the_te_slot_empty(self):
        """The observation the fix rests on, pinned so a change in Yahoo's markup
        shows up here first."""
        roster = parse_roster(PAGE)
        assert parse_page_week(PAGE) == 5
        assert roster.empty_slots == ["TE"]
        assert roster.empty_starting_slots == ["TE"]
        assert len(roster.starters) == 8
        assert not any(p.slot == "TE" for p in roster.starters)

    def test_a_te_sat_on_the_bench_beside_it(self):
        ferguson = next(p for p in parse_roster(PAGE).players if p.yahoo_id == FERGUSON)
        assert ferguson.slot == "BN" and ferguson.position == "TE"


class TestVerification:
    def test_an_empty_starting_slot_passes(self):
        report = verify()
        assert report.passed, report.failures
        assert "empty starting slots: TE" in report.notes

    def test_a_dropped_starter_row_without_the_marker_still_fails(self):
        """The fix did not weaken the check: a starter lost to a bad parse has no
        `(Empty)` row standing in for it, and fails exactly as before."""
        roster = parse_roster(PAGE)
        lost = roster.starters[0]
        truncated = ParsedRoster(
            [p for p in roster.players if p is not lost],
            parsed=True,
            empty_slots=roster.empty_slots,
        )
        report = verify(truncated)
        assert any(f.startswith("starter_count") for f in report.failures)

    def test_the_marker_is_what_counts_not_the_missing_id(self):
        """Strip Yahoo's `emptyplayer` marker and the same row is just a row with
        no player in it -- indistinguishable from a broken parse, so it fails."""
        unmarked = re.sub(r"\bemptyplayer\b", "", PAGE)
        assert parse_roster(unmarked).empty_slots == []
        report = verify(page=unmarked)
        assert any(f.startswith("starter_count") for f in report.failures)

    def test_an_empty_bench_slot_does_not_count_as_a_starter(self):
        roster = parse_roster(PAGE)
        padded = ParsedRoster(roster.players, parsed=True, empty_slots=["TE", "BN"])
        assert padded.empty_starting_slots == ["TE"]
        assert verify(padded).passed


class TestWhatTheJobsThenDo:
    def test_the_lineup_job_starts_the_bench_te(self):
        snapshot = TeamSnapshot(
            team_id="9", team_name=parse_league_meta(PAGE).team_name, league_name="L",
            players=parse_roster(PAGE).players,
            projections=parse_projections(PAGE),
            matchup=ParsedMatchup(published_totals=()),
            report=VerificationReport(),
            week=parse_page_week(PAGE),
            # Scores stripped: the page was captured after the games, and a
            # scored row reads as locked. The lineup job ran before kickoff.
            points={pid: replace(v, actual=None)
                    for pid, v in parse_player_points(PAGE).items()},
        )
        decision = decide_week(
            week=5, slots=SLOTS, roster=_to_player_weeks(snapshot),
            opponent_projection=110.0, seed=5,
        )
        assert FERGUSON in decision.lineup.player_ids()


def test_the_fixture_carries_no_crumb():
    values = (
        re.findall(r'crumb"\s*value="([^"]*)"', PAGE)
        + re.findall(r'crumb(?:=|&#x3D;)([^&"\s]+)', PAGE)
        + re.findall(r'crumb"\s*:\s*"([^"]*)"', PAGE)
    )
    # This page also carries Yahoo's JavaScript, which references the crumb by
    # name (`crumb=e.crumb||""`, `[[crumb]]`) without containing one. Those are
    # code, not values; anything else must have been redacted.
    values = [v for v in values if "crumb" not in v]
    assert values and all("REDACTED" in v for v in values), values
