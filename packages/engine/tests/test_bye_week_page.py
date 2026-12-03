"""The team page in a week a starter is on bye -- real markup, not a fixture
fitted to the parser.

`mine_team9_week7_bye.html` is this team's Week 7 page, read from the live
league on 2026-09-24 and trimmed to what the parsers read (every parser returns
the same output on the trimmed page as on the raw one; the owner's email, name,
profile handle, account GUID and every crumb were scrubbed). Josh Allen's
Buffalo is on bye in Week 7, and Yahoo renders his row with NO projection.

Every fixture before this one was an unplayed week with nobody on bye, and the
verification that protects against a truncated row read Allen's empty cell as
exactly that: `every_starter_projected` failed, and the lineup job and the
waiver scan both refused and told the user to set their own lineup. Every week a
starter sat on bye, the bot would have switched itself off.

The page was captured in Week 3, so its ad-block totals are Week 3's, not Week
7's (`fetch_team` documents this); these tests pass an empty ParsedMatchup,
which skips `total_reconciles` rather than comparing two different weeks.
"""

from __future__ import annotations

from pathlib import Path

from fantasy_bot.decide.weekly import decide_week
from fantasy_bot.ingest.verify import VerificationReport, verify_team_page
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
from fantasy_bot.ingest.yahoo_html import (
    ParsedMatchup,
    parse_league_meta,
    parse_page_week,
    parse_player_points,
    parse_projections,
    parse_roster,
)
from fantasy_bot.jobs.waivers import lineup_holes
from fantasy_bot.jobs.weekly import SLOTS, _to_player_weeks

PAGE = (Path(__file__).parent / "fixtures" / "mine_team9_week7_bye.html").read_text()
ALLEN = "30977"
TEAM = "Lazy Sunday Legends"


def on_bye(html: str) -> frozenset[str]:
    week = parse_page_week(html)
    return frozenset(
        pid for pid, points in parse_player_points(html).items() if points.on_bye(week)
    )


def verify(projections=None, *, bye=None):
    roster = parse_roster(PAGE)
    return verify_team_page(
        page_html=PAGE,
        roster=roster,
        projections=parse_projections(PAGE) if projections is None else projections,
        matchup=ParsedMatchup(published_totals=()),
        expected_team_name=TEAM,
        expected_week=7,
        on_bye=on_bye(PAGE) if bye is None else bye,
    )


def snapshot() -> TeamSnapshot:
    return TeamSnapshot(
        team_id="9", team_name=parse_league_meta(PAGE).team_name, league_name="L",
        players=parse_roster(PAGE).players,
        projections=parse_projections(PAGE),
        matchup=ParsedMatchup(published_totals=()),
        report=VerificationReport(),
        week=parse_page_week(PAGE),
        points=parse_player_points(PAGE),
    )


class TestTheRealPage:
    def test_it_is_week_seven_and_allen_is_on_bye(self):
        assert parse_page_week(PAGE) == 7
        assert ALLEN in on_bye(PAGE)

    def test_yahoo_gives_a_bye_no_projection(self):
        """The observation the whole fix rests on, pinned so a change in Yahoo's
        markup shows up here first."""
        assert ALLEN not in parse_projections(PAGE)
        allen = [p for p in parse_roster(PAGE).players if p.yahoo_id == ALLEN]
        assert allen and allen[0].is_starter


class TestVerification:
    def test_a_starter_on_bye_passes(self):
        report = verify()
        assert report.passed, report.failures

    def test_without_the_bye_it_is_still_a_truncated_row(self):
        """The fix did not weaken the check: the same page, with the bye not
        known, fails exactly as it did in production."""
        report = verify(bye=frozenset())
        assert any(f.startswith("every_starter_projected") for f in report.failures)
        assert any("Josh Allen" in f for f in report.failures)

    def test_a_missing_projection_for_a_starter_who_plays_still_fails(self):
        projections = parse_projections(PAGE)
        roster = parse_roster(PAGE)
        plays = next(
            p for p in roster.starters if p.yahoo_id not in on_bye(PAGE)
        )
        del projections[plays.yahoo_id]
        report = verify(projections)
        assert any(plays.name in f for f in report.failures)


class TestWhatTheJobsThenDo:
    def test_the_lineup_job_marks_him_on_bye_and_leaves_qb_empty(self):
        """No backup QB on this roster: the right lineup has an empty QB slot
        and says why, rather than 'starting' a zero."""
        players = _to_player_weeks(snapshot())
        allen = next(p for p in players if p.player_id == ALLEN)
        assert allen.on_bye and not allen.startable

        decision = decide_week(
            week=7, slots=SLOTS, roster=players, opponent_projection=110.0, seed=7
        )
        assert ALLEN not in decision.lineup.player_ids()
        assert any("On bye" in note and "Josh Allen" in note for note in decision.notes)

    def test_the_waiver_scan_sees_the_qb_hole(self):
        assert lineup_holes(snapshot(), 7).slots == ("QB",)


def test_the_fixture_carries_no_crumb():
    import re

    values = (
        re.findall(r'crumb"\s*value="([^"]*)"', PAGE)
        + re.findall(r'crumb=([^&"\s]+)', PAGE)
        + re.findall(r'crumb"\s*:\s*"([^"]*)"', PAGE)
    )
    assert values and set(values) == {"REDACTED"}


def test_fetch_team_passes_the_bye_through(monkeypatch):
    """The wiring, not just the check: `fetch_team` reads the bye off the page
    and hands it to verification. Only the HTTP GET is stubbed."""
    import fantasy_bot.ingest.yahoo_fetch as fetch
    from fantasy_bot.yahoo.session import YahooSession

    monkeypatch.setattr(fetch, "_get", lambda client, url: PAGE)
    snap = fetch.fetch_team(
        session=YahooSession(cookie_header="stub", user_agent="stub", captured_at=0.0),
        league_id="424242", team_id="9", expected_team_name=TEAM, week=7,
        published_totals=ParsedMatchup(published_totals=()),
    )
    assert snap.report.passed, snap.report.failures
    assert snap.week == 7 and ALLEN in {p.yahoo_id for p in snap.bye_starters}


def test_a_bye_column_alone_does_not_bench_a_projected_starter():
    """Two signals, as verification uses: a positional bye cell equal to the
    week, for a player Yahoo still projects, is a markup change, not a bye."""
    from dataclasses import replace

    snap = snapshot()
    projections = {**snap.projections, ALLEN: 22.0}
    allen = next(
        p for p in _to_player_weeks(replace(snap, projections=projections))
        if p.player_id == ALLEN
    )
    assert not allen.on_bye
