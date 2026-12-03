"""Yahoo page parsing and verification, against real authenticated captures.

Fixtures are trimmed real pages from league 424242 Week 2. Two failures shipped
before these existed, and each has a test named after it below:

  * The WRONG TEAM was read. Team 9 is the owner's; team 1 belongs to another
    manager. Yahoo prints the logged-in user's team name in the chrome of every
    page, so a body-text match identified the viewer, not the page.
  * A projection was SILENTLY DROPPED. Yahoo embeds an AccuWeather forecast as a
    full table inside a `data-tooltip` attribute; its `</tr>` truncated the row.
    It only affected players in OUTDOOR games, so it looked like one odd row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fantasy_bot.ingest.verify import (
    VerificationFailedError,
    verify_distinct_rosters,
    verify_team_page,
)
from fantasy_bot.ingest.yahoo_html import (
    parse_league_meta,
    parse_matchup,
    parse_projections,
    parse_roster,
    team_total,
)

FIXTURES = Path(__file__).parent / "fixtures"
MINE = (FIXTURES / "mine_team9_week2.html").read_text()
OTHER = (FIXTURES / "other_team1_week2.html").read_text()

# Transcribed from the Yahoo app, independent of anything the parser produces.
APP_STARTERS = {
    "Josh Allen": 21.17,
    "Christian McCaffrey": 17.48,
    "Derrick Henry": 13.53,
    "DeVonta Smith": 11.49,
    "Emeka Egbuka": 9.27,
    "Harold Fannin Jr.": 8.57,
    "Jadarian Price": 11.13,
    "Ka'imi Fairbairn": 7.86,
}
APP_TOTAL = 106.57


class TestAgainstTheApp:
    """Ground truth is a screenshot of the Yahoo app, not our own output."""

    def test_every_starter_projection_matches_the_app(self):
        roster = parse_roster(MINE)
        proj = parse_projections(MINE)
        by_name = {p.name: proj.get(p.yahoo_id) for p in roster.starters}
        for name, expected in APP_STARTERS.items():
            assert by_name.get(name) == pytest.approx(expected, abs=0.01), name

    def test_computed_total_matches_the_app_to_the_cent(self):
        roster = parse_roster(MINE)
        total = team_total(parse_projections(MINE), [p.yahoo_id for p in roster.starters])
        assert total == pytest.approx(APP_TOTAL, abs=0.01)

    def test_the_outdoor_game_quarterback_is_not_dropped(self):
        """Regression. Buffalo plays outdoors so Allen's row carried a weather
        tooltip; a dome quarterback's row did not. The bug was invisible in any
        fixture that happened to use a dome team."""
        assert parse_projections(MINE)["30977"] == pytest.approx(21.17)


class TestTeamIdentity:
    def test_title_names_the_team_whose_page_it_is(self):
        assert parse_league_meta(MINE).team_name == "Lazy Sunday Legends"
        assert "Fourth Down Frenzy" in parse_league_meta(OTHER).team_name

    def test_verification_rejects_the_wrong_team(self):
        """The check that would have caught reading a stranger's roster."""
        report = verify_team_page(
            page_html=OTHER,
            roster=parse_roster(OTHER),
            projections=parse_projections(OTHER),
            matchup=parse_matchup(OTHER),
            expected_team_name="Lazy Sunday Legends",
        )
        assert not report.passed
        assert any("team_identity" in f for f in report.failures)
        with pytest.raises(VerificationFailedError):
            report.raise_if_failed()


class TestVerificationPasses:
    def test_the_real_page_passes_every_check(self):
        report = verify_team_page(
            page_html=MINE,
            roster=parse_roster(MINE),
            projections=parse_projections(MINE),
            matchup=parse_matchup(MINE),
            expected_team_name="Lazy Sunday Legends",
        )
        assert report.passed, report.failures
        assert report.checks_run >= 7

    def test_a_dropped_projection_fails_verification(self):
        proj = parse_projections(MINE)
        del proj["30977"]  # simulate the truncation bug
        report = verify_team_page(
            page_html=MINE,
            roster=parse_roster(MINE),
            projections=proj,
            matchup=parse_matchup(MINE),
            expected_team_name="Lazy Sunday Legends",
        )
        assert not report.passed
        assert any("every_starter_projected" in f for f in report.failures)
        assert any("total_reconciles" in f for f in report.failures)

    def test_the_reconcile_failure_warns_against_the_wrong_conclusion(self):
        """The 85.40-vs-106.57 mismatch was explained away as mislabeled data.
        The message now says not to do that."""
        proj = parse_projections(MINE)
        del proj["30977"]
        report = verify_team_page(
            page_html=MINE, roster=parse_roster(MINE), projections=proj,
            matchup=parse_matchup(MINE), expected_team_name="Lazy Sunday Legends",
        )
        reconcile = next(f for f in report.failures if "total_reconciles" in f)
        assert "mislabeled" in reconcile


class TestRosterSeparation:
    def test_the_two_teams_share_no_players(self):
        report = verify_distinct_rosters(parse_roster(MINE), parse_roster(OTHER))
        assert report.passed

    def test_mixed_rosters_are_detected(self):
        report = verify_distinct_rosters(parse_roster(MINE), parse_roster(MINE))
        assert not report.passed
        assert "mixed two rosters" in report.failures[0]


class TestParsing:
    def test_slot_is_distinct_from_position(self):
        price = {p.name: p for p in parse_roster(MINE).players}["Jadarian Price"]
        assert price.slot == "W/R/T"
        assert price.position == "RB"

    def test_a_signed_out_page_reports_parse_failure(self):
        result = parse_roster("<html><body>Sign In</body></html>")
        assert result.parsed is False


class TestInjuryDesignationsAreRead:
    """Every designation on every page read as "" from launch until 2026-10-14.

    Yahoo nests the code in an inner span; the pattern expected it directly
    inside the F-injury span, which only the page's status LEGEND does. Nothing
    tested it against a real page, so the availability model, the IR guards and
    the healthy-wire replacement pool all ran on blanks. These read the real,
    captured pages.
    """

    def designations(self, fixture):
        roster = parse_roster((FIXTURES / fixture).read_text())
        return {p.name: p.injury for p in roster.players if p.injury}

    def test_the_week5_roster_shows_three_ir_players_and_a_questionable(self):
        assert self.designations("mine_team9_week5_empty_te.html") == {
            "DeVonta Smith": "Q",
            "Jadarian Price": "IR",
            "Jayden Reed": "IR",
            "Alec Pierce": "IR",
        }

    def test_the_week7_capture_shows_out_and_questionable(self):
        assert self.designations("mine_team9_week7_bye.html") == {
            "Jadarian Price": "Q",
            "Jayden Reed": "O",
            "Alec Pierce": "O",
        }

    def test_another_teams_page_reads_too(self):
        assert self.designations("other_team1_week2.html") == {
            "Alec Pierce": "Q",
            "A.J. Brown": "IR",
            "TreVeyon Henderson": "O",
        }

    def test_the_free_agent_listing_reads_too(self):
        from fantasy_bot.ingest.yahoo_html import parse_available_players

        listing = parse_available_players((FIXTURES / "players_listing.html").read_text())
        assert {a.name: a.injury for a in listing if a.injury} == {"Dylan Sampson": "Q"}

    @pytest.mark.parametrize(
        ("html", "code"),
        [
            ('<span class="ysf-player-status Nowrap F-injury Fz-xxs">'
             '<span class="Pstart-sm" title="IR" alt="IR">IR</span></span>', "IR"),
            ('<span class="F-injury">SUSP</span>', "SUSP"),
            ('<span class="F-injury"><span title="x">IR-R</span></span>', "IR-R"),
        ],
    )
    def test_both_markup_shapes_and_long_codes(self, html, code):
        from fantasy_bot.ingest.yahoo_html import _INJURY

        assert _INJURY.search(html).group(1) == code


class TestABlindInjuryParseIsLoud:
    """The parser read every designation as "" for a month with no error. A
    row that carries a tag the pattern cannot read now logs at ERROR."""

    @pytest.fixture
    def errors(self, monkeypatch):
        from fantasy_bot.ingest import yahoo_html

        seen: list[str] = []

        class Recorder:
            def error(self, event, **_kw):
                seen.append(event)

        monkeypatch.setattr(yahoo_html, "log", Recorder())
        return seen

    def test_an_unreadable_tag_is_reported(self, errors):
        from fantasy_bot.ingest.yahoo_html import _injury

        assert _injury('<span class="F-injury"><i>IR</i></span>', "123") == ""
        assert errors == ["yahoo_html.injury_unreadable"]

    def test_two_tags_in_one_row_are_reported(self, errors):
        from fantasy_bot.ingest.yahoo_html import _injury

        row = '<span class="F-injury"><span>Q</span></span><span class="F-injury">CEL</span>'
        assert _injury(row, "9") == "Q"
        assert errors == ["yahoo_html.injury_ambiguous"]

    def test_a_healthy_row_and_a_readable_tag_are_quiet(self, errors):
        from fantasy_bot.ingest.yahoo_html import _injury

        assert _injury("<td>no tag here</td>", "1") == ""
        assert _injury('<span class="F-injury"><span>Q</span></span>', "2") == "Q"
        assert errors == []


class TestStrandedIrPlayersAreFlagged:
    """IR players on the bench with IR slots open: the Week 5 roster exactly."""

    def test_the_week5_roster_is_told_to_move_its_ir_players(self):
        from fantasy_bot.decide.roster import Severity, audit_roster
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
        from fantasy_bot.ingest.yahoo_html import ParsedMatchup, parse_projections
        from fantasy_bot.jobs.waivers import _roster_view

        html = (FIXTURES / "mine_team9_week5_empty_te.html").read_text()
        snapshot = TeamSnapshot(
            team_id="9", team_name="", league_name="",
            players=parse_roster(html).players, projections=parse_projections(html),
            matchup=ParsedMatchup(), report=VerificationReport(),
        )
        findings = audit_roster(_roster_view(snapshot), ir_slots=2)
        act = [f for f in findings if f.severity is Severity.ACT and "to IR" in f.headline]
        assert len(act) == 1
        assert act[0].headline.startswith("Move ") and len(act[0].player_ids) == 2
        # The generic "watch for someone hitting IR elsewhere" advice is not
        # given while his own IR players are stranded.
        assert not any("IR slots empty" in f.headline for f in findings)

    def test_yahoos_own_ir_count_wins_over_slot_codes(self):
        """Once the user moves them, the page's IR usage says the slots are full
        even if the slot code is one `on_ir` does not recognize."""
        from fantasy_bot.decide.roster import RosterPlayerView, audit_roster

        stranded = [RosterPlayerView("1", "Hurt", "WR", "BN", 0.0, "IR")]
        assert any("to IR" in f.headline for f in audit_roster(stranded, ir_slots=2))
        full = audit_roster(stranded, ir_slots=2, ir_used=2)
        assert not any("to IR" in f.headline for f in full)
        assert not any("IR slots empty" in f.headline for f in full)

    def test_with_nobody_stranded_the_empty_slot_advice_stands(self):
        from fantasy_bot.decide.roster import RosterPlayerView, audit_roster

        findings = audit_roster(
            [RosterPlayerView("1", "A", "WR", "BN", 9.0, "Q")], ir_slots=2
        )
        assert any("IR slots empty" in f.headline for f in findings)
        assert not any("to IR" in f.headline for f in findings)
