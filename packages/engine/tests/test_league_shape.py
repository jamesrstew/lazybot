"""Reading the league's actual shape off Yahoo's actual pages.

Every fixture here is a verbatim slice of a page Yahoo served for league 424242
on 2026-09-14. That matters more than usual in this repo: the recurring failure
is not a crash, it is a plausible number read from the wrong field, and a
hand-written fixture would have happily confirmed whatever the parser believed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fantasy_bot.ingest.league_settings import WaiverType, parse_league_settings
from fantasy_bot.ingest.yahoo_html import (
    parse_ir_usage,
    parse_league_week,
    parse_team_record,
    parse_waiver_priority,
)

FIXTURES = Path(__file__).parent / "fixtures"
TEAM_PAGE = (FIXTURES / "team9_header_week2.html").read_text()
LEAGUE_PAGE = (FIXTURES / "league_week2.html").read_text()


class TestTeamPage:
    def test_the_record_is_read_rather_than_assumed(self):
        """The waiver job hardcoded 0-0 with the comment "assume even until
        standings are parsed". An even record is not a neutral assumption: it
        sits at the steepest part of the playoff-odds curve, so it priced every
        upgrade near the maximum the model can produce."""
        record = parse_team_record(TEAM_PAGE)
        assert record is not None
        assert (record.wins, record.losses, record.ties) == (0, 0, 0)
        assert record.place == 4

    def test_an_unreadable_page_yields_none_rather_than_zeros(self):
        """None means "unknown" and makes the job refuse. 0-0 would look like a
        real answer and silently distort every valuation below it."""
        assert parse_team_record("<html><body>nothing here</body></html>") is None

    def test_a_score_range_is_not_mistaken_for_a_record(self):
        """The team page carries a medals table full of strings like 700-799.
        The record regex is anchored to the "<sup>xx</sup> Place" marker that
        follows it, not to the W-L-T shape alone."""
        assert parse_team_record("<span>700-799</span><em>81st-94th</em>") is None

    def test_the_place_marker_parses_with_or_without_parentheses(self):
        """Yahoo renders it both ways, and the difference cost a waiver scan.

        The 2026-09-14 capture was taken at 4th place and read
        "(4<sup>th</sup> Place)". On 2026-09-22, at 1st, the same page reads
        "1<sup>st</sup> Place" with NO parentheses — which the original regex
        required. The parser returned None and `run_waiver_scan` refused to
        value anything, correctly but expensively.

        So the parser worked until the team climbed the table.
        """
        parenthesized = (
            '<span class="Fw-b Fz-xxl">0-0-0</span>'
            '<em class="Block F-shade Fz-xs">(4<sup>th</sup> Place)</em>'
        )
        bare = (
            '<span class="Fw-b Fz-xxl">1-0-0</span>'
            '<em class="Block F-shade Fz-xs">1<sup>st</sup> Place</em>'
        )

        with_parens = parse_team_record(parenthesized)
        assert with_parens is not None
        assert (with_parens.wins, with_parens.losses, with_parens.ties) == (0, 0, 0)
        assert with_parens.place == 4

        without = parse_team_record(bare)
        assert without is not None, "the live 2026-09-22 page did not parse"
        assert (without.wins, without.losses, without.ties) == (1, 0, 0)
        assert without.place == 1

    def test_a_winning_record_is_not_read_as_a_score_range(self):
        """Making the parentheses optional must not loosen the real anchor."""
        assert parse_team_record("<span>1-0-0</span><em>1st</em>") is None
        assert parse_team_record("<span>700-799</span><em>1<sup>st</sup></em>") is None

    def test_ir_usage_is_visible(self):
        """STRATEGY holds that both IR slots should almost always be full, and
        this is the only place Yahoo says how many are actually in use."""
        assert parse_ir_usage(TEAM_PAGE) == (0, 2)

    def test_waiver_priority_still_parses_from_the_same_page(self):
        assert parse_waiver_priority(TEAM_PAGE) == 5


class TestLeaguePage:
    def test_the_league_has_ten_teams_not_twelve(self):
        """The headline finding. Everything downstream — the qualifying rate,
        the waiver-position denominator, the bracket — was computed for a
        twelve-team league that does not exist."""
        week = parse_league_week(LEAGUE_PAGE)
        assert week.num_teams == 10
        assert len(week.teams) == 10

    def test_the_league_scoring_mean_is_not_our_own_total(self):
        """The waiver job passed `league_mean=snapshot.projected_total`, i.e.
        our own projection as the opponent's expected score, which pins weekly
        win probability near 50% whatever the roster looks like."""
        week = parse_league_week(LEAGUE_PAGE)
        assert week.mean_projected == pytest.approx(103.48, abs=0.05)
        mine = week.find("Lazy Sunday Legends")
        assert mine is not None
        assert mine.projected == pytest.approx(106.64, abs=0.01)
        # This team is 3.16 points ABOVE the field, not exactly average.
        assert mine.projected - week.mean_projected > 3.0

    def test_team_strength_spread_is_nothing_like_the_weekly_spread(self):
        """`field_lift` scaled "how much better a good team is" by the weekly
        scoring sd of ~24. The real cross-team spread is 3.23, so the term was
        roughly seven times too large."""
        week = parse_league_week(LEAGUE_PAGE)
        assert week.sd_projected == pytest.approx(3.23, abs=0.05)
        assert week.sd_projected < 6.0

    def test_every_team_carries_a_record(self):
        week = parse_league_week(LEAGUE_PAGE)
        assert all(t.wins == 0 and t.losses == 0 for t in week.teams)

    def test_an_empty_page_is_not_a_zero_team_league(self):
        week = parse_league_week("")
        assert week.teams == ()
        assert week.num_teams is None
        assert week.mean_projected is None


class TestSettings:
    SETTINGS = (
        '<table><tr><td>Waiver Type:</td><td>Weekly rolling list based on '
        "standings</td></tr>"
        "<tr><td>Max Teams:</td><td>12</td></tr>"
        "<tr><td>Playoffs:</td><td>8 teams - Week 15, 16 and 17</td></tr></table>"
    )

    def test_the_playoff_weeks_come_from_the_same_row(self):
        assert parse_league_settings(self.SETTINGS).playoff_weeks == (15, 16, 17)

    def test_a_playoffs_row_without_weeks_yields_none_rather_than_a_default(self):
        page = "<table><tr><td>Playoffs:</td><td>6 teams</td></tr></table>"
        assert parse_league_settings(page).playoff_weeks == ()

    def test_max_teams_is_capacity_not_size(self):
        settings = parse_league_settings(self.SETTINGS)
        assert settings.max_teams == 12
        assert settings.league_teams is None  # not knowable from this page

    def test_the_team_count_comes_from_the_league_page(self):
        settings = parse_league_settings(self.SETTINGS)
        week = parse_league_week(LEAGUE_PAGE)
        assert settings.with_team_count(week.num_teams).league_teams == 10

    def test_this_leagues_waiver_type_resets_weekly(self):
        """The string contains both "rolling" and "standings". Testing "rolling"
        first classified it as a continual rolling list, which made
        REVERSE_STANDINGS unreachable for every string Yahoo uses for it."""
        settings = parse_league_settings(self.SETTINGS)
        assert settings.waiver_type is WaiverType.REVERSE_STANDINGS
        assert settings.priority_resets_weekly

    def test_a_continual_rolling_list_is_still_recognised(self):
        settings = parse_league_settings(
            "<table><tr><td>Waiver Type:</td><td>Continual rolling list</td></tr></table>"
        )
        assert settings.waiver_type is WaiverType.ROLLING_PRIORITY
        assert not settings.priority_resets_weekly

    def test_an_incomplete_read_is_refused_rather_than_defaulted(self):
        """`understood` gates the whole waiver job. playoff_teams used to
        default to 6 and league_teams to 12, so a page we could not read
        produced confident output against a fictional league."""
        assert not parse_league_settings("").understood
        assert not parse_league_settings(self.SETTINGS).understood  # no team count
        full = parse_league_settings(self.SETTINGS).with_team_count(10)
        assert full.understood
        assert full.playoff_teams / full.league_teams == 0.8


class TestTheStandingAppendedToTheRecord:
    """`1-0-0 | 1st` — the same Yahoo change that broke three other parsers.

    Here it was the worst of them, because it failed asymmetrically and
    silently: the LEFT team of every matchup stopped parsing while the right
    one kept working, so the page yielded exactly half a league and nothing
    anywhere reported a problem.
    """

    # Shaped so that tag-stripping reproduces the live 2026-09-22 pipe stream:
    #   |Lazy Sunday Legends|1-0-0 | 1st|0.00|113.84|vs|0.00|98.61|Avery's…|1-0-0 | 3rd|
    NEW = (
        "<div>Lazy Sunday Legends</div><div>1-0-0 | 1st</div>"
        "<div>0.00</div><div>113.84</div>"
        "<span>vs</span>"
        "<div>0.00</div><div>98.61</div>"
        "<div>Avery's Adequate Team</div><div>1-0-0 | 3rd</div>"
    )
    # The 2026-09-14 rendering, with the record and nothing else.
    OLD = (
        "<div>Lazy Sunday Legends</div><div>0-0-0</div>"
        "<div>0.00</div><div>106.64</div>"
        "<span>vs</span>"
        "<div>0.00</div><div>98.61</div>"
        "<div>Avery's Adequate Team</div><div>0-0-0</div>"
    )

    def test_both_sides_of_a_matchup_are_read(self):
        week = parse_league_week(self.NEW)
        names = {t.name for t in week.teams}
        assert names == {"Lazy Sunday Legends", "Avery's Adequate Team"}, (
            f"a side of the matchup was dropped: {names}"
        )

    def test_our_own_team_is_found(self):
        """This team sits on the LEFT of its own matchup, which is exactly the
        side that stopped parsing. `find()` returned None, so the message lost
        its projection and the mean lost the team it was being compared to."""
        mine = parse_league_week(self.NEW).find("Lazy Sunday Legends")
        assert mine is not None
        assert (mine.wins, mine.losses, mine.ties) == (1, 0, 0)
        assert mine.projected == pytest.approx(113.84)

    def test_the_mean_is_over_the_whole_field_not_half_of_it(self):
        """The league mean feeds win probability, which feeds every `odds_gain`,
        which is what decides whether a claim clears its bar. Half a league is
        not a smaller sample of the same thing -- it is one side of every
        matchup."""
        week = parse_league_week(self.NEW)
        assert len(week.teams) == 2
        assert week.mean_projected == pytest.approx((113.84 + 98.61) / 2)

    def test_the_old_rendering_still_parses(self):
        """Both forms are supported, not swapped. The fixtures are the old one."""
        week = parse_league_week(self.OLD)
        assert {t.name for t in week.teams} == {
            "Lazy Sunday Legends",
            "Avery's Adequate Team",
        }
        assert week.find("Lazy Sunday Legends").projected == pytest.approx(106.64)

    def test_the_full_fixture_is_unaffected(self):
        """Regression: the real 2026-09-14 capture must still read ten teams."""
        week = parse_league_week(LEAGUE_PAGE)
        assert len(week.teams) == 10
        assert week.mean_projected == pytest.approx(103.48, abs=0.05)
