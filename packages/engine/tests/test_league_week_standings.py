"""The league page's standings table is not a matchup.

Read live on 2026-10-16 (Week 6), tags replaced by pipes exactly as
`parse_league_week` does. The standings rows below the matchups have the same
`|name|W-L-T|number|number|` shape -- PF, PA -- and every team on the right of
a matchup took its season points-against as its projection: 416 to 469, a
league mean of 277 against a real one near 103.
"""

from __future__ import annotations

from fantasy_bot.ingest.yahoo_html import parse_league_week

# The live text, verbatim from the matchups block through the standings table.
LIVE_WEEK_6 = (
    "| Week 6 Matchups |In progress|View Matchup|Lazy Sunday Legends|2-2-0 | 6th|0.00|119.98|vs|"
    "3.00|66.05|Jordan's Ordinary Team|2-2-0 | 5th|View Matchup|Fourth Down Frenzy (Riley)|"
    "0-4-0 | 10th|0.00|93.94|vs|23.80|57.26|Quinn's Wobbly Team|1-3-0 | 9th|View Matchup|"
    "The Nacho Dynasty team|2-2-0 | 7th|12.00|123.27|vs|17.58|88.92|This is Rookies Model|"
    "2-2-0 | 8th|View Matchup|Parker's Sputtering Team|3-1-0 | 3rd|0.00|116.48|vs|0.00|112.65|"
    "Morgan's Comeback Tour|3-1-0 | 1st|View Matchup|Avery's Adequate Team|2-2-0 | 4th|0.00|108.60|"
    "vs|13.20|101.33|Casey's Dawdling Team|3-1-0 | 2nd|Standings|Standings|Schedule|Playoffs|"
    "Ratings & Levels|Projections| Current Standings ||Current Standings|Current Projections|"
    "Draft Day Projections|Power Rankings|Standings|Rank|Team|W-L-T|PF|PA|Streak|Waiver|Moves|"
    "1|Morgan's Comeback Tour|3-1-0|446.74|468.84|L-1|10|5|2|Casey's Dawdling Team|3-1-0|437.42|"
    "416.04|W-2|9|3|3|Parker's Sputtering Team|3-1-0|416.52|373.62|W-1|8|5|4|Avery's Adequate "
    "Team|2-2-0|507.16|448.30|L-1|7|2|5|Jordan's Ordinary Team|2-2-0|506.88|430.08|W-2|6|-|6|"
    "Lazy Sunday Legends|2-2-0|500.40|452.42|L-2|5|2|7|The Nacho Dynasty team|2-2-0|458.06|"
    "429.22|W-2|4|3|8|This is Rookies Model|2-2-0|424.92|469.08|W-1|3|2|9|Quinn's Wobbly "
    "Team|1-3-0|376.68|424.34|L-2|2|1|10|Fourth Down Frenzy (Riley)|0-4-0|376.52|539.36|L-4|1|4|"
)


def page(text: str) -> str:
    return f'<html><body>{text}</body><script>"varPRLeagueNumTeams" : 10,</script></html>'


def test_every_team_takes_its_matchup_projection():
    week = parse_league_week(page(LIVE_WEEK_6))
    by_name = {t.name: t.projected for t in week.teams}
    assert len(by_name) == 10
    assert by_name["Morgan's Comeback Tour"] == 112.65
    assert by_name["This is Rookies Model"] == 88.92
    assert by_name["Jordan's Ordinary Team"] == 66.05
    assert by_name["Lazy Sunday Legends"] == 119.98
    assert max(by_name.values()) < 150


def test_the_league_mean_is_a_week_not_a_season():
    week = parse_league_week(page(LIVE_WEEK_6))
    expected = (119.98 + 66.05 + 93.94 + 57.26 + 123.27 + 88.92 + 116.48 + 112.65
                + 108.60 + 101.33) / 10
    assert abs(week.mean_projected - expected) < 1e-9


def test_a_season_figure_never_reaches_the_mean():
    from fantasy_bot.ingest.yahoo_html import LeagueTeam, ParsedLeagueWeek

    week = ParsedLeagueWeek(teams=(
        LeagueTeam("A", 2, 2, 0, 100.0), LeagueTeam("B", 2, 2, 0, 110.0),
        LeagueTeam("C", 3, 1, 0, 468.84),
    ))
    assert week.mean_projected == 105.0
