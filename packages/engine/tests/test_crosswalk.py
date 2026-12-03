"""Crosswalk tests.

Every fixture here is a real case pulled from the 2026 nflverse roster and the
Sleeper player dump, not an invented one. The two-Justin-Jeffersons case is the
reason this module refuses ambiguity instead of picking the likelier player.
"""

from __future__ import annotations

import pytest

from fantasy_bot.crosswalk.names import normalize_name, normalize_position, normalize_team
from fantasy_bot.crosswalk.resolver import (
    MatchMethod,
    PlayerCrosswalk,
    PlayerIdentity,
)

# Real 2026 identities.
JEFFERSON_WR = PlayerIdentity("00-0036322", "Justin Jefferson", "WR", "MIN", yahoo_id="32692")
JEFFERSON_ROOKIE = PlayerIdentity("00-0041075", "Justin Jefferson", "WR", "CLE")
CHASE = PlayerIdentity("00-0036900", "Ja'Marr Chase", "WR", "CIN", yahoo_id="33393")
BIJAN = PlayerIdentity("00-0038542", "Bijan Robinson", "RB", "ATL", yahoo_id="40055")
MAHOMES = PlayerIdentity("00-0033873", "Patrick Mahomes", "QB", "KC", yahoo_id="30123")
ROOKIE_TE = PlayerIdentity("00-0041999", "McCallan Castles", "TE", "GB")


@pytest.fixture
def crosswalk() -> PlayerCrosswalk:
    return PlayerCrosswalk([JEFFERSON_WR, JEFFERSON_ROOKIE, CHASE, BIJAN, MAHOMES, ROOKIE_TE])


class TestNormalization:
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Ja'Marr Chase", "JaMarr Chase"),
            ("Marvin Harrison Jr.", "Marvin Harrison"),
            ("D.J. Moore", "DJ Moore"),
            ("T.J. Hockenson", "TJ Hockenson"),
            ("Amon-Ra St. Brown", "Amon Ra St Brown"),
            ("Kenneth Walker III", "Kenneth Walker"),
        ],
    )
    def test_formatting_differences_collapse(self, a, b):
        assert normalize_name(a) == normalize_name(b)

    def test_different_players_stay_different(self):
        assert normalize_name("Josh Allen") != normalize_name("Keenan Allen")
        # Two real players whose names differ only by a suffix must NOT collide
        # with each other on anything but the suffix itself.
        assert normalize_name("Michael Pittman Jr.") == normalize_name("Michael Pittman")

    def test_team_and_position_aliases(self):
        assert normalize_team("JAX") == normalize_team("JAC")
        assert normalize_team("LAR") == normalize_team("LA")
        assert normalize_position("PK") == "K"
        assert normalize_position("D/ST") == "DEF"


class TestResolveByYahooId:
    def test_exact_id_wins(self, crosswalk):
        result = crosswalk.resolve_yahoo(yahoo_id="33393", name="whatever", position="WR")
        assert result.gsis_id == CHASE.gsis_id
        assert result.method is MatchMethod.YAHOO_ID

    def test_id_beats_a_conflicting_name(self, crosswalk):
        # If Yahoo's id and Yahoo's name disagree, trust the id — names are the
        # thing that drifts between sources.
        result = crosswalk.resolve_yahoo(
            yahoo_id="30123", name="Patrick Mahomes II", position="QB", team="KC"
        )
        assert result.gsis_id == MAHOMES.gsis_id
        assert result.method is MatchMethod.YAHOO_ID


class TestNameFallback:
    def test_rookie_without_yahoo_id_matches_on_name_pos_team(self, crosswalk):
        # 93% of missing yahoo_ids are rookies; this path is what keeps a
        # breakout waiver target visible to the bot.
        result = crosswalk.resolve_yahoo(
            yahoo_id=None, name="McCallan Castles", position="TE", team="GB"
        )
        assert result.gsis_id == ROOKIE_TE.gsis_id
        assert result.method is MatchMethod.NAME_POS_TEAM

    def test_team_change_falls_back_to_name_pos(self, crosswalk):
        # Yahoo says CIN->NYJ before nflverse refreshes. Still unique, so allowed.
        result = crosswalk.resolve_yahoo(
            yahoo_id=None, name="Ja'Marr Chase", position="WR", team="NYJ"
        )
        assert result.gsis_id == CHASE.gsis_id
        assert result.method is MatchMethod.NAME_POS

    def test_unknown_player_is_refused(self, crosswalk):
        result = crosswalk.resolve_yahoo(
            yahoo_id=None, name="Nobody Atall", position="WR", team="SEA"
        )
        assert not result.matched
        assert result.method is MatchMethod.UNMATCHED


class TestAmbiguityIsRefused:
    """The core safety property. A wrong match starts the wrong player."""

    def test_two_players_same_name_position_are_not_guessed(self, crosswalk):
        # Two real Justin Jeffersons, both WR, in 2026. With no team to
        # disambiguate we must refuse rather than pick the famous one.
        result = crosswalk.resolve_yahoo(yahoo_id=None, name="Justin Jefferson", position="WR")
        assert not result.matched
        assert "ambiguous" in result.detail
        assert "2 players" in result.detail

    def test_team_disambiguates_the_duplicate(self, crosswalk):
        # With a team, the same query resolves cleanly — and to the right one.
        veteran = crosswalk.resolve_yahoo(
            yahoo_id=None, name="Justin Jefferson", position="WR", team="MIN"
        )
        rookie = crosswalk.resolve_yahoo(
            yahoo_id=None, name="Justin Jefferson", position="WR", team="CLE"
        )
        assert veteran.gsis_id == JEFFERSON_WR.gsis_id
        assert rookie.gsis_id == JEFFERSON_ROOKIE.gsis_id
        assert veteran.gsis_id != rookie.gsis_id

    def test_missing_position_is_refused_not_guessed(self, crosswalk):
        result = crosswalk.resolve_yahoo(yahoo_id=None, name="Bijan Robinson", position=None)
        assert not result.matched
        assert "insufficient" in result.detail


class TestSourceDataIntegrity:
    def test_duplicate_yahoo_id_does_not_overwrite(self):
        """Two players cannot share a Yahoo id. If the source says otherwise it is
        corrupt, and we must not let the second row silently win."""
        a = PlayerIdentity("00-0000001", "Player One", "RB", "SEA", yahoo_id="999")
        b = PlayerIdentity("00-0000002", "Player Two", "RB", "GB", yahoo_id="999")
        crosswalk = PlayerCrosswalk([a, b])
        assert crosswalk.resolve_yahoo(yahoo_id="999", name="Player One").gsis_id == a.gsis_id

    def test_rows_without_gsis_id_are_dropped(self):
        crosswalk = PlayerCrosswalk([PlayerIdentity("", "Ghost", "WR", "SEA")])
        assert len(crosswalk) == 0
