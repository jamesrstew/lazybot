"""FAAB and season-simulation tests.

The behavioral assertions encode the reason this module exists: the same player
is worth wildly different amounts to different teams, and bidding on perceived
player quality rather than on your own playoff odds is the standard mistake.
"""

from __future__ import annotations

from fantasy_bot.decide.faab import BidContext, recommend_bid
from fantasy_bot.sim.season import (
    SeasonState,
    TeamStrength,
    marginal_playoff_value,
    simulate_playoff_odds,
)

LEAGUE = {"league_mean": 108.0, "league_sd": 24.0}
CURRENT = TeamStrength(108.0, 24.0)
IMPROVED = TeamStrength(109.5, 24.0)


class TestSeasonSimulation:
    def test_better_record_means_better_odds(self):
        odds = [
            simulate_playoff_odds(
                state=SeasonState(wins=w, losses=7 - w, weeks_remaining=10),
                mine=CURRENT, **LEAGUE, seed=1,
            )
            for w in range(0, 8)
        ]
        assert odds == sorted(odds)

    def test_stronger_team_means_better_odds(self):
        state = SeasonState(wins=4, losses=3, weeks_remaining=10)
        weak = simulate_playoff_odds(
            state=state, mine=TeamStrength(100.0, 24.0), **LEAGUE, seed=1
        )
        strong = simulate_playoff_odds(
            state=state, mine=TeamStrength(118.0, 24.0), **LEAGUE, seed=1
        )
        assert strong > weak + 0.2

    def test_season_over_is_deterministic(self):
        assert simulate_playoff_odds(
            state=SeasonState(wins=10, losses=3, weeks_remaining=0), mine=CURRENT, **LEAGUE
        ) == 1.0


class TestMarginalValueIsSituational:
    """The core claim. If these collapse, the module has no reason to exist.

    Every case states its league shape. These tests used to rely on the default,
    and they encoded a 6-of-12 intuition — "1-6 is hopeless" — that is simply
    false in league 424242, where 8 of 10 qualify and a 1-6 team is still at 44%
    with ten weeks to play. Asserting a record is near the bubble is asserting
    something about the league, so the league has to be in the test.
    """

    SIX_OF_TWELVE = {"playoff_teams": 6, "league_teams": 12}
    EIGHT_OF_TEN = {"playoff_teams": 8, "league_teams": 10}  # the real league

    def _gain(self, wins, losses, weeks=10, shape=None):
        return marginal_playoff_value(
            state=SeasonState(
                wins=wins, losses=losses, weeks_remaining=weeks,
                **(shape or self.SIX_OF_TWELVE),
            ),
            current=CURRENT, improved=IMPROVED, **LEAGUE,
        )

    def test_upgrade_is_worth_most_on_the_bubble(self):
        bubble = self._gain(3, 4)
        cooked = self._gain(1, 6)
        clinched = self._gain(7, 0)
        assert bubble > cooked * 1.5
        assert bubble > clinched * 5

    def test_a_hopeless_team_gains_little(self):
        # Hopeless is a property of the cut, not of the record. At 6 of 12 a 1-6
        # team is at 11.6%; at 8 of 10 the same record is at 44% and is the
        # bubble, which is why the shape is named rather than defaulted.
        assert self._gain(1, 6) < self._gain(3, 4)

    def test_what_counts_as_hopeless_depends_on_the_cut(self):
        """The same record, two leagues, opposite verdicts."""
        assert self._gain(1, 6, shape=self.EIGHT_OF_TEN) > self._gain(
            3, 4, shape=self.EIGHT_OF_TEN
        )
        assert self._gain(1, 6, shape=self.SIX_OF_TWELVE) < self._gain(
            3, 4, shape=self.SIX_OF_TWELVE
        )

    def test_an_unbeaten_team_gains_almost_nothing(self):
        assert self._gain(7, 0) < 0.01
        assert self._gain(7, 0, shape=self.EIGHT_OF_TEN) < 0.01

    def test_value_decays_as_the_season_ends(self):
        assert self._gain(4, 3, weeks=10) > self._gain(4, 3, weeks=3) > self._gain(4, 3, weeks=1)

    def test_no_weeks_left_means_no_value(self):
        assert self._gain(4, 3, weeks=0) == 0.0


class TestBidding:
    def test_passes_on_a_negligible_upgrade(self):
        r = recommend_bid(player_id="x", odds_gain=0.002, context=BidContext(100, 10))
        assert not r.worth_claiming
        assert r.bid == 0

    def test_bids_more_for_a_bigger_odds_gain(self):
        small = recommend_bid(player_id="x", odds_gain=0.01, context=BidContext(100, 10)).bid
        large = recommend_bid(player_id="x", odds_gain=0.05, context=BidContext(100, 10)).bid
        assert large > small * 2

    def test_bids_harder_as_the_season_shortens(self):
        """Unspent FAAB has no salvage value. Hoarding into December is an error."""
        early = recommend_bid(player_id="x", odds_gain=0.03, context=BidContext(100, 12)).bid
        late = recommend_bid(player_id="x", odds_gain=0.03, context=BidContext(100, 2)).bid
        assert late > early

    def test_never_exceeds_the_single_bid_cap(self):
        r = recommend_bid(player_id="x", odds_gain=0.50, context=BidContext(100, 1))
        assert r.bid <= 60

    def test_scales_with_remaining_budget(self):
        rich = recommend_bid(player_id="x", odds_gain=0.04, context=BidContext(100, 8)).bid
        poor = recommend_bid(player_id="x", odds_gain=0.04, context=BidContext(20, 8)).bid
        assert rich > poor
        assert poor >= 1

    def test_no_budget_means_no_bid(self):
        r = recommend_bid(player_id="x", odds_gain=0.05, context=BidContext(0, 8))
        assert not r.worth_claiming and r.bid == 0

    def test_a_claim_worth_making_always_bids_at_least_a_dollar(self):
        r = recommend_bid(player_id="x", odds_gain=0.006, context=BidContext(3, 12))
        assert r.worth_claiming and r.bid >= 1

    def test_reasoning_is_specific_enough_to_audit(self):
        r = recommend_bid(
            player_id="x", odds_gain=0.045,
            context=BidContext(100, 3, league_median_winning_bid=0.12),
        )
        assert "4.50pp" in r.reasoning
        assert "3 weeks" in r.reasoning
        assert "12%" in r.reasoning


class TestEndToEnd:
    def test_identical_player_gets_very_different_bids_by_situation(self):
        """The same player, three teams, three very different bids. This is the
        entire thesis of the module.

        Measured at 6 of 12: bubble $55, cooked $31, clinched $10. The strong
        claim is bubble against CLINCHED, because a banked spot really does make
        an upgrade worth almost nothing. Bubble against cooked is a genuine but
        narrower gap (4.74pp against 2.70pp), and the assertion here used to
        demand a 2x spread it no longer gets: the old scalar-threshold cut
        exaggerated how dead a 1-6 team is, and ranking against the actual field
        says such a team still has a live path.
        """
        bids = {}
        for label, (w, losses) in {"cooked": (1, 6), "bubble": (3, 4), "clinched": (7, 0)}.items():
            gain = marginal_playoff_value(
                # 6 of 12, stated: "cooked" and "bubble" only mean what this
                # test intends under a cut that half the league misses.
                state=SeasonState(
                    wins=w, losses=losses, weeks_remaining=10,
                    playoff_teams=6, league_teams=12,
                ),
                current=CURRENT, improved=IMPROVED, **LEAGUE,
            )
            bids[label] = recommend_bid(
                player_id="x", odds_gain=gain, context=BidContext(100, 10)
            ).bid
        assert bids["bubble"] > bids["cooked"] * 1.5
        assert bids["bubble"] > bids["clinched"] * 5
