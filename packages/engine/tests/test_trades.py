"""Trade evaluation tests.

The autonomy boundary is the most important thing asserted here. The user said the
bot may auto-reject clearly bad offers but must never accept or propose without
approval. Getting that wrong is a league-politics incident, not a bug report.
"""

from __future__ import annotations

from fantasy_bot.decide.trades import (
    TradeOffer,
    Verdict,
    evaluate_offer,
)
from fantasy_bot.sim.season import SeasonState, TeamStrength

BUBBLE = SeasonState(wins=4, losses=3, weeks_remaining=10)
LEAGUE = {"league_mean": 108.0, "league_sd": 24.0}
OFFER = TradeOffer(transaction_key="461.l.1.pt.2", giving=["a"], receiving=["b"])


def evaluate(current_mean, after_mean, *, state=BUBBLE, roster_after=16, offer=OFFER):
    return evaluate_offer(
        offer=offer,
        state=state,
        current=TeamStrength(current_mean, 24.0),
        after_trade=TeamStrength(after_mean, 24.0),
        roster_size_after=roster_after,
        **LEAGUE,
    )


class TestAutonomyBoundary:
    """The bot's leash. These are the tests that matter most."""

    def test_only_auto_reject_may_act_without_approval(self):
        for current, after in [(108, 100), (108, 107), (108, 110), (108, 118)]:
            e = evaluate(current, after)
            if e.may_act_without_approval:
                assert e.verdict is Verdict.AUTO_REJECT

    def test_a_great_offer_still_waits_for_approval(self):
        """Even a clearly winning trade must not be auto-accepted."""
        e = evaluate(100.0, 120.0)
        assert e.verdict is Verdict.STRONG_ACCEPT
        assert not e.may_act_without_approval

    def test_a_terrible_offer_is_auto_rejected(self):
        e = evaluate(112.0, 100.0)
        assert e.verdict is Verdict.AUTO_REJECT
        assert e.may_act_without_approval
        assert e.odds_change < 0


class TestValuation:
    def test_verdict_tracks_the_odds_change(self):
        losing = evaluate(112.0, 104.0)
        neutral = evaluate(108.0, 108.2)
        winning = evaluate(104.0, 112.0)
        assert losing.odds_change < neutral.odds_change < winning.odds_change
        assert losing.verdict in (Verdict.AUTO_REJECT, Verdict.REJECT_SUGGESTED)
        assert neutral.verdict is Verdict.NEUTRAL
        assert winning.verdict in (Verdict.CONSIDER, Verdict.STRONG_ACCEPT)

    def test_the_same_upgrade_matters_less_to_a_hopeless_team(self):
        """Playoff odds, not player value. A team with no path gains little from
        any upgrade, so it should not pay a premium for one.

        The league shape is stated rather than defaulted. "1-6 is hopeless" is
        true when 6 of 12 qualify and false when 8 of 10 do, which is the real
        league — there a 1-6 team is at 44% and is the one on the bubble.
        """
        six_of_twelve = {"playoff_teams": 6, "league_teams": 12}
        bubble = evaluate(
            108.0, 112.0, state=SeasonState(3, 4, weeks_remaining=10, **six_of_twelve)
        )
        cooked = evaluate(
            108.0, 112.0, state=SeasonState(1, 6, weeks_remaining=10, **six_of_twelve)
        )
        assert bubble.odds_change > cooked.odds_change * 1.5

    def test_a_clinched_team_gains_almost_nothing(self):
        """The version of the above that holds in THIS league, where the way to
        be insensitive to an upgrade is to have already banked the spot."""
        real = {"playoff_teams": 8, "league_teams": 10}
        bubble = evaluate(
            108.0, 112.0, state=SeasonState(1, 6, weeks_remaining=10, **real)
        )
        clinched = evaluate(
            108.0, 112.0, state=SeasonState(7, 0, weeks_remaining=10, **real)
        )
        assert bubble.odds_change > clinched.odds_change * 5

    def test_a_trade_in_a_decided_season_is_worth_nothing(self):
        e = evaluate(108.0, 118.0, state=SeasonState(4, 3, weeks_remaining=0))
        assert e.odds_change == 0.0
        assert e.verdict is Verdict.NEUTRAL


class TestRosterLegality:
    def test_a_trade_that_breaks_the_roster_is_never_recommended(self):
        """An illegal lineup forfeits games regardless of player quality, so
        legality overrides a favorable valuation."""
        e = evaluate(100.0, 120.0, roster_after=11)
        assert e.verdict is Verdict.NEUTRAL
        assert e.warnings
        assert "legal lineup" in e.warnings[0]

    def test_a_bad_offer_that_also_breaks_the_roster_is_not_auto_rejected(self):
        """It needs a human: the warning is information the user should see rather
        than something to silently dispose of."""
        e = evaluate(112.0, 100.0, roster_after=11)
        assert not e.may_act_without_approval
        assert e.warnings

    def test_a_legal_roster_produces_no_warnings(self):
        assert evaluate(108.0, 110.0, roster_after=16).warnings == []


class TestReasoning:
    def test_reasoning_is_auditable(self):
        e = evaluate(104.0, 112.0)
        assert "pp" in e.reasoning
        assert "4-3" in e.reasoning
        assert "10 weeks left" in e.reasoning

    def test_reasoning_records_the_shape_of_the_deal(self):
        offer = TradeOffer(transaction_key="k", giving=["a", "b"], receiving=["c"])
        e = evaluate(108.0, 112.0, offer=offer)
        assert "Giving 2, receiving 1" in e.reasoning
