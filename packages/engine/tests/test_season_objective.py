"""Tests for the objective function itself.

`sim/season.py` and `sim/title.py` define what this bot is trying to maximise,
and until now neither had a test file. They were exercised only incidentally
through the waiver and trade tests, which assert relationships between numbers
rather than the numbers themselves — so an objective that was simply wrong could
and did pass everything.

The check that matters here needs no simulation and no data. **In a league where
k of n teams qualify, an average team makes the playoffs exactly k/n of the
time, wins a 3-round bracket exactly 1/8 of the time, and wins the title exactly
1/n of the time.** It is pure symmetry: if every team is identical, each is
equally likely to finish in any position.

Against that, the shipped model was wrong in three places at once:

    playoff odds   71.0%   should be 66.7% at 8 of 12, 80.0% at 8 of 10
    bracket odds    9.3%   should be 12.5%
    title odds      6.6%   should be 8.3% at 12 teams, 10.0% at 10

Each had a plausible-looking cause (a hand-tuned win-percentage cut, a
synthesised "the playoff field is stronger" lift) and none of them failed
loudly. This file is the thing that would have caught all three on day one.
"""

from __future__ import annotations

import pytest

from fantasy_bot.sim.season import (
    SeasonState,
    TeamStrength,
    marginal_playoff_value,
    simulate_playoff_odds,
)
from fantasy_bot.sim.title import (
    blend_strength,
    bracket_odds,
    marginal_title_value,
    playoff_participation,
    title_odds,
)

AVERAGE = TeamStrength(103.48, 24.0)  # the league's real mean, read 2026-09-14
LEAGUE = {"league_mean": 103.48, "league_sd": 24.0}
SIMS = 60_000

# (playoff_teams, league_teams). The first is league 424242 as it actually is.
SHAPES = [(8, 10), (8, 12), (6, 12), (4, 12), (2, 8)]


class TestSymmetryGroundTruth:
    """No simulation needed to know the answer, so the simulation must match."""

    @pytest.mark.parametrize(("playoff_teams", "league_teams"), SHAPES)
    def test_an_average_team_qualifies_at_the_symmetry_rate(
        self, playoff_teams, league_teams
    ):
        state = SeasonState(
            wins=0, losses=0, weeks_remaining=13,
            playoff_teams=playoff_teams, league_teams=league_teams,
        )
        got = simulate_playoff_odds(state=state, mine=AVERAGE, **LEAGUE, n_sims=SIMS, seed=11)
        assert got == pytest.approx(playoff_teams / league_teams, abs=0.015)

    def test_an_average_team_wins_an_eight_team_bracket_one_time_in_eight(self):
        """The `field_lift` term made this 9.3%. It added 4.0 points to every
        playoff opponent, on the theory that qualifiers are better than average
        — but it scaled that by the WEEKLY scoring sd (~24) rather than by the
        spread of team strength (measured 3.23 on the league page)."""
        got = bracket_odds(
            playoff_strength=AVERAGE, field_mean=103.48, field_sd=24.0,
            n_sims=200_000, seed=3,
        )
        assert got == pytest.approx(0.125, abs=0.01)

    def test_an_average_team_in_the_real_league_wins_the_title_one_year_in_ten(self):
        state = SeasonState(
            wins=0, losses=0, weeks_remaining=13, playoff_teams=8, league_teams=10
        )
        odds = title_odds(
            state=state, regular_season=AVERAGE, **LEAGUE, n_sims=SIMS, seed=5
        )
        assert odds.playoff_odds == pytest.approx(0.800, abs=0.02)
        assert odds.bracket_odds == pytest.approx(0.125, abs=0.015)
        assert odds.title_odds == pytest.approx(0.100, abs=0.015)


class TestTheCutIsARank:
    def test_a_stronger_team_qualifies_more_often(self):
        state = SeasonState(
            wins=0, losses=0, weeks_remaining=13, playoff_teams=8, league_teams=10
        )
        odds = [
            simulate_playoff_odds(
                state=state, mine=TeamStrength(103.48 + bump, 24.0),
                **LEAGUE, n_sims=SIMS, seed=7,
            )
            for bump in (-8.0, -4.0, 0.0, 4.0, 8.0)
        ]
        assert odds == sorted(odds)

    def test_rivals_records_change_the_answer(self):
        """Qualifying is a rank, so who else is ahead is part of the question.
        A scalar win threshold cannot express this at all."""
        base = {
            "wins": 4, "losses": 4, "weeks_remaining": 5,
            "playoff_teams": 8, "league_teams": 10,
        }
        weak_field = simulate_playoff_odds(
            state=SeasonState(**base, rival_wins=(2,) * 9),
            mine=AVERAGE, **LEAGUE, n_sims=SIMS, seed=3,
        )
        strong_field = simulate_playoff_odds(
            state=SeasonState(**base, rival_wins=(6,) * 9),
            mine=AVERAGE, **LEAGUE, n_sims=SIMS, seed=3,
        )
        assert weak_field > strong_field + 0.3

    def test_what_counts_as_a_bubble_record_depends_on_the_cut(self):
        """1-6 is nearly dead at 6 of 12 and a live bubble at 8 of 10. The bot
        used to hardcode a 0-0 record, which meant it never knew either way."""
        def odds(playoff_teams, league_teams):
            return simulate_playoff_odds(
                state=SeasonState(
                    wins=1, losses=6, weeks_remaining=10,
                    playoff_teams=playoff_teams, league_teams=league_teams,
                ),
                mine=AVERAGE, **LEAGUE, n_sims=SIMS, seed=9,
            )
        assert odds(6, 12) < 0.25
        assert odds(8, 10) > 0.35


class TestCommonRandomNumbers:
    """marginal_playoff_value is a difference of two simulations sharing a seed.

    That only cancels noise if both runs see the same opponents and the same
    underlying luck. The upgrade branch used to draw an extra block of normals
    partway through, shifting the stream — which left the answer three times
    noisier than the branch beside it, on a quantity whose decision threshold is
    around 1.2pp.
    """

    STATE = SeasonState(
        wins=3, losses=3, weeks_remaining=8, playoff_teams=8, league_teams=10
    )

    def test_a_full_length_upgrade_matches_the_unscoped_branch_exactly(self):
        """Upgrading for all 8 remaining weeks IS upgrading for the season, so
        the two code paths must agree to the last decimal rather than roughly."""
        scoped = marginal_playoff_value(
            state=self.STATE, current=AVERAGE, improved=TeamStrength(105.0, 24.0),
            **LEAGUE, seed=4, upgrade_weeks=8,
        )
        unscoped = marginal_playoff_value(
            state=self.STATE, current=AVERAGE, improved=TeamStrength(105.0, 24.0),
            **LEAGUE, seed=4,
        )
        assert scoped == pytest.approx(unscoped, abs=1e-12)

    def test_the_answer_is_stable_across_seeds(self):
        values = [
            marginal_playoff_value(
                state=self.STATE, current=AVERAGE, improved=TeamStrength(105.0, 24.0),
                **LEAGUE, seed=s, upgrade_weeks=4, n_sims=20_000,
            )
            for s in range(1, 21)
        ]
        spread = max(values) - min(values)
        # Measured at 0.0072 with pairing, against 0.024 without it.
        assert spread < 0.010


class TestDecemberIsWorthLessThanAllYear:
    def test_a_playoff_only_upgrade_is_worth_most_of_a_season_long_one(self):
        """The figure quoted throughout the docs. It was 64% for a 12-team
        league; the real league is 10 teams and it is about 68%."""
        state = SeasonState(
            wins=0, losses=0, weeks_remaining=13, playoff_teams=8, league_teams=10
        )
        all_year = marginal_title_value(
            state=state, current=AVERAGE, improved=TeamStrength(106.48, 24.0),
            **LEAGUE, n_sims=200_000, seed=5,
        )
        december = marginal_title_value(
            state=state, current=AVERAGE, improved=TeamStrength(106.48, 24.0),
            **LEAGUE, playoff_weeks_only=True, n_sims=200_000, seed=5,
        )
        assert december / all_year == pytest.approx(0.68, abs=0.08)

    def test_december_alone_is_never_worth_more_than_the_whole_season(self):
        state = SeasonState(
            wins=0, losses=0, weeks_remaining=13, playoff_teams=8, league_teams=10
        )
        for bump in (1.0, 3.0, 6.0):
            improved = TeamStrength(103.48 + bump, 24.0)
            all_year = marginal_title_value(
                state=state, current=AVERAGE, improved=improved,
                **LEAGUE, n_sims=SIMS, seed=5,
            )
            december = marginal_title_value(
                state=state, current=AVERAGE, improved=improved,
                **LEAGUE, playoff_weeks_only=True, n_sims=SIMS, seed=5,
            )
            assert 0.0 < december < all_year


class TestTitleValueKnowsHowLongThePickupLasts:
    """`marginal_title_value` had no duration concept, and `sim/season.py`
    documents exactly why that is dangerous: valuing a one-week streaming
    defense as a season-long upgrade "priced a +1.67 point pickup at 4.92pp and
    recommended bidding half a budget".

    The title version was worse, because P(title) has a bracket term and the
    duration-blind version credited every pickup with the full Week 15-17 gain.
    Measured against the live 2026-09-22 inputs, a one-week hold priced at
    **40-135x** its playoff-odds value (135x at +1.0, 42-49x above that) — and a
    one-week hold is a streaming defense,
    which is the single most common move this engine produces.
    """

    STATE = SeasonState(
        wins=1, losses=0, weeks_remaining=12, playoff_teams=8, league_teams=10
    )
    LIVE = {"league_mean": 103.26, "league_sd": 24.0}
    CURRENT = TeamStrength(113.84, 24.0)

    def _value(self, bump, hold, **kw):
        return marginal_title_value(
            state=self.STATE, current=self.CURRENT,
            improved=TeamStrength(113.84 + bump, 24.0),
            **self.LIVE, upgrade_weeks=hold, n_sims=SIMS, seed=11, **kw,
        )

    def _playoff_value(self, bump, hold):
        return marginal_playoff_value(
            state=self.STATE, current=self.CURRENT,
            improved=TeamStrength(113.84 + bump, 24.0),
            **self.LIVE, upgrade_weeks=hold, n_sims=SIMS, seed=11,
        )

    def test_a_one_week_hold_is_worth_far_less_than_a_season_long_one(self):
        assert self._value(1.67, 1) < self._value(1.67, 12) / 10

    def test_a_one_week_hold_is_not_worth_more_than_in_playoff_odds(self):
        """The regression a duration-blind swap fails by a factor of 46.

        A pickup gone by Week 5 collects none of the bracket term, so in title
        odds he must be worth LESS than the playoff-odds number, not more.
        """
        for bump in (1.0, 1.67, 4.0, 6.0):
            title = self._value(bump, 1)
            playoff = self._playoff_value(bump, 1)
            assert 0.0 < title < playoff, f"+{bump} at one week"

    def test_a_permanent_hold_is_worth_several_times_the_playoff_number(self):
        """The measured case Stream H was opened on. Playoff odds here are 97.8%
        — saturated — so a lasting upgrade is undervalued several times over.

        Measured 3.47x / 3.60x / 4.44x / 5.50x, so the bound is 3 to 6 and the
        prose says "several" rather than "three to five". An earlier name said
        three to five while the assertion allowed up to six and the largest
        measured value was 5.16 — the kind of gap that invites someone to
        "correct" the code to match the name.
        """
        for bump in (1.0, 1.67, 4.0, 6.0):
            ratio = self._value(bump, None) / self._playoff_value(bump, 12)
            assert 3.0 < ratio < 6.0, f"+{bump}: {ratio:.2f}x"

    def test_a_tenure_of_every_remaining_week_is_not_the_same_as_permanent(self):
        """This used to assert the two agree to 1e-12, and that was right until
        the bracket horizon landed. They now differ ON PURPOSE.

        `upgrade_weeks=12` means "an expected tenure of about twelve weeks",
        which against a fifteen-week horizon (twelve regular-season weeks plus
        three playoff rounds) keeps 77.9% of the bracket term. `None` means
        "permanent — he is in the Week 15 lineup" and keeps all of it. Duration
        cannot distinguish a Week-14 pickup who is yours through December from a
        defense streamed for one matchup, so the caller has to say which it is.

        What must STILL agree exactly is the regular-season half: the two code
        paths hand the same lineup to the same seeded simulation, and
        `marginal_playoff_value` — which has no bracket term — is where that is
        visible.
        """
        assert self._playoff_value(2.0, 12) == pytest.approx(
            self._playoff_value(2.0, None), abs=1e-12
        )
        tenure, permanent = self._value(2.0, 12), self._value(2.0, None)
        assert tenure < permanent
        assert playoff_participation(12, 12) == pytest.approx(0.7788, abs=0.001)

    def test_value_rises_with_duration_and_has_no_cliff(self):
        """`upgrade_weeks` is still the API for a tenure-shaped upgrade, and a
        boolean "held to the end" rule would hang a cliff on whatever integer a
        caller passes — the retired step function put a measured ~20x
        valuation step on SEASON_LONG_UPGRADE = 4.0 that way. Monotone, and no
        single week of assumed duration may move the answer by an order of
        magnitude.
        """
        values = [self._value(3.0, h) for h in range(1, 13)]
        assert values == sorted(values), values
        steps = [b / a for a, b in zip(values[:-1], values[1:], strict=True) if a > 0]
        assert max(steps) < 10.0, f"cliff of {max(steps):.1f}x in the curve"

    def test_playoff_weeks_only_still_ignores_duration(self):
        """It describes an upgrade that exists ONLY in Weeks 15-17, so there is
        no regular season for `upgrade_weeks` to scope. Passing one must not
        change the answer — a stash is priced by its December value alone."""
        a = self._value(3.0, 1, playoff_weeks_only=True)
        b = self._value(3.0, 12, playoff_weeks_only=True)
        assert a == pytest.approx(b, abs=1e-12)


class TestAPlayoffStrengthOfItsOwn:
    """`playoff_improved` prices December separately from the regular season,
    and only where that means something."""

    STATE = SeasonState(wins=1, losses=0, weeks_remaining=12,
                        playoff_teams=8, league_teams=10)
    CURRENT = TeamStrength(113.84, 24.0)
    IMPROVED = TeamStrength(117.84, 24.0)

    def value(self, **kw):
        return marginal_title_value(
            state=self.STATE, current=self.CURRENT, improved=self.IMPROVED,
            league_mean=103.26, league_sd=24.0, n_sims=20_000, **kw,
        )

    def test_equal_to_improved_it_changes_nothing(self):
        assert self.value(playoff_improved=self.IMPROVED) == pytest.approx(
            self.value(), abs=1e-12
        )

    def test_a_weaker_december_is_worth_less(self):
        weaker = TeamStrength(115.84, 24.0)
        assert self.value(playoff_improved=weaker) < self.value()

    @pytest.mark.parametrize(
        "conflict",
        [{"upgrade_weeks": 4}, {"reaches_playoffs": False},
         {"playoff_weeks_only": True}],
    )
    def test_it_refuses_a_combination_that_would_ignore_it(self, conflict):
        """Silently ignored is the failure mode: the caller believes December
        was discounted and it was not."""
        with pytest.raises(ValueError, match="playoff_improved"):
            self.value(playoff_improved=self.IMPROVED, **conflict)


class TestBlendStrength:
    """The mixture the bracket term prices a tenure-shaped upgrade through."""

    CURRENT = TeamStrength(110.0, 24.0)
    IMPROVED = TeamStrength(116.0, 24.0)

    def test_the_endpoints_are_the_two_lineups(self):
        assert blend_strength(self.CURRENT, self.IMPROVED, 0.0) == self.CURRENT
        assert blend_strength(self.CURRENT, self.IMPROVED, 1.0) == self.IMPROVED

    def test_it_is_a_mixture_not_an_interpolation(self):
        """At a half share the mean is halfway, and the spread is WIDER than
        either lineup's: the uncertainty about whether he is there is real
        variance. A linear interpolation of sd would return exactly 24.0."""
        half = blend_strength(self.CURRENT, self.IMPROVED, 0.5)
        assert half.mean == pytest.approx(113.0)
        assert half.sd == pytest.approx((24.0**2 + 0.25 * 6.0**2) ** 0.5)
        assert half.sd > 24.0


class TestPlayoffParticipation:
    """The share of an upgrade that survives to Weeks 15-17.

    A smoothing of a boolean, not a fitted model. What it must not do is credit
    a player who is gone by October with December production.
    """

    def test_a_one_week_hold_reaches_december_not_at_all(self):
        """Not exactly 0.0 — exp(1 - 12) is 1.7e-05 — and the test says so
        rather than rounding it into a claim the code does not make. What
        matters is that it is negligible against a bar measured in pp."""
        assert playoff_participation(1, 12) < 1e-4

    def test_the_share_is_relative_to_what_is_left_not_absolute(self):
        """A deliberate property, and the one most likely to surprise: the
        curve is a function of hold/remaining, so the same one-week hold is
        worth nothing in Week 3 and something in Week 13.

        That is the right direction — one week short of the end in December is
        a player who plausibly IS still on the roster, while one week of a
        twelve-week run is not — but it is an artifact of the ratio form rather
        than a measured survival rate, and it is written down here so the next
        reader finds it in a test instead of in a recommendation.
        """
        assert playoff_participation(1, 12) < playoff_participation(1, 2)
        assert playoff_participation(1, 2) < 0.4

    def test_only_a_permanent_hold_reaches_december_entirely(self):
        """The horizon runs to the end of the bracket, so a tenure equal to the
        remaining REGULAR season is not certainty — fifteen weeks of horizon
        against twelve weeks of expected tenure keeps 77.9%. Only `None`, which
        means permanent, keeps all of it."""
        assert playoff_participation(None, 12) == 1.0
        assert playoff_participation(12, 12) == pytest.approx(0.7788, abs=0.001)

    def test_a_one_week_hold_can_never_own_december_however_late_it_is(self):
        """The bug the horizon exists to kill. Dividing by `weeks_remaining`
        alone made this 1.000 at Week 14 — a defense streamed for one matchup
        collected the entire bracket term, and the job recommended it at 8.04pp
        against a 1.11pp bar. With three playoff rounds in the horizon a
        one-week hold tops out at exp(1 - 4/1) = 0.0498."""
        for weeks_remaining in (1, 2, 3, 6, 12):
            share = playoff_participation(1, weeks_remaining)
            assert share < 0.05, f"one-week hold at {weeks_remaining} weeks left"
        # And the ceiling is reached exactly at Week 14, where the old form said
        # 1.000 — the single most wrong cell in the table.
        assert playoff_participation(1, 1) == pytest.approx(0.0498, abs=0.0001)

    def test_it_decays_fast_rather_than_linearly(self):
        """Linear interpolation was tried first and gave a two-of-twelve-week
        hold 9% of December — enough that a +1.0 point pickup held two weeks
        outscored a +6.0 point pickup held one, on bracket value neither player
        is present to collect."""
        assert playoff_participation(2, 12) < 0.02
        assert playoff_participation(4, 12) < 0.20

    def test_it_is_monotone_and_bounded(self):
        shares = [playoff_participation(h, 12) for h in range(1, 13)]
        assert shares == sorted(shares)
        assert all(0.0 <= s <= 1.0 for s in shares)

    def test_duration_is_settled_before_the_horizon(self):
        """Guard ordering, and it was wrong. `weeks_remaining <= 1` was tested
        FIRST, so `upgrade_weeks=0` meant "no credit" at twelve weeks and "full
        credit" at one, and a negative `weeks_remaining` returned 1.0 — a +5.0
        upgrade "held zero weeks" priced at 6.82pp off a bracket already played.
        Unreachable in this league's schedule, and one schedule change away.

        The old version of this test asserted `(1, 1)`, `(1, 0)` and `(0, 12)` —
        none of the cases where the ordering shows.
        """
        assert playoff_participation(0, 12) == 0.0
        assert playoff_participation(0, 1) == 0.0
        assert playoff_participation(0, 0) == 0.0
        assert playoff_participation(-3, 12) == 0.0
        assert playoff_participation(-3, 1) == 0.0
        assert playoff_participation(1, -5) == 0.0
        # Still no division by zero, and no longer certainty.
        assert playoff_participation(1, 0) == pytest.approx(0.1353, abs=0.001)
        assert playoff_participation(None, 0) == 1.0
