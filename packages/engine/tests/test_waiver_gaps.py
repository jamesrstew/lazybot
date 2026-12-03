"""The things the waiver scan could not do at all.

Each of these was a silent hole rather than a bug: the code ran, reported
cleanly, and simply never produced the class of recommendation the strategy
documents say is most important.
"""

from __future__ import annotations

import pytest

from fantasy_bot.decide.strategy import posture_for
from fantasy_bot.decide.waiver_priority import WaiverPosition
from fantasy_bot.ingest.verify import VerificationReport
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
from fantasy_bot.ingest.yahoo_html import AvailablePlayer, ParsedMatchup, ParsedPlayer
from fantasy_bot.jobs.waivers import (
    _weeks_remaining,
    suggest_pickups,
    suggest_stashes,
)
from fantasy_bot.sim.season import SeasonState, TeamStrength
from fantasy_bot.sim.title import marginal_title_value

POSITION = WaiverPosition(priority=5, teams=10, resets_weekly=True)
LINEUP = [
    ("f_qb", "Filler QB", "QB", 20.0),
    ("f_rb1", "Filler RB1", "RB", 14.0),
    ("f_rb2", "Weak RB", "RB", 5.0),
    ("f_wr1", "Filler WR1", "WR", 13.0),
    ("f_wr2", "Filler WR2", "WR", 12.0),
    ("f_te", "Filler TE", "TE", 9.0),
    ("f_flex", "Filler Flex", "W/R/T", 10.0),
    ("f_k", "Filler K", "K", 8.0),
    ("f_def", "Filler DEF", "DEF", 7.0),
]


# The position a flex starter is given. `slot.split("/")[0]` made him a "W",
# eligible for no slot, which `lineup_holes` then read as an empty flex.
FLEX_FILLER = {"W/R/T": "WR"}


def snapshot(rows=LINEUP, *, totals=(106.64, 100.49)):
    players = [
        ParsedPlayer(pid, name, slot, "SF", FLEX_FILLER.get(slot, slot))
        for pid, name, slot, _ in rows
    ]
    return TeamSnapshot(
        team_id="9", team_name="Lazy Sunday Legends", league_name="L",
        players=players,
        projections={r[0]: r[3] for r in rows},
        matchup=ParsedMatchup(published_totals=totals),
        report=VerificationReport(),
    )


def available(pid, name, pos, proj, *, injury="", waiver=True):
    return AvailablePlayer(
        yahoo_id=pid, name=name, position=pos, team="KC",
        projection=proj, percent_rostered=20, injury=injury,
        waiver_until="Sep 16" if waiver else None,
    )


class TestThePlayoffWeeksAreNotDeadWeeks:
    """`weeks_remaining = max(0, 14 - week)` returned 0 from Week 14 onward.

    Playoff odds then collapsed to a certainty, so every candidate priced at
    exactly 0.00pp and the scan recommended nothing in all three playoff rounds
    — the phase whose own posture says "claim any player who improves this
    week's lineup by any amount".
    """

    def test_weeks_remaining_counts_this_week(self):
        assert _weeks_remaining(13) == 2
        assert _weeks_remaining(14) == 1  # was 0
        assert _weeks_remaining(15) == 0  # regular season really is over

    @pytest.mark.parametrize("week", [15, 16, 17])
    def test_a_real_upgrade_is_still_found_in_the_playoffs(self, week):
        state = SeasonState(
            wins=8, losses=5, weeks_remaining=0, playoff_teams=8, league_teams=10
        )
        out = suggest_pickups(
            snapshot=snapshot(),
            available=[available("x", "Breakout RB", "RB", 15.0)],
            state=state, league_mean=103.48, position=POSITION,
            posture=posture_for(week), week=week,
        )
        assert out, f"nothing recommended in week {week}"
        assert out[0].odds_gain > 0.0
        # Priced in this week's win probability, not in season-long odds.
        assert out[0].retained_points is None

    def test_a_bigger_upgrade_is_worth_more_in_the_playoffs(self):
        state = SeasonState(
            wins=8, losses=5, weeks_remaining=0, playoff_teams=8, league_teams=10
        )
        def gain(projection):
            out = suggest_pickups(
                snapshot=snapshot(),
                available=[available("x", "RB", "RB", projection)],
                state=state, league_mean=103.48, position=POSITION,
                posture=posture_for(16), week=16,
            )
            return out[0].odds_gain
        assert gain(18.0) > gain(10.0) > 0.0


STASH_STATE = SeasonState(
    wins=2, losses=2, weeks_remaining=10, playoff_teams=8, league_teams=10
)


class TestStashesAreReachableAtAll:
    """`effective_points` is 0.0 for anyone OUT or on IR, and it was applied to
    the CANDIDATE as well as to starters. An injured star's upgrade was
    therefore negative and he was discarded before being priced — which made
    "stash aggressively" and "both IR slots should almost always be full"
    unreachable by any code path in the engine.
    """

    def test_an_injured_star_is_invisible_to_the_normal_scan(self):
        out = suggest_pickups(
            snapshot=snapshot(),
            available=[available("x", "Injured Star", "RB", 17.0, injury="IR")],
            state=SeasonState(
                wins=2, losses=2, weeks_remaining=10, playoff_teams=8, league_teams=10
            ),
            league_mean=103.48, position=POSITION, posture=posture_for(8), week=8,
        )
        assert out == [], "an OUT player is not a this-week upgrade"

    def test_but_he_is_surfaced_as_a_stash(self):
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[available("x", "Injured Star", "RB", 17.0, injury="IR")],
            ir_free=2, posture=posture_for(8),
            state=STASH_STATE, league_mean=103.48,
        )
        assert len(found) == 1
        assert found[0].player.name == "Injured Star"
        assert found[0].beats_starter_by == pytest.approx(12.0)
        assert found[0].weakest_starter == "Weak RB"

    def test_a_healthy_free_agent_is_not_a_stash(self):
        """Stashes are the injured-player path. A healthy upgrade belongs in the
        normal scan, where it gets priced properly."""
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[available("x", "Healthy RB", "RB", 17.0)],
            ir_free=2, posture=posture_for(8),
            state=STASH_STATE, league_mean=103.48,
        )
        assert found == []

    def test_no_free_ir_slot_means_no_stash_suggestions(self):
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[available("x", "Injured Star", "RB", 17.0, injury="IR")],
            ir_free=0, posture=posture_for(8),
            state=STASH_STATE, league_mean=103.48,
        )
        assert found == []

    def test_stashing_stops_once_a_stash_cannot_return_in_time(self):
        """Week 13: the positioning phase sets stash_worthwhile False, because a
        player who is not back by Week 15 cannot pay off."""
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[available("x", "Injured Star", "RB", 17.0, injury="IR")],
            ir_free=2, posture=posture_for(13),
            state=STASH_STATE, league_mean=103.48,
        )
        assert found == []

    def test_a_stash_is_priced_only_conditionally_on_the_return_date(self):
        """The whole question is the return date, which Yahoo does not publish.
        Estimating it would be exactly the kind of confident guess this project
        has already had to walk back twice — so the engine prices the stash
        GIVEN the return and says nothing about whether it happens.

        This test used to assert `not hasattr(found[0], "odds_gain")`, which is
        a check on a NAME. It would have passed against a version that invented
        an unconditional probability under any other spelling, so it was close
        to vacuous; what follows checks the two properties that actually carry
        the argument.
        """
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[available("x", "Injured Star", "RB", 17.0, injury="IR")],
            ir_free=2, posture=posture_for(8),
            state=STASH_STATE, league_mean=103.48,
        )
        # No unconditional number, under any spelling.
        assert not hasattr(found[0], "odds_gain")

        # The conditional one is real and positive. This is the value a
        # PLAYOFF-odds objective scores at exactly zero, which is the reason
        # `playoff_weeks_only` exists and why it needed a caller.
        assert found[0].title_odds_if_he_returns > 0.0

        # And the number the JOB produced is the December-only one, not the
        # all-year one. Comparing two values computed here in the test would
        # have exercised sim/title.py and told us nothing about the call site:
        # written that way, this test passed against a `suggest_stashes` with
        # `playoff_weeks_only=False` — an unconditional price on an injured
        # player, which is the single thing it exists to forbid.
        current = TeamStrength(98.0, 24.0)   # the LINEUP fixture's starters
        improved = TeamStrength(98.0 + 12.0, 24.0)  # Injured Star over Weak RB
        priced = {"state": STASH_STATE, "current": current, "improved": improved,
                  "league_mean": 103.48, "league_sd": 24.0}
        december_only = marginal_title_value(**priced, playoff_weeks_only=True)
        all_year = marginal_title_value(**priced, upgrade_weeks=None)

        assert 0.0 < december_only < all_year
        assert found[0].title_odds_if_he_returns == pytest.approx(december_only)
        assert found[0].title_odds_if_he_returns != pytest.approx(all_year)

    def test_stash_ranking_is_unchanged_by_pricing_them(self):
        """Conditional title value is monotone in the margin at a fixed team
        state, so adding it is strictly more information and never a reorder.
        A stash list that reorders would be a behavior change nobody asked for.
        """
        found = suggest_stashes(
            snapshot=snapshot(),
            available=[
                available("a", "Small Stash", "RB", 12.0, injury="IR"),
                available("b", "Big Stash", "RB", 20.0, injury="IR"),
            ],
            ir_free=2, posture=posture_for(8),
            state=STASH_STATE, league_mean=103.48,
        )
        assert [s.player.name for s in found] == ["Big Stash", "Small Stash"]
        assert found[0].beats_starter_by > found[1].beats_starter_by
        assert found[0].title_odds_if_he_returns > found[1].title_odds_if_he_returns


class TestRoleChangesReachTheRanking:
    """The waiver memo's most valuable output — "this backup just inherited the
    job" — used to be prose, and NarrativeSubmission's own docstring says prose
    "influences nothing the optimizer does"."""

    STATE = SeasonState(
        wins=2, losses=2, weeks_remaining=10, playoff_teams=8, league_teams=10
    )

    def _run(self, role_changes):
        return suggest_pickups(
            snapshot=snapshot(),
            available=[available("x", "Inheriting Back", "RB", 6.5)],
            state=self.STATE, league_mean=103.48, position=POSITION,
            posture=posture_for(8), week=8, role_changes=role_changes,
        )

    def test_without_the_role_change_he_does_not_clear_the_bar(self):
        assert self._run({}) == []

    def test_with_it_he_is_ranked(self):
        out = self._run({"x": 1.5})
        assert out and out[0].player.name == "Inheriting Back"
        assert out[0].upgrade_points > 4.0
