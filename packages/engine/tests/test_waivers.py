"""Waiver suggestion tests.

Two failures shaped this module and each has a test here:

  * Ranking by projection. Yahoo's available list is topped by quarterbacks —
    Tyler Shough at 18.37 — every one of them worthless to a team already
    starting Josh Allen at 21.17. Value is the UPGRADE over who they replace.

  * Valuing a streamer as a season-long upgrade. The season simulator applied an
    improvement to every remaining week, so a +1.67 point defense held for one
    week priced at 4.92pp of playoff odds and drew a recommendation to bid half
    the season budget. Correctly scoped to one week it is worth -0.02pp.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ActionStatus, ProposedAction, require_utc
from fantasy_bot.decide.strategy import posture_for
from fantasy_bot.decide.waiver_priority import (
    ClaimDecision,
    WaiverPosition,
    claim_threshold,
    decide_add,
    decide_claim,
    free_agent_threshold,
)
from fantasy_bot.execute.executor import ActionKind
from fantasy_bot.ingest.league_settings import LeagueSettings, WaiverType
from fantasy_bot.ingest.verify import VerificationReport
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot, TeamStanding
from fantasy_bot.ingest.yahoo_html import (
    AvailablePlayer,
    LeagueTeam,
    ParsedLeagueWeek,
    ParsedMatchup,
    ParsedPlayer,
    TeamRecord,
)
from fantasy_bot.jobs.locks import next_lock, next_waiver_run
from fantasy_bot.jobs.waivers import (
    BRACKET_RETENTION_RATIO,
    MIN_UPGRADE_POINTS,
    UPGRADE_RETENTION,
    VALUATION_KEY,
    WaiverSuggestion,
    _duration,
    _valuation,
    candidate_title_value,
    choose_drop,
    protected_ids,
    reference_floor,
    retained_upgrade,
    run_waiver_scan,
    submittable,
    suggest_pickups,
    suggest_stashes,
    to_action,
    unconfirmed,
)
from fantasy_bot.projections.availability import LASTING_SHARE, Designation
from fantasy_bot.sim.season import SeasonState, TeamStrength, marginal_playoff_value
from fantasy_bot.sim.title import marginal_title_value

LEAGUE = "470.l.424242"

# The real league: 10 teams, 8 of them qualify. Read off the league page, which
# reports varPRLeagueNumTeams: 10 — the settings page's "Max Teams: 12" is the
# league's capacity, not its size.
STATE = SeasonState(
    wins=2, losses=2, weeks_remaining=10, playoff_teams=8, league_teams=10
)
POSITION = WaiverPosition(priority=5, teams=10)
# Week 8: the churn phase, where the waiver bar sits at its neutral 1.0x.
WEEK = 8
POSTURE = posture_for(WEEK)


# A realistic full lineup. The team total matters: the season simulator prices
# an upgrade against the league, so a one-player fixture scoring 5 points
# against a 107-point league is hopeless and every upgrade correctly values at
# zero — which looks like a broken optimizer but is a broken fixture.
FILLER = [
    ("f_qb", "Filler QB", "QB", 20.0),
    ("f_rb", "Filler RB", "RB", 14.0),
    ("f_wr1", "Filler WR1", "WR", 13.0),
    ("f_wr2", "Filler WR2", "WR", 12.0),
    ("f_wr3", "Filler WR3", "WR", 11.0),
    ("f_te", "Filler TE", "TE", 9.0),
    ("f_flex", "Filler Flex", "W/R/T", 10.0),
    ("f_k", "Filler K", "K", 8.0),
    ("f_def", "Filler DEF", "DEF", 7.0),
]


# The position a flex starter is given. It was `slot.split("/")[0]`, which made
# him a "W" -- eligible for no slot at all -- and left this fixture one RB short
# of the league's real lineup (weekly.SLOTS: two RB, two WR). That was inert
# until `lineup_holes` read the roster as the lineup job does and found a hole
# in every test. An RB, because that is what the real roster starts there.
FLEX_FILLER = {"W/R/T": "RB"}


def snapshot(starters: list[tuple[str, str, str, float]]) -> TeamSnapshot:
    """Build a snapshot from the given starters plus filler up to a real lineup.

    Filler slots that collide with a provided starter are dropped, so a caller
    can override exactly the slot under test.
    """
    provided_slots = {s[2] for s in starters}
    rows = list(starters) + [f for f in FILLER if f[2] not in provided_slots]
    players = [
        ParsedPlayer(pid, name, slot, "SF", FLEX_FILLER.get(slot, slot))
        for pid, name, slot, _ in rows
    ]
    return TeamSnapshot(
        team_id="9", team_name="Mine", league_name="L",
        players=players,
        projections={r[0]: r[3] for r in rows},
        matchup=ParsedMatchup(published_totals=()),
        report=VerificationReport(),
    )


def available(pid, name, pos, proj, *, waiver=True, rostered=30):
    return AvailablePlayer(
        yahoo_id=pid, name=name, position=pos, team="KC",
        projection=proj, percent_rostered=rostered,
        waiver_until="Sep 16" if waiver else None,
    )


class TestValueIsTheUpgradeNotTheProjection:
    def test_a_high_projection_behind_a_better_starter_is_worthless(self):
        """Tyler Shough at 18.37 is not an upgrade over Josh Allen at 21.17."""
        snap = snapshot([("qb", "Josh Allen", "QB", 21.17)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Tyler Shough", "QB", 18.37)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert out == []

    def test_a_real_upgrade_is_found(self):
        snap = snapshot([("rb", "Weak RB", "RB", 5.0)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Breakout RB", "RB", 14.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert len(out) == 1
        assert out[0].player.name == "Breakout RB"
        assert out[0].replaces_name == "Weak RB"
        assert out[0].upgrade_points == pytest.approx(9.0)

    def test_it_replaces_the_weakest_eligible_starter(self):
        snap = snapshot(
            [("rb1", "Stud RB", "RB", 18.0), ("rb2", "Weak RB", "RB", 6.0)]
        )
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Better RB", "RB", 16.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        # Not Weak RB: the lineup that will be set has him on the bench, with the
        # 10.0 flex back at RB and the 11.0 WR at flex.
        assert out[0].replaces_name == "Filler Flex"

    def test_a_wr_cannot_take_the_te_slot(self):
        """He may take the flex — which the fixture provides — but never the TE
        slot, no matter how much better he projects."""
        snap = snapshot([("te", "Weak TE", "TE", 4.0)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Good WR", "WR", 15.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert all(s.replaces_name != "Weak TE" for s in out)

    def test_a_te_can_take_the_te_slot(self):
        snap = snapshot([("te", "Weak TE", "TE", 4.0)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Good TE", "TE", 13.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert out and out[0].replaces_name == "Weak TE"


class TestADesignatedStarterIsNeverTheCut:
    """The real Week 7 page (captured 2026-09-24): Price Questionable at flex,
    Reed and Pierce Out. Once designations parsed, the Questionable discount
    turned Gainwell's +0.70 into +1.65 and made Price the "displaced starter" --
    a submittable claim that cut him. The discount may rank a move; it may not
    justify cutting a starter."""

    FIXTURES = Path(__file__).parent / "fixtures"

    def scan(self, price_injury, *, queue=10, week=None):
        from fantasy_bot.ingest.yahoo_html import (
            parse_available_players,
            parse_page_week,
            parse_player_points,
            parse_projections,
            parse_roster,
        )

        page = (self.FIXTURES / "mine_team9_week7_bye.html").read_text()
        week = week or parse_page_week(page)
        players = [
            replace(p, injury=price_injury) if p.name == "Jadarian Price" else p
            for p in parse_roster(page).players
        ]
        snap = TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L", players=players,
            projections=parse_projections(page),
            matchup=ParsedMatchup(published_totals=(100.0, 112.0)),
            report=VerificationReport(), week=week, points=parse_player_points(page),
        )
        wire = parse_available_players((self.FIXTURES / "players_listing.html").read_text())
        return suggest_pickups(
            snapshot=snap, available=wire,
            state=SeasonState(wins=3, losses=2, weeks_remaining=8, playoff_teams=8,
                              league_teams=10),
            league_mean=103.0, position=WaiverPosition(priority=queue, teams=10),
            posture=posture_for(week), week=week,
        )

    @pytest.mark.parametrize("week", [7, 15])
    @pytest.mark.parametrize("queue", [1, 10])
    @pytest.mark.parametrize("designation", ["Q", "D", "O", "SUSP"])
    def test_a_designated_starter_is_never_cut_for_his_discount(
        self, designation, queue, week
    ):
        # Week 15 is the one-week path the original finding hit hardest.
        out = self.scan(designation, queue=queue, week=week)
        assert all(s.drop_name != "Jadarian Price" for s in out)
        assert submittable(out, protected=frozenset()) is None

    def test_the_lineup_that_will_be_set_has_no_room_for_him(self):
        """The page has Price at flex, but the lineup that will be set starts
        Hubbard (10.63) there, and Gainwell (10.44) beats nobody who starts."""
        assert "Kenny Gainwell" not in [s.player.name for s in self.scan("Q")]


class TestStreamingIsNotASeasonUpgrade:
    def test_streaming_positions_are_this_week_only(self):
        """`None` is an answer, not a missing value: a defense is priced as one
        week at face value rather than as a retained edge. At any size."""
        for bump in (1.67, 2.0, 6.0, 60.0):
            assert retained_upgrade("DEF", bump) is None
            assert retained_upgrade("K", bump) is None
            assert retained_upgrade("dst", bump) is None

    def test_and_the_alert_says_this_week_only(self):
        """Its rendering is covered end to end by
        `test_the_alert_states_the_points_it_was_priced_on`, which drives the
        same line of `_message`. This covers the other branch of it."""
        assert _duration(None) == "for this week only"
        assert _duration(2.0).startswith("priced at +2.0 pts/week from here on")

    def test_a_skill_pickup_is_charged_the_measured_share_of_his_upgrade(self):
        """Pinned to the probe's printed fit, not to the function itself: a
        test that compares `retained_upgrade` against `retained_upgrade` passes
        whatever shape it has, which is how a reshaped curve got past the suite
        once already."""
        assert UPGRADE_RETENTION == 0.631
        assert BRACKET_RETENTION_RATIO == 0.736
        for bump, expected in ((1.0, 0.631), (2.0, 1.262), (4.0, 2.524), (10.0, 6.31)):
            assert retained_upgrade("WR", bump) == pytest.approx(expected)

    def test_there_is_no_boundary_anywhere(self):
        """The retired step function charged a third of the season at +3.99
        and all of it at +4.00. A proportional charge has no boundary at all:
        a tenth of a point of upgrade is worth the same tenth everywhere."""
        steps = {
            round(retained_upgrade("RB", (i + 1) / 10) - retained_upgrade("RB", i / 10), 9)
            for i in range(0, 150)
        }
        assert steps == {round(UPGRADE_RETENTION / 10, 9)}

    def test_position_does_not_move_a_skill_players_retention(self):
        """Pooled across RB/WR/TE/QB, and said so in the probe. If this ever
        splits by position it must be because a fit did, not because a branch
        crept in."""
        assert len({retained_upgrade(p, 3.0) for p in ("QB", "RB", "WR", "TE")}) == 1

    def test_a_streamed_defense_is_priced_as_exactly_one_week(self):
        """The branch the evidence never questioned, pinned to the valuation it
        must produce -- not merely to `None`, which a streamer priced as a
        whole-season upgrade would also have returned."""
        gain, retained = candidate_title_value(
            state=LIVE_STATE, current=LIVE_TEAM, upgrade=6.0,
            position="DEF", league_mean=LIVE_MEAN,
        )
        one_week = marginal_title_value(
            state=LIVE_STATE, current=LIVE_TEAM,
            improved=TeamStrength(LIVE_TEAM.mean + 6.0, 24.0),
            league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=1,
            reaches_playoffs=False, n_sims=50_000,
        )
        assert retained is None
        assert gain == pytest.approx(one_week, abs=1e-12)

    def test_a_marginal_defense_is_not_worth_the_budget(self):
        """The exact case that produced a $50 bid on +1.67 points."""
        snap = snapshot([("def", "Steelers", "DEF", 6.07)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Jaguars", "DEF", 7.74)],
            state=SeasonState(0, 0, weeks_remaining=12, playoff_teams=8, league_teams=12),
            league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        # Dropped entirely, or flagged as not worth burning the queue position.
        assert not out or not out[0].claim.should_claim


class TestSafety:
    def test_never_suggests_a_player_already_rostered(self):
        snap = snapshot([("dupe", "Already Mine", "RB", 5.0)])
        out = suggest_pickups(
            snapshot=snap, available=[available("dupe", "Already Mine", "RB", 15.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert out == []

    def test_players_without_a_projection_are_skipped(self):
        snap = snapshot([("rb", "Weak RB", "RB", 3.0)])
        out = suggest_pickups(
            snapshot=snap, available=[available("x", "Unknown", "RB", 0.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert out == []

    def test_free_agents_are_distinguished_from_waiver_claims(self):
        snap = snapshot([("rb", "Weak RB", "RB", 4.0)])
        out = suggest_pickups(
            snapshot=snap,
            available=[available("x", "Free Guy", "RB", 14.0, waiver=False)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert len(out) == 1
        assert not out[0].is_claim

    def test_suggestions_are_capped(self):
        snap = snapshot([("rb", "Weak RB", "RB", 2.0)])
        many = [available(f"p{i}", f"RB {i}", "RB", 12.0 + i * 0.1) for i in range(20)]
        out = suggest_pickups(
            snapshot=snap, available=many, state=STATE,
            league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert len(out) <= 5

    def test_ranked_by_odds_gain(self):
        snap = snapshot([("rb", "Weak RB", "RB", 3.0)])
        out = suggest_pickups(
            snapshot=snap,
            available=[available("a", "Small", "RB", 8.0), available("b", "Big", "RB", 16.0)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )
        assert out[0].player.name == "Big"


class TestOnlyOneMoveIsEverSubmitted:
    """One per run, and the engine's own valuation is why.

    `decide_claim` prices every claim against the CURRENT waiver position and
    says plainly that claiming "drops you to last", so the second claim in a
    week would be valued at a position the first one already spent. It is also
    what the queue allows: `uq_action_one_open_per_kind` permits exactly one
    open proposal per (league, week, kind).
    """

    def suggestion(
        self, pid, name, *, drop_id="d1", claim=True, should=True, replaceable=True
    ):
        return WaiverSuggestion(
            player=available(pid, name, "WR", 12.0, waiver=claim),
            replaces_name=f"starter-{drop_id}",
            replaces_id=drop_id,
            upgrade_points=2.0,
            odds_gain=0.02,
            retained_points=1.2,
            claim=ClaimDecision(pid, should, 0.02, 0.01, "because"),
            drop_id=drop_id,
            drop_name=f"cut-{drop_id}",
            drop_replaceable=replaceable,
        )

    def test_the_top_ranked_move_is_the_one_taken(self):
        ranked = [self.suggestion("a", "Best"), self.suggestion("b", "Second")]
        assert submittable(ranked, protected=frozenset()).player.name == "Best"

    def test_a_claim_below_its_bar_is_refused_by_the_backstop(self):
        """Names what it actually covers.

        This exercises `submittable`'s UNREACHABLE backstop, not the bar. A
        sub-bar claim never becomes a suggestion in the first place —
        `suggest_pickups` drops it — so reading this as coverage of the claim
        threshold would be reading coverage that does not exist. The real bar is
        tested in `TestSafety`, against `suggest_pickups`.
        """
        below = self.suggestion("a", "Marginal", should=False)
        assert submittable([below], protected=frozenset()) is None

    def test_a_free_agent_below_its_own_bar_is_refused_by_the_backstop_too(self):
        """This asserted the opposite until 2026-09-24, when a free agent was
        gated by a quarter of the claim bar and its `should_claim` carried the
        CLAIM verdict it never faced. `decide_add` now gives it a real verdict
        against its own bar, and this backstop is the last check before an
        irreversible drop, so it covers both kinds."""
        fa = self.suggestion("a", "Free", claim=False, should=False)
        assert submittable([fa], protected=frozenset()) is None

    def test_a_drop_the_wire_cannot_replace_is_never_proposed(self):
        """Gate 6. The move is still advice; it just never becomes a row."""
        irreplaceable = self.suggestion("a", "Best", replaceable=False)
        fine = self.suggestion("b", "Second", drop_id="d2")
        assert submittable([irreplaceable], protected=frozenset()) is None
        assert submittable([irreplaceable, fine], protected=frozenset()) is fine

    def test_a_suggestion_that_never_asked_is_not_proposable(self):
        """Fail closed. A suggestion built without `choose_drop`'s answer --
        a new call site, a refactor that drops the keyword -- must not become
        a proposal by default."""
        unasked = WaiverSuggestion(
            player=available("a", "Best", "WR", 12.0),
            replaces_name="s", replaces_id="s", upgrade_points=2.0,
            odds_gain=0.02, retained_points=1.2,
            claim=ClaimDecision("a", True, 0.02, 0.01, "because"),
            drop_id="d1", drop_name="cut-d1",
        )
        assert submittable([unasked], protected=frozenset()) is None

    def test_ranked_by_surplus_over_each_moves_own_bar(self):
        """A claim spends the queue position and a free agent spends nothing.
        Ranked on raw gain, the review's example -- a claim worth 2.45pp against
        a 2.37pp bar over a free agent worth 2.40pp against 0.60pp -- submits
        the claim and burns position one for 0.05pp over a move that costs
        nothing. Driven here through the job: the claim is worth more in raw
        title odds and clears its bar, and the free agent still goes first."""
        snap = snapshot([("wr_weak", "Weak WR", "WR", 5.0)])
        out = suggest_pickups(
            snapshot=snap,
            available=[
                available("c", "Claim WR", "WR", 11.0, waiver=True),
                available("f", "Free WR", "WR", 10.8, waiver=False),
            ],
            state=LIVE_STATE, league_mean=LIVE_MEAN,
            position=WaiverPosition(1, 10), posture=posture_for(3), week=3,
        )
        # The job, end to end: the free agent is first even though the claim
        # is worth more in raw title odds.
        assert [s.player.name for s in out] == ["Free WR", "Claim WR"]
        assert out[1].odds_gain > out[0].odds_gain
        # And `submittable` takes the head of that order.
        assert submittable(out, protected=frozenset()).player.name == "Free WR"

    def test_a_protected_player_is_skipped_and_the_next_move_taken(self):
        """The protection is about that player, not about the week."""
        ranked = [
            self.suggestion("a", "Best", drop_id="keep-me"),
            self.suggestion("b", "Second", drop_id="droppable"),
        ]
        chosen = submittable(ranked, protected=frozenset({"keep-me"}))
        assert chosen.player.name == "Second"

    def test_nothing_worth_doing_submits_nothing(self):
        assert submittable([], protected=frozenset()) is None


class TestTheWaiverAction:
    """`to_action`, which has to satisfy D3 the way the lineup one does."""

    def suggestion(self, *, claim=True):
        return WaiverSuggestion(
            player=available("34008", "Alec Pierce", "WR", 11.0, waiver=claim),
            replaces_name="Jared Goff",
            replaces_id="29235",
            upgrade_points=2.0,
            odds_gain=0.02,
            retained_points=1.2,
            claim=ClaimDecision("34008", True, 0.02, 0.01, "clears the bar"),
            drop_id="41804",
            drop_name="Jaylen Wright",
        )

    def test_both_modes_carry_the_same_kind(self):
        """ONE kind, deliberately, and it is a correctness requirement.

        Both uniqueness indexes are scoped by `kind`, so emitting the PREDICTED
        mode meant a player whose waiver status flipped mid-week produced two
        independent open rows for the same two players — neither able to see
        the other, both eligible to fire, and the second one submitting a
        second transaction because a queued claim leaves the add player
        correctly absent from the roster.

        Predicting the mode here was never necessary: Yahoo decides from the
        player's status at write time and `_confirm` observes which happened.
        """
        claim = to_action(self.suggestion(claim=True), league_key=LEAGUE, week=3)
        add = to_action(self.suggestion(claim=False), league_key=LEAGUE, week=3)
        assert claim.kind is ActionKind.ADD_DROP
        assert add.kind is ActionKind.ADD_DROP
        # The distinction the user reads is in the summary, not the kind.
        assert claim.summary.startswith("Claim ")
        assert add.summary.startswith("Add ")

    def test_the_key_is_the_three_part_form_the_queue_requires(self):
        """`Action.league_key` RAISES on any other shape rather than guessing."""
        action = to_action(self.suggestion(), league_key=LEAGUE, week=3)
        assert action.league_key == LEAGUE
        assert action.idempotency_key.count("|") == 2

    def test_the_same_two_players_hash_the_same_in_either_mode(self):
        """Yahoo decides claim-versus-immediate from the player's status, not
        from anything we send, so this is ONE decision. `kind` partitions the
        row as the third index column without entering the fingerprint."""
        claim = to_action(self.suggestion(claim=True), league_key=LEAGUE, week=3)
        add = to_action(self.suggestion(claim=False), league_key=LEAGUE, week=3)
        assert claim.decision_hash == add.decision_hash
        # Same kind too, so the two collapse onto ONE row rather than two open
        # ones the indexes cannot relate. See test_both_modes_carry_the_same_kind.
        assert claim.kind is add.kind

    def test_a_different_week_is_a_different_decision(self):
        a = to_action(self.suggestion(), league_key=LEAGUE, week=3)
        b = to_action(self.suggestion(), league_key=LEAGUE, week=4)
        assert a.decision_hash != b.decision_hash

    def test_the_payload_carries_bare_ids_not_player_keys(self):
        """Full `{game_key}.p.{id}` keys are minted at execute time from the
        game key in the idempotency key, so a decision made in one season can
        never address another."""
        payload = to_action(self.suggestion(), league_key=LEAGUE, week=3).payload
        assert payload["add_id"] == "34008"
        assert ".p." not in payload["add_id"]
        # The CHOSEN drop, not the displaced starter. `replaces_id` is 29235
        # (Jared Goff, a starter); the roster can afford to lose 41804 instead.
        # Sending the displaced starter here would cut a starter to make room
        # while the bench sat untouched.
        assert payload["drop_id"] == "41804"
        assert payload["drop_id"] != self.suggestion().replaces_id

    def test_the_summary_names_both_players(self):
        """`advisory.render` has no per-kind body logic, so anything not in the
        summary or rationale never reaches the user on the advisory path."""
        action = to_action(self.suggestion(), league_key=LEAGUE, week=3)
        assert "Alec Pierce" in action.summary
        # The player actually CUT, which is what the user is being asked to veto.
        # Naming the displaced starter here would describe a move the bot is
        # not making.
        assert "Jaylen Wright" in action.summary
        assert "Jared Goff" not in action.summary
        assert action.rationale == "clears the bar"

    def test_the_key_is_stable_across_processes(self):
        """blake2b, not hash(). CPython salts string hashing per process unless
        PYTHONHASHSEED is pinned, and a redeploy mid-job is precisely when that
        seed changes -- which is the exact case D3 exists to defend against.
        Computing both keys in one interpreter hides it completely, so this
        forks, the same way test_weekly does for the lineup key.
        """
        script = (
            "from fantasy_bot.jobs.waivers import WaiverSuggestion, to_action\n"
            "from fantasy_bot.decide.waiver_priority import ClaimDecision\n"
            "from fantasy_bot.ingest.yahoo_html import AvailablePlayer\n"
            "p = AvailablePlayer(yahoo_id='34008', name='Alec Pierce',\n"
            "                    position='WR', team='IND', projection=11.0,\n"
            "                    percent_rostered=30, waiver_until='Sep 16')\n"
            "s = WaiverSuggestion(player=p, replaces_name='Jared Goff',\n"
            "                     replaces_id='29235', upgrade_points=2.0,\n"
            "                     odds_gain=0.02, retained_points=1.2,\n"
            "                     claim=ClaimDecision('34008', True, 0.02, 0.01, 'r'))\n"
            "print(to_action(s, league_key='470.l.424242', week=3).idempotency_key)\n"
        )
        keys = set()
        for seed in ("0", "1", "12345"):
            result = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONHASHSEED": seed},
                cwd=Path(__file__).resolve().parents[1],
                check=True,
            )
            keys.add(result.stdout.strip().splitlines()[-1])

        assert len(keys) == 1, f"key is not stable across processes: {keys}"


class TestProtectedPlayersIsFinallyRead:
    """The setting shipped with the first commit and had no reader until now.

    A safety rail nothing consults is indistinguishable from no safety rail.
    """

    def test_both_spellings_are_accepted(self):
        settings = Settings(_env_file=None, protected_players=["29235", "470.p.30977"])
        assert protected_ids(settings) == frozenset({"29235", "30977"})

    def test_an_empty_setting_protects_nobody(self):
        assert protected_ids(Settings(_env_file=None)) == frozenset()


class TestTheScanReachesTheQueue:
    """`run_waiver_scan` end to end, against a real database.

    Nothing called this function in any test before the transaction path, which
    is why it could format a Telegram string and write no row for as long as it
    did. These stub the Yahoo reads and let everything downstream of them run
    for real: the decision, the selection, `record_proposal`, and the message.
    """

    @pytest.fixture
    def wired(self, monkeypatch, tmp_path):
        import fantasy_bot.jobs.waivers as job

        sent = _Recorder()
        settings = Settings(
            _env_file=None,
            data_dir=str(tmp_path),
            database_url=f"sqlite:///{tmp_path / 'scan.db'}",
            bot_enabled=True,
            bot_dry_run=True,
            telegram_bot_token="stub",
            telegram_chat_id="stub",
            veto_token_secret="secret",
            yahoo_league_id="424242",
            yahoo_team_id="9",
            yahoo_team_name="Mine",
        )
        SQLModel.metadata.create_all(get_engine(settings))

        mine = snapshot([("qb1", "Weak QB", "QB", 6.0)])
        wire = [
            available("34008", "Alec Pierce", "QB", 19.0, waiver=True),
            available("40001", "Someone Else", "QB", 17.0, waiver=True),
        ]
        league_week = ParsedLeagueWeek(
            teams=tuple(
                LeagueTeam(name=n, wins=1, losses=1, ties=0, projected=100.0)
                for n in ("Mine", "Them", "Third", "Fourth")
            ),
            num_teams=10,
        )

        monkeypatch.setattr(job, "TelegramNotifier", lambda s: sent)
        monkeypatch.setattr(
            job, "SessionStore", lambda p: SimpleNamespace(load=lambda: object())
        )
        monkeypatch.setattr(job, "check_session", lambda session, league_id: (True, "ok"))
        monkeypatch.setattr(
            job, "fetch_team",
            lambda **kw: mine,
        )
        monkeypatch.setattr(job, "fetch_league_week", lambda **kw: league_week)
        monkeypatch.setattr(
            job, "fetch_league_settings",
            lambda **kw: LeagueSettings(
                waiver_type=WaiverType.REVERSE_STANDINGS,
                league_teams=10,
                playoff_teams=8,
                playoff_weeks=(15, 16, 17),
                max_teams=12,
            ),
        )
        monkeypatch.setattr(
            job, "fetch_team_standing",
            lambda **kw: TeamStanding(
                record=TeamRecord(wins=1, losses=1, ties=0, place=5),
                waiver_priority=1,
                ir_used=0,
                ir_total=1,
            ),
        )
        monkeypatch.setattr(job, "fetch_available", lambda **kw: wire)
        return SimpleNamespace(settings=settings, sent=sent, tmp_path=tmp_path)

    def rows(self, settings):
        with Session(get_engine(settings)) as s:
            return list(s.exec(select(ProposedAction)).all())

    def test_a_recommendation_becomes_a_queued_row(self, wired):
        result = run_waiver_scan(wired.settings, week=3)
        assert result["status"] == "ok"

        rows = self.rows(wired.settings)
        assert len(rows) == 1, "exactly one move per run"
        row = rows[0]
        assert row.kind == ActionKind.ADD_DROP.value
        assert row.status == "pending"
        assert row.payload["add_id"] == "34008"

    @pytest.mark.parametrize(
        "league, named",
        [
            (dict(waiver_type=WaiverType.FAAB), "FAAB"),
            (dict(playoff_weeks=(16, 17), playoff_teams=4), "Weeks 16, 17"),
            (dict(playoff_teams=6), "6 playoff teams"),
            (dict(playoff_weeks=()), "Weeks unreadable"),
        ],
    )
    def test_a_league_format_it_cannot_value_is_refused_by_name(
        self, wired, monkeypatch, league, named
    ):
        """Understood is not supported. A FAAB league used to pass the
        "understood" gate and have its claims submitted with no bid, reported
        as queued; a different playoff calendar priced every claim against a
        bracket the league does not have. Both are refused, and say why."""
        import fantasy_bot.jobs.waivers as job

        base = dict(
            waiver_type=WaiverType.REVERSE_STANDINGS, league_teams=10,
            playoff_teams=8, playoff_weeks=(15, 16, 17), max_teams=12,
        )
        monkeypatch.setattr(
            job, "fetch_league_settings", lambda **kw: LeagueSettings(**(base | league))
        )

        result = run_waiver_scan(wired.settings, week=3)

        assert result["status"] == "unsupported_league"
        assert self.rows(wired.settings) == []
        title, body, _ = wired.sent.messages[-1]
        assert "not supported" in title
        assert named in body

    def test_an_earned_consensus_reranks_the_wire(self, wired, monkeypatch):
        """Blended numbers reach the candidates and the queue, and the message
        says what basis it priced on. Without a fit, the first test above
        shows Pierce (19.0) chosen; Sleeper's 30.0 lifts the 17.0 QB by the
        clamped 4.0 to 21.0, past him."""
        from fantasy_bot.ingest import sleeper
        from fantasy_bot.ingest.sleeper import SleeperLine
        from fantasy_bot.projections.consensus import ConsensusModel, save_model

        monkeypatch.setattr(
            sleeper, "fetch_projections",
            lambda season, week, **_k: {
                "s": SleeperLine("s", "Someone Else", "QB", "KC", 30.0)
            },
        )
        save_model(
            wired.settings.data_dir,
            ConsensusModel(weight=0.5, status="adopted",
                           fitted_at=datetime.now(UTC).isoformat(), rows=400),
        )

        assert run_waiver_scan(wired.settings, week=3)["status"] == "ok"

        row = self.rows(wired.settings)[0]
        assert row.payload["add_id"] == "40001"
        assert row.payload["valuation"]["consensus_weight"] == 0.5
        body = wired.sent.messages[-1][1]
        assert "Projections: Yahoo moved 50% toward Sleeper" in body

    def _sleeper_loves_someone_else(self, wired, monkeypatch):
        from fantasy_bot.ingest import sleeper
        from fantasy_bot.ingest.sleeper import SleeperLine
        from fantasy_bot.projections.consensus import ConsensusModel, save_model

        monkeypatch.setattr(
            sleeper, "fetch_projections",
            lambda season, week, **_k: {
                "s": SleeperLine("s", "Someone Else", "QB", "KC", 30.0)
            },
        )
        save_model(
            wired.settings.data_dir,
            ConsensusModel(weight=0.5, status="adopted",
                           fitted_at=datetime.now(UTC).isoformat(), rows=400),
        )

    def test_an_injured_wire_player_is_never_reranked(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        self._sleeper_loves_someone_else(wired, monkeypatch)
        wire = [
            available("34008", "Alec Pierce", "QB", 19.0, waiver=True),
            replace(available("40001", "Someone Else", "QB", 17.0, waiver=True),
                    injury="Q"),
        ]
        monkeypatch.setattr(job, "fetch_available", lambda **kw: wire)

        run_waiver_scan(wired.settings, week=3)

        assert self.rows(wired.settings)[0].payload["add_id"] == "34008"
        # Directly, not only through the ranking: his injury discount alone
        # could keep a blended 21.0 behind Pierce.
        from fantasy_bot.projections.consensus import ProjectionArchive

        archived = {r["yahoo_id"]: r for r in ProjectionArchive(wired.settings.data_dir).rows()}
        assert archived["40001"]["held"] == "injury"

    def test_a_player_the_waiver_memo_rerated_is_never_reranked(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        self._sleeper_loves_someone_else(wired, monkeypatch)
        monkeypatch.setattr(job, "_role_changes", lambda *_a: {"40001": 1.0})

        run_waiver_scan(wired.settings, week=3)

        assert self.rows(wired.settings)[0].payload["add_id"] == "34008"

    def test_a_scan_with_nothing_to_claim_still_states_its_basis(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [available("1", "Bad QB", "QB", 3.0), available("2", "Worse QB",
                                                                       "QB", 2.0)],
        )
        run_waiver_scan(wired.settings, week=3)

        title, body, _ = wired.sent.messages[-1]
        assert "nothing worth claiming" in title
        assert "Projections: Yahoo only (Sleeper unavailable this run)" in body

    def test_the_claim_carries_the_waiver_deadline_not_the_lineup_lock(self, wired):
        """`claim_due` refuses a NULL deadline, and the lineup's is days late."""
        run_waiver_scan(wired.settings, week=3)
        row = self.rows(wired.settings)[0]

        assert row.deadline is not None
        # The waiver run, exactly -- not the lineup lock. Which of the two is
        # sooner depends on the day the scan runs, so "earlier than the lock" is
        # NOT the invariant; being the right clock is.
        assert require_utc(row.deadline) == next_waiver_run()
        assert require_utc(row.deadline) != next_lock()

    def test_the_window_closes_strictly_before_the_deadline(self, wired):
        """`<=` was not enough, and the difference loses the move.

        `_sweep` runs `expire_overdue` BEFORE `claim_due`, so a row whose
        `execute_at` equals its `deadline` is expired by the first phase rather
        than fired by the second — no submission, no veto, no alert saying why.
        With a 12-hour window that collapse happens for any scan run later than
        about 13:00 PT on a Tuesday, which is what a manual re-run looks like.
        """
        run_waiver_scan(wired.settings, week=3)
        row = self.rows(wired.settings)[0]

        execute_at = require_utc(row.execute_at)
        deadline = require_utc(row.deadline)
        assert execute_at < deadline
        assert (deadline - execute_at) >= timedelta(minutes=15)

    def test_a_scan_too_late_to_leave_a_window_proposes_nothing(self, monkeypatch, wired):
        """Queuing here would write a row that fires immediately with no veto
        window, or one already past its own margin. Neither is a proposal."""
        import fantasy_bot.jobs.waivers as job

        monkeypatch.setattr(
            job, "next_waiver_run", lambda *a, **k: datetime.now(UTC) + timedelta(minutes=5)
        )
        result = run_waiver_scan(wired.settings, week=3)

        assert result["status"] == "ok"
        assert self.rows(wired.settings) == []

    def test_the_alert_states_the_points_it_was_priced_on(self, wired):
        """What the user reads must be the assumption the valuation made. The old
        line said `over ~N week(s)`, which stopped being true the moment the
        valuation stopped being a duration; a stale unit here is a message
        asserting something the engine did not do."""
        run_waiver_scan(wired.settings, week=3)
        bodies = "\n".join(body for _, body, _ in wired.sent.messages)

        retained = retained_upgrade("QB", 19.0 - 6.0)
        assert f"priced at {retained:+.1f} pts/week from here on" in bodies
        assert "week(s)" not in bodies

    def test_the_row_records_what_the_claim_was_priced_on(self, wired):
        """D1: a recommendation must be rebuildable from its stored row, and
        the retention constants checkable against this league's outcomes. The
        valuation inputs ride in the payload, outside the decision hash."""
        run_waiver_scan(wired.settings, week=3)
        row = self.rows(wired.settings)[0]
        valuation = row.payload[VALUATION_KEY]

        assert valuation["upgrade_points"] == pytest.approx(13.0)
        assert valuation["retained_points"] == pytest.approx(
            retained_upgrade("QB", 13.0), abs=1e-3
        )
        assert valuation["upgrade_retention"] == UPGRADE_RETENTION
        assert valuation["bracket_retention_ratio"] == BRACKET_RETENTION_RATIO
        assert valuation["odds_gain"] >= valuation["threshold"]
        # Enough to rebuild the bar (D1): which bar it was, and what built it.
        assert valuation["bar"] in {"claim", "free_agent"}
        assert valuation["weeks_remaining"] == 12
        assert valuation["bar_multiplier"] == posture_for(3).waiver_bar_multiplier
        for key in ("priority", "teams", "record", "league_mean"):
            assert key in valuation, key
        # And why the drop was judged safe to propose (Gate 6).
        assert valuation["drop_replaceable"] is True
        assert valuation["drop_reason"]
        assert "drop_projection" in valuation
        assert "replacement_level" in valuation and "replacement_id" in valuation

    def test_advisory_mode_says_instructed_not_submitted(self, wired):
        """The rule above everything: never report a decision as executed when
        it was only recommended. Both flags are off here."""
        run_waiver_scan(wired.settings, week=3)
        body = wired.sent.messages[-1][1]

        assert "will not submit" in body
        assert "WILL submit" not in body
        # And no kill link, because there is no window to exercise.
        assert "/veto/" not in body

    def test_a_second_run_does_not_stack_a_second_row(self, wired):
        """D3. A retry or a redeploy mid-job must not queue the move twice."""
        run_waiver_scan(wired.settings, week=3)
        run_waiver_scan(wired.settings, week=3)
        assert len(self.rows(wired.settings)) == 1

    def test_the_queued_drop_is_a_legal_one(self, wired):
        """Whatever is queued must be a player the roster can afford to lose.

        On THIS fixture the displaced starter and the correct drop happen to be
        the same player — the pickup is a QB, `qb1` is the lowest-projected
        player on a benchless roster, and the incoming QB covers the slot he
        vacates. That is a legitimate QB-for-QB swap, so the property to assert
        here is legality, not difference. `TestChoosingTheDropTarget` isolates
        the case where they diverge.
        """
        run_waiver_scan(wired.settings, week=3)
        row = self.rows(wired.settings)[0]

        assert row.payload["drop_id"], "queued a move with no drop at all"
        assert row.payload["drop_name"]
        # And the summary names the player actually being cut.
        assert row.payload["drop_name"] in row.summary

    def test_nothing_is_queued_when_every_drop_is_protected(self, wired):
        """`choose_drop` returns None and the candidate is skipped entirely,
        rather than something else being picked."""
        everyone = [pid for pid, *_ in FILLER] + ["qb1"]
        protected = wired.settings.model_copy(
            update={
                "protected_players": everyone,
                "bot_dry_run": False,
                "bot_transactions_allowed": True,
            }
        )
        result = run_waiver_scan(protected, week=3)

        assert result["status"] == "ok"
        assert self.rows(protected) == [], "queued a move with no legal drop"

    def test_a_protected_player_is_never_the_one_dropped(self, wired, monkeypatch):
        """Writes ENABLED, so this proves the guard rather than the flag.

        The roster carries a bench QB the wire can replace. Without one, the
        next legal cut after the protected QB is a starter at a position the
        stub wire (QBs only) holds nobody for, and Gate 6 rightly refuses to
        propose that -- so this test would pass or fail on replaceability
        rather than on protection."""
        import fantasy_bot.jobs.waivers as job

        base = snapshot([("qb1", "Weak QB", "QB", 6.0)])
        with_backup = TeamSnapshot(
            team_id=base.team_id, team_name=base.team_name,
            league_name=base.league_name,
            players=[
                *base.players, ParsedPlayer("bn_qb", "Backup QB", "BN", "SF", "QB")
            ],
            projections={**base.projections, "bn_qb": 3.0},
            matchup=base.matchup, report=base.report,
        )
        monkeypatch.setattr(job, "fetch_team", lambda **kw: with_backup)
        # Two QBs besides the pickup, so the backup is replaceable twice over
        # (`REPLACEMENT_DEPTH`).
        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [
                available("34008", "Alec Pierce", "QB", 19.0, waiver=True),
                available("40001", "Someone Else", "QB", 17.0, waiver=True),
                available("40002", "Third QB", "QB", 10.0, waiver=True),
            ],
        )
        protected = wired.settings.model_copy(
            update={
                "protected_players": ["qb1"],
                "bot_dry_run": False,
                "bot_transactions_allowed": True,
            }
        )
        run_waiver_scan(protected, week=3)
        rows = self.rows(protected)

        assert rows, "the protection blocked the whole move, not just the player"
        assert all(r.payload["drop_id"] != "qb1" for r in rows)
        assert {r.payload["drop_id"] for r in rows} == {"bn_qb"}

    def test_an_irreplaceable_drop_is_advice_only_end_to_end(self, wired):
        """With the QB protected and no backup, the only legal cuts are
        starters at positions the stub wire (QBs only) has nobody for. Writes
        ENABLED, so it is Gate 6 and not the flag that keeps this off the
        queue -- and the user is still told, in words that say why."""
        live = wired.settings.model_copy(
            update={
                "protected_players": ["qb1"],
                "bot_dry_run": False,
                "bot_transactions_allowed": True,
            }
        )
        run_waiver_scan(live, week=3)
        bodies = "\n".join(body for _, body, _ in wired.sent.messages)

        assert self.rows(live) == [], "proposed a drop the wire cannot replace"
        assert "Alec Pierce" in bodies, "the advice itself was lost"
        assert "advice only, not proposed:" in bodies

    def test_a_dead_database_degrades_rather_than_costing_the_message(self, wired):
        """`record_proposal`, not `propose`. A recommendation that reaches the user
        is worth more than the row recording that it was made."""
        broken = wired.settings.model_copy(
            update={"database_url": "postgresql://nobody@127.0.0.1:1/nope"}
        )
        result = run_waiver_scan(broken, week=3)

        assert result["status"] == "ok"
        assert wired.sent.messages, "the user was still told"

    def test_with_the_flag_on_it_says_it_will_submit_and_offers_a_kill_link(self, wired):
        live = wired.settings.model_copy(
            update={"bot_dry_run": False, "bot_transactions_allowed": True}
        )
        assert live.transaction_writes_allowed is True

        run_waiver_scan(live, week=3)
        body = wired.sent.messages[-1][1]

        assert "WILL submit this claim" in body
        assert "/veto/" in body
        # Queued, never granted -- the roster will not show him before the run.
        assert "not granted" in body

    def _veto_all(self, settings, *, at: datetime | None = None):
        with Session(get_engine(settings)) as s:
            for row in s.exec(select(ProposedAction)).all():
                row.status = "vetoed"
                row.updated_at = at or datetime.now(UTC)
                s.add(row)
            s.commit()

    def pending(self, settings):
        return [r for r in self.rows(settings) if r.status == "pending"]

    def test_a_pickup_sleeper_cannot_confirm_is_advice_only(self, wired, monkeypatch):
        """No drop is paid on one source's number, even at blend weight zero."""
        from fantasy_bot.ingest import sleeper
        from fantasy_bot.ingest.sleeper import SleeperLine

        monkeypatch.setattr(
            sleeper, "fetch_projections",
            lambda season, week, **_k: {
                "p": SleeperLine("p", "Alec Pierce", "QB", "KC", None),
                "s": SleeperLine("s", "Someone Else", "QB", "KC", None),
            },
        )
        assert run_waiver_scan(wired.settings, week=3)["status"] == "ok"
        assert self.pending(wired.settings) == []
        assert "Sleeper projects no role" in wired.sent.messages[-1][1]

    def _fail_all(self, settings, status):
        with Session(get_engine(settings)) as session:
            for row in session.exec(select(ProposedAction)).all():
                row.status = ActionStatus.FAILED.value
                row.response_status = status
                session.add(row)
            session.commit()

    def _with_a_bench_cut(self, wired, monkeypatch):
        """Two cuttable players, so a refused one leaves another to try."""
        import fantasy_bot.jobs.waivers as job

        mine = snapshot([("qb1", "Weak QB", "QB", 6.0)])
        mine = replace(
            mine,
            players=[
                *mine.players,
                ParsedPlayer("b1", "Bench One", "BN", "SF", "RB", ""),
                ParsedPlayer("b2", "Bench Two", "BN", "SF", "RB", ""),
            ],
            projections={**mine.projections, "b1": 1.0, "b2": 2.0},
        )
        monkeypatch.setattr(job, "fetch_team", lambda **kw: mine)
        wire = [
            available("34008", "Alec Pierce", "QB", 19.0, waiver=False),
            available("w1", "Wire RB A", "RB", 4.0, waiver=False),
            available("w2", "Wire RB B", "RB", 3.0, waiver=False),
        ]
        monkeypatch.setattr(job, "fetch_available", lambda **kw: wire)

    def test_a_refused_cut_is_not_tried_again_and_the_next_one_is(self, wired, monkeypatch):
        """2026-10-28: "on the can't cut list". The same add with another cut is
        what the next-best search exists to find."""
        self._with_a_bench_cut(wired, monkeypatch)
        run_waiver_scan(wired.settings, week=3)
        first = self.pending(wired.settings)[0].payload["drop_id"]
        self._fail_all(wired.settings, 400)

        run_waiver_scan(wired.settings, week=3)

        retry = self.pending(wired.settings)
        assert retry and retry[0].payload["add_id"] == "34008"
        assert retry[0].payload["drop_id"] != first
        assert "Yahoo refused an earlier move" in wired.sent.messages[-1][1]

    def test_a_session_failure_does_not_hold_the_cut(self, wired, monkeypatch):
        self._with_a_bench_cut(wired, monkeypatch)
        run_waiver_scan(wired.settings, week=3)
        self._fail_all(wired.settings, 401)

        run_waiver_scan(wired.settings, week=3)

        assert "Yahoo refused an earlier move" not in wired.sent.messages[-1][1]

    def test_a_vetoed_move_is_not_proposed_again_in_the_same_cycle(self, wired):
        """VETOED is re-proposable, which is right for a lineup and wrong for a
        drop: without this, Tuesday's veto came back Wednesday with a fresh
        window. Both runs here share week 3 AND the cycle; the veto holds."""
        run_waiver_scan(wired.settings, week=3)
        self._veto_all(wired.settings)

        run_waiver_scan(wired.settings, week=3, free_agents_only=False)

        # Someone Else would also cut qb1, the drop the user kept.
        assert self.pending(wired.settings) == []
        body = wired.sent.messages[-1][1]
        assert "you vetoed a move with the same player" in body
        assert "Alec Pierce" in body

    def test_the_cycle_not_the_week_number_decides(self, wired):
        """Tuesday's page and Wednesday's may resolve different week numbers
        (the arithmetic fallback does). A veto keyed on the week would then
        come straight back."""
        run_waiver_scan(wired.settings, week=3)
        self._veto_all(wired.settings)

        run_waiver_scan(wired.settings, week=4)

        assert self.pending(wired.settings) == []

    def test_a_veto_from_the_last_cycle_does_not_hold(self, wired):
        run_waiver_scan(wired.settings, week=3)
        self._veto_all(wired.settings, at=datetime.now(UTC) - timedelta(days=8))

        run_waiver_scan(wired.settings, week=3)

        assert [r.payload["add_id"] for r in self.pending(wired.settings)] == ["34008"]

    @pytest.mark.parametrize(
        ("vetoed_add", "vetoed_drop", "proposed"),
        [
            ("34008", "someone-gone", ["40001"]),  # the add he rejected
            ("someone-gone", "qb1", []),  # the drop he kept
            ("someone-gone", "someone-else", ["34008"]),  # neither player
        ],
    )
    def test_a_veto_holds_both_of_its_players(
        self, wired, monkeypatch, vetoed_add, vetoed_drop, proposed
    ):
        import fantasy_bot.jobs.waivers as job
        from fantasy_bot.execute.proposals import VetoedMove

        monkeypatch.setattr(
            job, "vetoed_moves",
            lambda **kw: [VetoedMove(vetoed_add, vetoed_drop, "Claim X, drop Y")],
        )
        run_waiver_scan(wired.settings, week=3)

        assert [r.payload["add_id"] for r in self.pending(wired.settings)] == proposed

    def test_an_unreadable_veto_record_queues_nothing(self, wired, monkeypatch):
        """Unknown is treated as vetoed: a lost veto costs an irreversible drop,
        a skipped proposal costs a move the user can still make by hand."""
        import fantasy_bot.jobs.waivers as job

        monkeypatch.setattr(job, "vetoed_moves", lambda **kw: None)
        result = run_waiver_scan(wired.settings, week=3)

        assert result["status"] == "ok"
        assert self.rows(wired.settings) == []
        body = wired.sent.messages[-1][1]
        assert "Alec Pierce" in body, "the advice itself was lost"
        assert "could not be read" in body
        # And the generic reason is not given beside the real one.
        assert "no move cleared its bar" not in body

    def _live(self, settings):
        return settings.model_copy(
            update={"bot_dry_run": False, "bot_transactions_allowed": True}
        )

    def test_a_move_already_made_is_not_promised_again(self, wired):
        """D3 adopts an executed row with the same decision. Saying "WILL make
        this move" with a kill link that answers "too late" is a promise about
        a move already made."""
        live = self._live(wired.settings)
        run_waiver_scan(live, week=3)
        with Session(get_engine(live)) as s:
            row = s.exec(select(ProposedAction)).one()
            row.status = "executed"
            s.add(row)
            s.commit()

        run_waiver_scan(live, week=3)
        body = wired.sent.messages[-1][1]

        assert "WILL" not in body
        assert "/veto/" not in body
        assert "already submitted earlier" in body

    def test_a_move_too_late_for_a_window_is_not_promised(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        monkeypatch.setattr(
            job, "next_waiver_run", lambda *a, **k: datetime.now(UTC) + timedelta(minutes=5)
        )
        run_waiver_scan(self._live(wired.settings), week=3)
        body = wired.sent.messages[-1][1]

        assert "WILL" not in body
        assert "/veto/" not in body
        assert "too little time is left" in body

    def test_a_row_that_was_not_written_is_not_promised(self, wired):
        broken = self._live(wired.settings).model_copy(
            update={"database_url": "postgresql://nobody@127.0.0.1:1/nope"}
        )
        run_waiver_scan(broken, week=3)
        body = wired.sent.messages[-1][1]

        assert "WILL" not in body
        # The veto record could not be read either, and that is what is said.
        assert "could not be read" in body

    def test_superseding_a_waiting_proposal_says_so(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        live = self._live(wired.settings)
        run_waiver_scan(live, week=3)
        # The wire changes; the same week's scan re-derives a different move.
        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [available("40001", "Someone Else", "QB", 19.0, waiver=True),
                          available("40002", "Third QB", "QB", 17.0, waiver=True)],
        )
        run_waiver_scan(live, week=3)

        assert "that one's veto link no longer applies" in wired.sent.messages[-1][1]

    def test_the_row_records_which_candidates_it_chose_among(self, wired):
        """D1: the Wednesday pass and a veto both change the candidate set."""
        run_waiver_scan(wired.settings, week=3)
        valuation = self.rows(wired.settings)[0].payload[VALUATION_KEY]

        assert valuation["mode"] == "all"
        assert valuation["vetoed_skipped"] == []

    def test_the_wednesday_pass_never_proposes_a_claim(self, wired):
        """Every player on this wire is on waivers. A claim queued Wednesday
        would sit at Yahoo for a week beside whatever next Tuesday proposes."""
        result = run_waiver_scan(wired.settings, week=3, free_agents_only=True)

        assert result["status"] == "ok"
        assert self.rows(wired.settings) == []
        title, body, _ = wired.sent.messages[-1]
        assert title == "Week 3 free agents — nothing worth adding"
        assert "never makes one" in body

    def test_the_wednesday_pass_proposes_a_free_agent(self, wired, monkeypatch):
        import fantasy_bot.jobs.waivers as job

        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [
                available("34008", "Alec Pierce", "QB", 19.0, waiver=True),
                available("40001", "Someone Else", "QB", 17.0, waiver=False),
            ],
        )
        run_waiver_scan(wired.settings, week=3, free_agents_only=True)
        rows = self.rows(wired.settings)

        assert [r.payload["add_id"] for r in rows] == ["40001"]
        # An immediate add's deadline is the next kickoff, not a waiver run.
        from fantasy_bot.jobs.locks import next_add_deadline

        assert require_utc(rows[0].deadline) == next_add_deadline()

    def test_an_adds_deadline_is_the_next_kickoff_not_sundays(self, wired, monkeypatch):
        """Pinned, because on most days of a real week the two coincide."""
        import fantasy_bot.jobs.waivers as job

        kickoff = (datetime.now(UTC) + timedelta(hours=30)).replace(microsecond=0)
        monkeypatch.setattr(job, "next_add_deadline", lambda *a, **k: kickoff)
        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [available("40001", "Someone Else", "QB", 17.0, waiver=False)],
        )
        run_waiver_scan(wired.settings, week=3, free_agents_only=True)

        assert require_utc(self.rows(wired.settings)[0].deadline) == kickoff
        title, body, _ = wired.sent.messages[-1]
        assert title.startswith("Week 3 free agents")
        assert "Alec Pierce" not in body
        # Tuesday's message already carried these.
        assert "IR STASHES" not in body


class _Recorder:
    """A notifier that records instead of sending."""

    def __init__(self, *args, **kwargs) -> None:
        self.messages: list[tuple[str, str, str]] = []

    def verify(self):
        from fantasy_bot.notify.telegram import SendResult

        return SendResult(True, "stubbed")

    def send(self, title, body, level=None):
        from fantasy_bot.notify.telegram import SendResult

        self.messages.append((title, body, str(level)))
        return SendResult(True, "stubbed")


class TestAnInjuryIsPricedForAsLongAsItLasts:
    """Gate 6, the injury half. A held pickup is a permanent mean shift over the
    starter he displaces, and that starter used to be measured at THIS WEEK's
    effective points: an Out starter a 0-point hole forever, a Questionable one
    0.681 of himself forever. The fresh-eyes review's example: a 12-point
    starter listed Q read as 8.17, so a 9.2-point free agent was "+1.03,
    permanent" -- a proposal to cut a bench player for someone worse from next
    week on. Held pickups are now measured on `LASTING_SHARE` (fitted by
    `scripts/probe_injury_persistence.py`); the one-week branch keeps this
    week's discount, because for one week it is the right number."""

    def _hurt(self, injury, projection):
        """The live 113.84 lineup with its RB at `projection`, listed
        `injury`. The flex and the weak WR are lifted so the RB is the weakest
        starter an RB pickup can displace, by any chain of moves through flex."""
        rows = [
            (pid, name, slot, 20.0 if pid == "flex" else 16.0 if pid == "wr_weak" else proj)
            for pid, name, slot, proj in TestWhatActuallyChangedAndWhatDidNot.LINEUP
        ]
        rows = [
            (pid, name, slot, projection if pid == "rb" else proj)
            for pid, name, slot, proj in rows
        ]
        base = snapshot(rows)
        players = [
            ParsedPlayer(p.yahoo_id, p.name, p.slot, p.team, p.position, injury)
            if p.yahoo_id == "rb"
            else p
            for p in base.players
        ]
        return TeamSnapshot(
            team_id=base.team_id, team_name=base.team_name,
            league_name=base.league_name, players=players,
            projections=base.projections, matchup=base.matchup, report=base.report,
        )

    def _suggest(self, snap, candidate, *, week=3, state=None):
        return suggest_pickups(
            snapshot=snap, available=[candidate], state=state or LIVE_STATE,
            league_mean=LIVE_MEAN, position=WaiverPosition(10, 10),
            posture=posture_for(week), week=week,
        )

    def test_a_questionable_starter_is_not_a_permanent_hole(self):
        """The review's case, exactly. 12.0 x 0.902 = 10.82 lasting, so a
        9.2-point free agent is a DOWNGRADE held for the season -- where this
        week's 0.681 made him +1.03 and surfaced him."""
        out = self._suggest(
            self._hurt("Q", 12.0), available("x", "Free RB", "RB", 9.2, waiver=False)
        )
        assert out == []

    def test_an_out_starter_is_not_a_permanent_hole(self):
        """The bigger half. Out used to be 0.0 forever, so any RB at all was a
        season-long upgrade of his full projection. Measured, an Out player
        keeps 0.655 of his level over his next six games: 15.0 -> 9.83."""
        snap = self._hurt("O", 15.0)
        out = self._suggest(snap, available("x", "Free RB", "RB", 9.0, waiver=False))
        # Not as a held upgrade...
        assert [s for s in out if not s.fills_hole] == []
        # ...nor as a one-week fill anyone could submit. This week the RB slot IS
        # empty, but the only cut is the injured starter, who projects more than
        # the wire holds, so it stays advice. (test_bye_holes covers a real fill.)
        assert submittable(out, protected=frozenset()) is None
        assert all(s.drop_replaceable is False for s in out)
        # And a real upgrade over what lasts is still found and priced on it.
        out = self._suggest(snap, available("y", "Good RB", "RB", 13.0, waiver=False))
        lasting = 15.0 * LASTING_SHARE[Designation.OUT]
        assert out and out[0].upgrade_points == pytest.approx(13.0 - lasting)

    def test_ir_is_still_a_hole(self):
        """IR is unmeasured -- absent from the weekly report -- and a player on
        it misses at least four games, so it stays at zero: the case
        `effective_points` was written to expose."""
        out = self._suggest(
            self._hurt("IR", 15.0), available("x", "Free RB", "RB", 9.0, waiver=False)
        )
        assert out and out[0].upgrade_points == pytest.approx(9.0)

    def test_a_designated_starter_is_priced_but_never_cut(self):
        """The discount may rank a move and price it. It may not justify cutting
        a starter, which on the real Week 7 page was a submittable claim."""
        out = self._suggest(
            self._hurt("Q", 12.0), available("y", "Good RB", "RB", 13.0, waiver=False)
        )
        assert out and out[0].replaces_name == "RB"
        assert out[0].drop_replaceable is False
        assert submittable(out, protected=frozenset()) is None

    def test_a_playoff_week_keeps_this_weeks_discount(self):
        """Weeks 15-17 price one week, and for one week the Questionable
        discount is right: the same +1.03 IS worth having in the semifinal."""
        state = SeasonState(
            wins=9, losses=4, weeks_remaining=0, playoff_teams=8, league_teams=10
        )
        out = self._suggest(
            self._hurt("Q", 12.0),
            available("x", "Free RB", "RB", 9.2, waiver=False),
            week=15, state=state,
        )
        assert out and out[0].retained_points is None
        assert out[0].upgrade_points == pytest.approx(9.2 - 12.0 * 0.681)

    def test_a_stash_is_measured_against_what_the_starter_will_be_worth(self):
        """`suggest_stashes` held this week's hole too: an Out starter counted
        as 0.0, so a stash's conditional December value was priced over a hole
        that measurably closes to 0.655 of him."""
        stashes = suggest_stashes(
            snapshot=self._hurt("O", 15.0),
            available=[
                AvailablePlayer(
                    yahoo_id="s", name="Stash RB", position="RB", team="KC",
                    projection=14.0, percent_rostered=30, injury="IR",
                )
            ],
            ir_free=1, posture=posture_for(3), state=LIVE_STATE,
            league_mean=LIVE_MEAN,
        )
        lasting = 15.0 * LASTING_SHARE[Designation.OUT]
        assert stashes and stashes[0].beats_starter_by == pytest.approx(14.0 - lasting)

    def test_a_questionable_candidate_is_priced_on_what_lasts_too(self):
        """Symmetric: a Q pickup was charged 0.681 of himself for the season
        as well -- undervalued rather than over, but the same mistake."""
        out = self._suggest(
            self._hurt("", 5.0),
            AvailablePlayer(
                yahoo_id="x", name="Hurt RB", position="RB", team="KC",
                projection=10.0, percent_rostered=30, injury="Q",
            ),
        )
        lasting = 10.0 * LASTING_SHARE[Designation.QUESTIONABLE]
        assert out and out[0].upgrade_points == pytest.approx(lasting - 5.0)


class TestChoosingTheDropTarget:
    """`choose_drop` — who gets CUT, which is not who gets displaced.

    `_weakest_replaceable` answers a VALUATION question: whose points does this
    pickup displace in the starting lineup. It only ever looks at
    `snapshot.starters`, and by SLOT eligibility. Wiring its answer into the
    roster cut meant the bot would drop one of its nine best players while the
    bench sat untouched — and because flex eligibility crosses positions, a WR
    pickup displacing the W/R/T could have cut a running back.
    """

    def roster(self, rows):
        """(id, name, slot, position, projection) -> a snapshot."""
        players = [
            ParsedPlayer(pid, name, slot, "SF", pos) for pid, name, slot, pos, _ in rows
        ]
        return TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L",
            players=players,
            projections={r[0]: r[4] for r in rows},
            matchup=ParsedMatchup(published_totals=()),
            report=VerificationReport(),
        )

    DEEP = [
        ("qb1", "Star QB", "QB", "QB", 22.0),
        ("rb1", "Star RB", "RB", "RB", 18.0),
        ("rb2", "Good RB", "RB", "RB", 15.0),
        ("wr1", "Star WR", "WR", "WR", 17.0),
        ("wr2", "Good WR", "WR", "WR", 14.0),
        ("te1", "Star TE", "TE", "TE", 12.0),
        ("flex", "Flex WR", "W/R/T", "WR", 11.0),
        ("k1", "Kicker", "K", "K", 8.0),
        ("def1", "Defense", "DEF", "DEF", 7.0),
        ("bench1", "Deep Bench", "BN", "RB", 2.0),
        ("bench2", "Other Bench", "BN", "WR", 5.0),
    ]

    # A wire holding an equal of everyone on the roster twice over
    # (`REPLACEMENT_DEPTH`), so the tests above the Gate 6 ones exercise order
    # and legality, not replaceability.
    WIRE = [
        available(f"w{i}_{pos}", f"Wire {pos} {i}", pos, 30.0)
        for pos in ("QB", "RB", "WR", "TE", "K", "DEF")
        for i in (1, 2)
    ]

    def drop(self, snapshot, *, replaces_id="none", **kwargs):
        """`choose_drop` against `WIRE`, as (id, name, replaceable)."""
        choice = choose_drop(
            snapshot, wire=self.WIRE, adding_id="new", replaces_id=replaces_id,
            **kwargs,
        )
        return None if choice is None else (
            choice.yahoo_id, choice.name, choice.replaceable
        )

    def gate(self, rows, *, wire, replaces_id="none", add_position="WR", **kw):
        """`choose_drop` against an explicit wire, returning the `DropChoice`."""
        snapshot = rows if isinstance(rows, TeamSnapshot) else self.roster(rows)
        return choose_drop(
            snapshot, add_position=add_position, protected=frozenset(),
            wire=wire, adding_id="new", replaces_id=replaces_id, **kw,
        )

    def test_the_bench_is_cut_before_any_starter(self):
        """The whole point. Every starter here outprojects both bench players,
        and the old code would have cut one of them anyway."""
        drop = self.drop(
            self.roster(self.DEEP), add_position="WR", protected=frozenset()
        )
        assert drop == ("bench1", "Deep Bench", True)

    def test_a_starter_is_never_preferred_to_a_worse_bench_player(self):
        """Ordering is (is_starter, projection) — bench first, then lowest."""
        rows = [r for r in self.DEEP if r[0] != "bench1"]
        drop = self.drop(
            self.roster(rows), add_position="WR", protected=frozenset())
        assert drop == ("bench2", "Other Bench", True), "cut a starter over a bench player"

    def test_a_protected_player_is_skipped_for_the_next_best(self):
        drop = self.drop(
            self.roster(self.DEEP), add_position="WR", protected=frozenset({"bench1"})
        )
        assert drop == ("bench2", "Other Bench", True)

    def test_an_injured_star_is_not_cut_for_being_injured(self):
        """Ranking on `effective_points` would sort an OUT player to zero and
        cut the best player on the roster the week he gets hurt. Raw projection
        is used here even though effective points are right for upgrade math."""
        rows = [
            (pid, name, slot, pos, proj)
            for pid, name, slot, pos, proj in self.DEEP
            if pid != "bench1"
        ]
        snapshot = self.roster(rows)
        hurt = [
            ParsedPlayer(p.yahoo_id, p.name, p.slot, p.team, p.position, "O")
            if p.yahoo_id == "rb1"
            else p
            for p in snapshot.players
        ]
        snapshot = TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L",
            players=hurt, projections=snapshot.projections,
            matchup=ParsedMatchup(published_totals=()),
            report=VerificationReport(),
        )
        drop = self.drop(
            snapshot, add_position="WR", protected=frozenset())
        assert drop[0] != "rb1", "cut the best RB because he was listed out"

    def test_a_player_on_ir_is_never_the_drop(self):
        """An IR slot does not consume an active roster spot, so cutting one
        frees nothing for the add — and STRATEGY holds those slots are option
        value worth keeping full."""
        rows = [r for r in self.DEEP if r[0] not in ("bench1", "bench2")]
        rows.append(("ir1", "Stashed Star", "IR", "RB", 0.0))
        drop = self.drop(
            self.roster(rows), add_position="WR", protected=frozenset())
        assert drop is not None
        assert drop[0] != "ir1"

    def test_a_drop_that_would_empty_a_position_is_not_chosen(self):
        """The kicker is the lowest-projected legal cut, and cutting him with a
        WR incoming leaves the lineup with nobody to start at K."""
        rows = [r for r in self.DEEP if r[0] not in ("bench1", "bench2")]
        drop = self.drop(
            self.roster(rows), add_position="WR", protected=frozenset())
        assert drop is not None
        assert drop[0] not in ("k1", "def1", "qb1", "te1")

    def test_a_same_position_swap_may_cut_the_last_one(self):
        """Because the incoming player covers the slot. This is exactly the
        defense- and kicker-streaming case, which is a first-class output of
        this job and must not be blocked."""
        rows = [r for r in self.DEEP if r[0] not in ("bench1", "bench2")]
        drop = self.drop(
            self.roster(rows), add_position="DEF", protected=frozenset(),
            replaces_id="def1",
        )
        assert drop == ("def1", "Defense", True)

    def test_no_legal_drop_returns_none_rather_than_guessing(self):
        everyone = frozenset(r[0] for r in self.DEEP)
        assert self.drop(
            self.roster(self.DEEP), add_position="WR", protected=everyone
        ) is None


    # --- Gate 6: the drop half -------------------------------------------------

    def wr(self, pid, projection, **kw):
        return available(pid, f"Wire {pid}", "WR", projection, **kw)

    def test_the_cheapest_replaceable_player_is_preferred(self):
        """No RB on the wire, so the 2.0 RB on the bench has value nothing
        prices. The 5.0 WR does not -- the wire holds two better -- so he is
        the cut, although he projects higher."""
        choice = self.gate(self.DEEP, wire=[self.wr("a", 6.0), self.wr("b", 5.5)])
        assert (choice.yahoo_id, choice.replaceable) == ("bench2", True)
        assert choice.replacement_level == 5.5 and choice.replacement_id == "b"

    def test_nobody_replaceable_is_returned_but_marked(self):
        """Still returned, so the user sees what the move would cost -- but
        marked, so `submittable` never proposes it."""
        choice = self.gate(self.DEEP, wire=[])
        assert (choice.yahoo_id, choice.replaceable) == ("bench1", False)
        assert "fewer than 2 healthy RBs" in choice.reason

    def test_the_pickup_itself_is_not_the_replacement(self):
        """The player being added cannot also replace the cut -- he is taking a
        different roster spot."""
        rows = [r for r in self.DEEP if r[0] != "bench1"]
        wire = [available("new", "Incoming WR", "WR", 20.0), self.wr("b", 20.0)]
        assert self.gate(rows, wire=wire).replaceable is False

    def test_equal_to_the_wire_counts_as_replaceable(self):
        """`<=`: the wire holding his exact equal means losing him costs
        nothing."""
        rows = [r for r in self.DEEP if r[0] != "bench1"]
        choice = self.gate(rows, wire=[self.wr("a", 5.0), self.wr("b", 5.0)])
        assert (choice.yahoo_id, choice.replaceable) == ("bench2", True)

    def test_one_better_player_is_not_enough(self):
        """The best waiver player is the one most likely to be claimed by
        someone else on Wednesday, so the wire must hold his equal twice."""
        rows = [r for r in self.DEEP if r[0] != "bench1"]
        choice = self.gate(rows, wire=[self.wr("a", 9.0), self.wr("b", 4.0)])
        assert choice.replaceable is False
        assert "out-projects the wire at WR" in choice.reason

    def test_a_bench_star_on_bye_is_not_replaceable(self):
        """The review's CRITICAL. A star on bye projects 0.0 this week, sorts
        first, and `0.0 <= anything` passed the first draft -- Josh Allen
        proposed as the cut in Week 7. A one-week zero says nothing about what
        he is worth, so he is refused and the guard moves on."""
        rows = [*self.DEEP, ("allen", "Josh Allen", "BN", "QB", 0.0)]
        wire = [available(f"q{i}", f"Wire QB {i}", "QB", 14.0) for i in (1, 2)]
        wire += [self.wr("a", 6.0), self.wr("b", 6.0)]
        choice = self.gate(rows, wire=wire)
        assert choice.yahoo_id != "allen"
        assert (choice.yahoo_id, choice.replaceable) == ("bench2", True)

        alone = self.gate(
            [r for r in rows if r[0] not in ("bench1", "bench2")], wire=wire
        )
        assert (alone.yahoo_id, alone.replaceable) == ("allen", False)
        assert "projects nothing this week" in alone.reason

    def test_an_injured_wire_player_does_not_set_the_level(self):
        """The review's second blocker: Yahoo does not discount projections
        for injury, so a 16-point IR back on the wire made a bench RB
        replaceable at his healthy number."""
        hurt = [
            AvailablePlayer(
                yahoo_id=f"ir{i}", name=f"Hurt RB {i}", position="RB", team="KC",
                projection=16.0, percent_rostered=30, injury="IR",
            )
            for i in (1, 2)
        ]
        rows = [r for r in self.DEEP if r[0] != "bench2"]
        assert self.gate(rows, wire=hurt).replaceable is False

    def test_a_starter_is_never_replaceable_unless_he_is_the_one_displaced(self):
        """The review's third blocker. With both bench players irreplaceable,
        the first draft walked on to a STARTER whose loss nothing priced."""
        # Nothing on the wire at RB or WR, so both bench players are
        # irreplaceable -- and two TEs that out-project the starting TE, which
        # the first draft took as licence to cut him.
        wire = [available(f"w{i}", f"Wire TE {i}", "TE", 40.0) for i in (1, 2)]
        choice = self.gate(self.DEEP, wire=wire, add_position="RB")
        assert choice.yahoo_id in ("bench1", "bench2")
        assert choice.replaceable is False

        displaced = self.gate(
            self.DEEP, wire=wire, add_position="RB", replaces_id="rb2"
        )
        assert (displaced.yahoo_id, displaced.replaceable) == ("rb2", True)

    def test_a_displaced_starter_on_ir_is_not_replaceable(self):
        """His loss is "priced" only at IR's unmeasured lasting share of zero,
        so cutting him would look free -- and his return is exactly what would
        be thrown away."""
        # rb2 is the cheapest legal cut, so the guard's verdict on HIM is the
        # one returned.
        snapshot = self.roster([
            (pid, name, slot, pos, 1.0 if pid == "rb2" else proj)
            for pid, name, slot, pos, proj in self.DEEP
            if pid not in ("bench1", "bench2")
        ])
        players = [
            ParsedPlayer(p.yahoo_id, p.name, p.slot, p.team, p.position, "IR")
            if p.yahoo_id == "rb2" else p
            for p in snapshot.players
        ]
        hurt = TeamSnapshot(
            team_id="9", team_name="Mine", league_name="L", players=players,
            projections=snapshot.projections,
            matchup=ParsedMatchup(published_totals=()), report=VerificationReport(),
        )
        choice = self.gate(hurt, wire=self.WIRE, add_position="RB", replaces_id="rb2")
        assert choice.replaceable is False
        assert "on IR" in choice.reason

    def test_a_defense_stream_stays_proposable_on_a_realistic_wire(self):
        """The review's streaming finding. With only a WORSE defense left on
        the wire, the outgoing starter is not "replaceable" by the wire at all
        -- and does not need to be: he is the starter the stream displaces, so
        his loss is the upgrade already priced. The old fixture's 30-point
        wire at every position hid which of the two it was relying on."""
        state = SeasonState(
            wins=9, losses=4, weeks_remaining=0, playoff_teams=8, league_teams=10
        )
        out = suggest_pickups(
            snapshot=snapshot(TestWhatActuallyChangedAndWhatDidNot.LINEUP),
            available=[
                available("s", "Stream DEF", "DEF", 16.0, waiver=False),
                available("w", "Worse DEF", "DEF", 8.0, waiver=False),
            ],
            state=state, league_mean=LIVE_MEAN, position=WaiverPosition(5, 10),
            posture=posture_for(15), week=15,
        )
        assert out and out[0].player.name == "Stream DEF"
        assert out[0].drop_id == "def" and out[0].drop_replaceable is True
        assert submittable(out, protected=frozenset()) is out[0]

    def test_a_rostered_player_echoed_on_the_wire_is_not_his_own_replacement(self):
        """Yahoo occasionally lists a player we hold. He cannot replace
        himself."""
        rows = [r for r in self.DEEP if r[0] != "bench1"]
        echoed = [self.wr("bench2", 5.0), self.wr("b", 5.0)]
        assert self.gate(rows, wire=echoed).replaceable is False

    def test_a_blend_can_never_make_a_cut_replaceable_that_yahoo_would_not(self):
        """The consensus may move a bench WR down and the wire up. Yahoo alone
        says 9.0 against a wire of 6.0s: keep him. Blended, 5.0 against 7.0
        and 6.5 would read as replaceable -- and a drop is irreversible. The
        guard judges him on the higher of his two numbers and the wire on the
        lower of each's, so a blend can only ever make a cut harder."""
        rows = [r for r in self.DEEP if r[0] not in ("bench1", "bench2")]
        rows.append(("bench2", "Other Bench", "BN", "WR", 9.0))
        raw = self.roster(rows)
        blended = raw.with_projections({**raw.projections, "bench2": 5.0})
        wire = [
            replace(self.wr("a", 7.0), yahoo_projection=6.0),
            replace(self.wr("b", 6.5), yahoo_projection=6.0),
        ]

        choice = self.gate(blended, wire=wire)

        assert choice.yahoo_id == "bench2"
        assert choice.replaceable is False
        assert choice.projection == 9.0 and choice.replacement_level == 6.0

    def _displacing(self, starter_yahoo, starter_blended):
        """A healthy starting WR, and a free-agent WR at 10.5 who would
        displace him. No bench, so the only possible cut is the starter."""
        raw = snapshot([("wr_s", "Starter WR", "WR", starter_yahoo)])
        decided = raw.with_projections({**raw.projections, "wr_s": starter_blended})
        return suggest_pickups(
            snapshot=decided,
            available=[replace(available("w", "Wire WR", "WR", 10.5, waiver=False),
                               yahoo_projection=10.5)],
            state=STATE, league_mean=107.0, position=POSITION, posture=POSTURE,
            week=WEEK,
        )

    def test_the_blend_alone_never_makes_a_displaced_starter_the_cut(self):
        """Yahoo 12.0, blended 8.0: the 10.5 pickup is an upgrade only on the
        blended number. Ranking on it is fine; cutting the starter on it is not,
        because a wrong match or a stale feed is exactly the per-player failure
        the average-error fit cannot see."""
        out = self._displacing(starter_yahoo=12.0, starter_blended=8.0)
        assert all(not (s.drop_id == "wr_s" and s.drop_replaceable) for s in out)
        assert submittable(out, protected=frozenset()) is None

    def test_a_displaced_starter_is_still_the_cut_when_yahoo_agrees(self):
        """The control: the same move with Yahoo's own 8.0 is proposable, so the
        test above is about the blend and not about the fixture."""
        out = self._displacing(starter_yahoo=8.0, starter_blended=8.0)
        move = submittable(out, protected=frozenset())
        assert move is not None and move.drop_id == "wr_s" and move.drop_replaceable

    def test_a_blend_that_agrees_with_yahoo_leaves_the_guard_where_it_was(self):
        rows = [r for r in self.DEEP if r[0] not in ("bench1", "bench2")]
        rows.append(("bench2", "Other Bench", "BN", "WR", 5.0))
        raw = self.roster(rows)
        blended = raw.with_projections({**raw.projections, "bench2": 4.0})
        wire = [
            replace(self.wr("a", 7.5), yahoo_projection=7.0),
            replace(self.wr("b", 6.5), yahoo_projection=6.0),
        ]
        choice = self.gate(blended, wire=wire)
        # Judged on max(4.0, 5.0) = 5.0 against min(6.5, 6.0) = 6.0.
        assert choice.replaceable is True
        assert choice.projection == 5.0 and choice.replacement_level == 6.0


# The live inputs of the 2026-09-22 scan, which is where Stream H was measured:
# 1-0-0, twelve regular-season weeks left, 8 of 10 qualify, league mean 103.26,
# this team the highest-projected in the league at 113.84.
LIVE_STATE = SeasonState(
    wins=1, losses=0, weeks_remaining=12, playoff_teams=8, league_teams=10
)
LIVE_MEAN = 103.26
LIVE_TEAM = TeamStrength(113.84, 24.0)


class TestTheBarCarriesNoObjectiveOfItsOwn:
    """`FLOOR_ODDS_GAIN = 0.005` was half a point of PLAYOFF odds.

    That is a currency, not a quantity. Left as a constant while the scan moved
    to title odds, it would have made the bot several times more claim-happy
    overnight — a behavior change arriving as a side effect of a modeling
    change nobody chose. D7 forbids fixing that by scaling it on sight, and
    there was nothing to re-fit it against: no waiver backtest has ever existed
    in this repo, and `decide/waiver_priority.py` said in its own docstring that
    the number had never been validated against realized outcomes.
    """

    def test_the_derived_floor_reproduces_the_old_number_in_the_old_units(self):
        """The proof that this is a unit conversion rather than a retune.

        Priced through the objective the bar was WRITTEN for, the derivation —
        one minimum-worthwhile point held to the end of the season — lands at
        0.39pp against the 0.50pp that was hardcoded. Not identical, and the
        test says so rather than smoothing it: that 22% gap is the size of the
        un-fittedness in the number being replaced, and it is the direction of
        slightly MORE permissive at the back of the queue.
        """
        in_old_units = marginal_playoff_value(
            state=LIVE_STATE,
            current=LIVE_TEAM,
            improved=TeamStrength(LIVE_TEAM.mean + MIN_UPGRADE_POINTS, 24.0),
            league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=None,
        )
        assert in_old_units == pytest.approx(0.0039, abs=0.0008)

    def test_the_floor_actually_used_is_in_title_units_and_larger(self):
        """And this is why leaving the constant alone would have been a silent
        loosening: the same claim is simply worth more in the currency the scan
        now reports. Measured here at 0.598pp against the old hardcoded 0.50pp.

        It was 1.285pp -- 2.6x -- until the floor was charged the same measured
        retention as the candidates; see the class below. That is the one number
        that moved, and it moved because the floor stopped being priced in
        different units from what it is compared against."""
        derived = reference_floor(
            state=LIVE_STATE, current=LIVE_TEAM, league_mean=LIVE_MEAN
        )
        assert derived == pytest.approx(0.0060, abs=0.001)
        assert derived > 0.005


class TestTheFloorIsPricedLikeACandidate:
    """the roadmap Stream H2, step 4. The floor is "what a minimum-worthwhile pickup
    is worth", and after H2.1 it was the one quantity on the page still priced
    at face value: +1.0 point, permanently, with full bracket credit, while
    every candidate was charged `UPGRADE_RETENTION` and, in December,
    `BRACKET_RETENTION_RATIO` of that. So the floor sat at 2.15x what a real
    +1.0 candidate was worth, and every bar built on it was that much too high.
    """

    @pytest.mark.parametrize("weeks_remaining", [12, 6, 2, 1])
    def test_a_minimum_worthwhile_candidate_prices_at_exactly_the_floor(
        self, weeks_remaining
    ):
        """Exact equality, not approx: same function, same simulation count,
        same seed. That is what makes the back of the queue a real line -- a
        +1.0 pickup ties the bar there and `>=` claims him -- and what fails the
        moment either side is priced on a different path. Sampled late in the
        season too, because the last two valuation bugs lived outside the weeks
        the suite ran at."""
        state = SeasonState(
            wins=5, losses=3, weeks_remaining=weeks_remaining,
            playoff_teams=8, league_teams=10,
        )
        floor = reference_floor(state=state, current=LIVE_TEAM, league_mean=LIVE_MEAN)
        for position in ("RB", "WR", "TE", "QB"):
            candidate, _ = candidate_title_value(
                state=state, current=LIVE_TEAM, upgrade=MIN_UPGRADE_POINTS,
                position=position, league_mean=LIVE_MEAN,
            )
            assert candidate == floor, (position, weeks_remaining)

    def test_the_floor_is_below_the_face_value_it_used_to_be(self):
        """The regression this class exists for: a floor priced at face value
        while candidates are discounted. 0.598pp against 1.285pp at the live
        inputs; asserted with a wide margin because the ratio (0.465) is several
        hundred seed standard deviations from 1."""
        floor = reference_floor(
            state=LIVE_STATE, current=LIVE_TEAM, league_mean=LIVE_MEAN
        )
        face_value = marginal_title_value(
            state=LIVE_STATE, current=LIVE_TEAM,
            improved=TeamStrength(LIVE_TEAM.mean + MIN_UPGRADE_POINTS, 24.0),
            league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=None,
            n_sims=50_000,
        )
        assert floor < 0.6 * face_value

    def test_a_marginal_claim_at_the_back_of_the_queue_is_made(self):
        """What the corrected floor changes, end to end through the job. +1.5
        at queue position ten prices at 0.90pp against a 0.60pp bar -- about
        fifty seed standard deviations clear. Under the face-value floor the
        bar was 1.29pp and he was held."""
        out = suggest_pickups(
            snapshot=snapshot(TestWhatActuallyChangedAndWhatDidNot.LINEUP),
            available=[available("x", "Marginal", "WR", 6.5)],
            state=LIVE_STATE, league_mean=LIVE_MEAN,
            position=WaiverPosition(10, 10), posture=posture_for(3), week=3,
        )
        assert out and out[0].is_claim
        assert out[0].claim.should_claim is True
        assert out[0].upgrade_points == pytest.approx(1.5)


class TestAFreeAgentIsHeldToTheFloorAlone:
    """A free agent spends no queue position, so the part of the claim bar that
    prices the position does not apply to him. Until 2026-09-24 he was held to
    an un-fitted QUARTER of the claim bar, which still moved with the queue: at
    the live inputs a +1.0 free agent was skipped at position one and surfaced
    as ADD NOW at position ten, for a move that costs the same everywhere."""

    def _suggest(self, candidate, *, priority, week=3, state=LIVE_STATE):
        return suggest_pickups(
            snapshot=snapshot(TestWhatActuallyChangedAndWhatDidNot.LINEUP),
            available=[candidate],
            state=state, league_mean=LIVE_MEAN,
            position=WaiverPosition(priority, 10), posture=posture_for(week),
            week=week,
        )

    def test_the_verdict_does_not_depend_on_the_queue(self):
        """+1.5 is 0.90pp, clear of the 0.60pp floor at every position. Under
        the quarter-bar he was skipped at position one (1.28pp bar) and added
        at ten (0.32pp)."""
        verdicts = {
            priority: bool(
                self._suggest(
                    available("x", "Free", "WR", 6.5, waiver=False),
                    priority=priority,
                )
            )
            for priority in (1, 4, 10)
        }
        assert verdicts == {1: True, 4: True, 10: True}

    @pytest.mark.parametrize(("week", "weeks_remaining"), [(3, 12), (13, 2)])
    def test_the_bar_it_was_held_to_is_the_floor(self, week, weeks_remaining):
        """And the suggestion records THAT bar, not the claim bar he never
        faced -- `_valuation` writes it to the proposal row, and a row naming a
        bar that was not applied cannot be audited.

        Week 13 as well, because every other job-level test here runs at a
        1.0x posture: a job that dropped the multiplier would pass them all."""
        state = SeasonState(
            wins=5, losses=3, weeks_remaining=weeks_remaining,
            playoff_teams=8, league_teams=10,
        )
        floor = reference_floor(state=state, current=LIVE_TEAM, league_mean=LIVE_MEAN)
        expected = floor * posture_for(week).waiver_bar_multiplier
        out = self._suggest(
            available("x", "Free", "WR", 6.5, waiver=False),
            priority=1, week=week, state=state,
        )
        assert out and not out[0].is_claim
        assert out[0].claim.threshold == expected
        assert _valuation(out[0])["threshold"] == round(expected, 6)

    def test_the_reasoning_does_not_talk_about_a_queue_spot(self):
        """The rationale is what the user reads in the proposal. Before this, a
        free agent below the claim bar carried `decide_claim`'s text -- "the
        queue spot is worth more than this player" -- about a move that spends
        no queue spot."""
        out = self._suggest(available("x", "Free", "WR", 6.5, waiver=False), priority=1)
        assert out
        reasoning = out[0].claim.reasoning
        assert "costs no waiver position" in reasoning
        assert "queue spot" not in reasoning
        assert "title odds" in reasoning
        assert to_action(out[0], league_key="470.l.1", week=3).rationale == reasoning

    def test_a_streaming_free_agent_is_still_out_of_scope_early(self):
        """The deferred D5 question stays deferred: a one-week defense is priced
        against a season-long yardstick, which a realistic stream does not clear
        early AT THIS TEAM'S STRENGTH. Not "at any size": a +30 one-week DEF
        clears it at Week 3 for a league-average team, and much less does for a
        team near elimination -- see `reference_floor`. This pins only the live
        state. A +17.2 one-week defense prices at 0.13pp at the live inputs:
        below the 0.60pp floor, and below the old quarter-bar's 0.32pp at the
        back of the queue as well -- so this pins that the change did NOT open
        streaming, rather than claiming it closed something."""
        assert self._suggest(
            available("x", "Streaming DEF", "DEF", 30.0, waiver=False), priority=10
        ) == []

    def test_decide_add_is_a_plain_comparison_against_its_own_bar(self):
        """Exact arithmetic, no simulation: the verdict is `>=` against floor
        times multiplier, and the reported threshold is that bar."""
        at = decide_add(
            player_id="x", player_name="X", odds_gain=0.008, floor=0.01,
            unit="title odds", bar_multiplier=0.8,
        )
        below = decide_add(
            player_id="y", player_name="Y", odds_gain=0.0079, floor=0.01,
            unit="title odds", bar_multiplier=0.8,
        )
        assert at.should_claim is True and at.threshold == pytest.approx(0.008)
        assert below.should_claim is False
        assert "costs no waiver position" in at.reasoning
        assert "queue" not in below.reasoning

    def test_a_playoff_week_free_agent_is_priced_in_that_weeks_win_probability(self):
        """Weeks 15-17 use the single-week objective and the 0.3x posture. The
        free-agent path had no test there: its bar must be the single-week
        floor times 0.3, and its reasoning must name that currency."""
        out = suggest_pickups(
            snapshot=snapshot(TestWhatActuallyChangedAndWhatDidNot.LINEUP),
            available=[available("x", "Free", "WR", 7.0, waiver=False)],
            state=SeasonState(wins=9, losses=4, weeks_remaining=0,
                              playoff_teams=8, league_teams=10),
            league_mean=LIVE_MEAN, position=WaiverPosition(1, 10),
            posture=posture_for(15), week=15,
        )
        assert out and not out[0].is_claim
        assert posture_for(15).waiver_bar_multiplier == 0.3
        assert out[0].claim.threshold < out[0].odds_gain
        assert "this week's win probability" in out[0].claim.reasoning
        assert "title odds" not in out[0].claim.reasoning

    @pytest.mark.parametrize("week", [3, 9, 12, 13, 14, 15, 16, 17])
    def test_a_free_agent_is_never_held_to_more_than_a_claim(self, week):
        """The invariant the posture multiplier is applied for. Late postures
        scale the claim bar below 1.0x, and a bare floor would then hold a free
        agent to MORE than a claim at the back of the queue that costs a queue
        spot. Exact arithmetic, no simulation."""
        posture = posture_for(week)
        for weeks_remaining in (12, 6, 2, 1, 0):
            for priority in range(1, 11):
                claim_bar = claim_threshold(
                    WaiverPosition(priority, 10), weeks_remaining, floor=0.01
                ) * posture.waiver_bar_multiplier
                fa_bar = free_agent_threshold(
                    floor=0.01, bar_multiplier=posture.waiver_bar_multiplier
                )
                assert fa_bar <= claim_bar + 1e-15

    def test_the_threshold_refuses_to_guess_a_floor(self):
        """Required rather than defaulted, for the reason `build_executor`
        requires its `kind`: a default is how a caller silently inherits the
        units of an objective it stopped using."""
        with pytest.raises(TypeError):
            claim_threshold(POSITION, 10)  # type: ignore[call-arg]

    def test_the_bar_still_rises_with_position_and_with_weeks_left(self):
        """The SHAPE was never the problem and is unchanged: more to lose at the
        front of the queue, more chances to spend it with more season left."""
        front = claim_threshold(WaiverPosition(1, 10), 12, floor=0.01)
        back = claim_threshold(WaiverPosition(10, 10), 12, floor=0.01)
        early = claim_threshold(WaiverPosition(1, 10), 12, floor=0.01)
        late = claim_threshold(WaiverPosition(1, 10), 1, floor=0.01)
        assert front > back
        assert early > late
        assert back == pytest.approx(0.01), "the back of the queue IS the floor"

    def test_the_decision_names_the_currency_it_actually_used(self):
        """An alert naming the wrong objective is the cheap version of the
        failure AGENTS.md calls the worst one. The string used to be the
        hardcoded words "playoff odds" in a function that no longer computes
        them."""
        claimed = decide_claim(
            player_id="x", player_name="X", odds_gain=0.99,
            position=POSITION, weeks_remaining=10, floor=0.01, unit="title odds",
        )
        held = decide_claim(
            player_id="y", player_name="Y", odds_gain=0.0,
            position=POSITION, weeks_remaining=10, floor=0.01, unit="title odds",
        )
        assert "title odds" in claimed.reasoning
        assert "title odds" in held.reasoning
        assert "playoff odds" not in claimed.reasoning
        assert "playoff odds" not in held.reasoning


class TestWhatActuallyChangedAndWhatDidNot:
    """Stream H, end to end, at the inputs it was measured on.

    This class has been wrong twice, both times by claiming a behavior change
    that was not there, and both times caught by reverting code rather than by
    reading it. The history is kept because it is the useful part.

    First it was named for the objective swap and asserted the swap flipped a
    verdict; the tests passed against the OLD objective. Then it asserted the
    derived FLOOR declined a borderline add at the front of the queue; that
    verdict turned out to be decided by simulation noise and reversed when the
    floor was simulated more precisely.

    The decomposition, at the live 2026-09-22 inputs, with the floor at
    `FLOOR_SIMULATIONS` (now `SIMULATIONS`):

        OLD objective + OLD hardcoded floor   bar 1.490pp   +4.5 season -> hold
        OLD objective + derived floor         bar 1.162pp   +4.5 season -> CLAIM
        NEW objective + derived floor         bar 3.830pp   +4.5 season -> CLAIM
        NEW objective + OLD hardcoded floor   bar 1.490pp   +4.5 season -> CLAIM

    Read the fourth row against the third: under the new objective the two
    floors agree on THIS candidate at this queue position. They differ only at
    waiver positions nine and ten, and only on a four-week hold, where the
    derived floor is the stricter of the two. Everywhere else what decided a
    claim was the hold-length step function.

    **That table is H1 history, priced under the retired step function.** H2.1
    replaced the step with measured retention (`UPGRADE_RETENTION`), under
    which +4.5 is worth 2.88pp -- a HOLD at position four's 3.83pp bar, until
    step 4 priced the floor like a candidate and that bar fell to 1.78pp. The
    current verdicts live in the tests below, each asserted only at a queue
    position where it is several seed standard deviations clear.

    That is not a disappointment and it is not nothing. The objective swap being
    decision-neutral is the safety property the derived floor exists to give —
    a bar priced through the same objective as the candidates cannot make the
    bot more claim-happy just because the currency got bigger, which is what a
    change shipping without out-of-sample validation (D6) has to be able to say
    for itself. What the change buys is a reported number in the currency the
    league is actually played for, duration priced into December, a stash value
    that was structurally zero before, and a floor that will not go stale the
    next time the objective moves.
    """

    # Every slot is given explicitly, and that is load-bearing. `snapshot()`
    # drops filler for any slot the caller provides, and all three filler WRs
    # share the slot string "WR" — so overriding one WR silently removes 36
    # points and leaves a 73-point team facing a 103-point league. Every
    # valuation then comes off a part of the odds curve this team is nowhere
    # near. This lineup totals 113.84, which is what the real team projected on
    # 2026-09-22, so the numbers in these tests are the measured ones.
    LINEUP = [
        ("qb", "QB", "QB", 22.0),
        ("rb", "RB", "RB", 16.0),
        ("wr_weak", "Weak WR", "WR", 5.0),
        ("wr2", "WR Two", "WR", 14.0),
        ("wr3", "WR Three", "WR", 13.0),
        ("te", "TE", "TE", 10.0),
        ("flex", "Flex", "W/R/T", 12.0),
        ("k", "K", "K", 9.0),
        ("def", "DEF", "DEF", 12.84),
    ]

    def _suggest(self, candidate, *, priority=4):
        return suggest_pickups(
            snapshot=snapshot(self.LINEUP),
            available=[candidate],
            state=LIVE_STATE, league_mean=LIVE_MEAN,
            position=WaiverPosition(priority, 10), posture=posture_for(3), week=3,
        )

    def test_the_fixture_is_the_team_that_was_measured(self):
        """Guarding the trap above. If this total drifts, every threshold in
        this class is being read off a different part of the odds curve and the
        tests below stop meaning what their names say."""
        snap = snapshot(self.LINEUP)
        total = sum(snap.projections[p.yahoo_id] for p in snap.starters)
        assert total == pytest.approx(113.84)

    def test_a_streaming_defense_still_does_not_clear_the_bar(self):
        """The 2026-09-22 answer, which the engine got RIGHT: four candidates,
        all streaming defenses, correctly held at one week. If the swap made
        these claimable it would be loosening the bot on exactly the move it
        makes most often."""
        assert self._suggest(available("x", "Streaming DEF", "DEF", 18.0)) == []

        # And not for want of being a big enough upgrade — that is the whole
        # point. The identical +5.16 points at a position the roster HOLDS is
        # suggested and claimed. Without this control the assertion above would
        # pass just as happily against a candidate rejected for projecting too
        # low, or for having no legal drop.
        #
        # At waiver position EIGHT: under measured retention a +5.16 add is
        # worth 3.33pp, which did not clear the H2.1-era 3.83pp bar at position
        # four, and a control that is itself declined controls for nothing. At
        # eight the bar is now 0.99pp, far below him.
        held = self._suggest(available("y", "Bell Cow", "WR", 5.0 + 5.16), priority=8)
        assert held and held[0].claim.should_claim is True
        assert held[0].upgrade_points == pytest.approx(5.16)
        assert held[0].retained_points == pytest.approx(retained_upgrade("WR", 5.16))

    def test_a_plus_four_and_a_half_add_is_claimed_where_its_bar_allows(self):
        """Current behavior, at a queue position where the verdict is not a
        coin flip. Under measured retention (`UPGRADE_RETENTION`) +4.5 is worth
        2.88pp. With the floor priced like a candidate the bars at positions
        four, six and eight are 1.78 / 1.39 / 0.99pp, so he now clears all
        three; eight is kept because it was the only clear one under the
        H2.1-era bars (3.83 / 2.98 / 2.13pp)."""
        out = self._suggest(available("x", "Bell Cow", "WR", 9.5), priority=8)
        assert out
        assert out[0].upgrade_points == pytest.approx(4.5)
        assert out[0].retained_points == pytest.approx(retained_upgrade("WR", 4.5))
        assert out[0].claim.should_claim is True

    def test_the_old_hardcoded_floor_declined_a_bell_cow_at_position_four(self):
        """History, pinned so it stays a measured claim rather than a
        remembered one: the credit for H1's first verdict change went to the
        DERIVED FLOOR, not to the objective.

        +4.5 points held all season measured 1.38pp of playoff odds against the
        old hardcoded bar of 1.49pp at position four — declined by 0.11pp.
        Priced through the same objective, the floor is 0.39pp rather than
        0.50pp, the bar is 1.16pp, and the same player clears it. The old
        constant was rejecting a bell-cow back on the strength of a number
        nobody ever fitted. Entirely in the old units and the old duration
        model, so nothing in this change moves it.
        """
        old_units = marginal_playoff_value(
            state=LIVE_STATE, current=LIVE_TEAM,
            improved=TeamStrength(LIVE_TEAM.mean + 4.5, 24.0),
            league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=None,
        )
        old_bar = claim_threshold(WaiverPosition(4, 10), 12, floor=0.005)
        assert old_units < old_bar
        derived_bar = claim_threshold(
            WaiverPosition(4, 10), 12,
            floor=marginal_playoff_value(
                state=LIVE_STATE, current=LIVE_TEAM,
                improved=TeamStrength(LIVE_TEAM.mean + 1.0, 24.0),
                league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=None,
            ),
        )
        assert old_units > derived_bar

    def test_swapping_the_objective_alone_does_not_loosen_the_bot(self):
        """The safety property, and the reason the floor is derived at all.

        Both sides of the comparison move together: title odds make the same
        claim worth ~3.7x more AND the floor worth ~3.7x more, so a verdict
        cannot flip merely because the currency got bigger. This is what makes
        Stream H a modeling change rather than a behavior change — which is
        exactly what a change shipping without out-of-sample validation (D6)
        has to be able to say for itself.
        """
        bump, hold = 4.5, 12
        improved = TeamStrength(LIVE_TEAM.mean + bump, 24.0)
        priced = {"state": LIVE_STATE, "current": LIVE_TEAM, "improved": improved,
                  "league_mean": LIVE_MEAN, "league_sd": 24.0}
        one_point = {**priced, "improved": TeamStrength(LIVE_TEAM.mean + 1.0, 24.0)}

        for value in (marginal_playoff_value, marginal_title_value):
            floor = value(**one_point, upgrade_weeks=None)
            bar = claim_threshold(WaiverPosition(4, 10), 12, floor=floor)
            assert value(**priced, upgrade_weeks=hold) >= bar

    def test_but_a_mid_length_hold_is_relatively_devalued(self):
        """What the objective genuinely changes: how a pickup's DURATION is
        priced against the bar. The floor is a season-long upgrade, so a
        four-week hold is measured against a full-season yardstick — and in
        title odds it falls much further short, because it collects none of the
        bracket term that makes the yardstick large.

            +6.0 held four weeks, as a fraction of its own bar
                playoff odds   0.82pp / 1.16pp = 0.71
                title odds     1.28pp / 4.33pp = 0.30
        """
        improved = TeamStrength(LIVE_TEAM.mean + 6.0, 24.0)
        priced = {"state": LIVE_STATE, "current": LIVE_TEAM, "improved": improved,
                  "league_mean": LIVE_MEAN, "league_sd": 24.0}
        one_point = {**priced, "improved": TeamStrength(LIVE_TEAM.mean + 1.0, 24.0)}

        shares = []
        for value in (marginal_playoff_value, marginal_title_value):
            floor = value(**one_point, upgrade_weeks=None)
            bar = claim_threshold(WaiverPosition(4, 10), 12, floor=floor)
            shares.append(value(**priced, upgrade_weeks=4) / bar)

        playoff_share, title_share = shares
        assert title_share < playoff_share / 2
        assert title_share < 1.0, "still declined, and further from the bar"

    def test_and_a_marginal_pickup_is_still_declined(self):
        """The bar did not simply move down. A pickup barely above the
        minimum-worthwhile line is what the floor is calibrated ON, so it must
        sit below a bar that is several times the floor at this queue
        position."""
        out = self._suggest(available("x", "Marginal", "WR", 6.5))
        assert out == [] or out[0].claim.should_claim is False

    def test_the_derived_floor_never_loosens_the_bar(self):
        """What is safe to assert about the floor, after two attempts that were
        not.

        Attempt one said the derived floor DECLINES a +4.0 season-long add at
        waiver position one where the old constant would claim him — 5.715pp
        against a 5.767pp bar, a twentieth of a point. That was a coin flip:
        measured over 60 seeds it went the other way in 44 of them.

        Attempt two said the two floors differ at positions nine and ten on a
        +3.9 four-week hold. That was an exact set equality over sixty
        boolean-pair comparisons, three of whose margins sat inside one standard
        deviation; it held in 18 of 40 seeds. It also silently re-imported the
        position-one knife edge, because asserting a cell does NOT differ is the
        same coin flip with the sign reversed.

        So this asserts only exact arithmetic on the floors plus candidate
        verdicts that are several standard deviations clear. The cells in
        between are genuinely ambiguous, and the honest thing is to leave them
        unasserted rather than to pin whichever way this seed fell.

        "Never loosens" is measured against the RETIRED 0.50pp constant, and the
        margin is much smaller than it was. Since the floor is priced like a
        candidate (the roadmap Stream H2, step 4) it is 0.598pp, not 1.285pp: 20%
        above that constant rather than 2.6x. Still about four seed standard
        deviations clear -- measured over 30 seeds at 50k, the floor's sd is
        0.025pp -- so it stays asserted, but only as `>`. Step 4 lowered every
        bar relative to H2.1 on purpose; what this pins is that it did not go
        below the pre-title-odds constant.
        """
        derived = reference_floor(
            state=LIVE_STATE, current=LIVE_TEAM, league_mean=LIVE_MEAN
        )
        # Exact: no simulation on either side of these comparisons.
        for priority in range(1, 11):
            position = WaiverPosition(priority, 10)
            assert claim_threshold(position, 12, floor=derived) >= claim_threshold(
                position, 12, floor=0.005
            ), f"the derived floor loosened the bar at position {priority}"

        # At the back of the queue `claim_threshold` collapses to the floor, so
        # there the floor's level IS the whole decision.
        back = claim_threshold(WaiverPosition(10, 10), 12, floor=derived)
        assert back == pytest.approx(derived)
        assert back > 0.005

        # Candidate verdicts, only where the margin is enormous: +10.0 is
        # 6.48pp against a worst-case 2.37pp bar. This used +6.0 until measured
        # retention replaced the step function.
        #
        # +1.0 is no longer asserted strictly below every bar: since the floor
        # is priced like a candidate, +1.0 IS the floor, so at the back of the
        # queue he ties it exactly (deterministically -- same function, seed and
        # n_sims) and everywhere else he is below it.
        big, _ = candidate_title_value(
            state=LIVE_STATE, current=LIVE_TEAM, upgrade=10.0,
            position="WR", league_mean=LIVE_MEAN,
        )
        small, _ = candidate_title_value(
            state=LIVE_STATE, current=LIVE_TEAM, upgrade=1.0,
            position="WR", league_mean=LIVE_MEAN,
        )
        assert small == back
        for priority in range(1, 11):
            bar = claim_threshold(WaiverPosition(priority, 10), 12, floor=derived)
            assert big > bar
            assert small <= bar

    def test_the_queue_position_decides_now_that_the_cliff_is_gone(self):
        """This test used to pin the opposite, and the history is the point.

        Under the step function, title value jumped from 0.407pp at +3.9 to
        5.406pp at +4.0 — a 13.3x step manufactured by `SEASON_LONG_UPGRADE`,
        a constant with no feature in the data under it — and all ten bars this
        league can produce sat inside that gap. So the claim decision was a
        points threshold and the waiver-position model changed no answer at
        all. The test asserted that, as a property to revisit.

        Measured retention (`scripts/probe_hold_weeks.py`) is proportional, so
        both halves invert. There is no step at 4.0, and a mid-sized upgrade is
        now claimed or held BY QUEUE POSITION: +2.0 prices at about 1.23pp,
        1.15pp below the 2.37pp bar at the front and 0.63pp above the 0.60pp
        bar at the back -- each several seed standard deviations clear. (It was
        +3.0 against 5.10 / 1.29pp until the floor was priced like a candidate
        and every bar fell to 46%; +3.0 now sits only 0.5pp under the front.)
        """
        # Through `candidate_title_value`, not re-derived here. Re-deriving is
        # what made three earlier tests pass against a broken call site.
        def value(bump):
            gain, _ = candidate_title_value(
                state=LIVE_STATE, current=LIVE_TEAM, upgrade=bump,
                position="WR", league_mean=LIVE_MEAN,
            )
            return gain

        grid = [1.0, 2.0, 3.0, 3.9, 4.0, 4.1, 6.0, 10.0]
        values = [value(b) for b in grid]
        assert values == sorted(values)
        below, at, above = values[3], values[4], values[5]
        assert at < 1.2 * below, "a step at the old SEASON_LONG_UPGRADE"
        assert above < 1.2 * at

        floor = reference_floor(
            state=LIVE_STATE, current=LIVE_TEAM, league_mean=LIVE_MEAN
        )
        front = claim_threshold(WaiverPosition(1, 10), 12, floor=floor)
        back = claim_threshold(WaiverPosition(10, 10), 12, floor=floor)
        mid = value(2.0)
        assert mid < front - 0.01, "held at the front of the queue"
        assert mid > back + 0.005, "claimed at the back of the queue"

    def test_the_job_charges_both_measured_constants(self):
        """Read off the JOB, and pinned against the two quantities the probe
        measured: the retained edge through the regular season, and a smaller
        share of it in Weeks 15-17. Either constant dropped from the call site
        -- the bracket priced at the regular-season edge, or the raw projection
        charged in full -- changes this number."""
        gain, _ = candidate_title_value(
            state=LIVE_STATE, current=LIVE_TEAM, upgrade=6.0,
            position="WR", league_mean=LIVE_MEAN,
        )
        retained = UPGRADE_RETENTION * 6.0
        charged = {
            "improved": TeamStrength(LIVE_TEAM.mean + retained, 24.0),
            "state": LIVE_STATE, "current": LIVE_TEAM, "league_mean": LIVE_MEAN,
            "league_sd": 24.0, "upgrade_weeks": None, "n_sims": 50_000,
        }
        expected = marginal_title_value(
            **charged,
            playoff_improved=TeamStrength(
                LIVE_TEAM.mean + retained * BRACKET_RETENTION_RATIO, 24.0
            ),
        )
        undiscounted_december = marginal_title_value(**charged)
        assert gain == pytest.approx(expected, abs=1e-12)
        assert gain < undiscounted_december

    def test_a_held_pickup_late_in_the_season_is_bounded_both_ways(self):
        """Weeks 12-14 are where the last duration bug lived, outside every
        `weeks_remaining` the suite sampled. For a skill player the retained
        share no longer depends on the remainder, so check the thing that could
        break: he is worth more than the same points streamed for a week, and
        less than the same points guaranteed through December."""
        for weeks_remaining in (3, 2, 1):
            state = SeasonState(
                wins=5, losses=3, weeks_remaining=weeks_remaining,
                playoff_teams=8, league_teams=10,
            )
            held, retained = candidate_title_value(
                state=state, current=LIVE_TEAM, upgrade=6.0,
                position="WR", league_mean=LIVE_MEAN,
            )
            streamed, _ = candidate_title_value(
                state=state, current=LIVE_TEAM, upgrade=6.0,
                position="DEF", league_mean=LIVE_MEAN,
            )
            guaranteed = marginal_title_value(
                state=state, current=LIVE_TEAM,
                improved=TeamStrength(LIVE_TEAM.mean + 6.0, 24.0),
                league_mean=LIVE_MEAN, league_sd=24.0, upgrade_weeks=None,
                n_sims=50_000,
            )
            assert retained == pytest.approx(retained_upgrade("WR", 6.0))
            assert streamed < held < guaranteed, (weeks_remaining, streamed, held)

    @pytest.mark.parametrize(
        ("week", "weeks_remaining"), [(12, 3), (13, 2), (14, 1)]
    )
    @pytest.mark.parametrize("bump", [2.0, 6.0])
    def test_a_streamed_defense_is_never_a_december_asset(
        self, week, weeks_remaining, bump
    ):
        """The coverage gap that let a real bad recommendation through.

        `playoff_participation` was a function of `weeks_remaining` alone, and
        `weeks_remaining` counts REGULAR-SEASON weeks — so for a fixed one-week
        hold the December share climbed as the season shortened, reaching
        **1.000** at Week 14. A defense streamed for a single matchup collected
        the entire bracket term: a +6.0 DEF priced at 8.04pp against a 1.11pp bar
        and was recommended, within 2% of a bell-cow back held the whole rest of
        the way, on the same line of the alert that said `over ~1 week(s)`.

        Nothing surfaced in Weeks 3-12, and every test in the change ran at
        `weeks_remaining` of 12, 10 or 0 — eleven weeks from where the behavior
        inverted. These three weeks are that gap.

        Two fixes hold it shut, and both are needed. The horizon now runs to the
        end of the bracket, so a one-week hold tops out at 0.0498 instead of
        1.000. And `candidate_title_value` passes `reaches_playoffs=False` for
        the streaming positions, because a defense is one week CATEGORICALLY
        (`retained_upgrade` returns None) — at Week 14 duration alone cannot tell a streamed
        defense from a player who is yours through December, so the position
        class has to say.
        """
        state = SeasonState(
            wins=5, losses=3, weeks_remaining=weeks_remaining,
            playoff_teams=8, league_teams=10,
        )
        gain, retained = candidate_title_value(
            state=state, current=LIVE_TEAM, upgrade=bump,
            position="DEF", league_mean=LIVE_MEAN,
        )
        floor = reference_floor(
            state=state, current=LIVE_TEAM, league_mean=LIVE_MEAN
        )
        bar = claim_threshold(WaiverPosition(5, 10), weeks_remaining, floor=floor)

        assert retained is None
        assert gain < bar, (
            f"week {week}: a +{bump} streamed defense priced at {gain * 100:.3f}pp "
            f"against a {bar * 100:.3f}pp bar and would be recommended"
        )
        # And not merely below the bar — nowhere near it. The old behavior was
        # 7x OVER the bar, so a test that only just passed would not be evidence.
        assert gain < bar / 10

    def test_the_claim_reasoning_reports_title_odds(self):
        """What the user actually reads. The currency in the message must be the
        currency in the decision.

        Position eight, for the reason given in
        `test_a_season_long_upgrade_now_clears_a_bar_it_used_to_miss`: an empty
        list is what a declined claim returns, so at a position where +4.5 is a
        hold or a tie this test would silently be asserting that verdict.
        """
        out = self._suggest(available("x", "Bell Cow", "WR", 9.5), priority=8)
        assert out, "the premise: he is claimed here, several sd clear"
        assert "title odds" in out[0].claim.reasoning
        assert "playoff odds" not in out[0].claim.reasoning


class TestASecondSourceMustAgreeBeforeADrop:
    def _move(self, projection=10.4, *, fills_hole="", drop_id="d"):
        return WaiverSuggestion(
            player=available("x", "Thomas Fidone II", "TE", projection),
            replaces_name="Starter", replaces_id="s", upgrade_points=2.0, odds_gain=0.01,
            retained_points=1.0, claim=None, drop_id=drop_id, drop_name="Harold Fannin Jr.",
            drop_replaceable=True, fills_hole=fills_hole,
        )

    def test_no_sleeper_projection_holds_the_drop_back(self):
        assert "no role" in unconfirmed(self._move(), {"x": None})
        assert "no role" in unconfirmed(self._move(), {"x": 0.0})

    def test_a_large_gap_holds_it_back_and_a_normal_one_does_not(self):
        assert "Sleeper at 6.3" in unconfirmed(self._move(), {"x": 6.3})
        assert unconfirmed(self._move(), {"x": 7.0}) == ""

    def test_sleeper_higher_is_no_objection(self):
        assert unconfirmed(self._move(), {"x": 18.0}) == ""

    def test_an_unmatched_player_is_not_evidence(self):
        assert unconfirmed(self._move(), {}) == ""

    def test_a_hole_fill_and_an_add_with_no_drop_are_exempt(self):
        assert unconfirmed(self._move(fills_hole="TE"), {"x": None}) == ""
        assert unconfirmed(self._move(drop_id=""), {"x": None}) == ""
