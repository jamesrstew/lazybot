"""A starter on bye, and the empty slot he leaves.

Two defects, found together while preparing for autonomy (2026-09-24):

1. **A bye read as a permanent hole.** Yahoo projects a player on bye at zero,
   and `lasting_points` scales THIS week's projection, so the waiver scan
   measured a held pickup against 0.0: any player at his position became a
   season-long upgrade of his whole projection, and `choose_drop` offered the
   bye starter himself as "the starter this pickup displaces" -- replaceable.
   With transactions live, the Week 7 scan could have cut Josh Allen.
2. **An empty slot was filled by nothing.** The lineup optimizer correctly
   leaves a slot empty when nobody can fill it, and nothing in the waiver scan
   tried to. No backup QB meant Week 7 started nobody at QB.

The roster here is built explicitly, with real positions and a real bench,
rather than from `test_waivers.snapshot()`, whose filler is not a legal lineup
under `weekly.SLOTS` (see FLEX_FILLER there).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import ProposedAction
from fantasy_bot.decide.strategy import posture_for
from fantasy_bot.decide.waiver_priority import WaiverPosition
from fantasy_bot.ingest.league_settings import LeagueSettings, WaiverType
from fantasy_bot.ingest.verify import VerificationReport
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot, TeamStanding
from fantasy_bot.ingest.yahoo_html import (
    AvailablePlayer,
    LeagueTeam,
    ParsedLeagueWeek,
    ParsedMatchup,
    ParsedPlayer,
    PlayerPoints,
    TeamRecord,
)
from fantasy_bot.jobs.waivers import (
    VALUATION_KEY,
    WEEK_ODDS_UNIT,
    _after_move,
    _weeks_remaining,
    lineup_holes,
    planned_lineup,
    run_waiver_scan,
    single_week_win_probability,
    submittable,
    suggest_pickups,
)
from fantasy_bot.sim.season import SeasonState

WEEK = 7
ALLEN = "30977"

# (id, name, slot, position, projection, bye_week). A legal lineup under
# weekly.SLOTS -- QB, RB, RB, WR, WR, TE, W/R/T, K, DEF -- plus a bench with no
# QB, which is the real roster's shape after Goff was dropped.
ROSTER = [
    (ALLEN, "Josh Allen", "QB", "QB", 22.0, 7),
    ("rb1", "RB One", "RB", "RB", 15.0, 9),
    ("rb2", "RB Two", "RB", "RB", 12.0, 10),
    ("wr1", "WR One", "WR", "WR", 14.0, 11),
    ("wr2", "WR Two", "WR", "WR", 12.0, 13),
    ("te1", "TE One", "TE", "TE", 9.0, 8),
    ("flex", "Flex RB", "W/R/T", "RB", 10.0, 14),
    ("k1", "Kicker", "K", "K", 8.0, 9),
    ("def1", "Defense", "DEF", "DEF", 7.0, 10),
    ("bn_wr", "Bench WR", "BN", "WR", 5.0, 5),
    ("bn_rb", "Bench RB", "BN", "RB", 6.0, 6),
]
STATE = SeasonState(
    wins=3, losses=2, weeks_remaining=_weeks_remaining(WEEK),
    playoff_teams=8, league_teams=10,
)
MEAN = 103.0
QUEUE = WaiverPosition(priority=4, teams=10)


def team(rows=ROSTER, *, week=WEEK, zero_on_bye=True) -> TeamSnapshot:
    """The snapshot as the scan sees it in `week`. Yahoo projects a bye at
    zero; `zero_on_bye=False` models it NOT doing so, to prove the bye column
    alone is enough."""
    return TeamSnapshot(
        team_id="9", team_name="Mine", league_name="L",
        players=[ParsedPlayer(pid, name, slot, "SF", pos) for pid, name, slot, pos, _, _ in rows],
        projections={
            pid: (0.0 if zero_on_bye and bye == week else proj)
            for pid, _, _, _, proj, bye in rows
        },
        matchup=ParsedMatchup(published_totals=()),
        report=VerificationReport(),
        week=week,
        points={pid: PlayerPoints(bye_week=bye) for pid, _, _, _, _, bye in rows},
    )


def wire_player(pid, name, pos, proj, *, waiver=True, injury=""):
    return AvailablePlayer(
        yahoo_id=pid, name=name, position=pos, team="KC", projection=proj,
        percent_rostered=20, injury=injury,
        waiver_until="Oct 14" if waiver else None,
    )


# Two healthy WRs at or above Bench WR's 5.0, so he is replaceable twice over.
WR_DEPTH = [
    wire_player("w1", "Wire WR A", "WR", 6.0),
    wire_player("w2", "Wire WR B", "WR", 5.5),
]


def scan(snapshot, wire, *, week=WEEK, protected=frozenset()):
    return suggest_pickups(
        snapshot=snapshot, available=wire, state=STATE, league_mean=MEAN,
        position=QUEUE, posture=posture_for(week), week=week, protected=protected,
    )


class TestLineupHoles:
    def test_a_full_lineup_has_none(self):
        assert lineup_holes(team(week=4), 4).slots == ()

    def test_a_bye_with_no_bench_cover_is_a_hole(self):
        holes = lineup_holes(team(), WEEK)
        assert holes.slots == ("QB",)
        # Measured against the best lineup the roster CAN field, the hole at zero.
        assert holes.total == pytest.approx(15 + 12 + 14 + 12 + 9 + 10 + 8 + 7)

    def test_the_bye_column_alone_is_enough(self):
        """If Yahoo ever projects a bye above zero, the parsed bye still counts."""
        assert lineup_holes(team(zero_on_bye=False), WEEK).slots == ("QB",)

    def test_a_zero_projection_alone_is_not_a_hole_and_not_a_cut(self):
        """A bye cell that did not parse, with a zero projection the only sign.
        Two directions, both conservative: no hole is invented (buying a player
        with an irreversible drop on the strength of one unreadable cell), and
        the unreadable starter is still never priced at zero or cut -- the
        Allen case does not reopen."""
        snap = team()
        blind = replace(snap, points={pid: PlayerPoints() for pid in snap.points})
        assert lineup_holes(blind, WEEK).slots == ()
        out = scan(blind, [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        assert all(s.drop_id != ALLEN for s in out)
        assert not [s for s in out if s.player.position == "QB"]

    def test_an_unreadable_bench_player_does_not_invent_a_hole(self):
        """A backup QB whose projection cell failed to parse still covers QB:
        the bot does not buy a QB, and cut someone, for a covered slot."""
        backup = (*ROSTER, ("bn_qb", "Backup QB", "BN", "QB", 14.0, 12))
        snap = team(backup)
        projections = {k: v for k, v in snap.projections.items() if k != "bn_qb"}
        assert lineup_holes(replace(snap, projections=projections), WEEK).slots == ()

    def test_bench_cover_is_not_a_hole(self):
        backup = (*ROSTER, ("bn_qb", "Backup QB", "BN", "QB", 14.0, 12))
        assert lineup_holes(team(backup), WEEK).slots == ()

    def test_an_out_starter_with_bench_cover_is_not_a_hole(self):
        snap = team(week=4)
        players = [
            replace(p, injury="O") if p.yahoo_id == "rb1" else p for p in snap.players
        ]
        # Bench RB covers the slot.
        assert lineup_holes(replace(snap, players=players), 4).slots == ()

    def test_a_player_in_an_ir_slot_fills_nothing(self):
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "IR", "QB", 22.0, 12)
                for r in ROSTER]
        assert lineup_holes(team(rows, week=4), 4).slots == ("QB",)


class TestAByeIsNotAPermanentHole:
    """Defect 1. The bye starter is never measured at zero for a held pickup,
    and never named as the cut."""

    @pytest.mark.parametrize("zero_on_bye", [True, False])
    def test_the_bye_starter_is_never_the_drop(self, zero_on_bye):
        out = scan(
            team(zero_on_bye=zero_on_bye),
            [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH],
        )
        assert out, "the empty QB slot must produce something"
        assert all(s.drop_id != ALLEN for s in out)
        # Nothing priced as held against a zero: every QB move is this week only.
        assert all(s.retained_points is None for s in out if s.player.position == "QB")

    def test_without_the_fix_the_held_branch_would_have_priced_it(self):
        """The shape of the bug, pinned so a revert shows up here: no QB move is
        valued in title odds, where a season-long +17 would have landed."""
        out = scan(team(), [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        qb = [s for s in out if s.player.position == "QB"]
        assert [s.fills_hole for s in qb] == ["QB"]

    def test_a_flex_eligible_bye_is_measured_against_a_starter_who_plays(self):
        """A starting RB on bye with bench cover: a held RB pickup is measured
        against the weakest RB-eligible starter who PLAYS, not the bye zero."""
        rows = [r if r[0] != "rb1" else ("rb1", "RB One", "RB", "RB", 15.0, WEEK)
                for r in ROSTER]
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in rows]
        out = scan(team(rows), [wire_player("r9", "Wire RB", "RB", 13.0), *WR_DEPTH])
        held = [s for s in out if not s.fills_hole]
        assert all(s.replaces_id != "rb1" for s in held)
        # Weakest RB-eligible starter who plays is Flex RB at 10.0.
        assert all(s.replaces_id == "flex" for s in held)


class TestTheHoleIsFilled:
    """Defect 2."""

    def test_a_qb_is_offered_for_this_week_in_win_probability(self):
        # Bench RB out-projects the flex starter, so the best lineup the roster
        # can field is NOT what Yahoo's slots hold -- and the baseline must be
        # the former, or the fill is priced against a lineup nobody would set.
        rows = [r if r[0] != "bn_rb" else ("bn_rb", "Bench RB", "BN", "RB", 11.0, 6)
                for r in ROSTER]
        snap = team(rows)
        assert lineup_holes(snap, WEEK).total != pytest.approx(snap.projected_total)
        out = scan(snap, [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        fill = out[0]
        assert fill.fills_hole == "QB"
        assert fill.player.name == "Wire QB"
        assert fill.retained_points is None
        assert fill.upgrade_points == pytest.approx(17.0)
        # Exactly this week's win probability with and without him, against the
        # best lineup the roster can field with the hole at zero. The opponent
        # total is unreadable in this fixture, so the league mean stands in.
        base = lineup_holes(snap, WEEK).total
        assert fill.odds_gain == pytest.approx(
            single_week_win_probability(base + 17.0, MEAN)
            - single_week_win_probability(base, MEAN)
        )

    def test_it_is_proposable_when_the_bench_has_a_replaceable_cut(self):
        out = scan(team(), [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        move = submittable(out, protected=frozenset())
        assert move is not None and move.fills_hole == "QB"
        assert move.drop_id == "bn_wr"

    def test_without_a_replaceable_cut_it_is_advice_only(self):
        """No wire depth: the fill is still shown, but never queued."""
        out = scan(team(), [wire_player("q1", "Wire QB", "QB", 17.0)])
        assert out[0].fills_hole == "QB"
        assert not out[0].drop_replaceable
        assert submittable(out, protected=frozenset()) is None

    def test_the_best_qb_is_chosen_and_an_injured_one_discounted(self):
        out = scan(
            team(),
            [
                wire_player("q1", "Hurt QB", "QB", 20.0, injury="O"),
                wire_player("q2", "Healthy QB", "QB", 15.0),
                *WR_DEPTH,
            ],
        )
        assert out[0].player.name == "Healthy QB"

    def test_a_free_agent_fill_and_a_claim_fill_are_both_possible(self):
        out = scan(team(), [wire_player("q1", "FA QB", "QB", 16.0, waiver=False), *WR_DEPTH])
        assert out[0].fills_hole == "QB" and not out[0].is_claim

    def test_no_hole_no_fill(self):
        backup = (*ROSTER, ("bn_qb", "Backup QB", "BN", "QB", 14.0, 12))
        out = scan(team(backup), [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        assert all(not s.fills_hole for s in out)

    def test_not_in_the_playoff_weeks(self):
        """Weeks 15-17 already price every candidate as one week against this
        week's effective starters; a hole there is just a large upgrade."""
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 16)
                for r in ROSTER]
        wire = [
            wire_player("q1", "Wire QB", "QB", 17.0),
            wire_player("q2", "Second QB", "QB", 15.0),
        ]
        out = scan(team(rows, week=16), wire, week=16)
        assert out, "the playoff branch itself still offers the QB"
        assert all(not s.fills_hole for s in out)

    def test_a_streaming_hole_may_cut_the_absent_defense(self):
        """DEF on bye: cutting last week's defense for this week's is the design
        (`retained_upgrade`), so the absent starter IS the cut there."""
        rows = [r if r[0] != "def1" else ("def1", "Defense", "DEF", "DEF", 7.0, WEEK)
                for r in ROSTER]
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in rows]
        out = scan(team(rows), [wire_player("d9", "Wire DEF", "DEF", 8.0)])
        fill = [s for s in out if s.fills_hole == "DEF"]
        assert fill and fill[0].drop_id == "def1" and fill[0].drop_replaceable

    # RB One is on bye with no RB on the bench, so the RB slot is empty. Stopgap
    # (7.5) is below RB Two (8.0), so he is NOT a held upgrade and can only
    # ever appear as a fill -- which is what makes the fill path reachable.
    KEEPER_ROWS = [
        ("rb1", "RB One", "RB", "RB", 15.0, WEEK),
        ("rb2", "RB Two", "RB", "RB", 8.0, 10),
        ("flex", "Flex WR", "W/R/T", "WR", 10.0, 14),
        *[r for r in ROSTER if r[0] not in {"rb1", "rb2", "flex", "bn_rb", ALLEN}],
        (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12),
    ]
    KEEPER = wire_player("r9", "Keeper RB", "RB", 16.0, waiver=False)
    STOPGAP = wire_player("r8", "Stopgap RB", "RB", 7.5, waiver=False)

    def test_a_keeper_who_fills_the_hole_is_priced_as_a_keeper(self):
        """A proposable season-long upgrade who can fill the empty slot fills
        it: no lesser one-week fill is offered for the same slot."""
        snap = team(self.KEEPER_ROWS)
        assert lineup_holes(snap, WEEK).slots == ("RB",)
        out = scan(snap, [self.KEEPER, self.STOPGAP, *WR_DEPTH])
        assert [s.player.name for s in out] == ["Keeper RB"]
        assert out[0].retained_points is not None, "priced as held, not one week"

    def test_an_unproposable_keeper_leaves_the_hole_open_and_is_not_repriced(self):
        """With no replaceable cut the keeper is advice only, so the slot is
        still open -- and the fill for it is someone ELSE, not the keeper
        priced a second time as a one-week player. RB Two, the starter the
        keeper displaces, is protected, which leaves no replaceable cut."""
        snap = team(self.KEEPER_ROWS)
        out = scan(snap, [self.KEEPER, self.STOPGAP], protected=frozenset({"rb2"}))
        assert not out[0].drop_replaceable
        names = [s.player.name for s in out]
        assert names.count("Keeper RB") == 1
        assert [s.player.name for s in out if s.fills_hole == "RB"] == ["Stopgap RB"]

    def test_a_move_that_covers_a_hole_ranks_ahead_of_a_fill(self):
        """Two holes, QB and RB: the proposable keeper covers RB, a fill covers
        QB, and the keeper -- which also adds from here on -- goes first."""
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, WEEK)
                for r in self.KEEPER_ROWS]
        snap = team(rows)
        assert set(lineup_holes(snap, WEEK).slots) == {"QB", "RB"}
        out = scan(snap, [self.KEEPER, wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        assert [(s.player.name, s.fills_hole) for s in out][:2] == [
            ("Keeper RB", ""), ("Wire QB", "QB"),
        ]

    def test_the_message_states_the_weekly_currency(self):
        from fantasy_bot.jobs.waivers import _message

        out = scan(team(), [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        _, body, _ = _message(
            out, WEEK, QUEUE, LeagueSettings(
                waiver_type=WaiverType.REVERSE_STANDINGS, league_teams=10,
                playoff_teams=8, max_teams=10, playoff_weeks=(15, 16, 17),
            ),
            3, posture_for(WEEK),
            record=TeamRecord(wins=3, losses=2, ties=0, place=4), league_mean=MEAN,
            my_projection=None, ir_used=0, ir_total=1, stashes=[], findings=[],
        )
        assert "empty QB slot this week" in body
        assert f"of {WEEK_ODDS_UNIT}, for this week only" in body


class _Recorder:
    def __init__(self, *args, **kwargs) -> None:
        self.messages: list[tuple[str, str, str]] = []

    def verify(self):
        from fantasy_bot.notify.telegram import SendResult

        return SendResult(True, "stubbed")

    def send(self, title, body, level=None):
        from fantasy_bot.notify.telegram import SendResult

        self.messages.append((title, body, str(level)))
        return SendResult(True, "stubbed")


class TestTheJobQueuesTheFill:
    """`run_waiver_scan` end to end with only the Yahoo reads stubbed: the fill
    reaches the queue, names the right two players, and says what it is."""

    def test_a_bye_week_fill_becomes_a_row(self, monkeypatch, tmp_path):
        import fantasy_bot.jobs.waivers as job

        sent = _Recorder()
        settings = Settings(
            _env_file=None, data_dir=str(tmp_path),
            database_url=f"sqlite:///{tmp_path / 'scan.db'}",
            bot_enabled=True, bot_dry_run=True,
            telegram_bot_token="stub", telegram_chat_id="stub",
            veto_token_secret="secret", yahoo_league_id="424242",
            yahoo_team_id="9", yahoo_team_name="Mine",
        )
        SQLModel.metadata.create_all(get_engine(settings))
        league_week = ParsedLeagueWeek(
            teams=tuple(
                LeagueTeam(name=n, wins=3, losses=2, ties=0, projected=MEAN)
                for n in ("Mine", "Them", "Third", "Fourth")
            ),
            num_teams=10,
        )
        monkeypatch.setattr(job, "TelegramNotifier", lambda s: sent)
        monkeypatch.setattr(
            job, "SessionStore", lambda p: SimpleNamespace(load=lambda: object())
        )
        monkeypatch.setattr(job, "check_session", lambda session, league_id: (True, "ok"))
        monkeypatch.setattr(job, "fetch_team", lambda **kw: team())
        monkeypatch.setattr(job, "fetch_league_week", lambda **kw: league_week)
        monkeypatch.setattr(
            job, "fetch_league_settings",
            lambda **kw: LeagueSettings(
                waiver_type=WaiverType.REVERSE_STANDINGS, league_teams=10,
                playoff_teams=8, max_teams=10, playoff_weeks=(15, 16, 17),
            ),
        )
        monkeypatch.setattr(
            job, "fetch_team_standing",
            lambda **kw: TeamStanding(
                record=TeamRecord(wins=3, losses=2, ties=0, place=4),
                waiver_priority=4, ir_used=0, ir_total=1,
            ),
        )
        monkeypatch.setattr(
            job, "fetch_available",
            lambda **kw: [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH],
        )

        assert run_waiver_scan(settings, week=WEEK)["status"] == "ok"

        with Session(get_engine(settings)) as s:
            rows = list(s.exec(select(ProposedAction)).all())
        assert len(rows) == 1
        row = rows[0]
        assert (row.payload["add_id"], row.payload["drop_id"]) == ("q1", "bn_wr")
        assert row.payload["drop_id"] != ALLEN
        assert row.payload[VALUATION_KEY]["fills_hole"] == "QB"
        assert row.payload[VALUATION_KEY]["retained_points"] is None


class TestAOneWeekPickupNeverCutsWhoItCoversFor:
    """In Weeks 15-17 every pickup is priced one week, and `choose_drop` treated
    the displaced starter as a priced loss. For a player who is merely Out this
    week, his return was priced at nothing: a Week 15 fill cut the star and the
    semifinal was played without him."""

    def _out(self, week):
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in ROSTER]
        snap = team(rows, week=week)
        players = [replace(p, injury="O") if p.yahoo_id == "rb1" else p for p in snap.players]
        return replace(snap, players=players)

    def test_an_out_starter_is_not_cut_for_a_playoff_fill(self):
        out = scan(self._out(15), [wire_player("r9", "Wire RB", "RB", 12.0), *WR_DEPTH],
                   week=15)
        rb = [s for s in out if s.player.name == "Wire RB"]
        assert rb and rb[0].replaces_id != "rb1"
        assert rb[0].drop_id != "rb1"

    def test_the_stopgap_starting_for_him_is_the_one_replaced(self):
        """With RB One Out, Bench RB (6.0) starts. A 12.0 replaces him, and his
        loss IS the priced upgrade, so the move is proposable without any wire
        depth and RB One is still never touched."""
        out = scan(self._out(15), [wire_player("r9", "Wire RB", "RB", 12.0)], week=15)
        rb = [s for s in out if s.player.name == "Wire RB"]
        assert rb and rb[0].replaces_id == "bn_rb"
        assert rb[0].drop_id == "bn_rb" and rb[0].drop_replaceable

    def test_a_healthy_weak_starter_is_still_the_cut(self):
        """Unchanged when the displaced starter plays: his loss IS the priced
        one-week upgrade."""
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in ROSTER]
        out = scan(team(rows, week=15), [wire_player("r9", "Wire RB", "RB", 16.0)], week=15)
        rb = [s for s in out if s.player.name == "Wire RB"]
        assert rb and rb[0].drop_id == rb[0].replaces_id and rb[0].drop_replaceable


class TestEveryMoveIsJudgedByTheRosterItLeaves:
    """Scrutiny findings on this change, each reproduced before it was fixed."""

    def test_a_keeper_who_cuts_the_hole_position_does_not_cover_it(self):
        """HIGH. No WR depth, so the keeper's cut is RB Two -- 'the starter this
        pickup displaces'. One RB in, one RB out: the RB slot stays empty. It
        used to count as covering, which also suppressed the fill."""
        from fantasy_bot.jobs.waivers import _after_move

        rows = TestTheHoleIsFilled.KEEPER_ROWS
        snap = team(rows)
        out = scan(
            snap, [TestTheHoleIsFilled.KEEPER, TestTheHoleIsFilled.STOPGAP]
        )
        keeper = next(s for s in out if s.player.name == "Keeper RB")
        assert keeper.drop_id == "rb2"
        after = lineup_holes(_after_move(snap, keeper.player, keeper.drop_id), WEEK)
        assert after.slots == ("RB",), "the premise: this move leaves the hole open"
        # So the keeper is not ranked as covering it, and the fill is still
        # offered, first. With no WR depth the fill's cut is not replaceable, so
        # it is advice; the keeper stays what he is, the move actually submitted.
        assert [(s.player.name, s.fills_hole) for s in out] == [
            ("Stopgap RB", "RB"), ("Keeper RB", ""),
        ]
        assert not out[0].drop_replaceable
        assert submittable(out, protected=frozenset()).player.name == "Keeper RB"

    def test_a_fill_that_opens_a_hole_to_close_one_is_refused(self):
        """MEDIUM. Bench RB starts at flex this week (RB One is Out); a QB fill
        that cuts him closes QB and opens W/R/T. Not a fill."""
        snap = team([r for r in ROSTER if r[0] != "bn_wr"])
        players = [replace(p, injury="O") if p.yahoo_id == "rb1" else p for p in snap.players]
        snap = replace(snap, players=players)
        assert lineup_holes(snap, WEEK).slots == ("QB",)
        wire = [
            wire_player("q1", "Wire QB", "QB", 17.0),
            wire_player("r1", "Wire RB A", "RB", 7.0),
            wire_player("r2", "Wire RB B", "RB", 6.5),
        ]
        out = scan(snap, wire)
        assert all(s.drop_id != "bn_rb" for s in out if s.fills_hole)

    def test_a_fill_is_priced_net_of_what_its_cut_was_scoring(self):
        from fantasy_bot.jobs.waivers import _after_move

        out = scan(team(), [wire_player("q1", "Wire QB", "QB", 17.0), *WR_DEPTH])
        fill = out[0]
        after = lineup_holes(_after_move(team(), fill.player, fill.drop_id), WEEK)
        assert fill.upgrade_points == pytest.approx(
            after.total - lineup_holes(team(), WEEK).total
        )

    def test_the_next_candidate_is_tried_when_the_best_fails_its_bar(self):
        """MEDIUM. The highest-projected QB is a claim too small for the claim
        bar; a smaller free agent clears the free-agent floor. The slot used to
        end with the first candidate."""
        out = scan(
            team(),
            [
                wire_player("q1", "Small Claim QB", "QB", 1.5, waiver=True),
                wire_player("q2", "Smaller Free QB", "QB", 1.2, waiver=False),
                *WR_DEPTH,
            ],
        )
        assert [s.player.name for s in out if s.fills_hole == "QB"] == ["Smaller Free QB"]

    def test_a_free_agent_beats_a_slightly_better_claim(self):
        """Part of HIGH 2. A claim spends the waiver position; for half a point
        it should not. Chosen by surplus over each candidate's own bar."""
        out = scan(
            team(),
            [
                wire_player("q1", "Claim QB", "QB", 17.0, waiver=True),
                wire_player("q2", "Free QB", "QB", 16.5, waiver=False),
                *WR_DEPTH,
            ],
        )
        assert [s.player.name for s in out if s.fills_hole == "QB"] == ["Free QB"]


class TestTheFillIsChosenAndPricedHonestly:
    def test_a_cut_who_starts_this_week_is_not_the_cut(self):
        """RB One is Out, so Bench RB (6.0) starts in the lineup that will be set.
        Yahoo's page still has him on the bench, and RB depth on the wire used to
        make him the cut. The bench player who will not start goes instead."""
        snap = team()
        snap = replace(
            snap,
            players=[replace(p, injury="O") if p.yahoo_id == "rb1" else p
                     for p in snap.players],
        )
        wire = [
            wire_player("q1", "Wire QB", "QB", 17.0),
            wire_player("r1", "Wire RB A", "RB", 7.0),
            wire_player("r2", "Wire RB B", "RB", 6.5),
            *WR_DEPTH,
        ]
        fill = next(s for s in scan(snap, wire) if s.fills_hole == "QB")
        assert fill.drop_id == "bn_wr" and fill.drop_replaceable
        assert fill.upgrade_points == pytest.approx(17.0)

    def test_with_no_proposable_cut_the_alert_never_names_the_player_on_bye(self):
        """Allen is on bye and projects 0.0, the cheapest number on the roster.
        When nobody is replaceable the alert names a cut anyway, as advice."""
        wire = [wire_player("q1", "Wire QB", "QB", 17.0)]
        fill = next(s for s in scan(team(), wire) if s.fills_hole == "QB")
        assert fill.drop_id != ALLEN
        assert not fill.drop_replaceable

    def test_a_proposable_fill_beats_a_better_one_that_is_only_advice(self):
        """TE One is on bye and the bench TE is Out, so the TE slot is empty.
        The only replaceable cut is that Out bench TE, and only when the wire
        still holds two healthy TEs at 6.0 or better WITHOUT the one being
        added -- true when adding the 5.9, false when adding either 10.0 or
        7.0. The 5.9 is the fill that can actually be made."""
        rows = [
            r if r[0] != "te1" else ("te1", "TE One", "TE", "TE", 9.0, WEEK) for r in ROSTER
        ]
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in rows]
        rows.append(("bn_te", "Bench TE", "BN", "TE", 6.0, 12))
        snap = team(rows)
        snap = replace(
            snap,
            players=[replace(p, injury="O") if p.yahoo_id == "bn_te" else p
                     for p in snap.players],
        )
        assert lineup_holes(snap, WEEK).slots == ("TE",)
        wire = [
            wire_player("t1", "Big TE", "TE", 10.0, waiver=False),
            wire_player("t2", "Mid TE", "TE", 7.0, waiver=False),
            wire_player("t3", "Small TE", "TE", 5.9, waiver=False),
        ]
        fill = next(s for s in scan(snap, wire) if s.fills_hole == "TE")
        assert (fill.player.name, fill.drop_id, fill.drop_replaceable) == (
            "Small TE", "bn_te", True,
        )


class TestThePlayoffGainUsesTheSameOpponentAsItsBar:
    def test_an_unreadable_opponent_is_the_league_not_ourselves(self):
        """No published totals, so `opponent_projection` falls back to our own
        total. The floor already substituted the league mean; the candidate's
        gain did not, and was measured against ourselves."""
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12)
                for r in ROSTER]
        snap = team(rows, week=16)
        out = scan(snap, [wire_player("r9", "Wire RB", "RB", 16.0)], week=16)
        rb = next(s for s in out if s.player.name == "Wire RB")
        mine = snap.projected_total
        assert abs(mine - MEAN) > 5, "the premise: ourselves and the league differ"
        assert rb.odds_gain == pytest.approx(
            single_week_win_probability(mine + rb.upgrade_points, MEAN)
            - single_week_win_probability(mine, MEAN)
        )


class TestTheWednesdayPassFillsWithFreeAgentsOnly:
    """`free_agents_only`, applied where candidates are chosen. `_hole_fills`
    keeps only the best candidate per slot, so filtering claims off the RESULT
    would lose the free agent standing behind a better claim."""

    def wire(self):
        return [
            wire_player("q1", "Claim QB", "QB", 17.0, waiver=True),
            wire_player("q2", "Free QB", "QB", 12.0, waiver=False),
            *WR_DEPTH,
        ]

    def test_on_tuesday_the_claim_is_the_fill(self):
        """The premise: with claims allowed, the better claim wins the slot and
        the free agent is not offered at all."""
        out = scan(team(), self.wire())
        fills = [s for s in out if s.fills_hole == "QB"]
        assert [s.player.name for s in fills] == ["Claim QB"]

    def test_on_wednesday_the_free_agent_behind_it_fills_the_hole(self):
        out = suggest_pickups(
            snapshot=team(), available=self.wire(), state=STATE, league_mean=MEAN,
            position=QUEUE, posture=posture_for(WEEK), week=WEEK,
            free_agents_only=True,
        )
        assert [s.player.name for s in out if s.fills_hole == "QB"] == ["Free QB"]
        assert not any(s.is_claim for s in out)

    def test_players_on_waivers_still_count_as_replacements_for_the_cut(self):
        """Gate 6's pool is everyone available, deliberately (this league moves
        players to waivers at kickoff). WR_DEPTH is all on waivers, and the
        bench WR must still read as replaceable on Wednesday."""
        out = suggest_pickups(
            snapshot=team(), available=self.wire(), state=STATE, league_mean=MEAN,
            position=QUEUE, posture=posture_for(WEEK), week=WEEK,
            free_agents_only=True,
        )
        move = submittable(out, protected=frozenset())
        assert move is not None and move.player.name == "Free QB"
        assert move.drop_id == "bn_wr" and move.drop_replaceable


class TestTheMoveIsPricedAgainstTheLineupThatWillBeSet:
    """2026-10-28. Yahoo's page still had Week 7's slots: Rodgers at QB for Allen's
    bye, Allen on the bench. Brissett priced as +3.73 over Rodgers, held for the
    season, and the bot tried to cut a receiver for a QB who would never start."""

    RODGERS = ("qb2", "Aaron Rodgers", "QB", "QB", 15.62, 5)
    ALLEN_BENCHED = (ALLEN, "Josh Allen", "BN", "QB", 24.5, 7)

    def rows(self):
        return [
            self.RODGERS,
            self.ALLEN_BENCHED,
            *[r for r in ROSTER if r[0] not in {ALLEN, "bn_rb"}],
        ]

    def test_a_backup_is_not_a_season_long_upgrade_over_a_stale_slot(self):
        wire = [wire_player("bris", "Jacoby Brissett", "QB", 19.35), *WR_DEPTH]
        assert scan(team(self.rows(), week=8), wire, week=8) == []

    def test_the_real_upgrade_behind_it_is_still_found(self):
        wire = [
            wire_player("bris", "Jacoby Brissett", "QB", 19.35),
            wire_player("wil", "Michael Wilson", "WR", 14.0),
            *WR_DEPTH,
        ]
        out = scan(team(self.rows(), week=8), wire, week=8)
        assert [s.player.name for s in out] == ["Michael Wilson"]

    def test_the_player_who_will_start_this_week_is_not_cut_as_bench(self):
        """RB One is on bye and nobody else can take his slot, so Bench RB (5.0)
        will start. The page still shows him as its cheapest bench player."""
        rows = [
            ("rb1", "RB One", "RB", "RB", 15.0, WEEK) if r[0] == "rb1"
            else ("flex", "Flex WR", "W/R/T", "WR", 10.0, 14) if r[0] == "flex"
            else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) if r[0] == ALLEN
            else ("bn_rb", "Bench RB", "BN", "RB", 5.0, 6) if r[0] == "bn_rb"
            else ("bn_wr", "Bench WR", "BN", "WR", 7.0, 5) if r[0] == "bn_wr"
            else r
            for r in ROSTER
        ]
        wire = [
            wire_player("up", "Wire Star", "WR", 18.0),
            wire_player("r1", "Wire RB A", "RB", 7.0),
            wire_player("r2", "Wire RB B", "RB", 6.5),
            wire_player("w1", "Wire WR A", "WR", 8.0),
            wire_player("w2", "Wire WR B", "WR", 7.5),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id == "bn_wr" and star.drop_replaceable

    def test_the_stopgap_is_not_the_baseline_for_a_held_pickup(self):
        """Flex RB is on bye and Bench WR (5.0) covers him this week. A 7.0 WR
        beats the stopgap by 2.0 but is no upgrade once Flex RB is back."""
        rows = [
            r if r[0] != "flex" else ("flex", "Flex RB", "W/R/T", "RB", 10.0, WEEK)
            for r in ROSTER
        ]
        rows = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in rows]
        rows = [r for r in rows if r[0] != "bn_rb"]
        out = scan(team(rows), [wire_player("w", "Wire WR", "WR", 7.0), *WR_DEPTH])
        assert [s for s in out if not s.fills_hole] == []


class TestAnIdleBackupIsTheFirstCut:
    """2026-10-27: a one-week kicker cost a receiver, while Rodgers sat behind Allen
    because quarterbacks project highest. Rodgers was cut two days later anyway."""

    ROWS = [
        ("qb2", "Aaron Rodgers", "BN", "QB", 15.62, 5),
        *[r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 24.5, 12) for r in ROSTER],
    ]
    QBS = [wire_player("q1", "Wire QB A", "QB", 13.0), wire_player("q2", "Wire QB B", "QB", 12.0)]

    def without_bench_rb(self):
        return [r for r in self.ROWS if r[0] != "bn_rb"]

    def test_he_goes_before_a_cheaper_receiver(self):
        wire = [wire_player("up", "Wire Star", "WR", 18.0), *WR_DEPTH, *self.QBS]
        star = next(
            s for s in scan(team(self.without_bench_rb()), wire) if s.player.name == "Wire Star"
        )
        assert star.drop_id == "qb2" and star.drop_replaceable

    def test_he_is_not_idle_if_the_starter_is_hurt(self):
        """Allen listed Questionable makes the backup insurance worth keeping."""
        snap = team(self.without_bench_rb())
        snap = replace(
            snap,
            players=[replace(p, injury="Q") if p.yahoo_id == ALLEN else p for p in snap.players],
        )
        wire = [wire_player("up", "Wire Star", "WR", 18.0), *WR_DEPTH, *self.QBS]
        star = next(s for s in scan(snap, wire) if s.player.name == "Wire Star")
        assert star.drop_id != "qb2"

    def test_a_thin_wire_keeps_him(self):
        wire = [wire_player("up", "Wire Star", "WR", 18.0), *WR_DEPTH]
        star = next(
            s for s in scan(team(self.without_bench_rb()), wire) if s.player.name == "Wire Star"
        )
        assert star.drop_id != "qb2"

    def test_a_kicker_hole_cuts_him_rather_than_the_kicker_on_bye(self):
        rows = [
            r if r[0] != "k1" else ("k1", "Kicker", "K", "K", 8.0, WEEK)
            for r in self.without_bench_rb()
        ]
        wire = [
            wire_player("k9", "Wire K", "K", 8.5),
            wire_player("k8", "Wire K B", "K", 8.0),
            *WR_DEPTH,
            *self.QBS,
        ]
        fill = next(s for s in scan(team(rows), wire) if s.fills_hole == "K")
        assert fill.drop_id == "qb2"


class TestFreshEyesFindings:
    """Each reproduced by the review before merge, 2026-11-01."""

    FA = staticmethod(lambda *a, **k: wire_player(*a, waiver=False, **k))

    def test_a_star_benched_by_half_a_point_is_not_a_backup(self):
        rows = [
            ("qb2", "Aaron Rodgers", "BN", "QB", 19.5, 5),
            *[
                r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 19.0, 12)
                for r in ROSTER if r[0] != "bn_rb"
            ],
        ]
        wire = [
            self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH,
            self.FA("q1", "Wire QB A", "QB", 9.0), self.FA("q2", "Wire QB B", "QB", 3.0),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id != ALLEN

    def test_a_star_benched_by_half_a_point_is_not_cut_for_a_good_wire_either(self):
        """The wire comparison alone would pass here. Being clearly behind the
        starter is its own requirement."""
        rows = [
            ("qb2", "Aaron Rodgers", "BN", "QB", 19.5, 5),
            *[
                r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 19.0, 12)
                for r in ROSTER if r[0] != "bn_rb"
            ],
        ]
        wire = [
            self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH,
            self.FA("q1", "Wire QB A", "QB", 18.0), self.FA("q2", "Wire QB B", "QB", 17.0),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id != ALLEN

    def test_a_held_cut_cannot_empty_a_slot_he_is_covering_this_week(self):
        """RB One is on bye, so in an ordinary week Flex RB is who a WR displaces.
        This week he is the only RB left to start beside RB Two."""
        rows = [
            ("rb1", "RB One", "RB", "RB", 15.0, WEEK) if r[0] == "rb1"
            else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) if r[0] == ALLEN
            else r
            for r in ROSTER if r[0] != "bn_rb"
        ]
        wire = [self.FA("cand", "Wire WR", "WR", 13.0), *WR_DEPTH]
        move = next(s for s in scan(team(rows), wire) if s.player.name == "Wire WR")
        assert move.replaces_id == "flex"
        assert not (move.drop_id == "flex" and move.drop_replaceable)

    def test_a_backup_far_above_an_empty_wire_is_kept(self):
        rows = [
            ("qb2", "Aaron Rodgers", "BN", "QB", 15.0, 5),
            *[
                r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 24.0, 12)
                for r in ROSTER if r[0] != "bn_rb"
            ],
        ]
        wire = [
            self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH,
            self.FA("q1", "Wire QB A", "QB", 5.0), self.FA("q2", "Wire QB B", "QB", 3.0),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id != "qb2"

    def test_no_move_may_cut_the_only_player_who_can_start_there(self):
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        rows = [r for r in base if r[0] not in ("bn_wr", "bn_rb", "flex")] + [
            ("flex", "Flex RB", "W/R/T", "RB", 8.0, 14),
            ("zte", "Backup TE", "BN", "TE", 3.0, WEEK),
        ]
        wire = [self.FA("cand", "Wire WR", "WR", 12.0), *WR_DEPTH]
        snap = team(rows)
        for move in scan(snap, wire):
            if move.drop_replaceable:
                after = lineup_holes(_after_move(snap, move.player, move.drop_id), WEEK)
                assert after.slots == ()

    def test_a_keeper_sleeper_doubts_does_not_block_the_fill_behind_him(self):
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        rows = [r for r in base if r[0] not in ("te1", "flex")] + [
            ("te1", "TE One", "TE", "TE", 9.0, WEEK),
            ("flex", "Flex RB", "W/R/T", "RB", 6.5, 14),
        ]
        wire = [
            self.FA("fid", "Thomas Fidone", "TE", 10.4),
            self.FA("t2", "Plain TE", "TE", 7.0),
            self.FA("t3", "Plain TE2", "TE", 6.5),
            *WR_DEPTH,
        ]
        out = suggest_pickups(
            snapshot=team(rows), available=wire, state=STATE, league_mean=MEAN,
            position=QUEUE, posture=posture_for(WEEK), week=WEEK,
            opinions={"fid": None, "t2": 6.8, "t3": 6.0},
        )
        chosen = submittable(out, protected=frozenset())
        assert chosen is not None and chosen.player.name == "Plain TE"

    def test_the_opponent_is_read_off_the_page_not_the_plan(self):
        rows = [
            (ALLEN, "Josh Allen", "BN", "QB", 22.0, 12),
            ("qb2", "Rodgers", "QB", "QB", 15.0, 5),
            *[r for r in ROSTER if r[0] != ALLEN],
        ]
        page = team(rows)
        page = replace(
            page,
            matchup=ParsedMatchup(published_totals=(page.published_total, 120.0)),
        )
        hurt = replace(
            page,
            players=[replace(p, injury="O") if p.yahoo_id == "te1" else p for p in page.players],
        )
        wire = [self.FA("t9", "Wire TE", "TE", 8.0)]
        move = scan(hurt, wire, week=15)[0]
        expected = single_week_win_probability(
            lineup_holes(planned_lineup(hurt, 15), 15).total + move.upgrade_points, 120.0
        ) - single_week_win_probability(lineup_holes(planned_lineup(hurt, 15), 15).total, 120.0)
        assert move.odds_gain == pytest.approx(expected, abs=0.002)

    def test_a_game_day_scan_uses_game_day_locks_throughout(self):
        """A bench TE whose status did not read counts as locked on game day, so
        the hole is real. The later solves must agree, or the run says "slot EMPTY"
        about nothing and offers no fill."""
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        rows = [r if r[0] != "te1" else ("te1", "TE One", "TE", "TE", 9.0, WEEK) for r in base] + [
            ("bte", "Bench TE", "BN", "TE", 6.0, 12)
        ]
        snap = replace(
            team(rows),
            game_statuses={r[0]: ("Sun 1:00 pm" if r[0] != "bte" else "") for r in rows},
        )
        wire = [
            replace(self.FA("t9", "Wire TE", "TE", 8.0), game_status="Sun 1:00 pm"),
            *WR_DEPTH,
        ]
        out = suggest_pickups(
            snapshot=snap, available=wire, state=STATE, league_mean=MEAN, position=QUEUE,
            posture=posture_for(WEEK), week=WEEK, game_day=True,
        )
        assert [s.player.name for s in out if s.fills_hole == "TE"] == ["Wire TE"]

    def test_a_locked_player_is_never_named_as_the_cut(self):
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        snap = replace(team(base), game_statuses={"bn_wr": "Final W 21-3", "bn_rb": "Sun 1:00 pm"})
        wire = [self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH]
        for move in scan(snap, wire):
            assert move.drop_id != "bn_wr"


class TestRoundTwoFindings:
    FA = staticmethod(lambda *a, **k: wire_player(*a, waiver=False, **k))

    def test_no_held_qb_while_a_rostered_qb_is_on_bye_whoever_the_page_starts(self):
        """Allen on bye and benched, Rodgers at QB. A lineup already set, or a star
        who sat last week, must not bring Brissett back."""
        for allen_slot, rodgers_slot in (("BN", "QB"), ("QB", "BN")):
            rows = [
                (ALLEN, "Josh Allen", allen_slot, "QB", 24.0, WEEK),
                ("qb2", "Aaron Rodgers", rodgers_slot, "QB", 15.0, 5),
                *[r for r in ROSTER if r[0] != ALLEN],
            ]
            wire = [self.FA("bris", "Jacoby Brissett", "QB", 19.0), *WR_DEPTH]
            assert scan(team(rows), wire) == []

    def test_a_star_at_a_low_week_is_not_a_backup(self):
        rows = [
            ("qb2", "Other QB", "QB", "QB", 19.5, 5),
            (ALLEN, "Josh Allen", "BN", "QB", 16.0, 12),
            *[r for r in ROSTER if r[0] not in (ALLEN, "bn_rb")],
        ]
        wire = [
            self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH,
            self.FA("q1", "Wire QB A", "QB", 11.0), self.FA("q2", "Wire QB B", "QB", 10.0),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id != ALLEN

    def test_a_second_kicker_is_a_spare_even_at_a_close_projection(self):
        rows = [
            ("k2", "Spare K", "BN", "K", 8.0, 5),
            *[
                r if r[0] != "k1" else ("k1", "Kicker", "K", "K", 9.0, 9)
                for r in ROSTER
                if r[0] != "bn_rb"
            ],
            (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12),
        ]
        rows = [r for r in rows if not (r[0] == ALLEN and r[5] == 7)]
        wire = [
            self.FA("up", "Wire Star", "WR", 18.0), *WR_DEPTH,
            self.FA("kk", "Wire K", "K", 7.0), self.FA("kl", "Wire K B", "K", 6.5),
        ]
        star = next(s for s in scan(team(rows), wire) if s.player.name == "Wire Star")
        assert star.drop_id == "k2" and star.drop_replaceable

    def test_the_only_fill_on_the_wire_may_be_a_doubted_keeper(self):
        """Empty beats nothing only if something else is there. The doubt is about
        his season; this week the slot needs a player."""
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        rows = [r for r in base if r[0] != "te1"] + [("te1", "TE One", "TE", "TE", 9.0, WEEK)]
        rows = [r for r in rows if r[0] != "flex"] + [("flex", "Flex RB", "W/R/T", "RB", 6.5, 14)]
        wire = [self.FA("fid", "Thomas Fidone", "TE", 10.4), *WR_DEPTH]
        out = suggest_pickups(
            snapshot=team(rows), available=wire, state=STATE, league_mean=MEAN,
            position=QUEUE, posture=posture_for(WEEK), week=WEEK, opinions={"fid": None},
        )
        chosen = submittable(out, protected=frozenset())
        assert chosen is not None and chosen.player.name == "Thomas Fidone"
        assert chosen.fills_hole == "TE"
        assert [s.player.name for s in out].count("Thomas Fidone") == 1

    def test_a_blank_status_bench_player_is_not_cut_on_a_game_day(self):
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        statuses = {r[0]: "Sun 1:00 pm" for r in base}
        statuses["bn_wr"] = ""
        snap = replace(team(base), game_statuses=statuses)
        wire = [
            replace(self.FA("up", "Wire Star", "WR", 18.0), game_status="Sun 1:00 pm"),
            *WR_DEPTH,
        ]
        out = suggest_pickups(
            snapshot=snap, available=wire, state=STATE, league_mean=MEAN, position=QUEUE,
            posture=posture_for(WEEK), week=WEEK, game_day=True,
        )
        assert all(m.drop_id != "bn_wr" for m in out)

    def test_a_doubted_keeper_can_still_fill_a_slot_an_injury_left_empty(self):
        """Not a bye, so he prices as held and the doubt applies to his season."""
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        snap = team(base)
        snap = replace(
            snap,
            players=[replace(p, injury="O") if p.yahoo_id == "te1" else p for p in snap.players],
        )
        wire = [self.FA("fid", "Thomas Fidone", "TE", 10.4), *WR_DEPTH]
        out = suggest_pickups(
            snapshot=snap, available=wire, state=STATE, league_mean=MEAN,
            position=QUEUE, posture=posture_for(WEEK), week=WEEK, opinions={"fid": None},
        )
        chosen = submittable(out, protected=frozenset())
        assert chosen is not None and chosen.fills_hole == "TE"
        assert chosen.player.name == "Thomas Fidone"

    def test_last_weeks_final_on_the_listing_does_not_lock_a_tuesday_fill(self):
        base = [r if r[0] != ALLEN else (ALLEN, "Josh Allen", "QB", "QB", 22.0, 12) for r in ROSTER]
        rows = [r if r[0] != "te1" else ("te1", "TE One", "TE", "TE", 9.0, WEEK) for r in base]
        snap = replace(team(rows), game_statuses={r[0]: "Sun 1:00 pm" for r in rows})
        wire = [
            replace(self.FA("t9", "Wire TE", "TE", 8.0), game_status="W 24-17 vs KC"),
            *WR_DEPTH,
        ]
        assert [s.player.name for s in scan(snap, wire) if s.fills_hole == "TE"] == ["Wire TE"]
