"""The projection consensus: a second source, blended only as far as earned.

What these pin, in the order it matters:
  * nothing changes until a weight is earned -- an absent, stale, unfitted or
    unreadable model is Yahoo alone, exactly as before;
  * an injured player, a player the routine adjusted, a zero, and anything
    non-finite are never blended, and no number moves by more than MAX_SHIFT;
  * the blend is level-neutral: a source that merely projects higher earns
    nothing and moves nothing;
  * the weight is chosen leave-one-week-out and adopted only when it beats
    Yahoo out of sample (D6), on the same population the blend touches;
  * Sleeper's data fails closed, and a name is matched only when it is unique
    among everyone Sleeper lists, one Yahoo player per line;
  * a blended snapshot still identifies the opponent's published total on
    Yahoo's scale -- the self-matchup bug this repo has already shipped once.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from fantasy_bot.ingest import sleeper
from fantasy_bot.ingest.sleeper import (
    SleeperLine,
    SleeperResult,
    parse_projections,
    parse_results,
    season_for,
)
from fantasy_bot.projections import consensus as c
from fantasy_bot.projections.consensus import (
    MAX_SHIFT,
    MAX_WEIGHT,
    MIN_ROWS,
    MODEL_TTL,
    CaptureLog,
    ConsensusModel,
    Observation,
    ProjectionArchive,
    YahooRef,
    blend,
    fit_consensus,
    load_model,
    match_lines,
    observations,
    prepare_consensus,
    save_model,
)

NOW = datetime(2026, 10, 20, 13, 30, tzinfo=UTC)


def line(sid, name, pos, team, points, injury="", game_date="") -> SleeperLine:
    return SleeperLine(sid, name, pos, team, points, injury, game_date)


def sleeper_row(pid, first, last, pos, team, stats, *, injury=None, week=6, date=None):
    return {
        "player_id": pid, "team": team, "week": week, "season": "2026", "date": date,
        "player": {"first_name": first, "last_name": last, "position": pos,
                   "injury_status": injury},
        "stats": stats,
    }


# --------------------------------------------------------------------------
# Sleeper payloads
# --------------------------------------------------------------------------


class TestSleeperPayloads:
    def test_every_skill_row_is_an_identity_but_only_some_are_projected(self):
        lines = parse_projections(
            [
                sleeper_row("4984", "Josh", "Allen", "QB", "BUF", {"pts_half_ppr": 21.8, "gp": 1},
                            date="2026-10-19"),
                # Sleeper lists hundreds of players it does not project.
                sleeper_row("1", "Ja'Marr", "Chase", "WR", "CIN", {"adp_dd_ppr": 1000.0}),
                sleeper_row("3", "Lamar", "Jackson", "QB", "BAL", {"pts_half_ppr": 20.6},
                            injury="Out"),
                # Kickers are never blended, so never even parsed.
                sleeper_row("2", "Ka'imi", "Fairbairn", "K", "HOU", {"pts_half_ppr": 8.0}),
            ]
        )
        assert set(lines) == {"4984", "1", "3"}
        assert lines["4984"].points == 21.8 and lines["4984"].game_date == "2026-10-19"
        assert lines["1"].points is None
        assert lines["3"].injury_status == "Out"

    def test_non_finite_numbers_are_no_number(self):
        lines = parse_projections(
            [
                sleeper_row("a", "A", "One", "WR", "SF", {"pts_half_ppr": "NaN"}),
                sleeper_row("b", "B", "Two", "WR", "SF", {"pts_half_ppr": float("inf")}),
            ]
        )
        assert lines["a"].points is None and lines["b"].points is None

    def test_results_separate_did_not_play_from_scored_zero(self):
        results = parse_results(
            [
                {"player_id": "a", "stats": {"gp": 1.0, "off_snp": 12}},
                {"player_id": "b", "stats": {"gms_active": 1.0}},
                {"player_id": "c", "stats": {"pts_half_ppr": 7.4, "off_snp": 30}},
            ]
        )
        # Sleeper omits zero-valued stats: he played and scored nothing.
        assert results["a"].played and results["a"].points == 0.0 and not results["a"].reported
        assert not results["b"].played
        assert results["c"].played and results["c"].points == 7.4 and results["c"].reported

    def test_season_rolls_over_in_march(self):
        assert season_for(datetime(2027, 1, 10, tzinfo=UTC)) == 2026
        assert season_for(datetime(2026, 9, 10, tzinfo=UTC)) == 2026


def serving(rows, status=200):
    """A real httpx client whose transport answers with `rows`."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=rows))
    )


class TestSleeperFailsClosed:
    @pytest.fixture(autouse=True)
    def _real_fetchers(self, monkeypatch):
        # Lift the suite's network fence; these tests stub the transport instead.
        monkeypatch.undo()

    def played(self, n, *, scored=True, prefix="p"):
        stats = {"gp": 1, "off_snp": 30}
        if scored:
            stats["pts_half_ppr"] = 9.5
        return [{"player_id": f"{prefix}{i}", "week": 6, "season": "2026",
                 "stats": dict(stats)} for i in range(n)]

    def test_a_good_box_score_is_accepted(self):
        # 7 scored and 3 who appeared with nothing to score: 70%, today's share.
        rows = self.played(7) + self.played(3, scored=False, prefix="z")
        results = sleeper.fetch_results(2026, 6, client=serving(rows))
        assert len(results) == 10
        assert sum(r.reported for r in results.values()) == 7

    def test_the_coverage_alarm_sits_just_below_a_quarter(self):
        rows = self.played(1) + self.played(3, scored=False, prefix="z")
        assert len(sleeper.fetch_results(2026, 6, client=serving(rows))) == 4  # 25%
        rows = self.played(1) + self.played(4, scored=False, prefix="z")
        with pytest.raises(sleeper.SleeperUnavailableError):
            sleeper.fetch_results(2026, 6, client=serving(rows))  # 20%

    def test_a_week_nobody_played_is_refused(self):
        with pytest.raises(sleeper.SleeperUnavailableError, match="nobody played"):
            sleeper.fetch_results(2026, 6, client=serving([]))

    def test_a_renamed_points_field_is_refused_not_graded_as_zeros(self):
        rows = [{"player_id": f"p{i}", "week": 6, "season": "2026",
                 "stats": {"gp": 1, "pts_half": 9.5}} for i in range(40)]
        with pytest.raises(sleeper.SleeperUnavailableError, match="carry points"):
            sleeper.fetch_results(2026, 6, client=serving(rows))

    def test_rows_for_another_week_are_refused(self):
        rows = [{"player_id": "p", "week": 5, "season": "2026",
                 "stats": {"gp": 1, "pts_half_ppr": 3.0}}]
        with pytest.raises(sleeper.SleeperUnavailableError, match="week 5"):
            sleeper.fetch_results(2026, 6, client=serving(rows))

    def test_a_projection_week_with_nobody_projected_is_refused(self):
        rows = [sleeper_row("1", "Ja'Marr", "Chase", "WR", "CIN", {"adp_dd_ppr": 1000.0})]
        with pytest.raises(sleeper.SleeperUnavailableError, match="none projected"):
            sleeper.fetch_projections(2026, 6, client=serving(rows))

    def test_an_error_status_is_refused(self):
        with pytest.raises(sleeper.SleeperUnavailableError, match="HTTP 503"):
            sleeper.fetch_projections(2026, 6, client=serving([], status=503))

    def test_a_slow_body_is_cut_off_at_the_deadline(self, monkeypatch):
        monkeypatch.setattr(sleeper, "FETCH_DEADLINE_SECONDS", -1.0)
        with pytest.raises(sleeper.SleeperUnavailableError, match="exceeded"):
            sleeper.fetch_results(2026, 6, client=serving(self.played(3)))


# --------------------------------------------------------------------------
# Matching and blending
# --------------------------------------------------------------------------


class TestMatching:
    LINES = {
        "s1": line("s1", "Davante Adams", "WR", "LAR", 14.0),
        "s2": line("s2", "Aaron Jones", "RB", "MIN", 9.0),
        "s3": line("s3", "Justin Jefferson", "WR", "MIN", 18.0),
        # The other Justin Jefferson, listed by Sleeper but not projected.
        "s4": line("s4", "Justin Jefferson", "WR", "CLE", None),
        "s5": line("s5", "Harold Fannin", "TE", "CLE", 8.0),
    }

    def ref(self, name, pos, team, pid="y"):
        return YahooRef(pid, name, pos, team, 10.0, "roster")

    def test_yahoo_spellings_resolve(self):
        matched = match_lines(
            [
                self.ref("Davante Adams", "WR", "LAR", "1"),
                self.ref("Aaron Jones Sr.", "RB", "Min", "2"),
                self.ref("Harold Fannin Jr.", "TE", "Cle", "3"),
            ],
            self.LINES,
        )
        assert {k: v[0].sleeper_id for k, v in matched.items()} == {
            "1": "s1", "2": "s2", "3": "s5",
        }

    def test_an_unprojected_namesake_still_makes_the_name_ambiguous(self):
        # Only one Jefferson is projected; matching against projected players
        # alone would hand the CLE rookie the MIN star's 18 points.
        cle = match_lines([self.ref("Justin Jefferson", "WR", "Cle", "1")], self.LINES)
        assert cle["1"][0].sleeper_id == "s4" and cle["1"][0].points is None
        assert match_lines([self.ref("Justin Jefferson", "WR", "", "2")], self.LINES) == {}

    def test_one_line_answers_for_one_yahoo_player(self):
        matched = match_lines(
            [self.ref("Aaron Jones Sr.", "RB", "Min", "1"), self.ref("Aaron Jones", "RB", "", "2")],
            self.LINES,
        )
        assert matched == {}

    def test_kickers_and_defenses_are_never_matched(self):
        lines = {"k": line("k", "Steelers", "QB", "PIT", 9.0)}
        assert match_lines([self.ref("Steelers", "DEF", "Pit")], lines) == {}

    def test_multi_eligible_yahoo_position_uses_the_first(self):
        matched = match_lines([self.ref("Harold Fannin Jr.", "TE,WR", "Cle", "9")], self.LINES)
        assert "9" in matched


class TestBlend:
    def test_zero_weight_is_yahoo(self):
        assert blend(10.0, 20.0, 0.0) == 10.0

    def test_moves_weight_of_the_way(self):
        assert blend(10.0, 12.0, 0.5) == pytest.approx(11.0)

    def test_the_level_gap_is_removed_first(self):
        # Sleeper is 2.0 above Yahoo here, exactly its usual gap: no news.
        assert blend(10.0, 12.0, 0.5, gap=2.0) == pytest.approx(10.0)
        assert blend(10.0, 15.0, 0.5, gap=2.0) == pytest.approx(11.5)

    def test_shift_is_clamped(self):
        assert blend(5.0, 30.0, 0.5) == pytest.approx(5.0 + MAX_SHIFT)
        assert blend(25.0, 0.5, 0.5) == pytest.approx(25.0 - MAX_SHIFT)

    def test_a_yahoo_zero_stays_zero(self):
        assert blend(0.0, 15.0, 0.5) == 0.0

    def test_removing_the_gap_never_carries_a_projection_to_zero_or_below(self):
        # Downstream, zero means a bye or no read.
        assert blend(1.0, 0.5, 0.5, gap=1.5) == 1.0
        assert blend(0.8, 0.5, 0.5, gap=1.5) == 0.8
        assert blend(3.0, 2.0, 0.5, gap=1.5) == pytest.approx(1.75)

    def test_no_second_number_is_yahoo(self):
        assert blend(10.0, None, 0.5) == 10.0

    @pytest.mark.parametrize(
        ("other", "weight", "gap"),
        [(float("nan"), 0.5, 0.0), (float("inf"), 0.5, 0.0),
         (12.0, float("nan"), 0.0), (12.0, 0.5, float("nan"))],
    )
    def test_anything_non_finite_is_yahoo(self, other, weight, gap):
        assert blend(10.0, other, weight, gap) == 10.0


# --------------------------------------------------------------------------
# The model as persisted
# --------------------------------------------------------------------------


class TestModel:
    def adopted(self, **kw) -> ConsensusModel:
        base = dict(weight=0.3, status="adopted", fitted_at=NOW.isoformat(), rows=400)
        base.update(kw)
        return ConsensusModel(**base)

    def test_adopted_and_fresh_is_used(self):
        assert self.adopted().effective_weight(NOW) == 0.3

    def test_stale_is_yahoo_alone(self):
        later = NOW + MODEL_TTL + timedelta(minutes=1)
        assert self.adopted().effective_weight(later) == 0.0
        assert "stale" in self.adopted().describe(later)

    @pytest.mark.parametrize("status", ["insufficient", "not_better", "absent"])
    def test_anything_not_adopted_is_yahoo_alone(self, status):
        assert self.adopted(status=status).effective_weight(NOW) == 0.0

    def test_a_weight_above_the_cap_is_capped(self):
        assert self.adopted(weight=0.9).effective_weight(NOW) == MAX_WEIGHT

    def test_round_trip_and_history(self, tmp_path):
        model = self.adopted(weeks=(6, 7, 8), mse_yahoo=30.1, gaps={"WR": 0.8, "RB": -0.3})
        save_model(tmp_path, model)
        save_model(tmp_path, self.adopted(weight=0.2))
        assert load_model(tmp_path) == self.adopted(weight=0.2)
        lines = (tmp_path / c.MODEL_HISTORY_FILE).read_text().splitlines()
        history = [json.loads(x) for x in lines]
        assert [h["weight"] for h in history] == [0.3, 0.2]

    def test_missing_is_no_fit_yet(self, tmp_path):
        assert load_model(tmp_path).describe(NOW) == "Yahoo only (no consensus fit yet)"

    @pytest.mark.parametrize(
        "content",
        [
            "{not json",
            json.dumps({"weight": 0.5, "nonsense": 1}),
            json.dumps({"weight": "0.5", "status": "adopted", "fitted_at": NOW.isoformat()}),
            '{"weight": NaN, "status": "adopted"}',
            json.dumps({"weight": 0.3, "status": "adopted", "gaps": {"WR": "x"}}),
        ],
    )
    def test_a_bad_file_is_yahoo_alone_and_says_so(self, tmp_path, content):
        (tmp_path / c.MODEL_FILE).write_text(content)
        model = load_model(tmp_path)
        assert model.effective_weight(NOW) == 0.0
        assert "unreadable" in model.describe(NOW)


# --------------------------------------------------------------------------
# The archive and the join to outcomes
# --------------------------------------------------------------------------


def arow(week, yid, yahoo, sleeper_value, sid, at, *, season=2026, held="", game_date="",
         position="WR"):
    return {
        "season": season, "week": week, "yahoo_id": yid, "yahoo": yahoo,
        "sleeper": sleeper_value, "sleeper_id": sid, "captured_at": at,
        "context": "roster", "held": held, "game_date": game_date, "position": position,
    }


class TestArchive:
    def test_appends_and_survives_a_torn_line(self, tmp_path):
        archive = ProjectionArchive(tmp_path)
        assert archive.append([{"a": 1}])
        with archive.path.open("a") as f:
            f.write('{"torn": ')
        assert archive.append([{"b": 2}, {"c": 3}]) is True
        # The torn line is skipped, and the rows written after it are not lost.
        assert archive.rows() == [{"a": 1}, {"b": 2}, {"c": 3}]

    def test_unwritable_volume_never_raises(self, tmp_path):
        blocked = tmp_path / "file"
        blocked.write_text("x")
        assert ProjectionArchive(blocked / "sub").append([{"a": 1}]) is False

    def test_the_join_grades_only_what_the_blend_touches(self):
        sunday = "2026-10-18T16:30:00+00:00"
        rows = [
            arow(6, "1", 10.0, 12.0, "s1", "2026-10-15T15:00:00+00:00"),
            arow(6, "1", 11.0, 13.0, "s1", sunday),  # latest wins
            arow(6, "2", 9.0, 8.0, "s2", sunday),  # inactive
            arow(6, "3", 0.0, 8.0, "s3", sunday),  # Yahoo zero
            arow(6, "4", 7.0, None, "s4", sunday),  # no Sleeper number
            arow(6, "5", 7.0, 7.0, "s5", sunday, season=2025),
            arow(6, "6", 7.0, 7.0, "s6", sunday, held="injury"),
            arow(6, "7", 7.0, 7.0, "s7", sunday, held="routine"),
        ]
        results = {6: {f"s{i}": SleeperResult(f"s{i}", 4.0, i != 2) for i in range(1, 8)}}
        results[6]["s1"] = SleeperResult("s1", 15.0, True)
        obs = observations(rows, results, season=2026)
        assert obs == [Observation(6, "WR", 11.0, 13.0, 15.0, "roster")]

    def test_a_capture_after_his_game_is_never_the_one_graded(self):
        # A Thursday player: Thursday morning's capture, then Sunday's.
        rows = [
            arow(6, "1", 10.0, 12.0, "s1", "2026-10-15T15:00:00+00:00", game_date="2026-10-15"),
            arow(6, "1", 10.0, 19.0, "s1", "2026-10-18T16:30:00+00:00", game_date="2026-10-15"),
        ]
        results = {6: {"s1": SleeperResult("s1", 15.0, True)}}
        obs = observations(rows, results, season=2026)
        assert [o.sleeper for o in obs] == [12.0]


# --------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------


def synthetic(*, weeks, per_week, sleeper_noise, yahoo_noise, seed=7, offset=0.0):
    """Truth, plus two noisy projections of it. `offset` lifts Sleeper's level."""
    rng = random.Random(seed)
    obs = []
    for week in weeks:
        for i in range(per_week):
            true = rng.uniform(4, 20)
            obs.append(
                Observation(
                    week,
                    ("QB", "RB", "WR", "TE")[i % 4],
                    max(0.5, true + rng.gauss(0, yahoo_noise)),
                    max(0.5, true + offset + rng.gauss(0, sleeper_noise)),
                    true + rng.gauss(0, 5),
                )
            )
    return obs


class TestFit:
    def test_too_little_evidence_is_never_adopted(self):
        obs = synthetic(weeks=[6, 7], per_week=60, sleeper_noise=0.5, yahoo_noise=4)
        model = fit_consensus(obs, now=NOW)
        assert model.status == "insufficient"
        assert model.effective_weight(NOW) == 0.0
        assert "accruing" in model.detail

    def test_an_informative_second_source_is_adopted(self):
        obs = synthetic(weeks=[6, 7, 8, 9], per_week=80, sleeper_noise=2, yahoo_noise=3)
        model = fit_consensus(obs, now=NOW)
        assert model.status == "adopted", model.detail
        assert 0 < model.weight <= MAX_WEIGHT
        assert model.oos_mse_blend < model.oos_mse_yahoo
        assert model.held_out_wins > model.held_out_losses

    def test_an_informative_source_with_a_level_offset_is_adopted_and_the_gap_recorded(self):
        obs = synthetic(weeks=[6, 7, 8, 9], per_week=80, sleeper_noise=2, yahoo_noise=3,
                        offset=1.5)
        model = fit_consensus(obs, now=NOW)
        assert model.status == "adopted", model.detail
        # The recorded gap is exactly each position's average Sleeper - Yahoo.
        for position, gap in model.gaps.items():
            at = [o.sleeper - o.yahoo for o in obs if o.position == position]
            assert gap == pytest.approx(sum(at) / len(at))

    def test_a_source_that_only_projects_higher_earns_nothing(self):
        # Sleeper = Yahoo + 2 for everyone. A level-sensitive gate would reward
        # this whenever Yahoo projects low; a level-neutral blend sees no news.
        rng = random.Random(5)
        obs = []
        for week in (6, 7, 8, 9):
            for i in range(80):
                yahoo = rng.uniform(4, 20)
                obs.append(Observation(week, ("RB", "WR")[i % 2], yahoo, yahoo + 2.0,
                                       yahoo + 2.0 + rng.gauss(0, 5)))
        model = fit_consensus(obs, now=NOW)
        assert model.status == "not_better"
        assert model.effective_weight(NOW) == 0.0

    def test_a_useless_second_source_is_not_adopted(self):
        rng = random.Random(3)
        obs = [
            Observation(o.week, o.position, o.yahoo, rng.uniform(4, 20), o.actual)
            for o in synthetic(weeks=[6, 7, 8, 9], per_week=80, sleeper_noise=1, yahoo_noise=1)
        ]
        model = fit_consensus(obs, now=NOW)
        assert model.status == "not_better"
        assert model.effective_weight(NOW) == 0.0

    def test_small_weeks_feed_the_fit_but_do_not_vote(self):
        obs = synthetic(weeks=[6, 7], per_week=150, sleeper_noise=2, yahoo_noise=3)
        obs += synthetic(weeks=[2, 3, 4], per_week=5, sleeper_noise=2, yahoo_noise=3)
        model = fit_consensus(obs, now=NOW)
        assert model.rows >= MIN_ROWS
        assert model.status == "insufficient"


# --------------------------------------------------------------------------
# The one call a job makes
# --------------------------------------------------------------------------


class TestPrepare:
    REFS = [
        YahooRef("1", "Davante Adams", "WR", "LAR", 10.0, "roster"),
        YahooRef("2", "Ka'imi Fairbairn", "K", "Hou", 8.0, "roster"),
        YahooRef("3", "Nobody Known", "RB", "SF", 6.0, "available"),
    ]

    def serve(self, monkeypatch, *lines):
        monkeypatch.setattr(
            sleeper, "fetch_projections",
            lambda season, week, **_k: {ln.sleeper_id: ln for ln in lines},
        )

    def earn(self, tmp_path, weight=0.25, gaps=None):
        save_model(tmp_path, ConsensusModel(weight=weight, status="adopted",
                                            fitted_at=NOW.isoformat(), rows=300,
                                            gaps=gaps or {}))

    def adams(self, points=14.0, injury=""):
        return line("s1", "Davante Adams", "WR", "LAR", points, injury)

    def test_unearned_weight_archives_but_changes_nothing(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams())
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.weight == 0.0
        assert result.projection("1", 10.0) == 10.0
        rows = ProjectionArchive(tmp_path).rows()
        assert [(r["yahoo_id"], r["yahoo"], r["sleeper"], r["held"]) for r in rows] == [
            ("1", 10.0, 14.0, "")
        ]
        assert result.matched == 1 and result.considered == 2
        assert CaptureLog(tmp_path).rows()[-1]["status"] == "ok"

    def test_earned_weight_is_applied_net_of_the_gap(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams())
        self.earn(tmp_path, gaps={"WR": 1.0})
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        # 10 + 0.25 * ((14 - 10) - 1)
        assert result.projection("1", 10.0) == pytest.approx(10.75)
        assert result.projection("3", 6.0) == 6.0  # unmatched keeps Yahoo
        assert "25%" in result.note and "1 of 2" in result.note

    @pytest.mark.parametrize(
        ("yahoo_injury", "sleeper_injury"), [("Q", ""), ("", "Out"), ("O", "IR")]
    )
    def test_an_injured_player_is_never_blended(
        self, tmp_path, monkeypatch, yahoo_injury, sleeper_injury
    ):
        self.serve(monkeypatch, self.adams(points=0.4, injury=sleeper_injury))
        self.earn(tmp_path, weight=0.5)
        hurt = [YahooRef("1", "Davante Adams", "WR", "LAR", 10.0, "roster", yahoo_injury)]
        result = prepare_consensus(tmp_path, week=6, players=hurt, job="t", now=NOW)
        assert result.projection("1", 10.0) == 10.0
        assert ProjectionArchive(tmp_path).rows()[-1]["held"] == "injury"

    def test_a_player_the_routine_adjusted_is_never_blended(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams(points=18.0))
        self.earn(tmp_path, weight=0.5)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t",
                                   hold={"1"}, now=NOW)
        assert result.projection("1", 10.0) == 10.0
        assert ProjectionArchive(tmp_path).rows()[-1]["held"] == "routine"

    def test_a_sleeper_zero_is_no_read(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams(points=0.0))
        self.earn(tmp_path, weight=0.5)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.projection("1", 10.0) == 10.0

    def test_an_unwritable_archive_withholds_a_live_blend(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams())
        self.earn(tmp_path)
        monkeypatch.setattr(c.ProjectionArchive, "append", lambda self, rows: False)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.weight == 0.0 and result.projection("1", 10.0) == 10.0
        assert "could not be written" in result.note
        assert CaptureLog(tmp_path).rows()[-1]["status"] == "archive_unwritable"

    def test_no_healthy_match_does_not_claim_a_blend(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, line("s9", "Someone Else", "WR", "NYJ", 9.0))
        self.earn(tmp_path)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert "no healthy player matched" in result.note

    def test_one_slow_answer_is_retried_once(self, tmp_path, monkeypatch):
        calls = []

        def flaky(season, week, **_k):
            calls.append(week)
            if len(calls) == 1:
                raise sleeper.SleeperUnavailableError("exceeded 25s")
            return {"s1": self.adams()}

        monkeypatch.setattr(sleeper, "fetch_projections", flaky)
        self.earn(tmp_path)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert calls == [6, 6]
        assert result.weight == 0.25 and result.projection("1", 10.0) > 10.0

    def test_sleeper_down_is_yahoo_alone_and_logged(self, tmp_path):
        # The suite-wide fence makes Sleeper unavailable.
        self.earn(tmp_path)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.weight == 0.0
        assert "unavailable" in result.note
        assert CaptureLog(tmp_path).rows()[-1]["status"] == "unavailable"

    def test_an_unexpected_failure_is_yahoo_alone(self, tmp_path, monkeypatch):
        def boom(*_a, **_k):
            raise KeyError("shape changed")

        monkeypatch.setattr(sleeper, "fetch_projections", boom)
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.weight == 0.0 and "failed" in result.note
        assert CaptureLog(tmp_path).rows()[-1]["status"] == "failed"

    def test_a_malformed_fit_file_cannot_raise_out_of_a_job(self, tmp_path, monkeypatch):
        self.serve(monkeypatch, self.adams())
        (tmp_path / c.MODEL_FILE).write_text(
            json.dumps({"weight": "0.5", "status": "adopted", "fitted_at": NOW.isoformat()})
        )
        result = prepare_consensus(tmp_path, week=6, players=self.REFS, job="t", now=NOW)
        assert result.projection("1", 10.0) == 10.0
        assert "unreadable" in result.note


# --------------------------------------------------------------------------
# The published-total hazard
# --------------------------------------------------------------------------


class TestOpponentAfterKickoff:
    """Shapes the 2026 ledger recorded, not a model of Yahoo nobody captured.

    A FINISHED starter keeps his projection cell and Yahoo's total keeps
    counting it (Fridays after a final Thursday game, Weeks 8-13). An IN
    PROGRESS starter loses the cell while Yahoo's total still counts him (the
    Week 6 and Week 7 Sunday 09:30 sweeps, during London games).
    """

    def snapshot(self, projections, totals, *, points=None, statuses=None):
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
        from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer

        return TeamSnapshot(
            team_id="9", team_name="T", league_name="L",
            players=[ParsedPlayer("a", "A", "QB", "BUF", "QB"),
                     ParsedPlayer("b", "B", "WR", "PHI", "WR"),
                     ParsedPlayer("c", "C", "RB", "CAR", "RB")],
            projections=projections,
            matchup=ParsedMatchup(published_totals=totals),
            report=VerificationReport(checks_run=1),
            points=points or {},
            game_statuses=statuses or {},
        )

    def test_a_finished_boom_does_not_move_our_total(self):
        from fantasy_bot.ingest.yahoo_html import PlayerPoints

        # Week 12: Smith scored 37.5 on Thanksgiving, yet Yahoo still published
        # our total as the projection sum, 108.39, against the opponent's 122.49.
        snap = self.snapshot(
            {"a": 21.0, "b": 12.39, "c": 75.0}, (108.39, 122.49),
            points={"b": PlayerPoints(actual=37.5, projected=12.39)},
        )
        assert snap.opponent_projection == 122.49

    def test_a_finished_bust_when_we_are_favored(self):
        from fantasy_bot.ingest.yahoo_html import PlayerPoints

        snap = self.snapshot(
            {"a": 21.0, "b": 9.0, "c": 70.0}, (100.0, 95.0),
            points={"a": PlayerPoints(actual=0.0, projected=21.0)},
        )
        assert snap.opponent_projection == 95.0

    def test_an_in_progress_starter_without_a_projection_cell(self):
        from structlog.testing import capture_logs

        # Week 7, Sunday 09:30: three starters mid-game parsed at nothing, our
        # sum fell to 68.61, and Yahoo published 102.75 for us, 108.23 for them.
        # The old rule returned 102.75 -- our own total.
        snap = self.snapshot(
            {"c": 68.61}, (102.75, 108.23), statuses={"a": "Q2 4:12", "b": "Q2 4:12"},
        )
        with capture_logs() as logs:
            assert snap.opponent_projection == 108.23
        warned = [e for e in logs if e["event"] == "yahoo.opponent_total_inexact"]
        assert len(warned) == 1
        assert warned[0]["miss"] == 34.14
        assert warned[0]["started"] == 2

    def test_an_in_progress_starter_when_we_are_far_ahead(self):
        # Week 6, Sunday 09:30: a kicker's 7.97 missing mid-game, us at 122.28
        # against an opponent near 70.
        snap = self.snapshot({"a": 40.0, "b": 30.0, "c": 44.49}, (122.28, 69.35))
        assert snap.opponent_projection == 69.35

    def test_an_exact_match_logs_nothing(self):
        from structlog.testing import capture_logs

        snap = self.snapshot({"a": 21.0, "b": 9.0, "c": 70.0}, (100.0, 95.0))
        with capture_logs() as logs:
            assert snap.opponent_projection == 95.0
        assert not [e for e in logs if e["event"] == "yahoo.opponent_total_inexact"]

    def test_a_single_published_total_that_is_not_ours(self):
        snap = self.snapshot({"a": 21.0, "b": 9.0, "c": 70.0}, (95.0,))
        assert snap.opponent_projection == 95.0


class TestBlendedSnapshot:
    def snapshot(self):
        from fantasy_bot.ingest.verify import VerificationReport
        from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
        from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer

        return TeamSnapshot(
            team_id="9", team_name="T", league_name="L",
            players=[ParsedPlayer("a", "A", "WR", "SF", "WR"),
                     ParsedPlayer("b", "B", "RB", "SF", "RB")],
            projections={"a": 10.0, "b": 20.0},
            # Our total (30.0) is published SECOND.
            matchup=ParsedMatchup(published_totals=(33.0, 30.0)),
            report=VerificationReport(checks_run=1),
        )

    def test_the_opponent_is_still_found_on_yahoos_scale(self):
        raw = self.snapshot()
        # A blend that lands our sum exactly on the opponent's published total.
        blended = raw.with_projections({"a": 13.0, "b": 20.0})
        assert blended.projected_total == 33.0
        assert blended.opponent_projection == raw.opponent_projection == 33.0
        assert blended.published_total == 30.0

    def test_applying_twice_keeps_the_originals(self):
        twice = self.snapshot().with_projections({"a": 11.0, "b": 20.0}).with_projections(
            {"a": 12.0, "b": 20.0}
        )
        assert twice.yahoo_projections == {"a": 10.0, "b": 20.0}
        assert twice.projections["a"] == 12.0
