"""Reading a completed week, and refusing to read one that is not completed.

Four fixtures, and the difference between them matters:

  `mine_team9_week3.html`        real capture, week not yet played
  `scoreboard_week3.html`        real capture, every total still 0.00
  `mine_team9_week2_played.html` SYNTHETIC — real structure, edited values
  `scoreboard_week2_played.html` SYNTHETIC — same

The two "played" fixtures are synthetic because this league has not scored a
week yet: its schedule starts in week 2 and nothing has been played. Their
markup is a real page with the Fan Pts, counting-stat and game-status cells
rewritten, so the STRUCTURE is real and the post-game strings are a hypothesis.
That is why the job refuses rather than guesses whenever what it reads disagrees
with what Yahoo publishes — and why the tests below lean on the refusals at
least as hard as on the happy path.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlmodel import Session, SQLModel, select

from fantasy_bot.calibration.ledger import Ledger, OutcomeRecord, PredictionRecord
from fantasy_bot.calibration.score import score_decisions, score_probabilities
from fantasy_bot.config import Settings
from fantasy_bot.db import get_engine
from fantasy_bot.db.models import RunBreadcrumb
from fantasy_bot.ingest.verify import verify_team_page
from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
from fantasy_bot.ingest.yahoo_html import (
    ParsedMatchup,
    game_not_started,
    parse_game_statuses,
    parse_matchup,
    parse_page_week,
    parse_player_points,
    parse_projections,
    parse_roster,
    parse_scoreboard,
)
from fantasy_bot.jobs.locks import PACIFIC
from fantasy_bot.jobs.outcomes import (
    OutcomeResult,
    _why_not_scorable,
    run_week_outcomes,
)
from fantasy_bot.notify.telegram import SendResult

FIXTURES = Path(__file__).parent / "fixtures"
UNPLAYED = (FIXTURES / "mine_team9_week3.html").read_text()
PLAYED = (FIXTURES / "mine_team9_week2_played.html").read_text()
# A starter in both captures (Josh Allen), for statuses edited into a played week.
PENDING_STARTER = "30977"
BOARD_UNPLAYED = (FIXTURES / "scoreboard_week3.html").read_text()
BOARD_PLAYED = (FIXTURES / "scoreboard_week2_played.html").read_text()
PLAYERS_PAGE = (FIXTURES / "mine_team9_week2.html").read_text()

# Transcribed off the synthetic fixture's own definition, not recomputed from
# the parser: the starters in week 2 scored these, and they sum to 104.34.
PLAYED_STARTER_TOTAL = 104.34
DID_NOT_PLAY = "Jadarian Price"


class TestFanPointsAreNotProjections:
    """The trap this column-keyed parse exists for.

    On a team page Fan Pts comes BEFORE Proj Pts, so reading whichever number
    comes first in the row gets the projection only while Fan Pts is still an en
    dash — that is, only before kickoff.

    What the old code actually did, measured against these fixtures rather than
    assumed: it paired the row's ids against the row's two-decimal numbers and
    skipped the row when the counts disagreed, so a played row — two numbers,
    one id — was DROPPED. 14 projections and 0 skips on the unplayed fixture; 0
    and 14 on the played one.

    That was still a failure and an imminent one. Josh Allen's week-2 status on
    the real capture is "Thu 8:15 pm vs Det", so on Friday his row would have
    carried two numbers, been dropped, failed `every_starter_projected`, and the
    lineup job would have refused to recommend anything — every Friday and
    Sunday from the first Thursday game onward. But it was a loud failure, not a
    silent wrong number, and an earlier version of this docstring claimed the
    latter without ever checking. The fix is the same either way; the reason it
    is needed is not.
    """

    def test_projection_is_the_projection_after_the_games_are_played(self):
        points = parse_player_points(PLAYED)
        allen = points["30977"]
        assert allen.actual == pytest.approx(28.44)
        assert allen.projected == pytest.approx(21.17)
        # The public entry point has to agree, since that is what ingest calls.
        assert parse_projections(PLAYED)["30977"] == pytest.approx(21.17)

    def test_projected_total_is_unchanged_by_the_week_being_played(self):
        roster = parse_roster(PLAYED)
        projections = parse_projections(PLAYED)
        total = sum(projections[p.yahoo_id] for p in roster.starters)
        assert total == pytest.approx(106.57, abs=0.01)

    def test_an_unplayed_week_has_no_realized_points_at_all(self):
        points = parse_player_points(UNPLAYED)
        assert points, "the fixture should parse"
        assert all(p.actual is None for p in points.values())
        assert all(p.played is None for p in points.values())

    def test_a_dash_is_not_a_zero(self):
        """None and 0.0 are different facts. Conflating them turns 'has not
        played' into 'scored nothing', which is a real player-week in the
        ledger."""
        assert parse_player_points(UNPLAYED)["30977"].actual is None
        assert parse_player_points(PLAYED)["42654"].actual == 0.0

    def test_the_free_agent_listing_is_refused_rather_than_misread(self):
        """That page has a `pts` column too, holding whichever stat is selected,
        with no projection beside it — reading the column pair there returns a
        player's RANK as his projection."""
        listing = (FIXTURES / "players_listing.html").read_text()
        assert parse_player_points(listing) == {}

        # The public entry point still works there, via the fallback path — and
        # this asserts the VALUE, not merely that a dict came back. Kenny
        # Gainwell's row on the real capture carries 10.44 in the points column,
        # 111 in the pre-season rank column and 85 in the actual rank column. A
        # non-empty check passes just as happily on the ranks.
        projections = parse_projections(listing)
        assert projections["33538"] == pytest.approx(10.44)  # Kenny Gainwell
        assert 111.0 not in projections.values()


class TestDidTheyPlay:
    """What these can and cannot establish.

    The True/False half is CIRCULAR and is labeled as such: the played fixture
    is synthetic, so asserting that the parser reads back what the generator
    wrote tests the round trip, not Yahoo. Both share one unverified premise —
    that a player who did not take a snap has en dashes across his stat cells
    while one who played has numbers. When a real completed week can be
    captured, these become real tests and not before.

    What they do establish is the DISCRIMINATION RULE: that the classifier keys
    off the stat cells and not off the points, so a player who played and scored
    nothing is not lumped in with one who never took the field. That is a
    property of our code and is worth pinning.

    The None half has genuine teeth, because the unplayed fixture is a real
    capture: nothing may be classified before a week is scored.
    """

    def test_nothing_is_classified_before_the_week_is_scored(self):
        """Real capture, real teeth. Silence must never read as "did not play"."""
        assert all(p.played is None for p in parse_player_points(UNPLAYED).values())

    def test_zero_points_with_no_stats_is_told_apart_from_zero_points_with_stats(self):
        """The rule under test, stated on the two cases that differ.

        Both score 0.00. One took snaps and did nothing with them; the other was
        inactive. Scoring them the same would make the availability metric —
        the largest measured edge in this system — blind in one direction.
        """
        points = parse_player_points(PLAYED)
        roster = {p.name: p.yahoo_id for p in parse_roster(PLAYED).players}

        inactive = points[roster[DID_NOT_PLAY]]
        assert (inactive.actual, inactive.played) == (0.0, False)

        # Same zero, but with a counting stat present.
        suited_up = _with_stat_line(PLAYED, roster[DID_NOT_PLAY])
        assert parse_player_points(suited_up)[roster[DID_NOT_PLAY]].played is True

    def test_the_classification_is_circular_on_this_fixture(self):
        """Named so nobody mistakes the coverage below for evidence about Yahoo.

        13 of 14 read as having played because the generator wrote a stat line
        for 13 of 14. Kept only to catch an off-by-one in the row walk.
        """
        points = parse_player_points(PLAYED)
        played = [p for p in points.values() if p.played]
        assert len(played) == len(points) - 1


class TestWeekIdentity:
    """`?week=N` falls back to the current week in silence when N does not exist,
    which is what happens asking for week 1 in a league that starts in week 2."""

    def test_a_page_states_its_own_week(self):
        assert parse_page_week(UNPLAYED) == 3
        assert parse_page_week(PLAYED) == 2

    def test_verification_fails_when_the_page_is_a_different_week(self):
        report = _verify(UNPLAYED, expected_week=1)
        assert not report.passed
        assert any("week_matches" in failure for failure in report.failures)

    def test_verification_passes_on_the_week_it_asked_for(self):
        assert _verify(UNPLAYED, expected_week=3, totals=_totals(BOARD_UNPLAYED)).passed

    def test_a_past_week_cannot_be_reconciled_against_its_own_page(self):
        """The team page's two published totals live in an ad block that always
        describes the CURRENT week, whatever week the table below it shows.

        The week-3 fixture publishes 106.64 beside a table whose starters
        project 103.65. The 106.64 is week 2's figure — week 2 was current when
        that page was captured — so reconciling a past week against its own page
        compares two different weeks. The totals have to come from the
        scoreboard, which is addressable by week.

        (Do not be thrown by the week-2 fixture publishing 106.57 for the same
        week. That capture is a day older, and Yahoo's projections move: week 2
        read 106.57, then 106.64, then 106.63 within about a day. Two different
        numbers for the same week is drift, not a contradiction — and it is the
        reason the outcome job does not reconcile on projections at all.)
        """
        own_page = _verify(UNPLAYED, expected_week=3)
        assert not own_page.passed
        assert any("total_reconciles" in failure for failure in own_page.failures)


class TestScoreboard:
    def test_every_matchup_is_read_with_both_teams(self):
        board = parse_scoreboard(BOARD_UNPLAYED)
        assert board.week == 3
        assert len(board.matchups) == 5  # ten teams
        assert len({team.team_id for team in board.teams}) == 10

    def test_the_opponent_comes_from_the_matchup_not_from_the_chrome(self):
        board = parse_scoreboard(BOARD_UNPLAYED)
        matchup = board.for_team("9")
        assert matchup.find("9").team_name == "Lazy Sunday Legends"
        assert matchup.opponent_of("9").team_id == "5"

    def test_an_unplayed_week_publishes_zeroes(self):
        assert not parse_scoreboard(BOARD_UNPLAYED).any_points_scored

    def test_a_played_week_publishes_both_totals_and_the_record(self):
        """Every team carries a DIFFERENT record in this fixture, on purpose.

        With one record blanket-written across all ten, this assertion passed no
        matter which team's block the parser actually read — it tested
        `str.split`. Team 9 is not first in document order, so reading the wrong
        block now fails.
        """
        board = parse_scoreboard(BOARD_PLAYED)
        assert board.any_points_scored
        mine = board.for_team("9").find("9")
        assert mine.actual == pytest.approx(PLAYED_STARTER_TOTAL)
        assert (mine.wins, mine.losses, mine.ties) == (2, 1, 0)
        # The opponent's is different, and is not team 9's.
        assert board.for_team("9").opponent_of("9").record == "1-2-0"
        assert len({t.record for t in board.teams}) > 1


class TestRefusals:
    """What the job will not write, and why."""

    def test_a_week_that_has_not_been_played_is_refused_quietly(self):
        """Quiet on purpose. Before the Tuesday sweep existed this was the
        common case every single week, and alerting on it would have trained the
        user to ignore the channel."""
        refusal = _why_not_scorable(parse_scoreboard(BOARD_UNPLAYED), _unplayed(), 3, "9")
        assert refusal.reason == "not_played"
        assert refusal.loud is False

    def test_a_week_outside_the_schedule_is_refused_quietly(self):
        """This fires on the real bot the Tuesday before the season's first
        scoring week: current week 2 minus one is week 1, which this league does
        not play. Yahoo answers with week 2 and no error. Nothing is broken, so
        nothing should alert."""
        refusal = _why_not_scorable(parse_scoreboard(BOARD_UNPLAYED), _played(), 2, "9")
        assert refusal.reason == "no_such_week"
        assert refusal.loud is False
        assert "not in this league's schedule" in refusal.detail

    def test_a_team_missing_from_the_scoreboard_is_refused_loudly(self):
        refusal = _why_not_scorable(parse_scoreboard(BOARD_PLAYED), _played(), 2, "12")
        assert refusal.reason == "unverified"
        assert refusal.loud is True

    def test_numbers_that_do_not_reconcile_are_refused(self):
        """The invariant that caught a dropped projection once already: our sum
        of the starters must reproduce Yahoo's published total to the cent."""
        board = parse_scoreboard(
            BOARD_PLAYED.replace(f"{PLAYED_STARTER_TOTAL:.2f}", "121.00")
        )
        refusal = _why_not_scorable(board, _played(), 2, "9")
        assert refusal.reason == "unreconciled"
        assert refusal.loud is True
        assert "121.00" in refusal.detail

    def test_a_complete_reconciled_week_is_accepted(self):
        board = parse_scoreboard(BOARD_PLAYED)
        assert _why_not_scorable(board, _played(), 2, "9") is None

    def test_a_starter_whose_game_has_not_kicked_off_blocks_the_write(self):
        """Only the verifiable direction is asserted.

        Every status on the real unplayed capture reads as a scheduled kickoff,
        and that is ground truth. The reverse — that Yahoo's post-game string
        does NOT match — cannot be tested here without inventing that string and
        then checking it against a regex written by the same hand, which would
        assert nothing at all.
        """
        statuses = parse_game_statuses(UNPLAYED)
        assert len(statuses) == 14
        assert all(game_not_started(s) for s in statuses.values())
        # The real shapes, quoted from the capture.
        assert game_not_started("Sun 1:00 pm vs LAC")
        assert game_not_started("Thu 8:15 pm @ Buf")

    def test_an_unfinished_past_week_is_refused_loudly(self):
        html = _with_status(PLAYED, PENDING_STARTER, "Sun 1:00 pm vs LAC")
        snapshot = _snapshot(html, week=2, board_html=BOARD_PLAYED, totals=ParsedMatchup())
        refusal = _why_not_scorable(parse_scoreboard(BOARD_PLAYED), snapshot, 2, "9")
        assert refusal.reason == "week_incomplete"
        assert refusal.loud is True

    def test_the_current_week_mid_play_is_refused_quietly(self):
        """2026-10-16: a Friday catch-up paged "Week 6 results not recorded" and
        failed the job for a week still being played. Still refused -- a partial
        week must never be written -- but as the normal state it is."""
        from fantasy_bot.jobs.scheduler import BENIGN_OUTCOME_STATUSES

        html = _with_status(PLAYED, PENDING_STARTER, "Sun 1:00 pm vs LAC")
        snapshot = _snapshot(html, week=2, board_html=BOARD_PLAYED, totals=ParsedMatchup())
        refusal = _why_not_scorable(
            parse_scoreboard(BOARD_PLAYED), snapshot, 2, "9", in_progress=True
        )
        assert refusal.reason == "in_progress"
        assert refusal.loud is False
        assert refusal.reason in BENIGN_OUTCOME_STATUSES
        assert "week_incomplete" not in BENIGN_OUTCOME_STATUSES

    def test_an_unrecognized_status_still_cannot_record_a_partial_week(self):
        """The backstop that makes the untestable direction survivable.

        If Yahoo changes its pre-game format, `game_not_started` stops
        recognizing it and `games_pending` goes quiet. The week must still be
        refused, on the separate evidence that the player has no score yet.
        """
        html = _with_status(UNPLAYED, "30977", "kickoff imminent, who knows")
        snapshot = _snapshot(html, week=3, board_html=BOARD_UNPLAYED, totals=ParsedMatchup())
        pending = {p.yahoo_id for p in snapshot.games_pending}
        unscored = {p.yahoo_id for p in snapshot.unscored_starters}
        assert "30977" not in pending  # the shape check has gone blind on him
        assert "30977" in unscored  # and this is what still catches him


class TestLedgerIsWrittenOnce:
    def test_a_week_already_recorded_is_recognized(self, tmp_path):
        ledger = Ledger(tmp_path)
        assert not ledger.has_outcome(2)
        ledger.record_outcome(
            OutcomeRecord(
                week=2,
                actual_points={"30977": 28.44},
                actually_played={"30977": True},
                my_actual_total=104.34,
                opponent_actual_total=88.20,
            )
        )
        assert ledger.has_outcome(2)
        assert not ledger.has_outcome(3)


class TestDecisionScoringNeedsEveryPlayer:
    def test_a_decision_with_a_missing_player_is_not_scored(self):
        """A player dropped before the week was read is simply absent from the
        roster page. Scoring him as 0.0 would bias the comparison toward
        whichever lineup did not contain him."""
        decisions = [
            {"week": 2, "recommended_ids": ["a", "b"], "current_ids": ["a", "gone"]}
        ]
        outcomes = [
            {
                "week": 2,
                "actual_points": {"a": 10.0, "b": 20.0},
                "actually_played": {},
                "opponent_actual_total": 90.0,
            }
        ]
        assert score_decisions(decisions, outcomes).changes_recommended == 0

        outcomes[0]["actual_points"]["gone"] = 3.0
        scored = score_decisions(decisions, outcomes)
        assert scored.changes_recommended == 1
        assert scored.points_gained == pytest.approx(17.0)


def _with_stat_line(html: str, yahoo_id: str) -> str:
    """Give a player one counting stat, leaving his points untouched."""
    at = html.index(f'data-ys-playerid="{yahoo_id}"')
    faded = '<div ><span class="F-faded">-</span></div>'
    hit = html.index(faded, at)
    return html[:hit] + "<div >3</div>" + html[hit + len(faded) :]


def _with_status(html: str, yahoo_id: str, status: str) -> str:
    """Replace one player's game-status line."""
    at = html.index(f'data-ys-playerid="{yahoo_id}"')
    start = html.rindex("<tr", 0, at)
    end = html.index("</tr>", at) + len("</tr>")
    row = re.sub(
        r'(<span class="ysf-game-status[^"]*">).*?(</span></div>)',
        rf"\g<1>{status}\g<2>",
        html[start:end],
        flags=re.S,
        count=1,
    )
    return html[:start] + row + html[end:]


def _played() -> TeamSnapshot:
    """As the outcome job builds it: no published projection supplied.

    The played scoreboard's projected column deliberately DISAGREES with the
    team page (103.65 against a 106.57 starter projection), because nobody knows
    whether Yahoo freezes a played week's projections. The job must record the
    week anyway, on the strength of the realized totals reconciling.
    """
    return _snapshot(PLAYED, week=2, board_html=BOARD_PLAYED, totals=ParsedMatchup())


def _unplayed() -> TeamSnapshot:
    return _snapshot(UNPLAYED, week=3, board_html=BOARD_UNPLAYED)


def _totals(board_html: str) -> ParsedMatchup:
    """The week's published totals, from the scoreboard rather than the team page.

    A team page for a week that is not the current one still carries the CURRENT
    week's totals in its ad block: the week-3 roster publishes 106.64 — week 2's
    figure, week 2 being current when it was captured — beside a table whose
    starters project 103.65. Reconciling against those compares two weeks.
    """
    matchup = parse_scoreboard(board_html).for_team("9")
    return ParsedMatchup(published_totals=tuple(t.projected for t in matchup.teams))


def _verify(html: str, *, expected_week: int | None, totals: ParsedMatchup | None = None):
    return verify_team_page(
        page_html=html,
        roster=parse_roster(html),
        projections=parse_projections(html),
        matchup=totals if totals is not None else parse_matchup(html),
        expected_team_name="Lazy Sunday Legends",
        expected_week=expected_week,
    )


def _snapshot(
    html: str, *, week: int, board_html: str, totals: ParsedMatchup | None = None
) -> TeamSnapshot:
    roster = parse_roster(html)
    if totals is None:
        totals = _totals(board_html)
    return TeamSnapshot(
        team_id="9",
        team_name="Lazy Sunday Legends",
        league_name="Couch Potato League",
        players=roster.players,
        projections=parse_projections(html),
        matchup=totals,
        report=_verify(html, expected_week=week, totals=totals),
        week=parse_page_week(html),
        points=parse_player_points(html),
        game_statuses=parse_game_statuses(html),
    )


class _Sent:
    """A notifier that records instead of sending."""

    def __init__(self, settings) -> None:
        self.messages: list[tuple[str, str, str]] = []

    def verify(self):
        return SendResult(True, "stubbed")

    def send(self, title, body, level=None):
        self.messages.append((title, body, str(level)))
        return SendResult(True, "stubbed")


def _wire(monkeypatch, tmp_path, *, team_html: str, board_html: str, sent: _Sent):
    """Point the job at fixtures instead of Yahoo."""
    import fantasy_bot.jobs.outcomes as job

    board = parse_scoreboard(board_html)
    monkeypatch.setattr(job, "TelegramNotifier", lambda settings: sent)
    monkeypatch.setattr(
        job, "SessionStore", lambda path: SimpleNamespace(load=lambda: object())
    )
    monkeypatch.setattr(job, "check_session", lambda session, league_id: (True, "alive"))
    monkeypatch.setattr(
        job, "fetch_scoreboard", lambda *, session, league_id, week: board
    )
    monkeypatch.setattr(
        job,
        "fetch_team",
        lambda *, session, league_id, team_id, expected_team_name, week, published_totals=None: (
            _snapshot(team_html, week=week, board_html=board_html, totals=published_totals)
        ),
    )
    return Settings(
        data_dir=str(tmp_path),
        bot_enabled=True,
        # Explicit only so the tests state the flag they run under. It no longer
        # changes whether the ledger is written — BOT_DRY_RUN governs Yahoo
        # writes, not this engine's own calibration file. See
        # TestDryRunDoesNotSuppressTheLedger, which pins both settings.
        bot_dry_run=False,
        yahoo_league_id="424242",
        yahoo_team_id="9",
        yahoo_team_name="Lazy Sunday Legends",
        telegram_bot_token="stub",
        telegram_chat_id="stub",
    )


class TestTheJobEndToEnd:
    def test_a_completed_week_is_recorded_and_reported(self, monkeypatch, tmp_path):
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        result = run_week_outcomes(settings, week=2)
        assert result.status == "ok"

        written = Ledger(tmp_path).read("outcomes")
        assert len(written) == 1
        outcome = written[0]
        assert outcome["week"] == 2
        assert outcome["my_actual_total"] == pytest.approx(PLAYED_STARTER_TOTAL)
        assert outcome["opponent_actual_total"] == pytest.approx(88.20)
        # Bench included: scoring a lineup decision prices the players we benched.
        assert len(outcome["actual_points"]) == 14
        assert outcome["actually_played"]["42654"] is False

        title, body, _ = sent.messages[-1]
        assert "WIN" in title
        assert DID_NOT_PLAY in body  # started and did not play is called out

    def test_the_same_week_is_never_written_twice(self, monkeypatch, tmp_path):
        """The ledger is append-only, so a double-fire double-counts forever."""
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        assert run_week_outcomes(settings, week=2).status == "ok"
        again = run_week_outcomes(settings, week=2)
        assert again.status == "already_recorded"
        assert len(Ledger(tmp_path).read("outcomes")) == 1

    def test_an_unplayed_week_writes_nothing_and_stays_quiet(self, monkeypatch, tmp_path):
        """Writes nothing AND sends nothing. The sweep now attempts every
        unscored week every Tuesday, so alerting on "not played yet" would fire
        for every remaining week of the season, every week."""
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=UNPLAYED, board_html=BOARD_UNPLAYED, sent=sent
        )
        result = run_week_outcomes(settings, week=3)
        assert result.status == "not_played"
        assert result.notified is False
        assert Ledger(tmp_path).read("outcomes") == []
        assert sent.messages == []

    def test_a_disabled_bot_does_nothing_at_all(self, monkeypatch, tmp_path):
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        result = run_week_outcomes(settings.model_copy(update={"bot_enabled": False}), week=2)
        assert result.status == "disabled"
        assert sent.messages == []


class TestTheWeekSurvivesAFailureInTheReport:
    """The ledger write and the report do not fail together, and must not.

    `record_outcome` appends to a file `has_outcome` will never let this job
    write again. Anything that raises after it — and the running calibration
    reads every row ever written, across every version of this code — used to
    take the week's report down with it, permanently, with no way to re-score.
    That path first runs against real numbers on the first real scoring week.
    """

    def test_a_broken_scorer_does_not_cost_the_week(self, monkeypatch, tmp_path):
        import fantasy_bot.jobs.outcomes as job

        def boom(*args, **kwargs):
            raise KeyError("prior_probability")

        monkeypatch.setattr(job, "score_decisions", boom)

        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        result = run_week_outcomes(settings, week=2)

        # The irreplaceable half landed: the row is written exactly once and the
        # result reached the user.
        assert result.status == "ok"
        assert len(Ledger(tmp_path).read("outcomes")) == 1

        title, body, _ = sent.messages[-1]
        assert "WIN" in title
        assert f"{PLAYED_STARTER_TOTAL:.2f}" in body

        # And the missing half is NAMED rather than quietly absent. A scorecard
        # that simply omits the calibration block reads as "nothing to report".
        assert "UNAVAILABLE" in body
        assert "KeyError" in body
        assert "prior_probability" in body

    def test_an_undelivered_scorecard_is_not_reported_as_fine(
        self, monkeypatch, tmp_path
    ):
        class _Dead(_Sent):
            def send(self, title, body, level=None):
                self.messages.append((title, body, str(level)))
                return SendResult(False, "telegram 502")

        sent = _Dead(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        result = run_week_outcomes(settings, week=2)

        assert result.status == "recorded_unreported"
        assert result.notified is False
        assert "telegram 502" in result.detail
        # Scored exactly once either way -- the ledger is not rolled back for a
        # message failure, and the week is not re-scorable.
        assert len(Ledger(tmp_path).read("outcomes")) == 1

    def test_that_status_pages_rather_than_passing_quietly(self):
        """It is a success for the ledger and a failure for the report.

        BENIGN_OUTCOME_STATUSES is an allowlist precisely so a status invented
        later surfaces instead of passing. This one must stay outside it.
        """
        from fantasy_bot.jobs.scheduler import BENIGN_OUTCOME_STATUSES

        assert "recorded_unreported" not in BENIGN_OUTCOME_STATUSES


class TestFillingAnIrSlotDoesNotBrickTheBot:
    """The audit tells the user every Tuesday that empty IR slots are "upside
    you are declining." Verification used to demand exactly 14 roster rows, so
    acting on that advice made the Friday lineup job, the Sunday sweep, the
    waiver scan and this job all refuse. The bot recommended the action that
    bricked it."""

    def _stash(self, html: str, count: int) -> str:
        """Add `count` players on IR, the way a real stash lands.

        The IR player does not take an active spot, so the roster table grows by
        a row and the active fourteen are untouched. Built by cloning a real row
        and giving it a fresh player id, so every cell stays as Yahoo rendered
        it.
        """
        at = html.index('data-ys-playerid="33514"')  # Chuba Hubbard, on the bench
        start = html.rindex("<tr", 0, at)
        end = html.index("</tr>", at) + len("</tr>")
        row = html[start:end]
        clones = "".join(
            row.replace("33514", f"9000{n}").replace('data-pos="BN"', 'data-pos="IR"')
            for n in range(count)
        )
        return html[:end] + clones + html[end:]

    def test_one_stashed_player_still_verifies(self):
        html = self._stash(UNPLAYED, 1)
        roster = parse_roster(html)
        assert len(roster.players) == 15
        assert sum(p.slot == "IR" for p in roster.players) == 1
        assert _verify(html, expected_week=3, totals=_totals(BOARD_UNPLAYED)).passed

    def test_both_ir_slots_filled_still_verifies(self):
        html = self._stash(UNPLAYED, 2)
        assert len(parse_roster(html).players) == 16
        assert _verify(html, expected_week=3, totals=_totals(BOARD_UNPLAYED)).passed

    def test_more_players_on_ir_than_the_league_allows_is_caught(self):
        """The check still has to be able to fail, or it is decoration."""
        report = _verify(
            self._stash(UNPLAYED, 3), expected_week=3, totals=_totals(BOARD_UNPLAYED)
        )
        assert not report.passed
        assert any("ir_within_limit" in failure for failure in report.failures)

    def test_an_empty_bench_spot_is_a_roster_state_not_a_parse_failure(self):
        """A player dropped and not yet replaced leaves a slot with no player id
        in it. That is thirteen active players and it is fine."""
        html = _drop_row(UNPLAYED, "33514")
        assert len(parse_roster(html).players) == 13
        assert _verify(html, expected_week=3, totals=_totals(BOARD_UNPLAYED)).passed

    def test_a_missing_starter_is_still_caught(self):
        """The bound got looser, so this is the check that has to hold the line:
        a truncated parse that loses a starter must still refuse."""
        report = _verify(
            _drop_row(UNPLAYED, "30977"),  # Josh Allen, the starting QB
            expected_week=3,
            totals=_totals(BOARD_UNPLAYED),
        )
        assert not report.passed
        assert any("starter_count" in f for f in report.failures)
        assert any("total_reconciles" in f for f in report.failures)


def _drop_row(html: str, yahoo_id: str) -> str:
    at = html.index(f'data-ys-playerid="{yahoo_id}"')
    start = html.rindex("<tr", 0, at)
    end = html.index("</tr>", at) + len("</tr>")
    return html[:start] + html[end:]


class TestTheWeekIsRecordedOnRealizedPointsNotProjections:
    """The gate that nearly made this job refuse every week forever.

    It used to feed the scoreboard's PROJECTED totals into ingest verification,
    where reconciliation demands agreement within 0.02. Nobody has ever seen a
    completed week's scoreboard, and Yahoo's projected figures demonstrably
    move — for week 3 the team page publishes (106.64, 100.49) while the
    scoreboard publishes (103.65, 105.43) for the same two teams, and 100.49
    matches neither week's number. Betting the job on one of them being frozen,
    at a two-cent tolerance, meant one wrong guess costing every week of the
    season.
    """

    def test_projections_disagreeing_with_the_scoreboard_does_not_block_a_write(self):
        board = parse_scoreboard(BOARD_PLAYED)
        projected = board.for_team("9").find("9").projected
        starters_project = sum(
            parse_projections(PLAYED)[p.yahoo_id] for p in parse_roster(PLAYED).starters
        )
        # The premise: these genuinely disagree, by far more than the tolerance.
        assert abs(starters_project - projected) > 1.0

        assert _why_not_scorable(board, _played(), 2, "9") is None

    def test_realized_points_that_disagree_do_block_it(self):
        """The check that replaced it has to be able to fail, or this trade was
        a loss. Our sum of realized points must reproduce the published score."""
        board = parse_scoreboard(BOARD_PLAYED.replace(f"{PLAYED_STARTER_TOTAL:.2f}", "121.00"))
        refusal = _why_not_scorable(board, _played(), 2, "9")
        assert refusal.reason == "unreconciled"
        assert "121.00" in refusal.detail

    def test_verification_still_reconciles_when_a_total_is_supplied(self):
        """The lineup jobs pass the team page's own totals and must keep failing
        on a dropped projection — skipping the check is for absent evidence, not
        for inconvenient evidence."""
        report = _verify(
            UNPLAYED, expected_week=3, totals=ParsedMatchup(published_totals=(999.0, 998.0))
        )
        assert not report.passed
        assert any("total_reconciles" in f for f in report.failures)


class TestAStarterLeftInThroughHisBye:
    """An ordinary manager mistake that used to make the week unscorable.

    Yahoo renders the same en dash for "no game this week" and "game not scored
    yet", so a bye starter read as pending and the job waited forever for a
    number that will never exist. If Yahoo instead prints 0.00, the starters
    reconcile short and the job blames its own parser — the exact wrong
    conclusion this codebase already has a meta-lesson about, reached from the
    opposite direction. The Bye Week column is what separates the two.
    """

    def _on_bye(self, html: str, yahoo_id: str, *, fan_pts: str) -> str:
        """Put one starter on bye in week 2, rendering Fan Pts as given."""
        at = html.index(f'data-ys-playerid="{yahoo_id}"')
        start = html.rindex("<tr", 0, at)
        end = html.index("</tr>", at) + len("</tr>")
        row = html[start:end]
        cells = re.findall(r"<td[^>]*>.*?</td>", row, re.S)
        index = next(
            i for i, c in enumerate(cells) if re.search(r'class="[^"]*\bpts\b', c.split(">", 1)[0])
        )
        fixed = row.replace(cells[index - 1], re.sub(r">\s*\d+\s*<", ">2<", cells[index - 1]), 1)
        fixed = fixed.replace(
            cells[index], re.sub(r">\s*[\d.–&#;]+\s*<", f">{fan_pts}<", cells[index]), 1
        )
        return html[:start] + fixed + html[end:]

    def test_the_bye_is_read_off_the_column_before_fan_points(self):
        points = parse_player_points(UNPLAYED)
        assert points["30977"].bye_week == 7  # Josh Allen, Buffalo
        assert points["100023"].bye_week == 9  # Steelers
        assert not points["30977"].on_bye(3)
        assert points["30977"].on_bye(7)

    def test_a_dash_for_a_bye_starter_does_not_stall_the_week(self):
        html = self._on_bye(PLAYED, "30977", fan_pts="&#8211;")
        snapshot = _snapshot(html, week=2, board_html=BOARD_PLAYED, totals=ParsedMatchup())
        assert [p.name for p in snapshot.bye_starters] == ["Josh Allen"]
        assert snapshot.unscored_starters == []
        # He scored nothing, so the team total drops by exactly his points.
        assert snapshot.actual_total == pytest.approx(PLAYED_STARTER_TOTAL - 28.44)

    def test_a_zero_for_a_bye_starter_is_not_blamed_on_the_parser(self):
        html = self._on_bye(PLAYED, "30977", fan_pts="0.00")
        snapshot = _snapshot(html, week=2, board_html=BOARD_PLAYED, totals=ParsedMatchup())
        assert snapshot.unscored_starters == []
        assert snapshot.actual_total == pytest.approx(PLAYED_STARTER_TOTAL - 28.44)

    def test_the_week_records_with_the_bye_starter_scored_zero(self, monkeypatch, tmp_path):
        html = self._on_bye(PLAYED, "30977", fan_pts="&#8211;")
        board_html = BOARD_PLAYED.replace(
            f"{PLAYED_STARTER_TOTAL:.2f}", f"{PLAYED_STARTER_TOTAL - 28.44:.2f}"
        )
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=html, board_html=board_html, sent=sent
        )
        assert run_week_outcomes(settings, week=2).status == "ok"

        outcome = Ledger(tmp_path).read("outcomes")[0]
        assert outcome["actual_points"]["30977"] == 0.0
        assert "30977" not in outcome["actually_played"]  # unknown, not asserted
        assert "Started through a bye" in sent.messages[-1][1]


class TestTheFirstScorecardDoesNotLibelTheModel:
    """The baseline is fitted on the sample it is scored against.

    With one week of fourteen players who all suited up, the observed base rate
    is 1.0 and its Brier is exactly 0.0 — unbeatable by construction. The
    verdict line would have told the user, on the very first scorecard, that the
    play-probability model is WORSE than the base rate. That is a statement
    about n, not about the model.
    """

    def _one_week(self, played: list[bool]) -> tuple[list[dict], list[dict]]:
        predictions = [
            {
                "week": 2,
                "player_id": str(i),
                "projection": 10.0,
                "play_probability": 0.95,
            }
            for i in range(len(played))
        ]
        outcomes = [
            {
                "week": 2,
                "actual_points": {str(i): 10.0 for i in range(len(played))},
                "actually_played": {str(i): p for i, p in enumerate(played)},
                "opponent_actual_total": 90.0,
            }
        ]
        return predictions, outcomes

    def test_a_week_where_everyone_played_yields_no_verdict(self):
        score = score_probabilities(*self._one_week([True] * 14))
        assert score.n == 14
        assert score.baseline_brier == 0.0
        assert not score.comparable
        assert "no verdict yet" in score.summary()
        assert "WORSE" not in score.summary()

    def test_a_week_where_nobody_played_also_yields_no_verdict(self):
        score = score_probabilities(*self._one_week([False] * 14))
        assert not score.comparable
        assert "WORSE" not in score.summary()

    def test_a_real_verdict_is_still_given_once_the_rate_varies(self):
        """The guard must not swallow a genuine result — if it did, the metric
        would be decoration."""
        score = score_probabilities(*self._one_week([True] * 11 + [False] * 3))
        assert score.comparable
        assert 0.0 < score.actual_rate < 1.0
        # Predicting 0.95 for a group that played 79% of the time is worse than
        # predicting 79%, and the summary should say so rather than hide it.
        assert not score.beats_baseline
        assert "WORSE than base rate" in score.summary()

    def test_nothing_scored_says_nothing_scored(self):
        assert score_probabilities([], []).summary() == "no scored predictions yet"


class TestATornLineDoesNotBrickTheLedger:
    """A container killed mid-append leaves a truncated final line.

    `has_outcome` is the first thing the outcome job calls, so a read that
    raises would crash the job before its idempotency check — on every
    subsequent run, permanently, for the one file whose whole purpose is to be
    readable later.
    """

    def _ledger_with_torn_tail(self, tmp_path):
        ledger = Ledger(tmp_path)
        for week in (2, 3):
            ledger.record_outcome(
                OutcomeRecord(
                    week=week,
                    actual_points={"30977": 28.44},
                    actually_played={"30977": True},
                    my_actual_total=104.34,
                    opponent_actual_total=88.20,
                )
            )
        path = tmp_path / "calibration" / "outcomes.jsonl"
        path.write_text(path.read_text() + '{"week": 4, "actual_poi')
        return ledger

    def test_intact_records_survive_a_truncated_final_line(self, tmp_path):
        ledger = self._ledger_with_torn_tail(tmp_path)
        assert [r["week"] for r in ledger.read("outcomes")] == [2, 3]

    def test_idempotency_still_works_over_a_damaged_file(self, tmp_path):
        ledger = self._ledger_with_torn_tail(tmp_path)
        assert ledger.has_outcome(2)
        assert not ledger.has_outcome(4)  # the torn line claimed week 4

    def test_the_job_can_still_record_after_damage(self, monkeypatch, tmp_path):
        self._ledger_with_torn_tail(tmp_path)
        (tmp_path / "calibration" / "outcomes.jsonl").write_text('{"week": 9, "trunc')
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        assert run_week_outcomes(settings, week=2).status == "ok"
        assert [r["week"] for r in Ledger(tmp_path).read("outcomes")] == [2]


class TestATieIsNotALoss:
    def test_the_scorecard_says_tie(self, monkeypatch, tmp_path):
        """Rare under fractional scoring, but reporting a draw as a defeat is
        the kind of small lie that costs trust in every other number beside it."""
        board_html = BOARD_PLAYED.replace(">88.20<", f">{PLAYED_STARTER_TOTAL:.2f}<")
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=board_html, sent=sent
        )
        assert run_week_outcomes(settings, week=2).status == "ok"
        title, _, _ = sent.messages[-1]
        assert "TIE" in title
        assert "LOSS" not in title

    # The other half of this finding — the season record carrying ties into
    # SeasonState — is handled upstream: the waiver job reads TeamRecord off the
    # team page and already passes ties=record.ties. Only the scorecard's own
    # verdict line was reporting a draw as a defeat.


class TestTheScorecardDoesNotClaimNothingHappened:
    def test_an_unscorable_week_is_reported_as_such(self):
        """"No changes recommended · nothing to score" was printed for a week
        where a change WAS recommended and simply could not be priced. That is a
        false statement in the one line that answers "is this worth running"."""
        decisions = [{"week": 2, "recommended_ids": ["a"], "current_ids": ["gone"]}]
        outcomes = [
            {
                "week": 2,
                "actual_points": {"a": 10.0},
                "actually_played": {},
                "opponent_actual_total": 90.0,
            }
        ]
        score = score_decisions(decisions, outcomes)
        assert score.changes_recommended == 0
        assert score.unscorable == 1
        assert "not scorable" in score.summary()
        assert "no changes recommended" not in score.summary()

    def test_a_genuinely_quiet_week_still_says_so(self):
        """The guard must not relabel every quiet week as a failure."""
        decisions = [{"week": 2, "recommended_ids": ["a"], "current_ids": ["a"]}]
        outcomes = [
            {
                "week": 2,
                "actual_points": {"a": 10.0},
                "actually_played": {},
                "opponent_actual_total": 90.0,
            }
        ]
        score = score_decisions(decisions, outcomes)
        assert score.unscorable == 0
        assert "no changes recommended" in score.summary()


class TestTheScoreboardRefusesToMixTeamsUp:
    def test_an_item_whose_links_disagree_with_its_ids_is_dropped(self):
        """The first line of defense, and it fires before the second can."""
        board = parse_scoreboard(BOARD_PLAYED.replace("mid1=2&mid2=3", "mid1=9&mid2=3", 1))
        assert len(board.matchups) == 4  # the inconsistent one is gone
        assert {t.team_id for t in board.teams}.isdisjoint({"2"})

    def test_a_team_appearing_twice_voids_the_whole_board(self):
        """Two matchups naming the same team means the item regex is matching
        across <li> boundaries, which would attribute one team's score to
        another. This module already has a scar from interleaved markup.

        Built so both the item's ids AND its name links say team 9, which is
        what it would look like if the boundary had genuinely been crossed —
        the cross-check above cannot see it, so the duplicate scan must.
        """
        doubled = BOARD_PLAYED.replace("mid1=2&mid2=3", "mid1=9&mid2=3", 1)
        doubled = doubled.replace('/f1/424242/2"', '/f1/424242/9"', 1)
        board = parse_scoreboard(doubled)
        assert board.matchups == []
        assert board.week == 2  # the week is still known; the pairings are not

    def test_a_clean_board_is_untouched(self):
        assert len(parse_scoreboard(BOARD_PLAYED).matchups) == 5


class TestDryRunDoesNotSuppressTheLedger:
    """BOT_DRY_RUN is about Yahoo, not about our own calibration file.

    This append used to be gated on BOT_DRY_RUN, which production sets to true.
    `writes_allowed` is `bot_enabled and not bot_dry_run`, and the project roadmap gates
    flipping `writes_allowed` on Stream D having scored real weeks — so scoring
    a week required clearing the very flag the scoring was supposed to gate. The
    ledger could never fill, and the gate could never be satisfied.

    The argument for the gate was that this is the only job appending to a file
    that cannot afterwards be corrected. It is not: `jobs/weekly.py:_record`
    appends predictions and decisions to the same append-only ledger, in
    production, every week, ungated. The engine recorded every belief it held
    and refused to record a single result.
    """

    def _dry(self, monkeypatch, tmp_path, sent):
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        return settings.model_copy(update={"bot_dry_run": True})

    def test_a_played_week_is_recorded_under_dry_run(self, monkeypatch, tmp_path):
        sent = _Sent(None)
        result = run_week_outcomes(self._dry(monkeypatch, tmp_path, sent), week=2)
        assert result.status == "ok"
        assert Ledger(tmp_path).has_outcome(2)

    def test_the_week_is_computed_and_reported(self, monkeypatch, tmp_path):
        sent = _Sent(None)
        run_week_outcomes(self._dry(monkeypatch, tmp_path, sent), week=2)
        title, body, _ = sent.messages[-1]
        assert "WIN" in title
        assert f"{PLAYED_STARTER_TOTAL:.2f}" in body

    def test_the_message_no_longer_disclaims_a_write_that_happened(
        self, monkeypatch, tmp_path
    ):
        """The old disclaimer would now be a lie, which is the worse failure."""
        sent = _Sent(None)
        run_week_outcomes(self._dry(monkeypatch, tmp_path, sent), week=2)
        title, body, _ = sent.messages[-1]
        assert "dry run" not in title
        assert "NOT written" not in body

    def test_idempotency_still_holds_under_dry_run(self, monkeypatch, tmp_path):
        """Removing the gate must not remove the protection that was real.

        The append-only ledger's actual hazard is a week written twice, which
        double-counts forever. That is `has_outcome`'s job and never was
        BOT_DRY_RUN's.
        """
        sent = _Sent(None)
        settings = self._dry(monkeypatch, tmp_path, sent)
        assert run_week_outcomes(settings, week=2).status == "ok"
        assert run_week_outcomes(settings, week=2).status == "already_recorded"
        assert len(Ledger(tmp_path).read("outcomes")) == 1


class TestTheSweep:
    """`outcomes_job` — the thing the scheduler actually calls.

    It had no tests at all, which is how `tuesday-outcomes` came to be the only
    scheduled job with no watchdog budget and the only reporting job that could
    finish without ever touching Telegram.
    """

    @pytest.fixture
    def wired(self, monkeypatch, tmp_path):
        """The sweep, pointed at a stub week function and a recording notifier."""
        import fantasy_bot.jobs.scheduler as sched

        sent = _Sent(None)
        settings = Settings(
            _env_file=None,
            data_dir=str(tmp_path),
            database_url=f"sqlite:///{tmp_path / 'sweep.db'}",
            bot_enabled=True,
            telegram_bot_token="stub",
            telegram_chat_id="stub",
        )
        SQLModel.metadata.create_all(get_engine(settings))
        monkeypatch.setattr(sched, "TelegramNotifier", lambda s: sent)
        monkeypatch.setattr(sched, "current_nfl_week", lambda s: 4)
        return SimpleNamespace(settings=settings, sent=sent, sched=sched, tmp_path=tmp_path)

    def _breadcrumb(self, settings) -> RunBreadcrumb:
        with Session(get_engine(settings)) as s:
            rows = list(s.exec(select(RunBreadcrumb)).all())
        (row,) = [r for r in rows if r.job == "tuesday-outcomes"]
        return row

    def test_a_sweep_with_nothing_to_do_still_says_so(self, wired, monkeypatch):
        """Silence is indistinguishable from a job that died before reporting."""
        monkeypatch.setattr(
            wired.sched,
            "run_week_outcomes",
            lambda s, *, week, in_progress=False: OutcomeResult("not_played", "", week=week),
        )
        wired.sched.outcomes_job(wired.settings)

        assert wired.sent.messages, "the sweep reported nothing at all"
        title, body, _ = wired.sent.messages[-1]
        assert "nothing new to score" in title
        assert "ledger is still empty" in body
        assert self._breadcrumb(wired.settings).status == "success"

    def test_it_does_not_double_report_a_week_that_announced_itself(
        self, wired, monkeypatch
    ):
        """One message per run, not one plus a redundant summary."""
        monkeypatch.setattr(
            wired.sched,
            "run_week_outcomes",
            lambda s, *, week, in_progress=False: OutcomeResult("ok", "", week=week, notified=True),
        )
        wired.sched.outcomes_job(wired.settings)
        assert not any("nothing new" in t for t, _, _ in wired.sent.messages)

    def test_a_week_that_scored_but_could_not_announce_is_not_called_nothing(
        self, wired, monkeypatch
    ):
        """The fallback message exists to prove the job ran. It must not lie.

        `recorded_unreported` leaves `announced` false, which used to be the
        only thing gating this message -- so the sweep would have followed a
        week it genuinely recorded with "found nothing to record". The one
        message written to reassure the user would have been the false one.
        """
        monkeypatch.setattr(
            wired.sched,
            "run_week_outcomes",
            lambda s, *, week, in_progress=False: OutcomeResult(
                "recorded_unreported", "telegram 502", week=week, notified=False
            ),
        )
        wired.sched.outcomes_job(wired.settings)

        assert not any("nothing new" in t for t, _, _ in wired.sent.messages)
        # And it still pages: the week is scored and the user was not told.
        crumb = self._breadcrumb(wired.settings)
        assert crumb.status == "failed"
        assert any("recorded_unreported" in e for e in crumb.errors)

    def test_a_week_before_the_schedule_starts_does_not_stop_the_sweep(
        self, wired, monkeypatch
    ):
        """This league's schedule starts at week 2, and that used to cost it
        everything.

        `no_such_week` broke the loop alongside `not_played`, so week 1 answered
        "not in this schedule", the sweep stopped, and week 2 was never
        attempted. Observed in production 2026-09-22: `stages: ["week-1"]`,
        `status: success`, ledger empty. It reported success and scored nothing,
        and would have done so every Tuesday for the rest of the season.

        The two statuses look alike and are opposite. `not_played` is about
        TIME and generalizes forward; `no_such_week` is about the SCHEDULE and
        says nothing about later weeks.
        """
        asked: list[int] = []

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            if week == 1:
                return OutcomeResult("no_such_week", "not in schedule", week=week)
            if week >= 4:
                return OutcomeResult("not_played", "", week=week)
            return OutcomeResult("ok", "", week=week, notified=True)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 5)

        wired.sched.outcomes_job(wired.settings)

        assert 2 in asked, f"week 2 was never attempted: {asked}"
        assert asked == [1, 2, 3, 4], f"unexpected sweep order: {asked}"
        # And it still stops at the first unplayed week rather than grinding
        # through the rest of the season.
        assert 5 not in asked
        assert self._breadcrumb(wired.settings).status == "success"

    def test_only_the_current_week_is_marked_in_progress(self, wired, monkeypatch):
        """A midweek catch-up must pass with the current week half-played, and
        must not excuse an earlier week that is somehow still unfinished."""
        flags: dict[int, bool] = {}

        def stub(s, *, week, in_progress=False):
            flags[week] = in_progress
            if in_progress:
                return OutcomeResult("in_progress", "games left", week=week)
            return OutcomeResult("ok", "", week=week, notified=True)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 3)
        monkeypatch.setattr(wired.sched, "current_week_may_be_final", lambda: True)

        wired.sched.outcomes_job(wired.settings)

        assert flags == {1: False, 2: False, 3: True}
        assert self._breadcrumb(wired.settings).status == "success"

    def test_the_current_week_is_not_even_read_thursday_to_monday(self, wired, monkeypatch):
        """A game in progress already shows points, so nothing on the page can
        prove the current week is over; a Sunday-night catch-up would otherwise
        write a half-played week into the append-only ledger."""
        asked: list[int] = []

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            return OutcomeResult("ok", "", week=week, notified=True)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 3)
        monkeypatch.setattr(
            wired.sched, "_pacific_now", lambda: datetime(2026, 10, 18, 21, 0, tzinfo=PACIFIC)
        )  # a Sunday night

        wired.sched.outcomes_job(wired.settings)

        assert asked == [1, 2]
        assert self._breadcrumb(wired.settings).status == "success"

    def test_the_current_week_is_read_on_tuesday(self, wired, monkeypatch):
        """The season's last week stays current after its Monday game."""
        asked: list[int] = []

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            return OutcomeResult("ok", "", week=week, notified=True)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 3)
        monkeypatch.setattr(
            wired.sched, "_pacific_now", lambda: datetime(2026, 10, 20, 6, 20, tzinfo=PACIFIC)
        )

        wired.sched.outcomes_job(wired.settings)

        assert asked == [1, 2, 3]

    def test_an_unplayed_week_still_stops_the_sweep(self, wired, monkeypatch):
        """The half that was right, kept honest. `not_played` DOES generalize:
        if this week has not happened, no later one has either, and each attempt
        costs two page fetches."""
        asked: list[int] = []

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            return OutcomeResult("not_played", "", week=week)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 5)

        wired.sched.outcomes_job(wired.settings)

        assert asked == [1], f"kept sweeping past an unplayed week: {asked}"

    def test_the_week_after_a_missing_one_is_actually_recorded(
        self, wired, monkeypatch
    ):
        """The end this exists for: a real week reaches the ledger and is
        announced, in a league whose first week is not week 1."""
        def stub(s, *, week, in_progress=False):
            if week == 1:
                return OutcomeResult("no_such_week", "not in schedule", week=week)
            if week == 2:
                return OutcomeResult("ok", "week 2 recorded", week=week, notified=True)
            return OutcomeResult("not_played", "", week=week)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        monkeypatch.setattr(wired.sched, "current_nfl_week", lambda s: 3)

        wired.sched.outcomes_job(wired.settings)

        crumb = self._breadcrumb(wired.settings)
        assert crumb.status == "success"
        assert "[2]" in crumb.detail, f"week 2 not reported as recorded: {crumb.detail}"
        # The week announced itself, so the "nothing new to score" fallback --
        # which is what the user actually received on 2026-09-22 -- must not fire.
        assert not any("nothing new" in t for t, _, _ in wired.sent.messages)

    def test_a_dead_telegram_token_fails_before_the_work(self, wired, monkeypatch):
        """AGENTS.md: validate the token ahead of the run, not after it.

        The inner per-week check is not reached on a Tuesday where every week is
        already recorded — which is most of them — so a token that died in
        October would first be noticed by the week it was needed to report.
        """
        called: list[int] = []

        def stub(s, *, week, in_progress=False):
            called.append(week)
            return OutcomeResult("ok", "", week=week)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        wired.sent.verify = lambda: SendResult(False, "getMe returned 401")

        wired.sched.outcomes_job(wired.settings)

        assert called == [], "the sweep ran with a token it could not report through"
        row = self._breadcrumb(wired.settings)
        assert row.status == "failed"
        assert "401" in row.detail

    def test_a_disabled_bot_never_touches_yahoo(self, wired, monkeypatch):
        """The week lookup is a page fetch and used to run before any check."""
        monkeypatch.setattr(
            wired.sched,
            "current_nfl_week",
            lambda s: pytest.fail("looked up the week with BOT_ENABLED false"),
        )
        wired.sched.outcomes_job(
            wired.settings.model_copy(update={"bot_enabled": False})
        )
        assert self._breadcrumb(wired.settings).last_stage == "disabled"

    def test_a_week_that_played_and_could_not_be_scored_pages(self, wired, monkeypatch):
        monkeypatch.setattr(
            wired.sched,
            "run_week_outcomes",
            lambda s, *, week, in_progress=False: OutcomeResult(
                "unreconciled", "totals disagree", week=week
            ),
        )
        wired.sched.outcomes_job(wired.settings)
        row = self._breadcrumb(wired.settings)
        assert row.status == "failed"
        assert "unreconciled" in row.detail

    def test_an_unclassified_status_fails_rather_than_passing_quietly(
        self, wired, monkeypatch
    ):
        """The allowlist shape, pinned.

        `dry_run` once landed on the failure side by nobody's intent. The lesson
        kept is the direction of the default: a status nobody classified must be
        visible, not silently benign.
        """
        monkeypatch.setattr(
            wired.sched,
            "run_week_outcomes",
            lambda s, *, week, in_progress=False: OutcomeResult("something_new", "", week=week),
        )
        wired.sched.outcomes_job(wired.settings)
        assert self._breadcrumb(wired.settings).status == "failed"

    def test_it_stops_sweeping_forward_at_the_first_unplayed_week(
        self, wired, monkeypatch
    ):
        """Every later week is in the same state and each costs two fetches."""
        asked: list[int] = []

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            return OutcomeResult("ok" if week < 3 else "not_played", "", week=week)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        wired.sched.outcomes_job(wired.settings)
        assert asked == [1, 2, 3]

    def test_weeks_already_in_the_ledger_are_not_refetched(self, wired, monkeypatch):
        asked: list[int] = []
        Ledger(wired.tmp_path).record_outcome(OutcomeRecord(2, {}, {}, 100.0, 90.0))

        def stub(s, *, week, in_progress=False):
            asked.append(week)
            return OutcomeResult("ok", "", week=week, notified=True)

        monkeypatch.setattr(wired.sched, "run_week_outcomes", stub)
        wired.sched.outcomes_job(wired.settings)
        assert 2 not in asked


class TestTheRoutineIsOnTheScorecard:
    """Ledger to Telegram, end to end.

    `score_overrides` being correct is worth nothing if its line never reaches
    the message. This is the seam where a metric quietly becomes decoration.
    """

    def _wire_with_overrides(self, monkeypatch, tmp_path, sent, *, used, prior):
        """A week's worth of routine overrides already in the ledger."""
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        roster = parse_roster(PLAYED)
        Ledger(tmp_path).record_predictions(
            [
                PredictionRecord(
                    week=2,
                    player_id=p.yahoo_id,
                    player_name=p.name,
                    position=p.position,
                    projection=10.0,
                    play_probability=used,
                    probability_source="routine",
                    routine_confidence="medium",
                    prior_probability=prior,
                )
                for p in roster.starters
            ]
        )
        return settings

    def test_a_routine_losing_to_the_prior_is_said_plainly(self, monkeypatch, tmp_path):
        """The starters here did play, and the routine said they would not."""
        sent = _Sent(None)
        settings = self._wire_with_overrides(
            monkeypatch, tmp_path, sent, used=0.2, prior=0.95
        )
        assert run_week_outcomes(settings, week=2).status == "ok"

        body = sent.messages[-1][1]
        assert "Routine" in body
        assert "WORSE than the prior" in body
        assert "worth switching off" in body

    def test_a_routine_beating_the_prior_is_not_editorialized(self, monkeypatch, tmp_path):
        sent = _Sent(None)
        settings = self._wire_with_overrides(
            monkeypatch, tmp_path, sent, used=0.99, prior=0.5
        )
        assert run_week_outcomes(settings, week=2).status == "ok"

        body = sent.messages[-1][1]
        assert "better than the prior" in body
        assert "worth switching off" not in body

    def test_no_overrides_means_no_line_at_all(self, monkeypatch, tmp_path):
        """A permanent "none yet" is a line the reader learns to skip, and this
        is the line that must be read on the week it turns bad."""
        sent = _Sent(None)
        settings = _wire(
            monkeypatch, tmp_path, team_html=PLAYED, board_html=BOARD_PLAYED, sent=sent
        )
        assert run_week_outcomes(settings, week=2).status == "ok"
        assert "Routine" not in sent.messages[-1][1]


class TestParticipationRequiresReadableStatColumns:
    def test_live_week3_participation_is_readable_despite_matching_points(self):
        page = (FIXTURES / "week3_participation_20261001.html").read_text()
        points = parse_player_points(page)
        assert len(points) == 14
        assert all(p.played is not None for p in points.values())
        assert {pid for pid, p in points.items() if not p.played} == {"40063", "34008"}
        assert all(p.played == (p.actual > 0) for p in points.values())

    @staticmethod
    def _change_stats(page, replacement, yahoo_id="42654"):
        from fantasy_bot.ingest import yahoo_html as parser

        for row in parser._split_rows(page):
            if f'data-ys-playerid="{yahoo_id}"' not in row:
                continue
            cells = parser._TD.findall(row)
            index = next(
                i
                for i, cell in enumerate(cells)
                if parser._PTS_CELL_CLASS.search(cell.split(">", 1)[0])
            )
            changed = row
            for cell in cells[index + 2 :]:
                if not parser._SPACER_CELL.search(cell.split(">", 1)[0]) and not parser._cell_text(
                    cell
                ).endswith("%"):
                    changed = changed.replace(cell, replacement, 1)
            return page.replace(row, changed)
        raise AssertionError("fixture must contain the bench player")

    def test_inactive_players_do_not_make_a_readable_week_degenerate(self, monkeypatch, tmp_path):
        # A scored bench player can legitimately be inactive with dash cells.
        page = self._change_stats(PLAYED, "<td>-</td>")
        points = parse_player_points(page)
        assert points["42654"].played is False
        sent = _Sent(None)
        settings = _wire(monkeypatch, tmp_path, team_html=page, board_html=BOARD_PLAYED, sent=sent)
        assert run_week_outcomes(settings, week=2).status == "ok"
        assert Ledger(tmp_path).has_outcome(2)
        assert run_week_outcomes(settings, week=2).status == "already_recorded"

    @pytest.mark.parametrize("replacement", ["", "<td>unreadable</td>"])
    @pytest.mark.parametrize("yahoo_id", ["42654", "30977"])
    def test_missing_or_malformed_stats_refuse_the_append(
        self, monkeypatch, tmp_path, replacement, yahoo_id
    ):
        page = self._change_stats(PLAYED, replacement, yahoo_id)
        assert parse_player_points(page)[yahoo_id].played is None
        sent = _Sent(None)
        settings = _wire(monkeypatch, tmp_path, team_html=page, board_html=BOARD_PLAYED, sent=sent)
        assert run_week_outcomes(settings, week=2).status == "unreadable_participation"
        assert not Ledger(tmp_path).has_outcome(2)
        assert sent.messages[-1][0] == "Week 2 results not recorded"


class TestYahooMarkupDriftOn20260922:
    """Two renderings that changed under a working parser, found the same morning.

    Both were caught by running the outcome sweep against the real league for
    the first time, and neither was visible from the fixtures — the fixtures
    were captured on 2026-09-14, when the team sat mid-table in an unplayed
    week, which is precisely the state that renders the OLD markup.
    """

    # Verbatim from /f1/424242?matchup_week=2&module=matchups on 2026-09-22.
    # The record div used to carry the record and nothing else.
    LIVE_MATCHUP = (
        "data-target='/f1/424242/matchup?week=2&mid1=9&mid2=5'>"
        "<div class='Fz-sm'>"
        '<a class="F-link" href="https://football.fantasysports.yahoo.com/f1/424242/9">'
        "Lazy Sunday Legends</a></div>"
        "<div class='Fz-xxs F-shade'>1-0-0 | 1st</div>"
        "<div class='Fz-lg Fw-b'>136.52</div>"
        "<div class='F-shade '>115.45</div>"
        "<div class='Fz-sm'>"
        '<a class="F-link" href="https://football.fantasysports.yahoo.com/f1/424242/5">'
        "Fourth Down Frenzy</a></div>"
        "<div class='Fz-xxs F-shade'>0-1-0 | 8th</div>"
        "<div class='Fz-lg Fw-b'>86.68</div>"
        "<div class='F-shade '>104.10</div>"
        "</li>"
    )

    def test_a_record_with_a_standing_appended_still_parses(self):
        """`1-0-0 | 1st`. Requiring the div to end after the W-L-T dropped all
        five matchups in a ten-team league, and an empty board is
        indistinguishable from an unplayed week -- so the sweep reported
        `not_played` for a week that had been played and stopped there."""
        board = parse_scoreboard(self.LIVE_MATCHUP)

        assert len(board.matchups) == 1, "the live matchup markup was dropped"
        mine = board.matchups[0].find("9")
        assert mine is not None
        assert mine.team_name == "Lazy Sunday Legends"
        assert mine.record == "1-0-0"
        assert mine.actual == pytest.approx(136.52)
        assert mine.projected == pytest.approx(115.45)
        assert board.any_points_scored

    def test_the_old_rendering_still_parses_too(self):
        """The fixtures are the 2026-09-14 capture and must keep working."""
        assert len(parse_scoreboard(BOARD_PLAYED).matchups) == 5
        assert len(parse_scoreboard(BOARD_UNPLAYED).matchups) == 5

    def test_a_past_week_page_states_its_week_without_game_data(self):
        """Yahoo emits the `gameData` config object only for the CURRENT week.

        Measured 2026-09-22: `?week=3` carries it, `?week=2` has no gameData
        anywhere on the page. Since every week the outcome sweep scores is a
        past one, `gameData` alone could never confirm the week for any page
        this is actually asked about.
        """
        past_week_page = (
            "<html><body>"
            "<a href='/f1/424242/matchup?week=2&mid1=9&mid2=5'>Matchup</a>"
            "<a href='/f1/424242/matchup?week=2'>View</a>"
            "</body></html>"
        )
        assert "gameData" not in past_week_page
        assert parse_page_week(past_week_page) == 2

    def test_game_data_wins_when_both_are_present(self):
        """Yahoo's own config object is the more direct statement."""
        both = (
            'gameData: {"gameCode":"nfl","week":"3","end":"17"}'
            "<a href='/f1/424242/matchup?week=3'>Matchup</a>"
        )
        assert parse_page_week(both) == 3

    def test_the_marker_reads_the_rendered_week(self):
        """The whole reason this check exists: asking for week 1 in a league
        that starts at week 2 returns week 2's page with no error of any kind.

        The previous version of this asserted "must not echo the request" —
        which `parse_page_week` cannot do, because it is handed HTML and never
        sees the requested week at all. The assertion read as coverage of the
        silent fallback and could not fail for that reason. What IS testable
        here is that the marker is read rather than defaulted; the fallback
        itself is covered end to end by the sweep tests, which do control the
        requested week.
        """
        rendered_two = "<a href='/f1/424242/matchup?week=2&mid1=9&mid2=5'>Matchup</a>"
        assert parse_page_week(rendered_two) == 2

    def test_a_week_selector_link_is_not_read_as_the_rendered_week(self):
        """A team page carries navigation to every other week of the season.
        Only this team's OWN matchup link carries `mid1`, and reading a
        selector link instead would put one week's numbers under another
        week's number in an append-only ledger."""
        nav_only = (
            "<a href='/f1/424242/matchup?week=7'>Week 7</a>"
            "<a href='/f1/424242/matchup?week=8'>Week 8</a>"
        )
        assert parse_page_week(nav_only) is None

    def test_the_own_matchup_link_wins_over_selector_links(self):
        selector_and_own = (
            "<a href='/f1/424242/matchup?week=7'>Week 7</a>"
            "<a href='/f1/424242/matchup?week=2&mid1=9&mid2=5'>Matchup</a>"
        )
        assert parse_page_week(selector_and_own) == 2

    def test_a_page_claiming_two_different_weeks_is_refused(self):
        """None means "cannot confirm". The ledger is append-only, so a week
        recorded under the wrong number cannot be revised out."""
        conflicted = (
            "<a href='/f1/424242/matchup?week=2'>A</a>"
            "<a href='/f1/424242/matchup?week=3'>B</a>"
        )
        assert parse_page_week(conflicted) is None

    def test_a_page_stating_no_week_at_all_is_still_none(self):
        assert parse_page_week("<html><body>nothing</body></html>") is None
