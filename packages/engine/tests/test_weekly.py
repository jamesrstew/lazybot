"""End-to-end weekly decision tests.

The comparison that matters is against a NAIVE lineup — raw projections with no
injury discount — because that is what Yahoo's optimizer and a human reading the
app would both start. Comparing against our own availability-weighted optimum
would hide the edge inside the baseline.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import SecretStr

from fantasy_bot.decide.weekly import PlayerWeek, decide_week, to_action
from fantasy_bot.execute.executor import ActionKind
from fantasy_bot.projections.availability import Designation, Practice

SLOTS = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "W/R/T"]


def healthy_roster(extra: list[PlayerWeek] | None = None) -> list[PlayerWeek]:
    """A roster whose current Yahoo lineup is already the optimal one.

    `currently_starting` matters: it is the baseline the decision is stated
    against, so a fixture that leaves it unset would report every optimal
    lineup as a change.
    """
    roster = [
        PlayerWeek("qb1", "QB One", "QB", 21.5, currently_starting=True),
        PlayerWeek("rb1", "RB One", "RB", 17.2, currently_starting=True),
        PlayerWeek("rb2", "RB Two", "RB", 12.0, currently_starting=True),
        PlayerWeek("wr1", "WR One", "WR", 16.8, currently_starting=True),
        PlayerWeek("wr2", "WR Two", "WR", 12.1, currently_starting=True),
        PlayerWeek("wr3", "WR Three", "WR", 10.3, currently_starting=True),
        PlayerWeek("te1", "TE One", "TE", 9.6, currently_starting=True),
        PlayerWeek("rb3", "RB Three", "RB", 9.4, currently_starting=True),
        PlayerWeek("wr4", "WR Four", "WR", 8.9),
    ]
    return roster + (extra or [])


class TestAvailabilityDrivesTheDecision:
    def test_doubtful_starter_is_benched(self):
        roster = healthy_roster()
        # Yahoo currently has the doubtful TE starting; our TE1 is benched.
        for p in roster:
            if p.player_id == "te1":
                roster[roster.index(p)] = PlayerWeek("te1", "TE One", "TE", 9.6)
                break
        roster.append(
            PlayerWeek(
                "teD", "Doubtful TE", "TE", 14.0,
                designation=Designation.DOUBTFUL, currently_starting=True,
            )
        )
        d = decide_week(week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1)
        # Projects highest at TE by a wide margin, and is still benched.
        assert "teD" not in d.lineup.player_ids()
        assert "teD" in d.current_player_ids  # the naive lineup would have started him

    def test_dnp_questionable_stud_is_benched_for_a_healthy_lesser_player(self):
        roster = healthy_roster()
        for p in list(roster):
            if p.player_id == "rb3":
                roster[roster.index(p)] = PlayerWeek("rb3", "RB Three", "RB", 9.4)
                break
        roster.append(
            PlayerWeek(
                "studQ", "Stud RB", "RB", 16.0,
                designation=Designation.QUESTIONABLE, practice=Practice.DNP,
                currently_starting=True,
            )
        )
        d = decide_week(week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1)
        assert "studQ" not in d.lineup.player_ids()
        assert d.gain_vs_current > 0.0

    def test_a_questionable_player_who_practiced_fully_still_starts(self):
        """85.5% to play. Benching him would be the opposite error, and one a
        naive 'avoid all injury tags' rule would make."""
        roster = healthy_roster()
        roster.append(
            PlayerWeek(
                "q", "Questionable Stud", "RB", 18.0,
                designation=Designation.QUESTIONABLE, practice=Practice.FULL,
            )
        )
        d = decide_week(week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1)
        assert "q" in d.lineup.player_ids()

    def test_bye_week_players_never_start(self):
        roster = healthy_roster()
        roster.append(PlayerWeek("bye", "Bye Stud", "WR", 22.0, on_bye=True))
        d = decide_week(week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1)
        assert "bye" not in d.lineup.player_ids()
        assert any("bye" in n.lower() for n in d.notes)


class TestHealthyRosterIsLeftAlone:
    def test_no_changes_when_everyone_is_healthy(self):
        d = decide_week(
            week=3, slots=SLOTS, roster=healthy_roster(), opponent_projection=104.0, seed=1
        )
        benched, started = d.changes_vs_current()
        assert not benched and not started
        assert "already optimal" in d.summary().lower()

    def test_never_worse_than_naive(self):
        """Hill climbing starts from an optimum and only accepts improvements."""
        for opp in (80.0, 104.0, 130.0):
            d = decide_week(
                week=3, slots=SLOTS, roster=healthy_roster(), opponent_projection=opp, seed=1
            )
            assert d.gain_vs_current >= -1e-9


class TestMessage:
    def _decision(self):
        roster = healthy_roster()
        for p in list(roster):
            if p.player_id == "rb3":
                roster[roster.index(p)] = PlayerWeek("rb3", "RB Three", "RB", 9.4)
                break
        roster.append(
            PlayerWeek(
                "studQ", "Stud RB", "RB", 16.0,
                designation=Designation.QUESTIONABLE, practice=Practice.DNP,
                currently_starting=True,
            )
        )
        return decide_week(
            week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1
        )

    def test_summary_names_both_sides(self):
        s = self._decision().summary()
        assert "BENCH:" in s and "START:" in s
        assert "Stud RB" in s

    def test_rationale_explains_why_yahoo_disagrees(self):
        """The user is looking at Yahoo showing 16.0. The message has to account
        for that or it reads as the bot being wrong."""
        r = self._decision().rationale()
        assert "51% to play" in r
        assert "Yahoo shows the full number" in r

    def test_rationale_flags_missing_scouting_input(self):
        assert "numbers only" in self._decision().rationale()


class TestAction:
    def test_packages_a_lineup_action(self):
        d = decide_week(
            week=3, slots=SLOTS, roster=healthy_roster(), opponent_projection=104.0, seed=1
        )
        a = to_action(d, league_key="461.l.424242")
        assert a.kind is ActionKind.SET_LINEUP
        assert a.week == 3
        assert len(a.payload["slots"]) == len(SLOTS)

    def test_idempotency_key_is_stable_for_the_same_lineup(self):
        """A retry or redeploy mid-job must not submit twice."""
        roster = healthy_roster()
        keys = {
            to_action(
                decide_week(
                    week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1
                ),
                league_key="L",
            ).idempotency_key
            for _ in range(3)
        }
        assert len(keys) == 1

    def test_idempotency_key_survives_a_process_restart(self):
        """The test above cannot catch the bug this one exists for.

        `to_action` used `abs(hash(digest))`. CPython salts str hashing per
        process, so the key changed on every restart — precisely the redeploy
        case D3 promises to defend against. Computing all the keys inside one
        interpreter, as the test above does, hides it completely: the salt is
        fixed for the life of a process.

        So this forks. Two interpreters with deliberately different
        PYTHONHASHSEED values must agree.
        """
        script = (
            "from fantasy_bot.decide.weekly import PlayerWeek, decide_week, to_action\n"
            "roster = [\n"
            "    PlayerWeek('qb1', 'QB One', 'QB', 21.5, currently_starting=True),\n"
            "    PlayerWeek('rb1', 'RB One', 'RB', 17.2, currently_starting=True),\n"
            "    PlayerWeek('wr1', 'WR One', 'WR', 16.8, currently_starting=True),\n"
            "]\n"
            "d = decide_week(week=3, slots=['QB', 'RB', 'WR'], roster=roster,\n"
            "                opponent_projection=104.0, seed=1)\n"
            "print(to_action(d, league_key='L').idempotency_key)\n"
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
            # structlog also writes to stdout; the key is the final line.
            keys.add(result.stdout.strip().splitlines()[-1])

        assert len(keys) == 1, f"key is not stable across processes: {keys}"

    def test_idempotency_key_changes_when_the_lineup_changes(self):
        base = to_action(
            decide_week(
                week=3, slots=SLOTS, roster=healthy_roster(), opponent_projection=104.0, seed=1
            ),
            league_key="L",
        ).idempotency_key
        hurt = healthy_roster()
        hurt[1] = PlayerWeek("rb1", "RB One", "RB", 17.2, designation=Designation.OUT)
        changed = to_action(
            decide_week(week=3, slots=SLOTS, roster=hurt, opponent_projection=104.0, seed=1),
            league_key="L",
        ).idempotency_key
        assert base != changed


class TestRoutineOverride:
    def test_a_routine_can_override_the_measured_prior(self):
        roster = healthy_roster()
        roster.append(
            PlayerWeek(
                "q", "Stud RB", "RB", 18.0,
                designation=Designation.QUESTIONABLE, practice=Practice.FULL,
                play_probability_override=0.10,  # beat writer says he is a decoy
            )
        )
        d = decide_week(week=3, slots=SLOTS, roster=roster, opponent_projection=104.0, seed=1)
        assert "q" not in d.lineup.player_ids()

    def test_override_is_clamped_and_blended_not_substituted(self):
        """An out-of-range override is clamped, then blended with the prior
        rather than replacing it, so it can never pin availability to an
        arbitrary value."""
        p = PlayerWeek("x", "X", "RB", 10.0, play_probability_override=5.0)
        assert 0.9 < p.availability() <= 1.0

    def test_a_low_confidence_override_barely_moves_the_prior(self):
        healthy = PlayerWeek("x", "X", "RB", 10.0)
        doubted = PlayerWeek(
            "x", "X", "RB", 10.0,
            play_probability_override=0.0, override_confidence="low",
        )
        # Moves, but only a quarter of the way -- the base rate keeps its vote.
        assert doubted.availability() == pytest.approx(healthy.availability() * 0.75, abs=0.02)

    def test_override_shift_is_reported_for_calibration(self):
        p = PlayerWeek(
            "x", "X", "RB", 10.0,
            designation=Designation.QUESTIONABLE, practice=Practice.DNP,
            play_probability_override=0.10, override_confidence="high",
        )
        assert p.availability_shift() == pytest.approx(-0.307, abs=0.01)
        assert PlayerWeek("y", "Y", "RB", 10.0).availability_shift() == 0.0


# ---------------------------------------------------------------------------
# Stream C1: the job routed through an Executor
# ---------------------------------------------------------------------------
#
# The point of C1 is that it changes nothing the user can see while changing
# everything behind him, so the tests split the same way: one class pins the
# message exactly as it was, the next pins the row now written behind it. A
# change to either alone is a bug.


class FakeSendResult:
    def __init__(self) -> None:
        self.delivered = True
        self.detail = ""


class RecordingNotifier:
    """Stands in for TelegramNotifier, keeping every call with its level.

    `delivered` is settable because a send that reports failure is a real state
    the real notifier returns rather than raises, and the job has to act on it.
    """

    def __init__(self, *_args, **_kwargs) -> None:
        self.sent: list[tuple[str, str, object]] = []
        self.delivered = True

    def verify(self):
        return FakeSendResult()

    def send(self, title: str, body: str, level=None):
        self.sent.append((title, body, level))
        result = FakeSendResult()
        result.delivered = self.delivered
        return result


def _snapshot(*, doubtful: bool = False):
    """A verified roster covering the real slot list, with a live matchup."""
    from fantasy_bot.ingest.verify import VerificationReport
    from fantasy_bot.ingest.yahoo_fetch import TeamSnapshot
    from fantasy_bot.ingest.yahoo_html import ParsedMatchup, ParsedPlayer

    rows = [
        ("qb1", "QB One", "QB", 21.5),
        ("rb1", "RB One", "RB", 17.2),
        ("rb2", "RB Two", "RB", 12.0),
        ("wr1", "WR One", "WR", 16.8),
        ("wr2", "WR Two", "WR", 12.1),
        ("te1", "TE One", "TE", 9.6),
        ("flex", "Flex One", "W/R/T", 10.4),
        ("k1", "K One", "K", 8.2),
        ("def1", "DEF One", "DEF", 7.1),
        # Below the flex he would replace, so the quiet week really is quiet.
        # A bench player projecting above a starter makes every run a "lineup
        # change" and hides the no-change branch entirely.
        ("bn1", "Bench WR", "BN", 6.9),
    ]
    players = [
        ParsedPlayer(
            pid,
            name,
            slot,
            "SF",
            "WR" if slot in ("BN", "W/R/T") else slot,
            # A doubtful starter is what turns the decision into a CHANGE, which
            # is the branch that produces a different decision hash.
            injury="Doubtful" if (doubtful and pid == "wr2") else "",
        )
        for pid, name, slot, _ in rows
    ]
    return TeamSnapshot(
        team_id="9",
        team_name="Lazy Sunday Legends",
        league_name="Couch Potato League",
        players=players,
        projections={r[0]: r[3] for r in rows},
        matchup=ParsedMatchup(published_totals=(114.9, 103.5)),
        report=VerificationReport(checks_run=4),
    )


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """Settings, a live schema, and every Yahoo edge replaced by a fixture."""
    from sqlmodel import SQLModel

    from fantasy_bot.config import Settings
    from fantasy_bot.db import get_engine
    from fantasy_bot.jobs import weekly as job

    settings = Settings(
        _env_file=None,
        bot_enabled=True,
        data_dir=str(tmp_path),
        database_url=f"sqlite:///{tmp_path / 'weekly.db'}",
        yahoo_league_id="424242",
        yahoo_team_id="9",
        yahoo_team_name="Lazy Sunday Legends",
        veto_token_secret="test-veto-secret",
    )
    SQLModel.metadata.create_all(get_engine(settings))

    notifier = RecordingNotifier()
    monkeypatch.setattr(job, "TelegramNotifier", lambda *_a, **_k: notifier)
    monkeypatch.setattr(
        job, "SessionStore", lambda *_a, **_k: type("S", (), {"load": lambda self: object()})()
    )
    monkeypatch.setattr(job, "check_session", lambda *_a, **_k: (True, ""))

    state = {"doubtful": False}
    monkeypatch.setattr(job, "fetch_team", lambda **_k: _snapshot(doubtful=state["doubtful"]))
    return settings, notifier, state


def _proposals(settings):
    from sqlmodel import Session, select

    from fantasy_bot.db import get_engine
    from fantasy_bot.db.models import ProposedAction

    with Session(get_engine(settings)) as s:
        return list(s.exec(select(ProposedAction).order_by(ProposedAction.id)).all())


class TestTheMessageIsUnchanged:
    """The decision text the user reads, which the pipeline must not rewrite.

    C1 routed this through AdvisoryExecutor, and doing that without the message
    hook would have substituted `advisory.render`'s text — different title, no
    lineup table, no comparison against the current lineup. He would not read
    that as a regression; he would read it as a different bot.

    Stream B adds a veto lead and a kill link AROUND this text, which is a
    deliberate change and is covered in `TestTheProposalCarriesAKillLink`. What
    these tests pin is that the decision itself still reads the same inside it.
    """

    def test_one_message_at_info_level(self, wired):
        from fantasy_bot.jobs.weekly import run_weekly_lineup
        from fantasy_bot.notify.telegram import Level

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2)

        assert len(notifier.sent) == 1
        title, _body, level = notifier.sent[0]
        assert title == "Week 2 — no lineup change needed"
        # send()'s own default is Level.INFO, so None here is the same wire call
        # the job used to make explicitly.
        assert level in (None, Level.INFO)

    def test_the_body_still_carries_the_lineup_and_the_disclaimer(self, wired):
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2)
        _title, body, _level = notifier.sent[0]

        assert "Starting lineup:" in body
        assert "QB One" in body
        assert "your current lineup projects" in body
        assert "Advisory only" in body

    def test_a_change_week_still_reads_as_a_change(self, wired):
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, state = wired
        state["doubtful"] = True
        run_weekly_lineup(settings, week=2)
        assert notifier.sent[0][0] == "Week 2 — lineup change"


class TestTheDecisionIsProposedBeforeItIsSent:
    def test_a_run_leaves_a_pending_proposal(self, wired):
        """D4, exercised end to end for the first time. `pending` and not
        `executed`: nothing reached Yahoo, and a row claiming otherwise is the
        failure this project rates worst."""
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.jobs.weekly import league_key, run_weekly_lineup

        settings, _notifier, _ = wired
        result = run_weekly_lineup(settings, week=2)

        (row,) = _proposals(settings)
        assert row.status == ActionStatus.PENDING
        assert row.kind == "set_lineup"
        assert row.week == 2
        assert row.league_key == league_key(settings)
        assert row.decision_hash
        assert result.proposal_id == row.id

    def test_the_row_carries_the_lineup_that_was_recommended(self, wired):
        from fantasy_bot.jobs.weekly import SLOTS, run_weekly_lineup

        settings, _notifier, _ = wired
        run_weekly_lineup(settings, week=2)

        (row,) = _proposals(settings)
        assert len(row.payload["slots"]) == len(SLOTS)
        assert row.summary

    def test_two_runs_reaching_the_same_lineup_write_one_row(self, wired):
        """The Friday job and the Sunday sweep on a quiet week. D3: one row.

        The message still goes out both times — silence is indistinguishable
        from a dead bot, and suppressing the Sunday alert would be a behavior
        change hiding inside an idempotency fix.
        """
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2)
        run_weekly_lineup(settings, week=2)

        assert len(_proposals(settings)) == 1
        assert len(notifier.sent) == 2

    def test_a_changed_lineup_supersedes_the_open_proposal(self, wired):
        """Friday's proposal is still open when Sunday's injury report lands.

        The case a plain `ON CONFLICT DO NOTHING` gets wrong: different hash,
        open row, and the one-open-per-kind index rejects the insert.
        """
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, _notifier, state = wired
        run_weekly_lineup(settings, week=2)
        state["doubtful"] = True
        run_weekly_lineup(settings, week=2)

        friday, sunday = _proposals(settings)
        assert friday.status == ActionStatus.SUPERSEDED
        assert sunday.status == ActionStatus.PENDING
        assert friday.decision_hash != sunday.decision_hash

    def test_the_executor_is_injectable_and_is_handed_the_action(self, wired):
        """C2 swaps AdvisoryExecutor for SessionWriteExecutor here and nothing
        else moves. Testing the seam now is what makes that a one-line change."""
        from fantasy_bot.execute.executor import (
            ActionKind,
            ExecutionResult,
            Executor,
            Outcome,
        )
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        seen = []

        class Capturing(Executor):
            name = "capturing"
            is_autonomous = False

            def execute(self, action):
                seen.append(action)
                return ExecutionResult(action, Outcome.INSTRUCTED, "captured")

        run_weekly_lineup(settings, week=2, executor=Capturing())

        assert len(seen) == 1
        assert seen[0].kind is ActionKind.SET_LINEUP
        assert seen[0].week == 2
        assert notifier.sent == [], "the injected executor owns delivery"
        assert len(_proposals(settings)) == 1


class TestADeadDatabaseStillSetsTheLineup:
    def test_the_recommendation_goes_out_when_nothing_can_be_persisted(self, wired, monkeypatch):
        """The rule this exists to protect: a Postgres outage costs the audit
        row, never the lineup. Failing the job here would turn an observability
        problem into a missed Sunday."""
        from fantasy_bot.execute import proposals
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired

        def explode(*_args, **_kwargs):
            raise RuntimeError("postgres is down")

        monkeypatch.setattr(proposals, "session_scope", explode)

        result = run_weekly_lineup(settings, week=2)

        assert result.status == "ok"
        assert result.notified is True
        assert result.proposal_id is None
        assert len(notifier.sent) == 1
        assert "Starting lineup:" in notifier.sent[0][1]


class TestAnUndeliveredInstructionIsNotReportedAsOk:
    def test_a_failed_send_is_reported_and_marks_the_row_failed(self, wired):
        """A dropped alert used to return JobResult("ok", notified=True), so the
        breadcrumb — and so the watchdog — recorded that the user had been advised
        when he had not. The same class of lie as reporting a recommendation as
        executed, one step earlier in the chain."""
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.execute.executor import ExecutionResult, Executor, Outcome
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, _notifier, _ = wired

        class Dead(Executor):
            name = "dead"
            is_autonomous = False

            def execute(self, action):
                return ExecutionResult(action, Outcome.FAILED, "notify failed: telegram down")

        result = run_weekly_lineup(settings, week=2, executor=Dead())

        assert result.status == "error"
        assert result.notified is False

        (row,) = _proposals(settings)
        # `failed` is re-proposable, so the next run gets a fresh attempt at an
        # alert instead of colliding with a pending row nobody ever saw.
        assert row.status == ActionStatus.FAILED
        assert "telegram down" in row.error


class TestTheProposalCarriesAKillLink:
    """Stream B's visible change: the decision is announced before it happens.

    Under autonomy this message is the only thing standing between a decision
    and a Yahoo write, so its contents are a safety property, not copy.
    """

    def test_the_alert_carries_a_working_veto_url(self, wired):
        from fantasy_bot.execute.veto_token import verify_veto_token
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2)

        _title, body, _level = notifier.sent[0]
        assert "/veto/" in body

        token = body.split("/veto/")[1].strip().split()[0]
        claim = verify_veto_token(token, settings=settings)
        assert claim is not None
        # It names the row this run actually queued, not just any row.
        assert claim.row_id == _proposals(settings)[0].id

    def test_the_alert_says_when_it_will_act(self, wired):
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        run_weekly_lineup(settings, week=2)
        _title, body, _level = notifier.sent[0]
        assert "unless you stop it" in body or "will send you this instruction" in body

    def test_it_says_so_plainly_when_no_kill_link_can_be_issued(self, wired):
        """An unset VETO_TOKEN_SECRET must not produce a message that merely
        lacks a link — it has to say the kill switch is unavailable, or the user
        reads a proposal he believes he could stop."""
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        # SecretStr, not "": model_copy skips validation, and a bare str here
        # would test a shape config can never produce.
        blank = settings.model_copy(update={"veto_token_secret": SecretStr("")})
        run_weekly_lineup(blank, week=2)

        _title, body, _level = notifier.sent[0]
        assert "NO KILL LINK" in body

    def test_an_undelivered_proposal_fails_the_row_so_nothing_fires_unannounced(self, wired):
        """The worker executes on the deadline whether or not the alert landed.

        So an undelivered proposal is not merely a missing message: it is a move
        about to be made with no veto window at all. The row is failed instead.
        """
        from fantasy_bot.db.models import ActionStatus
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        notifier.delivered = False
        result = run_weekly_lineup(settings, week=2)

        assert result.status == "error"
        assert _proposals(settings)[0].status == ActionStatus.FAILED.value


class TestTheVetoWindowIsChosenPerJob:
    def test_the_sunday_sweep_gets_a_shorter_window_than_friday(self, wired):
        """Not one constant: the sweep runs at 9:30 AM PT against a ~10:00 lock.

        A two-hour window there would be clamped to the deadline by `propose`,
        which silently turns the veto window into no window at all — the alert
        and the write would go out in the same minute.
        """
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, _notifier, _ = wired
        run_weekly_lineup(settings, week=2, job_id="friday-lineup")
        friday = _proposals(settings)[0]

        run_weekly_lineup(settings, week=3, job_id="sunday-sweep")
        sunday = [p for p in _proposals(settings) if p.week == 3][0]

        friday_window = friday.execute_at - friday.created_at
        sunday_window = sunday.execute_at - sunday.created_at
        assert sunday_window < friday_window


    def test_the_thursday_run_expires_before_thursdays_kickoff_not_sundays(self, wired):
        """The Thursday job decides Thursday's players. With Sunday's deadline, a
        row that missed its window would fire after they had locked."""
        from fantasy_bot.jobs.locks import next_lock, next_thursday_lock
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, _notifier, _ = wired
        run_weekly_lineup(settings, week=2, job_id="thursday-lineup")
        row = _proposals(settings)[0]
        # SQLite hands timestamps back naive; they were written as UTC.
        created, deadline = (t.replace(tzinfo=UTC) for t in (row.created_at, row.deadline))

        assert deadline == next_thursday_lock(created)
        assert row.execute_at <= row.deadline
        assert row.execute_at - row.created_at <= timedelta(
            minutes=settings.veto_window_minutes_thursday
        )

        run_weekly_lineup(settings, week=3, job_id="friday-lineup")
        friday = [p for p in _proposals(settings) if p.week == 3][0]
        assert friday.deadline.replace(tzinfo=UTC) == next_lock(
            friday.created_at.replace(tzinfo=UTC)
        )

    def test_execution_stops_short_of_the_deadline(self, wired, monkeypatch):
        """The worker expires overdue rows BEFORE it claims due ones, so a row
        whose execute_at equals its deadline is expired, not executed. A
        deadline inside the window must leave a margin."""
        import fantasy_bot.jobs.weekly as weekly
        from fantasy_bot.jobs.weekly import LINEUP_EXECUTE_MARGIN, run_weekly_lineup

        soon = datetime.now(UTC) + timedelta(minutes=10)
        monkeypatch.setattr(weekly, "_deadline", lambda job_id, now: soon)
        settings, _notifier, _ = wired
        run_weekly_lineup(settings, week=2, job_id="friday-lineup")
        row = _proposals(settings)[0]
        assert row.execute_at.replace(tzinfo=UTC) == soon - LINEUP_EXECUTE_MARGIN

    def test_the_thursday_deadline_is_thursday_morning_when_run_on_schedule(self):
        from fantasy_bot.jobs.weekly import _deadline

        eight_am_thursday = datetime(2026, 10, 1, 15, 0, tzinfo=UTC)  # 8:00 AM PDT
        assert _deadline("thursday-lineup", eight_am_thursday) == datetime(
            2026, 10, 1, 16, 25, tzinfo=UTC
        )
        assert _deadline("friday-lineup", eight_am_thursday) == datetime(
            2026, 10, 4, 16, 55, tzinfo=UTC
        )


class TestTheBeforeStateIsPartOfTheDecision:
    def test_the_same_target_from_a_different_roster_is_a_different_decision(self):
        """A roster PUT replaces the whole week, so "set L given C1" and "set L
        given C2" are different writes. Hashing the target alone made them one
        row, and D3 then dropped the second as already covered."""
        from fantasy_bot.decide.weekly import to_action

        decision = _decision_for_hashing()
        a = to_action(decision, league_key="470.l.424242", before={"1": "QB", "2": "BN"})
        b = to_action(decision, league_key="470.l.424242", before={"1": "BN", "2": "QB"})
        assert a.decision_hash != b.decision_hash

    def test_the_order_the_roster_was_read_in_does_not_change_the_hash(self):
        """Dict order is an accident of parsing and must not be part of identity."""
        from fantasy_bot.decide.weekly import to_action

        decision = _decision_for_hashing()
        a = to_action(decision, league_key="470.l.424242", before={"1": "QB", "2": "BN"})
        b = to_action(decision, league_key="470.l.424242", before={"2": "BN", "1": "QB"})
        assert a.decision_hash == b.decision_hash

    def test_omitting_it_reproduces_the_original_target_only_hash(self):
        """Pinned to a literal, because the obvious version of this cannot fail.

        Comparing `before` omitted against `before=None` compares one code path
        with itself — the default IS None — so it passes however the digest is
        computed, including a version that folds "None" into it. The claim being
        made is backward compatibility with the pre-change digest, and only a
        golden value can hold that.

        `f227960998e4764c` is blake2b over "0:1", the target-only digest this
        function produced before the before-state was added. If a change to
        `to_action` moves it, every `proposed_action` row already written stops
        matching its own decision and D3's idempotency silently lapses for them.
        """
        from fantasy_bot.decide.weekly import to_action

        decision = _decision_for_hashing()
        assert to_action(decision, league_key="470.l.424242").decision_hash == (
            "f227960998e4764c"
        )
        assert (
            to_action(decision, league_key="470.l.424242", before=None).decision_hash
            == "f227960998e4764c"
        )

    def test_a_before_state_produces_a_different_pinned_digest(self):
        """The other half: it must actually change, and change predictably."""
        from fantasy_bot.decide.weekly import to_action

        decision = _decision_for_hashing()
        assert to_action(
            decision, league_key="470.l.424242", before={"1": "QB"}
        ).decision_hash == "4278930c846b01aa"


def _decision_for_hashing():
    from fantasy_bot.decide.weekly import decide_week

    return decide_week(
        week=2,
        slots=["QB"],
        roster=[
            PlayerWeek(
                player_id="1",
                name="QB One",
                position="QB",
                projection=20.0,
                currently_starting=True,
            ),
            PlayerWeek(
                player_id="2",
                name="QB Two",
                position="QB",
                projection=10.0,
            ),
        ],
        opponent_projection=100.0,
        seed=2,
    )


class TestAnAdoptedRowIsAnnouncedAsItActuallyIs:
    """The quiet week, which is the common case rather than an edge one.

    The Sunday sweep re-derives Friday's lineup from an unchanged roster, so the
    hash matches and `propose` returns `created=False` with FRIDAY's row. Two
    things then must not come from this run's arithmetic: the time, which is
    Friday's, and the premise, because Friday's worker may already have executed
    it.
    """

    def _run_twice(self, settings, mutate=None):
        from sqlmodel import Session

        from fantasy_bot.db import get_engine
        from fantasy_bot.db.models import ProposedAction
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        run_weekly_lineup(settings, week=2, job_id="friday-lineup")
        first = _proposals(settings)[0]
        if mutate is not None:
            with Session(get_engine(settings)) as s:
                row = s.get(ProposedAction, first.id)
                mutate(row)
                s.add(row)
                s.commit()
        run_weekly_lineup(settings, week=2, job_id="sunday-sweep")

    def test_an_already_executed_row_is_never_announced_as_still_to_come(self, wired):
        """The worst failure this project names, in its other direction.

        Telling the user a move "will be submitted unless you stop it" when it was
        submitted on Friday is a lie about state, and the kill link it carries
        answers "too late" the moment he taps it.
        """
        from fantasy_bot.db.models import ActionStatus

        settings, notifier, _ = wired

        def executed(row):
            row.status = ActionStatus.EXECUTED.value

        self._run_twice(settings, executed)

        second = notifier.sent[-1][1]
        assert "already submitted" in second
        assert "unless you stop it" not in second
        assert "will send you this instruction" not in second
        assert "/veto/" not in second, "a kill link for a move already made"

    def test_a_still_pending_row_is_announced_with_its_own_deadline(self, wired):
        """Not this run's. The window belongs to the row that will actually fire."""
        from datetime import timedelta

        settings, notifier, _ = wired
        moved = {}

        def push(row):
            # Somewhere unambiguously different from now + 20 minutes, and still
            # inside ck_action_execute_before_deadline.
            row.execute_at = row.deadline - timedelta(minutes=7)
            moved["at"] = row.execute_at

        self._run_twice(settings, push)

        from fantasy_bot.db.models import require_utc
        from fantasy_bot.jobs.locks import PACIFIC

        # require_utc first: SQLite hands the value back naive, and astimezone()
        # on a naive datetime assumes LOCAL time, which silently shifts the
        # expectation by the UTC offset. Same trap the code under test hit.
        expected = require_utc(moved["at"]).astimezone(PACIFIC).strftime("%-I:%M %p")
        assert expected in notifier.sent[-1][1]

    def test_the_adopted_row_is_not_duplicated(self, wired):
        """D3 still holds: one decision, one row, however many runs derive it."""
        settings, _notifier, _ = wired
        self._run_twice(settings)
        assert len(_proposals(settings)) == 1


class TestTheConsensusIsAppliedOnlyOnceEarned:
    """The lineup decides on blended numbers only when a weight has been earned,
    and never lets the blend move which published total is the opponent's."""

    def _sleeper_says_the_bench_wr_breaks_out(self, monkeypatch):
        from fantasy_bot.ingest import sleeper
        from fantasy_bot.ingest.sleeper import SleeperLine

        monkeypatch.setattr(
            sleeper, "fetch_projections",
            lambda season, week, **_k: {
                "s1": SleeperLine("s1", "Bench WR", "WR", "SF", 30.0)
            },
        )

    def test_unearned_it_changes_nothing_but_is_archived(self, wired, monkeypatch):
        from fantasy_bot.jobs.weekly import run_weekly_lineup
        from fantasy_bot.projections.consensus import ProjectionArchive

        settings, notifier, _ = wired
        self._sleeper_says_the_bench_wr_breaks_out(monkeypatch)
        run_weekly_lineup(settings, week=2)

        title, body, _ = notifier.sent[-1]
        assert "no lineup change" in title
        assert "Projections: Yahoo only (no consensus fit yet)." in body
        rows = ProjectionArchive(settings.data_dir).rows()
        assert [(r["name"], r["yahoo"], r["sleeper"]) for r in rows] == [
            ("Bench WR", 6.9, 30.0)
        ]

    def test_earned_it_moves_the_decision_and_not_the_opponent(self, wired, monkeypatch):
        from datetime import UTC, datetime

        from fantasy_bot.jobs.weekly import run_weekly_lineup
        from fantasy_bot.projections.consensus import ConsensusModel, save_model

        settings, notifier, _ = wired
        self._sleeper_says_the_bench_wr_breaks_out(monkeypatch)
        save_model(
            settings.data_dir,
            ConsensusModel(weight=0.5, status="adopted",
                           fitted_at=datetime.now(UTC).isoformat(), rows=400),
        )
        run_weekly_lineup(settings, week=2)

        title, body, _ = notifier.sent[-1]
        # 6.9 moved by the clamped maximum, 4.0, past the 10.4 flex.
        assert "lineup change" in title and "no lineup change" not in title
        assert "Bench WR — 10.9" in body
        # Our raw total is 114.9; the opponent is the OTHER published total.
        assert "Opponent 103.5." in body
        assert "Yahoo moved 50% toward Sleeper" in body

    def _earn(self, settings):
        from datetime import UTC, datetime

        from fantasy_bot.projections.consensus import ConsensusModel, save_model

        save_model(
            settings.data_dir,
            ConsensusModel(weight=0.5, status="adopted",
                           fitted_at=datetime.now(UTC).isoformat(), rows=400),
        )

    def test_earned_it_still_never_touches_an_injured_player(self, wired, monkeypatch):
        """Yahoo's number for a hurt player is his healthy level; Sleeper's may
        already price the absence. Blending them discounts it twice."""
        from dataclasses import replace

        from fantasy_bot.jobs import weekly as job
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        self._sleeper_says_the_bench_wr_breaks_out(monkeypatch)
        self._earn(settings)
        hurt = _snapshot()
        hurt = replace(hurt, players=[
            replace(p, injury="Questionable") if p.yahoo_id == "bn1" else p
            for p in hurt.players
        ])
        monkeypatch.setattr(job, "fetch_team", lambda **_k: hurt)

        run_weekly_lineup(settings, week=2)

        assert "no lineup change" in notifier.sent[-1][0]
        # Directly, not only through the decision: his availability discount
        # alone could keep a blended 10.9 on the bench.
        from fantasy_bot.calibration.ledger import Ledger

        row = next(r for r in Ledger(settings.data_dir).read("predictions")
                   if r["player_id"] == "bn1")
        assert row["projection"] == 6.9

    def test_earned_it_still_never_touches_a_player_the_routine_adjusted(
        self, wired, monkeypatch
    ):
        """The routine's multiplier was judged against Yahoo's number; stacked on
        a blend carrying the same news, it would count it twice."""
        from fantasy_bot.jobs import weekly as job
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        self._sleeper_says_the_bench_wr_breaks_out(monkeypatch)
        self._earn(settings)
        monkeypatch.setattr(
            job, "_routine_adjustments",
            lambda *_a: ({"bn1": {"volume_multiplier": 1.0}}, "fresh"),
        )

        run_weekly_lineup(settings, week=2)

        assert "no lineup change" in notifier.sent[-1][0]

    def test_the_ledger_keeps_yahoos_number_beside_the_blend(self, wired, monkeypatch):
        from fantasy_bot.calibration.ledger import Ledger
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, _, _ = wired
        self._sleeper_says_the_bench_wr_breaks_out(monkeypatch)
        self._earn(settings)
        run_weekly_lineup(settings, week=2)

        row = next(r for r in Ledger(settings.data_dir).read("predictions")
                   if r["player_id"] == "bn1")
        assert row["projection"] == pytest.approx(10.9)
        assert row["yahoo_projection"] == 6.9
        assert row["consensus_weight"] == 0.5


class TestYahooNotAnsweringIsNotAnExpiry:
    """A timeout or a 503 at the pre-flight used to page "Yahoo session
    expired" with re-capture instructions, for a session that was fine."""

    def test_unreachable_yahoo_says_so(self, wired, monkeypatch):
        from fantasy_bot.jobs import weekly as job
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        monkeypatch.setattr(
            job, "check_session", lambda *_a, **_k: (False, "could not reach Yahoo: ReadTimeout")
        )
        result = run_weekly_lineup(settings, week=2)

        assert result.status == "error"
        (title, body, _level), = notifier.sent
        assert "expired" not in title
        assert "not an expired session" in body
        assert "/admin/session/form" not in body

    def test_a_dead_session_still_says_expired(self, wired, monkeypatch):
        from fantasy_bot.jobs import weekly as job
        from fantasy_bot.jobs.weekly import run_weekly_lineup

        settings, notifier, _ = wired
        monkeypatch.setattr(
            job,
            "check_session",
            lambda *_a, **_k: (False, "redirected to login — cookie expired"),
        )
        result = run_weekly_lineup(settings, week=2)

        assert result.status == "session_expired"
        assert notifier.sent[0][0] == "Yahoo session expired"
