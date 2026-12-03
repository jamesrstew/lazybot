"""Which executor runs, and how loudly a dying session is reported.

Two things that used to have no single answer. `jobs/weekly.py` hardcoded
`AdvisoryExecutor` and `SessionWriteExecutor` was imported by nothing outside
tests, so "is this bot autonomous" depended on which file you read. And a dead
cookie paged identically on a Wednesday and on a Sunday morning, which under
autonomy is the difference between an annoyance and a lineup never being set.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import pytest

from fantasy_bot.config import Settings
from fantasy_bot.execute.advisory import AdvisoryExecutor
from fantasy_bot.execute.executor import ActionKind
from fantasy_bot.execute.factory import build_executor
from fantasy_bot.execute.session_write import SessionWriteExecutor
from fantasy_bot.execute.transactions import TransactionExecutor
from fantasy_bot.ingest.yahoo_fetch import RefreshResult
from fantasy_bot.jobs import scheduler as sched
from fantasy_bot.notify.telegram import Level

PACIFIC = ZoneInfo("America/Los_Angeles")
SLOTS = ["QB", "RB", "RB", "WR", "WR", "TE", "W/R/T", "K", "DEF"]


class FakeNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, object]] = []

    def send(self, title, body, level=None):
        self.sent.append((title, body, level))
        return type("R", (), {"delivered": True, "detail": ""})()


def settings_for(*, enabled: bool, dry_run: bool, tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        bot_enabled=enabled,
        bot_dry_run=dry_run,
        data_dir=str(tmp_path),
        yahoo_league_id="424242",
        yahoo_team_id="9",
    )


class TestTheExecutorFollowsTheFlag:
    """`writes_allowed = bot_enabled and not bot_dry_run`, in one place.

    AGENTS.md's hard rule is that local runs are BOT_DRY_RUN=true always, so the
    advisory cases below are what every developer machine must produce.
    """

    def test_dry_run_is_advisory(self, tmp_path):
        s = settings_for(enabled=True, dry_run=True, tmp_path=tmp_path)
        executor = build_executor(
            s, FakeNotifier(), kind=ActionKind.SET_LINEUP, expected_slots=SLOTS
        )
        assert isinstance(executor, AdvisoryExecutor)
        assert executor.is_autonomous is False

    def test_a_disabled_bot_is_advisory_even_with_dry_run_off(self, tmp_path):
        s = settings_for(enabled=False, dry_run=False, tmp_path=tmp_path)
        assert isinstance(
            build_executor(s, FakeNotifier(), kind=ActionKind.SET_LINEUP, expected_slots=SLOTS),
            AdvisoryExecutor,
        )

    def test_enabled_and_not_dry_run_is_the_write_transport(self, tmp_path):
        s = settings_for(enabled=True, dry_run=False, tmp_path=tmp_path)
        executor = build_executor(
            s, FakeNotifier(), kind=ActionKind.SET_LINEUP, expected_slots=SLOTS
        )
        assert isinstance(executor, SessionWriteExecutor)
        assert executor.is_autonomous is True

    def test_is_autonomous_never_disagrees_with_the_flag(self, tmp_path):
        """The property every alert and the dashboard read to decide whether to
        say "executed" or "instructed"."""
        for enabled, dry_run in ((True, True), (False, False), (True, False)):
            s = settings_for(enabled=enabled, dry_run=dry_run, tmp_path=tmp_path)
            executor = build_executor(
                s, FakeNotifier(), kind=ActionKind.SET_LINEUP, expected_slots=SLOTS
            )
            assert executor.is_autonomous == s.writes_allowed

    def test_the_session_is_re_read_rather_than_captured_once(self, tmp_path):
        """The cookie is recaptured out of band at /admin/session/form. An
        executor holding one loaded at startup keeps using a dead one long
        after the user has fixed it."""
        from fantasy_bot.execute.factory import session_provider

        s = settings_for(enabled=True, dry_run=False, tmp_path=tmp_path)
        provider = session_provider(s)
        assert provider() is None  # nothing stored yet

        (tmp_path / "yahoo_session.json").write_text(
            '{"cookie_header": "B=x", "user_agent": "UA", "captured_at": 1}'
        )
        assert provider() is not None


class TestADyingSessionEscalatesNearALock:
    @pytest.fixture
    def aging(self, tmp_path, monkeypatch):
        notifier = FakeNotifier()
        monkeypatch.setattr(sched, "TelegramNotifier", lambda *_a, **_k: notifier)
        monkeypatch.setattr(
            sched, "refresh_session", lambda *_a, **_k: RefreshResult(True, "signed in")
        )

        old = type(
            "S",
            (),
            {"age_seconds": (sched.SESSION_WARN_AFTER_DAYS + 1) * 86400, "verified_at": 0.0},
        )()
        monkeypatch.setattr(
            sched, "SessionStore", lambda *_a, **_k: type("St", (), {"load": lambda self: old})()
        )
        return notifier, settings_for(enabled=True, dry_run=False, tmp_path=tmp_path)

    def test_far_from_a_lock_it_is_only_a_warning(self, aging, monkeypatch):
        notifier, settings = aging
        monkeypatch.setattr(sched, "hours_until_lock", lambda *_a, **_k: 100.0)

        sched._session_health(settings)

        assert notifier.sent[0][2] is Level.WARNING

    def test_close_to_a_lock_it_is_critical_and_says_why(self, aging, monkeypatch):
        """The same notice on a Saturday is an emergency and on a Wednesday is
        not. Before this they were the same message at the same level."""
        notifier, settings = aging
        monkeypatch.setattr(sched, "hours_until_lock", lambda *_a, **_k: 6.0)

        sched._session_health(settings)

        _title, body, level = notifier.sent[0]
        assert level is Level.CRITICAL
        assert "Kickoff is in" in body

    def test_the_boundary_is_the_configured_one(self, aging, monkeypatch):
        notifier, settings = aging
        monkeypatch.setattr(
            sched, "hours_until_lock", lambda *_a, **_k: sched.SESSION_ESCALATE_WITHIN_HOURS
        )
        sched._session_health(settings)
        assert notifier.sent[0][2] is Level.CRITICAL


class TestTheWorkerIsWatchedLikeEveryOtherJob:
    def test_it_has_a_budget_and_the_budget_is_not_the_interval(self):
        """An idle pass writes no breadcrumb by design, so the budget has to be
        set against the hourly heartbeat. Setting it to the two-minute interval
        would page every time the queue was quiet, which is most of the week."""
        from fantasy_bot.api.run_routes import JOB_BUDGET_MINUTES

        assert JOB_BUDGET_MINUTES["veto-worker"] >= 60


class TestTransactionsAnswerToTheirOwnFlag:
    """Two flags, because two risks.

    A lineup is rewritten from current state by the next scheduled run. A drop
    puts a player in the pool for nine other managers the instant Yahoo accepts
    it. Splitting them is what lets lineups go autonomous without waivers
    following on the same flip.
    """

    def executor_for(self, kind, *, enabled, dry_run, transactions, tmp_path):
        s = settings_for(enabled=enabled, dry_run=dry_run, tmp_path=tmp_path).model_copy(
            update={"bot_transactions_allowed": transactions}
        )
        return s, build_executor(s, FakeNotifier(), kind=kind, expected_slots=SLOTS)

    def test_the_narrow_flag_alone_does_not_grant_writes(self):
        """It is a conjunction: every switch that stops a lineup stops a
        transaction too."""
        s = Settings(
            _env_file=None, bot_enabled=True, bot_dry_run=True, bot_transactions_allowed=True
        )
        assert s.transaction_writes_allowed is False
        s = Settings(
            _env_file=None, bot_enabled=False, bot_dry_run=False, bot_transactions_allowed=True
        )
        assert s.transaction_writes_allowed is False

    def test_a_claim_stays_advisory_while_only_the_narrow_flag_is_off(self, tmp_path):
        """The headline case: lineups autonomous, transactions not."""
        s, executor = self.executor_for(
            ActionKind.WAIVER_CLAIM,
            enabled=True,
            dry_run=False,
            transactions=False,
            tmp_path=tmp_path,
        )
        assert s.writes_allowed is True
        assert isinstance(executor, AdvisoryExecutor)
        assert executor.is_autonomous is False

    def test_a_lineup_is_unaffected_by_the_transaction_flag(self, tmp_path):
        _, executor = self.executor_for(
            ActionKind.SET_LINEUP,
            enabled=True,
            dry_run=False,
            transactions=False,
            tmp_path=tmp_path,
        )
        assert isinstance(executor, SessionWriteExecutor)

    def test_both_flags_on_routes_a_claim_to_the_transaction_transport(self, tmp_path):
        _, executor = self.executor_for(
            ActionKind.WAIVER_CLAIM,
            enabled=True,
            dry_run=False,
            transactions=True,
            tmp_path=tmp_path,
        )
        assert isinstance(executor, TransactionExecutor)
        assert executor.is_autonomous is True

    def test_an_add_drop_routes_the_same_way_as_a_claim(self, tmp_path):
        _, executor = self.executor_for(
            ActionKind.ADD_DROP,
            enabled=True,
            dry_run=False,
            transactions=True,
            tmp_path=tmp_path,
        )
        assert isinstance(executor, TransactionExecutor)

    def test_a_kind_with_no_transport_falls_through_to_advisory(self, tmp_path):
        """TRADE_RESPONSE has no executor. Falling through is correct; picking
        the nearest transport would submit something nobody implemented."""
        _, executor = self.executor_for(
            ActionKind.TRADE_RESPONSE,
            enabled=True,
            dry_run=False,
            transactions=True,
            tmp_path=tmp_path,
        )
        assert isinstance(executor, AdvisoryExecutor)

    def test_a_lineup_never_reaches_the_transaction_transport(self, tmp_path):
        """And the reverse, which is the mistake `kind` being required prevents:
        before this argument existed, a claim got SessionWriteExecutor and was
        refused at the wire in lineup language."""
        for transactions in (True, False):
            _, executor = self.executor_for(
                ActionKind.SET_LINEUP,
                enabled=True,
                dry_run=False,
                transactions=transactions,
                tmp_path=tmp_path,
            )
            assert not isinstance(executor, TransactionExecutor)
