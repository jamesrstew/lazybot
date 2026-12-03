"""Advisory execution is the primary path while Yahoo write access is unavailable,
so the message it produces is the product and gets tested like one."""

from __future__ import annotations

import pytest

from fantasy_bot.execute.advisory import AdvisoryExecutor, render
from fantasy_bot.execute.executor import Action, ActionKind, Outcome
from fantasy_bot.notify.telegram import SendResult


class FakeNotifier:
    """Raises on failure. Kept because the defensive `except` is still worth
    covering -- but note that the REAL notifier never behaves this way, which is
    exactly how the delivery bug survived a test written to catch it. Anything
    asserting the undelivered path must use ReportingNotifier below."""

    def __init__(self, fail: bool = False) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail = fail

    def send(self, title: str, body: str) -> None:
        if self.fail:
            raise RuntimeError("telegram down")
        self.sent.append((title, body))


class ReportingNotifier:
    """Mimics TelegramNotifier exactly: returns SendResult, never raises.

    `TelegramNotifier.send` returns SendResult(False, ...) for a transport
    error, any non-200, and an unconfigured bot -- its docstring is explicit
    that a failed alert "is reported, not thrown". A fake that raises therefore
    tests a mode production cannot reach, and for as long as that was the only
    failure fixture, Outcome.FAILED was unreachable through the real notifier.
    """

    def __init__(self, delivered: bool = True, detail: str = "") -> None:
        self.sent: list[tuple[str, str]] = []
        self._delivered = delivered
        self._detail = detail

    def send(self, title: str, body: str, *args, **kwargs) -> SendResult:
        self.sent.append((title, body))
        return SendResult(self._delivered, self._detail)


@pytest.fixture
def lineup_action() -> Action:
    return Action(
        kind=ActionKind.SET_LINEUP,
        week=3,
        summary="Bench Stud RB (questionable), start Healthy Backup at RB2.",
        payload={},
        idempotency_key="461.l.1|3|abc123",
        rationale="Stud RB did not practice Friday; ~35% to play.",
    )


class TestMessage:
    def test_names_both_sides_of_the_swap(self, lineup_action):
        body = render(lineup_action).body
        assert "Bench Stud RB" in body
        assert "start Healthy Backup" in body

    def test_deadline_leads_because_it_expires(self, lineup_action):
        body = render(lineup_action, deadline="Sun 10:00 AM PT").body
        assert body.startswith("By Sun 10:00 AM PT")

    def test_states_cost_of_doing_nothing(self, lineup_action):
        body = render(lineup_action, cost_of_inaction="about 6 points of win probability").body
        assert "If you skip it: about 6 points of win probability" in body

    def test_week_is_in_the_title(self, lineup_action):
        assert render(lineup_action).title == "Lineup change — Week 3"


class TestExecutor:
    def test_reports_instructed_not_executed(self, lineup_action):
        """The distinction that matters most. Reporting EXECUTED here would tell
        the user their lineup was set when nothing was submitted to Yahoo."""
        executor = AdvisoryExecutor(FakeNotifier())
        result = executor.execute(lineup_action)
        assert result.outcome is Outcome.INSTRUCTED
        assert result.outcome is not Outcome.EXECUTED
        assert result.succeeded

    def test_never_claims_to_be_autonomous(self):
        assert AdvisoryExecutor(FakeNotifier()).is_autonomous is False

    def test_delivery_failure_is_surfaced_not_swallowed(self, lineup_action):
        """A silently dropped alert is the worst outcome: The user believes the bot
        has nothing to say and misses the deadline."""
        result = AdvisoryExecutor(FakeNotifier(fail=True)).execute(lineup_action)
        assert result.outcome is Outcome.FAILED
        assert not result.succeeded
        assert "telegram down" in result.detail

    def test_sends_exactly_one_message(self, lineup_action):
        notifier = FakeNotifier()
        AdvisoryExecutor(notifier).execute(lineup_action)
        assert len(notifier.sent) == 1

    def test_a_reported_non_delivery_is_a_failure(self, lineup_action):
        """The failure mode the real notifier actually produces.

        TelegramNotifier returns SendResult(delivered=False) for a 429, a 5xx,
        a timeout, or a chat blocked after the pre-flight verify(). Before this
        was checked, every one of those returned INSTRUCTED for a message
        nobody received -- so the breadcrumb recorded success and the watchdog
        stayed green while the user had no lineup.
        """
        notifier = ReportingNotifier(delivered=False, detail="telegram returned 429")
        result = AdvisoryExecutor(notifier).execute(lineup_action)
        assert result.outcome is Outcome.FAILED
        assert not result.succeeded
        assert "429" in result.detail

    def test_a_reported_delivery_still_succeeds(self, lineup_action):
        """The guard must not fire on the happy path."""
        result = AdvisoryExecutor(ReportingNotifier(delivered=True)).execute(lineup_action)
        assert result.outcome is Outcome.INSTRUCTED
        assert result.succeeded

    def test_a_notifier_returning_none_is_treated_as_delivered(self, lineup_action):
        """Fakes that return nothing must keep working; only an explicit
        delivered=False counts as a failure."""
        result = AdvisoryExecutor(FakeNotifier()).execute(lineup_action)
        assert result.outcome is Outcome.INSTRUCTED
