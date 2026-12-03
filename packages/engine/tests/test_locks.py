"""When the week's lineup stops being changeable.

`next_lock` is a proposal's hard `deadline`, so getting it wrong in one
direction abandons decisions that were still actionable and in the other lets a
lineup be submitted after kickoff. It is Pacific-based rather than a fixed UTC
offset, which is the property most likely to be "simplified" away by someone who
notices every other cron in the repo is UTC — the games are scheduled in local
time, so this has to follow DST rather than shift under it in November.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from fantasy_bot.jobs.locks import (
    MAIN_WINDOW,
    THURSDAY_LOCK,
    hours_until_lock,
    next_lock,
    next_thursday_lock,
    next_waiver_run,
)

PACIFIC = ZoneInfo("America/Los_Angeles")


def pt(year, month, day, hour, minute=0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=PACIFIC)


def as_pt(moment: datetime) -> datetime:
    return moment.astimezone(PACIFIC)


class TestItLandsOnTheSundayWindow:
    def test_midweek_points_at_the_coming_sunday(self):
        # Wednesday 2026-09-16 -> Sunday 2026-09-20.
        found = as_pt(next_lock(pt(2026, 9, 16, 6, 30)))
        assert (found.year, found.month, found.day) == (2026, 9, 20)
        assert (found.hour, found.minute) == (MAIN_WINDOW.hour, MAIN_WINDOW.minute)

    def test_friday_afternoon_points_at_that_sunday(self):
        """The Friday job runs at 3:25 PM PT and its deadline is two days out,
        not nine — a week-long deadline would never expire anything in time."""
        found = as_pt(next_lock(pt(2026, 9, 18, 15, 25)))
        assert (found.month, found.day) == (9, 20)


class TestSundayItself:
    def test_before_the_window_it_is_today(self):
        """The 9:30 AM sweep must get today's 9:55 lock, not next week's.

        This is the case that decides whether the sweep's proposal can expire at
        all. Pointing at next Sunday would let a sweep proposal sit `pending`
        through the entire slate it was meant to govern.
        """
        found = as_pt(next_lock(pt(2026, 9, 20, 9, 30)))
        assert (found.month, found.day) == (9, 20)

    def test_after_the_window_it_rolls_to_next_sunday(self):
        found = as_pt(next_lock(pt(2026, 9, 20, 10, 30)))
        assert (found.month, found.day) == (9, 27)

    def test_exactly_at_the_window_has_already_passed(self):
        """`<=`, not `<`: a lock reached is a lock gone, and returning "now" as a
        future deadline would make `hours_until_lock` say zero forever."""
        found = as_pt(next_lock(pt(2026, 9, 20, 9, 55)))
        assert (found.month, found.day) == (9, 27)


class TestItFollowsPacificRatherThanAFixedOffset:
    def test_the_local_clock_time_is_the_same_either_side_of_the_dst_change(self):
        """PDT ends 2026-11-01. A fixed UTC offset would move the lock by an
        hour relative to kickoff — the same class of bug as the watchdog's
        15-minute PST margin, which is a known open item."""
        # Oct 21 -> Sunday Oct 25, still PDT. (Oct 28 would land on Nov 1, which
        # IS the transition day and is already PST at 9:55 AM — worth knowing
        # before picking dates for a DST test.)
        pdt = as_pt(next_lock(pt(2026, 10, 21, 12)))
        pst = as_pt(next_lock(pt(2026, 11, 25, 12)))

        assert (pdt.hour, pdt.minute) == (MAIN_WINDOW.hour, MAIN_WINDOW.minute)
        assert (pst.hour, pst.minute) == (MAIN_WINDOW.hour, MAIN_WINDOW.minute)
        # And the UTC instants genuinely differ by the DST hour, so this is not
        # just asserting a formatting round-trip.
        assert pdt.utcoffset() != pst.utcoffset()

    def test_it_returns_an_aware_utc_datetime(self):
        """Compared against `utcnow()` on rows, so a naive value would raise on
        SQLite and compare wrongly on Postgres."""
        found = next_lock(pt(2026, 9, 16, 6))
        assert found.tzinfo is not None
        assert found.utcoffset() == UTC.utcoffset(None)


class TestHoursUntilLock:
    def test_it_measures_the_gap(self):
        now = pt(2026, 9, 20, 7, 55)
        assert hours_until_lock(now) == 2.0

    def test_it_never_goes_negative(self):
        assert hours_until_lock(pt(2026, 9, 20, 9, 56)) >= 0.0


class TestTheWaiverRunIsADifferentClock:
    """`next_waiver_run` is a claim's deadline, and it is days from `next_lock`.

    The scan runs Tuesday morning. Giving a claim the lineup's Sunday deadline
    would leave the row pending until the weekend and submit it long after Yahoo
    had run waivers and the player was gone — and `claim_due` refuses a row with
    no deadline at all, so a claim must carry one.
    """

    def test_tuesday_points_at_the_coming_wednesday(self):
        assert as_pt(next_waiver_run(pt(2026, 9, 15, 6, 40))) == pt(2026, 9, 16, 1, 0)

    def test_just_before_the_run_still_counts_as_actionable(self):
        """A claim proposed just after midnight has not missed anything yet."""
        assert as_pt(next_waiver_run(pt(2026, 9, 16, 0, 30))) == pt(2026, 9, 16, 1, 0)

    def test_after_the_run_it_is_next_week(self):
        assert as_pt(next_waiver_run(pt(2026, 9, 16, 1, 30))) == pt(2026, 9, 23, 1, 0)

    def test_it_is_earlier_than_the_measured_run_not_later(self):
        """Measured 1:13:58 AM PT on 2026-09-16. Being early costs a few minutes
        of veto window; being late costs the claim entirely."""
        measured = pt(2026, 9, 16, 1, 13)
        assert as_pt(next_waiver_run(pt(2026, 9, 15, 6, 40))) < measured

    def test_it_follows_pacific_rather_than_a_fixed_offset(self):
        """November, after PST begins — the same trap `next_lock` documents."""
        run = as_pt(next_waiver_run(pt(2026, 11, 24, 6, 40)))
        assert (run.hour, run.minute) == (1, 0)
        assert run.tzinfo.tzname(run) == "PST"

    def test_it_is_never_the_lineup_lock(self):
        """The bug this function exists to prevent, stated as a test."""
        tuesday = pt(2026, 9, 15, 6, 40)
        assert next_waiver_run(tuesday) < next_lock(tuesday)


class TestTheThursdayDeadline:
    """The Thursday lineup's deadline: before the earliest Thursday kickoff.

    Get it late and a Thanksgiving lineup is submitted after the 9:30 AM PT
    opener has locked the players it was written for. Get it a week late -- the
    naive "next Thursday" once Thursday morning has passed -- and a row sits
    pending across Sunday's lock.
    """

    def test_it_is_before_thanksgivings_kickoff(self):
        # Thanksgiving 2026 is Thursday November 26; the first game is 9:30 AM PT.
        deadline = as_pt(next_thursday_lock(pt(2026, 11, 26, 8, 0)))
        assert deadline < pt(2026, 11, 26, 9, 30)
        assert deadline.date() == pt(2026, 11, 26, 0).date()

    def test_the_thursday_job_at_eight_gets_the_same_mornings_deadline(self):
        deadline = as_pt(next_thursday_lock(pt(2026, 10, 1, 8, 0)))
        assert deadline == pt(2026, 10, 1, THURSDAY_LOCK.hour, THURSDAY_LOCK.minute)

    def test_early_in_the_week_it_points_at_the_coming_thursday(self):
        deadline = as_pt(next_thursday_lock(pt(2026, 9, 29, 12, 0)))  # a Tuesday
        assert deadline == pt(2026, 10, 1, 9, 25)

    def test_after_thursday_morning_it_falls_back_to_sundays_lock(self):
        """Not next Thursday, which is beyond Sunday -- a week-late deadline."""
        now = pt(2026, 10, 1, 13, 0)  # Thursday afternoon
        assert next_thursday_lock(now) == next_lock(now)
        assert as_pt(next_thursday_lock(now)) == pt(2026, 10, 4, 9, 55)

    def test_it_is_never_after_the_sunday_lock(self):
        for day in range(27, 31):
            for hour in (0, 8, 9, 10, 18, 23):
                now = pt(2026, 9, day, hour)
                assert next_thursday_lock(now) <= next_lock(now)

    def test_it_follows_pacific_either_side_of_the_dst_change(self):
        before = as_pt(next_thursday_lock(pt(2026, 10, 29, 7, 0)))
        after = as_pt(next_thursday_lock(pt(2026, 11, 5, 7, 0)))
        assert (before.hour, before.minute) == (after.hour, after.minute) == (9, 25)

    def test_it_returns_an_aware_utc_datetime(self):
        assert next_thursday_lock(pt(2026, 10, 1, 8, 0)).tzinfo == UTC
