"""When the week's lineup stops being changeable.

One definition, because two would drift. The veto queue needs it as a proposal's
hard `deadline`, and session-health needs it to know whether a dead cookie is an
annoyance or an emergency.

**This is an approximation, and a deliberately conservative one.** Yahoo locks
each player individually at his own game's kickoff, not the roster as a whole —
Thursday night, the Sunday morning London window, Sunday afternoon, Sunday
night, Monday night. There is no single moment the lineup locks, so there is no
exact answer to return.

What makes the approximation safe is that nothing relies on it for correctness
of a write: `SessionWriteExecutor` preserves the slot of any player Yahoo
reports as locked, so submitting after an individual player has locked does not
disturb him. This is used only to decide when a proposal has gone stale enough
to abandon, and to escalate a session failure. For both, the main Sunday window
is the right bar: it is when the large majority of a lineup commits.

The 2026-09-14 capture recorded the other half of this — roster-level
`is_editable` reads `1` even in a week where all fourteen players are locked, so
Yahoo's own flag cannot answer the question either (AGENTS.md ("How lazybot talks to Yahoo")).
"""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")

# 09:55 PT: five minutes before the 10:00 AM PT / 1:00 PM ET main Sunday window.
# Pacific rather than UTC on purpose — this tracks the games, which are
# scheduled in local time, so it must follow DST rather than shift under it when
# PST begins in November.
MAIN_WINDOW = time(9, 55)

SUNDAY = 6  # Monday is 0
TUESDAY = 1
WEDNESDAY = 2
THURSDAY = 3
FRIDAY = 4

# 09:25 PT: five minutes before the EARLIEST Thursday kickoff of a season --
# Thanksgiving's opener, historically 9:30 AM PT / 12:30 PM ET (10:00 AM PT in
# 2026, per the schedule `scripts/early_kickoffs.py` reads; that script also
# flags any Thursday game that would beat this). An ordinary Thursday Night
# Football game kicks off at 5:15 PM PT, so on every other Thursday this is about
# eight hours early. That is the safe direction: the Thursday lineup exists to
# decide Thursday's players before they lock, and one conservative time covers
# every Thursday without modeling the holiday schedule. Pacific for the same
# reason MAIN_WINDOW is.
THURSDAY_LOCK = time(9, 25)

# When Yahoo processes this league's waiver claims. MEASURED, not assumed: the
# league's own transaction history was read on 2026-09-16 and the successful
# adds carrying `source_type: waivers` share a timestamp of 1:13:58 AM PT
# Wednesday (see AGENTS.md ("How lazybot talks to Yahoo")).
#
# 01:00 rather than 01:13 on purpose. This is a deadline, and the two directions
# of error are not symmetric: being early costs thirteen minutes of veto window,
# being late means the claim is submitted after Yahoo has already run and is
# worth nothing. Pacific for the same reason MAIN_WINDOW is -- it must follow
# DST rather than shift under it when PST begins in November.
WAIVER_RUN = time(1, 0)


def next_lock(now: datetime | None = None) -> datetime:
    """The next Sunday main-window kickoff, as an aware UTC datetime.

    Sunday before 09:55 PT returns today; at or after it, next Sunday — so a
    proposal written by the Sunday sweep at 9:30 AM gets today's lock as its
    deadline rather than a deadline a week away.
    """
    now = (now or datetime.now(UTC)).astimezone(PACIFIC)
    ahead = (SUNDAY - now.weekday()) % 7
    candidate = datetime.combine(now.date(), MAIN_WINDOW, tzinfo=PACIFIC) + timedelta(
        days=ahead
    )
    if candidate <= now:
        candidate += timedelta(days=7)
    return candidate.astimezone(UTC)


def next_waiver_run(now: datetime | None = None) -> datetime:
    """The next Wednesday waiver processing, as an aware UTC datetime.

    A claim's deadline, and emphatically not `next_lock()`. The two clocks are
    days apart: the scan runs Tuesday morning, so a claim given the lineup's
    deadline would sit `pending` until Sunday and be submitted four days after
    Yahoo had already run waivers and the player was gone. `claim_due` also
    refuses any row whose deadline is NULL, so a claim must carry one.

    Wednesday before 01:00 PT returns today -- a claim proposed just after
    midnight is still actionable -- and at or after it, next Wednesday.
    """
    now = (now or datetime.now(UTC)).astimezone(PACIFIC)
    ahead = (WEDNESDAY - now.weekday()) % 7
    candidate = datetime.combine(now.date(), WAIVER_RUN, tzinfo=PACIFIC) + timedelta(
        days=ahead
    )
    if candidate <= now:
        candidate += timedelta(days=7)
    return candidate.astimezone(UTC)


def next_thursday_lock(now: datetime | None = None) -> datetime:
    """The deadline for a lineup meant to beat Thursday's kickoff.

    Whichever comes first of the next Thursday 09:25 PT and `next_lock()`. The
    `min` matters after Thursday morning has passed: the next Thursday is then a
    week away, beyond Sunday's lock, and a lineup proposed that late is Sunday's
    business -- so it takes Sunday's deadline rather than one seven days out.

    A Thursday proposal that misses this deadline expires. That loses nothing but
    Thursday's own players: the Friday run re-derives the whole lineup for
    everyone who has not locked, and `SessionWriteExecutor` preserves anyone who
    has.
    """
    now_utc = now or datetime.now(UTC)
    local = now_utc.astimezone(PACIFIC)
    ahead = (THURSDAY - local.weekday()) % 7
    candidate = datetime.combine(local.date(), THURSDAY_LOCK, tzinfo=PACIFIC) + timedelta(
        days=ahead
    )
    if candidate <= local:
        candidate += timedelta(days=7)
    return min(candidate.astimezone(UTC), next_lock(now_utc))


# Kickoffs that come before the regular lineup run that would decide their
# players: a Wednesday or Friday game, or a Thursday game before THURSDAY_LOCK.
# GENERATED by `scripts/early_kickoffs.py` from nflverse's schedule -- rerun it
# each season once the schedule is out and paste the output here, never edit by
# hand. Only the first kickoff of each day, which is the one a run must beat.
EARLY_KICKOFFS: tuple[datetime, ...] = (
    datetime(2026, 9, 9, 17, 20, tzinfo=PACIFIC),  # Wed, Week 1: NE @ SEA
    datetime(2026, 11, 25, 17, 0, tzinfo=PACIFIC),  # Wed, Week 12: GB @ LA
    datetime(2026, 11, 27, 12, 0, tzinfo=PACIFIC),  # Fri, Week 12: DEN @ PIT
    datetime(2026, 12, 25, 10, 0, tzinfo=PACIFIC),  # Fri, Week 16: GB @ CHI, BUF @ DEN, LA @ SEA
)

# How far ahead of an early kickoff its extra lineup run fires. Three hours
# leaves the longest per-job window (Friday's two hours) plus a margin for a
# late worker tick before the deadline five minutes out from kickoff.
EARLY_RUN_LEAD = timedelta(hours=3)
KICKOFF_MARGIN = timedelta(minutes=5)

# Which job an early kickoff's extra run belongs to: the regular run it comes
# BEFORE. A Wednesday game precedes the Thursday run, a Friday game the Friday
# run. Attached to existing jobs rather than a job of its own, because the
# watchdog budgets every job id and a job that fires three times a season would
# page as `never_run` every morning until Thanksgiving.
_EARLY_RUN_JOB = {
    TUESDAY: "thursday-lineup",
    WEDNESDAY: "thursday-lineup",
    THURSDAY: "thursday-lineup",
    FRIDAY: "friday-lineup",
}


def early_runs(job_id: str) -> tuple[datetime, ...]:
    """The extra, dated runs of `job_id` -- one per early kickoff it precedes."""
    return tuple(
        kickoff - EARLY_RUN_LEAD
        for kickoff in EARLY_KICKOFFS
        if _EARLY_RUN_JOB.get(kickoff.astimezone(PACIFIC).weekday()) == job_id
    )


def next_early_kickoff_lock(now: datetime | None = None) -> datetime | None:
    """Five minutes before the next early kickoff, as an aware UTC datetime,
    or None when none remains this season."""
    now = now or datetime.now(UTC)
    upcoming = [k - KICKOFF_MARGIN for k in EARLY_KICKOFFS if k - KICKOFF_MARGIN > now]
    return min(upcoming).astimezone(UTC) if upcoming else None


def next_add_deadline(now: datetime | None = None) -> datetime:
    """The deadline for an immediate free-agent add.

    The first kickoff after `now`, conservatively: Thursday's lock, an early
    kickoff (`EARLY_KICKOFFS` -- Week 12's Wednesday game), or Sunday's. It is
    `next_lock()` no longer because this league moves players to waivers at
    gametime: an add executed after his game's kickoff is not an add at all but
    a CLAIM, sitting at Yahoo until next Wednesday with the drop player held
    against it -- while the alert had promised it "applies immediately". The
    Wednesday pass on Week 12 is the concrete case (9:00 AM proposal, 5:00 PM
    kickoff, a window that closed at 9:00 PM).
    """
    now = now or datetime.now(UTC)
    early = next_early_kickoff_lock(now)
    thursday = next_thursday_lock(now)
    return min(thursday, early) if early is not None else thursday


def waiver_cycle_start(now: datetime | None = None) -> datetime:
    """Tuesday 00:00 PT of the current waiver cycle, as an aware UTC datetime.

    The cycle is Tuesday's scan, Wednesday's claim run and pass, and the week
    that follows. It is a clock rather than a league week number on purpose:
    the week is read from Yahoo's page with date arithmetic as a fallback, and
    the two can disagree across Tuesday and Wednesday -- which would silently
    split one cycle in two for anything keyed on it.
    """
    local = (now or datetime.now(UTC)).astimezone(PACIFIC)
    back = (local.weekday() - TUESDAY) % 7
    start = datetime.combine(local.date() - timedelta(days=back), time(0, 0), tzinfo=PACIFIC)
    return start.astimezone(UTC)


def hours_until_lock(now: datetime | None = None) -> float:
    """Hours until `next_lock`. Never negative."""
    now = now or datetime.now(UTC)
    return max(0.0, (next_lock(now) - now).total_seconds() / 3600.0)
