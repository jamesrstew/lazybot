"""Invariants on parsed Yahoo data, and the refusal to proceed without them.

Written after two parse failures that shipped, both of which a check here would
have stopped cold:

  1. **The wrong team's roster.** Team 9 owns this league; team 1 belongs to
     another manager. Yahoo prints the logged-in user's team name in the site
     chrome of every page, so `"Lazy Sunday Legends" in html` returned True on a
     stranger's page. A whole lineup was read, resolved through the crosswalk,
     and reported before anyone noticed the players were not his.

  2. **A silently dropped projection.** Yahoo embeds an AccuWeather forecast as
     a full HTML table inside a `data-tooltip` attribute. Its `</tr>` truncated
     the row, losing the quarterback's number — but only for players in OUTDOOR
     games, so it looked like one odd row rather than a systematic bug.

The second failure is the instructive one. The arithmetic check DID fire: the
starters summed to 85.40 against a published 106.57. The response was to
hypothesize that Yahoo's labels were inverted rather than to suspect the parse.
So these checks return hard refusals with the specific contradiction spelled
out, not warnings that invite a theory.

Governing rule: it is always better to refuse to act than to act on a roster
that might not be the user's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from fantasy_bot.ingest.yahoo_html import (
    IR_SLOTS,
    ParsedMatchup,
    ParsedRoster,
    parse_league_meta,
    parse_page_week,
    team_total,
)

log = structlog.get_logger(__name__)

# Yahoo publishes totals to the cent, and a correct parse reproduces them
# exactly. A loose tolerance here would have let the 85.40 parse through.
TOTAL_TOLERANCE = 0.02

MAX_PLAUSIBLE_PROJECTION = 60.0


class VerificationFailedError(RuntimeError):
    """Parsed data contradicts an invariant. Do not act on it."""


@dataclass(slots=True)
class VerificationReport:
    checks_run: int = 0
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures

    def raise_if_failed(self) -> None:
        if self.failures:
            raise VerificationFailedError(
                f"{len(self.failures)} of {self.checks_run} checks failed: "
                + " | ".join(self.failures)
            )


def verify_team_page(
    *,
    page_html: str,
    roster: ParsedRoster,
    projections: dict[str, float],
    matchup: ParsedMatchup,
    expected_team_name: str,
    expected_week: int | None = None,
    active_roster_size: int = 14,
    ir_slots: int = 2,
    expected_starters: int = 9,
    on_bye: frozenset[str] = frozenset(),
    started: frozenset[str] = frozenset(),
) -> VerificationReport:
    """Check a parsed team page against everything we can independently assert."""
    report = VerificationReport()

    def check(name: str, ok: bool, detail: str) -> None:
        report.checks_run += 1
        if not ok:
            report.failures.append(f"{name}: {detail}")

    # 1. Identity. The single check that would have caught the wrong-team read.
    #    Uses the <title>, which names the team whose page this IS — not the
    #    chrome, which names the viewer on every page.
    meta = parse_league_meta(page_html)
    check(
        "team_identity",
        meta.team_name.strip().casefold() == expected_team_name.strip().casefold(),
        f"page <title> names {meta.team_name!r}, expected {expected_team_name!r}. "
        "The team id is probably wrong — the logged-in user's name appears in the "
        "chrome of every page, so a body-text match proves nothing.",
    )

    # 2. The week. `?week=N` falls back to the current week without an error of
    #    any kind when N does not exist in this league — asking for week 1 in a
    #    league that starts scoring in week 2 returns week 2 and says nothing.
    #    Acting on the wrong week is as bad as acting on the wrong team, and in
    #    the calibration ledger it is worse: that file is append-only, so a row
    #    filed under the wrong week can never be taken back out.
    if expected_week is not None:
        page_week = parse_page_week(page_html)
        check(
            "week_matches",
            page_week == expected_week,
            f"asked for week {expected_week}, page rendered week {page_week}. "
            "Yahoo falls back to the current week silently; it does not error.",
        )

    # 3. The parse actually found a roster, as opposed to finding nothing.
    #
    #    Size is a RANGE, not an equality, and the reason is not pedantry. IR
    #    players sit in the roster table like anyone else, so filling an IR slot
    #    takes the count from 14 to 15 — and this check used to demand exactly
    #    14, which made every job refuse the moment the user did the thing the
    #    roster audit tells him to do every Tuesday ("IR slots cost nothing...
    #    an empty IR slot is upside you are declining"). The bot recommended the
    #    action that bricked it.
    #
    #    The active roster can also be UNDER-full and legitimately so: a player
    #    dropped and not yet replaced leaves a bench slot that `parse_roster`
    #    does not see, because a slot with nobody in it has no player id. That
    #    is a real roster state, not a bad parse, so the bound is a ceiling of
    #    14 active rather than an equality.
    #
    #    Losing the lower bound costs less than it looks. A truncated parse that
    #    drops a STARTER is caught by `starter_count` and by
    #    `every_starter_projected`; one that drops a bench player changes no
    #    decision this engine makes. `total_reconciles` catches the rest.
    check("parsed", roster.parsed, "no player markup found; page may be signed out")
    on_ir = [p for p in roster.players if p.slot in IR_SLOTS]
    active = [p for p in roster.players if p.slot not in IR_SLOTS]
    check(
        "active_roster_size",
        expected_starters <= len(active) <= active_roster_size,
        f"{len(active)} active players, expected between {expected_starters} and "
        f"{active_roster_size} (9 starters + 5 bench). {len(on_ir)} on IR, "
        "counted separately.",
    )
    check(
        "ir_within_limit",
        len(on_ir) <= ir_slots,
        f"{len(on_ir)} players on IR, but the league provides {ir_slots} slots",
    )
    # An empty starting slot is a real roster state, not a bad parse: Yahoo
    # renders it as its own row marked `(Empty)`, so it is counted from that
    # marker rather than inferred from a shortfall. This check used to demand 9
    # FILLED starters, and on 2026-10-13 an empty TE slot -- with a TE sitting on
    # the bench -- stopped the outcomes sweep, both waiver passes and the lineup
    # job, which is the one job that would have filled it. A row that fails to
    # parse carries no such marker and still fails here.
    empty = roster.empty_starting_slots
    check(
        "starter_count",
        len(roster.starters) + len(empty) == expected_starters,
        f"{len(roster.starters)} starters and {len(empty)} empty starting slots, "
        f"expected {expected_starters}",
    )
    if empty:
        report.notes.append(f"empty starting slots: {', '.join(empty)}")

    # 4. Completeness. The truncation bug produced exactly this.
    #
    #    Except a starter on bye, whom Yahoo renders with NO projection at all --
    #    measured against the live league on 2026-09-24, Josh Allen's Week 7 row.
    #    Without this every job refused every week a starter sat on bye (Week 7,
    #    Allen; Week 8, McCaffrey and Fairbairn) and told the user to set their own
    #    lineup, which is the bot switching itself off. `on_bye` is only players
    #    whose OWN row parsed a bye week equal to the week rendered, so a row
    #    truncated before its bye cell is still caught here. He counts as zero in
    #    `total_reconciles` below, which is what Yahoo scores him.
    missing = [
        p.name
        for p in roster.starters
        if p.yahoo_id not in projections and p.yahoo_id not in on_bye
        # Nor a starter whose game is under way: he is locked, so no decision
        # reads his number, and a live row's cells have never been captured.
        and p.yahoo_id not in started
    ]
    check(
        "every_starter_projected",
        not missing,
        f"no projection for {', '.join(missing)}. A row was probably truncated by "
        "attribute-embedded markup (Yahoo's data-tooltip forecast).",
    )

    # 5. Arithmetic. The strongest available cross-check: our sum must reproduce
    #    Yahoo's own published number to the cent.
    #
    #    Only meaningful when the caller HAS a published total for this week.
    #    The team page carries two in its ad block, but they are the CURRENT
    #    week's whatever week the table shows, so a caller reading a past week
    #    passes the scoreboard's instead — and a caller that has neither passes
    #    an empty ParsedMatchup, which skips the check rather than failing it.
    #    Failing on absent evidence is not rigor; it is refusing to act because
    #    nobody was asked.
    computed = team_total(projections, [p.yahoo_id for p in roster.starters])
    report.notes.append(f"computed total {computed:.2f}")
    #    Not once a starter's game has kicked off. From then on Yahoo's
    #    published figure is no longer a sum of projections -- what it becomes
    #    has never been captured -- and a check that fails on every game-day
    #    page would stop the Sunday sweep on any week with a Thursday or London
    #    starter. Identity, week, counts and completeness still hold it.
    playing = [p.name for p in roster.starters if p.yahoo_id in started]
    if playing:
        report.notes.append(
            f"reconciliation skipped: {', '.join(playing)} already kicked off"
        )
    elif matchup.published_totals:
        check(
            "total_reconciles",
            matchup.matches_either(computed, tolerance=TOTAL_TOLERANCE),
            f"starters sum to {computed:.2f}, which matches neither published total "
            f"{matchup.published_totals}. Either a projection was dropped or this is "
            "not the team we think it is. Do NOT reconcile this by assuming the "
            "published numbers are mislabeled — that was the wrong conclusion once.",
        )
    else:
        report.notes.append("no published total supplied; reconciliation skipped")

    # 6. Duplicates. A player cannot hold two roster spots.
    ids = [p.yahoo_id for p in roster.players]
    check("unique_players", len(set(ids)) == len(ids), "a player id appears twice")

    # 7. Plausibility.
    absurd = {k: v for k, v in projections.items() if not 0.0 <= v <= MAX_PLAUSIBLE_PROJECTION}
    check("projections_plausible", not absurd, f"out-of-range projections: {absurd}")

    # 8. Every starter carries a slot and a position, and they are not conflated.
    unslotted = [p.name for p in roster.starters if not p.slot or not p.position]
    check("slots_and_positions", not unslotted, f"missing slot/position: {unslotted}")

    log.info(
        "ingest.verified",
        passed=report.passed,
        checks=report.checks_run,
        failures=len(report.failures),
    )
    return report


def verify_distinct_rosters(mine: ParsedRoster, theirs: ParsedRoster) -> VerificationReport:
    """Two teams must not share a player.

    The matchup page interleaves both rosters, so any parse that touches it can
    silently return a mixture. This is the check that catches it.
    """
    report = VerificationReport(checks_run=1)
    overlap = {p.name for p in mine.players} & {p.name for p in theirs.players}
    if overlap:
        report.failures.append(
            f"rosters_distinct: {sorted(overlap)} appear on both teams — the parse "
            "has mixed two rosters together"
        )
    return report
