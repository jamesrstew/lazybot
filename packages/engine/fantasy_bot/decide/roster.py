"""Roster construction audit.

Every other job in this engine answers "what should I do this week." This one
answers the question a good manager actually spends their time on: **is this
roster shaped correctly for how the league is won.**

Grounded entirely in the real settings for league 424242:

    slots        QB, WR, WR, RB, RB, TE, W/R/T, K, DEF, BN x5, IR x2
    scoring      half PPR (0.5 per reception), fractional points
    playoffs     8 of 10 teams, Weeks 15-17
    waivers      weekly rolling priority list, no budget, no acquisition cap

Three consequences drive everything here.

**Bench spots are inventory, and most rosters waste them.** With free rolling
waivers and no acquisition cap, a backup at a single-start position is dead
weight: you will never start him, and the position can be replaced off the wire
the moment you need it. A backup quarterback in a one-QB league is the purest
example — he occupies a spot that could hold a lottery ticket for the weeks that
decide the season.

**Both IR slots should almost always be full.** They cost nothing, they do not
consume a bench spot, and an injured player who returns in November captures about 68%
of the title-odds value of one who plays all year at league-average strength,
and more than that for a team already comfortable in the bracket (see
sim/title.py). Empty IR slots are unpriced option value sitting on the table.

**8 of 10 make the playoffs, so the regular season is not the game.** An average
team qualifies 80% of the time -- exactly 8/10, by symmetry. Roster decisions
should be judged on what they do to Weeks 15-17, which means tolerating a weaker
October in exchange for a stronger December — the opposite of how most managers
churn.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from fantasy_bot.projections.availability import Designation, parse_designation


class Severity(StrEnum):
    ACT = "act"  # costing you something now
    CONSIDER = "consider"
    NOTE = "note"


@dataclass(frozen=True, slots=True)
class RosterFinding:
    severity: Severity
    headline: str
    detail: str
    player_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RosterPlayerView:
    player_id: str
    name: str
    position: str
    slot: str
    projection: float
    injury: str = ""

    @property
    def on_ir(self) -> bool:
        return self.slot in ("IR", "IL")

    @property
    def benched(self) -> bool:
        return self.slot == "BN"


# How many of each position a lineup can start at once, counting the flex.
# Anything beyond "starters + one cover" at a single-start position is inventory
# you are paying for and cannot use.
SINGLE_START_POSITIONS = frozenset({"QB", "TE", "K", "DEF"})
# When an absence is worth raising. A prompt for the user rather than a fitted number.
LONG_ABSENCE_WEEKS = 3

# A "backup" within this many points of the starter is not dead weight — it is a
# genuine timeshare, and either could be the right start in a given week. Only a
# clear gap means the spot is truly unusable. Without this the audit flagged a
# 7.97 tight end behind an 8.57 one as a wasted roster spot, which is wrong and
# would cost credibility on the findings that are real.
CLEARLY_BURIED_GAP = 3.0


def audit_roster(
    players: list[RosterPlayerView],
    *,
    ir_slots: int = 2,
    ir_used: int | None = None,
    flex_eligible: frozenset[str] = frozenset({"RB", "WR", "TE"}),
    weeks_absent: dict[str, int] | None = None,
) -> list[RosterFinding]:
    """Findings about roster SHAPE, ordered by what is costing you most."""
    findings: list[RosterFinding] = []

    # 0. Stashes held a long time. Advice, and never a cut: Yahoo publishes no
    # return date, so only the user or the routine can say when one stops being
    # worth a spot. Silence was the failure, with five of sixteen roster spots
    # scoring nothing in Weeks 7 and 8 and no alert ever saying so.
    gone = sorted(
        (p for p in players if (weeks_absent or {}).get(p.player_id, 0) >= LONG_ABSENCE_WEEKS),
        key=lambda p: -(weeks_absent or {})[p.player_id],
    )
    if gone:
        names = ", ".join(f"{p.name} ({(weeks_absent or {})[p.player_id]})" for p in gone)
        findings.append(
            RosterFinding(
                Severity.CONSIDER,
                f"{len(gone)} rostered player{'s have' if len(gone) > 1 else ' has'} "
                f"missed {LONG_ABSENCE_WEEKS}+ straight weeks",
                f"{names}. The bot never cuts a player for being hurt, and it cannot "
                "see a return date. Check that each is still worth a roster spot.",
                tuple(p.player_id for p in gone),
            )
        )
    by_position: dict[str, list[RosterPlayerView]] = defaultdict(list)
    for player in players:
        by_position[player.position].append(player)

    starters = [p for p in players if not p.benched and not p.on_ir]
    bench = [p for p in players if p.benched]
    on_ir = [p for p in players if p.on_ir]

    # 1. Backups at single-start positions. The clearest waste on most rosters.
    for position in sorted(SINGLE_START_POSITIONS):
        group = sorted(by_position.get(position, []), key=lambda p: -p.projection)
        redundant = [p for p in group if p.benched]
        if not redundant:
            continue
        starter = next((p for p in group if not p.benched and not p.on_ir), None)
        for spare in redundant:
            # A "backup" projecting above the starter is not a backup, it is a
            # lineup mistake, and belongs to the weekly job rather than here.
            if starter is not None and spare.projection > starter.projection:
                continue
            gap = (starter.projection - spare.projection) if starter else 0.0
            if gap < CLEARLY_BURIED_GAP:
                findings.append(
                    RosterFinding(
                        Severity.NOTE,
                        f"{spare.name} and {starter.name if starter else 'your starter'} "
                        f"are effectively the same player",
                        f"Only {gap:.1f} points apart at a position you start one of. "
                        f"That is a real timeshare rather than dead weight, but it is "
                        f"still two roster spots buying one starter — worth revisiting "
                        f"if a stash becomes available.",
                        (spare.player_id,),
                    )
                )
                continue
            findings.append(
                RosterFinding(
                    Severity.ACT,
                    f"{spare.name} is a bench {position} you will never start",
                    f"You start one {position} and {starter.name if starter else 'your starter'} "
                    f"is {gap:.1f} points ahead of him. With rolling waivers, no "
                    f"budget and no acquisition cap, {position} is replaceable off "
                    f"the wire the week you need it. "
                    f"This spot is better used on a stash for Weeks 15-17, where about "
                    f"68% of the title-odds value of a full-season upgrade still lands.",
                    (spare.player_id,),
                )
            )

    # 2a. A player on IR sitting on the bench while an IR slot is open. The most
    # direct waste there is: the move costs nothing, and the bench spot it frees
    # is a free pickup. Week 5, 2026: Reed, Pierce and Price on the bench on IR,
    # both IR slots empty -- invisible until designations were parsed at all.
    # Only the IR designation itself, which the slot certainly accepts; whether
    # this league's IR slots also take Out players is not established.
    # Yahoo's own count when the caller has it (`parse_ir_usage`); counting
    # slot codes is the fallback. An occupied IR row reads "IR", the code
    # `on_ir` expects (live page, 2026-10-17: tests/test_ir_full_page.py).
    used = len(on_ir) if ir_used is None else ir_used
    open_ir = max(0, ir_slots - used)
    stranded = [
        p for p in bench if parse_designation(p.injury) is Designation.IR
    ]
    if open_ir and stranded:
        movable = sorted(stranded, key=lambda p: -p.projection)[:open_ir]
        findings.append(
            RosterFinding(
                Severity.ACT,
                f"Move {', '.join(p.name for p in movable)} to IR",
                f"{len(stranded)} player(s) on IR sit on your bench while "
                f"{open_ir} IR slot(s) are open. The move costs nothing and frees a "
                "bench spot for a pickup. The bot makes it with the next lineup "
                "run; a player whose game has already started waits until the "
                "next week, when Yahoo unlocks him.",
                tuple(p.player_id for p in movable),
            )
        )

    # 2. Empty IR slots. Free option value.
    if open_ir and not stranded:
        empty = open_ir
        findings.append(
            RosterFinding(
                Severity.CONSIDER,
                f"{empty} of {ir_slots} IR slots empty",
                "IR slots cost nothing and do not consume a bench spot. An injured "
                "player who returns for the playoff weeks is worth most of what a "
                "healthy one is worth, so an empty IR slot is upside you are "
                "declining. Watch for a high-upside player hitting IR elsewhere in "
                "the league.",
            )
        )

    # 3. Bench players who cannot crack the lineup even at their best.
    worst_starter_by_position: dict[str, float] = {}
    for starter in starters:
        current = worst_starter_by_position.get(starter.position)
        if current is None or starter.projection < current:
            worst_starter_by_position[starter.position] = starter.projection

    flex_floor = min(
        (s.projection for s in starters if s.position in flex_eligible),
        default=0.0,
    )
    buried = [
        p
        for p in bench
        if p.position not in SINGLE_START_POSITIONS
        and p.projection < flex_floor - 2.0
        and not p.injury
    ]
    if len(buried) >= 2:
        findings.append(
            RosterFinding(
                Severity.CONSIDER,
                f"{len(buried)} healthy bench players are well behind your flex",
                "They are not injury cover — they are inventory. At least one of "
                "these spots is better spent on a player whose value is in "
                "December: a backfield handcuff, or someone returning from injury.",
                tuple(p.player_id for p in buried),
            )
        )

    # 4. Depth at positions that actually need it.
    for position, minimum in (("RB", 4), ("WR", 4)):
        healthy = [
            p for p in by_position.get(position, []) if not p.on_ir and not p.injury
        ]
        if len(healthy) < minimum:
            findings.append(
                RosterFinding(
                    Severity.NOTE,
                    f"Thin at {position} ({len(healthy)} healthy)",
                    f"{position} carries the most injury risk and fills the flex. "
                    f"Below {minimum} healthy bodies, one injury forces a bad start.",
                )
            )

    order = {Severity.ACT: 0, Severity.CONSIDER: 1, Severity.NOTE: 2}
    findings.sort(key=lambda f: order[f.severity])
    return findings
