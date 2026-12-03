"""Lineup selection.

**This module used to hill-climb on win probability. That was removed after it
was measured and found to be worth nothing.** The history matters, because the
reasoning that produced it is seductive and someone will propose it again.

The theory: expected points and win probability diverge in lopsided matchups, so
a large underdog should start the boom/bust player and a large favorite the safe
floor. That is true in principle. It is inert here, for a structural reason:

`projections.distributions.expected_sd()` makes standard deviation a
deterministic function of the projection. Two candidates with similar
projections therefore have near-identical distributions, and there is no
boom/bust axis left to optimize over. The variance model mathematically voids
the optimizer built on top of it.

Measured, choosing on a 60k-sim matrix and scoring on an INDEPENDENT 200k-sim
draw, 80 random rosters per scenario:

    big underdog   -0.0017pp    median 0.0000    changed nothing 98% of the time
    even           -0.0020pp    median 0.0000
    big favorite   +0.0008pp    median 0.0000

Repeating it with realistic availability variation, against an
availability-weighted baseline, gives +0.02pp at best. For scale: one projected
point is worth roughly 1.2pp, and availability weighting alone is worth +12.9pp
in a week with two injured starters.

The earlier unit tests "proved" the optimizer worked only because they
hand-constructed a SAFE(12.0, sd 4.0) / BOOM(11.0, sd 13.0) pair with sd
overridden by hand. `expected_sd(11.0, "WR")` returns 6.94. The tests used a
spread the model cannot produce.

**The objective was never the problem.** P(season wins >= k) is monotone
increasing in every week's win probability, so maximizing weekly P(win) also
maximizes playoff and title odds — it is the right thing to optimize. What is
missing is anything to optimize *over*.

**Before reintroducing it**, produce a per-player variance model that generates
real dispersion at fixed projection AND survives out-of-sample validation. We
already tried: historical variance is unforecastable (split-half r = -0.094) and
TD-share carries only r = 0.137. The prerequisite is not met today. If it is met
later, rebuilding this is correct rather than a regression.

What remains here is worth keeping:

  * The assignment is solved EXACTLY as a linear assignment problem. Greedy
    per-slot filling is not equivalent and gives up real points — filling the
    flex first can strand the only remaining RB.
  * Projections are availability-weighted before assignment. That is the whole
    edge, and Yahoo does not do it.
  * Win probability is still simulated, for REPORTING. Telling the user their lineup
    wins 40% of the time is useful; using that number to pick the lineup is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import structlog
from scipy.optimize import linear_sum_assignment

from fantasy_bot.sim.montecarlo import SimulationMatrix, win_probability

log = structlog.get_logger(__name__)

# Yahoo slot codes -> the positions that may fill them.
SLOT_ELIGIBILITY: dict[str, frozenset[str]] = {
    "QB": frozenset({"QB"}),
    "RB": frozenset({"RB"}),
    "WR": frozenset({"WR"}),
    "TE": frozenset({"TE"}),
    "W/R": frozenset({"WR", "RB"}),
    "W/T": frozenset({"WR", "TE"}),
    "W/R/T": frozenset({"WR", "RB", "TE"}),
    "Q/W/R/T": frozenset({"QB", "WR", "RB", "TE"}),
    "K": frozenset({"K"}),
    "DEF": frozenset({"DEF"}),
}

BENCH_SLOTS = frozenset({"BN", "IR"})


@dataclass(frozen=True, slots=True)
class RosterPlayer:
    player_id: str
    name: str
    position: str
    projection: float
    # False for bye weeks and ruled-out players.
    startable: bool = True
    # His game has kicked off, so Yahoo will not move him. A locked starter
    # keeps `current_slot`; a locked bench player stays on the bench.
    locked: bool = False
    current_slot: str | None = None


@dataclass(frozen=True, slots=True)
class SlotFill:
    """One filled roster slot.

    Keyed by *index*, never by slot name: a real lineup has duplicate slot names
    (RB, RB, WR, WR, WR) and a name-keyed mapping silently collapses them,
    producing a lineup that is short several players.
    """

    index: int
    slot: str
    player_id: str


@dataclass(frozen=True, slots=True)
class LineupDecision:
    assignments: tuple[SlotFill, ...]
    win_probability: float
    expected_points: float

    def player_ids(self) -> list[str]:
        return [fill.player_id for fill in self.assignments]





def eligible_players(slot: str, players: list[RosterPlayer]) -> list[RosterPlayer]:
    allowed = SLOT_ELIGIBILITY.get(slot, frozenset())
    return [p for p in players if p.startable and p.position in allowed]


# Far below any projection's precision (Yahoo publishes hundredths), so it only
# ever breaks an exact tie.
SAME_SLOT_PREFERENCE = 1e-6


def optimize_expected_points(
    slots: list[str], players: list[RosterPlayer]
) -> tuple[SlotFill, ...]:
    """Exact expected-points optimum via linear assignment.

    Greedy slot-filling is *not* equivalent and gives up real points: filling
    W/R/T first can strand the only remaining RB. The Hungarian algorithm solves
    it exactly at negligible cost.

    Players whose games have kicked off are fixed, not chosen. A locked starter
    holds his current slot and the rest of the lineup is solved around him; a
    locked bench player cannot come in. Without this, the Sunday sweep after a
    Thursday game re-solved from scratch, wanted to move the Thursday player,
    and the writer refused the entire lineup -- on exactly the morning late
    injury news made the sweep matter.
    """
    open_slots = list(range(len(slots)))
    pinned: list[SlotFill] = []
    for player in players:
        if not (player.locked and player.current_slot):
            continue
        index = next((i for i in open_slots if slots[i] == player.current_slot), None)
        if index is None:
            # A slot this league does not have. He is left out of the decision,
            # and the writer leaves an unnamed locked player exactly where he is.
            continue
        open_slots.remove(index)
        pinned.append(SlotFill(index=index, slot=slots[index], player_id=player.player_id))

    startable = [p for p in players if p.startable and not p.locked]
    if not startable or not open_slots:
        return tuple(sorted(pinned, key=lambda f: f.index))

    # Rows = slots, columns = players. Ineligible pairs get a large finite cost
    # so the solver still returns a complete assignment when a slot cannot be
    # legally filled (a bye-week hole) rather than failing outright.
    ineligible_cost = 1e6
    cost = np.full((len(open_slots), len(startable)), ineligible_cost)
    for i, slot_index in enumerate(open_slots):
        allowed = SLOT_ELIGIBILITY.get(slots[slot_index], frozenset())
        for j, player in enumerate(startable):
            if player.position in allowed:
                cost[i, j] = -player.projection  # maximize points
                if player.current_slot == slots[slot_index]:
                    # A tie keeps him where he is. Two equal WRs swapping WR
                    # and W/R/T is no gain, and on game day it moves a player
                    # whose lock was not read, which refuses the whole PUT.
                    cost[i, j] -= SAME_SLOT_PREFERENCE

    rows, cols = linear_sum_assignment(cost)
    fills = pinned + [
        SlotFill(
            index=open_slots[i], slot=slots[open_slots[i]], player_id=startable[j].player_id
        )
        for i, j in zip(rows, cols, strict=True)
        if cost[i, j] < ineligible_cost
    ]
    return tuple(sorted(fills, key=lambda f: f.index))


def select_lineup(
    *,
    slots: list[str],
    players: list[RosterPlayer],
    matrix: SimulationMatrix,
    opponent_total: np.ndarray,
) -> LineupDecision:
    """Choose the lineup and report how it is expected to do.

    Selection is the exact expected-points optimum over availability-weighted
    projections. The simulation is used only to report win probability — see the
    module docstring for why searching on it was removed.

    `naive` is the same assignment over RAW projections, which is what Yahoo's
    optimize button and a human reading the app would start. That is the
    comparison worth showing: it is where the measured edge actually appears.
    """
    by_id = {p.player_id: p for p in players}
    chosen = optimize_expected_points(slots, players)

    def points(fills: tuple[SlotFill, ...]) -> float:
        return sum(by_id[f.player_id].projection for f in fills)

    chosen_wp = win_probability(
        matrix.total_for([f.player_id for f in chosen]), opponent_total
    )
    log.info(
        "lineup.selected",
        slots=len(chosen),
        win_probability=round(chosen_wp, 4),
        expected_points=round(points(chosen), 2),
    )
    return LineupDecision(
        assignments=chosen,
        win_probability=chosen_wp,
        expected_points=points(chosen),
    )
