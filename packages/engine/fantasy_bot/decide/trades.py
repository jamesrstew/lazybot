"""Trade evaluation.

A trade is valued the same way a waiver claim is: by the change it makes to
playoff probability. That framing resolves most of the arguments people have
about trades, because it prices the two things raw "player value" rankings
always get wrong.

**Roster construction.** Giving up your RB2 for a better WR3 can lower your
playoff odds even when the WR is the "better player", because you start two RBs
and three WRs and the WR displaces someone barely worse. Value is the change in
your *starting lineup* across the remaining schedule, not the change in the
quality of names you own.

**Consolidation.** Two-for-one trades reduce depth, which is only worth it if
the upgrade clears your replacement level by enough to survive a bye or an
injury. The season simulator prices that automatically, because losing depth
shows up as worse expected lineups in the weeks it bites.

Per the owner's instruction, the bot may auto-reject clearly bad offers but must
never accept or propose without approval. Auto-reject is deliberately
conservative: rejecting a fair offer costs a negotiation, but auto-accepting a
bad one costs a season.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import structlog

from fantasy_bot.sim.season import (
    SeasonState,
    TeamStrength,
    marginal_playoff_value,
)

log = structlog.get_logger(__name__)

# Clearly bad. Below this the offer is auto-rejected without a human.
AUTO_REJECT_ODDS_LOSS = -0.03  # costs 3+ points of playoff probability

# Clearly good enough to be worth the user's attention.
FLAG_ODDS_GAIN = 0.02


class Verdict(StrEnum):
    AUTO_REJECT = "auto_reject"
    REJECT_SUGGESTED = "reject_suggested"
    NEUTRAL = "neutral"
    CONSIDER = "consider"
    STRONG_ACCEPT = "strong_accept"


@dataclass(frozen=True, slots=True)
class TradeOffer:
    transaction_key: str
    # Player ids, from our side and theirs.
    giving: list[str]
    receiving: list[str]
    from_team: str = ""


@dataclass(frozen=True, slots=True)
class TradeEvaluation:
    offer: TradeOffer
    verdict: Verdict
    odds_change: float
    reasoning: str
    # True only for AUTO_REJECT. Everything else waits for the user.
    may_act_without_approval: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def odds_change_pp(self) -> float:
        return self.odds_change * 100


def evaluate_offer(
    *,
    offer: TradeOffer,
    state: SeasonState,
    current: TeamStrength,
    after_trade: TeamStrength,
    league_mean: float,
    league_sd: float,
    roster_size_after: int,
    min_roster_size: int = 14,
) -> TradeEvaluation:
    """Price an offer in playoff probability and decide what to do with it."""
    odds_change = marginal_playoff_value(
        state=state,
        current=current,
        improved=after_trade,
        league_mean=league_mean,
        league_sd=league_sd,
    )

    warnings: list[str] = []
    if roster_size_after < min_roster_size:
        warnings.append(
            f"Leaves {roster_size_after} players, below the {min_roster_size} needed to "
            "field a legal lineup through byes."
        )

    if odds_change <= AUTO_REJECT_ODDS_LOSS and not warnings:
        verdict = Verdict.AUTO_REJECT
    elif odds_change < -0.005:
        verdict = Verdict.REJECT_SUGGESTED
    elif odds_change >= FLAG_ODDS_GAIN * 2:
        verdict = Verdict.STRONG_ACCEPT
    elif odds_change >= FLAG_ODDS_GAIN:
        verdict = Verdict.CONSIDER
    else:
        verdict = Verdict.NEUTRAL

    # A roster-legality problem overrides a favorable valuation: an illegal
    # lineup forfeits games regardless of how good the players are.
    if warnings and verdict in (Verdict.CONSIDER, Verdict.STRONG_ACCEPT):
        verdict = Verdict.NEUTRAL

    reasoning = (
        f"Changes playoff odds by {odds_change * 100:+.2f}pp "
        f"(currently {state.wins}-{state.losses}, {state.weeks_remaining} weeks left). "
        f"Giving {len(offer.giving)}, receiving {len(offer.receiving)}."
    )
    if warnings:
        reasoning += " " + " ".join(warnings)

    evaluation = TradeEvaluation(
        offer=offer,
        verdict=verdict,
        odds_change=odds_change,
        reasoning=reasoning,
        # Only auto-reject is autonomous. Accepting or proposing always waits.
        may_act_without_approval=(verdict is Verdict.AUTO_REJECT),
        warnings=warnings,
    )
    log.info(
        "trade.evaluated",
        transaction_key=offer.transaction_key,
        verdict=verdict,
        odds_change=round(odds_change, 4),
    )
    return evaluation
