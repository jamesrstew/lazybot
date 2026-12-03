"""FAAB bidding, priced in playoff probability.

**NOT USED BY THIS LEAGUE.** Couch Potato League (424242) runs a weekly
rolling priority list with no budget, so claims cost queue position rather than
cash — see decide/waiver_priority.py, which is what the waiver job actually
calls. This module is kept because the logic is sound and tested, and a future
league may well use FAAB. It is dead code today; do not wire it back in without
first checking `LeagueSettings.uses_budget`.


Most managers bid on a player's perceived quality. That is the wrong unit. What
a claim is worth is the playoff probability it buys *you*, in *your* situation,
and that varies enormously between teams looking at the same player: measured on
the season simulator, an identical +1.5 ppg upgrade is worth +4.45pp of playoff
odds at 3-4 and +0.21pp at 7-0 — a factor of twenty.

Three principles the arithmetic below encodes.

1. **Unspent budget is worthless.** FAAB has no salvage value in December. The
   only reason to hold money back is to buy something better later, so the
   reserve should shrink as the season does. A manager sitting on $60 in Week 13
   has made an error, not a prudent decision.

2. **Bid what it is worth to you, not what it takes to win.** Bidding your true
   valuation is the right policy in a blind auction: overpaying relative to
   value destroys more than losing the player does, and shading below value only
   loses auctions you wanted to win.

3. **A claim competes with its own alternatives.** The value of a player is not
   their projection — it is the improvement over whoever they replace in the
   lineup. A 12-point WR is worth nothing to a team already starting three
   better ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import structlog

log = structlog.get_logger(__name__)

# Below this, a claim is noise and not worth a roster spot or the transaction.
MIN_MEANINGFUL_ODDS_GAIN = 0.005  # 0.5 percentage points

# Never commit more than this share of remaining budget to one claim, regardless
# of value. Guards against a single mis-projection emptying the account.
MAX_SINGLE_BID_FRACTION = 0.6

# Typical count of genuinely useful waiver additions left in a season, per week
# remaining. Fitted loosely rather than measured: roughly one meaningful add
# every three weeks in a competitive league.
USEFUL_CLAIMS_PER_WEEK = 0.33


@dataclass(frozen=True, slots=True)
class BidContext:
    remaining_budget: int
    weeks_remaining: int
    # Historical winning bids in this league, as a fraction of starting budget.
    # Used only to sanity-check, never to set the bid.
    league_median_winning_bid: float | None = None


@dataclass(frozen=True, slots=True)
class BidRecommendation:
    player_id: str
    bid: int
    odds_gain: float
    reasoning: str
    worth_claiming: bool

    @property
    def odds_gain_pp(self) -> float:
        return self.odds_gain * 100


def recommend_bid(
    *,
    player_id: str,
    odds_gain: float,
    context: BidContext,
) -> BidRecommendation:
    """Convert a playoff-odds gain into a dollar bid.

    The core of it: this claim's value is compared against the total value we
    expect to have the chance to buy with the same money over the rest of the
    season. Spend the share of the budget that this claim represents of that
    total.
    """
    if odds_gain < MIN_MEANINGFUL_ODDS_GAIN:
        return BidRecommendation(
            player_id,
            0,
            odds_gain,
            f"Worth only {odds_gain * 100:.2f}pp of playoff odds — below the "
            f"{MIN_MEANINGFUL_ODDS_GAIN * 100:.1f}pp bar. Not worth a roster spot.",
            worth_claiming=False,
        )

    if context.remaining_budget <= 0:
        return BidRecommendation(
            player_id, 0, odds_gain, "No FAAB budget remaining.", worth_claiming=False
        )

    # How many comparable opportunities are left? Fewer remaining weeks means
    # less reason to hold anything back.
    expected_future_claims = max(
        context.weeks_remaining * USEFUL_CLAIMS_PER_WEEK, 0.0
    )
    # This claim is one of (1 + expected future). Its share of the budget scales
    # with how much of the remaining opportunity set it represents.
    share = 1.0 / (1.0 + expected_future_claims)

    # Scale by how large this gain is relative to a "typical" useful claim. A
    # 5pp add deserves more than a 1pp add, superlinearly, because chances to
    # move playoff odds that much are rare.
    typical_gain = 0.02  # 2pp
    intensity = float(np.clip(odds_gain / typical_gain, 0.25, 3.0))

    raw_fraction = float(np.clip(share * intensity, 0.0, MAX_SINGLE_BID_FRACTION))
    bid = int(round(context.remaining_budget * raw_fraction))
    bid = max(bid, 1)  # a claim worth making is worth at least $1

    reasoning = (
        f"Worth {odds_gain * 100:.2f}pp of playoff odds. With {context.weeks_remaining} "
        f"weeks left we expect ~{expected_future_claims:.1f} more useful claims, so this "
        f"one warrants {raw_fraction:.0%} of the remaining ${context.remaining_budget}."
    )
    if context.league_median_winning_bid is not None:
        reasoning += (
            f" League median winning bid is "
            f"{context.league_median_winning_bid:.0%} of starting budget."
        )

    log.info(
        "faab.bid", player_id=player_id, bid=bid, odds_gain=round(odds_gain, 4),
        fraction=round(raw_fraction, 3),
    )
    return BidRecommendation(player_id, bid, odds_gain, reasoning, worth_claiming=True)
