"""Waiver decisions in a rolling-priority league.

This league uses "Weekly rolling list based on standings" — there is no budget.
Claiming a player costs you your PLACE IN LINE: you drop to the back of the list
and stay there until you work your way up again. FAAB bidding, which the engine
originally assumed, is meaningless here.

That makes the decision an option-value problem rather than a pricing one. The
question is never "what is this player worth" in isolation; it is:

    Is this player worth more than the best player I could still claim later,
    given that claiming now sends me to the back of the queue?

Two consequences that are easy to get backwards:

  * **A good priority makes you MORE reluctant, not less.** Sitting at #1 you
    hold the most valuable position in the league and burning it on a marginal
    add is the classic error. At #12 you have nothing to protect, so a claim is
    nearly free and the bar should be low.
  * **The bar falls as the season shortens.** Priority you never spend is worth
    nothing in January, exactly like unspent FAAB. Late in the year, claim.

The threshold below is a heuristic, not a fitted model, and is labeled as such.
It has the right shape and the right monotonicity; it has not been validated
against realized outcomes because that needs a season of the calibration ledger.

What changed when the waiver scan moved to title odds is that this module no
longer owns the SCALE, only the shape. The floor comes in from the caller,
priced through the objective actually in use. That is not a refinement: a
threshold carrying one objective's units is silently wrong the moment the
objective changes, and it changes the bot's behavior without anyone choosing to.
"""

from __future__ import annotations

from dataclasses import dataclass

import structlog

log = structlog.get_logger(__name__)

# Roughly how often a genuinely useful player hits the wire, per remaining week.
# Same figure the FAAB module used; about one meaningful add every three weeks.
USEFUL_CLAIMS_PER_WEEK = 0.33

# There is deliberately no FLOOR_ODDS_GAIN constant here any more.
#
# It was 0.005 — half a point of PLAYOFF odds — and that is a currency, not a
# quantity. When the waiver scan moved to title odds the same claim became three
# to five times more valuable, so a constant floor would have made the bot three
# to five times more claim-happy overnight as a side effect of a modeling
# change nobody chose. Scaling it by eyeball is what D7 forbids, and there was
# nothing to re-fit it against: no waiver backtest has ever existed in this
# repo, and this module's own docstring said the number was a heuristic that had
# "not been validated against realized outcomes."
#
# So the floor is supplied by the caller, priced through whatever objective the
# caller is about to price candidates with (`reference_floor` in
# jobs/waivers.py). It carries no units of its own, which is the only version of
# this number that cannot go stale the next time the objective changes.


@dataclass(frozen=True, slots=True)
class WaiverPosition:
    priority: int  # 1 = next in line
    teams: int = 10
    # True for Yahoo's "weekly rolling list based on standings", which is what
    # league 424242's settings page says it uses. The order is recomputed each
    # week from the standings, so a claim costs position for one week rather
    # than until other managers claim past you.
    #
    # NOT yet used to discount the threshold, deliberately. The reset semantics
    # are read off the setting's name and Yahoo's documentation, not observed
    # over a season in this league, and the honest response to "the cost model
    # may be pricing something that does not exist" is to stop asserting the
    # expensive version rather than to assert a cheap one with equal confidence.
    # What it does today is suppress the "you are at the back from here on"
    # claim in the alert, which was simply wrong for this waiver type.
    resets_weekly: bool = False

    @property
    def is_valuable(self) -> bool:
        """Top third of the queue. Worth protecting."""
        return self.priority <= max(1, self.teams // 3)

    @property
    def normalized(self) -> float:
        """0.0 at the back of the line, 1.0 at the front."""
        if self.teams <= 1:
            return 1.0
        return (self.teams - self.priority) / (self.teams - 1)


@dataclass(frozen=True, slots=True)
class ClaimDecision:
    player_id: str
    should_claim: bool
    odds_gain: float
    threshold: float
    reasoning: str

    @property
    def odds_gain_pp(self) -> float:
        return self.odds_gain * 100


def claim_threshold(
    position: WaiverPosition, weeks_remaining: int, *, floor: float
) -> float:
    """Minimum odds gain that justifies burning this waiver position.

    Rises with how good the position is (more to lose) and with how many weeks
    remain (more chances to use it later). Falls to the floor at the back of the
    queue or at the end of the season, where the position is worth nothing.

    `floor` is REQUIRED rather than defaulted, and for the same reason
    `build_executor` requires its `kind`: a default is how a caller silently
    inherits the units of an objective it is no longer using. It is the odds
    value of a minimum-worthwhile pickup, priced exactly as a candidate of that
    size would be — see `reference_floor` in jobs/waivers.py.

    Only the shape of the FLOOR moved out. `USEFUL_CLAIMS_PER_WEEK = 0.33` and
    the `1.0 + 3.0 * option_value` multiplier are still un-fitted magnitudes
    living here, and this module's header still says the threshold has never been
    validated against realized outcomes. The units problem was not the only
    unearned thing in this file.
    """
    remaining_opportunities = max(weeks_remaining, 0) * USEFUL_CLAIMS_PER_WEEK
    # Option value: what the position could still buy you. Scales with how near
    # the front you are and how much season is left.
    option_value = position.normalized * min(remaining_opportunities, 4.0) / 4.0
    # A top position late in a long season demands roughly 4x the floor.
    return float(floor * (1.0 + 3.0 * option_value))


def decide_claim(
    *,
    player_id: str,
    player_name: str,
    odds_gain: float,
    position: WaiverPosition,
    weeks_remaining: int,
    floor: float,
    unit: str,
    bar_multiplier: float = 1.0,
) -> ClaimDecision:
    """Claim, or hold the position for something better.

    `bar_multiplier` comes from the season posture (decide/strategy.py). The
    same player is a hold in Week 2 and a claim in Week 15, because queue
    position is worth nothing once the season ends. It is deliberately NOT
    touched by the move to title odds: it prices how fast queue position
    decays, which is orthogonal to the currency the position is measured in.

    `unit` names the currency for the user, and it is a parameter because it was
    once the string "playoff odds" hardcoded in this function. An alert that
    names the wrong objective is the cheap version of the failure AGENTS.md
    calls the worst one — a message asserting something the engine did not do.
    """
    threshold = claim_threshold(position, weeks_remaining, floor=floor) * bar_multiplier
    should = odds_gain >= threshold

    if should:
        cost = (
            "Claiming drops you to last until the list resets next week."
            if position.resets_weekly
            else "Claiming drops you to last."
        )
        reasoning = (
            f"Worth {odds_gain * 100:.2f}pp of {unit}, clearing the "
            f"{threshold * 100:.2f}pp bar for waiver position {position.priority} "
            f"of {position.teams}. {cost}"
        )
    else:
        reasoning = (
            f"Only {odds_gain * 100:.2f}pp of {unit} against a "
            f"{threshold * 100:.2f}pp bar. "
            f"At position {position.priority} of {position.teams} with "
            f"{weeks_remaining} weeks left, the queue spot is worth more than "
            "this player."
        )

    log.info(
        "waiver.claim_decision",
        player=player_name,
        claim=should,
        odds_gain=round(odds_gain, 4),
        threshold=round(threshold, 4),
    )
    return ClaimDecision(player_id, should, odds_gain, threshold, reasoning)


def free_agent_threshold(*, floor: float, bar_multiplier: float = 1.0) -> float:
    """The bar for a free agent: the claim bar with the queue-option term at zero.

    A free-agent add spends no waiver position, so the part of the claim bar
    that prices the position -- everything above the floor -- does not apply.
    What remains is the floor, the value of a minimum-worthwhile pickup.

    It was `claim.threshold * 0.25` until 2026-09-24: an un-fitted quarter of a
    bar that still moved with queue position, so the same free agent was
    skipped at the front of the queue and surfaced as ADD NOW at the back, for
    a move whose cost does not depend on the queue at all.

    `bar_multiplier` is applied for one reason: late-season postures scale the
    claim bar below 1.0x, and without it a free agent at the back of the queue
    would face a HIGHER bar than a claim that costs a queue spot. With it, a
    free agent is never held to more than a claim at any position.
    """
    return float(floor * bar_multiplier)


def decide_add(
    *,
    player_id: str,
    player_name: str,
    odds_gain: float,
    floor: float,
    unit: str,
    bar_multiplier: float = 1.0,
) -> ClaimDecision:
    """Add a free agent, or pass. No queue position is at stake.

    Separate from `decide_claim` because the reasoning is read by the user (it
    becomes the proposal's rationale). A free agent carrying `decide_claim`'s
    text would say "the queue spot is worth more than this player" about a
    move that costs no queue spot, which is a message asserting something the
    engine did not weigh.
    """
    threshold = free_agent_threshold(floor=floor, bar_multiplier=bar_multiplier)
    should = odds_gain >= threshold
    if should:
        reasoning = (
            f"Worth {odds_gain * 100:.2f}pp of {unit}, clearing the "
            f"{threshold * 100:.2f}pp bar for a minimum-worthwhile pickup. A "
            "free-agent add costs no waiver position."
        )
    else:
        reasoning = (
            f"Only {odds_gain * 100:.2f}pp of {unit} against the "
            f"{threshold * 100:.2f}pp a minimum-worthwhile pickup is worth."
        )

    log.info(
        "waiver.add_decision",
        player=player_name,
        add=should,
        odds_gain=round(odds_gain, 4),
        threshold=round(threshold, 4),
    )
    return ClaimDecision(player_id, should, odds_gain, threshold, reasoning)


def rank_claims(candidates: list[ClaimDecision]) -> list[ClaimDecision]:
    """Claimable players, best first.

    Only one claim per waiver run actually costs the position — after the first
    succeeds you are at the back anyway — so ordering matters more than the
    count.
    """
    return sorted(
        [c for c in candidates if c.should_claim], key=lambda c: -c.odds_gain
    )


def priority_after_claim(position: WaiverPosition) -> WaiverPosition:
    return WaiverPosition(priority=position.teams, teams=position.teams)


def describe_position(position: WaiverPosition) -> str:
    if position.priority == 1:
        return "1st — the most valuable position in the league; spend it carefully"
    if position.is_valuable:
        return f"{_ordinal(position.priority)} — near the front, worth protecting"
    if position.priority >= position.teams - 2:
        return f"{_ordinal(position.priority)} — near the back; claims are nearly free"
    return f"{_ordinal(position.priority)} of {position.teams}"


def _ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
