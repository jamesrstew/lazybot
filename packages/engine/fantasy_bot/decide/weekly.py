"""The weekly lineup decision, end to end.

Ties together the pieces that were each built and validated separately:

    projection  ->  availability gate  ->  distribution  ->  simulation
                ->  win-probability optimization  ->  advisory action

Deliberately thin. Every judgment lives in the module that owns it and was
measured there; this file only sequences them and turns the result into
something a person can act on in under a minute.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import structlog

from fantasy_bot.decide.lineup import (
    LineupDecision,
    RosterPlayer,
    select_lineup,
)
from fantasy_bot.execute.executor import Action, ActionKind
from fantasy_bot.projections.availability import (
    Designation,
    Practice,
    effective_multiplier,
    play_probability,
    reconcile_play_probability,
    reconcile_volume_multiplier,
)
from fantasy_bot.projections.distributions import ScoringDistribution, variance_multiplier
from fantasy_bot.sim.montecarlo import (
    DEFAULT_SIMULATIONS,
    SimulatedPlayer,
    simulate,
    win_probability,
)

log = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PlayerWeek:
    """Everything known about one player for one week."""

    player_id: str
    name: str
    position: str
    projection: float
    designation: Designation = Designation.NONE
    practice: Practice = Practice.UNKNOWN
    game_id: str | None = None
    # Same team -> shares passing-volume noise, and pass catchers on it compete
    # for targets. Without this the three-factor correlation model degrades to
    # game-level correlation only, losing the QB-receiver stack effect.
    team_id: str | None = None
    td_share: float | None = None
    on_bye: bool = False
    # His game has kicked off; see `lineup.optimize_expected_points`.
    locked: bool = False
    # True when Yahoo currently has this player in a starting slot.
    currently_starting: bool = False
    # The slot Yahoo has him in. Read only for a locked player, who keeps it.
    current_slot: str | None = None
    # Set only when a Claude routine supplied a better-informed estimate. It is
    # blended with the measured prior rather than replacing it — see
    # availability.reconcile_play_probability for why.
    play_probability_override: float | None = None
    override_confidence: str = "medium"
    volume_multiplier: float = 1.0

    @property
    def startable(self) -> bool:
        return not self.on_bye and self.designation not in (Designation.OUT, Designation.IR)

    def availability(self) -> float:
        if self.on_bye:
            return 0.0
        prior = play_probability(self.designation, self.practice)
        reconciled, _shift = reconcile_play_probability(
            prior=prior,
            override=self.play_probability_override,
            confidence=self.override_confidence,
        )
        return reconciled

    def availability_shift(self) -> float:
        """How far a routine moved this player from the measured prior.

        Logged every week so systematic bias in the routine shows up over a
        season rather than quietly degrading lineups.
        """
        if self.on_bye:
            return 0.0
        prior = play_probability(self.designation, self.practice)
        _, shift = reconcile_play_probability(
            prior=prior,
            override=self.play_probability_override,
            confidence=self.override_confidence,
        )
        return shift

    def adjusted_projection(self) -> float:
        """Projection conditional on playing.

        Availability is applied by the simulator as a separate gate, not folded
        in here — a player who might not play is a different event from a player
        who will play badly, and merging them corrupts the distribution shape.

        The volume multiplier is shrunk toward 1.0 at the submitted confidence,
        the same treatment play_probability already got. It used to be applied
        raw, which left one dial fully guarded and the other not guarded at all.
        """
        hurt = effective_multiplier(self.designation)
        volume = reconcile_volume_multiplier(
            submitted=self.volume_multiplier, confidence=self.override_confidence
        )
        return max(self.projection * hurt * volume, 0.0)


@dataclass(frozen=True, slots=True)
class WeeklyDecision:
    week: int
    lineup: LineupDecision
    players: dict[str, PlayerWeek]
    opponent_projection: float
    # The lineup CURRENTLY SET in Yahoo. This is the baseline that matters:
    # the user needs to know what to change from what they have, not how the
    # bot compares to a hypothetical optimizer. An earlier version compared
    # against a naive expected-points lineup and reported "no change needed"
    # while recommending a bench player into the WR slot.
    current_player_ids: tuple[str, ...] = ()
    current_win_probability: float = 0.0
    llm_input: str = "absent"  # fresh | stale | absent
    notes: list[str] = field(default_factory=list)

    @property
    def gain_vs_current(self) -> float:
        return self.lineup.win_probability - self.current_win_probability

    def changes_vs_current(self) -> tuple[list[str], list[str]]:
        """(bench these, start these) relative to what is set in Yahoo now.

        Two lists rather than pairs: the sets rarely correspond slot for slot,
        and pairing them implies a swap that did not happen.
        """
        chosen = set(self.lineup.player_ids())
        current = set(self.current_player_ids)
        return sorted(current - chosen), sorted(chosen - current)

    def _name(self, player_id: str) -> str:
        p = self.players.get(player_id)
        return p.name if p else player_id

    def summary(self) -> str:
        """One-glance instruction, stated against the lineup currently set."""
        benched, started = self.changes_vs_current()
        if not benched and not started:
            return "Your current lineup is already optimal — no changes needed."
        lines = []
        if benched:
            lines.append("BENCH:  " + ", ".join(self._name(p) for p in benched))
        if started:
            lines.append("START:  " + ", ".join(self._name(p) for p in started))
        return "\n".join(lines)

    def rationale(self) -> str:
        parts = [
            f"Win probability {self.lineup.win_probability:.1%}, against "
            f"{self.current_win_probability:.1%} with your current lineup "
            f"({self.gain_vs_current * 100:+.1f}pp)."
        ]
        benched, _ = self.changes_vs_current()
        for out in benched:
            p = self.players.get(out)
            if p is not None:
                parts.append(
                    f"{p.name} projects {p.projection:.1f} but is only "
                    f"{p.availability():.0%} to play; Yahoo shows the full number."
                )
        for player_id in self.lineup.player_ids():
            p = self.players.get(player_id)
            if p and p.availability() < 0.9:
                parts.append(f"{p.name} is {p.availability():.0%} to play.")
        if self.llm_input != "fresh":
            parts.append(f"No fresh scouting input ({self.llm_input}); numbers only.")
        parts.extend(self.notes)
        return " ".join(parts)


def decide_week(
    *,
    week: int,
    slots: list[str],
    roster: list[PlayerWeek],
    opponent_projection: float,
    opponent_sd: float = 24.0,
    n_sims: int = DEFAULT_SIMULATIONS,
    seed: int | None = None,
    llm_input: str = "absent",
) -> WeeklyDecision:
    """Produce this week's lineup decision."""
    by_id = {p.player_id: p for p in roster}

    sim_players = [
        SimulatedPlayer(
            distribution=ScoringDistribution.from_projection(
                player_id=p.player_id,
                position=p.position,
                mean=p.adjusted_projection(),
                availability=p.availability(),
                sd=_sd_for(p),
            ),
            game_id=p.game_id,
            team_id=p.team_id,
        )
        for p in roster
    ]
    matrix = simulate(sim_players, n_sims=n_sims, seed=seed)

    rng = np.random.default_rng(seed)
    opponent_total = np.maximum(rng.normal(opponent_projection, opponent_sd, n_sims), 0.0)

    lineup = select_lineup(
        slots=slots,
        players=[
            RosterPlayer(
                player_id=p.player_id,
                name=p.name,
                position=p.position,
                # Rank by availability-weighted points so the expected-points
                # starting point already reflects injury risk. Yahoo does not do
                # this, which is where much of the edge comes from.
                projection=p.adjusted_projection() * p.availability(),
                startable=p.startable,
                locked=p.locked,
                current_slot=p.current_slot if p.currently_starting else None,
            )
            for p in roster
        ],
        matrix=matrix,
        opponent_total=opponent_total,
    )

    # What is actually set in Yahoo right now, taken from each player's parsed
    # roster slot. This is the baseline the user is comparing against when they
    # read the message.
    current_ids = tuple(p.player_id for p in roster if p.currently_starting)
    current_wp = (
        win_probability(matrix.total_for(list(current_ids)), opponent_total)
        if current_ids
        else 0.0
    )

    notes: list[str] = []
    benched_out = [p.name for p in roster if p.on_bye]
    if benched_out:
        notes.append(f"On bye: {', '.join(sorted(benched_out))}.")

    decision = WeeklyDecision(
        week=week,
        lineup=lineup,
        players=by_id,
        opponent_projection=opponent_projection,
        current_player_ids=current_ids,
        current_win_probability=current_wp,
        llm_input=llm_input,
        notes=notes,
    )
    overrides = [(p.player_id, round(p.availability_shift(), 3))
                 for p in roster if p.play_probability_override is not None]
    log.info(
        "weekly.decided",
        week=week,
        win_probability=round(lineup.win_probability, 4),
        gain_vs_current=round(lineup.win_probability - current_wp, 4),
        llm_input=llm_input,
        # Calibration trail: if these skew one way all season the routine is
        # biased and the prompt or its weighting needs revisiting.
        routine_overrides=overrides,
    )
    return decision


def _sd_for(player: PlayerWeek) -> float | None:
    """Spread from the fitted curve, nudged by TD dependence.

    Returns None to let the distribution derive it, unless we have a td_share
    to apply — the adjustment is small and clamped because the out-of-sample
    signal is only r = 0.14.
    """
    if player.td_share is None:
        return None
    from fantasy_bot.projections.distributions import expected_sd

    base = expected_sd(player.adjusted_projection(), player.position)
    return base * variance_multiplier(player.td_share)


def to_action(
    decision: WeeklyDecision,
    *,
    league_key: str,
    before: dict[str, str] | None = None,
    reserve: dict[str, str] | None = None,
) -> Action:
    """Package a decision for whichever executor is in use.

    `before` is the roster as it was observed when the decision was made —
    `{player_id: slot}` — and it is part of the decision's identity, not
    decoration. A roster PUT replaces the entire week's assignment, so "set
    lineup L given current state C1" and "set lineup L given current state C2"
    are different writes: the first may be a no-op and the second may move four
    players. Hashing only the target made them the same row, which meant the
    second one was silently dropped as already-covered by D3.

    Optional because the hash must stay stable for callers that have no
    before-state to offer; omitting it reproduces the original target-only
    fingerprint rather than hashing the string "None" into a different one.
    """
    payload = {
        "slots": [
            {"index": f.index, "slot": f.slot, "player_id": f.player_id}
            for f in decision.lineup.assignments
        ]
    }
    if before is not None:
        payload["before"] = dict(sorted(before.items()))
    if reserve:
        payload["reserve"] = dict(sorted(reserve.items()))

    digest = "-".join(f"{f.index}:{f.player_id}" for f in decision.lineup.assignments)
    if before is not None:
        # Sorted, because a dict's order is an accident of how the roster was
        # read and must not change the identity of the decision.
        digest += "|from:" + ",".join(f"{k}:{v}" for k, v in sorted(before.items()))
    if reserve:
        # Only when present, so every lineup without one keeps its hash.
        digest += "|reserve:" + ",".join(f"{k}:{v}" for k, v in sorted(reserve.items()))
    # blake2b, not hash(). Python randomises string hashing per process unless
    # PYTHONHASHSEED is pinned, so the same lineup produced three different keys
    # across three interpreter runs (183079666006 / 188454250836 / 441493104937).
    # D3 requires a Yahoo write to be keyed on (league, week, decision) so that a
    # retry, a double-fire or a redeploy mid-job cannot submit twice — and a
    # redeploy is precisely when the seed changes. Latent today only because the
    # advisory executor writes nothing.
    fingerprint = hashlib.blake2b(digest.encode(), digest_size=8).hexdigest()
    return Action(
        kind=ActionKind.SET_LINEUP,
        week=decision.week,
        summary=decision.summary(),
        payload=payload,
        idempotency_key=f"{league_key}|{decision.week}|{fingerprint}",
        rationale=decision.rationale(),
    )
