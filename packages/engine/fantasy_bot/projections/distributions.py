"""Per-player weekly scoring distributions.

Everything here is fitted from four seasons (2022-2025) of nflverse weekly
scoring, converted to HALF PPR (fantasy_points_ppr minus 0.5 per reception)
because that is how league 424242 scores — 20,664 qualifying player-weeks.
`scripts/fit_variance.py` reproduces the numbers; re-run it each offseason and
update the constants below.

Two findings drive the design, and both would be lost by the usual
"projection +/- a fixed sigma" approach:

1. Spread is a predictable function of the projection itself. Coefficient of
   variation falls smoothly as expected points rise (CV ~1.5 for a 2-point
   player, ~0.45 for a 20-point player), fitting cv = a * mu^b with R^2 between
   0.94 and 0.99 across positions. So variance is derived from the projection
   rather than estimated per player from ~15 noisy games.

2. The right distribution *family* differs by position and by tier, tested by
   KS statistic against Normal / Gamma / Lognormal:
       QB, every tier         -> Normal   (KS 0.023-0.053; skew is only 0.29)
       RB/WR/TE, mu >= 7      -> Gamma    (won all 8 tested bands)
       RB/WR/TE, mu <  7      -> Lognormal
   Using Normal for a skill player systematically misprices the boom/bust
   tradeoff, which is the entire basis of win-probability lineup optimization.

QB is structurally different: its fitted exponent is -0.98, i.e. essentially
-1, which means sd is roughly *constant* (~7.4 points) no matter how good the
quarterback is. Elite QBs are not more predictable in absolute terms, only
relative to their higher floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

# cv = COEFF * mu ** EXPONENT, fitted on decile bins of leave-one-out expected
# points, on HALF-PPR scoring because that is what this league uses.
# R^2: QB .977, RB .976, WR .982, TE .925. n: 2,184 / 5,436 / 8,633 / 4,411.
#
# These were previously fitted on full-PPR points. Refitting changes the implied
# sd by at most 5.5% (WR), 4.8% (TE), 2.1% (RB) and 0.1% (QB) -- and in the
# OPPOSITE direction to the one the handoff predicted. The expectation was that
# half PPR removes a stabilising reception component and so understates WR/TE
# variance; measured, the full-PPR constants OVERSTATE half-PPR spread at every
# projection tested.
#
# Worth being clear about what this does and does not buy, because the size of
# the comment could imply more than 5%: lineup selection is the exact
# expected-points optimum and never reads sd, so nothing here changes which
# players start. It moves the win probability the alert reports, and it moves
# the simulated distributions. It is a correctness fix, not an edge.
_CV_CURVE: dict[str, tuple[float, float]] = {
    "QB": (7.408, -0.980),
    "RB": (2.512, -0.566),
    "WR": (2.645, -0.598),
    "TE": (2.181, -0.548),
}
# Kickers, fitted on 2,140 kicker weeks scored from the kicking columns (see
# projections/kicking.py -- nflverse's fantasy_points_ppr is 0.0 for every
# kicker row, so this could not be fitted from the same source as the rest).
_CV_CURVE["K"] = (1.586, -0.511)

# DEF still borrows TE's shape: nflverse carries no DEF/DST rows at all, so
# there is nothing to fit. Flagged rather than hidden -- see kicking.DEF_UNAVAILABLE.
_CV_FALLBACK = _CV_CURVE["TE"]

# Below this projection a skill player's week is dominated by whether they saw
# the field at all, and Lognormal fits materially better than Gamma.
LOW_USAGE_THRESHOLD = 7.0

# Guardrails. Without a floor, cv * mu explodes for near-zero projections; without
# a ceiling, a single optimistic projection could dominate a simulation.
_MIN_SD = 0.75
_MAX_CV = 2.0


class Family(StrEnum):
    NORMAL = "normal"
    GAMMA = "gamma"
    LOGNORMAL = "lognormal"


def expected_sd(mean: float, position: str) -> float:
    """Standard deviation implied by a projection, from the fitted CV curve."""
    mu = max(float(mean), 0.1)
    coeff, exponent = _CV_CURVE.get(position.upper(), _CV_FALLBACK)
    cv = min(coeff * mu**exponent, _MAX_CV)
    return max(cv * mu, _MIN_SD)


def choose_family(mean: float, position: str) -> Family:
    """Family selection, per the KS results documented above."""
    if position.upper() == "QB":
        return Family.NORMAL
    return Family.GAMMA if mean >= LOW_USAGE_THRESHOLD else Family.LOGNORMAL


@dataclass(frozen=True, slots=True)
class ScoringDistribution:
    """A single player's week, ready to sample.

    `availability` is kept separate from the scoring distribution on purpose. A
    player ruled out is not "a bad game" — it is a different event, and folding
    it into the shape would corrupt the conditional distribution for the weeks
    they do play. The simulator applies it as a Bernoulli gate.
    """

    player_id: str
    position: str
    mean: float
    sd: float
    family: Family
    availability: float = 1.0

    @classmethod
    def from_projection(
        cls,
        *,
        player_id: str,
        position: str,
        mean: float,
        availability: float = 1.0,
        sd: float | None = None,
    ) -> ScoringDistribution:
        mean = max(float(mean), 0.0)
        return cls(
            player_id=player_id,
            position=position.upper(),
            mean=mean,
            sd=sd if sd is not None else expected_sd(mean, position),
            family=choose_family(mean, position),
            availability=float(np.clip(availability, 0.0, 1.0)),
        )

    def sample(
        self,
        rng: np.random.Generator,
        size: int,
        *,
        shock: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw `size` scores.

        `shock` carries shared game-environment noise as standard normal
        quantiles, letting the caller correlate players in the same game (a
        shootout lifts everyone in it). Passing None samples independently.
        """
        if self.mean <= 0.0:
            return np.zeros(size)

        uniform = (
            _standard_normal_cdf(shock) if shock is not None else rng.random(size)
        )
        scores = self._quantile(uniform)

        if self.availability < 1.0:
            played = rng.random(size) < self.availability
            scores = np.where(played, scores, 0.0)
        return np.maximum(scores, 0.0)

    def _quantile(self, uniform: np.ndarray) -> np.ndarray:
        """Inverse CDF. Sampling by quantile is what makes correlation possible:
        a shared uniform drives every player in the same game."""
        from scipy import stats  # local import keeps module import cheap

        u = np.clip(uniform, 1e-9, 1 - 1e-9)
        if self.family is Family.NORMAL:
            return stats.norm.ppf(u, loc=self.mean, scale=self.sd)
        if self.family is Family.GAMMA:
            shape = (self.mean / self.sd) ** 2
            scale = self.sd**2 / self.mean
            return stats.gamma.ppf(u, shape, loc=0.0, scale=scale)
        # Lognormal, matched to the target mean and sd by moment matching.
        variance_ratio = 1.0 + (self.sd / self.mean) ** 2
        sigma = np.sqrt(np.log(variance_ratio))
        mu_log = np.log(self.mean) - 0.5 * sigma**2
        return stats.lognorm.ppf(u, sigma, loc=0.0, scale=np.exp(mu_log))


def _standard_normal_cdf(z: np.ndarray) -> np.ndarray:
    from scipy import stats

    return stats.norm.cdf(z)


# ---------------------------------------------------------------------------
# Player-specific variance
# ---------------------------------------------------------------------------
#
# An honest account of what the data supports, because it constrains how much
# weight the win-probability optimizer can carry.
#
# We tested whether individual players are reliably "boom/bust" or "safe" beyond
# what their projection implies, on 764 player-seasons (2022-2025, >=12 games,
# >=5 ppg). The spread is real — observed/predicted sd runs 0.71 at the 10th
# percentile to 1.22 at the 90th — but it is almost entirely *unforecastable*:
#
#     split-half within a season   r = -0.094
#     season N -> season N+1       r = +0.124
#
# A negative split-half means a player's first-half variance tells you nothing
# about their second half. Historical variance is therefore sampling noise, not
# a stable trait, and must not be used as a lever.
#
# Structural features do carry a weak signal. Share of points from touchdowns is
# the best of them — TDs are lumpy by construction, so this is mechanical rather
# than an artifact:
#
#     td_share -> variance ratio, same season      r = +0.324
#     td_share -> variance ratio, following season r = +0.137
#     quintile means: 0.833 / 0.955 / 0.970 / 1.010 / 1.025  (monotonic)
#
# r = 0.14 out of sample justifies a nudge, not a thesis. The adjustment below is
# therefore clamped hard. If Phase 7 calibration shows it earns nothing, delete
# it rather than widening the bounds.

_TD_SHARE_BASELINE = 0.30  # roughly the middle quintile
_TD_SHARE_SENSITIVITY = 0.5
_VARIANCE_MULTIPLIER_BOUNDS = (0.88, 1.15)


def variance_multiplier(td_share: float | None) -> float:
    """Adjust spread for how touchdown-dependent a player's scoring is.

    Returns 1.0 (no adjustment) when the input is unknown — the correct default
    given how weak the signal is.
    """
    if td_share is None or not np.isfinite(td_share):
        return 1.0
    raw = 1.0 + _TD_SHARE_SENSITIVITY * (float(td_share) - _TD_SHARE_BASELINE)
    low, high = _VARIANCE_MULTIPLIER_BOUNDS
    return float(np.clip(raw, low, high))
