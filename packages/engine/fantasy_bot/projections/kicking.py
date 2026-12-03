"""Kicker scoring, and the data trap that makes it necessary.

**nflverse's `fantasy_points_ppr` column is 0.0 for every kicker row.** Across
2022-2025, 1,086 kicker weeks have a mean of 0.001 and a max of 0.600, while the
same rows carry `fg_made` averaging 1.72 and `pat_made` averaging 2.21. The
scoring data is there; it is simply not in the column everything else reads.

That is a live trap rather than a curiosity: any ingest that reads
`fantasy_points_ppr` uniformly will project every kicker at zero, the optimizer
will treat the K slot as worthless, and nobody will notice because a kicker
scoring 8 instead of 0 does not look like a bug in a box score. Kickers are
roughly 7-8% of a lineup's points.

Computed properly from the kicking columns, kickers are a well-behaved and
notably *low-variance* position:

    mean 8.16   median 8.00   sd 4.60   skew 0.59
    p10 3.0     p90 14.0      P(under 1 point) 1.7%
    fitted cv = 1.586 * mu^(-0.511)

The low P(zero) matters — a kicker almost never busts completely, which makes
the position a floor play rather than the coin flip it is often treated as.

DEF/DST is a separate and unsolved problem: nflverse's player stats contain
**zero** DEF rows. There is no source here at all, so `DEF_UNAVAILABLE` exists to
make that explicit rather than let a silent zero through.
"""

from __future__ import annotations

from dataclasses import dataclass

# Standard Yahoo kicker scoring. Leagues vary on long-FG bonuses and the miss
# penalty; read the real values from league settings once that endpoint exists.
FG_POINTS_BY_DISTANCE: dict[str, int] = {
    "fg_made_0_19": 3,
    "fg_made_20_29": 3,
    "fg_made_30_39": 3,
    "fg_made_40_49": 4,
    "fg_made_50_59": 5,
    "fg_made_60_": 5,
}
PAT_POINTS = 1
MISSED_FG_PENALTY = -1

# Fitted on 2,140 kicker weeks where the kicker actually attempted something.
KICKER_CV_CURVE = (1.586, -0.511)
KICKER_MEDIAN_POINTS = 8.0

# nflverse has no DEF/DST rows at all. Anything asking for a DEF projection from
# this data is asking for something that does not exist.
DEF_UNAVAILABLE = "nflverse player stats contain no DEF/DST rows"


class ScoringDataUnavailableError(RuntimeError):
    """Raised rather than silently returning zero for a position we cannot score."""


@dataclass(frozen=True, slots=True)
class KickerWeek:
    """Raw kicking line for one week."""

    fg_made_0_19: int = 0
    fg_made_20_29: int = 0
    fg_made_30_39: int = 0
    fg_made_40_49: int = 0
    fg_made_50_59: int = 0
    fg_made_60_: int = 0
    pat_made: int = 0
    fg_missed: int = 0

    def attempted_anything(self) -> bool:
        return any(
            (
                self.fg_made_0_19,
                self.fg_made_20_29,
                self.fg_made_30_39,
                self.fg_made_40_49,
                self.fg_made_50_59,
                self.fg_made_60_,
                self.pat_made,
                self.fg_missed,
            )
        )


def kicker_points(week: KickerWeek) -> float:
    """Fantasy points from a kicking line.

    Never read `fantasy_points_ppr` for a kicker — it is always zero.
    """
    total = 0.0
    for field, points in FG_POINTS_BY_DISTANCE.items():
        total += getattr(week, field, 0) * points
    total += week.pat_made * PAT_POINTS
    total += week.fg_missed * MISSED_FG_PENALTY
    return float(total)


def assert_scoreable(position: str, points: float, *, source: str = "") -> None:
    """Guard against the silent-zero failure.

    A kicker or defense projected at zero is almost always a data problem, not a
    real projection, and it is invisible downstream: the optimizer simply treats
    the slot as worthless and starts whoever. Fail loudly instead.
    """
    pos = position.upper()
    if pos not in ("K", "DEF", "DST"):
        return
    if points > 0.5:
        return
    detail = f" (source: {source})" if source else ""
    if pos in ("DEF", "DST"):
        raise ScoringDataUnavailableError(
            f"DEF projected at {points:.2f}{detail}. {DEF_UNAVAILABLE}. "
            "Supply a DEF projection from another source rather than scoring zero."
        )
    raise ScoringDataUnavailableError(
        f"Kicker projected at {points:.2f}{detail}. nflverse fantasy_points_ppr is "
        "always 0.0 for kickers — compute from the kicking columns with "
        "kicker_points() instead."
    )
