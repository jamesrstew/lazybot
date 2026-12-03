"""Probability a player actually takes the field.

This is the highest-value quantity in the system. Yahoo publishes a designation
but never a probability, and it does not discount its projection for injury at
all — a doubtful running back still shows his full number. Getting this right is
worth +6.1pp of win probability on a 25%-to-play stud (see decide/lineup.py).

Every rate below is MEASURED, not assumed, from nflverse injury reports joined to
weekly stats, 2022-2025. The population is restricted to fantasy-relevant
starters (>=6 games and >=6 ppg in that season) because those are the only
players a lineup decision is ever about, and because their appearance in the
stats file is a reliable "played" signal — across all skill players the signal
is polluted by deep-bench bodies who dress but never record a stat.

    designation      practice     n      P(played)
    ------------------------------------------------
    (none)           -            2,247    92.4%     <- healthy baseline
    Questionable     Full           159    85.5%
    Questionable     Limited        632    67.9%
    Questionable     DNP            151    51.0%
    Questionable     (overall)      958    68.1%
    Doubtful         -              118     0.8%
    Out              -              632     0.0%

Two things worth internalizing:

1. The practice split spans 51% to 85.5%. "Questionable" alone is nearly
   uninformative; "Questionable + practice status" is strongly predictive. Any
   system that stops at the designation is discarding most of the signal.

2. Doubtful means Out. At 0.8% across 118 starter-weeks, treating Doubtful as
   anything other than "will not play" is a mistake.

The healthy baseline is 92.4% rather than 100% because byes, healthy scratches,
and unreported issues all land in the same bucket. Rates here are therefore
directly comparable to one another and are what the simulator wants.

When a Questionable player DOES play, they produce at 0.85x a healthy
comparable (10.73 vs 12.62 PPR) — hence PLAYING_HURT_MULTIPLIER.
"""

from __future__ import annotations

from enum import StrEnum


class Designation(StrEnum):
    NONE = "none"
    QUESTIONABLE = "questionable"
    DOUBTFUL = "doubtful"
    OUT = "out"
    IR = "ir"


class Practice(StrEnum):
    FULL = "full"
    LIMITED = "limited"
    DNP = "dnp"
    UNKNOWN = "unknown"


# Measured P(played). Keys are (designation, practice); practice is ignored where
# it carried no additional signal in the data.
_MEASURED: dict[tuple[Designation, Practice], float] = {
    (Designation.QUESTIONABLE, Practice.FULL): 0.855,
    (Designation.QUESTIONABLE, Practice.LIMITED): 0.679,
    (Designation.QUESTIONABLE, Practice.DNP): 0.510,
    (Designation.QUESTIONABLE, Practice.UNKNOWN): 0.681,
}

_BY_DESIGNATION: dict[Designation, float] = {
    Designation.NONE: 0.924,
    Designation.QUESTIONABLE: 0.681,
    # 0.8% over 118 starter-weeks. Rounded to 0.01 rather than 0.008 to avoid
    # implying more precision than 118 observations support.
    Designation.DOUBTFUL: 0.01,
    Designation.OUT: 0.0,
    Designation.IR: 0.0,
}

# Production when a Questionable player suits up, relative to healthy.
PLAYING_HURT_MULTIPLIER = 0.85

# How much of a designated player's level lasts over his team's NEXT six games,
# relative to an undesignated player's -- what a season-long valuation should
# charge, as opposed to `play_probability`, which is about the next game only.
# Fitted by `scripts/probe_injury_persistence.py`, nflverse 2022-2025,
# RB/WR/TE/QB, a missed game counting as zero, the baseline restricted to
# players who actually played (or were on bye) that week:
#
#     status                  n    player-seasons  pooled  95% (player-season)
#     questionable+doubtful   338  218             0.902   [0.830, 0.972]
#     out                     190  104             0.655   [0.564, 0.757]
#
# by season, Q+D 0.835 0.925 1.002 0.851 and Out 0.634 0.728 0.710 0.611. The
# first fit (0.945 / 0.686) let IR, suspended and cut players into the
# baseline; a fresh-eyes review caught it. That review's own bootstrap put the
# Q+D interval at [0.869, 1.02], including 1.0 -- so treat Questionable as a
# small, not firmly established, effect.
#
# Doubtful alone is 35 observations running 0.59 to 1.16 by season, so it takes
# the pooled figure (D7). IR is NOT measured -- IR players are absent from the
# weekly injury report -- and stays at 0.0: a player on IR misses at least four
# games, so it is the one designation where a hole is closer to the truth than
# a one-week absence.
#
# Why it exists: the waiver scan priced the starter a pickup displaces at this
# week's effective points and then held the difference for the rest of the
# season. An Out starter became a 0-point hole forever, and a Questionable one
# 0.681 of himself forever, so almost any free agent read as a large permanent
# upgrade -- a proposal to cut a bench player for someone worse from next week.
LASTING_SHARE: dict[Designation, float] = {
    Designation.NONE: 1.0,
    Designation.QUESTIONABLE: 0.902,
    Designation.DOUBTFUL: 0.902,
    Designation.OUT: 0.655,
    Designation.IR: 0.0,
}


def play_probability(
    designation: Designation | str = Designation.NONE,
    practice: Practice | str = Practice.UNKNOWN,
) -> float:
    """Measured prior for whether a player takes the field.

    This is what the engine uses with no other information. A Claude routine may
    override it when beat reporting says something the designation does not, but
    the prior is good enough that overriding on no information makes it worse.
    """
    d = Designation(designation) if not isinstance(designation, Designation) else designation
    p = Practice(practice) if not isinstance(practice, Practice) else practice

    specific = _MEASURED.get((d, p))
    if specific is not None:
        return specific
    return _BY_DESIGNATION.get(d, _BY_DESIGNATION[Designation.NONE])


def effective_multiplier(
    designation: Designation | str = Designation.NONE,
    practice: Practice | str = Practice.UNKNOWN,
) -> float:
    """Scale a projection for the chance a Questionable player is limited.

    Applies only to Questionable: an Out player is handled by the availability
    gate, and a healthy player needs no adjustment.
    """
    d = Designation(designation) if not isinstance(designation, Designation) else designation
    return PLAYING_HURT_MULTIPLIER if d is Designation.QUESTIONABLE else 1.0


def parse_designation(raw: str | None) -> Designation:
    """Map the many spellings Yahoo, Sleeper, and nflverse use onto one enum."""
    if not raw:
        return Designation.NONE
    text = raw.strip().lower()
    if text in ("o", "out"):
        return Designation.OUT
    # The rest of Yahoo's status legend, every one of which means he will not
    # play this week: NA "Inactive: Coach's Decision or Not on Roster", SUSP
    # "Suspended", and the reserve lists COVID-19, CEL (Commissioner Exempt),
    # DNR (Did Not Report), EX (Exemption), RET (Retired). NFI-A is the
    # preseason active-list form of a non-football injury. Out rather than IR:
    # several are short, and none is a reason the IR guards should treat him as
    # option value.
    if text in ("na", "susp", "suspended", "cel", "dnr", "ex", "ret", "nfi-a") or (
        text.startswith(("covid", "reserve"))
    ):
        return Designation.OUT
    # Yahoo's reserve lists carry suffixes once the injury code is read at all
    # ("IR-R", "PUP-R", "NFI-R"); every one of them is a player who will not play.
    if text.startswith(("ir", "pup", "nfi")) or "injured reserve" in text:
        return Designation.IR
    if text in ("d", "doubtful"):
        return Designation.DOUBTFUL
    if text in ("q", "questionable", "gtd", "game-time decision"):
        return Designation.QUESTIONABLE
    return Designation.NONE


def parse_practice(raw: str | None) -> Practice:
    if not raw:
        return Practice.UNKNOWN
    text = raw.strip().lower()
    if "did not" in text or text == "dnp":
        return Practice.DNP
    if "limited" in text:
        return Practice.LIMITED
    if "full" in text:
        return Practice.FULL
    return Practice.UNKNOWN


# ---------------------------------------------------------------------------
# Reconciling a routine's estimate with the measured prior
# ---------------------------------------------------------------------------
#
# The priors above rest on 3,956 observed starter-weeks. A Claude routine's
# estimate rests on whatever it read this morning. Sometimes that is genuinely
# better information — a beat writer reporting a player will be a decoy is not
# in any base rate — and sometimes it is an LLM over-reacting to a dramatic
# headline.
#
# Letting the override win outright, which is what the code did before, means a
# single miscalibrated run can move the highest-value input in the system to an
# arbitrary value. Shrinking it toward the measured prior bounds that damage
# without discarding real information.
#
# Weight rises with the routine's own stated confidence and never reaches 1.0:
# the base rate always retains a vote, because it is the better estimate
# whenever the routine is wrong and it costs little whenever the routine is
# right.

_OVERRIDE_WEIGHT: dict[str, float] = {
    "low": 0.25,
    "medium": 0.50,
    "high": 0.75,
}


def reconcile_play_probability(
    *,
    prior: float,
    override: float | None,
    confidence: str = "medium",
) -> tuple[float, float]:
    """Blend a routine's play probability with the measured prior.

    Returns (reconciled, shift) where `shift` is how far the blend moved from the
    prior. Callers log `shift` so systematic bias in the routine becomes visible
    over a season instead of silently degrading lineups.
    """
    if override is None:
        return prior, 0.0
    weight = _OVERRIDE_WEIGHT.get(str(confidence).lower(), 0.50)
    clamped = min(max(float(override), 0.0), 1.0)
    blended = weight * clamped + (1.0 - weight) * prior
    return blended, blended - prior


def reconcile_volume_multiplier(
    *,
    submitted: float,
    confidence: str = "medium",
) -> float:
    """Shrink a routine's volume multiplier toward 1.0 by the same weights.

    This dial had neither shrinkage nor a designation guard, which made it the
    one unguarded path from a hallucination to a benched starter.
    `play_probability` is protected twice over — blended with a prior that rests
    on 3,956 observed starter-weeks, and rejected outright below 0.85 for a
    player the league has not designated — precisely because the schema's own
    comment records that shrinkage alone was not enough. None of that applied
    here: `adjusted_projection()` multiplies `volume_multiplier` in raw, and
    `confidence` was ignored.

    The gap is not theoretical. A single 0.4 on a healthy, undesignated
    20-point receiver takes him to 8.0 and benches him unsupervised, which is
    the same 6-8pp mistake the play_probability guard exists to prevent, reached
    through the field next to it. Shrinking at the stated confidence turns that
    worst case into 0.55 at high confidence and 0.85 at low.
    """
    weight = _OVERRIDE_WEIGHT.get(str(confidence).lower(), 0.50)
    return 1.0 + weight * (float(submitted) - 1.0)
