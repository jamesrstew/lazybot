"""Name normalization for player matching.

Matching on names is the fallback, not the primary path, and it is the single
most dangerous operation in the system: a wrong match silently projects one
player's production onto another and puts the wrong body in a lineup. Everything
here is built to make matches *conservative* — normalize aggressively so real
matches survive formatting differences, then let the caller refuse anything
ambiguous.

Real cases this handles, taken from the 2026 nflverse roster and Sleeper dumps:
  "Ja'Marr Chase"        vs "JaMarr Chase"
  "Marvin Harrison Jr."  vs "Marvin Harrison"
  "D.J. Moore"           vs "DJ Moore"
  "Amon-Ra St. Brown"    vs "Amon Ra St Brown"
"""

from __future__ import annotations

import re
import unicodedata

# Generational suffixes carry no identity — two different players are never
# distinguished *only* by these — but they are inconsistently present across
# sources, so they are stripped before comparison.
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WHITESPACE = re.compile(r"\s+")

# Team abbreviations that differ across sources. nflverse spelling is canonical.
TEAM_ALIASES = {
    "JAX": "JAC",
    "LAR": "LA",
    "WSH": "WAS",
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    "SL": "LA",
    "SD": "LAC",
    "OAK": "LV",
    "STL": "LA",
}

# Yahoo slot codes -> the position a player is actually listed at.
POSITION_ALIASES = {
    "PK": "K",
    "DST": "DEF",
    "D/ST": "DEF",
    "DEF": "DEF",
    "FB": "RB",
}


def normalize_name(name: str) -> str:
    """Collapse a display name to a comparable key.

    "Amon-Ra St. Brown" -> "amon ra st brown"
    "Marvin Harrison Jr." -> "marvin harrison"
    """
    if not name:
        return ""
    # Decompose accents: "Mecole Hardman" style sources sometimes carry them.
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))

    lowered = ascii_only.lower()
    # Hyphens and periods separate words in some sources and vanish in others.
    # Turning them into spaces (not deleting them) keeps "St. Brown" -> "st brown"
    # rather than the misleading "stbrown".
    spaced = lowered.replace("-", " ").replace(".", " ")
    cleaned = _NON_ALNUM.sub("", spaced)
    parts = _WHITESPACE.sub(" ", cleaned).strip().split(" ")

    # Only strip a suffix from the end, and never if it is the whole name.
    while len(parts) > 1 and parts[-1] in _SUFFIXES:
        parts.pop()

    return " ".join(_merge_initials(parts))


def _merge_initials(parts: list[str]) -> list[str]:
    """Join runs of single letters: ["d","j","moore"] -> ["dj","moore"].

    "D.J. Moore" normalizes to three tokens while "DJ Moore" gives two. Without
    this they never match. Only *runs* of single letters merge, so "t j
    hockenson" collapses correctly while a genuine one-letter surname is left
    alone.
    """
    merged: list[str] = []
    run: list[str] = []
    for part in parts:
        if len(part) == 1 and part.isalpha():
            run.append(part)
            continue
        if run:
            merged.append("".join(run))
            run = []
        merged.append(part)
    if run:
        merged.append("".join(run))
    return merged


def normalize_team(team: str | None) -> str:
    """Canonicalize a team abbreviation to nflverse spelling. '' when unknown."""
    if not team:
        return ""
    upper = team.strip().upper()
    return TEAM_ALIASES.get(upper, upper)


def normalize_position(position: str | None) -> str:
    if not position:
        return ""
    upper = position.strip().upper()
    return POSITION_ALIASES.get(upper, upper)


def match_key(name: str, position: str | None, team: str | None) -> tuple[str, str, str]:
    """The tuple used for fallback matching. Team is included but callers should
    treat a team mismatch as weak evidence — players change teams mid-season and
    sources refresh at different cadences."""
    return (normalize_name(name), normalize_position(position), normalize_team(team))
