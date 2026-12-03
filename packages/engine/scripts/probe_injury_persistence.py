"""How much of an injured player's healthy level lasts past this week?

    poetry run python scripts/probe_injury_persistence.py
    poetry run python scripts/probe_injury_persistence.py --cache DIR   # inj{y}.csv, w{y}.csv

This is what fits `LASTING_SHARE` in `projections/availability.py`.

The waiver scan prices a held pickup as a PERMANENT mean shift over the starter
he displaces. It used to measure that displaced starter at this week's
`effective_points`, which is 0.0 for an Out player and 0.681 of his projection
for a Questionable one -- so a one-week absence was priced as a permanent hole,
and almost any free agent looked like a large season-long upgrade. What the
valuation needs instead is how much of his level shows up AFTER this week.

Measured on nflverse 2022-2025, regular season, RB/WR/TE/QB, half-PPR:

  * healthy level = his mean over games played earlier in the same season
    (at least two, and at least `MIN_LEVEL` so he is someone a starter could
    be);
  * forward = his mean over his team's next `HORIZON` games after week t, a
    missed game counting as zero -- the same six-game horizon, and the same
    "a miss adds nothing" rule, as `UPGRADE_RETENTION`;
  * slope of forward on level through the origin, per week-t report status,
    divided by the slope for players with no status that week. The ratio is
    what is charged: an undesignated player's projection already prices
    ordinary regression and injury risk, and both cancel in it.

Timing, which decides what "week t" means. The waiver scan runs Tuesday, when
Yahoo still shows the designation from the report for the game just played --
this probe's week t. The forward window t+1..t+6 is then exactly the games
ahead of the scan, so excluding week t drops nothing the held valuation needs.
If a status is instead a FRESH designation for the upcoming game, the held
valuation misses that one game's extra absence: it undervalues the pickup,
which is the conservative direction for a move that ends in a drop. The
one-week branch (streamers, playoff weeks) prices the upcoming game with
`effective_points` either way.

IR is not measured: IR players do not appear on the weekly injury report.
"""

from __future__ import annotations

import argparse
import io
import pathlib

import httpx
import numpy as np
import pandas as pd

from fantasy_bot.projections.availability import LASTING_SHARE, Designation

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
SEASONS = (2022, 2023, 2024, 2025)
POSITIONS = {"RB", "WR", "TE", "QB"}
HORIZON = 6
MIN_LEVEL = 8.0
DECISION_WEEKS = range(3, 13)
STATUSES = ("questionable", "doubtful", "out")
CACHE: pathlib.Path | None = None


def _csv(name: str, url: str) -> pd.DataFrame:
    if CACHE is not None:
        return pd.read_csv(CACHE / name, low_memory=False)
    response = httpx.get(url, follow_redirects=True, timeout=180.0)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content), low_memory=False)


def observations(season: int) -> pd.DataFrame:
    weekly = _csv(f"w{season}.csv", f"{BASE}/stats_player/stats_player_week_{season}.csv")
    weekly = weekly[weekly.season_type == "REG"].copy()
    weekly["half"] = (weekly.fantasy_points + weekly.fantasy_points_ppr) / 2
    # A team's games are the weeks ANY of its players recorded a line, which is
    # how a bye is told apart from a missed game.
    team_weeks = weekly.groupby("team").week.apply(lambda s: sorted(set(s))).to_dict()
    weekly = weekly[weekly.position.isin(POSITIONS)]

    report = _csv(f"inj{season}.csv", f"{BASE}/injuries/injuries_{season}.csv")
    report = report[report.game_type == "REG"]
    status = {
        (row.gsis_id, row.week): row.report_status.strip().lower()
        for row in report.itertuples()
        if isinstance(row.report_status, str)
    }

    rows = []
    for player_id, games in weekly.groupby("player_id"):
        points = dict(zip(games.week, games.half, strict=True))
        team_by_week = dict(zip(games.week, games.team, strict=True))
        for t in DECISION_WEEKS:
            prior = [points[k] for k in sorted(points) if k < t]
            if len(prior) < 2 or np.mean(prior) < MIN_LEVEL:
                continue
            known = [k for k in team_by_week if k <= t]
            if not known:
                continue
            team = team_by_week[max(known)]
            ahead = [k for k in team_weeks.get(team, []) if k > t][:HORIZON]
            if len(ahead) < HORIZON:
                continue
            s = status.get((player_id, t), "none")
            s = s if s in STATUSES else "none"
            # The baseline must be the population the engine calls NONE. A
            # player on IR, suspended or cut is absent from the injury report
            # AND absent from the box score, so without this he lands in "none"
            # with a near-zero forward line -- which the engine would have
            # labeled IR, not healthy. The first version of this probe let
            # 324 of 4,615 baseline rows in that way and ran ~4% generous.
            on_bye = t not in team_weeks.get(team, [])
            if s == "none" and t not in points and not on_bye:
                continue
            rows.append((
                season,
                player_id,
                s,
                float(np.mean(prior)),
                float(np.mean([points.get(k, 0.0) for k in ahead])),
            ))
    return pd.DataFrame(
        rows, columns=["season", "player", "status", "level", "forward"]
    )


def slope(frame: pd.DataFrame) -> float:
    return float((frame.level * frame.forward).sum() / (frame.level**2).sum())


def relative(frame: pd.DataFrame, statuses: tuple[str, ...]) -> float:
    return slope(frame[frame.status.isin(statuses)]) / slope(frame[frame.status == "none"])


def cluster_interval(
    frame: pd.DataFrame, statuses: tuple[str, ...], reps: int = 2000, seed: int = 7
) -> tuple[float, float]:
    """95% interval for `relative`, resampling PLAYER-SEASONS rather than rows.

    Rows are not independent: 190 Out observations come from about a hundred
    player-seasons, one injury spanning several weeks. A row bootstrap would
    overstate the evidence exactly as quoting n does.
    """
    frame = frame.assign(
        xy=frame.level * frame.forward,
        xx=frame.level**2,
        hit=frame.status.isin(statuses),
        base=frame.status == "none",
    )
    grouped = frame.groupby(["season", "player"])
    parts = pd.DataFrame({
        "hit_xy": grouped.apply(lambda g: g.xy[g.hit].sum(), include_groups=False),
        "hit_xx": grouped.apply(lambda g: g.xx[g.hit].sum(), include_groups=False),
        "base_xy": grouped.apply(lambda g: g.xy[g.base].sum(), include_groups=False),
        "base_xx": grouped.apply(lambda g: g.xx[g.base].sum(), include_groups=False),
    }).to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        sums = parts[rng.integers(0, len(parts), len(parts))].sum(axis=0)
        draws.append((sums[0] / sums[1]) / (sums[2] / sums[3]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    global CACHE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=pathlib.Path)
    CACHE = parser.parse_args().cache

    obs = pd.concat([observations(y) for y in SEASONS], ignore_index=True)
    print(f"observations: {obs.status.value_counts().to_dict()}")
    groups = {
        "questionable": ("questionable",),
        "doubtful": ("doubtful",),
        "questionable + doubtful": ("questionable", "doubtful"),
        "out": ("out",),
    }
    print(f"\n{'status':>24}  {'n':>5}  {'clusters':>8}  pooled   95% (player-season)"
          f"   by season {SEASONS}")
    for label, statuses in groups.items():
        hit = obs[obs.status.isin(statuses)]
        clusters = hit.groupby(["season", "player"]).ngroups
        low, high = cluster_interval(obs, statuses)
        by_season = "  ".join(
            f"{relative(obs[obs.season == y], statuses):.3f}" for y in SEASONS
        )
        print(f"{label:>24}  {len(hit):>5}  {clusters:>8}  {relative(obs, statuses):.3f}"
              f"    [{low:.3f}, {high:.3f}]    {by_season}")

    print("\nengine constants (projections/availability.py LASTING_SHARE):")
    for designation in Designation:
        print(f"  {designation.value:>12}  {LASTING_SHARE[designation]}")


if __name__ == "__main__":
    main()
