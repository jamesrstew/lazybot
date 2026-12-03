"""Refit the scoring-distribution constants in projections/distributions.py.

Run each offseason once the completed season lands in nflverse, then update the
constants by hand — deliberately not automatic, because a shift in these numbers
should be looked at by a person before it changes how lineups are set.

    poetry run python scripts/fit_variance.py --seasons 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import io

import httpx
import numpy as np
import pandas as pd

RELEASE = "https://github.com/nflverse/nflverse-data/releases/download/stats_player"
POSITIONS = ("QB", "RB", "WR", "TE")


def load(seasons: list[int]) -> pd.DataFrame:
    frames = []
    for season in seasons:
        url = f"{RELEASE}/stats_player_week_{season}.csv"
        response = httpx.get(url, follow_redirects=True, timeout=180.0)
        response.raise_for_status()
        frames.append(pd.read_csv(io.BytesIO(response.content), low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df = df[(df.season_type == "REG") & df.position.isin(POSITIONS)].dropna(
        subset=["fantasy_points_ppr"]
    ).copy()
    # League 424242 is HALF PPR. nflverse publishes full-PPR points, so back out
    # half a point per reception. Fitting the shipped constants on full PPR
    # overstated half-PPR spread by up to 5.5% at WR.
    df["points"] = df.fantasy_points_ppr - 0.5 * df.receptions.fillna(0)
    return df


def fit_cv_curve(df: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """cv = a * mu**b, fitted on decile bins of leave-one-out expected points.

    Leave-one-out matters: regressing a week's deviation against a mean that
    includes that same week manufactures correlation.
    """
    grouped = df.groupby(["player_id", "season"]).points
    df = df.assign(n_wk=grouped.transform("count"), sum_wk=grouped.transform("sum"))
    df = df[df.n_wk >= 6].copy()
    df["expected"] = (df.sum_wk - df.points) / (df.n_wk - 1)
    df = df[df.expected > 0.5]

    results: dict[str, tuple[float, float, float]] = {}
    for position in POSITIONS:
        subset = df[df.position == position]
        bins = pd.qcut(subset.expected, 10, duplicates="drop")
        agg = subset.groupby(bins, observed=True).apply(
            lambda g: pd.Series(
                {"mu": g.expected.mean(), "sd": g.points.std()}
            ),
            include_groups=False,
        )
        agg["cv"] = agg.sd / agg.mu
        slope, intercept = np.polyfit(np.log(agg.mu), np.log(agg.cv), 1)
        predicted = np.exp(intercept) * agg.mu**slope
        r2 = 1 - ((agg.cv - predicted) ** 2).sum() / ((agg.cv - agg.cv.mean()) ** 2).sum()
        results[position] = (float(np.exp(intercept)), float(slope), float(r2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="+", default=[2022, 2023, 2024, 2025])
    args = parser.parse_args()

    df = load(args.seasons)
    print(f"loaded {len(df):,} player-weeks from {args.seasons}")
    print("\n_CV_CURVE = {")
    for position, (coeff, exponent, r2) in fit_cv_curve(df).items():
        print(f'    "{position}": ({coeff:.3f}, {exponent:.3f}),  # R2 {r2:.3f}')
    print("}")


if __name__ == "__main__":
    main()
