"""Does trailing usage add anything to a professional weekly projection?

Stream F's headline item was an "opportunity feed": rank the wire on recent
carries, targets and snap share, on the strength of a measured lift in R^2 on
rest-of-season points from 0.198 to 0.263. That lift was measured against
TRAILING POINTS. The engine never ranks on trailing points; it ranks on a
weekly projection. The question that decides whether the feed is worth
building is whether usage adds anything to THAT.

This script answers it with Sleeper's public data, which carries a weekly
projection (Rotowire's), the realized half-PPR score, and the usage columns,
all keyed by one id, for 2024 onward:

  * Fit on one season, score on the other (2024 <-> 2025), and score the pooled
    fit on the current season to date. Never in sample (D6).
  * Two targets: next week's points, and points per game over the next six
    weeks (the waiver question).
  * Rows: players projected at least 2.0 who played that week and at least
    two of the previous three.

Run it rather than quoting a number from a document:

    poetry run python scripts/probe_usage_signal.py [--current 2026]

**Read the answer as biased against usage, and narrower than it looks.**

  * Sleeper's historical projection is the FINAL game-day state (Week 5 rows
    were last modified after Monday night; ruled-out players are already gone).
    The waiver scan decides on Tuesday's projection, before the late role news
    this one contains -- exactly the news usage is supposed to anticipate.
  * It scores average error over every projected player. The failure usage
    was meant to fix is RECALL of breakouts on the wire, a different metric on
    a different population.
  * It tests one projection (Rotowire's), standing in for Yahoo's, of which no
    history exists.

So it shows usage is not a broad improvement on a well-informed projection. It
does not show usage is worthless to a Tuesday waiver scan. The honest re-test
uses the point-in-time projections the engine now archives on every run
(`projections/consensus.py`), scored on wire recall.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime

import httpx
import numpy as np

BASE = "https://api.sleeper.app"
POSITIONS = ("QB", "RB", "WR", "TE")
LAST_REGULAR_WEEK = 17

MODELS = {
    "projection": ["proj"],
    "trailing points": ["tpts"],
    "projection + trailing points": ["proj", "tpts"],
    "projection + usage": ["proj", "tgt", "car", "snap"],
    "projection + both": ["proj", "tpts", "tgt", "car", "snap"],
}


def _week(client: httpx.Client, kind: str, season: int, week: int) -> dict[str, dict]:
    params = [("season_type", "regular")] + [("position[]", p) for p in POSITIONS]
    response = client.get(f"{BASE}/{kind}/nfl/{season}/{week}", params=params)
    response.raise_for_status()
    return {row["player_id"]: row for row in response.json()}


def build(client: httpx.Client, season: int, last: int) -> list[dict]:
    projections = {w: _week(client, "projections", season, w) for w in range(1, last + 1)}
    played: dict[str, dict[int, dict]] = defaultdict(dict)
    for w in range(1, last + 1):
        for pid, row in _week(client, "stats", season, w).items():
            stats = row.get("stats") or {}
            if stats.get("gp") or stats.get("off_snp"):
                played[pid][w] = stats

    rows = []
    for w in range(4, last + 1):
        for pid, row in projections[w].items():
            stats = row.get("stats") or {}
            # Sleeper's `gp` is 1.0 on every projected row and absent otherwise,
            # so this only skips players Sleeper did not project. It is not a
            # conditional-on-playing adjustment, and the projection is used as is.
            if not stats.get("gp") or "pts_half_ppr" not in stats or w not in played[pid]:
                continue
            proj = stats["pts_half_ppr"]
            prior = [played[pid][v] for v in range(w - 3, w) if v in played[pid]]
            if proj < 2 or len(prior) < 2:
                continue

            def mean(field: str, prior=prior) -> float:
                return float(np.mean([p.get(field) or 0 for p in prior]))

            future = [
                played[pid][v].get("pts_half_ppr") or 0
                for v in range(w, min(w + 6, last + 1))
                if v in played[pid]
            ]
            rows.append(
                {
                    "position": row["player"]["position"],
                    "proj": proj,
                    "next": played[pid][w].get("pts_half_ppr") or 0,
                    "rest": float(np.mean(future)),
                    "tpts": mean("pts_half_ppr"),
                    "tgt": mean("rec_tgt"),
                    "car": mean("rush_att"),
                    "snap": float(
                        np.mean(
                            [(p.get("off_snp") or 0) / max(p.get("tm_off_snp") or 1, 1)
                             for p in prior]
                        )
                    ),
                }
            )
    return rows


def _design(rows, features):
    return np.array([[1.0] + [r[f] for f in features] for r in rows])


def _fit(rows, features, target):
    y = np.array([r[target] for r in rows])
    return np.linalg.lstsq(_design(rows, features), y, rcond=None)[0]


def _mse(rows, features, beta, target) -> float:
    y = np.array([r[target] for r in rows])
    return float(np.mean((_design(rows, features) @ beta - y) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--current", type=int, default=datetime.now(UTC).year)
    parser.add_argument("--current-weeks", type=int, default=None,
                        help="completed weeks of the current season (default: probe)")
    args = parser.parse_args()

    with httpx.Client(timeout=60) as client:
        current_last = args.current_weeks
        if current_last is None:
            current_last = 0
            for w in range(1, LAST_REGULAR_WEEK + 1):
                stats = _week(client, "stats", args.current, w)
                if not any((r.get("stats") or {}).get("gp") for r in stats.values()):
                    break
                current_last = w
        data = {
            2024: build(client, 2024, LAST_REGULAR_WEEK),
            2025: build(client, 2025, LAST_REGULAR_WEEK),
        }
        current = build(client, args.current, current_last) if current_last >= 4 else []

    print(f"held-out MSE; current season = {args.current} weeks 4-{current_last}\n")
    for target, label in (("next", "next week"), ("rest", "next six weeks, per game")):
        print(f"== target: {label}")
        for position in POSITIONS:
            print(f"  {position}")
            for name, features in MODELS.items():
                swapped = []
                for train, test in ((2024, 2025), (2025, 2024)):
                    a = [r for r in data[train] if r["position"] == position]
                    b = [r for r in data[test] if r["position"] == position]
                    swapped.append(_mse(b, features, _fit(a, features, target), target))
                pooled = [r for s in (2024, 2025) for r in data[s] if r["position"] == position]
                now_rows = [r for r in current if r["position"] == position]
                beta = _fit(pooled, features, target)
                now = f"{_mse(now_rows, features, beta, target):7.2f}" if now_rows else "    n/a"
                print(f"    {name:30} 2024<->2025 {np.mean(swapped):7.2f}   {args.current} {now}")
        print()


if __name__ == "__main__":
    main()
