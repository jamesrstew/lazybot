"""How much of a projected waiver upgrade actually shows up, week after week?

    poetry run python scripts/probe_hold_weeks.py               # the fit
    poetry run python scripts/probe_hold_weeks.py --decisions   # + what it changes
    poetry run python scripts/probe_hold_weeks.py --decisions-only  # table only, offline
    poetry run python scripts/probe_hold_weeks.py --cache DIR   # read w{season}.csv from DIR

This is what fits `UPGRADE_RETENTION` and `BRACKET_RETENTION_RATIO` in
`jobs/waivers.py`, and it prints the engine's constants alongside its own fit so
the two cannot drift silently. It
exists for the reason `scripts/playoff_odds_table.py` exists: a number quoted in
a document with nothing that can reproduce it is how the twelve-team league
survived for weeks.

## History, because the first two versions measured the wrong thing

PR #35 measured "persistence" -- the fraction of the next six games in which a
player beat his position's weekly median -- against REALIZED upgrades, and found
the old step function (`SEASON_LONG_UPGRADE = 4.0`) was the wrong shape.

The first draft of PR #36 refit that same persistence on PROJECTED upgrades
and priced a pickup as a lineup that has him with probability p. A fresh-eyes
review caught that this is the wrong quantity. How often a player clears a
single-week bar is mostly single-week scoring noise times availability
(roughly availability x Phi(u / sigma)); it says almost nothing about whether
his edge DECAYS, and the season simulator already carries weekly noise in
`LINEUP_SD`. Pricing it counted the noise twice.

This version measures what the valuation actually charges -- points gained
per week -- directly. Two measurement choices move the answer a lot, and the
review and this script made them differently, so both are stated:

- **Reference.** Against the position MEDIAN, most rows are players projected
  below starter level here, and retention reads 0.85; the review, on that
  reference, found the draft curve losing to no discount at all. Against this
  league's WEAKEST STARTER -- the level the engine actually prices against --
  retention reads 0.63, no discount OVERcharges by about 1.5 points a week, and
  the draft curve lands within noise of the fitted constant. That last part is
  a coincidence of level, not a validation of its mechanism.
- **A missed game.** The review scored it as zero points against a replacement
  who still started. Here it adds nothing, because the manager starts the man
  he replaced -- who is still on the bench.

## What is measured

For every player-week t, project him with the engine's own
`projections/baseline.py:project` from that season's earlier weeks plus the
prior season as an anchor -- exactly the information available at the time --
and take his projected upgrade u over a reference level. The outcome is his
REALIZED weekly gain over the reference across his team's next
`FIXED_HORIZON` games (byes skipped). A game he missed adds nothing: the
manager starts the player he replaced, who is still on the bench.

Retention is realized gain per point of projected upgrade, fitted through
the origin because that is how the engine charges it: a pickup projected
exactly at the reference level is worth nothing. Only rows with
u >= `MIN_UPGRADE_POINTS`, the only region the engine prices. Every candidate
charge is scored with each season held out in turn and the errors pooled --
one holdout season is one draw, and the four disagree by a factor of two. The
engine's constant is the all-season fit; the per-fold fits are printed beside
it so its stability is visible. (A fit WITH an intercept, on a single 2025
holdout, is also printed for comparison with the first draft's method.)

Two references are reported:

- **median** -- the position's median projection / realized score. Many rows,
  but far below a starter here (about 5-6 projected points).
- **starter** -- the K-th best at the position that week, with K the weakest
  starter in this league (10 teams; QB, RB x2, WR x2, TE, W/R/T, the flex split
  as below). Fewer rows, and the reference the engine actually prices against.

## The bracket

Weeks 15-17 are a question about three specific weeks, not the next six. So a
FIXED cohort -- decisions made in Weeks 2-5, the only ones for which both the
near term and the whole playoff window are observed on the same rows -- is
measured twice: retention over its next six games, and retention in NFL Weeks
15-17 (Week 18 excluded: it is no fantasy week here, and resting starters
distort it). The ratio is how much of the near-term edge reaches December.

## Caveats, which are part of the result

- **The baseline projector, not Yahoo's.** Production ranks on Yahoo's
  projection. `baseline.py` is the closest reproducible stand-in (held-out MAE
  4.62). Its position priors were measured on PPR; refitting them in half-PPR
  moves nothing here by more than the third decimal (checked in review).
- **Population.** Rows are every projected upgrade, dominated by players who
  were rostered somewhere. The engine prices only players nobody rostered, who
  may differ. No historical roster data exists to check that.
- **Position is pooled.** Streaming positions are handled categorically in the
  engine and are out of scope here; this covers RB/WR/TE/QB.
- **This is not the H2 backtest.** It measures an INPUT to the decision.
  `--decisions` shows what the input changes at the live inputs; whether the
  changed decisions win more titles is a different and larger question.
"""

from __future__ import annotations

import argparse
import io
import pathlib
from functools import cache

import httpx
import numpy as np
import pandas as pd

from fantasy_bot.decide.waiver_priority import (
    WaiverPosition,
    claim_threshold,
    free_agent_threshold,
)
from fantasy_bot.jobs.waivers import (
    BRACKET_RETENTION_RATIO,
    LINEUP_SD,
    MIN_UPGRADE_POINTS,
    UPGRADE_RETENTION,
    candidate_title_value,
    reference_floor,
)
from fantasy_bot.projections.baseline import project
from fantasy_bot.sim.season import SeasonState, TeamStrength
from fantasy_bot.sim.title import marginal_title_value

RELEASE = "https://github.com/nflverse/nflverse-data/releases/download/stats_player"
POSITIONS = ("RB", "WR", "TE", "QB")
FIXED_HORIZON = 6
SEASONS = (2022, 2023, 2024, 2025)
TRAIN = (2022, 2023, 2024)
TEST = (2025,)
BINS = [1, 2, 3, 4, 5, 6, 8, 10, 100]
# The weakest starter in THIS league, by rank at the position: ten teams, one QB
# and one TE each, two RB and two WR each, and the W/R/T flex split 4 RB / 6 WR.
# The flex split is an assumption; it moves the RB and WR levels by a rank or two.
STARTER_RANK = {"QB": 10, "RB": 24, "WR": 26, "TE": 10}
PLAYOFF_WEEKS = (15, 16, 17)
EARLY_DECISIONS = (2, 3, 4, 5)

CACHE: pathlib.Path | None = None


@cache
def load(season: int) -> pd.DataFrame:
    """Weekly scoring for every position, in this league's HALF-PPR currency.

    Every position is kept, not only the four being fit, because a team's bye
    is read off whether ANY of its players recorded a line that week.
    """
    if CACHE is not None:
        frame = pd.read_csv(CACHE / f"w{season}.csv", low_memory=False)
    else:
        response = httpx.get(
            f"{RELEASE}/stats_player_week_{season}.csv",
            follow_redirects=True, timeout=180.0,
        )
        response.raise_for_status()
        frame = pd.read_csv(io.BytesIO(response.content), low_memory=False)
    frame = frame[frame.season_type == "REG"]
    if "team" not in frame.columns:
        frame = frame.rename(columns={"recent_team": "team"})
    # nflverse publishes full PPR; back out half a point per reception.
    pts = frame.fantasy_points_ppr - 0.5 * frame.receptions.fillna(0)
    return frame[["season", "week", "player_id", "position", "team"]].assign(pts=pts)


def _kth(values, k: int) -> float:
    ordered = sorted(values, reverse=True)
    return float(ordered[k - 1] if len(ordered) >= k else ordered[-1])


def season_observations(season: int) -> list[dict]:
    """One row per (player, decision week) with a projection, carrying his
    realized weekly gain over both references for every later team game."""
    frame = load(season)
    team_weeks = frame.groupby("team").week.apply(set).to_dict()
    frame = frame[frame.position.isin(POSITIONS)]
    weeks = sorted(frame.week.unique())

    prior = load(season - 1)
    prior = (
        prior[prior.position.isin(POSITIONS)]
        .groupby("player_id").pts.agg(["mean", "size"])
    )
    realized = {"median": {}, "starter": {}}
    for (w, pos), g in frame.groupby(["week", "position"]):
        realized["median"][(w, pos)] = float(g.pts.median())
        realized["starter"][(w, pos)] = _kth(g.pts, STARTER_RANK[pos])
    points = {(r.player_id, r.week): r.pts for r in frame.itertuples()}
    ordered = frame.sort_values("week")
    position = ordered.groupby("player_id").position.first().to_dict()
    # The team he finished with. Mid-season trades are rare enough that reading
    # a bye off the wrong team costs a handful of rows.
    team = ordered.groupby("player_id").team.last().to_dict()
    history = {
        pid: list(zip(g.week, g.pts, strict=True))
        for pid, g in ordered.groupby("player_id")
    }

    rows = []
    for t in weeks[1:]:
        projected: dict[str, float] = {}
        for pid, games in history.items():
            before = [p for w, p in games if w < t]
            if not before:
                continue
            anchor, n = (
                (float(prior.loc[pid, "mean"]), int(prior.loc[pid, "size"]))
                if pid in prior.index else (None, 0)
            )
            projected[pid] = project(
                player_id=pid, position=position[pid], prior_points=before,
                prior_season_mean=anchor, prior_season_games=n,
            ).points

        by_position: dict[str, list[float]] = {}
        for pid, value in projected.items():
            by_position.setdefault(position[pid], []).append(value)
        level = {
            "median": {pos: float(np.median(v)) for pos, v in by_position.items()},
            "starter": {pos: _kth(v, STARTER_RANK[pos]) for pos, v in by_position.items()},
        }

        for pid, value in projected.items():
            pos = position[pid]
            played_by_team = team_weeks.get(team[pid], set())
            future = [w for w in weeks if w >= t and w in played_by_team]
            row = {"season": season, "week": t, "future": future}
            for ref in ("median", "starter"):
                row[f"u_{ref}"] = value - level[ref][pos]
                # A missed game adds nothing: his manager starts the man he
                # replaced instead.
                row[f"gain_{ref}"] = [
                    points[(pid, w)] - realized[ref][(w, pos)]
                    if (pid, w) in points else 0.0
                    for w in future
                ]
            rows.append(row)
    return rows


def observations(seasons) -> pd.DataFrame:
    return pd.DataFrame([r for s in seasons for r in season_observations(s)])


def near_term(obs: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Rows the engine would price, with mean realized gain over the horizon."""
    usable = obs[
        (obs[f"u_{ref}"] >= MIN_UPGRADE_POINTS)
        & (obs[f"gain_{ref}"].map(len) >= FIXED_HORIZON)
    ].copy()
    usable["u"] = usable[f"u_{ref}"]
    usable["gain"] = usable[f"gain_{ref}"].map(lambda g: float(np.mean(g[:FIXED_HORIZON])))
    usable["bucket"] = pd.cut(usable.u, BINS)
    return usable


def fit(train: pd.DataFrame) -> tuple[float, float]:
    """`(retention, offset)`: slope and intercept of realized gain on u."""
    slope, intercept = np.polyfit(train.u, train.gain, 1)
    return float(slope), float(intercept)


def through_origin(frame: pd.DataFrame, column: str = "gain") -> float:
    """Retention as the engine charges it: gain = r * u, no intercept, because
    a pickup projected exactly at the reference level must be worth nothing."""
    return float(np.sum(frame.u * frame[column]) / np.sum(frame.u**2))


def log_retention(train: pd.DataFrame) -> tuple[float, float]:
    """`(a, b)` for gain = u * (a + b * ln(1 + u)), least squares, no intercept.

    Linear in a and b, so it is an ordinary regression of gain on
    `[u, u * ln(1 + u)]`. No intercept, because the engine charges exactly this
    product and a pickup projected at the reference level is worth nothing.
    """
    u = train.u.to_numpy()
    design = np.column_stack([u, u * np.log1p(u)])
    (a, b), *_ = np.linalg.lstsq(design, train.gain.to_numpy(), rcond=None)
    return float(a), float(b)


def retention_curve(u, a: float, b: float) -> np.ndarray:
    return np.clip(a + b * np.log1p(np.asarray(u)), 0.0, 1.0)


def retired_curve(u) -> np.ndarray:
    """The persistence curve from the first draft of PR #36, never shipped."""
    return np.clip(0.243 + 0.224 * np.log1p(np.asarray(u)), 0.335, 0.839)


def retired_step(u) -> np.ndarray:
    """The step function, as a fraction of a twelve-week remainder."""
    u = np.asarray(u)
    return np.where(u >= 4.0, 1.0, np.where(u >= 2.0, 4 / 12, 2 / 12))


def report_reference(obs: pd.DataFrame, ref: str) -> float:
    data = near_term(obs, ref)
    print(f"\n=== reference = {ref}: realized weekly gain over the next "
          f"{FIXED_HORIZON} team games, by projected upgrade, {SEASONS} ===")
    table = data.groupby("bucket", observed=True).agg(
        n=("gain", "size"), u=("u", "mean"), realized=("gain", "mean")
    )
    print(table.round(3).to_string())

    train, test = data[data.season.isin(TRAIN)], data[data.season.isin(TEST)]
    retention, offset = fit(train)
    print(f"\n  fit on {TRAIN}: gain = {offset:+.3f} + {retention:.3f} * u"
          f"   (train n={len(train):,}, test n={len(test):,})")

    # Every model gets its own intercept fitted on the training seasons, so the
    # comparison is only about how the upgrade is SCALED -- which is the only
    # thing the engine takes from this.
    shapes = {
        "no upgrade at all      ": lambda u: np.zeros_like(u),
        "raw u, no discount     ": lambda u: u,
        "retired step fn * u    ": lambda u: retired_step(u) * u,
        "retired draft p(u) * u ": lambda u: retired_curve(u) * u,
        f"retention {retention:.3f} * u  ": lambda u: retention * u,
    }
    print(f"  held-out {TEST}, predicting realized weekly gain:")
    for name, shape in shapes.items():
        c = float(np.mean(train.gain - shape(train.u.to_numpy())))
        prediction = c + shape(test.u.to_numpy())
        err = prediction - test.gain.to_numpy()
        print(f"    {name} MAE {np.mean(np.abs(err)):.4f}   bias {np.mean(err):+.3f}")

    print("  each season held out in turn (slope fitted on the other three):")
    for season in SEASONS:
        rest, held = data[data.season != season], data[data.season == season]
        r, _ = fit(rest)
        own, _ = fit(held)
        print(f"    {season}: fitted {r:.3f}   that season alone {own:.3f}")

    # One holdout season is one draw, and they disagree by a factor of two. So
    # score every season held out in turn and pool the errors -- and score it
    # the way the ENGINE charges it: no intercept, because a pickup projected
    # exactly at the reference level must be worth nothing.
    print("  pooled leave-one-season-out, charged as the engine charges (no intercept):")
    errors: dict[str, list[np.ndarray]] = {}
    for season in SEASONS:
        rest, held = data[data.season != season], data[data.season == season]
        r = through_origin(rest)
        a, b = log_retention(rest)
        u = held.u.to_numpy()
        for name, charged in (
            ("raw u, no discount    ", u),
            ("retired step fn * u   ", retired_step(u) * u),
            ("retired draft p(u) * u", retired_curve(u) * u),
            ("flat retention * u    ", r * u),
            ("log retention(u) * u  ", retention_curve(u, a, b) * u),
            (f"engine {UPGRADE_RETENTION} * u     ", UPGRADE_RETENTION * u),
        ):
            errors.setdefault(name, []).append(charged - held.gain.to_numpy())
    for name, parts in errors.items():
        err = np.concatenate(parts)
        print(f"    {name} MAE {np.mean(np.abs(err)):.4f}   bias {np.mean(err):+.3f}")
    a, b = log_retention(data)
    print(f"  all seasons: flat retention {through_origin(data):.3f}   "
          f"log retention {a:.3f} + {b:.3f} * ln(1 + u)")
    for season in SEASONS:
        rest = data[data.season != season]
        a_, b_ = log_retention(rest)
        print(f"    without {season}: flat {through_origin(rest):.3f}   "
              f"log {a_:.3f} + {b_:.3f} * ln(1 + u)")
    ratio = data.groupby("bucket", observed=True).apply(
        lambda g: g.gain.mean() / g.u.mean(), include_groups=False
    )
    print("  realized / projected, by bucket: "
          + "  ".join(f"{b.left:g}-{b.right:g}: {v:.2f}" for b, v in ratio.items()))

    data["band"] = pd.cut(data.week, [1, 5, 9, 13], labels=["t 2-5", "t 6-9", "t 10-13"])
    by_band = {
        str(b): through_origin(g)
        for b, g in data.groupby("band", observed=True) if len(g) > 50
    }
    print("  by decision week: "
          + "  ".join(f"{b} {r:.3f}" for b, r in by_band.items()))
    return retention


def report_bracket(obs: pd.DataFrame, ref: str) -> None:
    cohort = obs[
        obs.week.isin(EARLY_DECISIONS) & (obs[f"u_{ref}"] >= MIN_UPGRADE_POINTS)
    ].copy()
    cohort["u"] = cohort[f"u_{ref}"]

    def weeks_mean(row, keep) -> float:
        picked = [g for w, g in zip(row.future, row[f"gain_{ref}"], strict=True) if keep(w)]
        return float(np.mean(picked)) if picked else np.nan

    cohort["near"] = [
        float(np.mean(g[:FIXED_HORIZON])) for g in cohort[f"gain_{ref}"]
    ]
    cohort["december"] = [
        weeks_mean(row, lambda w: w in PLAYOFF_WEEKS) for _, row in cohort.iterrows()
    ]
    cohort = cohort.dropna(subset=["december"])
    near = through_origin(cohort, "near")
    december = through_origin(cohort, "december")
    print(f"\n=== bracket, reference = {ref}: decisions in Weeks "
          f"{EARLY_DECISIONS[0]}-{EARLY_DECISIONS[-1]}, n={len(cohort):,} ===")
    print(f"  retention over the next {FIXED_HORIZON} games  {near:.3f}")
    print(f"  retention in NFL Weeks 15-17         {december:.3f}"
          f"   ratio {december / near:.3f}")
    for season in SEASONS:
        part = cohort[cohort.season == season]
        n_, d_ = through_origin(part, "near"), through_origin(part, "december")
        print(f"    {season}: near {n_:.3f}  Weeks 15-17 {d_:.3f}  n={len(part)}")


def report_fit(obs: pd.DataFrame) -> None:
    report_reference(obs, "median")
    report_reference(obs, "starter")
    report_bracket(obs, "median")
    report_bracket(obs, "starter")
    print(f"\n=== engine constants (jobs/waivers.py) ===\n"
          f"  UPGRADE_RETENTION = {UPGRADE_RETENTION}"
          f"   BRACKET_RETENTION_RATIO = {BRACKET_RETENTION_RATIO}")


# The live inputs of the 2026-09-22 scan, where Stream H was measured. Mirrors
# `LIVE_STATE` in tests/test_waivers.py.
LIVE_STATE = SeasonState(
    wins=1, losses=0, weeks_remaining=12, playoff_teams=8, league_teams=10
)
LIVE_MEAN = 103.26
LIVE_TEAM = TeamStrength(113.84, LINEUP_SD)
GRID = (1.0, 1.5, 2.0, 3.0, 3.9, 4.1, 6.0, 10.0)
QUEUE = (1, 4, 10)
# What the retired engine held a free agent to: this share of the CLAIM bar,
# which moved with queue position. The current engine uses
# `free_agent_threshold` (the floor alone); this literal survives only to
# reconstruct the old column.
RETIRED_FREE_AGENT_SHARE = 0.25
# A margin this close to its bar is decided by simulation noise: the review
# measured the margin's seed-to-seed sd at 0.13-0.17pp at the front of the queue.
TIE_BAND = 0.002


def legacy_value(upgrade: float) -> float:
    """What the retired step function priced this upgrade at, reconstructed
    from the deleted code path so the comparison needs no git checkout."""
    weeks = LIVE_STATE.weeks_remaining
    hold = weeks if upgrade >= 4.0 else min(4 if upgrade >= 2.0 else 2, weeks)
    return marginal_title_value(
        state=LIVE_STATE, current=LIVE_TEAM,
        improved=TeamStrength(LIVE_TEAM.mean + upgrade, LIVE_TEAM.sd),
        league_mean=LIVE_MEAN, league_sd=LINEUP_SD,
        upgrade_weeks=None if hold >= weeks else hold, n_sims=50_000,
    )


def legacy_floor() -> float:
    """The floor as the retired engine priced it: +1.0 at face value, held
    permanently, full bracket credit -- the units the candidates stopped being
    priced in when `UPGRADE_RETENTION` shipped (the roadmap Stream H2, step 4)."""
    return marginal_title_value(
        state=LIVE_STATE, current=LIVE_TEAM,
        improved=TeamStrength(LIVE_TEAM.mean + MIN_UPGRADE_POINTS, LIVE_TEAM.sd),
        league_mean=LIVE_MEAN, league_sd=LINEUP_SD,
        upgrade_weeks=None, n_sims=50_000,
    )


def report_decisions() -> None:
    """Retired engine (step function, face-value floor, free agents at a
    quarter of the claim bar) against the current one, verdict by verdict.

    CUMULATIVE over two changes, and it cannot separate them: H2.1 (measured
    retention replacing the step function) and H2 step 4 (the floor priced
    like a candidate, free agents held to the floor). The claim flips at +1.0
    to +3.9 are mostly H2.1's. Step 4's own effect is the bar lines above the
    table: the floor and every bar at about 46% at these inputs."""
    old_floor = legacy_floor()
    new_floor = reference_floor(
        state=LIVE_STATE, current=LIVE_TEAM, league_mean=LIVE_MEAN
    )
    weeks = LIVE_STATE.weeks_remaining

    def claim_bars(floor: float) -> dict[int, float]:
        return {p: claim_threshold(WaiverPosition(priority=p), weeks, floor=floor)
                for p in QUEUE}

    old_claim, new_claim = claim_bars(old_floor), claim_bars(new_floor)
    old_add = {p: b * RETIRED_FREE_AGENT_SHARE for p, b in old_claim.items()}
    new_add = {p: free_agent_threshold(floor=new_floor) for p in QUEUE}

    def verdicts(old: float, new: float, before: dict, after: dict, yes: str) -> str:
        cells = []
        for p in QUEUE:
            was, now = old >= before[p], new >= after[p]
            no = "-" * len(yes)
            mark = "*" if was != now else " "
            # Inside the noise band the verdict is a coin flip; label it one
            # rather than let a single seed's answer read as a decision. An
            # exact tie is not noise: a +1.0 candidate IS the floor.
            close = abs(new - after[p]) < TIE_BAND and new != after[p]
            new_cell = "tie" if close else (yes if now else no)
            cells.append(f"{yes if was else no}->{new_cell}{mark}")
        return "  ".join(cells)

    def fmt(bars: dict) -> str:
        return "  ".join(f"pos {p}: {b * 100:.2f}pp" for p, b in bars.items())

    print("\n=== pre-H2.1 engine -> current (H2.1 + step 4 together), "
          "live 2026-09-22 inputs (RB/WR/TE/QB) ===")
    print(f"  floor:           {old_floor * 100:.3f}pp -> {new_floor * 100:.3f}pp")
    print(f"  claim bars:      {fmt(old_claim)}\n               -> {fmt(new_claim)}")
    print(f"  free-agent bars: {fmt(old_add)}\n               -> {fmt(new_add)}")
    print(f"  {'upgrade':>7}  {'old pp':>7}  {'new pp':>7}   "
          f"{'WAIVER CLAIM at pos 1 / 4 / 10':<40}  FREE AGENT at pos 1 / 4 / 10")
    for upgrade in GRID:
        old = legacy_value(upgrade)
        new, _ = candidate_title_value(
            state=LIVE_STATE, current=LIVE_TEAM, upgrade=upgrade,
            position="RB", league_mean=LIVE_MEAN,
        )
        print(f"  {upgrade:>+7.1f}  {old * 100:7.3f}  {new * 100:7.3f}   "
              f"{verdicts(old, new, old_claim, new_claim, 'CLAIM'):<40}  "
              f"{verdicts(old, new, old_add, new_add, 'ADD')}")
    print("  * = verdict flips; tie = within 0.2pp of its bar, a coin flip at any"
          "\n      n_sims. The production floor's seed also sits low in its own"
          "\n      spread -- the LOWEST of 30 seeds sampled, 0.598pp against a mean"
          "\n      of about 0.66pp (sd ~0.026pp) -- so every bar here reads ~10% low,"
          "\n      at the permissive end of what the model supports.")


def main() -> None:
    global CACHE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--decisions", action="store_true",
                        help="also price the live grid under old and new")
    parser.add_argument("--decisions-only", action="store_true",
                        help="price the live grid only; skips the nflverse fit, "
                             "so it runs offline")
    parser.add_argument("--cache", type=pathlib.Path,
                        help="read w{season}.csv from this directory instead of downloading")
    args = parser.parse_args()
    CACHE = args.cache
    if not args.decisions_only:
        report_fit(observations(SEASONS))
    if args.decisions or args.decisions_only:
        report_decisions()


if __name__ == "__main__":
    main()
