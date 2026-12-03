"""Regenerate the playoff- and title-odds table quoted across the docs.

    poetry run python scripts/playoff_odds_table.py

The table in `STRATEGY.md`, `sim/title.py`, `decide/roster.py` and
`decide/strategy.py` used to exist only as numbers in prose, with nothing that
could produce them. That is how it survived the league turning out to have ten
teams rather than twelve: every quoted figure was computed for a league that
does not exist, and no check could have caught it, because there was nothing to
re-run. the project's incident notes names this as the reason to regenerate rather than trust the
figures whenever `sim/season.py` changes — this is the thing it names.

**The three strength levels are inputs, not results, and they are arbitrary.**
94.11 / 100.0 / 106.15 points per week against a league mean of 100 and a spread
of 24, recovered by solving for the means that reproduce the column currently
published in STRATEGY.md. They are a fixed yardstick for comparing engine
versions, not a measurement of anyone's roster, and "bottom third" and "elite"
are labels inherited from that column rather than anything measured off the
league page. Change them and every number here moves.

Pinning them to the published column is deliberate: it makes today's output
match today's docs, so the next time `sim/season.py` changes, any drift in this
table is attributable to the simulator rather than to the yardstick moving
underneath it. That is the whole job of this script.

Do not reuse the 88.0 / 112.75 pair that appears in earlier drafts. Those were
solved against the *scalar-threshold* engine at 8-of-12, and under the
rank-based cut at 8-of-10 they produce 38.7% and 98.0% — nowhere near the
published 61.0% and 92.5%. Rank-based qualification has far heavier tails than
a win-total threshold, so strength means do not carry across that change.

**The symmetry check is the part that can actually fail.** An average team in a
league where k of n qualify must make the playoffs exactly k/n of the time, win
a three-round bracket exactly 1/8, and take the title exactly k/n divided by 8.
That needs no simulation and is true by construction, so it is ground truth for
the simulator rather than an output of it. A scalar win threshold could not
reproduce it and was off by +6.6pp at this shape; the rank-based cut that
replaced it reproduces it to within noise. If these three assertions start
failing, the model is wrong — not the assertions.

Seed-to-seed noise is about +/- 0.7pp, so nothing here should be read past the
first decimal.

**One figure does not reconcile, and it is left alone rather than tuned away.**
This reproduces the published playoff column at all three levels (60.9/79.8/92.3
against 61.0/80.0/92.5) and the published title column at two of them, but gives
the elite team 17.3% title odds against a published 16.3% — a full point, wider
than seed noise accounts for.

The likely cause is `field_mean`: `title_odds` takes the average strength of the
teams that will BE in the bracket separately from the league mean, and it
defaults to the league mean here. A field stronger than league-average lowers
bracket odds, and it would lower them most for the team furthest from the mean,
which is the direction and roughly the size of this gap. The published 10.0% for
an average team is exactly 80% x 1/8, though, which only holds when the field
mean EQUALS the league mean — so the published column cannot have used one
consistent value for both rows. Which of the two is right is not settled here.

Do not resolve this by fitting `field_mean` until the table matches. It is
readable off the league page, which publishes every team's projected total, and
AGENTS D7 wants it measured. Until it is, STRATEGY.md's 16.3% stands and this
script's 17.3% is the one to distrust.
"""

from __future__ import annotations

import numpy as np

from fantasy_bot.sim.season import SeasonState, TeamStrength
from fantasy_bot.sim.title import title_odds

LEAGUE_MEAN = 100.0
LEAGUE_SD = 24.0
WEEKS = 13
SIMS = 40_000
SEEDS = range(1, 6)

# League 424242, read off its own pages 2026-09-14. Ten teams, not the twelve
# the settings page's "Max Teams" implies.
PLAYOFF_TEAMS = 8
LEAGUE_TEAMS = 10

STRENGTHS = {"Bottom third": 94.11, "Average": 100.00, "Elite": 106.15}


def odds_for(mean: float) -> tuple[float, float, float]:
    """Playoff, bracket and title odds, averaged over seeds to damp noise."""
    draws = [
        title_odds(
            state=SeasonState(
                wins=0,
                losses=0,
                weeks_remaining=WEEKS,
                playoff_teams=PLAYOFF_TEAMS,
                league_teams=LEAGUE_TEAMS,
            ),
            regular_season=TeamStrength(mean, LEAGUE_SD),
            league_mean=LEAGUE_MEAN,
            league_sd=LEAGUE_SD,
            n_sims=SIMS,
            seed=seed,
        )
        for seed in SEEDS
    ]
    return (
        float(np.mean([d.playoff_odds for d in draws])),
        float(np.mean([d.bracket_odds for d in draws])),
        float(np.mean([d.title_odds for d in draws])),
    )


def main() -> None:
    results = {label: odds_for(mean) for label, mean in STRENGTHS.items()}

    print(f"\n{PLAYOFF_TEAMS} of {LEAGUE_TEAMS}, {WEEKS} regular-season weeks\n")
    print(f"| Team strength | Playoff odds ({PLAYOFF_TEAMS} of {LEAGUE_TEAMS}) | Title odds |")
    print("|---|---|---|")
    for label, (playoffs, _bracket, title) in results.items():
        emphasis = "**" if label == "Average" else ""
        print(f"| {label} | {emphasis}{playoffs:.1%}{emphasis} | {emphasis}{title:.1%}{emphasis} |")

    # Ground truth, and the only thing here that can be wrong rather than merely
    # different. Tolerance is set by seed-to-seed noise, not by what passes.
    playoffs, bracket, title = results["Average"]
    expected = (PLAYOFF_TEAMS / LEAGUE_TEAMS, 1 / 8, PLAYOFF_TEAMS / LEAGUE_TEAMS / 8)
    print("\nSymmetry check — an average team, by construction:")
    ok = True
    for name, got, want in zip(
        ("playoffs", "bracket", "title"), (playoffs, bracket, title), expected, strict=True
    ):
        hit = abs(got - want) <= 0.01
        ok = ok and hit
        print(f"  {name:<9} {got:>6.1%} vs {want:>6.1%} exact   {'ok' if hit else 'OFF'}")
    print(
        "\nAll three within a point of exact — the simulator reproduces what needs no simulation."
        if ok
        else "\nA symmetry check FAILED. The model is wrong; do not update the docs from this run."
    )


if __name__ == "__main__":
    main()
