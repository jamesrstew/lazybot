# Strategy — a worked example

How lazybot plays a league, and why, using the league it was built on as the
worked example: **10 teams, half PPR, rolling waivers with no budget, 8 playoff
teams, playoffs in Weeks 15–17.** Your league's numbers will differ; the
reasoning does not. The engine reads your league's real settings at runtime
(see [what's supported](docs/SETUP.md#what-leagues-are-supported)), and the
executable version of this document lives in
`packages/engine/fantasy_bot/decide/strategy.py`. If the two ever disagree, the
code is what runs and this file is wrong.

## The settings that matter

| Setting | Value | Why it changes the strategy |
|---|---|---|
| Playoff teams | **8 of 10** | Qualifying is the expected outcome, not the goal |
| Playoff weeks | 15, 16, 17 | The season is decided in three December games |
| Waivers | Weekly rolling priority, **no budget** | Claims cost queue position, not cash |
| Acquisitions | **No cap** | Churn is free |
| Roster | QB/WR/WR/RB/RB/TE/W-R-T/K/DEF + 5 BN + **2 IR** | Stashing is free |
| Scoring | Half PPR (0.5/rec), fractional | Volume matters slightly less than full PPR |
| Trade deadline | Nov 28 → **Week 12** | Roster is fixed after that except via waivers |
| Trade review | League vote, 2 days | Lopsided offers get blocked regardless of merit |

## The governing insight

**An average team here makes the playoffs 80.0% of the time.**

Not 70.3%, and the correction matters more than the four points suggest. This
league has **ten teams, not twelve** — its settings page says "Max Teams: 12",
which is the capacity, while its league page reports `varPRLeagueNumTeams: 10`
and lists exactly ten. The engine read the capacity. Eight of ten is a softer
bar than eight of twelve, so the regular season matters even less than this
document already claimed.

The figure needs no simulation: if every team were identical, each would be
equally likely to finish anywhere, so an average team qualifies exactly 8/10 of
the time, wins a three-round bracket exactly 1/8 of the time, and wins the title
exactly 1/10. The engine now reproduces all three, which it previously did not
(it gave 71.0%, 9.3% and 6.6%).

| Team strength | Playoff odds (8 of 10) | Title odds |
|---|---|---|
| Bottom third | 61.0% | 4.7% |
| Average | **80.0%** | **10.0%** |
| Elite | 92.5% | 16.3% |

So the objective is **title odds**, not playoff odds:

```
P(title) = P(make playoffs) × P(win three games | Week 15–17 strength)
```

The first term is largely settled by roster quality and hard to move. The second
is where the season is actually won, and it depends on December strength rather
than a season-long average.

**A player who only helps in Weeks 15–17 still captures about 68% of the
title-odds value of one who helps all year** — at league-average strength. The
64% previously quoted here was computed for the twelve-team league that does not
exist.

**It is not a constant and must not be used as one.** Against the spread of team
strength actually measured on the league page (sd 3.23 points), it runs 0.53 for
the weakest team in the league to 0.83 for the strongest: a team that has
effectively banked its playoff spot should value December far more highly than a
bubble team. With that caveat it remains the justification for stashing injured
stars, for trading October production for a stronger December, and for refusing
to burn waiver position on someone who will be gone by Week 12.

## The five phases

The same decision has a different right answer in Week 3 than in Week 12. A bot
that applies one policy all season is wrong for most of it.

### Weeks 1–4 — Early. *Gather information. Stash aggressively.*
Waiver bar **1.0×**, stash yes, trades open.

Projections are at their least informative, and recency weighting measurably
makes them worse (3-week average MAE 4.85 vs 4.59 for a season mean). The cheap
edge is roster *shape*, not lineup tinkering: both IR slots full, no dead weight
at single-start positions.

**The bar was 1.3× on the theory that the best targets of the year had not
emerged yet. That theory is false.** Replaying 2022-2025 — taking the best
available skill player each week and scoring him on his actual rest-of-season
points per game against the starter he would replace — the wire is at its
richest in exactly the weeks the premium was suppressing:

  wk2 +8.66   wk3 +9.28   wk4 +7.39   wk5 +7.54   wk6 +6.97   wk7 +7.20

Weeks 2-3 are the peak, and the most reliable entries in the table besides
(averaged over twelve or thirteen remaining games rather than four). Later
opportunities are not better, so there is nothing to save position for, and a
week of delay forfeits a week of the upgrade.

### Weeks 5–11 — Churn. *Peak waiver window.*
Waiver bar **1.0×**, stash yes, trades open.

Roles have settled enough to tell a breakout from a hot streak, and there's
enough season left for an upgrade to compound. This is when holding waiver
position becomes the error rather than the discipline. Sunday-night and Monday
injuries are the highest-yield thing on the wire, because the roles they open
haven't been priced yet.

### Week 12 — Deadline. *Last chance to reshape for December.*
Waiver bar **0.9×**, playoff weight **1.5×**, trades open.

Value every trade on Weeks 15–17. With a 70% baseline playoff probability,
trading October production for a stronger December is usually correct and
usually *available*, because most managers are still optimizing the standings.

### Weeks 13–14 — Positioning. *Set the playoff roster.*
Waiver bar **0.8×**, playoff weight **2.0×**, stash **no**, trades closed.

Waivers are the only remaining lever. A stash that won't return by Week 15 has
become dead weight. Seeding retains some value, but far less than arriving with
the right roster.

### Weeks 15–17 — Playoffs. *Win now. Nothing has option value.*
Waiver bar **0.3×**, stash no, trades closed.

Waiver position, bench depth and future weeks are worth exactly zero after the
final whistle. Claim anyone who improves this week's lineup by any amount.

## Standing principles

**Never rank by projection.** Value is the upgrade over whoever a player
displaces. Yahoo's available list is topped by quarterbacks who are worth nothing
to a team already starting Josh Allen.

**Never carry a backup at a single-start position.** With free rolling waivers
and no acquisition cap, QB/TE/K/DEF are replaceable off the wire the week they're
needed. A backup QB is a roster spot not spent on December.

**Both IR slots should almost always be full.** They cost no bench spot, and an
injured player returning in November is worth ~68% of a healthy one, and more
than that once a playoff spot is close to banked.

**A streamed player is a one-week upgrade.** Valuing a matchup defense as a
season-long improvement priced a +1.67 point pickup at 4.92pp of playoff odds
when the honest figure was −0.02pp.

**Read the settings; never assume them.** This engine has assumed FAAB in a
league with no budget, 6 playoff teams in an 8-team field, and the wrong team's
roster entirely. Every one produced confident, wrong output.

## What the evidence says does *not* work

Kept here because these are load-bearing negative results — they're why effort
goes where it does.

| Idea | Verdict | Evidence |
|---|---|---|
| Player "boom/bust" volatility | Unforecastable | Split-half r = −0.094 |
| Win-probability lineup search | Worth nothing | −0.002pp out of sample; removed |
| Opponent matchup | Noise | r = 0.057; applying it makes MAE worse |
| Recency / hot-hand weighting | Harmful | 3-wk MAE 4.85 vs 4.59 |

The one thing that measured large: **availability.** Yahoo doesn't discount its
projection for injury, so benching a 25%-to-play stud is worth +6.1pp.


## What the bot still cannot do

Stated here because a capability gap that lives only in someone's head gets
rediscovered as a surprise.

**It finds almost none of the best waiver adds.** Replaying 2022-2025, of the
available players who went on to out-produce the weakest starter they would have
replaced, the engine's ranking surfaces **6.4%** — **1.5%** excluding
quarterbacks. Its precision is fine (71% of what it surfaces pays off, against
an 8% base rate); recall is close to zero, because a breakout's value is by
definition not yet in the projection being ranked. Lowering the threshold makes
it worse, not better. The oracle is +6.41 points a game over the weakest
starter, every week.

Two consequences. The `role_changes` field in the waiver memo is the only
channel for the missing 94%, which is why that routine now submits numbers
rather than only prose. And the real fix — ranking on opportunity (carries and
targets) instead of on points, which beat the points signal in all four seasons
tested and lifted R² on rest-of-season points from 0.198 to 0.263 — needs a snap
and target feed the engine does not have and Yahoo's pages do not carry. That is
a data-ingestion project, and it is the highest-value unbuilt thing here.
