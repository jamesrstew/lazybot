# lazybot

**Yahoo fantasy football automation for people who would rather be doing literally anything else.**

Are you too lazy to manage your Yahoo league, but you still want to win? Or, let's
be realistic, *not lose*? Did you once start a kicker on a bye week? Did you
forget about waivers so many Tuesdays in a row that your league chat now refers
to you in the past tense?

**This is for you.** lazybot sets your lineup, works the waiver wire, benches
the guy who's "questionable" but actually isn't playing, and texts you what it
did. You do nothing. Then you take credit for it.

> lazybot will not make you a good fantasy manager. It will make you a
> *present* one, which in most leagues is a lot of the battle.

---

## What it actually does

Every week, on a schedule pinned to NFL kickoffs:

| When (Pacific) | What lazybot does |
|---|---|
| Tue 6:40 AM | Scans the waiver wire, prices every pickup against **your playoff odds**, and queues the best claim |
| Thu 8:00 AM | Sets your lineup for the Thursday game |
| Fri 3:25 PM | Sets the full weekend lineup |
| Sun 9:30 AM | Last-minute sweep: re-checks injuries and swaps out anyone ruled out |
| Daily | Keeps your Yahoo session alive and tells you if it can't |

Every move goes to you on **Telegram** first, with a **one-tap veto link**.
If you do nothing (you're lazy, that's the whole point), the move executes when
the window closes. If you tap veto, it doesn't.

### Why it's better than Yahoo's auto-start

Yahoo will happily start a player who is listed *Doubtful*, because **Yahoo's
projection doesn't discount for injury at all**. A doubtful running back still
shows his full 16 points. lazybot turns injury designations and practice reports
into a real probability of playing, and benches accordingly. That's the biggest
edge in the system: benching a 16-point stud who is 25% to play is worth about
**+6 percentage points of win probability** that week.

The rest of the edge, ranked by how much evidence is behind it (measured on
four seasons of nflverse data, 2022–2025):

1. **Availability, not projections.** See above. The single largest measured gain.
2. **Real distributions, not point estimates.** A player's spread is fitted from
   his projection (R² 0.94–0.99), and the distribution shape is chosen by KS test:
   Normal for QBs, Gamma for most skill players, Lognormal for low-projection
   dart throws. Assuming everything is a bell curve misprices exactly the tails
   that decide close matchups.
3. **Last season's numbers in Week 1.** Without them, Week 1 projections are
   mostly noise. With them, Week 1 error drops **15.6%**.
4. **Waivers priced in playoff odds, not player quality.** The same +1.5 points
   per game is worth twenty times more to a 3–4 bubble team than to a 7–0 team
   that has already clinched. lazybot knows which one you are.
5. **Optional: Claude reads the beat reporters.** If you have a Claude
   subscription, three scheduled [Claude Routines](packages/engine/routines/)
   turn practice reports and coach-speak into numeric adjustments. Claude only
   ever supplies *numbers*; the engine makes every decision, deterministically.

### Things we tried that don't work

Negative results are results. Each of these was built, measured out of sample,
and thrown away:

| Idea | Verdict | Evidence |
|---|---|---|
| Player "boom/bust" volatility | Unforecastable | Split-half r = **−0.094** within a season |
| Win-probability lineup optimization | Worth nothing; removed | **−0.002pp** out of sample |
| Opponent matchup adjustments | Noise | Made prediction error *worse* |
| Hot-hand / recency weighting | Harmful | 3-week EWMA error 4.85 vs 4.59 for a plain mean |

---

## Before you get excited: read this

- **lazybot uses Yahoo's website, not an official API.** Yahoo's public API is
  read-only and now requires a human-reviewed application. lazybot instead uses
  your logged-in browser session (cookies), the same way your browser does.
  That means **Yahoo can break it at any time**, and **automating your account
  this way may violate Yahoo's Terms of Service**. You are responsible for
  your account. Use it at your own risk.
- **Your Yahoo session cookie is as good as your password.** It lives on *your*
  server, behind *your* API key. Never paste it anywhere else, and never commit
  it. See [SECURITY.md](SECURITY.md).
- **It starts in dry-run mode.** Out of the box, lazybot decides everything and
  *tells you* what to do, executing nothing. You turn on lineup automation, and
  separately transaction automation (adds, drops, and claims, which are
  irreversible), when you trust it.
- **League support:** see [what's supported](docs/SETUP.md#what-leagues-are-supported).
  The engine was built and battle-tested on one 10-team half-PPR league with
  rolling waivers. Other formats are documented honestly there.

---

## Setup

You'll need about an hour, once:

- A **Yahoo** fantasy football team (obviously)
- A **[Railway](https://railway.com)** account (or any host that runs a Docker
  container with Postgres and a persistent volume)
- A **Telegram** bot (free, takes two minutes with @BotFather)
- *Optional:* a **Claude** subscription, for the scouting routines
- *Optional:* **Vercel**, for a read-only dashboard

**→ [Step-by-step setup guide](docs/SETUP.md)**

---

## How it's built

```
lazybot/
├── packages/engine/        Python decision engine (FastAPI + APScheduler)
│   ├── fantasy_bot/
│   │   ├── ingest/         reads your league from Yahoo
│   │   ├── projections/    every player as a distribution, not a number
│   │   ├── sim/            matchup and season Monte Carlo
│   │   ├── decide/         lineup, waivers, trades, roster rules
│   │   ├── execute/        the veto queue and the only code that writes to Yahoo
│   │   ├── jobs/           the weekly schedule
│   │   └── api/            health, session capture, veto links
│   └── routines/           optional Claude Routine prompts
├── apps/web/               optional Next.js dashboard
└── tools/session-minter/   optional macOS helper that keeps your Yahoo login fresh
```

The design rules are in [AGENTS.md](AGENTS.md). The short version:

- **The optimizer decides; Claude advises.** No LLM output ever becomes a
  roster move directly.
- **Every write is proposed, then executed**, through a veto queue, and is
  idempotent: a retry or a redeploy can never submit a move twice.
- **Never report a move as done when it was only recommended.** Finding out on
  Monday that your lineup was never set is the worst thing this can do to you,
  so every message says plainly whether a move was *executed* or *suggested*.
- **Evaluate out of sample, always.** That rule is how the win-probability
  optimizer got caught and deleted.

### Development

```bash
cd packages/engine && poetry install && cd ../..
pnpm install
pnpm engine:lint && pnpm engine:test   # engine
pnpm lint && pnpm test                 # dashboard
```

Local runs are always `BOT_DRY_RUN=true`. Contributions welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). No warranty, express or implied, and *especially* no warranty
that you will win your league.
