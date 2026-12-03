# Setting up lazybot

About an hour, once. After that, the only recurring chore is re-capturing your
Yahoo session when lazybot messages you that it has expired.

1. [Find your league and team](#1-find-your-league-and-team)
2. [Make a Telegram bot](#2-make-a-telegram-bot)
3. [Deploy the engine](#3-deploy-the-engine)
4. [Give it your Yahoo session](#4-give-it-your-yahoo-session)
5. [Turn it on, carefully](#5-turn-it-on-carefully)
6. [Optional extras](#6-optional-extras)

Before you start, check [what leagues are supported](#what-leagues-are-supported).

---

## 1. Find your league and team

Open your team in Yahoo Fantasy Football. The URL looks like:

```
https://football.fantasysports.yahoo.com/f1/123456/7
                                           ^^^^^^ ^
                                        league ID  team ID
```

Write down both, plus your **team name exactly as Yahoo shows it**. lazybot
checks that name on every page it reads, so it can never act on someone else's
roster by mistake.

## 2. Make a Telegram bot

1. In Telegram, message **@BotFather**, send `/newbot`, and follow the prompts.
   It gives you a **bot token**.
2. Send your new bot any message (it has to hear from you before it can reply).
3. Open `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates` in a browser and
   find `"chat":{"id":...}`. That number is your **chat ID**.

The engine checks the token before every job, and fails loudly if Telegram
rejects it. A bot that can't reach you is not allowed to act quietly.

## 3. Deploy the engine

These steps use [Railway](https://railway.com). Any host that runs a Dockerfile
with Postgres and a persistent volume will work.

1. **Fork this repository** on GitHub.
2. In Railway, create a project, then **Deploy from GitHub repo** and pick your fork.
3. In the service's settings:
   - **Root directory:** `packages/engine` (it builds from the `Dockerfile` there)
   - **Volume:** mount one at `/data`. Your Yahoo session lives here, so it must
     survive redeploys.
   - **Networking:** generate a public domain. That's your `ENGINE_PUBLIC_URL`.
4. Add a **Postgres** database to the project. Railway provides `DATABASE_URL`.
5. Set the service **variables**, using [`.env.example`](../.env.example) as the
   checklist. At minimum:

   | Variable | Value |
   |---|---|
   | `YAHOO_LEAGUE_ID`, `YAHOO_TEAM_ID`, `YAHOO_TEAM_NAME` | from step 1 |
   | `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | from step 2 |
   | `ENGINE_API_KEY` | `openssl rand -hex 32` |
   | `VETO_TOKEN_SECRET` | `openssl rand -hex 32` (a *different* one) |
   | `ENGINE_PUBLIC_URL` | `https://<your-domain>` from step 3 |
   | `DATABASE_URL` | reference the Postgres service's variable |
   | `DATA_DIR` | `/data` |
   | `BOT_ENABLED` | `false` for now |

6. Deploy, then check it's alive:

   ```bash
   curl https://<your-domain>/health
   ```

Keep `ENGINE_API_KEY` somewhere safe (a password manager). You'll paste it into
the session form next, and it is the only thing between the internet and your
Yahoo session.

## 4. Give it your Yahoo session

Yahoo's official API can't set lineups anymore, so lazybot uses your logged-in
browser session instead, the same cookies your browser sends.

1. Sign in to Yahoo Fantasy in a desktop browser and tick **Stay signed in**.
   That makes the long-lived cookies last much longer.
2. Open `https://<your-domain>/admin/session/form` and follow the instructions
   on the page. In short: open DevTools → **Network**, reload your team page,
   click the first `football.fantasysports.yahoo.com` request, and copy the
   whole **`Cookie:`** request header. (Not `document.cookie`, which can't see
   the cookies that matter.)
3. Paste it with your `ENGINE_API_KEY`, then submit.

The engine renews the short-lived cookies every four hours by itself. The
long-lived sign-in eventually expires anyway. When it does, lazybot messages you
on Telegram, and you repeat this step. It takes two minutes.

> **Signing in to Yahoo through Google?** On macOS,
> [`tools/session-minter/`](../tools/session-minter/) can re-sign-in
> automatically from a dedicated Chrome profile. It's optional and Mac-only, and
> it never scripts Google's password or passkey screens: if Google asks for
> anything, it stops and messages you.

## 5. Turn it on, carefully

**Week 1: advice only.** Set `BOT_ENABLED=true` and leave `BOT_DRY_RUN=true`.
lazybot runs every job, decides everything, and **messages you what it would
do**, but changes nothing on Yahoo. Watch a week. Do you agree with it?

**Week 2+: lineups on autopilot.** Set `BOT_DRY_RUN=false`. Lineup changes now
execute: each one is messaged to you with a **veto link** first, and goes
through when the window closes unless you tap it. A bad lineup costs you one
week, and the next run corrects it.

**When you trust it: transactions.** Set `BOT_TRANSACTIONS_ALLOWED=true`, and
put anyone you never want dropped in `PROTECTED_PLAYERS` (a JSON list of Yahoo
player IDs, for example `["32671","40896"]`). Adds, drops and waiver claims now
execute too, behind the same veto window. **A drop is irreversible** once Yahoo
accepts it, which is why this is a separate switch.

Every message says plainly whether a move was **executed** or only
**suggested**. If you ever read one and aren't sure which it was, that's a bug.
Please report it.

### The weekly schedule

| When (Pacific) | Job |
|---|---|
| Daily 7:05 AM | Session health check |
| Tue 6:20–6:40 AM | Last week's results, projection check, waiver scan |
| Wed 9:00 AM | Free-agent pass (players who cleared waivers) |
| Thu 8:00 AM | Thursday lineup |
| Fri 3:25 PM | Weekend lineup |
| Sun 9:30 AM | Inactive sweep, before the 10:00 AM lock |

These are pinned to NFL kickoffs, not to your time zone, so they're right
wherever you live. Messages show Pacific times.

## 6. Optional extras

**Watchdog.** [`.github/workflows/watchdog.yml`](../.github/workflows/watchdog.yml)
checks every morning that the engine is up and actually acting, and pages you on
Telegram if it isn't. In your fork, add the repository secrets `ENGINE_URL`,
`ENGINE_API_KEY`, `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, then the
repository **variable** `WATCHDOG_ENABLED=true`. If your fork is public, its
Actions logs are public too. Secrets are masked, but keep that in mind.

**Claude scouting.** With a Claude subscription, three scheduled routines read
injury and practice reports and send the engine numeric adjustments. Without
them, lazybot runs on the numbers alone. See
[`packages/engine/routines/README.md`](../packages/engine/routines/README.md).

**Dashboard.** [`apps/web`](../apps/web) is a read-only Next.js view of the
bot's decisions. Deploy it on Vercel with root directory `apps/web` and the
server-side variables `ENGINE_URL` and `ENGINE_API_KEY`. **It has no login of
its own**: anyone with its URL can see your roster and the bot's decisions. Turn
on Vercel's Deployment Protection, or just run it locally with `pnpm dev`.

---

## What leagues are supported

lazybot was built on one league: 10 teams, half PPR, weekly rolling waivers with
no budget, 8 playoff teams in Weeks 15–17, and a
QB/WR/WR/RB/RB/TE/W-R-T/K/DEF + 5 BN + 2 IR roster. It reads your league's
settings at runtime, and where your league differs, the rule is **correct or a
loud refusal, never quietly wrong**.

| Your league has… | Lineups | Waivers |
|---|---|---|
| Head-to-head points, any PPR setting | ✅ Optimizes the projections Yahoo shows on your team page | ✅ if the rest of this table allows |
| Rolling or reverse-standings waiver priority | ✅ | ✅ |
| **FAAB** bidding | ✅ | ❌ Refused, with a message. Bidding isn't wired in yet |
| Playoffs other than **8 teams, Weeks 15–17** | ✅ | ❌ Refused, with a message. Title odds assume that bracket |
| 9 starters + 5 bench, up to 2 IR | ✅ | ✅ |
| Superflex, 2QB, or more or fewer starters | ❌ Refused at verification (every job stops and tells you) | ❌ |
| Roto or points-only (no weekly matchup) | ❌ Not supported | ❌ |

Known gaps that are **not** caught yet. Contributions welcome:

- **A smaller bench** (13 active or fewer) passes verification, but the waiver
  scan believes there's an open roster spot, proposes an add with no drop, and
  Yahoo rejects it. You get a failure message; that week's claim is lost.
- **Waivers that don't process Wednesday morning.** Claim deadlines assume
  Yahoo's weekly run around 1:00 AM PT Wednesday. On another day, a claim that is
  still pending may be reported as lost and re-proposed.
- **A 9-starter roster with a different mix** (say 3 WR and no K) passes
  verification. Lineups are still set correctly, but waiver valuations use the
  standard slot mix.
- **Waiver valuations are calibrated on half PPR.** In full PPR or standard
  leagues the spread is somewhat off. The rankings are usually right; the
  magnitudes less so.
- The **Sleeper projection blend** is off unless you set
  `CONSENSUS_HALF_PPR=true`, because it is graded on half-PPR box scores.

## Every season

A few constants are tied to the NFL calendar, not to your league, and need
updating before Week 1 of each season:

- `YAHOO_GAME_KEY` in `packages/engine/fantasy_bot/jobs/weekly.py` (470 for
  2026). Yahoo assigns a new one each season. Nothing checks this, so update it.
- `EARLY_KICKOFFS` in `packages/engine/fantasy_bot/jobs/locks.py`. Regenerate it
  with `scripts/early_kickoffs.py` once the schedule is out. If it's stale, the
  extra lineup runs before Wednesday, Thanksgiving and other odd-day games
  quietly don't happen.
- `SEASON_OPENERS` in `packages/engine/fantasy_bot/jobs/calibrate.py`. The
  weekly projection check refuses, loudly, until the new season is added.

## Troubleshooting

- **"Session expired" on Telegram.** Repeat [step 4](#4-give-it-your-yahoo-session).
- **Every job says the page didn't verify.** Check `YAHOO_TEAM_NAME` first: it
  must match Yahoo exactly, including capitalization and punctuation, and it
  must be updated if you rename your team. Then check `YAHOO_TEAM_ID`.
- **Nothing happens at all.** Check `BOT_ENABLED=true`, then `/health`, then
  the Railway logs. Every job records a breadcrumb at `/api/runs`
  (send `X-API-Key`).
- **It's set up but I still lost.** Yeah. It's a bot, not a miracle. You
  were going to lose anyway; now you lost *optimally*.
