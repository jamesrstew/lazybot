# Routines

Scheduled Claude Code cloud agents (`/schedule`) that supply the judgment layer for
`lazybot`. Each routine is a single markdown prompt file, executed as a
standalone agent session and **billed against the Claude Code subscription quota,
not the Anthropic API**. The engine holds no `ANTHROPIC_API_KEY` and makes no calls
to the Anthropic API.

## Doctrine

Routines **advise**; the engine **decides** (AGENTS.md D1). A routine may submit
bounded numeric adjustments and prose. It may never submit a roster move. Every
submission is validated against `fantasy_bot/routines_io/schemas.py` before it can
influence an optimization — a malformed run degrades to "no adjustment," never to a
wrong one.

The engine never blocks on a routine (D2). Submissions carry a TTL; when the latest
one is stale or absent, the optimizer runs on numbers alone and stamps the decision
`llm_input: stale | absent`. **The Sunday 9:30 AM PT inactive sweep has no routine
dependency at all** — the most time-critical job of the week must not wait on an
agent session.

## Routines

Optional. Without them every decision is stamped `llm_input: absent` and the
engine runs on numbers alone, which is a fully supported state. With them,
register **three** routines, because a routine takes one cron and Friday's and
Sunday's runs differ:

| Routine | Prompt file | Run |
|---|---|---|
| news-usage-adjustments (Friday) | `news-usage-adjustments.md` | `friday` |
| news-usage-adjustments (Sunday) | `news-usage-adjustments.md` | `sunday` |
| waiver-memo (Tuesday) | `waiver-memo.md` | — |

`trade-evaluation` is not worth registering yet: nothing detects a pending trade
offer. Manage registered routines at claude.ai/code/routines.

| File | Cron (PT) | UTC while PDT (to Nov 1) | UTC while PST (from Nov 1) | Submits |
|---|---|---|---|---|
| `news-usage-adjustments.md` | **Fri 3:10 PM**, **Sun 8:45 AM** | `10 22 * * 5`, `45 15 * * 0` | `10 23 * * 5`, `45 16 * * 0` | Play probability + volume multipliers |
| `waiver-memo.md` | Tue 4:10 AM | `10 11 * * 2` | `10 12 * * 2` | Role changes on the free-agent pool, read by the 6:40 AM scan |
| `trade-evaluation.md` | on pending offer | webhook | webhook | Accept/reject read on an offer |
| `weekly-narrative.md` | Mon 9:40 AM | `40 16 * * 1` | `40 17 * * 1` | Dashboard postmortem. **The prompt file does not exist yet**, though the schema and route accept its submissions |

**Why Friday afternoon, not Thursday.** The measured availability table keys on
*final* practice status, and that is the single most predictive field we have —
it separates a Questionable player at 85.5% to play from one at 51.0%. Final
practice reports land Friday afternoon. The original Thursday 11:00 AM PT slot
sat structurally on the wrong side of it: the routine could see Wednesday's
participation but not the report that actually moves the number, and would spend
its run reproducing a prior the engine already applies. 3:10 PM PT is after the
league-wide Friday reports are filed and still two days clear of Sunday.

**Why Sunday 8:45 AM, not 5:00 AM.** Official inactives publish 90 minutes
before kickoff — 11:30 AM ET, which is **8:30 AM PT** for the 1:00 PM ET window.
A 5:00 AM PT run therefore finished three and a half hours before the most
decisive fact of the week existed, catching only the earliest national reports
and none of the confirmation. 8:45 AM is fifteen minutes after inactives drop,
forty-five minutes before the 9:30 AM sweep reads the submission, and seventy-five
minutes before the 10:00 AM PT lock.

The 9:30 AM PT inactive sweep remains fully independent of it, as D2 requires: if
the 8:45 session overruns or fails, the sweep still fires on official status
alone. The most time-critical job of the week must never wait on an agent session.

Accepted residual: Yahoo locks per game, and late-window inactives land around
11:35 AM PT with SNF and MNF later still. One Sunday run cannot cover every
window. Most redraft decisions are early-window, so this is accepted rather than
adding runs.

**A routine cron is UTC and does not follow DST, so a registered routine must be
moved on November 1.** Left alone, the Sunday run lands at 7:45 AM PST — 45
minutes *before* inactives publish, which undoes the whole reason it sits at
8:45 — and the Friday run at 2:10 PM. No single UTC time serves both halves of
the season for the Sunday run: it has to be after 8:30 AM PT in PST (16:30 UTC)
and before the 9:30 AM sweep in PDT (16:30 UTC). The engine's own jobs and the
watchdog do not have this problem; `tests/test_schedule_times.py` checks both.

Crons are staggered ~10 minutes off the engine's own jobs so a routine reads state
the engine has already refreshed.

## Credentials

Each routine needs `ENGINE_URL` and `ENGINE_API_KEY` (sent as `X-API-Key`). They
are set in the registered routine's own prompt, not in this repo and not in a
cloud environment -- the user's choice at registration. **That key is the engine's
only key and also opens `/admin/*`**, so rotating it means updating Railway and
all three routines. A key scoped to `/routines/*` alone is the better design and
is not built yet. Until it is, treat a routine prompt that holds the key as a
secret: anyone who can read it can replace your stored Yahoo session.

The routine reads the week, roster, and league format from the inputs endpoint
at runtime, so the same prompt works across seasons and leagues.

## Registration

Register via `RemoteTrigger create` (the `/schedule` skill builds the body). The
registered prompt is a short wrapper, NOT this file's text: it checks out
your fork's `main`, reads its file here, and adds only what the file cannot know --
the credentials and which run it is (`friday` or `sunday`). An edit to a file in
this directory therefore reaches the routine on its next run without
re-registering.

Two things the API does that must be undone on every create: it attaches every
claude.ai connector on the account (Gmail and Drive among them) regardless of
`mcp_connections: []`. Clear them with an update carrying
`clear_mcp_connections: true`. An agent that reads the open web has no business
holding an inbox.

## Idempotency

Keyed on `(job, week, slot)`. A second submission for the same key returns
**409**, so a routine that fires twice, or is re-run after a successful run,
cannot double-apply an adjustment. To replace one deliberately, submit with
`?replace=true`. The slot defaults from the Pacific weekday (Friday `friday`,
Sunday `sunday`, any other day `manual`), and a submission whose `week` is not
the current one is refused with a 422.

## Manual trigger and debugging

```bash
# Force a run outside the cron
/schedule run news-usage-adjustments

# Inspect what a routine would see, without invoking it (week defaults to the
# current one; `week_source` says whether Yahoo confirmed it)
curl -sS -H "X-API-Key: ${ENGINE_API_KEY}" \
  "${ENGINE_URL}/routines/news-usage-adjustments/inputs" | jq .

# See what the last run submitted, and whether it is still fresh
curl -sS -H "X-API-Key: ${ENGINE_API_KEY}" \
  "${ENGINE_URL}/routines/news-usage-adjustments/latest" | jq .
```

## Troubleshooting

- **`HTTP 409 submission_exists`** — this `(job, week, slot)` already has a
  submission. Expected on a re-run. Resubmit with `?replace=true` only if you
  intend to replace it.
- **`HTTP 422`** — the JSON didn't match the schema. Read the response body; it
  names the offending field. Tighten the prompt rather than loosening the schema.
- **Decision log says `llm_input: stale`** — the routine didn't run, or ran past the
  TTL. Check `list_runs` for the trigger. The lineup it produced is still valid,
  just unenriched.
- **Adjustments submitted but the projection didn't move** — the player is ruled out
  or on bye, so status overrides usage. Check the player's row in the inputs payload.
