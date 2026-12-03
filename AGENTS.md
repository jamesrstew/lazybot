# AGENTS.md — lazybot

Autonomous Yahoo fantasy football manager. A deterministic Python engine makes and
executes every roster decision; Claude Routines (optional) supply qualitative
judgment as *inputs* to that engine, never as decisions.

This file is the design contract for contributors, human or AI. Read it before
changing anything in `decide/`, `execute/`, or `jobs/`.

## Safety constraints

- **Never write to Yahoo from a development machine.** Local runs are
  `BOT_DRY_RUN=true`, always. Live writes happen only from a deployed engine
  whose owner turned them on.
- **Never commit secrets.** `.env` is gitignored; `.env.example` carries names only.
- **Never commit real league data.** Fixtures captured from a live league must
  have every manager name, team name, league ID and custom logo replaced before
  they are committed. Public NFL player names are fine.
- **Read-only probes may run against a real league. Anything that mutates needs
  an explicit flag** — `scripts/probe_write_contract.py` is the pattern
  (`--allow-mutating`, and the irreversible stage makes you name the players).

## How lazybot talks to Yahoo

Yahoo's public Fantasy API is read-only (`fspt-w` returns `invalid_scope`) and
now requires a human-reviewed application. lazybot uses the **website's own
transport** with the owner's session cookies instead:

```
GET  pub-api.fantasysports.yahoo.com/fantasy/v3/getCrumb?format=json_f   -> crumb
PUT  pub-api-rw…/fantasy/v2/team/{team_key}/roster?format=json_f&crumb=… -> 200
POST pub-api-rw…/fantasy/v2/league/{league_key}/transactions             -> 201
GET  …/transactions;team_key={team_key};type=waiver                      -> pending claims
DELETE pub-api-rw…/fantasy/v2/transaction/{claim_key}                    -> 204
```

Contract facts worth not re-deriving:

- The crumb lives on the **read** host under **v3** and rotates: fetch it per
  write, never store it. `format=json_f` returns flat JSON.
- `player_key` is `{game_key}.p.{yahoo_id}`; the 2026 game key is **470**.
- **A roster PUT replaces the whole week's assignment.** Every player must be in
  the body with the slot they should occupy; an omitted or misparsed player is
  benched. `assert_safe_to_echo` in `execute/session_write.py` validates the
  before-read before it is echoed, and nothing may bypass it.
- The lineup body is **per-player `<position>`**, not
  `<action>start_active_players</action>` (that is Yahoo's own auto-start, and
  would submit Yahoo's lineup rather than ours).
- The **same** `add/drop` body serves an immediate free-agent add and a waiver
  claim; Yahoo decides which from the player's status. A claim is confirmed by
  the team-scoped waiver query, **never** by the roster, and `executed` for a
  `WAIVER_CLAIM` can only mean *queued*.

Consequences for the code:

- **The executor is chosen by the flags and the kind, in one place:
  `execute/factory.py`.** `SET_LINEUP` answers to `writes_allowed`;
  `ADD_DROP` and `WAIVER_CLAIM` answer to `transaction_writes_allowed`; anything
  else falls through to `AdvisoryExecutor`, which decides and instructs but
  executes nothing. `kind` is required, never defaulted.
- **Two flags, because two risks.** `transaction_writes_allowed = writes_allowed
  and bot_transactions_allowed`. A bad lineup costs one week; a drop is
  irreversible the instant Yahoo accepts it.
- **`protected_players` is enforced.** `assert_safe_to_drop` in
  `execute/transactions.py` refuses any drop naming one, and any drop that would
  leave nobody eligible at a required position.
- **Yahoo's can't-cut list changes during the season.** The scan avoids flagged
  players, the executor refuses them, and a 400 holds the move for the cycle
  while the worker tries the next-best one.
- **Judge a move against `planned_lineup`, never the page's slots.** Midweek
  scans run before the lineup is set, so the page still shows last week's.
- **Never report a decision as executed when it was only recommended.** A user
  who believes their lineup was set and finds out Monday that it wasn't is the
  worst failure this system can produce.
- All analysis is transport-independent. If Yahoo changes the transport, only
  `execute/` changes.

## Core doctrines

**D1 — The optimizer decides, Claude advises.**
No LLM output may directly become a roster move. Claude Routines submit *numeric
adjustments* and *narratives*; the engine re-optimizes deterministically from the
adjusted numbers. Every decision must be reproducible from the stored inputs alone.

**D2 — The engine never blocks on a routine.**
Routine output carries a TTL. Stale or absent input is a normal state, not an error:
optimize on the numbers and stamp the decision `llm_input: stale | absent`. Nothing
time-critical may depend on a routine having run.

**D3 — Every Yahoo write is idempotent.**
Keyed on `(league_key, week, decision_hash)`. A retry, a double-fire, or a redeploy
mid-job must never produce a second claim or a second lineup submission.

**D4 — Decisions are proposed, then executed.**
Writes go through the veto queue: row at `status=pending` with an `execute_at`,
Telegram alert with a kill link, worker executes on the deadline. No code path may
call the Yahoo write API outside `execute/`.

**D5 — Maximize each week's P(win) independently; value cross-week decisions in playoff odds.**

Because P(season wins ≥ k) is monotone increasing in every week's win
probability, maximizing each week independently also maximizes playoff and title
odds. **A poor record is never a reason to add variance beyond what maximizes the
current week.** Within a week, variance and win probability are not in tension:
for an underdog the higher-variance lineup *is* the higher-P(win) lineup, so
taking variance there is p_i maximization, not a risk tilt.

Three caveats that survive the monotonicity argument:
- Points-for tiebreakers make the objective monotone in wins *and* in PF, so a
  lineup raising p_i while lowering E[PF] is a real tradeoff.
- Clinched and eliminated states make weekly P(win) worthless.
- The argument covers only decisions whose consequences end at the final whistle.
  FAAB, drops, stashes and trades carry cross-week option value and MUST be
  valued against a season objective — the same player is worth twenty times more
  to a bubble team than a clinched one.

**Why lineups are nonetheless expected-points optimal today, and what would
change that.** Win-probability search was built and removed, but *not* because
the objective was wrong — monotonicity says the objective is right. It was
removed because there is nothing for it to act on: `expected_sd()` makes spread a
deterministic function of the projection, so there is no dispersion at a fixed
projection to exploit, and it measured −0.002pp out of sample. Ship a real
per-player variance model that survives out-of-sample validation and rebuilding
the optimizer becomes correct. See `decide/lineup.py`.

**D6 — Evaluate out of sample, always.**
Choosing and scoring on the same simulation draw is in-sample and will show an
improvement that does not exist — this is exactly how a worthless optimizer
shipped. Any claim that a decision rule beats a baseline must be measured on an
independent draw, or on a held-out season.

**D7 — Model constants are earned, not assumed.**
Every number in `projections/distributions.py` is fitted from nflverse data and
carries its R^2 or test statistic in a comment. When evidence is weak, the effect
is clamped hard (see `variance_multiplier`, out-of-sample r = 0.14) or omitted.
Do not widen a bound because a result feels wrong; re-run
`scripts/fit_variance.py` and change the constant with the evidence.

## Execution rules

- Python 3.13, Poetry, `ruff` + `pytest`. TypeScript on `pnpm`, `vitest` + Prettier.
- Extend existing modules over creating new ones.
- Investigate root causes before proposing fixes — do not ship the first plausible fix.
- Every scheduled job writes a breadcrumb (`status`, `started_at`, `stages`, `errors[]`)
  and checks `BOT_ENABLED` / `BOT_DRY_RUN` before doing anything.
- Cron expressions are written in UTC with a comment giving the PT time and a DST note.
- Telegram token is validated *before* the work runs — a dead token must fail loudly.
- American English everywhere, including code comments and commit messages.

## Decision rules

- Unmapped player in the crosswalk → skip the player and alert; never guess a match.
- Data source down → degrade the ensemble to available sources; record which fed the
  decision. Never fail the whole job over one source.
- Yahoo write returns non-2xx → do not retry blindly. Log, alert, leave the row
  `failed`, and let the next scheduled run reconsider from current state.

**A fixture is a photograph of one state, and a parser fitted to it is fitted to
that state.** Every HTML fixture here was captured on 2026-09-14: an unplayed
week, team sitting fourth. Yahoo renders a played week with the team first
differently, and on 2026-09-22 three parsers broke at once on markup no fixture
contained — a full test suite green the whole time. The team record needed
`(4th Place)` and got `1st Place`; the scoreboard's record div gained `| 1st`;
`gameData` turned out to be emitted only for the current week, so it could never
confirm a past one. A suite that has never seen production data is untested, not
passing. When a parser is the thing under suspicion, run it against the live
league — reads are allowed — before trusting green.

**A quiet refusal that also stops the job is how a parser regression becomes a
dead job.** `_why_not_scorable` marks refusals `loud` or quiet, and quiet is
right for "nothing to score yet". But `not_played` is quiet AND terminal for the
sweep, so a scoreboard that parsed zero matchups reported "not played" for a week
that was played, stopped, and passed. Before making a refusal quiet, ask whether
it can also be produced by something being broken — and if it can, it must be
distinguishable from the benign case at the point it is raised, not downstream.


## After code changes

```bash
cd packages/engine && poetry run ruff check . && poetry run pytest -q
cd apps/web && pnpm lint && pnpm test run && pnpm build
```

