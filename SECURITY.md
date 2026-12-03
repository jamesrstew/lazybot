# Security

lazybot holds a credential that is as powerful as your Yahoo password: your
logged-in session cookie. Treat your deployment accordingly.

## How your deployment is protected

- **Every admin and routine endpoint requires `X-API-Key`.** It is compared in
  constant time, and if `ENGINE_API_KEY` is unset the engine **refuses**
  (HTTP 503) rather than serving those endpoints open. Generate it with
  `openssl rand -hex 32`.
- **Veto links are signed** with `VETO_TOKEN_SECRET` (HMAC-SHA256) and bound to
  one specific proposal, so a link cannot cancel anything else. Vetoing takes a
  POST from the confirmation page, so a link preview or a crawler cannot fire it.
- **Writes are off by default.** `BOT_DRY_RUN=true` and
  `BOT_TRANSACTIONS_ALLOWED=false` are the defaults. Transactions require both
  flags, because a drop is irreversible the moment Yahoo accepts it.
- **Protected players** (`PROTECTED_PLAYERS`) can never be dropped by the bot.
- The engine logs neither the Telegram token nor the Yahoo crumb.

## What you are responsible for

- **Keep `ENGINE_API_KEY`, `VETO_TOKEN_SECRET`, and `TELEGRAM_BOT_TOKEN` secret.**
  Put them in your host's secret store, never in the repository. `.env` is
  gitignored for this reason.
- **Your engine URL is semi-public** (it appears in your veto links). That is
  fine: everything sensitive behind it requires the API key. Do not weaken that.
- **If you fork this repo publicly, your GitHub Actions logs are public.**
  Repository secrets are masked in logs, but do not add steps that print
  responses containing your roster or session details.
- **If you think your session cookie leaked**, sign out of Yahoo everywhere
  (Account security → "Sign out of all sessions"), then capture a new session.

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's
[private vulnerability reporting](../../security/advisories/new) on this
repository instead. Include what you found, how to reproduce it, and what an
attacker could do with it. You'll get an acknowledgment, and a fix or an
explanation, as soon as a maintainer can manage. This is a hobby project, so
please be patient.
