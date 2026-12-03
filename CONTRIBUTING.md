# Contributing to lazybot

Thanks for helping lazy people everywhere. A few things to know first.

## Read AGENTS.md

[AGENTS.md](AGENTS.md) is the design contract. It applies whether you're a
person or an AI agent. The rules that matter most:

- **The optimizer decides; an LLM only advises** (D1). No model output may
  become a roster move directly.
- **Correct or a loud refusal, never quietly wrong.** If your league format
  isn't supported, the right first contribution is usually a refusal that names
  it, then the support.
- **Evaluate out of sample** (D6). A claim that a rule beats the baseline needs
  an independent draw or a held-out season.
- **Model constants are earned** (D7). Every number in
  `projections/distributions.py` carries its fit statistic. Change one with
  evidence, not intuition.

## Safety

- **Never write to Yahoo from your development machine.** Keep
  `BOT_DRY_RUN=true` locally. Read-only scripts against your own league are fine.
- **Never commit secrets, cookies, or real league data.** If you add an HTML
  fixture captured from Yahoo, replace every manager name, team name, league ID
  and custom logo first. Public NFL player names are fine.
- Found a security problem? Don't open an issue; see [SECURITY.md](SECURITY.md).

## Good first contributions

The [known gaps](docs/SETUP.md#what-leagues-are-supported) are the roadmap:
FAAB bidding (`decide/faab.py` exists but isn't wired in), playoff calendars
other than Weeks 15–17, roster shapes read from the settings page, and waiver
days other than Wednesday. Each one needs a captured, anonymized fixture of the
Yahoo page it parses, because a parser fitted to a guess is worse than none.

## Workflow

```bash
cd packages/engine && poetry install && cd ../..
pnpm install
pnpm engine:lint && pnpm engine:test   # engine
pnpm lint && pnpm test                 # dashboard
```

Open a pull request against `main`. CI runs the full suite. Use American English
in code, comments and docs.
