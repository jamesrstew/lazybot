"""Suite-wide guards."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_sleeper_network(monkeypatch):
    """Every lineup run and waiver scan now asks Sleeper for a second opinion.
    A test must never reach the real API -- it would make the suite depend on
    the network and on whatever Sleeper projects today. Unavailable is the
    state every pre-existing test was written against (Yahoo alone), so that is
    the default; a test that wants lines patches `fetch_projections` itself."""
    from fantasy_bot.ingest import sleeper

    def refuse(*_args, **_kwargs):
        raise sleeper.SleeperUnavailableError("network disabled in tests")

    monkeypatch.setattr(sleeper, "fetch_projections", refuse)
    monkeypatch.setattr(sleeper, "fetch_results", refuse)
