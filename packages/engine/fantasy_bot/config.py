"""Runtime configuration.

Every value comes from the environment. Nothing about the league format is
configured here — scoring, roster slots, waiver type, and playoff structure are
read from Yahoo's league settings endpoint at startup (see AGENTS.md).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "staging", "production"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- Runtime ----
    environment: Environment = "development"
    log_level: str = "INFO"
    data_dir: str = "/data"
    port: int = 8000

    # ---- Kill switches (D2/D4 in AGENTS.md) ----
    bot_enabled: bool = False
    bot_dry_run: bool = True
    # A SECOND switch, narrower than the first, for adds, drops and claims.
    # Turning lineups autonomous and turning transactions autonomous are not the
    # same decision and should not be the same flag: a bad lineup costs points
    # for one week and is corrected by the next run, while a drop is irreversible
    # the moment Yahoo accepts it -- this team has already lost a backup
    # quarterback that way, with Allen's bye in Week 7.
    bot_transactions_allowed: bool = False

    # ---- Yahoo ----
    yahoo_client_id: str = ""
    yahoo_client_secret: SecretStr = SecretStr("")
    yahoo_redirect_uri: str = ""
    yahoo_league_key: str = ""
    yahoo_league_id: str = ""
    # Team id within the league. NOT assumable: this league's owner is team 9,
    # and reading team 1 returned another manager's roster that still passed a
    # naive name check, because Yahoo prints the logged-in user's team name in
    # the chrome of every page.
    yahoo_team_id: str = ""
    yahoo_team_name: str = ""
    # fspt-w is read+write; fspt-r cannot set a lineup. Yahoo rejects a scope the
    # registered app has no permission for, so this is overridable without a
    # code change while the app's API Permissions are being sorted out. Empty
    # string omits the parameter entirely, letting Yahoo grant whatever the app
    # is configured for.
    yahoo_scope: str = "fspt-w"

    # ---- Storage ----
    database_url: str = "sqlite:///./fantasy_bot.db"

    # ---- Engine API ----
    engine_api_key: SecretStr = SecretStr("")
    engine_public_url: str = "http://localhost:8000"
    veto_token_secret: SecretStr = SecretStr("")

    # ---- Veto window (D4) ----
    # How long a proposal sits `pending` before the worker executes it. Per job,
    # not one constant: the Friday job has an evening to spare, the Sunday sweep
    # runs at 9:30 AM PT against a roughly 10:00 AM lock and does not.
    veto_window_minutes_lineup: int = 120
    veto_window_minutes_sweep: int = 20
    # The Thursday job runs at 8:00 AM PT against a 9:25 AM deadline (the
    # earliest Thursday kickoff, Thanksgiving's). Seventy-five minutes executes at
    # 9:15, leaving ten minutes for a worker tick or two before the row expires.
    veto_window_minutes_thursday: int = 75
    # The waiver scan runs Tuesday 6:40 AM PT against Yahoo's weekly waiver run,
    # measured at 1:13:58 AM PT Wednesday -- about eighteen hours. Twelve leaves
    # six hours of margin for a worker that is down, a redeploy, or a scan that
    # ran late, and still gives a whole evening to say no.
    veto_window_minutes_waiver: int = 720
    # The worker's poll interval. Two minutes is chosen against that Sunday
    # margin — a 9:30 proposal fires at 9:50 and has to land before the lock.
    veto_worker_interval_minutes: int = 2
    # How long a worker may hold a claimed row before it counts as stranded.
    # Longer than the executor's own 30s HTTP timeout, short enough that a crash
    # does not block the week: `executing` is an open status, so a stranded row
    # blocks every later proposal for that (league, week, kind).
    veto_lease_minutes: int = 5

    # ---- Telegram ----
    telegram_bot_token: SecretStr = SecretStr("")
    telegram_chat_id: str = ""

    # ---- Data sources ----
    fantasypros_api_key: SecretStr = SecretStr("")
    # The Sleeper blend (projections/consensus.py) is graded on half-PPR box
    # scores, so in any other format it would earn a weight against the wrong
    # truth and push the wrong players down. It only collects evidence unless
    # the league is confirmed to score 0.5 per reception.
    consensus_half_ppr: bool = False

    # ---- Safety rails ----
    max_faab_pct_per_claim: int = Field(
        default=60, ge=1, le=100, description="Hard cap on any single bid, % of remaining budget"
    )
    protected_players: list[str] = Field(
        default_factory=list, description="Yahoo player IDs the bot may never drop unattended"
    )
    llm_input_ttl_hours: int = Field(
        default=48, ge=1, description="Age past which routine adjustments are treated as stale"
    )

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def writes_allowed(self) -> bool:
        """The only place that decides whether a real Yahoo mutation may happen."""
        return self.bot_enabled and not self.bot_dry_run

    @property
    def transaction_writes_allowed(self) -> bool:
        """Adds, drops and claims. Strictly narrower than `writes_allowed`.

        Computed here, next to the flag it narrows, so the two can never be
        read from different places and disagree. Being a conjunction is the
        point: every kill switch that stops a lineup write also stops a
        transaction, and one more stops only transactions.

        A roster PUT is recoverable -- the next scheduled run re-derives the
        lineup from current state. A drop is not: the player enters the pool
        and another team can take him before anyone notices.
        """
        return self.writes_allowed and self.bot_transactions_allowed


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
