import "server-only";

import { MOCK_DECISION_LOG, MOCK_SCORECARD, MOCK_WEEK } from "@/lib/mocks";

/**
 * Server-side client for the Railway engine.
 *
 * The engine API key never reaches the browser: every call here runs in a
 * Server Component or Route Handler. The dashboard is a read surface — it
 * renders what the engine decided, and the only write it will ever perform is
 * a veto, which goes through the engine's signed-token endpoint.
 */

const ENGINE_URL = process.env.ENGINE_URL ?? "http://localhost:8000";
const ENGINE_API_KEY = process.env.ENGINE_API_KEY ?? "";

export type EngineHealth = {
  status: string;
  environment: string;
  bot_enabled: boolean;
  bot_dry_run: boolean;
  writes_allowed: boolean;
};

export type YahooAuthStatus = {
  connected: boolean;
  reason?: string;
};

// ---------------------------------------------------------------------------
// The decision surface
//
// These mirror the engine dataclasses field for field (snake_case, as FastAPI
// serializes them) so a reader can hold the Python and the TypeScript side by
// side. Where a name differs it is because the wire format differs: the engine
// keys `players` by id, which is sent as a list so ordering survives.
// ---------------------------------------------------------------------------

/** projections/availability.py */
export type Designation = "none" | "questionable" | "doubtful" | "out" | "ir";
export type Practice = "full" | "limited" | "dnp" | "unknown";

/** Freshness of the Claude routine input. The engine never blocks on it (D2). */
export type LlmInput = "fresh" | "stale" | "absent";

/** decide/weekly.py :: PlayerWeek, with the derived quantities resolved. */
export type PlayerWeek = {
  player_id: string;
  name: string;
  position: string;
  team: string;
  opponent: string;
  /** Yahoo's number, undiscounted for injury — the thing being corrected. */
  projection: number;
  /** Projection conditional on playing: hurt multiplier x volume multiplier. */
  adjusted_projection: number;
  /** P(takes the field). Measured prior, unless a routine overrode it. */
  availability: number;
  designation: Designation;
  practice: Practice;
  on_bye: boolean;
  locked: boolean;
  /** Set only when a Claude routine had better information than the prior. */
  play_probability_override: number | null;
};

/** decide/lineup.py :: SlotFill. Keyed by index — slot names repeat. */
export type SlotFill = {
  index: number;
  slot: string;
  player_id: string;
};

/** decide/lineup.py :: LineupDecision. Points here are availability-weighted. */
export type LineupDecision = {
  assignments: SlotFill[];
  win_probability: number;
  expected_points: number;
  baseline_assignments: SlotFill[];
  baseline_win_probability: number;
  baseline_expected_points: number;
};

/** decide/weekly.py :: WeeklyDecision, plus the context the dashboard needs. */
export type WeekDecision = {
  week: number;
  season: number;
  generated_at: string;
  /** Kickoff of the first game in the lineup. Everything expires here. */
  deadline: string;
  opponent_name: string;
  opponent_projection: number;
  opponent_sd: number;
  n_sims: number;
  lineup: LineupDecision;
  players: PlayerWeek[];
  /** What a raw-projection optimizer — Yahoo's button — would have started. */
  naive_player_ids: string[];
  naive_win_probability: number;
  llm_input: LlmInput;
  notes: string[];
  /** execute/executor.py :: Outcome. Never "executed" while Yahoo is read-only. */
  outcome: Outcome;
};

/** execute/executor.py :: ActionKind and Outcome. */
export type DecisionKind =
  | "set_lineup"
  | "add_drop"
  | "waiver_claim"
  | "trade_response";
export type Outcome = "executed" | "instructed" | "blocked" | "failed";

/**
 * One number behind a decision, already formatted by the engine.
 *
 * Deliberately a flat list rather than a per-kind union: a lineup change, a
 * FAAB bid, and a trade verdict share one stream but have nothing in common
 * numerically, and a union would make the log renderer a switch statement over
 * decision kinds that the engine would then have to keep in sync.
 */
export type DecisionMetric = {
  label: string;
  /**
   * Rendered as sent, sign and unit included. Deliberately not a number with a
   * tone applied on top: "−12.3 projected points" is a *good* outcome here, and
   * a red minus sign would say the opposite.
   */
  value: string;
};

export type DecisionLogEntry = {
  id: string;
  decided_at: string;
  week: number;
  kind: DecisionKind;
  /** action.summary — the instruction as it was sent. */
  summary: string;
  /** action.rationale — why, in the engine's own words. */
  rationale: string;
  outcome: Outcome;
  detail: string;
  llm_input: LlmInput;
  metrics: DecisionMetric[];
};

// ---------------------------------------------------------------------------
// The model scorecard
// ---------------------------------------------------------------------------

/** What the measurement bought: kept, kept but clamped, or thrown away. */
export type FindingVerdict = "adopted" | "clamped" | "rejected";

export type ModelFinding = {
  id: string;
  /** Short name, for the shared correlation axis where the claim will not fit. */
  label: string;
  claim: string;
  verdict: FindingVerdict;
  /** The headline statistic, written out. */
  statistic: string;
  /**
   * The statistic as a number when it is a correlation, so it can be drawn on
   * a shared axis. Null when the finding is not measured as an r.
   */
  r: number | null;
  sample: string;
  /** What the engine actually does about it. */
  action: string;
  /** Module that carries the constant and its evidence. */
  source: string;
};

/** The measured injury priors from projections/availability.py. */
export type AvailabilityPrior = {
  designation: string;
  practice: string;
  n: number;
  played: number;
};

/** The fitted cv = coeff * mu ** exponent curve, per position. */
export type SpreadCurve = {
  position: string;
  coefficient: number;
  exponent: number;
  r_squared: number;
  family: string;
};

export type ModelScorecard = {
  fitted_at: string;
  dataset: string;
  findings: ModelFinding[];
  availability_priors: AvailabilityPrior[];
  spread_curves: SpreadCurve[];
};

// ---------------------------------------------------------------------------
// Transport
// ---------------------------------------------------------------------------

/** Discriminated so a page can render a real error state instead of throwing. */
export type EngineResult<T> =
  | { ok: true; data: T }
  | { ok: false; error: string };

type EngineFailure = {
  ok: false;
  /** Null when the request never reached the engine at all. */
  status: number | null;
  error: string;
};

async function request<T>(
  path: string,
): Promise<{ ok: true; data: T } | EngineFailure> {
  try {
    const response = await fetch(`${ENGINE_URL}${path}`, {
      headers: ENGINE_API_KEY ? { "X-API-Key": ENGINE_API_KEY } : {},
      // Bot state changes on the engine's schedule, not ours. Never serve a
      // cached lineup — a stale dashboard during the Sunday inactive sweep is
      // worse than no dashboard.
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });

    if (!response.ok) {
      return {
        ok: false,
        status: response.status,
        error: `Engine returned ${response.status}`,
      };
    }
    return { ok: true, data: (await response.json()) as T };
  } catch (error) {
    const reason = error instanceof Error ? error.message : "unknown error";
    return {
      ok: false,
      status: null,
      error: `Cannot reach engine at ${ENGINE_URL}: ${reason}`,
    };
  }
}

async function engineFetch<T>(path: string): Promise<EngineResult<T>> {
  const result = await request<T>(path);
  return result.ok ? result : { ok: false, error: result.error };
}

/**
 * Where the numbers on screen came from.
 *
 * The distinction is load-bearing, not decoration. A dashboard that cannot
 * tell a real decision from a fixture is worse than no dashboard, so every
 * page renders the source and mock data is labeled wherever it appears.
 */
export type Sourced<T> =
  | { source: "engine"; data: T }
  | { source: "mock"; data: T; reason: string }
  | { source: "unavailable"; error: string };

/**
 * Fetch a decision surface, falling back to a labeled fixture.
 *
 * Two failures are the *normal* state of this project today and are worth
 * rendering a fixture for: a 404 (the endpoint is not built yet) and an
 * unreachable engine (nothing running locally). Anything else — a 500, a 403,
 * a timeout against a live endpoint — is a genuine outage during a week that
 * matters, and showing a plausible lineup in its place is exactly the failure
 * the advisory doctrine forbids. Those surface as an error.
 */
async function fetchOrMock<T>(path: string, fixture: T): Promise<Sourced<T>> {
  const result = await request<T>(path);
  if (result.ok) return { source: "engine", data: result.data };
  if (result.status === 404 || result.status === null) {
    return { source: "mock", data: fixture, reason: result.error };
  }
  return { source: "unavailable", error: result.error };
}

export const getHealth = () => engineFetch<EngineHealth>("/health");
export const getYahooStatus = () =>
  engineFetch<YahooAuthStatus>("/auth/yahoo/status");

export const getWeek = () => fetchOrMock<WeekDecision>("/api/week", MOCK_WEEK);
export const getDecisionLog = () =>
  fetchOrMock<DecisionLogEntry[]>("/api/decisions", MOCK_DECISION_LOG);
export const getScorecard = () =>
  fetchOrMock<ModelScorecard>("/api/model", MOCK_SCORECARD);
