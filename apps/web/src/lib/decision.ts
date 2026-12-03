import type {
  DecisionKind,
  Outcome,
  PlayerWeek,
  WeekDecision,
} from "@/lib/engine";

/**
 * Views over a WeeklyDecision.
 *
 * These are presentation only — every number here is either read straight off
 * the decision or re-derived from it exactly as the engine derives it. No
 * ranking, no thresholds, no eligibility rules: the optimizer decided, and this
 * file explains what it decided. Anything that would change a decision belongs
 * in the engine, where it can be measured.
 */

/**
 * Availability-weighted points — what the optimizer ranks by.
 *
 * decide/weekly.py feeds `adjusted_projection() * availability()` to the
 * optimizer rather than the raw projection, and that product is the whole
 * argument against Yahoo's number. Recomputing it here keeps the column on
 * screen identical to the quantity the decision was made on.
 */
export function weightedProjection(player: PlayerWeek): number {
  return player.adjusted_projection * player.availability;
}

function index(week: WeekDecision): Map<string, PlayerWeek> {
  return new Map(week.players.map((p) => [p.player_id, p]));
}

function resolve(week: WeekDecision, ids: string[]): PlayerWeek[] {
  const players = index(week);
  return ids
    .map((id) => players.get(id))
    .filter((p): p is PlayerWeek => p !== undefined);
}

export type LineupRow = {
  index: number;
  slot: string;
  player: PlayerWeek;
  /** True when the raw-projection lineup starts this player too. */
  in_naive: boolean;
  /** Set when the expected-points optimum had someone else in this slot. */
  displaced: PlayerWeek | null;
};

export function lineupRows(week: WeekDecision): LineupRow[] {
  const players = index(week);
  const naive = new Set(week.naive_player_ids);
  const baseline = new Map(
    week.lineup.baseline_assignments.map((f) => [f.index, f.player_id]),
  );

  return week.lineup.assignments.flatMap((fill) => {
    const player = players.get(fill.player_id);
    if (!player) return [];
    const displacedId = baseline.get(fill.index);
    const displaced =
      displacedId && displacedId !== fill.player_id
        ? (players.get(displacedId) ?? null)
        : null;
    return [
      {
        index: fill.index,
        slot: fill.slot,
        player,
        in_naive: naive.has(fill.player_id),
        displaced,
      },
    ];
  });
}

export type BenchRow = {
  player: PlayerWeek;
  /** True when Yahoo's raw-projection lineup would have started him. */
  in_naive: boolean;
};

/** Everyone not starting, worst mistake first — highest raw projection on top. */
export function benchRows(week: WeekDecision): BenchRow[] {
  const starting = new Set(week.lineup.assignments.map((f) => f.player_id));
  const naive = new Set(week.naive_player_ids);
  return week.players
    .filter((p) => !starting.has(p.player_id))
    .sort((a, b) => b.projection - a.projection)
    .map((player) => ({ player, in_naive: naive.has(player.player_id) }));
}

/**
 * (benched, started) against the raw-projection lineup.
 *
 * Two lists rather than pairs, as in decide/weekly.py: the sets rarely
 * correspond slot for slot, and pairing them implies a swap that did not
 * happen. Ordered by projection so the largest disagreement with Yahoo leads.
 */
export function changesVsNaive(week: WeekDecision): {
  benched: PlayerWeek[];
  started: PlayerWeek[];
} {
  const chosen = new Set(week.lineup.assignments.map((f) => f.player_id));
  const naive = new Set(week.naive_player_ids);
  const byProjection = (a: PlayerWeek, b: PlayerWeek) =>
    b.projection - a.projection;

  return {
    benched: resolve(
      week,
      week.naive_player_ids.filter((id) => !chosen.has(id)),
    ).sort(byProjection),
    started: resolve(
      week,
      week.lineup.assignments
        .map((f) => f.player_id)
        .filter((id) => !naive.has(id)),
    ).sort(byProjection),
  };
}

export function gainVsNaive(week: WeekDecision): number {
  return week.lineup.win_probability - week.naive_win_probability;
}

/** Raw Yahoo projected points for a set of players — the number Yahoo shows. */
export function rawPoints(week: WeekDecision, ids: string[]): number {
  return resolve(week, ids).reduce((total, p) => total + p.projection, 0);
}

/**
 * Why this player is not starting.
 *
 * The availability case is the one that matters and is phrased the way the
 * engine phrases it in WeeklyDecision.rationale(), because that same sentence
 * goes out over Telegram and the two must not drift.
 */
export function benchReason(player: PlayerWeek): string {
  if (player.on_bye) return "On bye — cannot score this week.";
  if (player.designation === "out" || player.designation === "ir") {
    return "Ruled out.";
  }
  if (player.availability < 0.9) {
    return (
      `Projects ${points(player.projection)} but is only ` +
      `${percent(player.availability, 0)} to play; Yahoo shows the full number.`
    );
  }
  return (
    `Outprojected at ${points(weightedProjection(player))} availability-weighted ` +
    `points — the optimizer found a better fill for every slot he is eligible for.`
  );
}

/** The risk being carried by a player who is starting anyway, if any. */
export function startRisk(player: PlayerWeek): string | null {
  if (player.availability >= 0.9) return null;
  return (
    `${percent(player.availability, 0)} to play. Started anyway: ` +
    `${points(weightedProjection(player))} weighted points still clears the field.`
  );
}

/** Where a play probability came from. The engine's prior, or a routine. */
export function availabilitySource(player: PlayerWeek): "prior" | "override" {
  return player.play_probability_override === null ? "prior" : "override";
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

export function percent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}

/** Percentage points, always signed — the unit every gain in the system uses. */
export function pp(value: number, digits = 1): string {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(digits)}pp`;
}

export function points(value: number, digits = 1): string {
  return value.toFixed(digits);
}

export function signedPoints(value: number, digits = 1): string {
  return `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)}`;
}

const EASTERN = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York",
  weekday: "short",
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
});

/**
 * Timestamps are shown in Eastern time, always, and labeled.
 *
 * Deadlines in this system are NFL kickoffs; rendering them in the server's
 * timezone or the viewer's would put a lineup deadline an hour out on the one
 * page where being an hour out loses a game.
 */
export function formatWhen(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return `${EASTERN.format(parsed)} ET`;
}

export function hoursUntil(iso: string, now: Date): number | null {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return null;
  return (parsed.getTime() - now.getTime()) / 3_600_000;
}

const KIND_LABELS: Record<DecisionKind, string> = {
  set_lineup: "Lineup",
  add_drop: "Add / drop",
  waiver_claim: "Waiver claim",
  trade_response: "Trade response",
};

export function kindLabel(kind: DecisionKind): string {
  return KIND_LABELS[kind] ?? kind;
}

/**
 * How an outcome is worded, and it is worded carefully.
 *
 * A user who believes their lineup was set and finds out Monday that it was
 * not is the worst failure this system can produce, so "instructed" never gets
 * shortened to something that reads like "done".
 */
const OUTCOME_LABELS: Record<Outcome, string> = {
  executed: "Executed on Yahoo",
  instructed: "You were told — not executed",
  blocked: "Blocked",
  failed: "Failed",
};

export function outcomeLabel(outcome: Outcome): string {
  return OUTCOME_LABELS[outcome] ?? outcome;
}
