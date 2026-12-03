import type {
  DecisionLogEntry,
  ModelScorecard,
  PlayerWeek,
  WeekDecision,
} from "@/lib/engine";

/**
 * Fixtures for the decision endpoints the engine does not serve yet.
 *
 * Two rules held throughout, because a dashboard that can be mistaken for a
 * real one is worse than no dashboard:
 *
 * 1. **Nothing here is a real result.** Player names are invented and the win
 *    probabilities are illustrative. Every page that renders a fixture says so
 *    at the top, and the numbers are internally consistent so the *shape* of a
 *    real decision is honest even though the values are not.
 * 2. **The model scorecard is the exception, and it is real.** Those numbers
 *    are transcribed from the engine source, which carries the R^2 and test
 *    statistic behind each one. They are fixtures only in the sense that no
 *    endpoint serves them yet — the values are the measured values, and each
 *    row cites the module it came from.
 *
 * Availability and adjusted projections below are computed the way
 * decide/weekly.py computes them (measured prior x 0.85 when questionable), so
 * the arithmetic on screen adds up.
 */

const PLAYERS: PlayerWeek[] = [
  {
    player_id: "mock-kerrigan",
    name: "Miles Kerrigan",
    position: "QB",
    team: "PHI",
    opponent: "@ DAL",
    projection: 21.4,
    adjusted_projection: 21.4,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-mercer",
    name: "Hollis Mercer",
    position: "RB",
    team: "DET",
    opponent: "vs CHI",
    projection: 15.8,
    adjusted_projection: 15.8,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    // The headline case: Yahoo shows 16.0 and a "Q", and nothing else.
    player_id: "mock-rowe",
    name: "Jalen Rowe",
    position: "RB",
    team: "SEA",
    opponent: "@ ARI",
    projection: 16.0,
    adjusted_projection: 13.6,
    availability: 0.44,
    designation: "questionable",
    practice: "dnp",
    on_bye: false,
    locked: false,
    play_probability_override: 0.44,
  },
  {
    player_id: "mock-okafor",
    name: "Deshawn Okafor",
    position: "RB",
    team: "MIA",
    opponent: "vs NYJ",
    projection: 11.2,
    adjusted_projection: 11.2,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-nolan",
    name: "Trey Nolan",
    position: "RB",
    team: "HOU",
    opponent: "@ IND",
    projection: 6.4,
    adjusted_projection: 6.4,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-vance",
    name: "Tyrell Vance",
    position: "WR",
    team: "CIN",
    opponent: "vs BAL",
    projection: 17.1,
    adjusted_projection: 17.1,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    // Started despite a designation: 86% to play still clears the field.
    player_id: "mock-sandoval",
    name: "Emmett Sandoval",
    position: "WR",
    team: "GB",
    opponent: "@ MIN",
    projection: 13.6,
    adjusted_projection: 11.56,
    availability: 0.855,
    designation: "questionable",
    practice: "full",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-amaya",
    name: "Curtis Amaya",
    position: "WR",
    team: "LAC",
    opponent: "vs DEN",
    projection: 11.8,
    adjusted_projection: 11.8,
    availability: 0.01,
    designation: "doubtful",
    practice: "dnp",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-castillo",
    name: "Ruben Castillo",
    position: "WR",
    team: "TB",
    opponent: "@ ATL",
    projection: 10.4,
    adjusted_projection: 8.84,
    availability: 0.679,
    designation: "questionable",
    practice: "limited",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-bly",
    name: "Marcus Bly",
    position: "WR",
    team: "KC",
    opponent: "vs LV",
    projection: 9.1,
    adjusted_projection: 9.1,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-rankin",
    name: "Dee Rankin",
    position: "WR",
    team: "NYG",
    opponent: "@ WAS",
    projection: 5.9,
    adjusted_projection: 5.9,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-whitfield",
    name: "Grady Whitfield",
    position: "TE",
    team: "SF",
    opponent: "vs LAR",
    projection: 9.7,
    adjusted_projection: 9.7,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-brandt",
    name: "Cal Brandt",
    position: "TE",
    team: "NO",
    opponent: "BYE",
    projection: 4.2,
    adjusted_projection: 4.2,
    availability: 0,
    designation: "none",
    practice: "unknown",
    on_bye: true,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-pilar",
    name: "Dax Pilar",
    position: "QB",
    team: "BUF",
    opponent: "BYE",
    projection: 15.2,
    adjusted_projection: 15.2,
    availability: 0,
    designation: "none",
    practice: "unknown",
    on_bye: true,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-holm",
    name: "Anders Holm",
    position: "K",
    team: "JAX",
    opponent: "vs TEN",
    projection: 8.3,
    adjusted_projection: 8.3,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
  {
    player_id: "mock-steelworks",
    name: "Steelworks D/ST",
    position: "DEF",
    team: "PIT",
    opponent: "@ CLE",
    projection: 7.6,
    adjusted_projection: 7.6,
    availability: 0.924,
    designation: "none",
    practice: "unknown",
    on_bye: false,
    locked: false,
    play_probability_override: null,
  },
];

const SLOTS = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "W/R/T", "K", "DEF"];

/** Chosen lineup, in slot order. */
const CHOSEN = [
  "mock-kerrigan",
  "mock-mercer",
  "mock-okafor",
  "mock-vance",
  "mock-sandoval",
  "mock-bly",
  "mock-whitfield",
  "mock-nolan",
  "mock-holm",
  "mock-steelworks",
];

/**
 * The naive lineup: raw projections with no injury discount, which is what
 * Yahoo's optimize button builds. It differs at the
 * flex only: as an underdog the optimizer took the touchdown-dependent back
 * over the safer, injury-gated receiver, giving up 0.1 weighted points for
 * 0.6pp of win probability.
 */
const BASELINE = CHOSEN.map((id) => (id === "mock-nolan" ? "mock-castillo" : id));

const fills = (ids: string[]) =>
  ids.map((player_id, index) => ({ index, slot: SLOTS[index], player_id }));

export const MOCK_WEEK: WeekDecision = {
  week: 2,
  season: 2026,
  generated_at: "2026-09-13T13:05:00Z",
  deadline: "2026-09-13T17:00:00Z",
  opponent_name: "Turnpike Terrors",
  opponent_projection: 118.4,
  opponent_sd: 24.0,
  n_sims: 20000,
  lineup: {
    assignments: fills(CHOSEN),
    win_probability: 0.412,
    expected_points: 108.4,
    baseline_assignments: fills(BASELINE),
    baseline_win_probability: 0.406,
    baseline_expected_points: 108.5,
  },
  players: PLAYERS,
  naive_player_ids: [
    "mock-kerrigan",
    "mock-rowe",
    "mock-mercer",
    "mock-vance",
    "mock-sandoval",
    "mock-amaya",
    "mock-whitfield",
    "mock-okafor",
    "mock-holm",
    "mock-steelworks",
  ],
  naive_win_probability: 0.336,
  llm_input: "fresh",
  notes: [
    "On bye: Cal Brandt, Dax Pilar.",
    "Routine input 09:40 ET: Rowe is a true game-time decision and the beat reporting is more pessimistic than the practice-report prior (51%), so the override stands at 44%.",
  ],
  outcome: "instructed",
};

export const MOCK_DECISION_LOG: DecisionLogEntry[] = [
  {
    id: "mock-w2-lineup",
    decided_at: "2026-09-13T13:05:00Z",
    week: 2,
    kind: "set_lineup",
    summary: "BENCH:  Curtis Amaya, Jalen Rowe\nSTART:  Marcus Bly, Trey Nolan",
    rationale:
      "Win probability 41.2%, against 33.6% if you start by raw projection (+7.6pp). " +
      "Curtis Amaya projects 11.8 but is only 1% to play; Yahoo shows the full number. " +
      "Jalen Rowe projects 16.0 but is only 44% to play; Yahoo shows the full number. " +
      "Emmett Sandoval is 86% to play. On bye: Cal Brandt, Dax Pilar.",
    outcome: "instructed",
    detail: "Instruction delivered to Telegram at 09:05 ET.",
    llm_input: "fresh",
    metrics: [
      { label: "Win probability", value: "41.2%" },
      { label: "Raw-projection lineup", value: "33.6%" },
      { label: "Projected points", value: "120.2" },
    ],
  },
  {
    id: "mock-w2-faab",
    decided_at: "2026-09-09T14:30:00Z",
    week: 2,
    kind: "waiver_claim",
    summary: "CLAIM:  Trey Nolan (RB, HOU) — bid $14 of $92\nDROP:   Dee Rankin (WR, NYG)",
    rationale:
      "Worth 1.80pp of playoff odds. With 15 weeks left we expect ~5.0 more useful " +
      "claims, so this one warrants 15% of the remaining $92. League median winning " +
      "bid is 12% of starting budget.",
    outcome: "instructed",
    detail:
      "Bid entered by hand before Wednesday's deadline; waivers processed overnight.",
    llm_input: "stale",
    metrics: [
      { label: "Playoff odds", value: "+1.80pp" },
      { label: "Bid", value: "$14" },
      { label: "Budget after", value: "$78 of $100" },
    ],
  },
  {
    id: "mock-w2-trade",
    decided_at: "2026-09-09T23:40:00Z",
    week: 2,
    kind: "trade_response",
    summary: "REJECT:  give Hollis Mercer + Grady Whitfield, receive Owen Pace",
    rationale:
      "Changes playoff odds by -4.10pp (currently 1-0, 15 weeks left). Giving 2, " +
      "receiving 1.",
    outcome: "instructed",
    detail:
      "Auto-reject is the only verdict the bot may reach without you. Accepting or " +
      "proposing always waits for approval.",
    llm_input: "fresh",
    metrics: [
      { label: "Playoff odds", value: "-4.10pp" },
      { label: "Verdict", value: "auto_reject" },
    ],
  },
  {
    id: "mock-w1-sweep",
    decided_at: "2026-09-07T16:35:00Z",
    week: 1,
    kind: "set_lineup",
    summary: "BENCH:  Ruben Castillo\nSTART:  Marcus Bly",
    rationale:
      "Win probability 55.8%, against 55.1% if you start by raw projection (+0.7pp). " +
      "Ruben Castillo projects 10.4 but is only 68% to play; Yahoo shows the full " +
      "number. No fresh scouting input (absent); numbers only.",
    outcome: "blocked",
    detail: "Vetoed at 12:41 ET with the kill link. The Week 1 lineup stood as first set.",
    llm_input: "absent",
    metrics: [
      { label: "Win probability", value: "55.8%" },
      { label: "Raw-projection lineup", value: "55.1%" },
    ],
  },
  {
    id: "mock-w1-lineup",
    decided_at: "2026-09-07T13:02:00Z",
    week: 1,
    kind: "set_lineup",
    summary: "Start the projection-optimal lineup — no changes needed this week.",
    rationale:
      "Win probability 55.1%, against 55.1% if you start by raw projection (+0.0pp). " +
      "No fresh scouting input (absent); numbers only.",
    outcome: "instructed",
    detail: "Nobody on the roster carried a designation, so the two lineups agree.",
    llm_input: "absent",
    metrics: [
      { label: "Win probability", value: "55.1%" },
    ],
  },
  {
    id: "mock-w1-adddrop",
    decided_at: "2026-09-05T07:00:00Z",
    week: 1,
    kind: "add_drop",
    summary: "ADD:    Anders Holm (K, JAX)\nDROP:   Vic Sandell (K, CAR)",
    rationale:
      "Worth 0.62pp of playoff odds — above the 0.5pp bar. Free agent after waivers " +
      "cleared, so no FAAB was spent.",
    outcome: "instructed",
    detail: "",
    llm_input: "absent",
    metrics: [{ label: "Playoff odds", value: "+0.62pp" }],
  },
];

/**
 * The measured model, transcribed from the engine source.
 *
 * Unlike the fixtures above these are the real numbers, each carried in a
 * comment next to the constant it justifies. The negative results are listed
 * with the same prominence as the positive ones — three of the eight findings
 * killed a feature, and one of those is the single most common piece of
 * fantasy advice there is.
 */
export const MOCK_SCORECARD: ModelScorecard = {
  fitted_at: "2026-08-24",
  dataset:
    "nflverse, 2022-2025. 20,824 qualifying player-weeks for the variance fit; " +
    "3,955 starter-weeks of injury reports joined to weekly stats; projection " +
    "accuracy trained on 2022-2024 and evaluated on a fully held-out 2025 " +
    "(4,325 player-weeks).",
  findings: [
    {
      id: "availability",
      label: "Play probability",
      claim: "A measured play probability is worth more than every other edge combined.",
      verdict: "adopted",
      statistic: "+6.1pp win probability on a 16-point starter who is 25% to play; +3.1pp at 40%",
      r: null,
      sample: "3,955 starter-weeks, 2022-2025",
      action:
        "Availability is applied as a Bernoulli gate inside the simulation, kept separate " +
        "from the scoring distribution: a player who might not play is a different event " +
        "from a player who plays badly.",
      source: "projections/availability.py",
    },
    {
      id: "practice-split",
      label: "Practice status",
      claim: "“Questionable” alone is nearly uninformative. Questionable plus practice status is not.",
      verdict: "adopted",
      statistic: "P(played) spans 51.0% (did not practice) to 85.5% (full practice)",
      r: null,
      sample: "958 questionable starter-weeks",
      action:
        "Priors are keyed on (designation, practice). A system that stops at the " +
        "designation discards most of the signal.",
      source: "projections/availability.py",
    },
    {
      id: "prior-season-anchor",
      label: "Prior-season anchor",
      claim: "A player with no games yet can be projected from more than his position.",
      verdict: "adopted",
      statistic:
        "Week 1 MAE 5.74 → 4.84 (15.6% better); 4 distinct projected values across 355 players → 282",
      r: null,
      sample: "held-out 2025; weeks 1-3 MAE 5.33 → 4.74, full season 4.83 → 4.62",
      action:
        "Three-level shrinkage: this season's games shrink toward last season's average, " +
        "which shrinks toward the position prior. Without the middle level the model " +
        "cannot tell an elite quarterback from a third-stringer in Week 1.",
      source: "projections/baseline.py",
    },
    {
      id: "spread-curve",
      label: "Spread from projection",
      claim: "Spread is a predictable function of the projection itself.",
      verdict: "adopted",
      statistic: "cv = a·mu^b fits with R² 0.937-0.993 across positions",
      r: null,
      sample: "20,824 player-weeks, decile-binned on leave-one-out expected points",
      action:
        "Standard deviation is derived from the projection rather than estimated per " +
        "player from ~15 noisy games.",
      source: "projections/distributions.py",
    },
    {
      id: "distribution-family",
      label: "Distribution family",
      claim: "The right distribution family differs by position and by tier.",
      verdict: "adopted",
      statistic: "KS 0.023-0.053 for Normal on QB; Gamma won all 8 tested bands for skill players at mu ≥ 7",
      r: null,
      sample: "20,824 player-weeks, tested against Normal / Gamma / Lognormal",
      action:
        "Normal for QB, Gamma for skill players above 7 projected points, Lognormal " +
        "below. Assuming Normal misprices the tails that decide underdog matchups.",
      source: "projections/distributions.py",
    },
    {
      id: "td-share",
      label: "TD share to variance",
      claim: "Touchdown dependence predicts how volatile a player's week is.",
      verdict: "clamped",
      statistic: "in-sample r = +0.324; out-of-sample r = +0.137",
      r: 0.137,
      sample: "764 player-seasons; quintile means 0.833 → 1.025, monotonic",
      action:
        "Applied as a variance multiplier clamped to [0.88, 1.15]. r = 0.14 out of " +
        "sample justifies a nudge, not a thesis. If calibration shows it earns nothing " +
        "it gets deleted rather than widened.",
      source: "projections/distributions.py",
    },
    {
      id: "player-variance",
      label: "Variance as a trait",
      claim: "Individual players are reliably “boom/bust” or “safe” beyond what their projection implies.",
      verdict: "rejected",
      statistic: "split-half r = −0.094 within a season; r = +0.124 season to season",
      r: -0.094,
      sample: "764 player-seasons (≥ 12 games, ≥ 5 ppg), 2022-2025",
      action:
        "Not used anywhere. The spread between players is real — observed/predicted sd " +
        "runs 0.71 to 1.22 across the distribution — but it does not forecast itself, so " +
        "it is sampling noise, not a trait. Any bot claiming to exploit player volatility " +
        "from historical variance is fitting noise.",
      source: "projections/distributions.py",
    },
    {
      id: "matchup",
      label: "Opponent matchup",
      claim: "Opponent matchup moves a player-week projection.",
      verdict: "rejected",
      statistic: "residual correlation r = 0.057; MAE does not improve (4.59 with and without)",
      r: 0.057,
      sample: "4,325 held-out player-weeks (2025)",
      action:
        "No matchup term. The most discussed concept in the hobby is noise at the " +
        "player-week level.",
      source: "projections/baseline.py",
    },
    {
      id: "recency",
      label: "Recency weighting",
      claim: "Weighting recent games more heavily improves a projection.",
      verdict: "rejected",
      statistic: "EWMA span=3 MAE 4.85 against 4.59 for a plain season-to-date mean",
      r: null,
      sample: "4,325 held-out player-weeks (2025)",
      action:
        "The baseline is a plain season-to-date mean, shrunk toward a position prior " +
        "over 2 games. Recency chasing is the single most common piece of fantasy advice " +
        "and it measurably degrades accuracy.",
      source: "projections/baseline.py",
    },
    {
      id: "engineered-features",
      label: "Engineered usage features",
      claim: "Engineered usage features beat the season mean.",
      verdict: "rejected",
      statistic: "ridge on usage + points: MAE 4.61 against 4.59; RMSE 6.33 against 6.48",
      r: null,
      sample: "4,325 held-out player-weeks (2025)",
      action:
        "Not used. A 2% RMSE gain for worse MAE is not worth the machinery; beating the " +
        "baseline needs information a box score does not contain, which is why the " +
        "routine works on play probability rather than point estimates.",
      source: "projections/baseline.py",
    },
  ],
  availability_priors: [
    { designation: "None", practice: "—", n: 2247, played: 0.924 },
    { designation: "Questionable", practice: "Full", n: 159, played: 0.855 },
    { designation: "Questionable", practice: "Limited", n: 632, played: 0.679 },
    { designation: "Questionable", practice: "DNP", n: 151, played: 0.51 },
    { designation: "Questionable", practice: "Overall", n: 958, played: 0.681 },
    { designation: "Doubtful", practice: "—", n: 118, played: 0.008 },
    { designation: "Out", practice: "—", n: 632, played: 0.0 },
  ],
  spread_curves: [
    { position: "QB", coefficient: 7.421, exponent: -0.98, r_squared: 0.978, family: "Normal" },
    {
      position: "RB",
      coefficient: 2.637,
      exponent: -0.583,
      r_squared: 0.993,
      family: "Gamma / Lognormal",
    },
    {
      position: "WR",
      coefficient: 2.756,
      exponent: -0.594,
      r_squared: 0.989,
      family: "Gamma / Lognormal",
    },
    {
      position: "TE",
      coefficient: 2.229,
      exponent: -0.54,
      r_squared: 0.937,
      family: "Gamma / Lognormal",
    },
  ],
};
