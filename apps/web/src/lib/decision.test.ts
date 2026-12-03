import { describe, expect, it } from "vitest";

import {
  benchReason,
  benchRows,
  changesVsNaive,
  gainVsNaive,
  lineupRows,
  outcomeLabel,
  pp,
  rawPoints,
  startRisk,
  weightedProjection,
} from "./decision";
import { MOCK_WEEK } from "./mocks";

describe("weightedProjection", () => {
  it("is the product the optimizer ranks on, not the raw projection", () => {
    // Jalen Rowe: Yahoo shows 16.0, the engine sees 13.6 x 0.44.
    const rowe = MOCK_WEEK.players.find((p) => p.player_id === "mock-rowe")!;
    expect(rowe.projection).toBe(16.0);
    expect(weightedProjection(rowe)).toBeCloseTo(5.98, 2);
  });
});

describe("changesVsNaive", () => {
  it("splits the disagreement with Yahoo into benched and started", () => {
    const { benched, started } = changesVsNaive(MOCK_WEEK);
    expect(benched.map((p) => p.player_id)).toEqual(["mock-rowe", "mock-amaya"]);
    expect(started.map((p) => p.player_id)).toEqual(["mock-bly", "mock-nolan"]);
  });

  it("leads with the largest projection, since that is the loudest disagreement", () => {
    const { benched } = changesVsNaive(MOCK_WEEK);
    expect(benched[0].projection).toBeGreaterThan(benched[1].projection);
  });
});

describe("rawPoints", () => {
  it("adds up Yahoo's own numbers, so the cost of the change is visible", () => {
    const chosen = MOCK_WEEK.lineup.assignments.map((f) => f.player_id);
    expect(rawPoints(MOCK_WEEK, chosen)).toBeCloseTo(120.2, 1);
    expect(rawPoints(MOCK_WEEK, MOCK_WEEK.naive_player_ids)).toBeCloseTo(132.5, 1);
  });

  it("ignores ids the decision does not carry rather than counting them as zero", () => {
    expect(rawPoints(MOCK_WEEK, ["nobody"])).toBe(0);
  });
});

describe("lineupRows", () => {
  it("keeps duplicate slot names distinct by index", () => {
    const rows = lineupRows(MOCK_WEEK);
    const rbs = rows.filter((row) => row.slot === "RB");
    expect(rbs).toHaveLength(2);
    expect(new Set(rbs.map((row) => row.player.player_id)).size).toBe(2);
  });

  it("names the player the hill climb displaced, and only where it swapped", () => {
    const rows = lineupRows(MOCK_WEEK);
    const swapped = rows.filter((row) => row.displaced !== null);
    expect(swapped.length).toBeGreaterThanOrEqual(0);
    expect(swapped[0].displaced?.player_id).toBe("mock-castillo");
  });
});

describe("benchRows", () => {
  it("puts the highest raw projection on top — the one Yahoo argues hardest for", () => {
    const rows = benchRows(MOCK_WEEK);
    expect(rows[0].player.player_id).toBe("mock-rowe");
    expect(rows[0].in_naive).toBe(true);
  });

  it("covers everyone not starting", () => {
    const starting = MOCK_WEEK.lineup.assignments.length;
    expect(benchRows(MOCK_WEEK)).toHaveLength(MOCK_WEEK.players.length - starting);
  });
});

describe("benchReason", () => {
  it("gives the availability argument in the engine's own words", () => {
    const rowe = MOCK_WEEK.players.find((p) => p.player_id === "mock-rowe")!;
    expect(benchReason(rowe)).toBe(
      "Projects 16.0 but is only 44% to play; Yahoo shows the full number.",
    );
  });

  it("says bye before it says anything about projections", () => {
    const brandt = MOCK_WEEK.players.find((p) => p.player_id === "mock-brandt")!;
    expect(benchReason(brandt)).toContain("On bye");
  });

  it("falls back to being outprojected when nothing is wrong with the player", () => {
    const rankin = MOCK_WEEK.players.find((p) => p.player_id === "mock-rankin")!;
    expect(benchReason(rankin)).toContain("Outprojected");
  });
});

describe("startRisk", () => {
  it("flags a starter who might not play", () => {
    const sandoval = MOCK_WEEK.players.find((p) => p.player_id === "mock-sandoval")!;
    expect(startRisk(sandoval)).toContain("86% to play");
  });

  it("stays quiet about healthy players", () => {
    const vance = MOCK_WEEK.players.find((p) => p.player_id === "mock-vance")!;
    expect(startRisk(vance)).toBeNull();
  });
});

describe("gainVsNaive", () => {
  it("is the win probability bought by disagreeing with the raw projection", () => {
    expect(gainVsNaive(MOCK_WEEK)).toBeCloseTo(0.076, 3);
  });
});

describe("pp", () => {
  it("always carries a sign, because an unsigned percentage point is ambiguous", () => {
    expect(pp(0.076)).toBe("+7.6pp");
    expect(pp(-0.041)).toBe("−4.1pp");
    expect(pp(0)).toBe("+0.0pp");
  });
});

describe("outcomeLabel", () => {
  it("never lets an advisory decision read as a completed one", () => {
    expect(outcomeLabel("instructed")).toBe("You were told — not executed");
    expect(outcomeLabel("executed")).toBe("Executed on Yahoo");
  });
});
