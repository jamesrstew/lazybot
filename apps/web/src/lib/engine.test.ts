import { afterEach, describe, expect, it, vi } from "vitest";

const { getHealth, getWeek } = await import("./engine");

afterEach(() => vi.unstubAllGlobals());

describe("engineFetch", () => {
  it("returns data on a 200", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ status: "ok", writes_allowed: false }), { status: 200 }),
      ),
    );
    const result = await getHealth();
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.data.writes_allowed).toBe(false);
  });

  it("surfaces a non-2xx as an error rather than throwing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 503 })));
    const result = await getHealth();
    expect(result).toEqual({ ok: false, error: "Engine returned 503" });
  });

  it("surfaces a network failure with the engine URL, so the page can say what to fix", async () => {
    // A dashboard that renders nothing when the engine is down is useless during
    // a Sunday outage; it has to say where it tried to reach and why it failed.
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("connect ECONNREFUSED")));
    const result = await getHealth();
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain("Cannot reach engine");
      expect(result.error).toContain("connect ECONNREFUSED");
    }
  });
});

describe("the mock fallback", () => {
  it("prefers the engine whenever the engine answers", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ week: 9 }), { status: 200 })),
    );
    const result = await getWeek();
    expect(result.source).toBe("engine");
    if (result.source === "engine") expect(result.data.week).toBe(9);
  });

  it("falls back to a labeled fixture when the endpoint does not exist yet", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 404 })));
    const result = await getWeek();
    expect(result.source).toBe("mock");
    if (result.source === "mock") expect(result.reason).toContain("404");
  });

  it("falls back when nothing is listening, which is every local run", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("connect ECONNREFUSED")));
    const result = await getWeek();
    expect(result.source).toBe("mock");
  });

  it("refuses to invent a lineup when a live endpoint fails", async () => {
    // A 500 on a built endpoint is an outage during a week that counts. Showing
    // a plausible fixture in its place is exactly the failure this dashboard
    // exists to prevent, so it reports the outage instead.
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 500 })));
    const result = await getWeek();
    expect(result.source).toBe("unavailable");
  });
});
