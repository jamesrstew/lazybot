import { getHealth, getYahooStatus } from "@/lib/engine";
import { Pill } from "@/components/ui";

/**
 * Operational truth, on every page.
 *
 * The mode pill is the important one. Yahoo's API is read-only, so the bot
 * decides everything and executes nothing, and the owner must never be one
 * glance away from believing otherwise.
 */
export async function StatusStrip() {
  const [health, yahoo] = await Promise.all([getHealth(), getYahooStatus()]);

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {health.ok && health.data.writes_allowed ? (
        <Pill tone="live" title="The engine is permitted to write to Yahoo.">
          LIVE WRITES
        </Pill>
      ) : (
        <Pill
          tone="accent"
          title="The bot decides and instructs. It executes nothing on Yahoo."
        >
          ADVISORY
        </Pill>
      )}

      {health.ok ? (
        <Pill tone="ok" title={`Engine environment: ${health.data.environment}`}>
          engine · {health.data.environment}
        </Pill>
      ) : (
        <Pill tone="bad" title={health.error}>
          engine unreachable
        </Pill>
      )}

      {yahoo.ok ? (
        yahoo.data.connected ? (
          <Pill tone="ok">Yahoo connected</Pill>
        ) : (
          <Pill tone="warn" title={yahoo.data.reason}>
            Yahoo not authorized
          </Pill>
        )
      ) : (
        <Pill tone="bad" title={yahoo.error}>
          Yahoo unknown
        </Pill>
      )}
    </div>
  );
}
