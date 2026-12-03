import type { Sourced } from "@/lib/engine";
import { Pill } from "@/components/ui";

/**
 * Says where the numbers below came from.
 *
 * The engine does not serve the decision endpoints yet, so most of this
 * dashboard renders fixtures. That has to be impossible to miss: a plausible
 * lineup mistaken for a real one is the failure mode this whole project is
 * built to avoid, and a small gray "demo" label is not enough.
 */
export function SourceBanner({
  state,
  fixture,
  label = "SAMPLE DATA",
  headline = "Not a real decision.",
}: {
  state: Sourced<unknown>;
  fixture: string;
  /** Overridden on the model page, where the values are real and only the
      endpoint is missing. Everywhere else the default is the honest label. */
  label?: string;
  headline?: string;
}) {
  if (state.source !== "mock") return null;

  return (
    <div className="rounded-lg border border-amber-400/70 bg-amber-50 px-4 py-3 text-sm dark:border-amber-500/40 dark:bg-amber-950/40">
      <div className="flex flex-wrap items-center gap-2">
        <Pill tone="warn">{label}</Pill>
        <span className="font-medium">{headline}</span>
      </div>
      <p className="mt-1.5 text-neutral-700 dark:text-neutral-300">{fixture}</p>
      <p className="mt-1 font-mono text-xs text-neutral-600 dark:text-neutral-400">
        {state.reason}
      </p>
    </div>
  );
}

/**
 * A live endpoint that failed. Distinct from a fixture on purpose — this is an
 * outage during a week that counts, and it should read like one.
 */
export function Unavailable({ error, what }: { error: string; what: string }) {
  return (
    <div className="rounded-lg border border-red-400/70 bg-red-50 px-4 py-3 text-sm dark:border-red-500/40 dark:bg-red-950/40">
      <div className="flex flex-wrap items-center gap-2">
        <Pill tone="bad">UNAVAILABLE</Pill>
        <span className="font-medium">{what}</span>
      </div>
      <p className="mt-1.5 font-mono text-xs text-neutral-700 dark:text-neutral-300">
        {error}
      </p>
      <p className="mt-1.5 text-neutral-700 dark:text-neutral-300">
        The engine answered, but not with this. Nothing is shown in place of it —
        a made-up lineup here would be worse than a blank panel.
      </p>
    </div>
  );
}
