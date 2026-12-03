import { SourceBanner, Unavailable } from "@/components/source-banner";
import { Card, Pill, TableScroll, Td, Th, type Tone } from "@/components/ui";
import { formatWhen, kindLabel, outcomeLabel } from "@/lib/decision";
import {
  getDecisionLog,
  type DecisionLogEntry,
  type LlmInput,
  type Outcome,
} from "@/lib/engine";

export const dynamic = "force-dynamic";

const FIXTURE =
  "The engine does not serve /api/decisions yet, so this log is invented. The " +
  "wording of each entry follows the engine — the summary and rationale are " +
  "exactly the strings a decision produces for Telegram — but nothing here was " +
  "actually decided.";

const OUTCOME_TONES: Record<Outcome, Tone> = {
  executed: "ok",
  instructed: "accent",
  blocked: "warn",
  failed: "bad",
};

const LLM_TONES: Record<LlmInput, Tone> = {
  fresh: "ok",
  stale: "warn",
  absent: "neutral",
};

export default async function Page() {
  const state = await getDecisionLog();
  if (state.source === "unavailable") {
    return <Unavailable error={state.error} what="The decision log" />;
  }

  const entries = [...state.data].sort((a, b) =>
    b.decided_at.localeCompare(a.decided_at),
  );
  const executed = entries.filter((e) => e.outcome === "executed").length;
  const instructed = entries.filter((e) => e.outcome === "instructed").length;
  const blocked = entries.filter(
    (e) => e.outcome === "blocked" || e.outcome === "failed",
  ).length;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h1 className="text-xl font-semibold tracking-tight">Decisions</h1>
        <p className="font-mono text-sm text-neutral-500 tabular-nums dark:text-neutral-400">
          {entries.length} total · {executed} executed · {instructed} instructed ·{" "}
          {blocked} not carried out
        </p>
      </header>

      <SourceBanner state={state} fixture={FIXTURE} />

      <p className="text-sm text-neutral-600 dark:text-neutral-300">
        Every decision the engine has made, newest first, with the numbers it made
        them on. <b>Instructed</b> means the bot worked out the move and told you to
        make it — Yahoo does not grant write access, so the count of executed moves
        is expected to stay at zero until it does.
      </p>

      <ol className="space-y-4">
        {entries.map((entry) => (
          <li key={entry.id}>
            <Entry entry={entry} />
          </li>
        ))}
      </ol>
    </div>
  );
}

function Entry({ entry }: { entry: DecisionLogEntry }) {
  return (
    <Card>
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-neutral-200 px-4 py-2.5 dark:border-neutral-800">
        <span className="font-mono text-xs text-neutral-500 dark:text-neutral-400">
          {formatWhen(entry.decided_at)}
        </span>
        <Pill tone="neutral">Week {entry.week}</Pill>
        <span className="text-sm font-medium">{kindLabel(entry.kind)}</span>
        <span className="ml-auto flex items-center gap-2">
          <Pill tone={LLM_TONES[entry.llm_input]} title="Freshness of the routine input">
            judgment: {entry.llm_input}
          </Pill>
          <Pill tone={OUTCOME_TONES[entry.outcome]}>{outcomeLabel(entry.outcome)}</Pill>
        </span>
      </header>

      <div className="space-y-3 px-4 py-3">
        <pre className="font-mono text-sm whitespace-pre-wrap">{entry.summary}</pre>

        <p className="text-sm text-neutral-600 dark:text-neutral-300">
          {entry.rationale}
        </p>

        {entry.detail && (
          <p className="text-sm text-neutral-500 dark:text-neutral-400">
            {entry.detail}
          </p>
        )}
      </div>

      {entry.metrics.length > 0 && (
        <TableScroll>
          <table className="w-full border-t border-neutral-200 text-sm dark:border-neutral-800">
            <thead>
              <tr>
                {entry.metrics.map((metric) => (
                  <Th key={metric.label}>{metric.label}</Th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                {entry.metrics.map((metric) => (
                  <Td key={metric.label} mono className="pb-3 font-medium">
                    {metric.value}
                  </Td>
                ))}
              </tr>
            </tbody>
          </table>
        </TableScroll>
      )}
    </Card>
  );
}
