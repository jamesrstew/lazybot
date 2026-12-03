import { SourceBanner, Unavailable } from "@/components/source-banner";
import { Bar, Card, Pill, TableScroll, Td, Th, type Tone } from "@/components/ui";
import { percent } from "@/lib/decision";
import {
  getScorecard,
  type FindingVerdict,
  type ModelFinding,
  type ModelScorecard,
} from "@/lib/engine";

export const dynamic = "force-dynamic";

const FIXTURE =
  "No endpoint serves the fit results yet, so this page is transcribed from the " +
  "engine source — every row cites the module that carries the constant and the " +
  "statistic behind it. The values are the measured values; re-running " +
  "scripts/fit_variance.py is what changes them.";

const VERDICT_TONES: Record<FindingVerdict, Tone> = {
  adopted: "ok",
  clamped: "warn",
  rejected: "bad",
};

const GROUPS: { verdict: FindingVerdict; title: string; blurb: string }[] = [
  {
    verdict: "adopted",
    title: "Adopted",
    blurb: "Measured, held up, and load-bearing in the engine today.",
  },
  {
    verdict: "clamped",
    title: "Kept on a short leash",
    blurb:
      "Real but weak out of sample. Applied inside hard bounds, and deleted rather than widened if it stops earning its place.",
  },
  {
    verdict: "rejected",
    title: "Tested and thrown away",
    blurb:
      "Things this bot does not do, with the measurement that stopped it. Most of them are standard fantasy practice.",
  },
];

export default async function Page() {
  const state = await getScorecard();
  if (state.source === "unavailable") {
    return <Unavailable error={state.error} what="The model scorecard" />;
  }

  const scorecard = state.data;
  const killed = scorecard.findings.filter((f) => f.verdict === "rejected").length;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h1 className="text-xl font-semibold tracking-tight">Model scorecard</h1>
        <p className="text-sm text-neutral-500 dark:text-neutral-400">
          Last fitted {scorecard.fitted_at}
        </p>
      </header>

      <SourceBanner
        state={state}
        fixture={FIXTURE}
        label="NO ENDPOINT YET"
        headline="These numbers are real. The endpoint that would serve them is not built."
      />

      <p className="text-sm text-neutral-600 dark:text-neutral-300">
        Every constant in the engine is fitted and carries its test statistic. So do
        the ideas that did not survive: {killed} of the {scorecard.findings.length}{" "}
        findings below killed a feature, and they are on this page at the same size
        as the positive results, because a scorecard that only lists wins is a sales
        page.
      </p>

      <Card title="Data behind it">
        <p className="px-4 py-3 text-sm text-neutral-700 dark:text-neutral-200">
          {scorecard.dataset}
        </p>
      </Card>

      <CorrelationChart findings={scorecard.findings} />

      {GROUPS.map((group) => {
        const findings = scorecard.findings.filter(
          (f) => f.verdict === group.verdict,
        );
        if (findings.length === 0) return null;
        return (
          <Card key={group.verdict} title={group.title} hint={group.blurb}>
            <ul className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {findings.map((finding) => (
                <li key={finding.id}>
                  <Finding finding={finding} />
                </li>
              ))}
            </ul>
          </Card>
        );
      })}

      <AvailabilityTable scorecard={scorecard} />
      <SpreadTable scorecard={scorecard} />
    </div>
  );
}

function Finding({ finding }: { finding: ModelFinding }) {
  return (
    <div className="px-4 py-3">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <Pill tone={VERDICT_TONES[finding.verdict]}>{finding.verdict}</Pill>
        <h3 className="text-sm font-medium">{finding.claim}</h3>
      </div>
      <p className="mt-1.5 font-mono text-sm tabular-nums">{finding.statistic}</p>
      <p className="mt-1.5 text-sm text-neutral-600 dark:text-neutral-300">
        {finding.action}
      </p>
      <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400">
        {finding.sample} · <span className="font-mono">{finding.source}</span>
      </p>
    </div>
  );
}

/**
 * Every finding measured as a correlation, on one axis.
 *
 * The point of drawing these together is the scale: the strongest signal
 * anyone has found here is r = 0.14 out of sample, and one of them is
 * negative. A page of separate numbers hides that; a shared axis does not.
 */
function CorrelationChart({ findings }: { findings: ModelFinding[] }) {
  const rows = findings
    .filter((f): f is ModelFinding & { r: number } => f.r !== null)
    .sort((a, b) => a.r - b.r);
  if (rows.length === 0) return null;

  const [min, max] = [-0.2, 0.4];
  const left = 210;
  const right = 620;
  const x = (r: number) => left + ((r - min) / (max - min)) * (right - left);
  const zero = x(0);
  const rowHeight = 34;
  const top = 26;
  const height = top + rows.length * rowHeight + 10;
  const ticks = [-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4];

  return (
    <Card
      title="Correlations, on one axis"
      hint="r = 0 is no relationship; r = 1 is perfect prediction."
    >
      <TableScroll>
        <svg
          viewBox={`0 0 640 ${height}`}
          className="h-auto w-full min-w-[560px]"
          role="img"
          aria-label={`Measured correlations for ${rows.length} findings, from ${rows[0].r.toFixed(3)} to ${rows[rows.length - 1].r.toFixed(3)}`}
        >
          {ticks.map((tick) => (
            <g key={tick}>
              <line
                x1={x(tick)}
                x2={x(tick)}
                y1={top - 8}
                y2={height - 14}
                className="stroke-neutral-200 dark:stroke-neutral-800"
                strokeWidth={tick === 0 ? 1.5 : 1}
              />
              <text
                x={x(tick)}
                y={height - 2}
                textAnchor="middle"
                className="fill-neutral-500 text-[10px] dark:fill-neutral-400"
              >
                {tick.toFixed(1)}
              </text>
            </g>
          ))}

          {rows.map((finding, i) => {
            const y = top + i * rowHeight;
            const start = Math.min(zero, x(finding.r));
            const width = Math.abs(x(finding.r) - zero);
            return (
              <g key={finding.id}>
                <text
                  x={left - 12}
                  y={y + 11}
                  textAnchor="end"
                  className="fill-neutral-700 text-[11px] dark:fill-neutral-200"
                >
                  {finding.label}
                </text>
                <rect
                  x={start}
                  y={y}
                  width={Math.max(width, 1.5)}
                  height={14}
                  rx={4}
                  className={
                    finding.r < 0
                      ? "fill-red-600 dark:fill-red-500"
                      : "fill-blue-600 dark:fill-blue-500"
                  }
                />
                <text
                  x={finding.r < 0 ? start - 6 : start + width + 6}
                  y={y + 11}
                  textAnchor={finding.r < 0 ? "end" : "start"}
                  className="fill-neutral-700 text-[11px] tabular-nums dark:fill-neutral-200"
                >
                  {`${finding.r >= 0 ? "+" : "−"}${Math.abs(finding.r).toFixed(3)}`}
                </text>
              </g>
            );
          })}
        </svg>
      </TableScroll>
      <p className="border-t border-neutral-200 px-4 py-2.5 text-xs text-neutral-500 dark:border-neutral-800 dark:text-neutral-400">
        Bars left of zero point the wrong way: a negative split-half correlation
        means the first half of a season tells you nothing about the second. The
        largest bar here is the touchdown-share nudge, and it is clamped.
      </p>
    </Card>
  );
}

function AvailabilityTable({ scorecard }: { scorecard: ModelScorecard }) {
  return (
    <Card
      title="Measured play probability"
      hint="The largest edge in the system. Yahoo publishes a designation, never a probability, and never discounts its projection for either."
    >
      <TableScroll>
        <table className="w-full text-sm">
          <thead className="border-b border-neutral-200 dark:border-neutral-800">
            <tr>
              <Th>Designation</Th>
              <Th>Practice</Th>
              <Th align="right">n</Th>
              <Th align="right">P(played)</Th>
              <Th className="w-1/3" />
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
            {scorecard.availability_priors.map((prior) => (
              <tr key={`${prior.designation}-${prior.practice}`}>
                <Td>{prior.designation}</Td>
                <Td className="text-neutral-500 dark:text-neutral-400">
                  {prior.practice}
                </Td>
                <Td align="right" mono className="text-neutral-500 dark:text-neutral-400">
                  {prior.n.toLocaleString("en-US")}
                </Td>
                <Td align="right" mono className="font-medium">
                  {percent(prior.played)}
                </Td>
                <Td>
                  <Bar fraction={prior.played} tone="accent" />
                </Td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="border-t border-neutral-200 px-4 py-2.5 text-xs text-neutral-500 dark:border-neutral-800 dark:text-neutral-400">
        Doubtful means out: 0.8% over 118 starter-weeks, carried in the engine as
        0.01 rather than 0.008 to avoid implying more precision than 118
        observations support. The healthy baseline is 92.4% rather than 100%
        because byes, healthy scratches and unreported issues land in the same
        bucket, which keeps every rate here comparable to the others.
      </p>
    </Card>
  );
}

function SpreadTable({ scorecard }: { scorecard: ModelScorecard }) {
  return (
    <Card
      title="Spread, derived from the projection"
      hint="cv = coefficient × mu^exponent, fitted on decile bins."
    >
      <TableScroll>
        <table className="w-full text-sm">
          <thead className="border-b border-neutral-200 dark:border-neutral-800">
            <tr>
              <Th>Position</Th>
              <Th align="right">Coefficient</Th>
              <Th align="right">Exponent</Th>
              <Th align="right">R²</Th>
              <Th>Family</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
            {scorecard.spread_curves.map((curve) => (
              <tr key={curve.position}>
                <Td className="font-medium">{curve.position}</Td>
                <Td align="right" mono>
                  {curve.coefficient.toFixed(3)}
                </Td>
                <Td align="right" mono>
                  {curve.exponent.toFixed(3)}
                </Td>
                <Td align="right" mono>
                  {curve.r_squared.toFixed(3)}
                </Td>
                <Td className="text-neutral-600 dark:text-neutral-300">
                  {curve.family}
                </Td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
      <p className="border-t border-neutral-200 px-4 py-2.5 text-xs text-neutral-500 dark:border-neutral-800 dark:text-neutral-400">
        The quarterback exponent is essentially −1, which means standard deviation
        is roughly constant at about 7.4 points however good the quarterback is.
        Elite quarterbacks are not more predictable in absolute terms, only
        relative to a higher floor.
      </p>
    </Card>
  );
}
