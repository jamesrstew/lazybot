import { SourceBanner, Unavailable } from "@/components/source-banner";
import { Bar, Card, Meter, Pill, Stat, TableScroll, Td, Th } from "@/components/ui";
import {
  availabilitySource,
  benchReason,
  benchRows,
  changesVsNaive,
  formatWhen,
  gainVsNaive,
  lineupRows,
  percent,
  points,
  pp,
  rawPoints,
  signedPoints,
  startRisk,
  weightedProjection,
} from "@/lib/decision";
import { getWeek, type PlayerWeek, type WeekDecision } from "@/lib/engine";

export const dynamic = "force-dynamic";

const FIXTURE =
  "The engine does not serve /api/week yet, so this is an invented roster with " +
  "invented projections. The arithmetic between the columns is real — " +
  "availability, the injury discount and the weighted points are computed the " +
  "way decide/weekly.py computes them — but no player, projection or win " +
  "probability on this page describes an actual league.";

export default async function Page() {
  const state = await getWeek();
  if (state.source === "unavailable") {
    return <Unavailable error={state.error} what="This week’s decision" />;
  }

  const week = state.data;
  const gain = gainVsNaive(week);
  const chosenIds = week.lineup.assignments.map((f) => f.player_id);
  const chosenPoints = rawPoints(week, chosenIds);
  const naivePoints = rawPoints(week, week.naive_player_ids);
  const { benched, started } = changesVsNaive(week);

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h1 className="text-xl font-semibold tracking-tight">
          Week {week.week} · {week.season}
          <span className="ml-2 font-normal text-neutral-500 dark:text-neutral-400">
            vs {week.opponent_name}
          </span>
        </h1>
        <p className="text-sm text-neutral-500 dark:text-neutral-400">
          Locks {formatWhen(week.deadline)} · decided {formatWhen(week.generated_at)}
        </p>
      </header>

      <SourceBanner state={state} fixture={FIXTURE} />

      <WinProbability
        week={week}
        gain={gain}
        chosenPoints={chosenPoints}
        naivePoints={naivePoints}
      />

      <Instruction week={week} benched={benched} started={started} gain={gain} />

      <Card
        title="Starting lineup"
        hint="Yahoo shows the first number. The bot ranks on the last one."
      >
        <TableScroll>
          <table className="w-full text-sm">
            <thead className="border-b border-neutral-200 dark:border-neutral-800">
              <tr>
                <Th>Slot</Th>
                <Th>Player</Th>
                <Th align="right">Yahoo</Th>
                <Th align="right">If he plays</Th>
                <Th align="right">P(play)</Th>
                <Th align="right">Weighted</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {lineupRows(week).map((row) => (
                <tr key={row.index}>
                  <Td className="font-mono text-xs text-neutral-500 dark:text-neutral-400">
                    {row.slot}
                  </Td>
                  <Td>
                    <PlayerCell player={row.player} />
                    {!row.in_naive && (
                      <span className="mt-1 block">
                        <Pill tone="accent">Yahoo would bench him</Pill>
                      </span>
                    )}
                    {row.displaced && (
                      <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
                        Swapped in over {row.displaced.name} for win probability, not
                        for points.
                      </p>
                    )}
                    {startRisk(row.player) && (
                      <p className="mt-1 text-xs text-amber-700 dark:text-amber-400">
                        {startRisk(row.player)}
                      </p>
                    )}
                  </Td>
                  <Td align="right" mono className="text-neutral-500 dark:text-neutral-400">
                    {points(row.player.projection)}
                  </Td>
                  <Td align="right" mono>
                    {points(row.player.adjusted_projection)}
                  </Td>
                  <Td align="right">
                    <Availability player={row.player} />
                  </Td>
                  <Td align="right" mono className="font-medium">
                    {points(weightedProjection(row.player))}
                  </Td>
                </tr>
              ))}
            </tbody>
            <tfoot className="border-t border-neutral-200 dark:border-neutral-800">
              <tr>
                <Td />
                <Td className="text-xs text-neutral-500 dark:text-neutral-400">
                  Total
                </Td>
                <Td align="right" mono className="text-neutral-500 dark:text-neutral-400">
                  {points(chosenPoints)}
                </Td>
                <Td />
                <Td />
                <Td align="right" mono className="font-medium">
                  {points(week.lineup.expected_points)}
                </Td>
              </tr>
            </tfoot>
          </table>
        </TableScroll>
        <p className="border-t border-neutral-200 px-4 py-2.5 text-xs text-neutral-500 dark:border-neutral-800 dark:text-neutral-400">
          <b>If he plays</b> applies the 0.85x production penalty measured on
          questionable players who suit up. <b>Weighted</b> multiplies that by the
          chance he plays at all — the quantity the optimizer actually ranks.
        </p>
      </Card>

      <Card title="Bench" hint="Every one of them, and why.">
        <TableScroll>
          <table className="w-full text-sm">
            <thead className="border-b border-neutral-200 dark:border-neutral-800">
              <tr>
                <Th>Player</Th>
                <Th align="right">Yahoo</Th>
                <Th align="right">P(play)</Th>
                <Th align="right">Weighted</Th>
                <Th className="w-1/2">Why he is sitting</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100 dark:divide-neutral-900">
              {benchRows(week).map(({ player, in_naive }) => (
                <tr key={player.player_id}>
                  <Td>
                    <PlayerCell player={player} />
                    {in_naive && (
                      <span className="mt-1 block">
                        <Pill tone="warn">Yahoo would start him</Pill>
                      </span>
                    )}
                  </Td>
                  <Td align="right" mono className="text-neutral-500 dark:text-neutral-400">
                    {points(player.projection)}
                  </Td>
                  <Td align="right">
                    <Availability player={player} />
                  </Td>
                  <Td align="right" mono>
                    {points(weightedProjection(player))}
                  </Td>
                  <Td className="text-neutral-600 dark:text-neutral-300">
                    {benchReason(player)}
                  </Td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </Card>

      <Method week={week} />
    </div>
  );
}

function WinProbability({
  week,
  gain,
  chosenPoints,
  naivePoints,
}: {
  week: WeekDecision;
  gain: number;
  chosenPoints: number;
  naivePoints: number;
}) {
  return (
    <Card>
      <div className="grid divide-y divide-neutral-200 sm:grid-cols-3 sm:divide-x sm:divide-y-0 dark:divide-neutral-800">
        <Stat
          label="Win probability, this lineup"
          value={percent(week.lineup.win_probability)}
          emphasis
          sub={`${week.n_sims.toLocaleString("en-US")} simulated matchups`}
        />
        <Stat
          label="Starting by raw projection"
          value={percent(week.naive_win_probability)}
          sub={`${pp(gain)} for making the change`}
        />
        <Stat
          label="Projected points given up"
          value={signedPoints(chosenPoints - naivePoints)}
          sub={`${points(chosenPoints)} against Yahoo’s ${points(naivePoints)}`}
        />
      </div>

      <div className="space-y-2.5 border-t border-neutral-200 px-4 py-4 dark:border-neutral-800">
        <BarRow
          label="This lineup"
          value={percent(week.lineup.win_probability)}
          fraction={week.lineup.win_probability}
          tone="accent"
        />
        <BarRow
          label="Yahoo’s optimizer"
          value={percent(week.naive_win_probability)}
          fraction={week.naive_win_probability}
        />
        <p className="pt-1 text-sm text-neutral-600 dark:text-neutral-300">
          Points are not the objective. This lineup projects{" "}
          <b>{points(Math.abs(chosenPoints - naivePoints))} fewer points</b> than the
          one Yahoo would build and wins{" "}
          <b>
            {percent(week.lineup.win_probability)} of the time against{" "}
            {percent(week.naive_win_probability)}
          </b>
          , because Yahoo prices an injured starter at his full projection and the
          simulator prices him at the odds he takes the field.
        </p>
      </div>
    </Card>
  );
}

function BarRow({
  label,
  value,
  fraction,
  tone = "muted",
}: {
  label: string;
  value: string;
  fraction: number;
  tone?: "accent" | "muted";
}) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-32 shrink-0 text-xs text-neutral-600 dark:text-neutral-300">
        {label}
      </span>
      <div className="flex-1">
        <Bar fraction={fraction} tone={tone} />
      </div>
      <span className="w-14 shrink-0 text-right font-mono text-xs tabular-nums">
        {value}
      </span>
    </div>
  );
}

function Instruction({
  week,
  benched,
  started,
  gain,
}: {
  week: WeekDecision;
  benched: PlayerWeek[];
  started: PlayerWeek[];
  gain: number;
}) {
  const noChange = benched.length === 0 && started.length === 0;

  return (
    <Card
      title="Do this"
      hint={
        week.outcome === "executed"
          ? "Already set on Yahoo."
          : "Nothing has been submitted. Yahoo’s API is read-only; this is yours to enter."
      }
      right={
        <Pill tone={week.outcome === "executed" ? "ok" : "warn"}>
          {week.outcome === "executed" ? "executed" : "not executed"}
        </Pill>
      }
    >
      <div className="px-4 py-4">
        {noChange ? (
          <p className="text-sm">
            Start the projection-optimal lineup — no changes needed this week.
          </p>
        ) : (
          <div className="space-y-4">
            {benched.length > 0 && (
              <div>
                <div className="font-mono text-xs tracking-wide text-neutral-500 dark:text-neutral-400">
                  BENCH
                </div>
                <ul className="mt-1.5 space-y-2">
                  {benched.map((player) => (
                    <li key={player.player_id}>
                      <span className="font-medium">{player.name}</span>
                      <span className="ml-2 text-xs text-neutral-500 dark:text-neutral-400">
                        {player.position} · {player.team} {player.opponent}
                      </span>
                      <p className="text-sm text-neutral-600 dark:text-neutral-300">
                        {benchReason(player)}
                      </p>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {started.length > 0 && (
              <div>
                <div className="font-mono text-xs tracking-wide text-neutral-500 dark:text-neutral-400">
                  START
                </div>
                <ul className="mt-1.5 space-y-1">
                  {started.map((player) => (
                    <li key={player.player_id}>
                      <span className="font-medium">{player.name}</span>
                      <span className="ml-2 text-xs text-neutral-500 dark:text-neutral-400">
                        {player.position} · {player.team} {player.opponent} ·{" "}
                        {points(weightedProjection(player))} weighted
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <p className="text-sm text-neutral-600 dark:text-neutral-300">
              Cost of doing nothing: {pp(-gain)} of win probability.
            </p>
          </div>
        )}
      </div>
    </Card>
  );
}

function Method({ week }: { week: WeekDecision }) {
  const llm = {
    fresh: { tone: "ok", text: "Routine input is fresh and fed this decision." },
    stale: {
      tone: "warn",
      text: "Routine input was stale, so the decision ran on measured priors only.",
    },
    absent: {
      tone: "warn",
      text: "No routine input. The decision ran on measured priors only.",
    },
  } as const;
  const judgment = llm[week.llm_input];

  return (
    <Card title="How it got here">
      <dl className="divide-y divide-neutral-100 text-sm dark:divide-neutral-900">
        <Line label="Opponent">
          {week.opponent_name} projected {points(week.opponent_projection)} ±{" "}
          {points(week.opponent_sd)}
        </Line>
        <Line label="Simulation">
          {week.n_sims.toLocaleString("en-US")} draws, used to report win probability.
          Selection does not consult it — see Method.
        </Line>
        <Line label="Method">
          Exact expected-points optimum over availability-weighted projections.
          Win-probability search was removed after measuring −0.002pp out of sample.
        </Line>
        <Line label="Judgment layer">
          <span className="inline-flex flex-wrap items-center gap-2">
            <Pill tone={judgment.tone}>{week.llm_input}</Pill>
            {judgment.text}
          </span>
        </Line>
        {week.notes.length > 0 && (
          <Line label="Notes">
            <ul className="space-y-1">
              {week.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </Line>
        )}
      </dl>
    </Card>
  );
}

function Line({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1 px-4 py-2.5 sm:flex-row sm:gap-4">
      <dt className="w-36 shrink-0 text-neutral-500 dark:text-neutral-400">{label}</dt>
      <dd className="text-neutral-700 dark:text-neutral-200">{children}</dd>
    </div>
  );
}

function PlayerCell({ player }: { player: PlayerWeek }) {
  return (
    <span className="flex flex-wrap items-baseline gap-x-2">
      <span className="font-medium">{player.name}</span>
      <span className="text-xs text-neutral-500 dark:text-neutral-400">
        {player.position} · {player.team} {player.opponent}
      </span>
      {player.designation !== "none" && (
        <Pill tone={player.availability < 0.5 ? "bad" : "warn"}>
          {player.designation}
          {player.practice !== "unknown" ? ` · ${player.practice}` : ""}
        </Pill>
      )}
      {player.locked && <Pill tone="neutral">locked</Pill>}
    </span>
  );
}

/** Play probability, with where it came from — a measured prior, or a routine. */
function Availability({ player }: { player: PlayerWeek }) {
  const overridden = availabilitySource(player) === "override";
  return (
    <span className="inline-flex items-center justify-end gap-2">
      {overridden && (
        <Pill
          tone="accent"
          title="A Claude routine read the beat reporting and replaced the measured prior."
        >
          routine
        </Pill>
      )}
      {/* One hue, length carries the magnitude: a short bar is a risky start.
          Coloring the risky ones differently would double-encode what the
          designation pill beside the name already says. */}
      <Meter fraction={player.availability} tone="accent" />
      <span className="w-9 text-right font-mono tabular-nums">
        {percent(player.availability, 0)}
      </span>
    </span>
  );
}
