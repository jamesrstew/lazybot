/**
 * Presentational primitives shared by the three dashboard pages.
 *
 * Dense by design: this is an instrument panel read in a hurry on a Sunday
 * morning, so information density beats whitespace, and every number that
 * carries a unit carries it on screen.
 */

const TONES = {
  ok: "bg-emerald-100 text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300",
  warn: "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  bad: "bg-red-100 text-red-800 dark:bg-red-950 dark:text-red-300",
  live: "bg-red-600 text-white",
  accent: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
  neutral: "bg-neutral-100 text-neutral-700 dark:bg-neutral-800 dark:text-neutral-300",
} as const;

export type Tone = keyof typeof TONES;

export function Pill({
  tone = "neutral",
  children,
  title,
}: {
  tone?: Tone;
  children: React.ReactNode;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap ${TONES[tone]}`}
    >
      {children}
    </span>
  );
}

export function Card({
  title,
  hint,
  right,
  children,
}: {
  title?: string;
  hint?: string;
  right?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-lg border border-neutral-200 dark:border-neutral-800">
      {title && (
        <header className="flex items-baseline justify-between gap-4 border-b border-neutral-200 px-4 py-2.5 dark:border-neutral-800">
          <div>
            <h2 className="text-sm font-semibold tracking-tight">{title}</h2>
            {hint && (
              <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
                {hint}
              </p>
            )}
          </div>
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({
  label,
  value,
  sub,
  emphasis = false,
}: {
  label: string;
  value: string;
  sub?: string;
  emphasis?: boolean;
}) {
  return (
    <div className="px-4 py-3">
      <div className="text-xs text-neutral-500 dark:text-neutral-400">{label}</div>
      <div
        className={`mt-1 font-mono tabular-nums ${
          emphasis ? "text-3xl font-semibold" : "text-xl"
        }`}
      >
        {value}
      </div>
      {sub && (
        <div className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">{sub}</div>
      )}
    </div>
  );
}

/**
 * One magnitude bar. Emphasis rather than category: the bar that is the point
 * is in the accent hue, everything it is compared against is gray.
 */
export function Bar({
  fraction,
  tone = "muted",
}: {
  fraction: number;
  tone?: "accent" | "muted";
}) {
  const width = `${Math.max(0, Math.min(1, fraction)) * 100}%`;
  const fill =
    tone === "accent"
      ? "bg-blue-600 dark:bg-blue-500"
      : "bg-neutral-400 dark:bg-neutral-600";
  return (
    <div
      className="h-2 w-full overflow-hidden rounded-sm bg-neutral-100 dark:bg-neutral-800"
      role="presentation"
    >
      <div className={`h-full rounded-sm ${fill}`} style={{ width }} />
    </div>
  );
}

/** A 0-100% meter with the value written out. Used for play probability. */
export function Meter({
  fraction,
  tone = "muted",
}: {
  fraction: number;
  tone?: "accent" | "muted";
}) {
  return (
    <div className="w-16">
      <Bar fraction={fraction} tone={tone} />
    </div>
  );
}

export function Th({
  children,
  align = "left",
  className = "",
}: {
  children?: React.ReactNode;
  align?: "left" | "right";
  className?: string;
}) {
  return (
    <th
      scope="col"
      className={`px-3 py-2 text-xs font-medium text-neutral-500 dark:text-neutral-400 ${
        align === "right" ? "text-right" : "text-left"
      } ${className}`}
    >
      {children}
    </th>
  );
}

export function Td({
  children,
  align = "left",
  mono = false,
  className = "",
}: {
  children?: React.ReactNode;
  align?: "left" | "right";
  mono?: boolean;
  className?: string;
}) {
  return (
    <td
      className={`px-3 py-2 align-middle ${align === "right" ? "text-right" : ""} ${
        mono ? "font-mono tabular-nums" : ""
      } ${className}`}
    >
      {children}
    </td>
  );
}

/** Wraps a table so wide content scrolls inside the card, never the page. */
export function TableScroll({ children }: { children: React.ReactNode }) {
  return <div className="overflow-x-auto">{children}</div>;
}
