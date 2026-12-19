import { fmtDateShort, fmtDay } from "@/lib/format";
import { addDays, daysBetween } from "@/lib/reorder";
import type { Metadata } from "@/lib/types";

/** Backtest windows, calibration, simulation and the website forecast on one date axis. */
export function Timeline({ meta }: { meta: Metadata }) {
  const w = meta.backtest.windows;
  const start = w[0].start;
  const end = meta.forecast.end;
  const span = daysBetween(start, end) + 1;
  const x = (d: string) => (daysBetween(start, d) / span) * 100;
  const width = (a: string, b: string) => ((daysBetween(a, b) + 1) / span) * 100;
  const fcStart = addDays(meta.forecast.origin, 1);
  const rep = w.filter((x) => x.role === "reporting");

  const rows: { label: string; bars: { from: string; to: string; text: string; kind: "tune" | "report" | "plain" | "future" }[] }[] = [
    {
      label: "Backtest windows",
      bars: w.map((x) => ({ from: x.start, to: x.end, text: `W${x.number}`, kind: x.role === "tuning" ? "tune" : "report" })),
    },
    { label: "Interval calibration", bars: [{ from: w[0].start, to: meta.backtest.calibration_end, text: "errors", kind: "tune" }] },
    { label: "Stock simulation", bars: [{ from: meta.backtest.simulation.start, to: meta.backtest.simulation.end, text: "simulated", kind: "plain" }] },
    { label: "Website forecast", bars: [{ from: fcStart, to: end, text: `${meta.forecast.horizon_days} d`, kind: "future" }] },
  ];
  const fill = { tune: "var(--ink-2)", report: "var(--primary)", plain: "var(--rule-strong)", future: "var(--primary-soft)" };
  const ink = { tune: "var(--paper)", report: "var(--on-primary)", plain: "var(--ink)", future: "var(--ink)" };
  const rowH = 30;
  const top = 8;

  return (
    <figure>
      <div className="grid grid-cols-[7.5rem_1fr] gap-x-3 sm:grid-cols-[10rem_1fr]">
        <ul className="text-xs text-ink-2" aria-hidden="true" style={{ paddingTop: top }}>
          {rows.map((r) => (
            <li key={r.label} className="flex items-center" style={{ height: rowH }}>{r.label}</li>
          ))}
        </ul>
        <svg className="block w-full overflow-visible" height={top + rows.length * rowH + 34} aria-hidden="true" data-testid="timeline">
          {rows.map((r, i) =>
            r.bars.map((b) => (
              <g key={`${r.label}-${b.from}`}>
                <rect x={`${x(b.from)}%`} y={top + i * rowH + 4} width={`calc(${width(b.from, b.to)}% - 2px)`} height={rowH - 8}
                  fill={fill[b.kind]} stroke={b.kind === "future" ? "var(--primary)" : "none"} strokeDasharray={b.kind === "future" ? "4 3" : undefined} />
                <text x={`${x(b.from) + width(b.from, b.to) / 2}%`} y={top + i * rowH + rowH / 2 + 1} textAnchor="middle" dominantBaseline="middle"
                  fontSize="12.5" fill={ink[b.kind]} className={b.kind === "future" ? "max-sm:hidden" : undefined}>{b.text}</text>
              </g>
            )),
          )}
          <line x1={`${x(fcStart)}%`} x2={`${x(fcStart)}%`} y1="0" y2={top + rows.length * rowH + 6} stroke="var(--ink)" strokeWidth="1.5" />
          {[w[0].start, rep[0].start, end].map((d, i, all) => (
            <text key={d} x={`${x(d) + (i === all.length - 1 ? width(d, d) : 0)}%`} y={top + rows.length * rowH + 24} fontSize="12.5" fill="var(--ink-2)"
              textAnchor={i === 0 ? "start" : i === all.length - 1 ? "end" : "middle"}>
              {fmtDay(d)}
            </text>
          ))}
        </svg>
      </div>
      <figcaption className="mt-2 text-xs text-ink-2">
        Grey: used to choose models and set rules. Green: scored once, after the freezes. The vertical line is the end of the
        data ({fmtDateShort(meta.last_sales_date)}).
      </figcaption>
      <ul className="sr-only">
        {w.map((x) => (
          <li key={x.number}>Window {x.number} ({x.role}): {fmtDateShort(x.start)} to {fmtDateShort(x.end)}</li>
        ))}
        <li>Interval calibration uses errors up to {fmtDateShort(meta.backtest.calibration_end)}</li>
        <li>Stock simulation: {fmtDateShort(meta.backtest.simulation.start)} to {fmtDateShort(meta.backtest.simulation.end)}</li>
        <li>Website forecast: {fmtDateShort(fcStart)} to {fmtDateShort(end)}</li>
      </ul>
    </figure>
  );
}
