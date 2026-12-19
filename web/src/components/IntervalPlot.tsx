import { fmtSigned } from "@/lib/format";

/** Confidence intervals against a zero line, one row each. Static SVG. */
export function IntervalPlot({
  rows,
  unit,
}: {
  rows: { label: string; mean: number; low: number; high: number }[];
  unit: string;
}) {
  const lo = Math.min(0, ...rows.map((r) => r.low));
  const hi = Math.max(0, ...rows.map((r) => r.high));
  const pad = (hi - lo) * 0.08;
  const x = (v: number) => `${((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100}%`;
  const rowH = 34;
  return (
    <svg className="block w-full overflow-visible" height={rows.length * rowH + 26} role="img"
      aria-label={rows.map((r) => `${r.label}: mean ${fmtSigned(r.mean)} ${unit}, 95% interval ${fmtSigned(r.low)} to ${fmtSigned(r.high)}`).join("; ")}
      data-testid="interval-plot">
      <line x1={x(0)} x2={x(0)} y1="0" y2={rows.length * rowH} stroke="var(--ink)" strokeWidth="1" />
      <text x={x(0)} y={rows.length * rowH + 18} textAnchor="middle" fontSize="12.5" fill="var(--ink-2)">0 (no difference)</text>
      {rows.map((r, i) => {
        const y = i * rowH + rowH / 2;
        const crosses = r.low <= 0 && r.high >= 0;
        return (
          <g key={r.label}>
            <line x1={x(r.low)} x2={x(r.high)} y1={y} y2={y} stroke={crosses ? "var(--ink-2)" : "var(--primary)"} strokeWidth="3"
              strokeDasharray={crosses ? "5 3" : undefined} />
            <line x1={x(r.low)} x2={x(r.low)} y1={y - 6} y2={y + 6} stroke={crosses ? "var(--ink-2)" : "var(--primary)"} strokeWidth="2" />
            <line x1={x(r.high)} x2={x(r.high)} y1={y - 6} y2={y + 6} stroke={crosses ? "var(--ink-2)" : "var(--primary)"} strokeWidth="2" />
            <circle cx={x(r.mean)} cy={y} r="5" fill={crosses ? "var(--paper)" : "var(--primary)"} stroke={crosses ? "var(--ink)" : "var(--paper)"} strokeWidth="2" />
          </g>
        );
      })}
    </svg>
  );
}
