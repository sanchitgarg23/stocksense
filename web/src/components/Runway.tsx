// The stock runway: how many of the next 28 days the stock covers, on the
// same 0-28 day scale in every row, with a marker where an order placed now
// would arrive. Readable without colour:
//   solid bar    days covered even if demand is high (95% cumulative bound)
//   hatched bar  days covered only at forecast demand
//   tick ▼       an order placed now arrives here (start of day lead time + 1)
// If the bar ends before the tick, stock runs out before the delivery.
import { addDays } from "@/lib/reorder";
import { fmtDay, fmtInt, plural } from "@/lib/format";
import type { Status } from "@/lib/types";

const FILL: Record<Status, string> = {
  critical: "var(--critical)",
  at_risk: "var(--at-risk)",
  order: "var(--ink-2)",
  healthy: "var(--ink-2)",
};
const HATCH: Record<Status, string> = {
  critical: "url(#rw-hatch-critical)",
  at_risk: "url(#rw-hatch-at_risk)",
  order: "url(#rw-hatch-neutral)",
  healthy: "url(#rw-hatch-neutral)",
};

/** Hatch patterns, defined once per page. */
export function RunwayPatterns() {
  const pat = (id: string, color: string) => (
    <pattern id={id} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="5" height="5" fill="var(--track)" />
      <line x1="0" y1="0" x2="0" y2="5" stroke={color} strokeWidth="2.2" />
    </pattern>
  );
  return (
    <svg width="0" height="0" aria-hidden="true" focusable="false" style={{ position: "absolute" }}>
      <defs>
        {pat("rw-hatch-critical", "var(--critical)")}
        {pat("rw-hatch-at_risk", "var(--at-risk)")}
        {pat("rw-hatch-neutral", "var(--ink-2)")}
      </defs>
    </svg>
  );
}

export interface RunwayProps {
  days: number;
  daysBound: number;
  leadTime: number;
  status: Status;
  horizon: number;
  arrivals?: { day: number; quantity: number }[];
  /** Detail view: day axis with dates and labelled markers. */
  origin?: string;
  className?: string;
}

const pct = (x: number, horizon: number) => `${(Math.max(0, Math.min(x, horizon)) / horizon) * 100}%`;

export function Runway({ days, daysBound, leadTime, status, horizon, arrivals = [], origin, className = "" }: RunwayProps) {
  const solid = Math.min(days, daysBound);
  const delivery = leadTime; // boundary between day L and day L + 1
  if (!origin) {
    return (
      <svg className={`block h-5 w-full overflow-visible ${className}`} aria-hidden="true" data-testid="runway">
        <rect x="0" y="5" width="100%" height="10" fill="var(--track)" />
        <rect className="motion-explain" x="0" y="5" width={pct(solid, horizon)} height="10" fill={FILL[status]} />
        {days > solid && (
          <rect
            className="motion-explain"
            x={pct(solid, horizon)}
            y="5"
            width={pct(days - solid, horizon)}
            height="10"
            fill={HATCH[status]}
          />
        )}
        {[7, 14, 21].map((d) => (
          <line key={d} x1={pct(d, horizon)} x2={pct(d, horizon)} y1="5" y2="15" stroke="var(--paper)" strokeWidth="1" />
        ))}
        <g className="motion-explain" style={{ transform: `translateX(${pct(delivery, horizon)})` }}>
          <line x1="0" x2="0" y1="1" y2="19" stroke="var(--ink)" strokeWidth="2" />
          <path d="M-4 0h8l-4 4z" fill="var(--ink)" />
        </g>
      </svg>
    );
  }

  // Detail view: 28 day columns, date ticks, labelled delivery and arrivals.
  const ticks = [0, 7, 14, 21, 28].filter((d) => d <= horizon);
  return (
    <figure className={className}>
      <svg className="block h-[96px] w-full overflow-visible" aria-hidden="true" data-testid="runway-detail">
        <rect x="0" y="34" width="100%" height="18" fill="var(--track)" />
        <rect className="motion-explain" x="0" y="34" width={pct(solid, horizon)} height="18" fill={FILL[status]} />
        {days > solid && (
          <rect
            className="motion-explain"
            x={pct(solid, horizon)}
            y="34"
            width={pct(days - solid, horizon)}
            height="18"
            fill={HATCH[status]}
          />
        )}
        {Array.from({ length: horizon - 1 }, (_, i) => i + 1).map((d) => (
          <line
            key={d}
            x1={pct(d, horizon)}
            x2={pct(d, horizon)}
            y1="34"
            y2="52"
            stroke="var(--paper)"
            strokeWidth={d % 7 === 0 ? 2 : 0.75}
          />
        ))}
        {ticks.map((d) => (
          <g key={d}>
            <line x1={pct(d, horizon)} x2={pct(d, horizon)} y1="52" y2="58" stroke="var(--rule-strong)" />
            <text
              x={pct(d, horizon)}
              y="72"
              textAnchor={d === 0 ? "start" : d === horizon ? "end" : "middle"}
              fontSize="12.5"
              fill="var(--ink-2)"
            >
              <tspan x={pct(d, horizon)}>{d === 0 ? "Start" : `Day ${d}`}</tspan>
              <tspan x={pct(d, horizon)} dy="16">
                {fmtDay(addDays(origin, d === 0 ? 1 : d))}
              </tspan>
            </text>
          </g>
        ))}
        {arrivals.map((a) => (
          // Stock on order: a hollow square and "+N" above the bar, and a dashed line through it at the start of
          // its arrival day. Nudged 4px in at day 1 so it never sits on the bar's edge. Shape and text, not colour.
          <g
            key={`${a.day}-${a.quantity}`}
            data-testid="runway-arrival"
            style={{ transform: `translateX(${a.day - 1 === 0 ? "4px" : pct(a.day - 1, horizon)})` }}
          >
            <line x1="0" x2="0" y1="29" y2="57" stroke="var(--ink)" strokeWidth="2" strokeDasharray="4 2" />
            <rect x="-3" y="22" width="8" height="8" fill="var(--paper)" stroke="var(--ink)" strokeWidth="1.5" />
            <text x="8" y="27" dominantBaseline="middle" fontSize="12.5" fill="var(--ink)">
              +{fmtInt(a.quantity)}
            </text>
          </g>
        ))}
        <g className="motion-explain" style={{ transform: `translateX(${pct(delivery, horizon)})` }}>
          <line x1="0" x2="0" y1="22" y2="56" stroke="var(--ink)" strokeWidth="2" />
          <path d="M-5 16h10l-5 6z" fill="var(--ink)" />
        </g>
        <text
          x={pct(delivery, horizon)}
          y="10"
          textAnchor={delivery / horizon > 0.6 ? "end" : "start"}
          dx={delivery / horizon > 0.6 ? 6 : -6}
          fontSize="12.5"
          fill="var(--ink)"
          fontWeight="500"
        >
          Order placed now arrives {fmtDay(addDays(origin, leadTime + 1))}
        </text>
      </svg>
      {arrivals.length > 0 && (
        <figcaption className="mt-1 flex flex-wrap gap-x-4 text-xs text-ink-2">
          {arrivals.map((a) => (
            <span key={`${a.day}-${a.quantity}`} className="inline-flex items-center gap-1.5">
              <svg width="10" height="14" aria-hidden="true">
                <rect x="1" y="1" width="8" height="8" fill="var(--paper)" stroke="var(--ink)" strokeWidth="1.5" />
                <line x1="5" x2="5" y1="9" y2="14" stroke="var(--ink)" strokeWidth="2" strokeDasharray="4 2" />
              </svg>
              {plural(a.quantity, "unit")} on order (simulated) {a.quantity === 1 ? "arrives" : "arrive"} at the start of {fmtDay(addDays(origin, a.day))}
            </span>
          ))}
        </figcaption>
      )}
    </figure>
  );
}

export function RunwayLegend({ className = "" }: { className?: string }) {
  return (
    <ul className={`flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2 ${className}`} aria-label="How to read the runway">
      <li className="inline-flex items-center gap-1.5">
        <svg width="18" height="10" aria-hidden="true">
          <rect width="18" height="10" fill="var(--ink-2)" />
        </svg>
        Covered even if demand is high (95% bound)
      </li>
      <li className="inline-flex items-center gap-1.5">
        <svg width="18" height="10" aria-hidden="true">
          <rect width="18" height="10" fill="url(#rw-hatch-neutral)" />
        </svg>
        Covered at forecast demand only
      </li>
      <li className="inline-flex items-center gap-1.5">
        <svg width="10" height="14" aria-hidden="true">
          <line x1="5" x2="5" y1="3" y2="14" stroke="var(--ink)" strokeWidth="2" />
          <path d="M1 0h8l-4 4z" fill="var(--ink)" />
        </svg>
        An order placed now arrives
      </li>
    </ul>
  );
}
