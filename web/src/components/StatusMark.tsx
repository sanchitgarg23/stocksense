import { STATUS_LABEL } from "@/lib/status";
import type { Status } from "@/lib/types";

/** Status colour, for marks only; status text always uses the ink colour. */
export const STATUS_COLOR: Record<Status, string> = {
  critical: "var(--critical)",
  at_risk: "var(--at-risk)",
  order: "var(--ink)",
  healthy: "var(--ink-2)",
};

/** A distinct shape per status, so it reads without colour. */
export function StatusGlyph({ status, size = 12 }: { status: Status; size?: number }) {
  const c = STATUS_COLOR[status];
  return (
    <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden="true" className="shrink-0">
      {status === "critical" && <path d="M6 0.5 11.5 6 6 11.5 0.5 6z" fill={c} />}
      {status === "at_risk" && <path d="M6 1 11.3 10.8H0.7z" fill={c} />}
      {status === "order" && (
        <>
          <circle cx="6" cy="6" r="5" fill="none" stroke={c} strokeWidth="1.5" />
          <path d="M6 3.2v5.6M3.2 6h5.6" stroke={c} strokeWidth="1.5" />
        </>
      )}
      {status === "healthy" && (
        <>
          <circle cx="6" cy="6" r="5" fill="none" stroke={c} strokeWidth="1.5" />
          <path d="M3.6 6.2 5.3 7.9 8.5 4.4" fill="none" stroke={c} strokeWidth="1.5" />
        </>
      )}
    </svg>
  );
}

export function StatusMark({ status, className = "" }: { status: Status; className?: string }) {
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap ${className}`} data-status={status}>
      <StatusGlyph status={status} />
      <span className={status === "critical" || status === "at_risk" ? "font-semibold" : ""}>
        {STATUS_LABEL[status]}
      </span>
    </span>
  );
}
