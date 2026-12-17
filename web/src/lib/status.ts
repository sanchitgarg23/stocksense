// Status and recommendation for a product at a chosen lead time and service
// level, recomputed in the browser with the same formulas as Python
// (lib/reorder.ts, checked against the shared cases).
import { arrivalDays, recommend, type Arrival, type RecommendResult } from "./reorder";
import type { Category, Metadata, OverviewRow, Status } from "./types";

export const STATUS_ORDER: Status[] = ["critical", "at_risk", "order", "healthy"];

export const STATUS_LABEL: Record<Status, string> = {
  critical: "Critical",
  at_risk: "At risk",
  order: "Order",
  healthy: "Healthy",
};

/** Short plain-English meaning, shown next to each status. */
export const STATUS_MEANING: Record<Status, string> = {
  critical: "Runs out before an order placed now can arrive",
  at_risk: "Could run out before delivery if demand is high",
  order: "Covered until delivery; top up to the target level",
  healthy: "Enough stock; no order needed",
};

export interface PolicyInputs {
  leadTime: number;
  serviceLevel: number;
}

export interface StockInputs {
  onHand: number;
  arrivals: Arrival[];
}

export function evaluate(
  meta: Metadata,
  cat: Category,
  cumulative: number[],
  scale: number,
  stock: StockInputs,
  policy: PolicyInputs,
): RecommendResult {
  return recommend({
    cumulativeForecast: cumulative,
    cumQuantiles: meta.uncertainty.cumulative_quantiles[cat],
    serviceLevel: policy.serviceLevel,
    scale,
    onHand: stock.onHand,
    arrivals: stock.arrivals,
    leadTime: policy.leadTime,
    reviewPeriod: meta.policy.review_period_days,
    maxDays: meta.policy.max_protection_days,
    tolerance: meta.policy.rounding_tolerance,
    boundLevel: meta.policy.status_bound_level,
    origin: meta.forecast.origin,
  });
}

export function evaluateRow(meta: Metadata, row: OverviewRow, policy: PolicyInputs): RecommendResult {
  return evaluate(meta, row.cat_id, row.cumulative, row.scale,
    { onHand: row.on_hand, arrivals: arrivalDays(meta.forecast.origin, row.on_order_arrivals) }, policy);
}

export interface RankedRow {
  row: OverviewRow;
  rec: RecommendResult;
}

/** Priority: status, then least spare runway beyond delivery, then largest order. */
export function byPriority(leadTime: number) {
  return (a: RankedRow, b: RankedRow): number =>
    STATUS_ORDER.indexOf(a.rec.status) - STATUS_ORDER.indexOf(b.rec.status) ||
    (a.rec.days_of_stock - leadTime) - (b.rec.days_of_stock - leadTime) ||
    b.rec.order_quantity - a.rec.order_quantity ||
    a.row.series_id.localeCompare(b.row.series_id);
}

export function countByStatus(rows: RankedRow[]): Record<Status, number> {
  const c: Record<Status, number> = { critical: 0, at_risk: 0, order: 0, healthy: 0 };
  for (const r of rows) c[r.rec.status] += 1;
  return c;
}
