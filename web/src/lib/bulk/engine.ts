// Forecasts and safety margins for uploaded sales. Mirrors the pipeline:
// weekday-mean-4 (src/stocksense/models/baseline.py), the error scale and the
// cumulative error quantiles (src/stocksense/inventory/uncertainty.py).
// Checked against bulk_cases.json, which Python writes (make bulk-config).
// Orders and statuses then use lib/reorder.ts, as on the rest of the site.
// No store closures are assumed for uploaded data.

import { recommend, type Arrival, type RecommendResult } from "../reorder";
import type { Status } from "../types";
import { isoDate, type Sales, type StockRow } from "./csv";

export interface BulkSettings {
  horizon_days: number;
  season_length_days: number;
  weeks: number;
  max_lookback_weeks: number;
  scale_days: number;
  scale_lag_days: number;
  min_scale: number;
  quantile_probs: number[];
  min_history_days: number;
  min_train_days: number;
  origin_step_days: number;
  max_origins: number;
  recent_days: number;
  min_error_samples: number;
  max_file_mb: number;
  max_products: number;
  page_size: number;
}

/** A product's sales on consecutive days from `start`; NaN = no data that day. */
export interface History {
  start: number;
  values: Float64Array;
}

export function history(days: Map<number, number>): History | null {
  let first = Infinity;
  let last = -Infinity;
  for (const d of days.keys()) {
    if (d < first) first = d;
    if (d > last) last = d;
  }
  if (!Number.isFinite(first)) return null;
  const values = new Float64Array(last - first + 1).fill(NaN);
  for (const [d, v] of days) values[d - first] = v;
  return { start: first, values };
}

function at(h: History, day: number): number {
  const i = day - h.start;
  return i >= 0 && i < h.values.length ? h.values[i] : NaN;
}

/** Forecast for origin + 1 .. origin + horizon: mean of the last `weeks` known values on the same weekday. */
export function weekdayMean(h: History, origin: number, s: BulkSettings): number[] {
  const season = s.season_length_days;
  const slots: number[] = [];
  for (let k = 0; k < season; k++) {
    let total = 0;
    let n = 0;
    let day = origin - (season - 1) + k;
    for (let w = 0; w < s.max_lookback_weeks && n < s.weeks && day >= h.start; w++, day -= season) {
      const v = at(h, day);
      if (Number.isFinite(v)) {
        total += v;
        n += 1;
      }
    }
    slots.push(n ? total / n : 0);
  }
  return Array.from({ length: s.horizon_days }, (_, i) => slots[i % season]);
}

/** Root mean squared day-to-day change over the last scale_days days, floored at min_scale. */
export function errorScale(h: History, origin: number, s: BulkSettings): number {
  let sum = 0;
  let n = 0;
  const from = Math.max(origin - s.scale_days + 1, h.start);
  for (let day = from + s.scale_lag_days; day <= origin; day++) {
    const d = at(h, day) - at(h, day - s.scale_lag_days);
    if (Number.isFinite(d)) {
      sum += d * d;
      n += 1;
    }
  }
  return n ? Math.max(Math.sqrt(sum / n), s.min_scale) : s.min_scale;
}

export function cumsum(x: number[]): number[] {
  let t = 0;
  return x.map((v) => (t += v));
}

/** Linear-interpolation quantile of sorted values (numpy's default). */
export function quantile(sorted: ArrayLike<number>, p: number): number {
  const pos = p * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/**
 * Scaled cumulative errors (actual − forecast, over days 1..h) from forecasts
 * made at past dates, pooled over every product. errors[h - 1] holds h days.
 */
export function pastErrors(histories: History[], lastDay: number, s: BulkSettings): number[][] {
  const errors: number[][] = Array.from({ length: s.horizon_days }, () => []);
  for (const h of histories) {
    for (let k = 0; k < s.max_origins; k++) {
      const origin = lastDay - s.horizon_days - k * s.origin_step_days;
      if (origin - h.start + 1 < s.min_train_days) break;
      const fc = weekdayMean(h, origin, s);
      const scale = errorScale(h, origin, s);
      let cum = 0;
      for (let d = 1; d <= s.horizon_days; d++) {
        const actual = at(h, origin + d);
        if (!Number.isFinite(actual)) break; // only complete runs of days 1..h count
        cum += (actual - fc[d - 1]) / scale;
        errors[d - 1].push(cum);
      }
    }
  }
  return errors;
}

/** Quantile table for lib/reorder.ts: table[String(p)][h - 1]. */
export function cumulativeQuantiles(errors: number[][], probs: number[]): Record<string, number[]> {
  const sorted = errors.map((e) => Float64Array.from(e).sort());
  return Object.fromEntries(probs.map((p) => [String(p), sorted.map((e) => quantile(e, p))]));
}

export interface BulkRow {
  id: string;
  onHand: number;
  onOrder: number;
  rec: RecommendResult;
}

export interface Skipped {
  id: string;
  reason: string;
}

export interface Prepared {
  lastDay: number;
  products: { id: string; forecast: number[]; scale: number; stock: StockRow }[];
  skipped: Skipped[];
  quantiles: Record<string, number[]>;
  /** Fewest past errors behind any margin (the longest horizon). */
  errorSamples: number;
  /** Days with no sales data inside products' histories. */
  missingDays: number;
}

/** Everything that does not depend on lead time or service level. */
export function prepare(sales: Sales, stock: Map<string, StockRow>, s: BulkSettings): Prepared {
  let lastDay = -Infinity;
  for (const days of sales.values()) for (const d of days.keys()) if (d > lastDay) lastDay = d;
  const skipped: Skipped[] = [];
  const usable: { id: string; h: History }[] = [];
  let missingDays = 0;
  for (const [id, days] of sales) {
    const h = history(days);
    if (!h || lastDay - h.start + 1 < s.min_history_days) {
      skipped.push({ id, reason: `Less than ${s.min_history_days} days of history` });
    } else if (h.start + h.values.length - 1 <= lastDay - s.recent_days) {
      skipped.push({ id, reason: `No sales data in the last ${s.recent_days} days` });
    } else {
      usable.push({ id, h });
      missingDays += lastDay - h.start + 1 - days.size;
    }
  }
  if (!usable.length) {
    throw new Error(`No product has enough data. Each needs at least ${s.min_history_days} days of daily sales, up to recent dates.`);
  }
  const errors = pastErrors(usable.map((u) => u.h), lastDay, s);
  if (errors.some((e) => e.length === 0)) {
    throw new Error("The sales have too many missing days to measure forecast errors. Fill in days with no sales as 0.");
  }
  const products: Prepared["products"] = [];
  for (const { id, h } of usable) {
    const row = stock.get(id);
    if (!row) skipped.push({ id, reason: "Not in the stock file" });
    else if (row.arrives !== null && row.arrives <= lastDay) {
      skipped.push({ id, reason: `Arrival date is not after the last sales date (${isoDate(lastDay)})` });
    } else products.push({ id, forecast: weekdayMean(h, lastDay, s), scale: errorScale(h, lastDay, s), stock: row });
  }
  for (const id of stock.keys()) if (!sales.has(id)) skipped.push({ id, reason: "Not in the sales file" });
  if (!products.length) throw new Error("No product is in both files with enough sales. Check that product_id matches.");
  return {
    lastDay,
    products,
    skipped,
    quantiles: cumulativeQuantiles(errors, s.quantile_probs),
    errorSamples: errors[errors.length - 1].length,
    missingDays,
  };
}

export interface Policy {
  leadTime: number;
  serviceLevel: number;
  reviewPeriod: number;
  maxDays: number;
  tolerance: number;
  boundLevel: number;
}

const ORDER: Status[] = ["critical", "at_risk", "order", "healthy"];

/** Orders and statuses, most urgent first (same priority as the Overview). */
export function recommendAll(p: Prepared, policy: Policy): BulkRow[] {
  const origin = isoDate(p.lastDay);
  const rows = p.products.map((x) => {
    const arrivals: Arrival[] = x.stock.arrives === null ? [] : [{ day: x.stock.arrives - p.lastDay, quantity: x.stock.onOrder }];
    const rec = recommend({
      cumulativeForecast: cumsum(x.forecast),
      cumQuantiles: p.quantiles,
      serviceLevel: policy.serviceLevel,
      scale: x.scale,
      onHand: x.stock.onHand,
      arrivals,
      leadTime: policy.leadTime,
      reviewPeriod: policy.reviewPeriod,
      maxDays: policy.maxDays,
      tolerance: policy.tolerance,
      boundLevel: policy.boundLevel,
      origin,
    });
    return { id: x.id, onHand: x.stock.onHand, onOrder: x.stock.onOrder, rec };
  });
  return rows.sort(
    (a, b) =>
      ORDER.indexOf(a.rec.status) - ORDER.indexOf(b.rec.status) ||
      a.rec.days_of_stock - b.rec.days_of_stock ||
      b.rec.order_quantity - a.rec.order_quantity ||
      a.id.localeCompare(b.id),
  );
}
