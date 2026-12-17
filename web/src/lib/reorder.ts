// Reorder formulas for the browser. They mirror src/stocksense/inventory/policy.py
// line for line; both are checked against reorder_cases.json (inputs and
// hand-computed expected outputs) and against every exported series file.
//
//   P     = lead time + review period            (at most max_protection_days)
//   F_P   = cumulative[P - 1]                    (summed forecast over P days)
//   Q_P   = cumulative scaled-error quantile at the service level, P days
//   S     = max(0, F_P + scale * Q_P)            order-up-to level
//   x     = S - on hand - on order
//   order = 0 if x <= tolerance, else ceil(x - tolerance)
//
// Days of stock: whole days, from tomorrow, whose summed forecast the stock on
// hand covers (stock on order not counted). Stockout date: origin + days + 1,
// or null when the stock covers the whole horizon.
// Every stock and order value on the site is simulated.

import type { CumulativeQuantileTable, Recommendation } from "./types";

export function protectionDays(leadTime: number, reviewPeriod: number, maxDays: number): number {
  if (!Number.isInteger(leadTime) || leadTime < 0 || !Number.isInteger(reviewPeriod) || reviewPeriod <= 0) {
    throw new Error("lead_time must be >= 0 and review_period > 0");
  }
  const p = leadTime + reviewPeriod;
  if (p > maxDays) throw new Error(`Protection period ${p} days exceeds the ${maxDays}-day limit`);
  return p;
}

export function orderUpTo(cumForecastP: number, scale: number, quantile: number): number {
  return Math.max(0, cumForecastP + scale * quantile);
}

export function orderQuantity(orderUpToLevel: number, onHand: number, onOrder: number, tolerance: number): number {
  const x = orderUpToLevel - onHand - onOrder;
  return x <= tolerance ? 0 : Math.ceil(x - tolerance);
}

export function daysOfStock(onHand: number, dailyForecast: number[], tolerance: number): number {
  let covered = 0;
  let total = 0;
  for (const f of dailyForecast) {
    total += f;
    if (total > onHand + tolerance) break;
    covered += 1;
  }
  return covered;
}

/** Add days to an ISO date in UTC (no time-zone drift). */
export function addDays(isoDate: string, days: number): string {
  const d = new Date(`${isoDate}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

export function stockoutDate(origin: string, daysLeft: number, horizon: number): string | null {
  return daysLeft >= horizon ? null : addDays(origin, daysLeft + 1);
}

export function cumulativeQuantile(table: CumulativeQuantileTable, serviceLevel: number, days: number): number {
  const key = String(serviceLevel);
  const values = table[key];
  if (values === undefined) throw new Error(`No cumulative quantile for service level ${key}`);
  if (days < 1 || days > values.length) throw new Error(`No cumulative quantile for ${days} days`);
  return values[days - 1];
}

export interface RecommendInputs {
  dailyForecast: number[];
  cumulativeForecast: number[];
  cumQuantiles: CumulativeQuantileTable;
  serviceLevel: number;
  scale: number;
  onHand: number;
  onOrder: number;
  leadTime: number;
  reviewPeriod: number;
  maxDays: number;
  tolerance: number;
  origin: string;
}

export function recommend(i: RecommendInputs): Recommendation {
  const p = protectionDays(i.leadTime, i.reviewPeriod, i.maxDays);
  if (i.cumulativeForecast.length < p) throw new Error(`Need ${p} forecast days, got ${i.cumulativeForecast.length}`);
  const fP = i.cumulativeForecast[p - 1];
  const q = cumulativeQuantile(i.cumQuantiles, i.serviceLevel, p);
  const s = orderUpTo(fP, i.scale, q);
  const days = daysOfStock(i.onHand, i.dailyForecast, i.tolerance);
  return {
    protection_days: p,
    cum_forecast: fP,
    cum_quantile: q,
    order_up_to: s,
    order_quantity: orderQuantity(s, i.onHand, i.onOrder, i.tolerance),
    days_of_stock: days,
    stockout_date: stockoutDate(i.origin, days, i.dailyForecast.length),
  };
}
