// Reorder and status formulas for the browser. They mirror
// src/stocksense/inventory/policy.py line for line; both are checked against
// reorder_cases.json (inputs and hand-computed expected outputs) and against
// every exported series file.
//
//   P     = lead time + review period            (at most max_protection_days)
//   F_P   = cumulative[P - 1]                    (summed forecast over P days)
//   Q_P   = cumulative scaled-error quantile at the service level, P days
//   S     = max(0, F_P + scale * Q_P)            order-up-to level
//   x     = S - on hand - on order
//   order = 0 if x <= tolerance, else ceil(x - tolerance)
//
// Timing (as in the simulation): day 1 is the first forecast day. An order
// placed now arrives at the start of day lead time + 1, before that day's
// sales; stock on order counts from the start of its own arrival day.
//
// Runway (days of stock): consecutive days from day 1 whose cumulative
// forecast is covered by on hand + stock on order arrived so far.
// Status: critical (runway < lead time), at_risk (runway under the
// cumulative demand bound at bound_level < lead time), order (order > 0),
// healthy. Every stock and order value on the site is simulated.

import type { CumulativeQuantileTable, Recommendation, Status } from "./types";

/** Stock on order: quantity arriving at the start of `day` (day 1 = first forecast day). */
export interface Arrival {
  day: number;
  quantity: number;
}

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

/** Stock available on `day`: on hand plus every arrival up to and including that day. */
export function availableOn(day: number, onHand: number, arrivals: Arrival[]): number {
  let a = onHand;
  for (const o of arrivals) if (o.day <= day) a += o.quantity;
  return a;
}

export function daysOfStock(onHand: number, cumulative: number[], tolerance: number, arrivals: Arrival[] = []): number {
  let covered = 0;
  for (let day = 1; day <= cumulative.length; day++) {
    if (cumulative[day - 1] > availableOn(day, onHand, arrivals) + tolerance) break;
    covered += 1;
  }
  return covered;
}

export function demandBound(cumulative: number[], scale: number, quantiles: number[]): number[] {
  return cumulative.map((c, i) => Math.max(0, c + scale * quantiles[i]));
}

export function arrivalDay(leadTime: number): number {
  return leadTime + 1;
}

/** Days from the ISO origin to the ISO date (UTC). */
export function daysBetween(origin: string, date: string): number {
  return Math.round((Date.parse(`${date}T00:00:00Z`) - Date.parse(`${origin}T00:00:00Z`)) / 86_400_000);
}

export function arrivalDays(origin: string, onOrder: { quantity: number; arrives: string }[]): Arrival[] {
  return onOrder.map((o) => {
    const day = daysBetween(origin, o.arrives);
    if (day < 1) throw new Error(`Stock on order arriving ${o.arrives} is not after the data date ${origin}`);
    return { day, quantity: o.quantity };
  });
}

export function stockStatus(daysForecast: number, daysBound: number, leadTime: number, orderQty: number): Status {
  if (daysForecast < leadTime) return "critical";
  if (daysBound < leadTime) return "at_risk";
  return orderQty > 0 ? "order" : "healthy";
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
  cumulativeForecast: number[];
  cumQuantiles: CumulativeQuantileTable;
  serviceLevel: number;
  scale: number;
  onHand: number;
  arrivals: Arrival[];
  leadTime: number;
  reviewPeriod: number;
  maxDays: number;
  tolerance: number;
  boundLevel: number;
  origin: string;
}

export interface RecommendResult extends Recommendation {
  on_order: number;
  days_of_stock_bound: number;
  arrival_day: number;
  status: Status;
  /** Cumulative demand bound at boundLevel for days 1..n (for charts). */
  bound: number[];
}

export function recommend(i: RecommendInputs): RecommendResult {
  const p = protectionDays(i.leadTime, i.reviewPeriod, i.maxDays);
  const n = i.cumulativeForecast.length;
  if (n < p) throw new Error(`Need ${p} forecast days, got ${n}`);
  const fP = i.cumulativeForecast[p - 1];
  const q = cumulativeQuantile(i.cumQuantiles, i.serviceLevel, p);
  const s = orderUpTo(fP, i.scale, q);
  const onOrder = i.arrivals.reduce((a, o) => a + o.quantity, 0);
  const qs: number[] = [];
  for (let d = 1; d <= n; d++) qs.push(cumulativeQuantile(i.cumQuantiles, i.boundLevel, d));
  const bound = demandBound(i.cumulativeForecast, i.scale, qs);
  const days = daysOfStock(i.onHand, i.cumulativeForecast, i.tolerance, i.arrivals);
  const daysB = daysOfStock(i.onHand, bound, i.tolerance, i.arrivals);
  const qty = orderQuantity(s, i.onHand, onOrder, i.tolerance);
  return {
    protection_days: p,
    cum_forecast: fP,
    cum_quantile: q,
    order_up_to: s,
    on_order: onOrder,
    order_quantity: qty,
    days_of_stock: days,
    days_of_stock_bound: daysB,
    arrival_day: arrivalDay(i.leadTime),
    status: stockStatus(days, daysB, i.leadTime, qty),
    stockout_date: stockoutDate(i.origin, days, n),
    bound,
  };
}
