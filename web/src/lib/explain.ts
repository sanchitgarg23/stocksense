// Plain-English reasons for a recommendation. Every number is taken from the
// recommendation computed by lib/reorder.ts.
import { fmtDay, fmtInt, fmtNum, fmtPct, plural } from "./format";
import { addDays, type Arrival, type RecommendResult } from "./reorder";

export interface ExplainContext {
  origin: string;
  leadTime: number;
  reviewDays: number;
  serviceLevel: number;
  boundLevel: number;
  scale: number;
  onHand: number;
  arrivals: Arrival[];
  horizon: number;
}

export interface Explanation {
  headline: string;
  timing: string;
  target: string;
  stock: string;
  runway: string;
  safety: number;
  gap: number;
}

export function explain(rec: RecommendResult, c: ExplainContext): Explanation {
  const P = rec.protection_days;
  const day1 = addDays(c.origin, 1);
  const arrival = addDays(c.origin, c.leadTime + 1);
  const coverEnd = addDays(c.origin, P);
  const safety = c.scale * rec.cum_quantile;
  const gap = rec.order_up_to - rec.on_order - c.onHand;
  const qty = rec.order_quantity;

  const headline = qty > 0 ? `Order ${plural(qty, "unit")} now` : "No order needed";

  const timing =
    `An order placed at the start of ${fmtDay(day1)} arrives on ${fmtDay(arrival)} (a ${plural(c.leadTime, "day")} lead time). ` +
    `Orders are placed every ${plural(c.reviewDays, "day")}, so the next one arrives ${plural(c.reviewDays, "day")} later and ` +
    `this stock must last ${plural(P, "day")}, to the end of ${fmtDay(coverEnd)}.`;

  const margin =
    safety >= 0
      ? `plus a safety margin of ${fmtNum(safety, 1)}`
      : `minus ${fmtNum(-safety, 1)} (at this service level past errors lean towards over-forecasting)`;
  const clipped = rec.cum_forecast + safety < 0 ? " The target cannot go below zero, so it is 0." : "";
  const target =
    `Forecast demand over those ${plural(P, "day")} is ${fmtNum(rec.cum_forecast, 1)} units. ` +
    `${margin[0].toUpperCase()}${margin.slice(1)} units, sized from past forecast errors so stock is enough in ` +
    `${fmtPct(c.serviceLevel, 0)} of cases, gives a target of ${fmtNum(rec.order_up_to, 1)} units.${clipped}`;

  const have = `${fmtInt(c.onHand)} on hand and ${fmtInt(rec.on_order)} on order (simulated)`;
  const stock =
    qty > 0
      ? `With ${have}, the shortfall is ${fmtNum(rec.order_up_to, 1)} − ${fmtInt(c.onHand)} − ${fmtInt(rec.on_order)} = ` +
        `${fmtNum(gap, 1)}, rounded up to ${plural(qty, "whole unit")}.`
      : `${have[0].toUpperCase()}${have.slice(1)} already reach the target, so nothing needs ordering.`;

  const out = rec.stockout_date;
  const boundOut = rec.days_of_stock_bound < c.horizon ? addDays(c.origin, rec.days_of_stock_bound + 1) : null;
  const lasts = out ? `until ${fmtDay(addDays(out, -1))}` : `beyond the ${c.horizon}-day forecast`;
  let runway: string;
  if (rec.status === "critical") {
    runway =
      `At forecast demand, stock runs out on ${fmtDay(out ?? arrival)}, before this order can arrive on ` +
      `${fmtDay(arrival)}. Expect lost sales until then.`;
  } else if (rec.status === "at_risk") {
    runway =
      `At forecast demand, stock lasts ${lasts}, past the delivery on ${fmtDay(arrival)}. If demand is high ` +
      `(the ${fmtPct(c.boundLevel, 0)} bound), it could run out on ${fmtDay(boundOut ?? arrival)}, before the delivery.`;
  } else {
    runway =
      `Stock lasts past the delivery on ${fmtDay(arrival)} even if demand is high ` +
      `(the ${fmtPct(c.boundLevel, 0)} bound); at forecast demand it lasts ${lasts}.`;
  }
  return { headline, timing, target, stock, runway, safety, gap };
}
