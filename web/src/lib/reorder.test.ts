// Run with `bun test web/src` (or `make test-web`). Checks the browser formulas
// against the shared cases and against every exported series file.
import { describe, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { recommend } from "./reorder";
import type { Metadata, SeriesFile } from "./types";

interface Case {
  name: string;
  inputs: Record<string, any>;
  expected: Record<string, any>;
}

const cases: Case[] = JSON.parse(readFileSync(join(import.meta.dir, "reorder_cases.json"), "utf8")).cases;

function run(i: Record<string, any>) {
  return recommend({
    dailyForecast: i.daily_forecast,
    cumulativeForecast: i.cumulative_forecast,
    cumQuantiles: i.cum_quantiles,
    serviceLevel: i.service_level,
    scale: i.scale,
    onHand: i.on_hand,
    onOrder: i.on_order,
    leadTime: i.lead_time_days,
    reviewPeriod: i.review_period_days,
    maxDays: i.max_protection_days,
    tolerance: i.tolerance,
    origin: i.origin,
  });
}

describe("shared reorder cases", () => {
  for (const c of cases) {
    test(c.name, () => {
      if ("error" in c.expected) {
        expect(() => run(c.inputs)).toThrow(c.expected.error);
        return;
      }
      const r = run(c.inputs);
      for (const k of ["protection_days", "order_quantity", "days_of_stock", "stockout_date"]) {
        expect(r[k as keyof typeof r]).toBe(c.expected[k]);
      }
      for (const k of ["cum_forecast", "cum_quantile", "order_up_to"]) {
        expect(Math.abs((r[k as keyof typeof r] as number) - c.expected[k])).toBeLessThan(1e-9);
      }
    });
  }
});

const dataDir = join(import.meta.dir, "../../public/data");
const seriesDir = join(dataDir, "series");

describe("exported series files", () => {
  if (!existsSync(seriesDir)) {
    test.skip("no exported data yet (run make export)", () => {});
    return;
  }
  const meta: Metadata = JSON.parse(readFileSync(join(dataDir, "metadata.json"), "utf8"));
  const files = readdirSync(seriesDir).filter((f) => f.endsWith(".json"));
  test("one file per series", () => expect(files.length).toBeGreaterThan(0));
  test("the browser reproduces every stored recommendation", () => {
    for (const f of files) {
      const s: SeriesFile = JSON.parse(readFileSync(join(seriesDir, f), "utf8"));
      const r = recommend({
        dailyForecast: s.forecast.daily,
        cumulativeForecast: s.forecast.cumulative,
        cumQuantiles: meta.uncertainty.cumulative_quantiles[s.cat_id],
        serviceLevel: s.recommendation.service_level,
        scale: s.scale,
        onHand: s.stock.on_hand,
        onOrder: s.stock.on_order.reduce((a, o) => a + o.quantity, 0),
        leadTime: s.recommendation.lead_time_days,
        reviewPeriod: meta.policy.review_period_days,
        maxDays: meta.policy.max_protection_days,
        tolerance: meta.policy.rounding_tolerance,
        origin: s.forecast.origin,
      });
      expect(r.order_quantity).toBe(s.recommendation.order_quantity);
      expect(r.days_of_stock).toBe(s.recommendation.days_of_stock);
      expect(r.stockout_date).toBe(s.recommendation.stockout_date);
      expect(r.protection_days).toBe(s.recommendation.protection_days);
      expect(Math.abs(r.order_up_to - s.recommendation.order_up_to)).toBeLessThan(1e-6);
    }
  });
  test("every lead time in the allowed range works for every series", () => {
    const [lo, hi] = meta.policy.lead_time_range_days;
    for (const f of files) {
      const s: SeriesFile = JSON.parse(readFileSync(join(seriesDir, f), "utf8"));
      for (let lt = lo; lt <= hi; lt++) {
        for (const sl of meta.policy.service_levels) {
          const r = recommend({
            dailyForecast: s.forecast.daily, cumulativeForecast: s.forecast.cumulative,
            cumQuantiles: meta.uncertainty.cumulative_quantiles[s.cat_id], serviceLevel: sl, scale: s.scale,
            onHand: s.stock.on_hand, onOrder: 0, leadTime: lt, reviewPeriod: meta.policy.review_period_days,
            maxDays: meta.policy.max_protection_days, tolerance: meta.policy.rounding_tolerance, origin: s.forecast.origin,
          });
          expect(Number.isInteger(r.order_quantity) && r.order_quantity >= 0).toBe(true);
        }
      }
    }
  });
});
