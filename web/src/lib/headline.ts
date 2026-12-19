// The two-test headline shown on the Overview and the Results page. Every
// number comes from inventory.json (backtest replay) and live_check.json
// (published forecast against actual sales); nothing is typed in.
import type { Inventory, LiveCheck, Metadata, ModelName } from "./types";

export interface Headline {
  selected: ModelName;
  baseline: ModelName;
  backtest: {
    start: string;
    end: string;
    stockChange: number; // selected average stock / baseline - 1
    fillSelected: number | null;
    fillBaseline: number | null;
  };
  live: {
    start: string;
    end: string;
    rmsseSelected: number | null;
    rmsseBaseline: number | null;
    ranOutSelected: number;
    ranOutBaseline: number;
    nProducts: number;
    days: number;
  };
}

export function buildHeadline(meta: Metadata, inv: Inventory, lc: LiveCheck): Headline {
  const sel = meta.forecast.model;
  const base = meta.forecast.best_baseline;
  const sl = inv.settings.service_level;
  const lt = inv.settings.lead_time_days;
  const at = (m: ModelName) => inv.tradeoff.find((r) => r.model === m && r.service_level === sl && r.lead_time_days === lt)!;
  const live = (m: ModelName) => lc.primary.overall.find((r) => r.model === m)!;
  const so = (m: ModelName) => lc.stockouts.overall.find((r) => r.model === m)!;
  return {
    selected: sel,
    baseline: base,
    backtest: {
      start: inv.start_date,
      end: inv.end_date,
      stockChange: (at(sel).avg_stock_units ?? 0) / (at(base).avg_stock_units ?? 1) - 1,
      fillSelected: at(sel).fill_rate,
      fillBaseline: at(base).fill_rate,
    },
    live: {
      start: lc.period.start,
      end: lc.period.end,
      rmsseSelected: live(sel).rmsse,
      rmsseBaseline: live(base).rmsse,
      ranOutSelected: so(sel).products_ran_out,
      ranOutBaseline: so(base).products_ran_out,
      nProducts: so(sel).n_products,
      days: so(sel).days,
    },
  };
}
