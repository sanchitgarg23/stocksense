import { Table } from "@/components/DataTable";
import { Timeline } from "@/components/Timeline";
import { getInventory, getMetadata, getModelComparison, getOverview } from "@/lib/data";
import { fmtDateShort, fmtNum, fmtPct } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import { daysBetween } from "@/lib/reorder";
import { STATUS_LABEL, STATUS_ORDER } from "@/lib/status";

export const metadata = { title: "Method" };

const SECTION = "mt-12 border-t border-rule pt-6";
const H2 = "text-lg font-semibold";
const P = "mt-2 max-w-[48rem] text-base text-ink-2";

interface ShiftRow {
  period: string;
  model: string;
  fire_rate: number;
  flagged: number;
  pairs: number;
  ratio_of_means: number;
  ratio_ci_low: number;
  ratio_ci_high: number;
}

export default function MethodPage() {
  const meta = getMetadata();
  const ov = getOverview();
  const inv = getInventory();
  const mc = getModelComparison();
  const pol = meta.policy;
  const w = meta.backtest.windows;
  const tune = w.filter((x) => x.role === "tuning");
  const rep = w.filter((x) => x.role === "reporting");
  const stores = [...new Set(ov.series.map((r) => r.store_id))].sort();
  const cats = [...new Set(ov.series.map((r) => r.cat_id))].sort();
  const perGroup = [...new Set(ov.series.map((r) => `${r.store_id}|${r.cat_id}`))].map(
    (g) => ov.series.filter((r) => `${r.store_id}|${r.cat_id}` === g).length,
  );
  const perGroupText = Math.min(...perGroup) === Math.max(...perGroup) ? String(perGroup[0]) : `${Math.min(...perGroup)}–${Math.max(...perGroup)}`;
  const simDays = daysBetween(meta.backtest.simulation.start, meta.backtest.simulation.end) + 1;
  const shift = mc.shift_warning as unknown as ShiftRow[];
  const sel = mc.selected_model;
  const sT = shift.find((r) => r.model === sel && r.period.startsWith("tuning"));
  const sR = shift.find((r) => r.model === sel && r.period.startsWith("reporting"));

  return (
    <div>
      <h1 className="text-xl font-semibold tracking-tight">Method</h1>
      <p className={P}>
        StockSense is a historical demo. It forecasts 28 days of daily unit sales for {ov.series.length} real products and turns
        the forecasts into weekly reorder recommendations. The data end on {fmtDateShort(meta.last_sales_date)}; nothing here is
        live, and all stock, orders and costs are simulated.
      </p>

      <section aria-labelledby="data-h" className={SECTION}>
        <h2 id="data-h" className={H2}>Data</h2>
        <p className={P}>
          {meta.dataset.name}, from the {meta.dataset.source} (
          <a href={meta.dataset.url} className="link">doi:{meta.dataset.doi}</a>). The {ov.series.length} products are the {perGroupText}{" "}
          best-selling items (by units) in each of {cats.length} categories ({cats.join(", ")}) at each of {stores.length} stores (
          {stores.join(", ")}), ranked only on sales before the first backtest window. Products are shown by their M5 IDs because M5 publishes no names.
        </p>
        <ul className="mt-3 max-w-[48rem] list-disc space-y-1 pl-5 text-base text-ink-2">
          {meta.caveats.map((c) => <li key={c}>{c}</li>)}
        </ul>
      </section>

      <section aria-labelledby="bt-h" className={SECTION}>
        <h2 id="bt-h" className={H2}>Backtest timeline</h2>
        <p className={P}>
          Six back-to-back 28-day windows end on the last sales date. Each model is refitted at the start of a window on sales up
          to the day before and forecasts the window. Windows {tune[0].number}–{tune[tune.length - 1].number} (
          {fmtDateShort(tune[0].start)} to {fmtDateShort(tune[tune.length - 1].end)}) were used for every choice. Windows{" "}
          {rep[0].number}–{rep[rep.length - 1].number} ({fmtDateShort(rep[0].start)} to {fmtDateShort(rep[rep.length - 1].end)})
          were scored once, at the end. For intervals and the simulation, forecasts were also made every{" "}
          {meta.backtest.rolling_step_days} days inside each window.
        </p>
        <div className="mt-6 max-w-[60rem]">
          <Timeline meta={meta} />
        </div>
      </section>

      <section aria-labelledby="freeze-h" className={SECTION}>
        <h2 id="freeze-h" className={H2}>Two freezes</h2>
        <ol className="mt-3 max-w-[48rem] space-y-3 text-base">
          <li>
            <span className="font-medium">Model choice</span>{" "}
            <span className="text-ink-2">
              (git tag <code className="text-sm">{meta.frozen_tags.selection}</code>). Every model was tuned on windows 1–3. The
              rule: lowest mean RMSSE; models within 1% of the best are tied and the lowest WAPE wins. It chose{" "}
              {modelLabel(sel)}, with {modelLabel(mc.best_baseline)} as the best simple baseline. The file and tag were committed
              before any other model was scored on windows 4–6, and nothing was retuned afterwards.
            </span>
          </li>
          <li>
            <span className="font-medium">Inventory rules</span>{" "}
            <span className="text-ink-2">
              (git tag <code className="text-sm">{meta.frozen_tags.rules}</code>). Forecast ranges, the demand-shift threshold and
              every ordering setting were fixed from windows 1–3 errors (up to {fmtDateShort(meta.backtest.calibration_end)})
              before the simulation ran on windows 4–6. The pipeline refuses to run if the file, tag or settings change.
            </span>
          </li>
        </ol>
        <p className={P}>
          The final windows are not untouched: the baseline&apos;s results on them were shown during development, and Phase 3
          accuracy on them was seen before the inventory rules were frozen.
        </p>
      </section>

      <section aria-labelledby="order-h" className={SECTION}>
        <h2 id="order-h" className={H2}>How an order and a status are set</h2>
        <p className={P}>
          Orders are reviewed every {pol.review_period_days} days. An order placed now arrives after the lead time, before that
          day&apos;s sales, and must last until the next order arrives: lead time + {pol.review_period_days} days. The target
          stock is the forecast for those days plus a safety margin: the product&apos;s error scale times a quantile of past
          cumulative forecast errors at the chosen service level. The order is the target minus stock on hand and on order,
          rounded up, never below zero. Stock on order counts from the day it arrives.
        </p>
        <p className="mt-3 max-w-[48rem] text-sm text-ink-2">
          Statuses are checked in this order. The upper demand bound used for At risk is the {fmtPct(pol.status_bound_level, 0)}{" "}
          cumulative bound.
        </p>
        <dl className="mt-3 max-w-[48rem] divide-y divide-rule border-y border-rule">
          {STATUS_ORDER.map((s) => (
            <div key={s} className="grid gap-1 py-2.5 sm:grid-cols-[7rem_1fr]">
              <dt className="text-sm font-medium">{STATUS_LABEL[s]}</dt>
              <dd className="text-sm text-ink-2">{pol.status_rules[s]}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section aria-labelledby="ass-h" className={SECTION}>
        <h2 id="ass-h" className={H2}>Assumptions</h2>
        <ul className="mt-3 max-w-[48rem] list-disc space-y-1.5 pl-5 text-base text-ink-2">
          <li>Default lead time {pol.default_lead_time_days} days (the site allows {pol.lead_time_range_days[0]}–{pol.lead_time_range_days[1]}); default service level {fmtPct(pol.default_service_level, 0)}.</li>
          <li>Holding stock costs {fmtPct(pol.holding_cost_rate_per_year, 0)} of its price per year; a lost sale costs {fmtPct(pol.lost_sale_cost_rate, 0)} of its price.</li>
          <li>The simulation starts every model with {inv.settings.initial_stock_days} days of recent average sales and replays {simDays} days of actual sales. Demand that cannot be met is lost, not back-ordered.</li>
          <li>Future prices, calendar events and SNAP days are treated as known in advance.</li>
          <li>Every 25 December is a store closure: forecast 0 and left out of training.</li>
          <li>Current stock on the site is where the {modelLabel(sel)} simulation ended on {fmtDateShort(meta.backtest.simulation.end)}.</li>
        </ul>
      </section>

      <section aria-labelledby="lim-h" className={SECTION}>
        <h2 id="lim-h" className={H2}>Limitations</h2>
        <ul className="mt-3 max-w-[48rem] list-disc space-y-1.5 pl-5 text-base text-ink-2">
          <li>Sales are not demand. When a shelf was empty, lost demand is invisible, so forecasts and the simulation both understate it.</li>
          <li>No real stock data exists for these items; stock, orders and costs come from a simulation with one starting point.</li>
          <li>The final windows run from {fmtDateShort(rep[0].start)} to {fmtDateShort(rep[rep.length - 1].end)}: no holiday season was tested.</li>
          <li>Only fast sellers are included. Results say nothing about slow, intermittent products.</li>
          <li>Bootstrap intervals treat products as independent; products in one store share shocks, so the intervals may be too narrow.</li>
          <li>Cumulative error quantiles for long periods rest on few, overlapping forecasts, so their tails are uncertain.</li>
          <li>The service level is not the fill rate: a {fmtPct(pol.default_service_level, 0)} service level produced fill rates near 99%.</li>
        </ul>
      </section>

      <section id="shift" aria-labelledby="shift-h" className={SECTION}>
        <h2 id="shift-h" className={H2}>An experiment that did not work: the demand-shift warning</h2>
        <p className={P}>
          The idea: flag a product when its last 28 days of sales differ sharply from the 91 days before, as a hint that its
          forecast may be off. The threshold was set on windows 1–3 to flag about one product-week in ten, and the flag never
          changed a forecast or an order.
        </p>
        {sT && sR && (
          <p className={P}>
            On windows 1–3, flagged {modelLabel(sel)} forecasts had {fmtNum(sT.ratio_of_means, 2)} times the error of unflagged
            ones (95% interval {fmtNum(sT.ratio_ci_low, 2)}–{fmtNum(sT.ratio_ci_high, 2)}). On windows 4–6 the flag fired on{" "}
            {fmtPct(sR.fire_rate, 1)} of product-weeks and flagged forecasts had {fmtNum(sR.ratio_of_means, 2)} times the error
            (interval {fmtNum(sR.ratio_ci_low, 2)}–{fmtNum(sR.ratio_ci_high, 2)}): no real difference. The warning did not carry
            over to new data, so the site only mentions it on the products it flags, as an experiment.
          </p>
        )}
        <div className="mt-4 max-w-[48rem] overflow-x-auto">
          <Table
            caption="Error of flagged against unflagged forecasts (ratio of means, 95% interval)"
            captionVisible
            columns={["Model", "Fired, windows 1–3", "Ratio, 1–3", "Fired, windows 4–6", "Ratio, 4–6"]}
            rows={[...new Set(shift.map((r) => r.model))].map((m) => {
              const t = shift.find((r) => r.model === m && r.period.startsWith("tuning"))!;
              const r = shift.find((x) => x.model === m && x.period.startsWith("reporting"))!;
              return [
                modelLabel(m),
                fmtPct(t.fire_rate, 1),
                `${fmtNum(t.ratio_of_means, 2)} [${fmtNum(t.ratio_ci_low, 2)}, ${fmtNum(t.ratio_ci_high, 2)}]`,
                fmtPct(r.fire_rate, 1),
                `${fmtNum(r.ratio_of_means, 2)} [${fmtNum(r.ratio_ci_low, 2)}, ${fmtNum(r.ratio_ci_high, 2)}]`,
              ];
            })}
            highlight={(i) => [...new Set(shift.map((r) => r.model))][i] === sel}
          />
        </div>
      </section>
    </div>
  );
}
