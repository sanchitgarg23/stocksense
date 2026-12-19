"use client";

import Link from "next/link";
import { useMemo } from "react";
import { Field, Select } from "@/components/Controls";
import { ForecastChart } from "@/components/ForecastChart";
import { Recommendation } from "@/components/Recommendation";
import { fmtDateShort, fmtNum, fmtPct, fmtSignedPct, plural } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import { arrivalDays } from "@/lib/reorder";
import { evaluate } from "@/lib/status";
import type { Metadata, ModelName, SeriesFile } from "@/lib/types";
import { useUrlState } from "@/lib/useUrlState";

function Accuracy({ series, meta }: { series: SeriesFile; meta: Metadata }) {
  const sel = meta.forecast.model;
  const base = meta.forecast.best_baseline;
  const a = series.backtest_w4_6[sel];
  const b = series.backtest_w4_6[base];
  const rep = meta.backtest.windows.filter((w) => w.role === "reporting");
  const start = rep[0]?.start;
  const end = rep[rep.length - 1]?.end;
  if (!a || a.wape === null) {
    return <p className="text-sm text-ink-2">No backtest result is available for this product.</p>;
  }
  const better = b && b.wape !== null ? a.wape < b.wape : null;
  // When the two primary metrics disagree, say so instead of reporting only one.
  const rmsseBetter = b && a.rmsse !== null && b.rmsse !== null && a.rmsse !== b.rmsse ? a.rmsse < b.rmsse : null;
  const disagree = better !== null && rmsseBetter !== null && better !== rmsseBetter && a.wape !== b?.wape;
  return (
    <div>
      <p className="max-w-[46rem] text-base">
        In the final test period ({start && fmtDateShort(start)} to {end && fmtDateShort(end)}), {modelLabel(sel)}&apos;s daily
        forecasts for this product were off by {fmtPct(a.wape, 0)} of units sold (WAPE)
        {b && b.wape !== null && (
          <>
            , {better ? "better than" : a.wape === b.wape ? "the same as" : "worse than"} {modelLabel(base)} ({fmtPct(b.wape, 0)})
          </>
        )}
        {disagree && b && (
          <>
            , but {rmsseBetter ? "better" : "worse"} on RMSSE ({fmtNum(a.rmsse, 2)} against {fmtNum(b.rmsse, 2)})
          </>
        )}
        . Over the period it forecast {a.bias !== null && a.bias >= 0 ? "too much" : "too little"} overall by{" "}
        {a.bias !== null ? fmtPct(Math.abs(a.bias), 1) : "–"}.
      </p>
      <table className="mt-3 w-full max-w-[34rem] border-collapse text-sm" data-testid="accuracy-table">
        <caption className="sr-only">Accuracy for this product on windows 4 to 6</caption>
        <thead>
          <tr className="border-b border-rule-strong text-xs text-ink-2">
            <th scope="col" className="py-1.5 text-left font-medium">Model</th>
            <th scope="col" className="py-1.5 text-right font-medium">WAPE</th>
            <th scope="col" className="py-1.5 text-right font-medium">Bias</th>
            <th scope="col" className="py-1.5 text-right font-medium">RMSSE</th>
          </tr>
        </thead>
        <tbody>
          {([sel, base] as ModelName[]).map((m) => {
            const r = series.backtest_w4_6[m];
            return (
              <tr key={m} className="border-b border-rule">
                <th scope="row" className="py-1.5 text-left font-normal">
                  {modelLabel(m)}
                  {m === base ? " (baseline)" : ""}
                </th>
                <td className="py-1.5 text-right">{fmtPct(r?.wape, 1)}</td>
                <td className="py-1.5 text-right">{r?.bias === null || r?.bias === undefined ? "–" : fmtSignedPct(r.bias, 1)}</td>
                <td className="py-1.5 text-right">{fmtNum(r?.rmsse, 3)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-ink-2">
        WAPE: total absolute error as a share of units sold (lower is better). Bias: forecast total minus sales total, as a
        share of sales. RMSSE: error scaled by the product&apos;s typical day-to-day change in its training data (lower is
        better). One product&apos;s three test windows are a small sample.
      </p>
    </div>
  );
}

export function ProductClient({ series, meta }: { series: SeriesFile; meta: Metadata }) {
  const defaults = { lt: String(meta.policy.default_lead_time_days), sl: String(meta.policy.default_service_level) };
  const { state, set } = useUrlState(defaults);
  const [ltMin, ltMax] = meta.policy.lead_time_range_days;
  const lt = Math.min(ltMax, Math.max(ltMin, Number.parseInt(state.lt, 10) || meta.policy.default_lead_time_days));
  const sl = meta.policy.service_levels.includes(Number(state.sl)) ? Number(state.sl) : meta.policy.default_service_level;
  const arrivals = useMemo(() => arrivalDays(meta.forecast.origin, series.stock.on_order), [meta, series]);
  const rec = useMemo(
    () => evaluate(meta, series.cat_id, series.forecast.cumulative, series.scale, { onHand: series.stock.on_hand, arrivals },
      { leadTime: lt, serviceLevel: sl }),
    [meta, series, arrivals, lt, sl],
  );
  const ctx = {
    origin: meta.forecast.origin,
    leadTime: lt,
    reviewDays: meta.policy.review_period_days,
    serviceLevel: sl,
    boundLevel: meta.policy.status_bound_level,
    scale: series.scale,
    onHand: series.stock.on_hand,
    arrivals,
    horizon: meta.forecast.horizon_days,
  };
  const simQuery = new URLSearchParams({ id: series.series_id });
  if (state.lt !== defaults.lt) simQuery.set("lt", state.lt);
  if (state.sl !== defaults.sl) simQuery.set("sl", state.sl);
  const back = new URLSearchParams();
  if (state.lt !== defaults.lt) back.set("lt", state.lt);
  if (state.sl !== defaults.sl) back.set("sl", state.sl);

  return (
    <article>
      <nav aria-label="Breadcrumb" className="text-sm">
        <Link href={`/${back.toString() ? `?${back}` : ""}`} className="link">
          ← All products
        </Link>
      </nav>
      <header className="mt-4 border-b border-rule pb-5">
        <h1 className="break-all text-xl font-semibold tracking-tight" data-testid="product-title">
          {series.series_id}
        </h1>
        <p className="mt-1 text-sm text-ink-2">
          Item {series.item_id} · {series.dept_id} · store {series.store_id} ({series.state_id})
          {series.price.value !== null && <> · price ${fmtNum(series.price.value, 2)}</>}
        </p>
      </header>

      <section aria-labelledby="rec-h" className="mt-6">
        <h2 id="rec-h" className="sr-only">Recommendation</h2>
        <div className="mb-6 flex flex-wrap items-end gap-4">
          <div className="w-36">
            <Field label="Lead time" htmlFor="p-lt">
              <Select id="p-lt" value={String(lt)} onChange={(v) => set({ lt: v })} testId="lead-time"
                options={Array.from({ length: ltMax - ltMin + 1 }, (_, i) => ltMin + i).map((d) => ({ value: String(d), label: plural(d, "day") }))} />
            </Field>
          </div>
          <div className="w-36">
            <Field label="Service level" htmlFor="p-sl">
              <Select id="p-sl" value={String(sl)} onChange={(v) => set({ sl: v })} testId="service-level"
                options={meta.policy.service_levels.map((s) => ({ value: String(s), label: fmtPct(s, 0) }))} />
            </Field>
          </div>
          <Link href={`/simulator/?${simQuery}`} className="link pb-2 text-sm" data-testid="open-simulator">
            Change stock in the simulator
          </Link>
        </div>
        <Recommendation rec={rec} ctx={ctx} />
      </section>

      <section aria-labelledby="fc-h" className="mt-12 border-t border-rule pt-6">
        <h2 id="fc-h" className="text-lg font-semibold">Sales and forecast</h2>
        <p className="mt-1 max-w-[46rem] text-sm text-ink-2">
          The last {series.history.units_sold.length} days of sales and the {modelLabel(series.forecast.model)} forecast for the
          next {series.forecast.daily.length}, with 80% and 95% ranges from past forecast errors. Sales may understate demand
          when stockouts occur.
        </p>
        <div className="mt-4">
          <ForecastChart series={series} meta={meta} />
        </div>
      </section>

      <section aria-labelledby="acc-h" className="mt-12 border-t border-rule pt-6">
        <h2 id="acc-h" className="text-lg font-semibold">Past accuracy for this product</h2>
        <div className="mt-3">
          <Accuracy series={series} meta={meta} />
        </div>
      </section>

      {series.shift_warning.flagged && (
        <section aria-labelledby="shift-h" className="mt-12 border-t border-rule pt-6">
          <h2 id="shift-h" className="text-lg font-semibold">Demand-shift check (experiment)</h2>
          <p className="mt-2 max-w-[46rem] text-sm text-ink-2">
            Recent sales ({fmtNum(series.shift_warning.recent_mean, 1)} a day over 28 days) differ sharply from the earlier level
            ({fmtNum(series.shift_warning.reference_mean, 1)} a day). In testing, flagged products did not have larger forecast
            errors, so this flag changes nothing here.{" "}
            <Link href="/method/#shift" className="link">
              Why the experiment did not work
            </Link>
          </p>
        </section>
      )}
    </article>
  );
}
