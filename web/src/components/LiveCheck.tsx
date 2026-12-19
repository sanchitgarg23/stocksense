// Phase 7: "How did the forecasts do?" — the published forecast scored against the
// actual sales released later by the M5 organizers. Every number comes from
// public/data/live_check.json (make live-check); no daily actual sales are shown.
import { Table } from "@/components/DataTable";
import { fmtDateShort, fmtInt, fmtNum, fmtPct, fmtSigned, fmtSignedPct } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import type { LiveCheck, LiveMetricRow, ModelComparison } from "@/lib/types";

const H2 = "text-lg font-semibold";
const H3 = "text-base font-semibold";

const signedPct = (x: number | null) => (x === null ? "–" : fmtSignedPct(x, 1));

export function LiveCheckSection({ lc, mc }: { lc: LiveCheck; mc: ModelComparison }) {
  const sel = mc.selected_model;
  const base = mc.best_baseline;
  const row = (rows: LiveMetricRow[], m: string) => rows.find((r) => r.model === m)!;
  const live = (m: string) => row(lc.primary.overall, m);
  const back = (m: string) => lc.backtest_w4_6.find((r) => r.model === m)!;
  const s = live(sel);
  const b = live(base);
  const boot = lc.primary.bootstrap_rmsse_diff;
  const boot2 = lc.secondary.bootstrap_rmsse_diff;
  const btBoot = mc.bootstrap_rmsse_vs_baseline["reporting (W4-6)"]?.[sel];
  const selBetter = (s.rmsse ?? 9) < (b.rmsse ?? 9);
  const clear = boot.ci_high < 0 || boot.ci_low > 0;
  const bothLow = (s.bias ?? 0) < 0 && (b.bias ?? 0) < 0;
  const so = (m: string) => lc.stockouts.overall.find((r) => r.model === m)!;
  const excluded = lc.secondary.excluded_dates.map(fmtDateShort).join(", ");
  const models = [sel, base];

  const compareRows = models.flatMap((m) => {
    const bt = back(m);
    const p = row(lc.primary.overall, m);
    const q = row(lc.secondary.overall, m);
    return [
      [`${modelLabel(m)}: backtest, windows 4–6`, fmtPct(bt.wape, 1), fmtNum(bt.rmsse, 3), signedPct(bt.bias), fmtPct(bt.coverage_80, 1), fmtPct(bt.coverage_95, 1)],
      [`${modelLabel(m)}: live, all ${lc.period.days} days`, fmtPct(p.wape, 1), fmtNum(p.rmsse, 3), signedPct(p.bias), fmtPct(p.coverage_80, 1), fmtPct(p.coverage_95, 1)],
      [`${modelLabel(m)}: live, without ${excluded} (secondary check)`, fmtPct(q.wape, 1), fmtNum(q.rmsse, 3), signedPct(q.bias), fmtPct(q.coverage_80, 1), fmtPct(q.coverage_95, 1)],
    ];
  });
  const catRows = models.flatMap((m) =>
    lc.primary.by_category
      .filter((r) => r.model === m)
      .map((r) => [`${modelLabel(m)}: ${r.cat_id}`, fmtPct(r.wape, 1), fmtNum(r.rmsse, 3), signedPct(r.bias), fmtPct(r.coverage_80, 1), fmtPct(r.coverage_95, 1)]),
  );
  const stockRows = models.flatMap((m) => [
    ...lc.stockouts.overall.filter((r) => r.model === m).map((r) => [`${modelLabel(m)}: all products`, `${fmtInt(r.products_ran_out)} of ${fmtInt(r.n_products)}`, fmtInt(r.stockout_days), fmtPct(r.fill_rate, 1)]),
    ...lc.stockouts.by_category.filter((r) => r.model === m).map((r) => [`${modelLabel(m)}: ${r.cat_id}`, `${fmtInt(r.products_ran_out)} of ${fmtInt(r.n_products)}`, fmtInt(r.stockout_days), fmtPct(r.fill_rate, 1)]),
  ]);
  const ciText = (x: typeof boot) => `${fmtSigned(x.mean_diff, 3)} [${fmtSigned(x.ci_low, 3)}, ${fmtSigned(x.ci_high, 3)}]`;

  return (
    <section aria-labelledby="live-h" className="mt-14 border-t border-rule pt-6" data-testid="live-check">
      <h2 id="live-h" className={H2}>How did the forecasts do?</h2>
      <p className="mt-2 max-w-[48rem] text-base text-ink-2">
        This site forecasts {fmtDateShort(lc.period.start)} to {fmtDateShort(lc.period.end)}. The M5 organizers later released
        the actual sales for those days, so the forecast can be checked once, with nothing changed afterwards.{" "}
        <strong className="font-medium text-ink">{modelLabel(sel)}</strong> was published here before the actual sales were seen.{" "}
        <strong className="font-medium text-ink">{modelLabel(base)}</strong> was never published: it was computed afterwards from
        sales up to {fmtDateShort(lc.period.origin)} and the frozen rules only, then committed and tagged (
        <code className="text-sm">{lc.provenance.baseline_tag}</code>) before scoring. Only summary numbers are shown here, not daily
        sales.
      </p>

      <p className="mt-4 max-w-[52rem] text-base font-medium text-ink" data-testid="live-lead">
        {modelLabel(sel)} was {selBetter ? "more" : "less"} accurate than {modelLabel(base)} on the {lc.n_products} products (RMSSE{" "}
        {fmtNum(s.rmsse, 3)} against {fmtNum(b.rmsse, 3)}){clear ? "" : ", but the difference is not clear"}.{" "}
        {bothLow
          ? `Both forecast too little: their totals were ${fmtPct(Math.abs(s.bias ?? 0), 1)} and ${fmtPct(Math.abs(b.bias ?? 0), 1)} below actual sales, where the backtest was within ${fmtPct(Math.max(Math.abs(back(sel).bias ?? 0), Math.abs(back(base).bias ?? 0)), 1)}.`
          : `Bias was ${signedPct(s.bias)} for ${modelLabel(sel)} and ${signedPct(b.bias)} for ${modelLabel(base)}.`}{" "}
        {(s.rmsse ?? 0) > (back(sel).rmsse ?? 0) && (b.rmsse ?? 0) > (back(base).rmsse ?? 0)
          ? `Both were less accurate than in the backtest (RMSSE ${fmtNum(back(sel).rmsse, 3)} and ${fmtNum(back(base).rmsse, 3)} on windows 4–6).`
          : ""}
      </p>

      <h3 className={`${H3} mt-6`}>Live result against the backtest</h3>
      <div className="mt-2 overflow-x-auto">
        <Table
          caption="Accuracy and range coverage: windows 4–6 backtest, live period, and the secondary check"
          columns={["Model and period", "WAPE", "RMSSE", "Bias", "80% range held", "95% range held"]}
          rows={compareRows}
          highlight={(i) => i % 3 === 1}
          testId="live-compare-table"
          stackOnPhone
        />
      </div>
      <p className="mt-2 max-w-[48rem] text-xs text-ink-2">
        Lower is better for WAPE and RMSSE; bias is the forecast total minus sales, as a share of sales. RMSSE uses each product&apos;s
        own sales up to {fmtDateShort(lc.period.origin)}. Secondary check: {lc.secondary.reason} It is shown for context and changes
        nothing.
      </p>

      <p className="mt-4 max-w-[48rem] text-sm" data-testid="live-bootstrap">
        RMSSE difference, {modelLabel(sel)} minus {modelLabel(base)}, per product: live {ciText(boot)}; without {excluded}{" "}
        {ciText(boot2)}; backtest windows 4–6 {btBoot ? ciText({ ...boot, ...btBoot }) : "–"}. Brackets: 95% bootstrap interval over
        the {boot.n_series} products, which treats them as independent; products in one store share shocks, so the interval may be
        too narrow.
      </p>

      <h3 className={`${H3} mt-8`}>By category, live period</h3>
      <div className="mt-2 overflow-x-auto">
        <Table
          caption="Live accuracy by category"
          columns={["Model and category", "WAPE", "RMSSE", "Bias", "80% range held", "95% range held"]}
          rows={catRows}
          testId="live-category-table"
          stackOnPhone
        />
      </div>

      <h3 className={`${H3} mt-8`}>Products that ran out (simulated stock)</h3>
      <p className="mt-2 max-w-[48rem] text-base text-ink-2">
        Each model&apos;s recommended order from {fmtDateShort(lc.period.origin)}, with the same published starting stock and stock on
        order, replayed against actual sales over the {lc.stockouts.overall[0]?.days} days that order is meant to cover.{" "}
        {modelLabel(sel)}: {so(sel).products_ran_out} of {so(sel).n_products} products ran out; {modelLabel(base)}:{" "}
        {so(base).products_ran_out}. Stock is simulated, and the real sales were themselves limited by Walmart&apos;s actual shelves,
        which this replay does not know.
      </p>
      <div className="mt-2 overflow-x-auto">
        <Table
          caption="Stockouts under the recommended orders, simulated stock"
          columns={["Model and category", "Products that ran out", "Product-days short", "Share of sales met"]}
          rows={stockRows}
          highlight={(i) => stockRows[i][0].endsWith("all products")}
          testId="live-stockout-table"
          stackOnPhone
        />
      </div>
      <p className="mt-2 max-w-[48rem] text-xs text-ink-2">
        Actual sales: {lc.actuals_source.name} (SHA-256 {lc.actuals_source.sha256.slice(0, 12)}…), not included in this site or its
        repository. Baseline file SHA-256 {lc.provenance.baseline_sha256.slice(0, 12)}….
      </p>
    </section>
  );
}
