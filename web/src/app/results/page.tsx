import Link from "next/link";
import { DataTable, Table } from "@/components/DataTable";
import { IntervalPlot } from "@/components/IntervalPlot";
import { LiveCheckSection } from "@/components/LiveCheck";
import { CostChart, TradeoffChart } from "@/components/ResultsCharts";
import { getInventory, getLiveCheck, getMetadata, getModelComparison } from "@/lib/data";
import { buildHeadline } from "@/lib/headline";
import { fmtDateShort, fmtInt, fmtNum, fmtPct, fmtSigned, fmtSignedPct, fmtUsd } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import { daysBetween } from "@/lib/reorder";
import type { MetricRow } from "@/lib/types";

export const metadata = { title: "Results" };

const H2 = "text-lg font-semibold";
const SECTION = "mt-14 border-t border-rule pt-6";

export default function ResultsPage() {
  const meta = getMetadata();
  const inv = getInventory();
  const mc = getModelComparison();
  const lc = getLiveCheck();
  const hl = buildHeadline(meta, inv, lc).live;
  const lowerErr = (hl.rmsseSelected ?? 9) < (hl.rmsseBaseline ?? 9);
  const sel = mc.selected_model;
  const base = mc.best_baseline;
  const sl = inv.settings.service_level;
  const lt = inv.settings.lead_time_days;
  const simDays = daysBetween(inv.start_date, inv.end_date) + 1;
  const models = [...new Set(inv.tradeoff.map((r) => r.model))];

  const at = (m: string, s = sl, l = lt) => inv.tradeoff.find((r) => r.model === m && r.service_level === s && r.lead_time_days === l)!;
  const a = at(sel);
  const b = at(base);
  const stockCut = (a.avg_stock_units ?? 0) / (b.avg_stock_units ?? 1) - 1;
  const fillSame = fmtPct(a.fill_rate, 1) === fmtPct(b.fill_rate, 1);

  const rep = mc.metrics["reporting (W4-6)"];
  const tun = mc.metrics["tuning (W1-3)"];
  const m = (rows: MetricRow[], name: string) => rows.find((r) => r.model === name)!;
  const bestRep = [...rep].sort((x, y) => (x.rmsse ?? 9) - (y.rmsse ?? 9))[0];
  const boots = [...inv.cost_bootstrap_by_lost_sale_rate].sort((x, y) => x.lost_sale_cost_rate - y.lost_sale_cost_rate);
  const highest = boots[boots.length - 1];
  const highestUnclear = highest.ci_low <= 0 && highest.ci_high >= 0;
  const cost = (model: string, rate: number) =>
    inv.lost_sale_cost_sensitivity.find((r) => r.model === model && r.lost_sale_cost_rate === rate)?.total_cost ?? null;
  const rates = [...new Set(inv.lost_sale_cost_sensitivity.map((r) => r.lost_sale_cost_rate))].sort((x, y) => x - y);
  const leadTimes = [...new Set(inv.tradeoff.filter((r) => r.service_level === sl).map((r) => r.lead_time_days))].sort((x, y) => x - y);
  const costRisesWithLead = models.every((x) =>
    leadTimes.every((l, i) => i === 0 || (at(x, sl, l)?.total_cost ?? 0) > (at(x, sl, leadTimes[i - 1])?.total_cost ?? Infinity)),
  );
  const repWindows = meta.backtest.windows.filter((w) => w.role === "reporting");

  return (
    <div>
      <h1 className="text-xl font-semibold tracking-tight">Results</h1>
      <p className="mt-2 max-w-[48rem] text-base text-ink-2">
        Every model replayed {simDays} days of weekly ordering on actual sales ({fmtDateShort(inv.start_date)} to{" "}
        {fmtDateShort(inv.end_date)}), from the same simulated starting stock, with a {lt}-day lead time and a {fmtPct(sl, 0)}{" "}
        service level. Unmet demand was lost. Stock and costs are simulated.
      </p>

      <section aria-labelledby="lead-h" className="mt-8">
        <h2 id="lead-h" className="max-w-[52rem] text-lg font-semibold" data-testid="results-lead">
          In this simulated replay, {modelLabel(sel)}&apos;s orders kept {fmtPct(Math.abs(stockCut), 0)} {stockCut < 0 ? "less" : "more"} stock than{" "}
          {modelLabel(base)}&apos;s{fillSame ? ", at the same fill rate." : ` (fill rate ${fmtPct(a.fill_rate, 1)} against ${fmtPct(b.fill_rate, 1)}).`}
        </h2>
        <p className="mt-2 max-w-[52rem] text-base text-ink-2" data-testid="results-lead-limit">
          This is one simulated replay, so the stock saving is not proven. In the{" "}
          <a href="#live-h" className="link">
            live check
          </a>{" "}
          on later actual sales, {modelLabel(sel)} had the {lowerErr ? "lower" : "higher"} forecast error, but{" "}
          {hl.ranOutSelected > hl.ranOutBaseline ? "more" : "fewer"} products ran out under its orders ({hl.ranOutSelected} against{" "}
          {hl.ranOutBaseline} of {hl.nProducts}, simulated stock); both differences were small.
        </p>
        <dl className="mt-6 grid max-w-[52rem] grid-cols-1 border-y border-rule sm:grid-cols-3">
          {[
            ["Average stock on hand (simulated)", `${fmtInt(a.avg_stock_units)} units`, `${fmtInt(b.avg_stock_units)} units`],
            ["Fill rate (share of demand sold)", fmtPct(a.fill_rate, 1), fmtPct(b.fill_rate, 1)],
            ["Total cost (simulated)", fmtUsd(a.total_cost), fmtUsd(b.total_cost)],
          ].map(([label, va, vb], i) => (
            <div key={label} className={`py-4 sm:px-5 ${i ? "border-t border-rule sm:border-l sm:border-t-0" : "sm:pl-0"}`}>
              <dt className="text-xs font-medium text-ink-2">{label}</dt>
              <dd className="mt-1 whitespace-nowrap text-xl font-semibold">
                <span className="sr-only">{modelLabel(sel)}: </span>
                {va}
              </dd>
              <dd className="text-sm text-ink-2">
                against <span className="whitespace-nowrap">{vb}</span> for {modelLabel(base)}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <section aria-labelledby="caveats-h" className="mt-10">
        <h2 id="caveats-h" className="sr-only">Three results that limit the headline</h2>
        <div className="grid max-w-[64rem] gap-y-6 lg:grid-cols-3 lg:gap-x-8" data-testid="results-caveats">
          <div className="border-t-2 border-ink pt-3">
            <h3 className="text-base font-semibold">Costlier lost sales shrink the gap</h3>
            <p className="mt-2 text-sm text-ink-2">
              {modelLabel(sel)} saves money mainly by holding less stock, so it loses more sales. As a lost sale gets costlier,
              its advantage per product falls:{" "}
              {boots.map((x, i) => (
                <span key={x.lost_sale_cost_rate}>
                  {fmtUsd(Math.abs(x.mean_diff), 2)} at {fmtPct(x.lost_sale_cost_rate, 0)}
                  {i < boots.length - 1 ? ", " : "."}
                </span>
              ))}
            </p>
          </div>
          <div className="border-t-2 border-ink pt-3">
            <h3 className="text-base font-semibold">
              At {fmtPct(highest.lost_sale_cost_rate, 0)}, the result is {highestUnclear ? "unclear" : "still clear"}
            </h3>
            <p className="mt-2 text-sm text-ink-2">
              When a lost sale costs {fmtPct(highest.lost_sale_cost_rate, 0)} of the price, the 95% interval for the cost difference
              per product runs from {fmtSigned(highest.ci_low)} to {fmtSigned(highest.ci_high)} dollars.
              {highestUnclear ? " It includes zero, so we cannot say XGBoost is cheaper." : ""} The bootstrap treats products as
              independent, so these intervals may be too narrow.
            </p>
          </div>
          <div className="border-t-2 border-ink pt-3">
            <h3 className="text-base font-semibold">
              {bestRep.model === sel ? `${modelLabel(sel)} was also the most accurate` : `The ${modelLabel(bestRep.model).toLowerCase()} was slightly more accurate`}
            </h3>
            <p className="mt-2 text-sm text-ink-2">
              On the final test windows the {modelLabel(bestRep.model).toLowerCase()} scored RMSSE {fmtNum(bestRep.rmsse, 3)} and WAPE{" "}
              {fmtPct(bestRep.wape, 1)}, against {fmtNum(m(rep, sel).rmsse, 3)} and {fmtPct(m(rep, sel).wape, 1)} for {modelLabel(sel)}.
              {bestRep.model !== sel &&
                ` ${modelLabel(sel)} was chosen earlier, on windows 1–3, where the two tied on RMSSE (${fmtNum(m(tun, sel).rmsse, 3)} and ${fmtNum(m(tun, bestRep.model).rmsse, 3)}) and ${modelLabel(sel)} had the lower WAPE. The choice was frozen and not revisited.`}
            </p>
          </div>
        </div>
      </section>

      <section aria-labelledby="sl-h" className={SECTION}>
        <h2 id="sl-h" className={H2}>Service level is not fill rate</h2>
        <p className="mt-2 max-w-[48rem] text-base text-ink-2">
          The service level is the chance that stock covers <em>all</em> demand until the next delivery. The fill rate is the
          share of units actually sold. A {fmtPct(sl, 0)} service level gave fill rates of {fmtPct(Math.min(...models.map((x) => at(x).fill_rate ?? 1)), 1)}–
          {fmtPct(Math.max(...models.map((x) => at(x).fill_rate ?? 0)), 1)}, because a shortfall usually affects only a few units
          on a few days. The chart shows what each extra point of fill rate costs in stock.
        </p>
        <div className="mt-6">
          <TradeoffChart
            points={inv.tradeoff.filter((r) => r.lead_time_days === lt).map((r) => ({
              model: r.model, service_level: r.service_level, avg_stock_units: r.avg_stock_units ?? 0, fill_rate: r.fill_rate ?? 0,
            }))}
            models={models}
            selected={sel}
            baseline={base}
          />
          <p className="text-xs text-ink-2">
            Each point is one service level ({meta.policy.service_levels.map((s) => fmtPct(s, 0)).join(", ")}), lead time {lt} days.
            Up and to the left is better: more demand met with less stock.
          </p>
          <DataTable
            summary="Show the chart as a table"
            caption="Fill rate and average stock by model and service level"
            columns={["Model", "Service level", "Fill rate", "Average stock (units)", "Stockout days", "Total cost"]}
            rows={inv.tradeoff.filter((r) => r.lead_time_days === lt).map((r) => [
              modelLabel(r.model), fmtPct(r.service_level, 0), fmtPct(r.fill_rate, 1), fmtInt(r.avg_stock_units), fmtInt(r.stockout_days), fmtUsd(r.total_cost),
            ])}
          />
        </div>
        <h3 className="mt-8 text-base font-semibold">Lead time ({fmtPct(sl, 0)} service level)</h3>
        {costRisesWithLead && (
          <p className="mt-1 max-w-[48rem] text-sm text-ink-2">Every model costs more as the lead time grows, because orders must cover more days.</p>
        )}
        <div className="mt-3 grid max-w-[60rem] items-start gap-6 md:grid-cols-2">
          <Table
            caption="Total simulated cost, by lead time"
            captionVisible
            columns={["Model", ...leadTimes.map((l) => `${l} days`)]}
            rows={models.map((x) => [modelLabel(x), ...leadTimes.map((l) => fmtUsd(at(x, sl, l)?.total_cost))])}
            highlight={(i) => models[i] === sel || models[i] === base}
          />
          <Table
            caption="Fill rate, by lead time"
            captionVisible
            columns={["Model", ...leadTimes.map((l) => `${l} days`)]}
            rows={models.map((x) => [modelLabel(x), ...leadTimes.map((l) => fmtPct(at(x, sl, l)?.fill_rate, 1))])}
            highlight={(i) => models[i] === sel || models[i] === base}
          />
        </div>
      </section>

      <section aria-labelledby="acc-h" className={SECTION}>
        <h2 id="acc-h" className={H2}>Forecast accuracy</h2>
        <p className="mt-2 max-w-[48rem] text-base text-ink-2">
          Windows 1–3 were used to choose the model; windows 4–6 ({fmtDateShort(repWindows[0].start)} to{" "}
          {fmtDateShort(repWindows[repWindows.length - 1].end)}) were scored once, after the choice was frozen. Lower is better for
          WAPE and RMSSE; bias is the forecast total minus sales, as a share of sales.
        </p>
        <div className="mt-4 overflow-x-auto">
          <Table
            caption="Accuracy by model, tuning and final windows"
            columns={["Model", "WAPE, windows 1–3", "RMSSE, 1–3", "WAPE, windows 4–6", "RMSSE, 4–6", "Bias, 4–6", `RMSSE vs ${modelLabel(base)}, 4–6`]}
            rows={rep.map((r) => {
              const t = m(tun, r.model);
              const bt = mc.bootstrap_rmsse_vs_baseline["reporting (W4-6)"]?.[r.model];
              return [
                `${modelLabel(r.model)}${r.model === sel ? " (selected)" : r.model === base ? " (baseline)" : ""}`,
                fmtPct(t.wape, 1), fmtNum(t.rmsse, 3), fmtPct(r.wape, 1), fmtNum(r.rmsse, 3),
                r.bias === null ? "–" : fmtSignedPct(r.bias, 1),
                bt ? `${fmtSigned(bt.mean_diff, 3)} [${fmtSigned(bt.ci_low, 3)}, ${fmtSigned(bt.ci_high, 3)}]` : "–",
              ];
            })}
            highlight={(i) => rep[i].model === sel || rep[i].model === base}
            testId="accuracy-table"
            stackOnPhone
          />
        </div>
        <p className="mt-2 text-xs text-ink-2">
          Brackets: 95% bootstrap interval over the {mc.bootstrap_rmsse_vs_baseline["reporting (W4-6)"]?.[sel]?.n_series} products;
          below zero means more accurate than the baseline. Products are treated as independent, so the intervals may be too narrow.
        </p>
      </section>

      <section aria-labelledby="cov-h" className={SECTION}>
        <h2 id="cov-h" className={H2}>Forecast ranges: how often they held</h2>
        <p className="mt-2 max-w-[48rem] text-base text-ink-2">
          The 80% and 95% daily ranges were set from errors on windows 1–3 and checked on windows 4–6 without adjustment. A
          well-calibrated range holds about as often as its name says.
        </p>
        <div className="mt-4 grid items-start gap-8 lg:grid-cols-2">
          <Table
            caption="Share of days inside the range, windows 4–6, all products"
            captionVisible
            columns={["Model", "80% range held", "95% range held", "80% width", "95% width"]}
            rows={mc.interval_coverage_w4_6.map((r) => [modelLabel(r.model), fmtPct(r.coverage_80, 1), fmtPct(r.coverage_95, 1), fmtNum(r.width_80, 1), fmtNum(r.width_95, 1)])}
            highlight={(i) => mc.interval_coverage_w4_6[i].model === sel}
          />
          <Table
            caption={`${modelLabel(sel)} by category`}
            captionVisible
            columns={["Category", "80% range held", "95% range held"]}
            rows={mc.interval_coverage_w4_6_by_category.filter((r) => r.model === sel).map((r) => [r.cat_id, fmtPct(r.coverage_80, 1), fmtPct(r.coverage_95, 1)])}
          />
        </div>
        <p className="mt-2 text-xs text-ink-2">Width: average range width in units per day.</p>
      </section>

      <LiveCheckSection lc={lc} mc={mc} />

      <section aria-labelledby="cost-h" className={SECTION}>
        <h2 id="cost-h" className={H2}>Cost sensitivity</h2>
        <p className="mt-2 max-w-[48rem] text-base text-ink-2">
          Orders do not depend on the cost of a lost sale, so only the accounting changes. Holding stock costs{" "}
          {fmtPct(inv.settings.holding_cost_rate_per_year, 0)} of its price per year. All costs are simulated, in US dollars, over{" "}
          {simDays} days and all products.
        </p>
        <div className="mt-6 grid gap-10 lg:grid-cols-[3fr_2fr]">
          <div>
            <CostChart
              data={rates.map((r) => ({ rate: r, ...Object.fromEntries(models.map((x) => [x, cost(x, r) ?? 0])) }))}
              models={models}
              selected={sel}
              baseline={base}
            />
            <DataTable
              summary="Show the chart as a table"
              caption="Total simulated cost by model and lost-sale cost"
              columns={["Model", ...rates.map((r) => `Lost sale ${fmtPct(r, 0)}`)]}
              rows={models.map((x) => [modelLabel(x), ...rates.map((r) => fmtUsd(cost(x, r)))])}
            />
          </div>
          <div>
            <h3 className="text-base font-semibold">
              {modelLabel(sel)} minus {modelLabel(base)}, cost per product
            </h3>
            <p className="mt-1 text-xs text-ink-2">Mean and 95% bootstrap interval, US dollars. Dashed: the interval includes zero.</p>
            <div className="mt-4 grid grid-cols-[4.5rem_1fr] items-start gap-x-3">
              <ul className="text-sm" aria-hidden="true">
                {boots.map((x) => (
                  <li key={x.lost_sale_cost_rate} className="flex h-[34px] items-center">{fmtPct(x.lost_sale_cost_rate, 0)}</li>
                ))}
              </ul>
              <IntervalPlot unit="dollars per product" rows={boots.map((x) => ({ label: `Lost sale ${fmtPct(x.lost_sale_cost_rate, 0)}`, mean: x.mean_diff, low: x.ci_low, high: x.ci_high }))} />
            </div>
            <Table
              caption="Cost difference per product"
              columns={["Lost-sale cost", "Mean", "95% interval"]}
              rows={boots.map((x) => [fmtPct(x.lost_sale_cost_rate, 0), fmtSigned(x.mean_diff), `${fmtSigned(x.ci_low)} to ${fmtSigned(x.ci_high)}`])}
            />
          </div>
        </div>
      </section>

      <p className="mt-14 border-t border-rule pt-4 text-sm text-ink-2">
        How the backtest, freezes and simulation work, and what they cannot show:{" "}
        <Link href="/method/" className="link">Method</Link>.
      </p>
    </div>
  );
}
