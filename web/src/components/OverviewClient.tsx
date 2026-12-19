"use client";

import Link from "next/link";
import { type ReactNode, useMemo, useState } from "react";
import { Button, Field, Select, TextInput } from "@/components/Controls";
import { Runway, RunwayLegend } from "@/components/Runway";
import { StatusGlyph, StatusMark } from "@/components/StatusMark";
import { fmtDate, fmtDateShort, fmtDay, fmtInt, fmtPct, plural } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import { addDays, daysBetween } from "@/lib/reorder";
import { byPriority, countByStatus, evaluateRow, STATUS_LABEL, STATUS_MEANING, STATUS_ORDER, type RankedRow } from "@/lib/status";
import type { Metadata, Overview, Status } from "@/lib/types";
import { useUrlState } from "@/lib/useUrlState";

const SORTS = [
  { value: "priority", label: "Priority" },
  { value: "days", label: "Fewest days left" },
  { value: "order", label: "Largest order" },
  { value: "id", label: "Product ID" },
];

// Desktop columns: rank, product, status, runway, days left, runs out, order, stock.
const GRID =
  "lg:grid lg:grid-cols-[2.25rem_minmax(10.5rem,1.15fr)_6.5rem_minmax(11rem,2fr)_4.5rem_5.5rem_5.5rem_7.5rem] lg:items-center lg:gap-x-4";

export function productHref(id: string, lt: string, sl: string, meta: Metadata): string {
  const p = new URLSearchParams();
  if (lt !== String(meta.policy.default_lead_time_days)) p.set("lt", lt);
  if (sl !== String(meta.policy.default_service_level)) p.set("sl", sl);
  const q = p.toString();
  return `/product/${id}/${q ? `?${q}` : ""}`;
}

export function OverviewClient({ meta, overview, tests }: { meta: Metadata; overview: Overview; tests?: ReactNode }) {
  const defaults = {
    q: "",
    store: "",
    cat: "",
    status: "",
    sort: "priority",
    lt: String(meta.policy.default_lead_time_days),
    sl: String(meta.policy.default_service_level),
  };
  const { state, set, reset } = useUrlState(defaults);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const activeFilters = (["store", "cat", "status", "sort", "lt", "sl"] as const).filter((k) => state[k] !== defaults[k]).length;
  // On phones the filters other than search fold away so the list starts near the top.
  const more = filtersOpen ? "" : "max-sm:hidden";
  const [ltMin, ltMax] = meta.policy.lead_time_range_days;
  const lt = Math.min(ltMax, Math.max(ltMin, Number.parseInt(state.lt, 10) || meta.policy.default_lead_time_days));
  const sl = meta.policy.service_levels.includes(Number(state.sl)) ? Number(state.sl) : meta.policy.default_service_level;
  const horizon = meta.forecast.horizon_days;

  const all: RankedRow[] = useMemo(
    () => overview.series.map((row) => ({ row, rec: evaluateRow(meta, row, { leadTime: lt, serviceLevel: sl }) })),
    [overview, meta, lt, sl],
  );
  const counts = useMemo(() => countByStatus(all), [all]);
  const ranked = useMemo(() => [...all].sort(byPriority(lt)), [all, lt]);
  const rank = useMemo(() => new Map(ranked.map((r, i) => [r.row.series_id, i + 1])), [ranked]);

  const q = state.q.trim().toUpperCase();
  const shown = useMemo(() => {
    const rows = ranked.filter(
      (r) =>
        (!q || r.row.series_id.includes(q)) &&
        (!state.store || r.row.store_id === state.store) &&
        (!state.cat || r.row.cat_id === state.cat) &&
        (!state.status || r.rec.status === state.status),
    );
    if (state.sort === "days") rows.sort((a, b) => a.rec.days_of_stock - b.rec.days_of_stock || byPriority(lt)(a, b));
    if (state.sort === "order") rows.sort((a, b) => b.rec.order_quantity - a.rec.order_quantity || byPriority(lt)(a, b));
    if (state.sort === "id") rows.sort((a, b) => a.row.series_id.localeCompare(b.row.series_id));
    return rows;
  }, [ranked, q, state.store, state.cat, state.status, state.sort, lt]);

  const stores = [...new Set(overview.series.map((r) => r.store_id))].sort();
  const cats = [...new Set(overview.series.map((r) => r.cat_id))].sort();
  const attention = counts.critical + counts.at_risk;
  const first = ranked[0];
  const filtered = state.q || state.store || state.cat || state.status;
  const origin = meta.forecast.origin;
  const simDays = daysBetween(meta.backtest.simulation.start, meta.backtest.simulation.end) + 1;

  return (
    <div>
      <section aria-labelledby="summary" className="max-w-[60rem]">
        <p className="mb-2 text-sm text-ink-2" data-testid="kicker">
          Reorder list for {overview.series.length} Walmart products (M5 data), from {meta.forecast.horizon_days}-day demand forecasts
        </p>
        <h1 id="summary" className="text-xl font-semibold tracking-tight" data-testid="summary">
          {attention === 0
            ? `None of the ${overview.series.length} products needs urgent attention.`
            : `${attention} of ${overview.series.length} products ${attention === 1 ? "needs" : "need"} attention: ${counts.critical} critical and ${counts.at_risk} at risk.`}
        </h1>
        <p className="mt-3 text-base text-ink-2">
          {first && first.rec.status !== "healthy" && (
            <>
              Start with{" "}
              <Link href={productHref(first.row.series_id, state.lt, state.sl, meta)} className="link font-medium">
                {first.row.series_id}
              </Link>
              : order <strong className="font-semibold text-ink">{plural(first.rec.order_quantity, "unit")}</strong> now
              {first.rec.stockout_date ? `; it is forecast to run out on ${fmtDay(first.rec.stockout_date)}` : ""}.{" "}
            </>
          )}
          {counts.order} more need a routine order and {counts.healthy} need none. Orders assume a {lt}-day lead time and a{" "}
          {fmtPct(sl, 0)} service level, placed at the start of {fmtDate(addDays(origin, 1))}.
        </p>
        {tests}
      </section>

      <section aria-label="Filter by status" className="mt-8 border-y border-rule">
        <ul className="grid grid-cols-2 sm:grid-cols-4">
          {STATUS_ORDER.map((s: Status, i) => {
            const pressed = state.status === s;
            return (
              <li key={s} className={`${i % 2 ? "border-l" : ""} ${i > 0 && i % 2 === 0 ? "sm:border-l" : ""} ${i > 1 ? "border-t sm:border-t-0" : ""} border-rule`}>
                <button
                  type="button"
                  aria-pressed={pressed}
                  onClick={() => set({ status: pressed ? "" : s })}
                  className={`flex w-full flex-col items-start gap-0.5 px-3 py-3 text-left sm:px-4 ${pressed ? "bg-primary-soft" : "hover:bg-track"}`}
                  data-testid={`status-filter-${s}`}
                >
                  <span className="inline-flex items-center gap-2 text-sm font-medium">
                    <StatusGlyph status={s} />
                    {STATUS_LABEL[s]}
                    <span className="text-lg font-semibold" data-testid={`count-${s}`}>
                      {counts[s]}
                    </span>
                  </span>
                  <span className="text-xs text-ink-2">{STATUS_MEANING[s]}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </section>

      <form
        role="search"
        aria-label="Filter products"
        className="mt-6 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4 lg:grid-cols-[minmax(12rem,1.6fr)_repeat(6,minmax(0,1fr))]"
        onSubmit={(e) => e.preventDefault()}
      >
        <div className="col-span-2 flex items-end gap-3 sm:col-span-4 lg:col-span-1">
          <div className="min-w-0 flex-1">
            <Field label="Search product ID" htmlFor="f-q">
              <TextInput id="f-q" value={state.q} onChange={(v) => set({ q: v })} placeholder="e.g. FOODS_3_090" testId="search" />
            </Field>
          </div>
          <button
            type="button"
            className="h-10 shrink-0 rounded border border-rule-strong bg-surface px-3 text-sm font-medium sm:hidden"
            aria-expanded={filtersOpen}
            aria-controls="more-filters"
            onClick={() => setFiltersOpen((o) => !o)}
            data-testid="filters-toggle"
          >
            {filtersOpen ? "Hide filters" : `Filters${activeFilters ? ` (${activeFilters})` : ""}`}
          </button>
        </div>
        <div id="more-filters" className="contents">
        <div className={more}>
        <Field label="Store" htmlFor="f-store">
          <Select id="f-store" value={state.store} onChange={(v) => set({ store: v })} testId="filter-store"
            options={[{ value: "", label: "All stores" }, ...stores.map((s) => ({ value: s, label: s }))]} />
        </Field>
        </div>
        <div className={more}>
        <Field label="Category" htmlFor="f-cat">
          <Select id="f-cat" value={state.cat} onChange={(v) => set({ cat: v })} testId="filter-cat"
            options={[{ value: "", label: "All categories" }, ...cats.map((c) => ({ value: c, label: c }))]} />
        </Field>
        </div>
        <div className={more}>
        <Field label="Status" htmlFor="f-status">
          <Select id="f-status" value={state.status} onChange={(v) => set({ status: v })} testId="filter-status"
            options={[{ value: "", label: "All statuses" }, ...STATUS_ORDER.map((s) => ({ value: s, label: STATUS_LABEL[s] }))]} />
        </Field>
        </div>
        <div className={more}>
        <Field label="Sort by" htmlFor="f-sort">
          <Select id="f-sort" value={state.sort} onChange={(v) => set({ sort: v })} options={SORTS} testId="sort" />
        </Field>
        </div>
        <div className={more}>
        <Field label="Lead time" htmlFor="f-lt">
          <Select id="f-lt" value={String(lt)} onChange={(v) => set({ lt: v })} testId="lead-time"
            options={Array.from({ length: ltMax - ltMin + 1 }, (_, i) => ltMin + i).map((d) => ({ value: String(d), label: plural(d, "day") }))} />
        </Field>
        </div>
        <div className={more}>
        <Field label="Service level" htmlFor="f-sl">
          <Select id="f-sl" value={String(sl)} onChange={(v) => set({ sl: v })} testId="service-level"
            options={meta.policy.service_levels.map((s) => ({ value: String(s), label: fmtPct(s, 0) }))} />
        </Field>
        </div>
        </div>
      </form>

      <div className="mt-6 flex flex-wrap items-end justify-between gap-3">
        <p className="text-sm text-ink-2" aria-live="polite" data-testid="result-count">
          {filtered ? `${shown.length} of ${overview.series.length} products shown` : `All ${overview.series.length} products, most urgent first`}
        </p>
        <RunwayLegend />
      </div>

      {shown.length === 0 ? (
        <div className="mt-4 border-t border-rule py-12 text-center" data-testid="empty-state">
          <p className="text-base font-medium">No products match these filters.</p>
          <p className="mt-1 text-sm text-ink-2">Try another search or clear the filters.</p>
          <div className="mt-4">
            <Button onClick={() => set({ q: "", store: "", cat: "", status: "" })}>Clear filters</Button>
          </div>
        </div>
      ) : (
        <>
          <div className={`mt-3 border-b border-rule-strong pb-1.5 text-xs font-medium text-ink-2 lg:items-end ${GRID}`} aria-hidden="true">
            <span className="hidden text-right lg:block">#</span>
            <span className="hidden lg:block">Product</span>
            <span className="hidden lg:block">Status</span>
            <span className="block" data-testid="runway-header">
              <span className="block">Stock runway, days</span>
              <span className="relative mt-1 block h-4">
                {Array.from({ length: Math.floor(horizon / 7) + 1 }, (_, i) => i * 7).map((d, i, all) => (
                  <span
                    key={d}
                    className={`absolute top-0 font-normal ${i === 0 ? "" : i === all.length - 1 ? "-translate-x-full" : "-translate-x-1/2"}`}
                    style={{ left: `${(d / horizon) * 100}%` }}
                  >
                    {d}
                  </span>
                ))}
              </span>
            </span>
            <span className="hidden text-right lg:block">Days left</span>
            <span className="hidden lg:block">Runs out</span>
            <span className="hidden text-right lg:block">Order</span>
            <span className="hidden text-right lg:block">On hand + on order</span>
          </div>
          <ol className="mt-1" data-testid="product-list">
            {shown.map(({ row, rec }) => (
              <li
                key={row.series_id}
                className={`relative grid grid-cols-[1fr_auto] gap-x-3 gap-y-2 border-b border-rule py-3 hover:bg-track/60 lg:py-2.5 ${GRID}`}
                data-testid="product-row"
                data-status={rec.status}
              >
                <span className="hidden text-right text-sm text-ink-2 lg:block">{rank.get(row.series_id)}</span>
                <span className="min-w-0">
                  <span className="sr-only">Rank {rank.get(row.series_id)}: </span>
                  <Link
                    href={productHref(row.series_id, state.lt, state.sl, meta)}
                    className="text-sm font-medium text-ink underline-offset-4 after:absolute after:inset-0 hover:underline"
                    data-testid="product-link"
                  >
                    {row.series_id}
                  </Link>
                  <span className="block text-xs text-ink-2">
                    {row.cat_id} · store {row.store_id}
                  </span>
                </span>
                <span className="justify-self-end text-sm lg:justify-self-start">
                  <StatusMark status={rec.status} />
                </span>
                <span className="col-span-2 lg:col-span-1">
                  <Runway days={rec.days_of_stock} daysBound={rec.days_of_stock_bound} leadTime={lt} status={rec.status} horizon={horizon} />
                </span>
                <span className="col-span-2 flex flex-wrap gap-x-4 gap-y-1 text-sm text-ink-2 lg:contents">
                  <span className="lg:text-right lg:text-ink">
                    <span className="lg:sr-only">Days left: </span>
                    <span className="font-medium text-ink">{rec.days_of_stock >= horizon ? `${horizon}+` : rec.days_of_stock}</span>
                    <span className="sr-only"> days</span>
                  </span>
                  <span className="lg:text-ink">
                    <span className="lg:sr-only">Runs out: </span>
                    {rec.stockout_date ? fmtDay(rec.stockout_date) : <span className="text-ink-2">after {fmtDay(addDays(origin, horizon))}</span>}
                  </span>
                  <span className="lg:text-right">
                    <span className="lg:sr-only">Order: </span>
                    <span className={`font-semibold ${rec.order_quantity > 0 ? "text-ink" : "text-ink-2"}`} data-testid="order-qty">
                      {fmtInt(rec.order_quantity)}
                    </span>
                    <span className="lg:sr-only"> units</span>
                  </span>
                  <span className="lg:text-right lg:text-xs">
                    <span className="lg:hidden">On hand {fmtInt(row.on_hand)}, on order {fmtInt(rec.on_order)}</span>
                    <span className="max-lg:hidden">
                      <span className="sr-only">Simulated stock: on hand </span>
                      {fmtInt(row.on_hand)} + {fmtInt(rec.on_order)}
                      <span className="sr-only"> on order</span>
                    </span>
                  </span>
                </span>
              </li>
            ))}
          </ol>
          <p className="mt-3 text-xs text-ink-2">
            Stock on hand and on order are simulated: they are where a {simDays}-day replay of {modelLabel(meta.forecast.model)}{" "}
            orders on actual sales ended ({fmtDateShort(meta.backtest.simulation.start)} to{" "}
            {fmtDateShort(meta.backtest.simulation.end)}). Sales may understate demand when stockouts occur.
          </p>
        </>
      )}
      {filtered && shown.length > 0 && (
        <div className="mt-4">
          <Button variant="quiet" onClick={reset}>
            Reset all filters
          </Button>
        </div>
      )}
    </div>
  );
}
