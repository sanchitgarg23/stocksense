"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Button, Field, NumberInput, Select } from "@/components/Controls";
import { Recommendation } from "@/components/Recommendation";
import { fmtDay, fmtPct, plural } from "@/lib/format";
import { dataUrl } from "@/lib/paths";
import { addDays, arrivalDays } from "@/lib/reorder";
import { evaluate } from "@/lib/status";
import type { Metadata, SeriesFile } from "@/lib/types";
import { useUrlState } from "@/lib/useUrlState";

type Load = { kind: "loading" } | { kind: "error"; message: string } | { kind: "missing" } | { kind: "ready"; series: SeriesFile };

interface Product {
  id: string;
  store: string;
  cat: string;
}

/** Whole number >= 0, or null when the text is not one. */
function parseCount(s: string): number | null {
  if (!/^\d{1,7}$/.test(s.trim())) return null;
  return Number.parseInt(s, 10);
}

export function SimulatorClient({ meta, products, defaultId }: { meta: Metadata; products: Product[]; defaultId: string }) {
  const horizon = meta.forecast.horizon_days;
  const origin = meta.forecast.origin;
  const [ltMin, ltMax] = meta.policy.lead_time_range_days;
  // Empty stock values mean "use the product's simulated stock".
  const defaults = {
    id: defaultId,
    oh: "",
    oo: "",
    od: "",
    lt: String(meta.policy.default_lead_time_days),
    sl: String(meta.policy.default_service_level),
  };
  const { state, ready, set } = useUrlState(defaults);
  const [load, setLoad] = useState<Load>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);
  const known = products.some((p) => p.id === state.id);

  useEffect(() => {
    if (!ready) return;
    if (!known) {
      setLoad({ kind: "missing" });
      return;
    }
    let cancelled = false;
    setLoad({ kind: "loading" });
    fetch(dataUrl(`series/${state.id}.json`))
      .then((r) => {
        if (!r.ok) throw new Error(`The server answered ${r.status}.`);
        return r.json() as Promise<SeriesFile>;
      })
      .then((series) => !cancelled && setLoad({ kind: "ready", series }))
      .catch((e: unknown) => !cancelled && setLoad({ kind: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      cancelled = true;
    };
  }, [ready, known, state.id, attempt]);

  const series = load.kind === "ready" ? load.series : null;
  const stockDefaults = useMemo(() => {
    if (!series) return null;
    const arr = arrivalDays(origin, series.stock.on_order);
    return {
      oh: String(series.stock.on_hand),
      oo: String(arr.reduce((a, o) => a + o.quantity, 0)),
      od: String(arr.length ? Math.min(...arr.map((a) => a.day)) : 1),
    };
  }, [series, origin]);

  // Typed text stays local until it is a valid count; only valid values go to the URL.
  const [draft, setDraft] = useState<{ oh?: string; oo?: string }>({});
  useEffect(() => setDraft({}), [state.id]);
  const ohText = draft.oh ?? (state.oh || stockDefaults?.oh || "0");
  const ooText = draft.oo ?? (state.oo || stockDefaults?.oo || "0");
  const typeCount = (key: "oh" | "oo", v: string) => {
    setDraft((d) => ({ ...d, [key]: v }));
    if (parseCount(v) !== null) set({ [key]: v === stockDefaults?.[key] ? "" : String(parseCount(v)) });
  };
  const odText = state.od || stockDefaults?.od || "1";
  const onHand = parseCount(ohText);
  const onOrder = parseCount(ooText);
  const orderDay = Math.min(horizon, Math.max(1, Number.parseInt(odText, 10) || 1));
  const lt = Math.min(ltMax, Math.max(ltMin, Number.parseInt(state.lt, 10) || meta.policy.default_lead_time_days));
  const sl = meta.policy.service_levels.includes(Number(state.sl)) ? Number(state.sl) : meta.policy.default_service_level;
  const arrivals = useMemo(() => (onOrder ? [{ day: orderDay, quantity: onOrder }] : []), [onOrder, orderDay]);

  const rec = useMemo(() => {
    if (!series || onHand === null || onOrder === null) return null;
    return evaluate(meta, series.cat_id, series.forecast.cumulative, series.scale, { onHand, arrivals }, { leadTime: lt, serviceLevel: sl });
  }, [meta, series, onHand, onOrder, arrivals, lt, sl]);

  const resetInputs = useCallback(
    () => {
      setDraft({});
      set({ oh: "", oo: "", od: "", lt: defaults.lt, sl: defaults.sl });
    },
    [set, defaults.lt, defaults.sl],
  );
  const changed = state.oh !== "" || state.oo !== "" || state.od !== "" || state.lt !== defaults.lt || state.sl !== defaults.sl;
  const stores = [...new Set(products.map((p) => p.store))];

  return (
    <div>
      <h1 className="text-xl font-semibold tracking-tight">Order simulator</h1>
      <p className="mt-2 max-w-[46rem] text-base text-ink-2">
        Pick a product and change its stock, lead time or service level. The order, status and runway update as you type,
        using the same formulas as the product list. Starting stock is simulated; forecasts start {fmtDay(addDays(origin, 1))}.
      </p>

      <div className="mt-8 grid gap-x-12 gap-y-8 md:grid-cols-[16rem_minmax(0,1fr)] lg:grid-cols-[19rem_minmax(0,1fr)]">
        <form className="flex flex-col gap-5 md:border-r md:border-rule md:pr-6 lg:pr-10" aria-label="Simulator inputs" onSubmit={(e) => e.preventDefault()}>
          <Field label="Product" htmlFor="s-id">
            <select
              id="s-id"
              value={known ? state.id : ""}
              onChange={(e) => set({ id: e.target.value, oh: "", oo: "", od: "" })}
              className="h-10 w-full rounded border border-rule-strong bg-surface px-2.5 text-sm text-ink hover:border-ink-2"
              data-testid="sim-product"
            >
              {!known && <option value="">Choose a product</option>}
              {stores.map((s) => (
                <optgroup key={s} label={`Store ${s}`}>
                  {products.filter((p) => p.store === s).map((p) => (
                    <option key={p.id} value={p.id}>{p.id}</option>
                  ))}
                </optgroup>
              ))}
            </select>
          </Field>

          <fieldset className="flex flex-col gap-3 border-t border-rule pt-4">
            <legend className="float-left mb-1 text-sm font-medium">Stock (simulated)</legend>
            <Field label="On hand, units" htmlFor="s-oh">
              <NumberInput id="s-oh" value={ohText} min={0} onChange={(v) => typeCount("oh", v)} testId="sim-on-hand"
                describedBy={onHand === null ? "s-oh-err" : undefined} />
            </Field>
            {onHand === null && <p id="s-oh-err" className="-mt-2 text-xs font-medium text-critical">Enter a whole number, 0 or more.</p>}
            <div className="grid grid-cols-2 gap-3">
              <Field label="On order, units" htmlFor="s-oo">
                <NumberInput id="s-oo" value={ooText} min={0} onChange={(v) => typeCount("oo", v)} testId="sim-on-order"
                  describedBy={onOrder === null ? "s-oo-err" : undefined} />
              </Field>
              <Field label="Arrives" htmlFor="s-od">
                <Select id="s-od" value={String(orderDay)} onChange={(v) => set({ od: v })} testId="sim-on-order-day"
                  options={Array.from({ length: horizon }, (_, i) => i + 1).map((d) => ({ value: String(d), label: fmtDay(addDays(origin, d)) }))} />
              </Field>
            </div>
            {onOrder === null && <p id="s-oo-err" className="-mt-2 text-xs font-medium text-critical">Enter a whole number, 0 or more.</p>}
          </fieldset>

          <fieldset className="flex flex-col gap-3 border-t border-rule pt-4">
            <legend className="float-left mb-1 text-sm font-medium">Ordering</legend>
            <div className="flex flex-col gap-1">
              <label htmlFor="s-lt" className="flex justify-between text-xs font-medium text-ink-2">
                <span>Lead time</span>
                <output htmlFor="s-lt" className="text-sm font-semibold text-ink" data-testid="sim-lead-time-value">{plural(lt, "day")}</output>
              </label>
              <input
                id="s-lt"
                type="range"
                min={ltMin}
                max={ltMax}
                step={1}
                value={lt}
                onChange={(e) => set({ lt: e.target.value })}
                className="h-10 w-full accent-[var(--primary)]"
                data-testid="sim-lead-time"
                aria-valuetext={plural(lt, "day")}
              />
              <span className="flex justify-between text-xs text-ink-2" aria-hidden="true">
                <span>{ltMin} day</span>
                <span>{ltMax} days</span>
              </span>
            </div>
            <div role="radiogroup" aria-labelledby="s-sl-label" className="flex flex-col gap-1">
              <span id="s-sl-label" className="text-xs font-medium text-ink-2">Service level</span>
              <div className="grid grid-cols-5 border border-rule-strong">
                {meta.policy.service_levels.map((s, i) => (
                  <label
                    key={s}
                    className={`relative flex h-10 cursor-pointer items-center justify-center text-sm ${i ? "border-l border-rule-strong" : ""} ${
                      s === sl ? "bg-ink font-semibold text-paper" : "bg-surface text-ink hover:bg-track"
                    } has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-[var(--focus)]`}
                  >
                    <input type="radio" name="sl" value={s} checked={s === sl} onChange={() => set({ sl: String(s) })}
                      className="sr-only" data-testid={`sim-sl-${s}`} />
                    {fmtPct(s, 0)}
                  </label>
                ))}
              </div>
              <span className="text-xs text-ink-2">
                The chance that stock covers demand until the next delivery. It is not the fill rate (the share of units
                sold), which is usually higher.
              </span>
            </div>
          </fieldset>

          <div className="flex flex-wrap items-center gap-3 border-t border-rule pt-4">
            <Button onClick={resetInputs} testId="sim-reset">Reset to the product&apos;s values</Button>
            {!changed && <span className="text-xs text-ink-2">Showing the product&apos;s values</span>}
          </div>
        </form>

        <section aria-labelledby="sim-result" aria-busy={load.kind === "loading"} className="min-w-0">
          <h2 id="sim-result" className="sr-only">Result</h2>
          {load.kind === "loading" && (
            <div data-testid="sim-loading">
              <p className="text-sm text-ink-2">Loading {state.id}…</p>
              <div className="mt-4 h-9 w-64 bg-track" />
              <div className="mt-6 h-[92px] w-full bg-track" />
              <div className="mt-6 h-4 w-3/4 bg-track" />
              <div className="mt-2 h-4 w-2/3 bg-track" />
            </div>
          )}
          {load.kind === "error" && (
            <div className="border-l-2 border-critical pl-4" role="alert" data-testid="sim-error">
              <p className="text-base font-medium">The data for {state.id} could not be loaded.</p>
              <p className="mt-1 text-sm text-ink-2">{load.message} Check the connection and try again.</p>
              <div className="mt-3">
                <Button onClick={() => setAttempt((a) => a + 1)}>Try again</Button>
              </div>
            </div>
          )}
          {load.kind === "missing" && (
            <div data-testid="sim-missing">
              <p className="text-base font-medium">There is no product called “{state.id}” in this demo.</p>
              <p className="mt-1 text-sm text-ink-2">Choose one of the {products.length} products from the list.</p>
            </div>
          )}
          {series && (
            <div>
              <p className="text-sm text-ink-2">
                <Link href={`/product/${series.series_id}/`} className="link font-medium" data-testid="sim-product-link">
                  {series.series_id}
                </Link>{" "}
                · {series.cat_id} · store {series.store_id}
              </p>
              <div className="mt-3">
                {rec ? (
                  <Recommendation
                    rec={rec}
                    showSteps
                    ctx={{
                      origin,
                      leadTime: lt,
                      reviewDays: meta.policy.review_period_days,
                      serviceLevel: sl,
                      boundLevel: meta.policy.status_bound_level,
                      scale: series.scale,
                      onHand: onHand ?? 0,
                      arrivals,
                      horizon,
                    }}
                  />
                ) : (
                  <p className="text-base text-ink-2" data-testid="sim-invalid">Fix the highlighted input to see the order.</p>
                )}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
