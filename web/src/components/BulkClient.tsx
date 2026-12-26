"use client";

// "Your data": upload daily sales and current stock for many products at once
// and get an order list. Files are read and processed in this browser only.

import { useId, useMemo, useState } from "react";
import { Button, Field, Select, TextInput } from "@/components/Controls";
import { Table } from "@/components/DataTable";
import { StatusGlyph, StatusMark } from "@/components/StatusMark";
import { CsvError, isoDate, readSales, readStock, toCsv } from "@/lib/bulk/csv";
import { prepare, recommendAll, type BulkRow, type BulkSettings, type Prepared } from "@/lib/bulk/engine";
import { fmtDate, fmtDay, fmtInt, fmtPct, plural } from "@/lib/format";
import { STATUS_LABEL, STATUS_MEANING, STATUS_ORDER } from "@/lib/status";
import type { Metadata, Status } from "@/lib/types";

const SALES_TEMPLATE = [
  ["product_id", "date", "units_sold"],
  ["YOUR_PRODUCT_1", "2024-01-01", 12],
  ["YOUR_PRODUCT_1", "2024-01-02", 0],
  ["YOUR_PRODUCT_2", "2024-01-01", 3],
];
const STOCK_TEMPLATE = [
  ["product_id", "on_hand", "on_order", "arrives"],
  ["YOUR_PRODUCT_1", 40, 0, ""],
  ["YOUR_PRODUCT_2", 5, 24, "2024-04-02"],
];

function download(name: string, rows: (string | number)[][]): void {
  const url = URL.createObjectURL(new Blob([toCsv(rows)], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const SECTION = "mt-10 border-t border-rule pt-6";
const H2 = "text-lg font-semibold";

function FileField({ label, hint, onFile, testId }: { label: string; hint: string; onFile: (f: File | null) => void; testId: string }) {
  const id = useId();
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      <input
        id={id}
        type="file"
        accept=".csv,text/csv"
        onChange={(e) => onFile(e.target.files?.[0] ?? null)}
        className="w-full rounded border border-rule-strong bg-surface p-2 text-sm text-ink file:mr-3 file:rounded file:border file:border-rule-strong file:bg-paper file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-ink"
        data-testid={testId}
        aria-describedby={`${id}-hint`}
      />
      <span id={`${id}-hint`} className="text-xs text-ink-2">
        {hint}
      </span>
    </div>
  );
}

export function BulkClient({ meta, settings }: { meta: Metadata; settings: BulkSettings }) {
  const [salesFile, setSalesFile] = useState<File | null>(null);
  const [stockFile, setStockFile] = useState<File | null>(null);
  const [data, setData] = useState<Prepared | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [lt, setLt] = useState(String(meta.policy.default_lead_time_days));
  const [sl, setSl] = useState(String(meta.policy.default_service_level));
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState<Status | "">("");
  const [page, setPage] = useState(0);
  const [ltMin, ltMax] = meta.policy.lead_time_range_days;

  const rows: BulkRow[] = useMemo(
    () =>
      data
        ? recommendAll(data, {
            leadTime: Number(lt),
            serviceLevel: Number(sl),
            reviewPeriod: meta.policy.review_period_days,
            maxDays: meta.policy.max_protection_days,
            tolerance: meta.policy.rounding_tolerance,
            boundLevel: meta.policy.status_bound_level,
          })
        : [],
    [data, lt, sl, meta],
  );
  const counts = useMemo(() => {
    const c: Record<Status, number> = { critical: 0, at_risk: 0, order: 0, healthy: 0 };
    for (const r of rows) c[r.rec.status] += 1;
    return c;
  }, [rows]);
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => (!status || r.rec.status === status) && (!q || r.id.toLowerCase().includes(q)));
  }, [rows, query, status]);
  const pages = Math.max(1, Math.ceil(shown.length / settings.page_size));
  const current = Math.min(page, pages - 1);
  const horizon = settings.horizon_days;
  const daysLeft = (r: BulkRow) => (r.rec.days_of_stock >= horizon ? `${horizon}+` : String(r.rec.days_of_stock));

  async function run() {
    setError("");
    setData(null);
    if (!salesFile || !stockFile) {
      setError("Choose both files first.");
      return;
    }
    const big = [salesFile, stockFile].find((f) => f.size > settings.max_file_mb * 1024 * 1024);
    if (big) {
      setError(`${big.name} is larger than ${settings.max_file_mb} MB. Keep about a year of sales, or split the products.`);
      return;
    }
    setBusy(true);
    try {
      const [salesText, stockText] = await Promise.all([salesFile.text(), stockFile.text()]);
      await new Promise((resolve) => setTimeout(resolve, 30)); // let "Working" paint before the heavy part
      setData(prepare(readSales(salesText, settings.max_products), readStock(stockText), settings));
      setPage(0);
      setQuery("");
      setStatus("");
    } catch (e) {
      const known = e instanceof CsvError || e instanceof Error;
      setError(known ? (e as Error).message : "The files could not be read.");
    } finally {
      setBusy(false);
    }
  }

  function downloadResults() {
    download(`order-list-${isoDate(data!.lastDay)}.csv`, [
      ["product_id", "status", "order_units", "days_of_stock", "runs_out", "on_hand", "on_order"],
      ...shown.map((r) => [r.id, STATUS_LABEL[r.rec.status], r.rec.order_quantity, daysLeft(r), r.rec.stockout_date ?? "", r.onHand, r.onOrder]),
    ]);
  }

  return (
    <div>
      <h1 className="text-xl font-semibold tracking-tight">Order list from your own data</h1>
      <p className="mt-2 max-w-[48rem] text-base text-ink-2">
        Upload the daily sales and current stock of all your products at once. You get how much of each to order, most urgent
        first. Your files are read in this browser and are not sent anywhere.
      </p>

      <section aria-labelledby="files-h" className={SECTION}>
        <h2 id="files-h" className={H2}>1. Prepare two CSV files</h2>
        <div className="mt-3 grid max-w-[56rem] gap-6 text-sm text-ink-2 sm:grid-cols-2">
          <div>
            <h3 className="font-medium text-ink">Sales: one row per product per day</h3>
            <p className="mt-1">
              <code>product_id, date, units_sold</code>. Dates look like 2024-03-31. Enter 0 for a day with no sales. Each product
              needs at least {settings.min_history_days} days.
            </p>
            <p className="-ml-3.5 mt-1">
              <Button variant="quiet" onClick={() => download("sales-template.csv", SALES_TEMPLATE)} testId="sales-template">
                Download sales template
              </Button>
            </p>
          </div>
          <div>
            <h3 className="font-medium text-ink">Stock: one row per product</h3>
            <p className="mt-1">
              <code>product_id, on_hand, on_order, arrives</code>. Leave the last two empty if nothing is on order. Use the same
              product_id as in the sales file.
            </p>
            <p className="-ml-3.5 mt-1">
              <Button variant="quiet" onClick={() => download("stock-template.csv", STOCK_TEMPLATE)} testId="stock-template">
                Download stock template
              </Button>
            </p>
          </div>
        </div>
      </section>

      <section aria-labelledby="upload-h" className={SECTION}>
        <h2 id="upload-h" className={H2}>2. Choose the files</h2>
        <div className="mt-3 grid max-w-[56rem] gap-4 sm:grid-cols-2">
          <FileField label="Sales file" hint={`CSV, up to ${settings.max_file_mb} MB`} onFile={setSalesFile} testId="sales-file" />
          <FileField label="Stock file" hint={`CSV, up to ${fmtInt(settings.max_products)} products`} onFile={setStockFile} testId="stock-file" />
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button variant="primary" onClick={run} testId="run">
            Get order list
          </Button>
          <span role="status" className="text-sm text-ink-2">
            {busy ? "Working…" : ""}
          </span>
        </div>
        {error && (
          <p role="alert" className="mt-4 max-w-[56rem] border-l-4 pl-3 text-sm" style={{ borderColor: "var(--critical)" }} data-testid="bulk-error">
            {error}
          </p>
        )}
      </section>

      {data && (
        <section aria-labelledby="result-h" className={SECTION} data-testid="bulk-result">
          <h2 id="result-h" className={H2}>
            3. Order list for {plural(rows.length, "product")}
          </h2>
          <p className="mt-2 max-w-[56rem] text-sm text-ink-2">
            Sales up to {fmtDate(isoDate(data.lastDay))}. Forecasts use the average of the last {settings.weeks} same weekdays, not
            the XGBoost model, and have not been tested on your data. Sales may understate demand if you ran out of stock. Orders
            are placed every {meta.policy.review_period_days} days.
          </p>
          {(data.missingDays > 0 || data.errorSamples < settings.min_error_samples) && (
            <ul className="mt-3 max-w-[56rem] space-y-1 border-l-4 pl-3 text-sm" style={{ borderColor: "var(--at-risk)" }} data-testid="bulk-warnings">
              {data.missingDays > 0 && (
                <li>
                  {plural(data.missingDays, "product-day")} had no sales row and were skipped. If nothing was sold on those days, add
                  them as 0, or the forecast will be too high.
                </li>
              )}
              {data.errorSamples < settings.min_error_samples && (
                <li>
                  The safety margin rests on only {plural(data.errorSamples, "past forecast")}. Treat it as rough; more history or
                  more products makes it steadier.
                </li>
              )}
            </ul>
          )}

          <ul className="mt-4 flex flex-wrap gap-x-6 gap-y-2 text-sm">
            {STATUS_ORDER.map((s) => (
              <li key={s} className="inline-flex items-center gap-2" title={STATUS_MEANING[s]}>
                <StatusGlyph status={s} />
                {STATUS_LABEL[s]}
                <strong className="text-base" data-testid={`bulk-count-${s}`}>
                  {fmtInt(counts[s])}
                </strong>
              </li>
            ))}
          </ul>

          <div className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-4">
            <Field label="Search product ID" htmlFor="b-q">
              <TextInput id="b-q" value={query} onChange={(v) => { setQuery(v); setPage(0); }} testId="bulk-search" />
            </Field>
            <Field label="Status" htmlFor="b-status">
              <Select id="b-status" value={status} onChange={(v) => { setStatus(v as Status | ""); setPage(0); }} testId="bulk-status"
                options={[{ value: "", label: "All statuses" }, ...STATUS_ORDER.map((s) => ({ value: s, label: STATUS_LABEL[s] }))]} />
            </Field>
            <Field label="Lead time" htmlFor="b-lt">
              <Select id="b-lt" value={lt} onChange={setLt} testId="bulk-lead-time"
                options={Array.from({ length: ltMax - ltMin + 1 }, (_, i) => ltMin + i).map((d) => ({ value: String(d), label: plural(d, "day") }))} />
            </Field>
            <Field label="Service level" htmlFor="b-sl">
              <Select id="b-sl" value={sl} onChange={setSl} testId="bulk-service-level"
                options={meta.policy.service_levels.map((s) => ({ value: String(s), label: fmtPct(s, 0) }))} />
            </Field>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-ink-2" aria-live="polite" data-testid="bulk-shown">
              {plural(shown.length, "product")}, most urgent first
            </p>
            <Button onClick={downloadResults} testId="bulk-download">
              Download as CSV
            </Button>
          </div>

          <div className="mt-2 overflow-x-auto">
            <Table
              caption="Recommended orders, most urgent first"
              columns={["Product", "Status", "Order, units", "Days of stock", "Runs out", "On hand", "On order"]}
              rows={shown.slice(current * settings.page_size, (current + 1) * settings.page_size).map((r) => [
                <span key="id" className="break-all font-medium">{r.id}</span>,
                <StatusMark key="s" status={r.rec.status} />,
                <strong key="q">{fmtInt(r.rec.order_quantity)}</strong>,
                daysLeft(r),
                r.rec.stockout_date ? fmtDay(r.rec.stockout_date) : "–",
                fmtInt(r.onHand),
                fmtInt(r.onOrder),
              ])}
              testId="bulk-table"
              stackOnPhone
            />
          </div>

          {pages > 1 && (
            <div className="mt-3 flex items-center gap-3 text-sm">
              <Button onClick={() => setPage(Math.max(0, current - 1))} testId="bulk-prev">
                Previous
              </Button>
              <span data-testid="bulk-page">
                Page {current + 1} of {pages}
              </span>
              <Button onClick={() => setPage(Math.min(pages - 1, current + 1))} testId="bulk-next">
                Next
              </Button>
            </div>
          )}

          {data.skipped.length > 0 && (
            <details className="mt-4 text-sm" data-testid="bulk-skipped">
              <summary className="cursor-pointer text-primary underline underline-offset-4">
                {plural(data.skipped.length, "product")} left out, and why
              </summary>
              <ul className="mt-2 max-h-64 overflow-auto border-y border-rule py-2 text-ink-2">
                {data.skipped.slice(0, settings.page_size).map((x) => (
                  <li key={x.id} className="break-all">
                    {x.id}: {x.reason}
                  </li>
                ))}
                {data.skipped.length > settings.page_size && <li>…and {fmtInt(data.skipped.length - settings.page_size)} more.</li>}
              </ul>
            </details>
          )}
        </section>
      )}
    </div>
  );
}
