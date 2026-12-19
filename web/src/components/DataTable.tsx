import type { ReactNode } from "react";

/** The text alternative for a chart: a table inside a disclosure. */
export function DataTable({
  summary,
  caption,
  columns,
  rows,
  open = false,
}: {
  summary: string;
  caption: string;
  columns: string[];
  rows: ReactNode[][];
  open?: boolean;
}) {
  return (
    <details className="group mt-3" open={open}>
      <summary className="inline-flex cursor-pointer items-center gap-1.5 text-sm text-primary underline underline-offset-4">
        <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true" className="transition-transform group-open:rotate-90 motion-reduce:transition-none">
          <path d="M3 1.5 7 5 3 8.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
        </svg>
        {summary}
      </summary>
      <div className="mt-2 max-h-[28rem] overflow-auto border-y border-rule">
        <Table caption={caption} columns={columns} rows={rows} />
      </div>
    </details>
  );
}

/** A plain ledger table: right-aligned numbers, thin rules, no boxes. */
export function Table({
  caption,
  columns,
  rows,
  highlight,
  captionVisible = false,
  testId,
  stackOnPhone = false,
}: {
  caption: string;
  columns: string[];
  rows: ReactNode[][];
  highlight?: (i: number) => boolean;
  captionVisible?: boolean;
  testId?: string;
  /** Below 640px, show each row as a block of "column: value" lines instead of a wide table. */
  stackOnPhone?: boolean;
}) {
  // Stacked rows use display:block, which drops native table semantics, so the ARIA roles restore them.
  const s = stackOnPhone;
  return (
    <table className={`w-full border-collapse text-sm ${s ? "max-sm:block" : ""}`} data-testid={testId} role={s ? "table" : undefined}>
      <caption className={captionVisible ? "mb-2 text-left text-sm font-medium text-ink" : "sr-only"}>{caption}</caption>
      <thead className={s ? "max-sm:sr-only" : undefined} role={s ? "rowgroup" : undefined}>
        <tr role={s ? "row" : undefined}>
          {columns.map((c, i) => (
            <th
              key={c}
              scope="col"
              role={s ? "columnheader" : undefined}
              className={`border-b border-rule-strong px-2 py-1.5 text-xs font-medium text-ink-2 ${i === 0 ? "text-left" : "text-right"}`}
            >
              {c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody className={s ? "max-sm:block" : undefined} role={s ? "rowgroup" : undefined}>
        {rows.map((r, i) => (
          <tr
            key={i}
            role={s ? "row" : undefined}
            className={`border-b border-rule ${highlight?.(i) ? "font-medium text-ink" : ""} ${s ? "max-sm:block max-sm:py-2" : ""}`}
          >
            {r.map((cell, j) =>
              j === 0 ? (
                <th
                  key={j}
                  scope="row"
                  role={s ? "rowheader" : undefined}
                  className={`px-2 py-1.5 text-left font-normal ${s ? "max-sm:block max-sm:px-0 max-sm:pb-1 max-sm:font-medium" : ""}`}
                >
                  {cell}
                </th>
              ) : (
                <td
                  key={j}
                  role={s ? "cell" : undefined}
                  data-label={columns[j]}
                  className={`px-2 py-1.5 text-right ${
                    s
                      ? "max-sm:flex max-sm:justify-between max-sm:gap-4 max-sm:px-0 max-sm:py-0.5 max-sm:before:text-left max-sm:before:font-normal max-sm:before:text-ink-2 max-sm:before:content-[attr(data-label)]"
                      : ""
                  }`}
                >
                  {cell}
                </td>
              ),
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
