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
}: {
  caption: string;
  columns: string[];
  rows: ReactNode[][];
  highlight?: (i: number) => boolean;
  captionVisible?: boolean;
  testId?: string;
}) {
  return (
    <table className="w-full border-collapse text-sm" data-testid={testId}>
      <caption className={captionVisible ? "mb-2 text-left text-sm font-medium text-ink" : "sr-only"}>{caption}</caption>
      <thead>
        <tr>
          {columns.map((c, i) => (
            <th
              key={c}
              scope="col"
              className={`border-b border-rule-strong px-2 py-1.5 text-xs font-medium text-ink-2 ${i === 0 ? "text-left" : "text-right"}`}
            >
              {c}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr key={i} className={`border-b border-rule ${highlight?.(i) ? "font-medium text-ink" : ""}`}>
            {r.map((cell, j) =>
              j === 0 ? (
                <th key={j} scope="row" className="px-2 py-1.5 text-left font-normal">
                  {cell}
                </th>
              ) : (
                <td key={j} className="px-2 py-1.5 text-right">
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
