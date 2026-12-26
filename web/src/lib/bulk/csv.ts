// Reading the visitor's CSV files. Nothing leaves the browser.
// Strict on purpose: a wrong date format or a doubled row would silently give
// wrong orders, so problems are reported with their row numbers instead.

export class CsvError extends Error {}

const MAX_REPORTED = 5;

/** Split CSV text into rows of fields (quoted fields, "" escapes, CRLF, BOM). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  let i = text.charCodeAt(0) === 0xfeff ? 1 : 0;
  for (; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[i + 1] === '"') {
        field += '"';
        i++;
      } else quoted = false;
    } else if (c === '"' && field === "") quoted = true;
    else if (c === ",") {
      row.push(field);
      field = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += c;
  }
  if (quoted) throw new CsvError("A quoted value is never closed.");
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

interface Table {
  rows: string[][];
  col: (name: string) => number;
}

function table(text: string, file: string, required: string[]): Table {
  const rows = parseCsv(text);
  if (rows.length === 0) throw new CsvError(`The ${file} file is empty.`);
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const missing = required.filter((r) => !header.includes(r));
  if (missing.length) {
    const hint = header.length === 1 && header[0].includes(";") ? " It looks semicolon-separated; save it as a comma-separated CSV." : "";
    throw new CsvError(`The ${file} file needs the column${missing.length > 1 ? "s" : ""} ${missing.join(", ")} in its first row.${hint}`);
  }
  return { rows, col: (name) => header.indexOf(name) };
}

/** Day number (days since 1970-01-01) of a YYYY-MM-DD date, or null. */
export function dayNumber(s: string): number | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
  if (!m) return null;
  const t = Date.UTC(+m[1], +m[2] - 1, +m[3]);
  const d = new Date(t);
  return d.getUTCMonth() === +m[2] - 1 && d.getUTCDate() === +m[3] ? t / 86_400_000 : null;
}

export function isoDate(day: number): string {
  return new Date(day * 86_400_000).toISOString().slice(0, 10);
}

function amount(s: string): number | null {
  if (!/^(\d+(\.\d*)?|\.\d+)$/.test(s)) return null;
  const n = Number(s);
  return n <= 1e9 ? n : null;
}

class Problems {
  private list: string[] = [];
  private count = 0;
  add(row: number, message: string) {
    this.count += 1;
    if (this.list.length < MAX_REPORTED) this.list.push(`Row ${row}: ${message}`);
  }
  check(file: string) {
    if (!this.count) return;
    const more = this.count > this.list.length ? ` (and ${this.count - this.list.length} more)` : "";
    throw new CsvError(`Fix the ${file} file. ${this.list.join(" ")}${more}`);
  }
}

/** Units sold per product per day number. */
export type Sales = Map<string, Map<number, number>>;

/** Columns product_id, date (YYYY-MM-DD), units_sold. One row per product per day; a blank units_sold means unknown. */
export function readSales(text: string, maxProducts: number): Sales {
  const t = table(text, "sales", ["product_id", "date", "units_sold"]);
  const [pi, di, ui] = [t.col("product_id"), t.col("date"), t.col("units_sold")];
  const sales: Sales = new Map();
  const seen = new Set<string>();
  const bad = new Problems();
  for (let r = 1; r < t.rows.length; r++) {
    const row = t.rows[r];
    if (row.every((f) => f.trim() === "")) continue;
    const id = (row[pi] ?? "").trim();
    const dateText = (row[di] ?? "").trim();
    const unitsText = (row[ui] ?? "").trim();
    const day = dayNumber(dateText);
    const units = unitsText === "" ? null : amount(unitsText);
    if (!id) bad.add(r + 1, "product_id is empty.");
    else if (day === null) bad.add(r + 1, `date "${dateText}" must look like 2024-03-31.`);
    else if (unitsText !== "" && units === null) bad.add(r + 1, `units_sold "${unitsText}" must be a number of 0 or more.`);
    else {
      const key = `${id}\u0000${day}`;
      if (seen.has(key)) bad.add(r + 1, `${id} already has a row for ${dateText}; keep one total per day.`);
      seen.add(key);
      let days = sales.get(id);
      if (!days) {
        sales.set(id, (days = new Map()));
        if (sales.size > maxProducts) throw new CsvError(`The sales file has more than ${maxProducts} products.`);
      }
      if (units !== null) days.set(day, units);
    }
  }
  bad.check("sales");
  if (sales.size === 0) throw new CsvError("The sales file has no sales rows.");
  return sales;
}

export interface StockRow {
  onHand: number;
  onOrder: number;
  /** Day number the stock on order arrives, or null when nothing is on order. */
  arrives: number | null;
}

/** Columns product_id, on_hand, and optionally on_order with arrives (YYYY-MM-DD). One row per product. */
export function readStock(text: string): Map<string, StockRow> {
  const t = table(text, "stock", ["product_id", "on_hand"]);
  const [pi, hi, oi, ai] = [t.col("product_id"), t.col("on_hand"), t.col("on_order"), t.col("arrives")];
  const stock = new Map<string, StockRow>();
  const bad = new Problems();
  for (let r = 1; r < t.rows.length; r++) {
    const row = t.rows[r];
    if (row.every((f) => f.trim() === "")) continue;
    const id = (row[pi] ?? "").trim();
    const onHand = amount((row[hi] ?? "").trim());
    const onOrderText = oi < 0 ? "" : (row[oi] ?? "").trim();
    const onOrder = onOrderText === "" ? 0 : amount(onOrderText);
    const arrivesText = ai < 0 ? "" : (row[ai] ?? "").trim();
    const arrives = arrivesText === "" ? null : dayNumber(arrivesText);
    if (!id) bad.add(r + 1, "product_id is empty.");
    else if (stock.has(id)) bad.add(r + 1, `${id} appears twice.`);
    else if (onHand === null) bad.add(r + 1, "on_hand must be a number of 0 or more.");
    else if (onOrder === null) bad.add(r + 1, "on_order must be a number of 0 or more.");
    else if (arrivesText !== "" && arrives === null) bad.add(r + 1, `arrives "${arrivesText}" must look like 2024-03-31.`);
    else if (onOrder > 0 && arrives === null) bad.add(r + 1, "on_order needs an arrives date.");
    else stock.set(id, { onHand, onOrder, arrives: onOrder > 0 ? arrives : null });
  }
  bad.check("stock");
  if (stock.size === 0) throw new CsvError("The stock file has no rows.");
  return stock;
}

/** CSV text; values that a spreadsheet would run as a formula are prefixed with '. */
export function toCsv(rows: (string | number)[][]): string {
  const cell = (v: string | number) => {
    let s = String(v);
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return /[",\r\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  return rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
}
