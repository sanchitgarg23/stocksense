import { describe, expect, test } from "bun:test";
import cases from "../bulk_cases.json";
import { CsvError, dayNumber, parseCsv, readSales, readStock, toCsv, type Sales } from "./csv";
import { cumulativeQuantiles, errorScale, history, pastErrors, prepare, quantile, recommendAll, weekdayMean, type BulkSettings } from "./engine";

const s = cases.settings as unknown as BulkSettings;
const series = cases.series as unknown as Record<string, { rows: [string, number][]; forecast: number[]; scale: number }>;
const last = dayNumber(cases.last_date)!;
const histories = Object.values(series).map((x) => history(new Map(x.rows.map(([d, v]) => [dayNumber(d)!, v])))!);
const close = (a: number[], b: number[]) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 9));
};

describe("same results as the Python pipeline", () => {
  test("weekday-mean-4 forecast and error scale", () => {
    Object.values(series).forEach((x, i) => {
      close(weekdayMean(histories[i], last, s), x.forecast);
      expect(errorScale(histories[i], last, s)).toBeCloseTo(x.scale, 9);
    });
  });

  test("cumulative error quantiles from past forecasts", () => {
    const errors = pastErrors(histories, last, s);
    expect(errors.map((e) => e.length)).toEqual(cases.samples);
    const q = cumulativeQuantiles(errors, s.quantile_probs);
    for (const [p, values] of Object.entries(cases.cum_quantiles)) close(q[p], values as number[]);
  });

  test("quantile interpolates like numpy", () => {
    expect(quantile([1, 2, 4], 0.75)).toBeCloseTo(3, 12);
    expect(quantile([5], 0.9)).toBe(5);
  });
});

const sales = (ids: string[], days = 100, units = 3): string =>
  "product_id,date,units_sold\n" +
  ids.flatMap((id) => Array.from({ length: days }, (_, i) => `${id},${new Date(Date.UTC(2024, 0, 1 + i)).toISOString().slice(0, 10)},${units}`)).join("\n");

describe("reading files", () => {
  test("quoted fields, CRLF and a BOM", () => {
    expect(parseCsv('\ufeffa,b\r\n"x,1","say ""hi"""\r\n')).toEqual([["a", "b"], ["x,1", 'say "hi"']]);
  });

  test.each([
    ["missing column", "product_id,date\nA,2024-01-01", /units_sold/],
    ["semicolons", "product_id;date;units_sold\nA;2024-01-01;3", /semicolon/],
    ["wrong date format", "product_id,date,units_sold\nA,31/01/2024,3", /Row 2: date/],
    ["impossible date", "product_id,date,units_sold\nA,2024-02-30,3", /Row 2: date/],
    ["negative sales", "product_id,date,units_sold\nA,2024-01-01,-1", /Row 2: units_sold/],
    ["doubled day", "product_id,date,units_sold\nA,2024-01-01,1\nA,2024-01-01,1", /Row 3: A already has a row/],
  ])("sales: %s is rejected with its row", (_, text, message) => {
    expect(() => readSales(text, 10)).toThrow(message as RegExp);
  });

  test("too many products", () => {
    expect(() => readSales(sales(["A", "B", "C"], 1), 2)).toThrow(CsvError);
  });

  test("stock on order needs an arrival date", () => {
    expect(() => readStock("product_id,on_hand,on_order\nA,5,3")).toThrow(/arrives/);
    expect(readStock("product_id,on_hand\nA,5").get("A")).toEqual({ onHand: 5, onOrder: 0, arrives: null });
  });

  test("downloaded CSV cannot run as a spreadsheet formula", () => {
    expect(toCsv([["=1+1", "a,b", -2]])).toBe("'=1+1,\"a,b\",-2\r\n");
  });
});

describe("orders from uploaded files", () => {
  const policy = { leadTime: 7, serviceLevel: 0.95, reviewPeriod: 7, maxDays: 28, tolerance: 1e-9, boundLevel: 0.95 };

  test("steady sales: order covers lead time plus review period, urgent first", () => {
    const p = prepare(readSales(sales(["A", "B"]), 10), readStock("product_id,on_hand\nA,100\nB,0"), s);
    const rows = recommendAll(p, policy);
    expect(rows.map((r) => r.id)).toEqual(["B", "A"]);
    expect(rows[0].rec).toMatchObject({ status: "critical", order_quantity: 42, days_of_stock: 0 });
    expect(rows[1].rec).toMatchObject({ status: "healthy", order_quantity: 0 });
  });

  test("products that cannot be forecast are listed with the reason", () => {
    const files: Sales = readSales(sales(["A", "B"]) + "\n" + sales(["NEW"], 10).split("\n").slice(1).join("\n").replaceAll("2024-01", "2024-03"), 10);
    const p = prepare(files, readStock("product_id,on_hand,on_order,arrives\nA,1,,\nB,1,5,2024-01-02\nGHOST,1,,"), s);
    expect(p.products.map((x) => x.id)).toEqual(["A"]);
    expect(Object.fromEntries(p.skipped.map((x) => [x.id, x.reason.split(" (")[0]]))).toEqual({
      NEW: `Less than ${s.min_history_days} days of history`,
      B: "Arrival date is not after the last sales date",
      GHOST: "Not in the sales file",
    });
  });

  test("short history for every product is an error, not an empty list", () => {
    expect(() => prepare(readSales(sales(["A"], 30), 10), readStock("product_id,on_hand\nA,1"), s)).toThrow(/enough data/);
  });
});
