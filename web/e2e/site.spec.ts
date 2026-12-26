import { readFileSync } from "node:fs";
import path from "node:path";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

// Expected values come from the exported JSON, never typed in.
const data = (f: string) => JSON.parse(readFileSync(path.join(__dirname, "..", "public", "data", f), "utf8"));
const overview = data("overview.json");
const meta = data("metadata.json");
const counts = overview.status_counts as Record<string, number>;
const total = overview.series.length as number;

const rows = (page: Page) => page.getByTestId("product-row");

async function firstProduct(page: Page): Promise<{ id: string; order: string }> {
  const row = rows(page).first();
  return {
    id: (await row.getByTestId("product-link").textContent())!.trim(),
    order: (await row.getByTestId("order-qty").textContent())!.trim(),
  };
}

test.describe("overview", () => {
  test("summary counts only Critical and At risk as needing attention", async ({ page }) => {
    await page.goto("./");
    const attention = counts.critical + counts.at_risk;
    await expect(page.getByTestId("summary")).toHaveText(
      `${attention} of ${total} products need attention: ${counts.critical} critical and ${counts.at_risk} at risk.`,
    );
    await expect(rows(page)).toHaveCount(total);
    await expect(page.getByTestId("demo-banner")).toContainText("Historical demo: data to 22 May 2016");
  });

  test("status filter, search and empty state", async ({ page }) => {
    await page.goto("./");
    await page.getByTestId("filter-status").selectOption("critical");
    await expect(rows(page)).toHaveCount(counts.critical);
    for (const s of await rows(page).evaluateAll((els) => els.map((e) => e.getAttribute("data-status")))) expect(s).toBe("critical");
    await expect(page).toHaveURL(/status=critical/);

    await page.getByTestId("filter-status").selectOption("");
    await page.getByTestId("search").fill("foods_3");
    const ids = await rows(page).getByTestId("product-link").allTextContents();
    expect(ids.length).toBeGreaterThan(0);
    for (const id of ids) expect(id).toContain("FOODS_3");

    await page.getByTestId("search").fill("NO_SUCH_ITEM");
    await expect(page.getByTestId("empty-state")).toBeVisible();
    await page.getByRole("button", { name: "Clear filters" }).click();
    await expect(rows(page)).toHaveCount(total);
  });

  test("status is recalculated in the browser when the lead time changes", async ({ page }) => {
    await page.goto("./");
    const at7 = Number(await page.getByTestId("count-critical").textContent());
    expect(at7).toBe(counts.critical);
    await page.getByTestId("lead-time").selectOption("21");
    await expect(page).toHaveURL(/lt=21/);
    // The runway does not depend on the lead time, so a longer lead time can only add Critical products.
    await expect.poll(async () => Number(await page.getByTestId("count-critical").textContent())).toBeGreaterThan(at7);
  });

  test("opening a product shows the same order as the list", async ({ page }) => {
    await page.goto("./");
    const { id, order } = await firstProduct(page);
    await rows(page).first().getByTestId("product-link").click();
    await expect(page).toHaveURL(new RegExp(`/product/${id}/`));
    await expect(page.getByRole("heading", { level: 1 })).toHaveText(id);
    await expect(page.getByTestId("order-headline")).toContainText(`Order ${order} units`);
    await expect(page.getByTestId("reason")).toBeVisible();
  });
});

test.describe("shared URLs", () => {
  test("overview filters and sort come from the URL", async ({ page }) => {
    await page.goto("./?status=at_risk&sort=order");
    await expect(page.getByTestId("filter-status")).toHaveValue("at_risk");
    await expect(page.getByTestId("sort")).toHaveValue("order");
    await expect(rows(page)).toHaveCount(counts.at_risk);
    const orders = (await rows(page).getByTestId("order-qty").allTextContents()).map((t) => Number(t.replace(/,/g, "")));
    expect(orders).toEqual([...orders].sort((a, b) => b - a));
  });

  test("simulator inputs come from the URL", async ({ page }) => {
    const id = overview.series[5].series_id as string;
    await page.goto(`./simulator/?id=${id}&oh=500&lt=3&sl=0.9`);
    await expect(page.getByTestId("sim-product")).toHaveValue(id);
    await expect(page.getByTestId("sim-on-hand")).toHaveValue("500");
    await expect(page.getByTestId("sim-lead-time-value")).toHaveText("3 days");
    await expect(page.getByTestId("sim-sl-0.9")).toBeChecked();
    await expect(page.getByTestId("order-headline")).toBeVisible();
  });

  test("unknown pages and products show the not-found page", async ({ page }) => {
    for (const url of ["./no-such-page/", "./product/NOT_A_PRODUCT/"]) {
      await page.goto(url);
      await expect(page.getByRole("heading", { name: "This page does not exist" })).toBeVisible();
    }
  });
});

test.describe("simulator", () => {
  test("changing inputs updates the order instantly; reset restores", async ({ page }) => {
    await page.goto("./simulator/");
    await expect(page.getByTestId("order-headline")).toBeVisible();
    const before = await page.getByTestId("calc-order").textContent();

    await page.getByTestId("sim-on-hand").fill("100000");
    await expect(page.getByTestId("order-headline")).toHaveText("No order needed");
    await expect(page.getByTestId("status")).toContainText("Healthy");
    await expect(page).toHaveURL(/oh=100000/);

    await page.getByTestId("sim-on-hand").fill("0");
    await page.getByTestId("sim-lead-time").focus();
    await page.keyboard.press("End");
    await expect(page.getByTestId("sim-lead-time-value")).toHaveText(`${meta.policy.lead_time_range_days[1]} days`);
    await expect(page.getByTestId("calculation")).toContainText(`${meta.policy.lead_time_range_days[1]} + ${meta.policy.review_period_days}`);

    await page.getByTestId("sim-on-hand").fill("-5");
    await expect(page.getByTestId("sim-invalid")).toBeVisible();

    await page.getByTestId("sim-reset").click();
    await expect(page.getByTestId("calc-order")).toHaveText(before!);
    await expect(page).toHaveURL(/\/simulator\/$/);
  });
});

test.describe("theme", () => {
  test("switching theme applies and persists", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "light" });
    await page.goto("./");
    const html = page.locator("html");
    await expect(html).toHaveAttribute("data-theme", "light");
    await page.getByTestId("theme-toggle").click();
    await expect(html).toHaveAttribute("data-theme", "dark");
    const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    expect(bg).toBe("rgb(15, 21, 19)");
    await page.reload();
    await expect(html).toHaveAttribute("data-theme", "dark");
  });
});

test.describe("mobile @mobile", () => {
  test("menu opens, navigates and closes @mobile", async ({ page, isMobile }) => {
    test.skip(!isMobile, "mobile project only");
    await page.goto("./");
    const menu = page.getByTestId("menu-button");
    await expect(menu).toBeVisible();
    await expect(page.getByRole("link", { name: "Results", exact: true })).toBeHidden();
    await menu.click();
    await expect(menu).toHaveAttribute("aria-expanded", "true");
    await page.getByRole("link", { name: "Results", exact: true }).click();
    await expect(page).toHaveURL(/\/results\/$/);
    await expect(page.getByTestId("menu-button")).toHaveAttribute("aria-expanded", "false");
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });

  test("filters fold away on phones @mobile", async ({ page, isMobile }) => {
    test.skip(!isMobile, "mobile project only");
    await page.goto("./");
    await expect(page.getByTestId("filter-store")).toBeHidden();
    await page.getByTestId("filters-toggle").click();
    await page.getByTestId("filter-store").selectOption({ index: 1 });
    await expect(page).toHaveURL(/store=/);
    await expect(rows(page).first()).toBeVisible();
  });
});

test.describe("readability fixes", () => {
  test("stock on order arriving on day 1 is marked inside the runway with its quantity", async ({ page }) => {
    type Arrival = { quantity: number; arrives: string };
    const day1 = meta.forecast.start as string;
    const row = overview.series.find((r: { on_order_arrivals: Arrival[] }) => r.on_order_arrivals?.some((a) => a.arrives === day1));
    test.skip(!row, "no product has stock arriving on day 1");
    await page.goto(`./product/${row.series_id}/`);
    const marker = page.getByTestId("runway-arrival").first();
    await expect(marker).toBeVisible();
    const qty = row.on_order_arrivals.find((a: Arrival) => a.arrives === day1).quantity;
    await expect(marker).toContainText(`+${qty}`);
    const bar = await page.getByTestId("runway-detail").boundingBox();
    const box = await marker.boundingBox();
    expect(box!.x).toBeGreaterThanOrEqual(bar!.x); // inside the bar, not hidden on its left edge
  });

  test("phone accuracy table fits without sideways scrolling @mobile", async ({ page, isMobile }) => {
    test.skip(!isMobile, "mobile project only");
    await page.goto("./results/");
    const table = page.getByTestId("accuracy-table");
    await table.scrollIntoViewIfNeeded();
    const fits = await table.evaluate((t) => {
      const box = t.parentElement!;
      return box.scrollWidth <= box.clientWidth + 1 && t.getBoundingClientRect().right <= window.innerWidth;
    });
    expect(fits).toBe(true);
    await expect(table.getByRole("rowheader", { name: /XGBoost/ })).toBeVisible();
    await expect(table.locator('td[data-label="RMSSE, 4–6"]').first()).toBeVisible();
  });
});

test.describe("live check (Phase 7)", () => {
  const lc = data("live_check.json");

  test("overview headline reports both tests from the data, with their limits", async ({ page }) => {
    await page.goto("./");
    const inv = data("inventory.json");
    const at = (m: string) =>
      inv.tradeoff.find((r: { model: string; service_level: number; lead_time_days: number }) =>
        r.model === m && r.service_level === inv.settings.service_level && r.lead_time_days === inv.settings.lead_time_days);
    const cut = Math.round(100 * Math.abs(at(meta.forecast.model).avg_stock_units / at(meta.forecast.best_baseline).avg_stock_units - 1));
    await expect(page.getByTestId("test-backtest")).toContainText(`about ${cut}%`);
    await expect(page.getByTestId("test-backtest")).toContainText("not proven");
    const so = (m: string) => lc.stockouts.overall.find((r: { model: string }) => r.model === m).products_ran_out;
    await expect(page.getByTestId("test-live")).toContainText(`${so(meta.forecast.model)} against ${so(meta.forecast.best_baseline)} of ${lc.n_products}`);
    await expect(page.getByTestId("test-live")).toContainText("Both differences are small");
    const r = (m: string) => lc.primary.overall.find((x: { model: string }) => x.model === m).rmsse;
    const contrast = (r(meta.forecast.model) < r(meta.forecast.best_baseline)) === (so(meta.forecast.model) > so(meta.forecast.best_baseline));
    await expect(page.getByTestId("test-live")).toContainText(contrast ? "), but " : "), and ");
  });
  const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

  test("shows the live result from live_check.json with its provenance and caveats", async ({ page }) => {
    await page.goto("./results/");
    const sec = page.getByTestId("live-check");
    await expect(sec.getByRole("heading", { name: "How did the forecasts do?" })).toBeVisible();
    await expect(sec).toContainText("was published here before the actual sales were seen");
    await expect(sec).toContainText(lc.provenance.baseline_tag);
    await expect(sec).toContainText("Walmart's actual shelves");
    await expect(sec).toContainText("secondary check");
    const xgb = lc.primary.overall.find((r: { model: string }) => r.model === meta.forecast.model);
    const table = page.getByTestId("live-compare-table");
    await expect(table).toContainText(pct(xgb.wape));
    await expect(table).toContainText(xgb.rmsse.toFixed(3));
    const so = lc.stockouts.overall.find((r: { model: string }) => r.model === meta.forecast.model);
    await expect(page.getByTestId("live-stockout-table")).toContainText(`${so.products_ran_out} of ${so.n_products}`);
  });

  test("publishes no daily series in live_check.json", async () => {
    const walk = (o: unknown): boolean =>
      Array.isArray(o) ? o.some((v) => typeof v === "number") || o.some(walk) : o !== null && typeof o === "object" ? Object.values(o).some(walk) : false;
    expect(walk(lc)).toBe(false);
    expect(lc.actuals_source.included).toBe(false);
  });
});

test.describe("your data (bulk upload)", () => {
  // Made-up test files: every product sells 3 units a day for 100 days.
  const day = (i: number) => new Date(Date.UTC(2024, 0, 1 + i)).toISOString().slice(0, 10);
  const ids = Array.from({ length: 150 }, (_, i) => `ITEM_${String(i).padStart(3, "0")}`);
  const file = (name: string, text: string) => ({ name, mimeType: "text/csv", buffer: Buffer.from(text) });
  const sales = file("sales.csv", "product_id,date,units_sold\n" + ids.flatMap((id) => Array.from({ length: 100 }, (_, i) => `${id},${day(i)},3`)).join("\n"));
  const stock = file("stock.csv", "product_id,on_hand\n" + ids.map((id, i) => `${id},${i === 149 ? 0 : 100}`).join("\n"));

  test("uploads many products at once, orders urgent first, and sends nothing @mobile", async ({ page, isMobile }) => {
    await page.goto("./bulk/", { waitUntil: "networkidle" });
    const requests: string[] = [];
    page.on("request", (r) => !r.url().startsWith("blob:") && requests.push(`${r.method()} ${r.url()}`));
    await page.getByTestId("sales-file").setInputFiles(sales);
    await page.getByTestId("stock-file").setInputFiles(stock);
    await page.getByTestId("run").click();
    const table = page.getByTestId("bulk-table");
    await expect(page.getByRole("heading", { name: "3. Order list for 150 products" })).toBeVisible();
    // Steady 3 a day: 14 days (lead time 7 + review 7) = 42 units for an empty shelf.
    const first = table.locator("tbody tr").first();
    await expect(first).toContainText("ITEM_149");
    await expect(first).toContainText("42");
    await expect(page.getByTestId("bulk-count-critical")).toHaveText("1");
    await expect(page.getByTestId("bulk-page")).toHaveText("Page 1 of 2");
    await page.getByTestId("bulk-next").click();
    await expect(table.locator("tbody tr")).toHaveCount(50);
    await page.getByTestId("bulk-search").fill("item_149");
    await expect(table.locator("tbody tr")).toHaveCount(1);
    await page.getByTestId("bulk-lead-time").selectOption("14");
    await expect(table.locator("tbody tr").first()).toContainText("63");
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    const accessibility = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
    expect(accessibility.violations).toEqual([]);
    if (!isMobile) {
      const saved = page.waitForEvent("download");
      await page.getByTestId("bulk-download").click();
      const csv = readFileSync(await (await saved).path(), "utf8");
      expect(csv.split("\r\n")[1]).toContain("ITEM_149,Critical,63,0");
    }
    expect(requests).toEqual([]);
  });

  test("a wrong date format is reported with its row, and no list is shown", async ({ page }) => {
    await page.goto("./bulk/");
    await page.getByTestId("run").click();
    await expect(page.getByTestId("bulk-error")).toHaveText("Choose both files first.");
    await page.getByTestId("sales-file").setInputFiles(file("sales.csv", "product_id,date,units_sold\nA,31/01/2024,3"));
    await page.getByTestId("stock-file").setInputFiles(stock);
    await page.getByTestId("run").click();
    await expect(page.getByTestId("bulk-error")).toContainText('Row 2: date "31/01/2024"');
    await expect(page.getByTestId("bulk-result")).toHaveCount(0);
  });
});

test.describe("keyboard and accessibility", () => {
  test("skip link is the first stop and reaches the content", async ({ page }) => {
    await page.goto("./");
    await page.keyboard.press("Tab");
    const skip = page.getByRole("link", { name: /skip to content/i });
    await expect(skip).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/#main$/);
  });

  const pages = ["./", `./product/${overview.series[0].series_id}/`, "./simulator/", "./bulk/", "./results/", "./method/", "./no-such-page/"];
  for (const theme of ["light", "dark"] as const) {
    for (const url of pages) {
      test(`axe: no WCAG A/AA violations on ${url} (${theme})`, async ({ page }) => {
        await page.emulateMedia({ colorScheme: theme });
        await page.goto(url);
        await page.waitForLoadState("networkidle");
        const result = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
        const summary = result.violations.map((v) => `${v.id}: ${v.nodes.length} × ${v.nodes[0]?.target.join(" ")}`);
        expect(summary).toEqual([]);
      });
    }
  }

  test("static build under the sub-path loads with no failed requests", async ({ page }) => {
    const failed: string[] = [];
    page.on("response", (r) => r.status() >= 400 && failed.push(`${r.status()} ${r.url()}`));
    for (const url of ["./", "./simulator/", "./bulk/", "./results/"]) {
      await page.goto(url);
      await page.waitForLoadState("networkidle");
    }
    expect(failed).toEqual([]);
    expect(new URL(page.url()).pathname.startsWith("/stocksense/")).toBe(true);
  });
});
