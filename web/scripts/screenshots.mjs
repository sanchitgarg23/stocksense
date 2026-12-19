// Full-page screenshots of every page at 375, 768 and 1440 px, light and dark.
// Usage: node scripts/screenshots.mjs <out-dir> [base-url] [pages, e.g. product,results]
// Needs the static site served, e.g. `node scripts/serve.mjs --base /stocksense --port 4173`.
import { mkdir } from "node:fs/promises";
import path from "node:path";
import { chromium } from "@playwright/test";

const out = process.argv[2] ?? "screenshots";
const base = (process.argv[3] ?? "http://localhost:4173/stocksense").replace(/\/$/, "");

await mkdir(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });

// The product page shown is whichever product the Overview ranks first.
const probe = await browser.newPage();
await probe.goto(`${base}/`, { waitUntil: "networkidle" });
const firstHref = await probe.locator('[data-testid="product-link"]').first().getAttribute("href");
await probe.close();
const productPath = firstHref.replace(new URL(base).pathname, "");

const pages = [
  ["overview", "/"],
  ["product", productPath],
  ["simulator", "/simulator/"],
  ["results", "/results/"],
  ["method", "/method/"],
  ["not-found", "/no-such-page/"],
];
const only = process.argv[4] ? new Set(process.argv[4].split(",")) : null;
if (only) for (let i = pages.length - 1; i >= 0; i--) if (!only.has(pages[i][0])) pages.splice(i, 1);
const widths = [375, 768, 1440];
const themes = ["light", "dark"];

for (const theme of themes) {
  for (const width of widths) {
    const ctx = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme, reducedMotion: "reduce" });
    const page = await ctx.newPage();
    for (const [name, url] of pages) {
      await page.goto(base + url, { waitUntil: "networkidle" });
      await page.evaluate(() => document.fonts.ready);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      const file = path.join(out, `${name}-${width}-${theme}.jpg`);
      await page.screenshot({ path: file, fullPage: true, type: "jpeg", quality: 80 });
      console.log(`${file}${overflow > 0 ? `  SIDEWAYS SCROLL ${overflow}px` : ""}`);
    }
    await ctx.close();
  }
}
await browser.close();
