// Lighthouse scores for every page of the static build, mobile and desktop.
// Usage: node scripts/lighthouse.mjs [base-url] [out.json]
// Needs the site served, e.g. `node scripts/serve.mjs --base /stocksense --port 4173`.
// Scores are written as measured; nothing is rounded up or filtered.
import { writeFile } from "node:fs/promises";
import * as chromeLauncher from "chrome-launcher";
import lighthouse from "lighthouse";
import desktopConfig from "lighthouse/core/config/desktop-config.js";

const base = (process.argv[2] ?? "http://localhost:4173/stocksense").replace(/\/$/, "");
const outFile = process.argv[3];

const overview = await (await fetch(`${base}/data/overview.json`)).json();
const pages = {
  overview: "/",
  product: `/product/${overview.series[0].series_id}/`,
  simulator: "/simulator/",
  results: "/results/",
  method: "/method/",
};
const categories = ["performance", "accessibility", "best-practices", "seo"];

const chrome = await chromeLauncher.launch({ chromeFlags: ["--headless=new", "--no-first-run"] });
const results = [];
try {
  for (const formFactor of ["mobile", "desktop"]) {
    for (const [name, path] of Object.entries(pages)) {
      const flags = { port: chrome.port, output: "json", logLevel: "error", onlyCategories: categories };
      const run = await lighthouse(base + path, flags, formFactor === "desktop" ? desktopConfig : undefined);
      const lhr = run.lhr;
      const row = { page: name, formFactor };
      for (const c of categories) row[c] = Math.round((lhr.categories[c]?.score ?? 0) * 100);
      row.lcp_ms = Math.round(lhr.audits["largest-contentful-paint"].numericValue);
      row.cls = Number(lhr.audits["cumulative-layout-shift"].numericValue.toFixed(3));
      row.tbt_ms = Math.round(lhr.audits["total-blocking-time"].numericValue);
      if (lhr.runtimeError) row.error = lhr.runtimeError.message;
      results.push(row);
      console.log(JSON.stringify(row));
    }
  }
} finally {
  await chrome.kill();
}
if (outFile) {
  await writeFile(outFile, `${JSON.stringify({ base, lighthouse: (await import("lighthouse/package.json", { with: { type: "json" } })).default.version, results }, null, 2)}\n`);
}
const low = results.filter((r) => r.performance < 90 || r.accessibility < 90);
console.log(low.length ? `Below 90: ${low.map((r) => `${r.page}/${r.formFactor}`).join(", ")}` : "All pages 90+ for performance and accessibility.");
