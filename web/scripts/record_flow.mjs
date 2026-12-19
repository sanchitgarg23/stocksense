// Records the Overview -> Product -> Simulator flow and converts it to a GIF.
// Usage: node scripts/record_flow.mjs <out.gif> [base-url]   (needs ffmpeg and the site served)
// Frames come from Chrome's own screencast (no extra downloads); ffmpeg turns them into a GIF.
import { execFileSync } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { chromium } from "@playwright/test";

const out = path.resolve(process.argv[2] ?? "flow.gif");
const base = (process.argv[3] ?? "http://localhost:4173/stocksense").replace(/\/$/, "");
const size = { width: 1100, height: 700 };
const dir = await mkdtemp(path.join(tmpdir(), "flow-"));

const browser = await chromium.launch({ channel: "chrome" });
const ctx = await browser.newContext({ viewport: size, colorScheme: "light", deviceScaleFactor: 1 });
const page = await ctx.newPage();
const frames = [];
const cdp = await ctx.newCDPSession(page);
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  frames.push({ data, t: metadata.timestamp });
  await cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 85, maxWidth: size.width, maxHeight: size.height });
const pause = (ms) => page.waitForTimeout(ms);
const glide = async (y, steps = 12) => {
  for (let i = 0; i < steps; i++) {
    await page.mouse.wheel(0, y / steps);
    await pause(60);
  }
};

// Overview: the summary, then the ranked list.
await page.goto(`${base}/`, { waitUntil: "networkidle" });
await pause(3500);
await glide(420);
await pause(2500);
await glide(-420);
await pause(800);

// Product: open the first product, read the order and its reason, see the chart.
await page.getByTestId("product-link").first().hover();
await pause(600);
await page.getByTestId("product-link").first().click();
await page.waitForLoadState("networkidle");
await pause(3500);
await glide(650, 16);
await pause(3000);
await glide(-650, 10);
await pause(600);

// Simulator: change stock, lead time and service level, then reset.
await page.getByTestId("open-simulator").click();
await page.waitForLoadState("networkidle");
await pause(2000);
const onHand = page.getByTestId("sim-on-hand");
await onHand.click({ clickCount: 3 });
await onHand.pressSequentially("40", { delay: 250 });
await pause(2000);
await page.getByTestId("sim-lead-time").focus();
for (let i = 0; i < 7; i++) {
  await page.keyboard.press("ArrowRight");
  await pause(250);
}
await pause(1800);
await page.getByTestId("sim-sl-0.98").check({ force: true });
await pause(2200);
await page.getByTestId("sim-reset").click();
await pause(2500);

await cdp.send("Page.stopScreencast");
await ctx.close();
await browser.close();

// Screencast frames arrive only when the page changes; hold each one until the next.
const list = [];
for (let i = 0; i < frames.length; i++) {
  const file = path.join(dir, `f${String(i).padStart(5, "0")}.jpg`);
  await writeFile(file, Buffer.from(frames[i].data, "base64"));
  const dur = i + 1 < frames.length ? frames[i + 1].t - frames[i].t : 1.5;
  list.push(`file '${file}'`, `duration ${Math.max(dur, 0.02).toFixed(3)}`);
}
list.push(`file '${path.join(dir, `f${String(frames.length - 1).padStart(5, "0")}.jpg`)}'`);
await writeFile(path.join(dir, "frames.txt"), `${list.join("\n")}\n`);
const filters = "fps=10,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4";
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", path.join(dir, "frames.txt"), "-vf", filters, "-loop", "0", out]);
console.log(`${frames.length} frames over ${(frames[frames.length - 1].t - frames[0].t).toFixed(1)} s`);
await rm(dir, { recursive: true, force: true });
console.log(out);
