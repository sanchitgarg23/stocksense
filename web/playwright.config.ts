import { defineConfig, devices } from "@playwright/test";

// Tests run against the static export in out/, served under the same sub-path
// it was built for (make web builds with NEXT_PUBLIC_BASE_PATH=/stocksense).
const BASE_PATH = process.env.WEB_BASE_PATH ?? "/stocksense";
const PORT = Number(process.env.E2E_PORT ?? 4174);

export default defineConfig({
  testDir: "e2e",
  fullyParallel: true,
  forbidOnly: true,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: `http://localhost:${PORT}${BASE_PATH}/`,
    channel: "chrome",
    trace: "off",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], channel: "chrome", viewport: { width: 1440, height: 900 } } },
    { name: "mobile", use: { ...devices["Pixel 7"], channel: "chrome" }, grep: /@mobile/ },
  ],
  webServer: {
    command: `node scripts/serve.mjs --base ${BASE_PATH} --port ${PORT}`,
    url: `http://localhost:${PORT}${BASE_PATH}/`,
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
