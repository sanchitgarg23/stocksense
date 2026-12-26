// Build-time data access (server components only). Every number on the site
// comes from these files, written by `make export`.
import fs from "node:fs";
import path from "node:path";
import type { BulkSettings } from "./bulk/engine";
import type { Inventory, LiveCheck, Metadata, ModelComparison, Overview, SeriesFile } from "./types";

const DIR = path.join(process.cwd(), "public", "data");

function load<T>(file: string): T {
  return JSON.parse(fs.readFileSync(path.join(DIR, file), "utf8")) as T;
}

export const getMetadata = (): Metadata => load<Metadata>("metadata.json");
export const getOverview = (): Overview => load<Overview>("overview.json");
export const getModelComparison = (): ModelComparison => load<ModelComparison>("model_comparison.json");
export const getInventory = (): Inventory => load<Inventory>("inventory.json");
/** "Your data" page settings (make bulk-config). */
export const getBulkSettings = (): BulkSettings => load<BulkSettings>("bulk.json");
/** Phase 7 (make live-check): summary numbers only. */
export const getLiveCheck = (): LiveCheck => load<LiveCheck>("live_check.json");

export function getSeries(id: string): SeriesFile | null {
  if (!/^[A-Z]+_\d+_\d{3}_[A-Z]{2}_\d+$/.test(id)) return null;
  const file = path.join(DIR, "series", `${id}.json`);
  return fs.existsSync(file) ? (JSON.parse(fs.readFileSync(file, "utf8")) as SeriesFile) : null;
}

export function seriesIds(): string[] {
  return getOverview().series.map((r) => r.series_id);
}
