import type { ModelName } from "./types";

// Display names for the model identifiers in the JSON. Not metrics.
export const MODEL_LABEL: Record<ModelName, string> = {
  seasonal_naive: "Seasonal naive",
  weekday_mean_4: "Weekday-mean-4",
  sarimax: "SARIMAX",
  random_forest: "Random forest",
  xgboost: "XGBoost",
  ensemble: "Ensemble",
};

export function modelLabel(m: string): string {
  return MODEL_LABEL[m as ModelName] ?? m;
}

/** Chart colour by role: the selected model, the baseline, everything else grey. */
export function modelColor(m: string, selected: string, baseline: string): string {
  if (m === selected) return "var(--primary)";
  if (m === baseline) return "var(--chart-baseline)";
  return "var(--chart-other)";
}

export function isFocus(m: string, selected: string, baseline: string): boolean {
  return m === selected || m === baseline;
}
