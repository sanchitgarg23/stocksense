// Types for the JSON in web/public/data/, written by `make export`
// (src/stocksense/export/web.py) and checked against web/public/data/schema.json.
// Stock, order and cost values are simulated. Item IDs are the real M5 IDs;
// M5 publishes no product names.

export type ModelName =
  | "seasonal_naive"
  | "weekday_mean_4"
  | "sarimax"
  | "random_forest"
  | "xgboost"
  | "ensemble";

export type Category = "FOODS" | "HOBBIES" | "HOUSEHOLD";

/** One status per product; rules in metadata.policy.status_rules and lib/reorder.ts. */
export type Status = "critical" | "at_risk" | "order" | "healthy";

/** ISO date, YYYY-MM-DD. */
export type IsoDate = string;

/** Service level written as JS String(level), e.g. "0.95" -> 28 values for 1..28 days. */
export type CumulativeQuantileTable = Record<string, number[]>;

interface Versioned {
  schema_version: string;
  data_version: string;
}

export interface Metadata extends Versioned {
  dataset: {
    name: string;
    source: string;
    doi: string;
    url: string;
    licence_listed_by_uploader: string;
  };
  caveats: string[];
  last_sales_date: IsoDate;
  forecast: {
    origin: IsoDate;
    start: IsoDate;
    end: IsoDate;
    horizon_days: 28;
    model: ModelName;
    best_baseline: ModelName;
    fit_seconds: number | null;
    predict_seconds: number | null;
  };
  frozen_tags: { selection: string; rules: string };
  policy: {
    review_period_days: number;
    default_lead_time_days: number;
    lead_time_range_days: [number, number];
    default_service_level: number;
    service_levels: number[];
    max_protection_days: number;
    rounding_tolerance: number;
    holding_cost_rate_per_year: number;
    lost_sale_cost_rate: number;
    status_bound_level: number;
    status_rules: Record<Status, string>;
  };
  uncertainty: {
    model: ModelName;
    pool_by: string;
    scale_days: number;
    interval_levels: number[];
    calibration_end: IsoDate;
    cumulative_quantiles: Record<Category, CumulativeQuantileTable>;
  };
  files: { overview: string; model_comparison: string; inventory: string; series: string; schema: string };
  simulated_fields: string[];
  backtest: {
    windows: { number: number; role: "tuning" | "reporting"; origin: IsoDate; start: IsoDate; end: IsoDate }[];
    rolling_step_days: number;
    calibration_end: IsoDate;
    simulation: { start: IsoDate; end: IsoDate };
  };
  /** Named M5 calendar events from the start of the exported history to the end of the forecast. */
  events: { date: IsoDate; name: string; type: string }[];
}

export interface OverviewRow {
  series_id: string;
  item_id: string;
  cat_id: Category;
  store_id: string;
  mean_daily_sales_28d: number | null;
  forecast_28d: number | null;
  on_hand: number; // simulated
  on_order: number; // simulated
  order_quantity: number; // simulated
  days_of_stock: number;
  stockout_date: IsoDate | null;
  days_of_stock_bound: number;
  status: Status;
  on_order_arrivals: { quantity: number; arrives: IsoDate }[]; // simulated
  cumulative: number[];
  scale: number;
  shift_flagged: boolean;
}

export interface Overview extends Versioned {
  as_of: IsoDate;
  simulated_stock: true;
  status_counts: Record<Status, number>;
  series: OverviewRow[];
}

export interface SeriesFile extends Versioned {
  series_id: string;
  item_id: string;
  dept_id: string;
  cat_id: Category;
  store_id: string;
  state_id: string;
  history: { start: IsoDate; units_sold: (number | null)[] };
  price: { value: number | null; currency: "USD"; date: IsoDate };
  forecast: {
    model: ModelName;
    origin: IsoDate;
    start: IsoDate;
    daily: number[];
    cumulative: number[];
    lower_80: number[];
    upper_80: number[];
    lower_95: number[];
    upper_95: number[];
  };
  scale: number;
  stock: { simulated: true; as_of: IsoDate; on_hand: number; on_order: { quantity: number; arrives: IsoDate }[] };
  recommendation: Recommendation & {
    simulated: true;
    lead_time_days: number;
    service_level: number;
    days_of_stock_bound: number;
    bound_level: number;
    arrival_day: number;
    status: Status;
  };
  shift_warning: {
    flagged: boolean;
    recent_mean: number | null;
    reference_mean: number | null;
    log_ratio: number | null;
    threshold: number;
  };
  backtest_w4_6: Partial<Record<ModelName, { wape: number | null; bias: number | null; rmsse: number | null }>>;
}

export interface Recommendation {
  protection_days: number;
  cum_forecast: number;
  cum_quantile: number;
  order_up_to: number;
  order_quantity: number;
  days_of_stock: number;
  stockout_date: IsoDate | null;
}

export interface MetricRow {
  model: ModelName;
  wape: number | null;
  rmsse: number | null;
  mae: number | null;
  bias: number | null;
}

export interface BootstrapResult {
  n_series: number;
  mean_diff: number;
  ci_low: number;
  ci_high: number;
  share_resamples_below_0: number;
}

export interface ModelComparison extends Versioned {
  selected_model: ModelName;
  best_baseline: ModelName;
  notes: string[];
  metrics: Record<string, MetricRow[]>;
  reporting_by_category: (MetricRow & { cat_id: Category })[];
  bootstrap_rmsse_vs_baseline: Record<string, Partial<Record<ModelName, BootstrapResult>>>;
  series_won: Record<string, Partial<Record<ModelName, number>>>;
  interval_coverage_w4_6: { model: ModelName; coverage_80: number; coverage_95: number; width_80: number; width_95: number }[];
  interval_coverage_w4_6_by_category: { model: ModelName; cat_id: Category; coverage_80: number; coverage_95: number }[];
  shift_warning: Record<string, unknown>[];
}

export interface SimulationRow {
  fill_rate: number | null;
  stockout_days: number | null;
  avg_stock_units: number | null;
  avg_stock_value: number | null;
  holding_cost: number | null;
  lost_sale_cost: number | null;
  total_cost: number | null;
}

export interface Inventory extends Versioned {
  simulated: true;
  start_date: IsoDate;
  end_date: IsoDate;
  settings: {
    service_level: number;
    lead_time_days: number;
    review_period_days: number;
    initial_stock_days: number;
    holding_cost_rate_per_year: number;
    lost_sale_cost_rate: number;
    demand: string;
  };
  summary: (SimulationRow & { model: ModelName; cat_id: string })[];
  tradeoff: (SimulationRow & { model: ModelName; service_level: number; lead_time_days: number })[];
  lost_sale_cost_sensitivity: {
    model: ModelName;
    lost_sale_cost_rate: number;
    holding_cost: number | null;
    lost_sale_cost: number | null;
    total_cost: number | null;
  }[];
  cost_bootstrap: BootstrapResult & { total_selected: number | null; total_baseline: number | null; relative_difference: number | null };
  cost_bootstrap_by_lost_sale_rate: (BootstrapResult & { lost_sale_cost_rate: number })[];
}

/** Phase 7: the published forecast scored against actual sales (live_check.json). Summary numbers only. */
export interface LiveMetricRow {
  model: ModelName;
  wape: number | null;
  rmsse: number | null;
  bias: number | null;
  coverage_80: number | null;
  coverage_95: number | null;
  n_series: number;
  n_days: number;
}

export interface LiveView {
  label: string;
  overall: LiveMetricRow[];
  by_category: (LiveMetricRow & { cat_id: Category })[];
  bootstrap_rmsse_diff: BootstrapResult & { model: ModelName; baseline: ModelName };
}

export interface LiveStockoutRow {
  model: ModelName;
  products_ran_out: number;
  n_products: number;
  stockout_days: number;
  fill_rate: number | null;
  days: number;
}

export interface LiveCheck extends Versioned {
  period: { origin: IsoDate; start: IsoDate; end: IsoDate; days: number };
  n_products: number;
  provenance: Record<string, string> & { baseline_tag: string; baseline_sha256: string };
  actuals_source: { name: string; url: string; sha256: string; included: false };
  primary: LiveView;
  secondary: LiveView & { excluded_dates: IsoDate[]; reason: string };
  stockouts: { simulated: true; overall: LiveStockoutRow[]; by_category: (LiveStockoutRow & { cat_id: Category })[] };
  backtest_w4_6: { model: ModelName; wape: number | null; rmsse: number | null; bias: number | null; coverage_80: number | null; coverage_95: number | null }[];
  notes: string[];
}
