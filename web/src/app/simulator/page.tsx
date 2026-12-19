import { SimulatorClient } from "@/components/SimulatorClient";
import { getMetadata, getOverview } from "@/lib/data";
import { byPriority, evaluateRow } from "@/lib/status";

export const metadata = { title: "Simulator" };

export default function SimulatorPage() {
  const meta = getMetadata();
  const overview = getOverview();
  const policy = { leadTime: meta.policy.default_lead_time_days, serviceLevel: meta.policy.default_service_level };
  const ranked = overview.series
    .map((row) => ({ row, rec: evaluateRow(meta, row, policy) }))
    .sort(byPriority(policy.leadTime));
  const products = overview.series
    .map((r) => ({ id: r.series_id, store: r.store_id, cat: r.cat_id }))
    .sort((a, b) => a.store.localeCompare(b.store) || a.id.localeCompare(b.id));
  return <SimulatorClient meta={meta} products={products} defaultId={ranked[0].row.series_id} />;
}
