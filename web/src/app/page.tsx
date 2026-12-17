import { OverviewClient } from "@/components/OverviewClient";
import { getMetadata, getOverview } from "@/lib/data";

export default function OverviewPage() {
  return <OverviewClient meta={getMetadata()} overview={getOverview()} />;
}
