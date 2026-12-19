import { OverviewClient } from "@/components/OverviewClient";
import { TwoTests } from "@/components/TwoTests";
import { getInventory, getLiveCheck, getMetadata, getOverview } from "@/lib/data";
import { buildHeadline } from "@/lib/headline";

export default function OverviewPage() {
  const meta = getMetadata();
  const tests = <TwoTests h={buildHeadline(meta, getInventory(), getLiveCheck())} resultsHref="/results/#live-h" />;
  return <OverviewClient meta={meta} overview={getOverview()} tests={tests} />;
}
