import { BulkClient } from "@/components/BulkClient";
import { getBulkSettings, getMetadata } from "@/lib/data";

export const metadata = { title: "Your data" };

export default function BulkPage() {
  return <BulkClient meta={getMetadata()} settings={getBulkSettings()} />;
}
