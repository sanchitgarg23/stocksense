import { notFound } from "next/navigation";
import { ProductClient } from "@/components/ProductClient";
import { getMetadata, getSeries, seriesIds } from "@/lib/data";

export const dynamicParams = false;

export function generateStaticParams() {
  return seriesIds().map((id) => ({ id }));
}

export async function generateMetadata({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return { title: id };
}

export default async function ProductPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const series = getSeries(id);
  if (!series) notFound();
  return <ProductClient series={series} meta={getMetadata()} />;
}
