import type { Metadata } from "@/lib/types";

export function SiteFooter({ meta }: { meta: Metadata }) {
  return (
    <footer className="border-t border-rule">
      <div className="mx-auto grid w-full max-w-[1200px] gap-2 px-4 py-6 text-xs text-ink-2 sm:px-6 lg:px-8">
        <p>
          Data: {meta.dataset.name}, {meta.dataset.source} (
          <a className="link" href={meta.dataset.url}>
            doi:{meta.dataset.doi}
          </a>
          , {meta.dataset.licence_listed_by_uploader} as listed by the uploader). Items are shown by their M5 IDs; M5
          publishes no product names.
        </p>
        <p>
          Sales may understate demand when stockouts occur. Stock, orders and costs are simulated. Data version{" "}
          {meta.data_version}.
        </p>
      </div>
    </footer>
  );
}
