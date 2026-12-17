import Link from "next/link";

export const metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <div className="max-w-[40rem] py-8" data-testid="not-found">
      <p className="text-sm font-medium text-ink-2">404</p>
      <h1 className="mt-1 text-xl font-semibold tracking-tight">This page does not exist</h1>
      <p className="mt-3 text-base text-ink-2">
        The link may be mistyped, or it points to a product that is not one of the products in this demo. Product pages use
        the M5 series ID, for example FOODS_3_090_CA_1.
      </p>
      <p className="mt-6 flex flex-wrap gap-x-6 gap-y-2 text-base">
        <Link href="/" className="link">
          Go to the product list
        </Link>
        <Link href="/simulator/" className="link">
          Open the simulator
        </Link>
      </p>
    </div>
  );
}
