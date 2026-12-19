// "How well has it worked?": the backtest replay and the live check side by
// side, each with its limits. Numbers come from lib/headline.ts.
import Link from "next/link";
import { fmtDateShort, fmtNum, fmtPct } from "@/lib/format";
import type { Headline } from "@/lib/headline";
import { modelLabel } from "@/lib/models";

export function TwoTests({ h, resultsHref }: { h: Headline; resultsHref: string }) {
  const sel = modelLabel(h.selected);
  const base = modelLabel(h.baseline);
  const b = h.backtest;
  const l = h.live;
  const sameFill = fmtPct(b.fillSelected, 1) === fmtPct(b.fillBaseline, 1);
  const lowerError = (l.rmsseSelected ?? 9) < (l.rmsseBaseline ?? 9);
  const moreOuts = l.ranOutSelected > l.ranOutBaseline;
  return (
    <section aria-labelledby="tests-h" className="mt-6 max-w-[60rem] border-t border-rule pt-4" data-testid="two-tests">
      <h2 id="tests-h" className="text-base font-semibold">
        How well has it worked? Two tests against {base}, with mixed results
      </h2>
      <dl className="mt-3 grid gap-4 text-sm sm:grid-cols-2 sm:gap-8">
        <div data-testid="test-backtest">
          <dt className="font-medium text-ink">
            Backtest, {fmtDateShort(b.start)} to {fmtDateShort(b.end)} (simulated stock)
          </dt>
          <dd className="mt-1 text-ink-2">
            {sel}&apos;s orders kept about {fmtPct(Math.abs(b.stockChange), 0)} {b.stockChange < 0 ? "less" : "more"} stock than{" "}
            {base}&apos;s
            {sameFill ? `, at the same ${fmtPct(b.fillSelected, 1)} fill rate` : ` (fill rate ${fmtPct(b.fillSelected, 1)} against ${fmtPct(b.fillBaseline, 1)})`}.
            This comes from one simulated replay and is not proven.
          </dd>
        </div>
        <div data-testid="test-live">
          <dt className="font-medium text-ink">
            Live check, {fmtDateShort(l.start)} to {fmtDateShort(l.end)} (actual sales, simulated stock)
          </dt>
          <dd className="mt-1 text-ink-2">
            {sel} had {lowerError ? "lower" : "higher"} forecast error than {base} (RMSSE {fmtNum(l.rmsseSelected, 3)} against{" "}
            {fmtNum(l.rmsseBaseline, 3)}), {lowerError === moreOuts ? "but" : "and"} {moreOuts ? "more" : "fewer"} products ran out under its
            orders ({l.ranOutSelected} against {l.ranOutBaseline} of {l.nProducts}). Both differences are small.
          </dd>
        </div>
      </dl>
      <p className="mt-3 text-xs text-ink-2">
        Sales may understate demand when stockouts occur. <Link href={resultsHref} className="link">Full results and caveats</Link>
      </p>
    </section>
  );
}
