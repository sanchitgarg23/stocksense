import { Runway } from "@/components/Runway";
import { StatusMark } from "@/components/StatusMark";
import { explain, type ExplainContext } from "@/lib/explain";
import { fmtDay, fmtInt, fmtNum } from "@/lib/format";
import type { RecommendResult } from "@/lib/reorder";
import { STATUS_MEANING } from "@/lib/status";

/** Headline order, status, runway and the reason in plain English. */
export function Recommendation({ rec, ctx, showSteps = false }: { rec: RecommendResult; ctx: ExplainContext; showSteps?: boolean }) {
  const e = explain(rec, ctx);
  return (
    <div>
      <div className="flex flex-wrap items-baseline gap-x-5 gap-y-2">
        <p className="text-xl font-semibold tracking-tight" data-testid="order-headline" aria-live="polite">
          {e.headline}
        </p>
        <p className="text-sm" data-testid="status">
          <StatusMark status={rec.status} />
          <span className="text-ink-2"> · {STATUS_MEANING[rec.status]}</span>
        </p>
      </div>

      <div className="mt-6">
        <h3 className="text-sm font-medium">
          Stock runway: {rec.days_of_stock >= ctx.horizon ? `${ctx.horizon}+ days` : `${rec.days_of_stock} days`}
          {rec.stockout_date && <span className="font-normal text-ink-2"> · runs out {fmtDay(rec.stockout_date)} at forecast demand</span>}
        </h3>
        <Runway
          className="mt-2"
          days={rec.days_of_stock}
          daysBound={rec.days_of_stock_bound}
          leadTime={ctx.leadTime}
          status={rec.status}
          horizon={ctx.horizon}
          arrivals={ctx.arrivals}
          origin={ctx.origin}
        />
        <p className="sr-only">
          Stock covers {rec.days_of_stock} of the next {ctx.horizon} days at forecast demand and {rec.days_of_stock_bound} days
          if demand is high. An order placed now arrives at the start of day {rec.arrival_day}.
        </p>
      </div>

      <div className="mt-6 max-w-[46rem] space-y-3 text-base" data-testid="reason">
        <h3 className="text-sm font-medium">Why</h3>
        <p>{e.runway}</p>
        <p className="text-ink-2">{e.timing}</p>
        <p className="text-ink-2">{e.target}</p>
        <p className="text-ink-2">{e.stock}</p>
      </div>

      {showSteps && (
        <div className="mt-8 max-w-[34rem]">
          <h3 className="text-sm font-medium">How the order was calculated</h3>
          <table className="mt-2 w-full border-collapse text-sm" data-testid="calculation">
            <caption className="sr-only">Order calculation</caption>
            <tbody>
              {[
                ["Days to cover (lead time + review)", `${ctx.leadTime} + ${ctx.reviewDays}`, `${rec.protection_days} days`],
                ["Forecast demand over those days", "", fmtNum(rec.cum_forecast, 1)],
                ["Safety margin (scale × error quantile)", `${fmtNum(ctx.scale, 2)} × ${fmtNum(rec.cum_quantile, 2)}`, `${e.safety < 0 ? "−" : "+"} ${fmtNum(Math.abs(e.safety), 1)}`],
                ["Target stock level", "", fmtNum(rec.order_up_to, 1)],
                ["Minus stock on hand (simulated)", "", `− ${fmtInt(ctx.onHand)}`],
                ["Minus stock on order (simulated)", "", `− ${fmtInt(rec.on_order)}`],
                ["Shortfall", "", fmtNum(e.gap, 1)],
              ].map(([a, b, c]) => (
                <tr key={a} className="border-b border-rule">
                  <th scope="row" className="py-1.5 pr-3 text-left font-normal text-ink-2">{a}</th>
                  <td className="py-1.5 pr-3 text-right text-xs text-ink-2">{b}</td>
                  <td className="py-1.5 text-right">{c}</td>
                </tr>
              ))}
              <tr className="border-b border-rule-strong">
                <th scope="row" className="py-2 pr-3 text-left font-semibold">Order (rounded up, never below 0)</th>
                <td />
                <td className="py-2 text-right text-lg font-semibold" data-testid="calc-order">{fmtInt(rec.order_quantity)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
