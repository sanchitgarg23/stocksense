"use client";

import { CartesianGrid, LabelList, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { fmtInt, fmtPct, fmtUsd } from "@/lib/format";
import { isFocus, modelColor, modelLabel } from "@/lib/models";
import { useNarrow } from "@/lib/useMedia";

const AXIS = { fontSize: 12.5, fill: "var(--ink-2)" };

/** Round axis bounds and evenly spaced ticks. */
export function niceAxis(min: number, max: number, step: number): { domain: [number, number]; ticks: number[] } {
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const ticks: number[] = [];
  for (let v = lo; v <= hi + step / 2; v += step) ticks.push(Number(v.toFixed(10)));
  return { domain: [lo, hi], ticks };
}

/**
 * Vertical nudges (px) for end labels. Points are mapped to approximate plot
 * pixels; a label moves down only when another label is near it in both x and y.
 */
function labelOffsets(
  ends: { model: string; x: number; y: number }[],
  xDomain: [number, number],
  yDomain: [number, number],
  plot: { w: number; h: number },
  gap = 15,
  labelW = 110,
): Map<string, number> {
  const px = (e: { x: number; y: number }) => ({
    x: ((e.x - xDomain[0]) / (xDomain[1] - xDomain[0] || 1)) * plot.w,
    y: (1 - (e.y - yDomain[0]) / (yDomain[1] - yDomain[0] || 1)) * plot.h,
  });
  const placed: { x: number; y: number }[] = [];
  const out = new Map<string, number>();
  for (const e of [...ends].sort((a, b) => b.y - a.y)) {
    const p = px(e);
    let y = p.y;
    // Each pass moves the label below one clashing neighbour; at most one pass per placed label.
    for (let pass = 0; pass <= placed.length; pass++) {
      const clash = placed.find((q) => Math.abs(q.x - p.x) < labelW && Math.abs(q.y - y) < gap - 0.5);
      if (!clash) break;
      y = clash.y + gap;
    }
    placed.push({ x: p.x, y });
    out.set(e.model, y - p.y);
  }
  return out;
}

interface EndLabelProps {
  x?: number | string;
  y?: number | string;
  index?: number;
}

function endLabel(last: number, text: string, dy: number, focus: boolean) {
  function EndLabel(p: EndLabelProps) {
    if (p.index !== last || p.x === undefined || p.y === undefined) return null;
    const x = Number(p.x);
    const y = Number(p.y);
    return (
      <g>
        {Math.abs(dy) > 6 && <line x1={x + 3} y1={y} x2={x + 8} y2={y + dy} stroke="var(--rule-strong)" strokeWidth={1} />}
        <text x={x + 9} y={y + dy} dominantBaseline="middle" fontSize={12.5} fill={focus ? "var(--ink)" : "var(--ink-2)"} fontWeight={focus ? 600 : 400}>
          {text}
        </text>
      </g>
    );
  }
  return EndLabel;
}

export interface TradeoffPoint {
  model: string;
  service_level: number;
  avg_stock_units: number;
  fill_rate: number;
}

export function TradeoffChart({ points, models, selected, baseline }: { points: TradeoffPoint[]; models: string[]; selected: string; baseline: string }) {
  const narrow = useNarrow();
  const ys = points.map((p) => p.fill_rate);
  const xs = points.map((p) => p.avg_stock_units);
  const yAxis = niceAxis(Math.min(...ys), Math.max(...ys), 0.005);
  const xAxis = niceAxis(Math.min(...xs), Math.max(...xs), narrow ? 3000 : 1000);
  const order = [...models].sort((a, b) => Number(isFocus(a, selected, baseline)) - Number(isFocus(b, selected, baseline)));
  const ends = models.map((m) => {
    const s = points.filter((p) => p.model === m).sort((a, b) => a.service_level - b.service_level);
    return { model: m, x: s[s.length - 1].avg_stock_units, y: s[s.length - 1].fill_rate };
  });
  const offs = labelOffsets(ends, xAxis.domain, yAxis.domain, narrow ? { w: 190, h: 370 } : { w: 820, h: 330 });
  return (
    <div className="h-[440px] w-full sm:h-[380px]" data-testid="tradeoff-chart">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 16, right: narrow ? 104 : 120, bottom: 28, left: 0 }} accessibilityLayer>
          <CartesianGrid stroke="var(--rule)" vertical={false} />
          <XAxis type="number" dataKey="avg_stock_units" domain={xAxis.domain} ticks={xAxis.ticks} tick={AXIS} tickLine={false}
            axisLine={{ stroke: "var(--rule-strong)" }} tickFormatter={(v: number) => fmtInt(v)}
            label={{ value: narrow ? "Average stock (units, simulated)" : "Average stock on hand, all products (units, simulated)", position: "bottom", offset: 10, ...AXIS }} />
          <YAxis type="number" dataKey="fill_rate" domain={yAxis.domain} ticks={yAxis.ticks} tick={AXIS} tickLine={false} axisLine={false}
            width={56} tickFormatter={(v: number) => fmtPct(v, 1)} />
          <Tooltip
            cursor={false}
            isAnimationActive={false}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const p = payload[0].payload as TradeoffPoint;
              return (
                <div className="rounded border border-rule-strong bg-surface px-3 py-2 text-xs">
                  <div className="font-medium">{modelLabel(p.model)} · {fmtPct(p.service_level, 0)} service level</div>
                  <div className="text-ink-2">Fill rate {fmtPct(p.fill_rate, 1)}</div>
                  <div className="text-ink-2">Average stock {fmtInt(p.avg_stock_units)} units</div>
                </div>
              );
            }}
          />
          {order.map((m) => {
            const data = points.filter((p) => p.model === m).sort((a, b) => a.service_level - b.service_level);
            const focus = isFocus(m, selected, baseline);
            const color = modelColor(m, selected, baseline);
            return (
              <Scatter
                key={m}
                name={modelLabel(m)}
                data={data}
                fill={color}
                line={{ stroke: color, strokeWidth: focus ? 2.5 : 1.25 }}
                shape={(p: { cx?: number; cy?: number }) => (
                  <circle cx={p.cx} cy={p.cy} r={focus ? 5 : 3.5} fill={color} stroke="var(--paper)" strokeWidth={focus ? 2 : 1} />
                )}
                isAnimationActive={false}
              >
                <LabelList dataKey="model" content={endLabel(data.length - 1, modelLabel(m), offs.get(m) ?? 0, focus)} />
              </Scatter>
            );
          })}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

export interface CostPoint {
  rate: number;
  [model: string]: number;
}

export function CostChart({ data, models, selected, baseline }: { data: CostPoint[]; models: string[]; selected: string; baseline: string }) {
  const narrow = useNarrow();
  const last = data[data.length - 1];
  const vals = data.flatMap((d) => models.map((m) => d[m]));
  const yAxis = niceAxis(Math.min(...vals), Math.max(...vals), 250);
  const offs = labelOffsets(models.map((m) => ({ model: m, x: last.rate, y: last[m] })), [data[0].rate, last.rate], yAxis.domain, narrow ? { w: 190, h: 250 } : { w: 400, h: 250 });
  const order = [...models].sort((a, b) => Number(isFocus(a, selected, baseline)) - Number(isFocus(b, selected, baseline)));
  return (
    <div className="h-[300px] w-full" data-testid="cost-chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 16, right: narrow ? 104 : 120, bottom: 28, left: 0 }} accessibilityLayer>
          <CartesianGrid stroke="var(--rule)" vertical={false} />
          <XAxis dataKey="rate" type="number" domain={["dataMin", "dataMax"]} ticks={data.map((d) => d.rate)} tick={AXIS} tickLine={false}
            axisLine={{ stroke: "var(--rule-strong)" }} tickFormatter={(v: number) => fmtPct(v, 0)}
            label={{ value: "Cost of a lost sale (share of price)", position: "bottom", offset: 10, ...AXIS }} />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={60} tickFormatter={(v: number) => fmtUsd(v)} domain={yAxis.domain} ticks={yAxis.ticks} />
          <Tooltip isAnimationActive={false} formatter={(v, name) => [fmtUsd(Number(v)), modelLabel(String(name))]}
            labelFormatter={(v) => `Lost sale costs ${fmtPct(Number(v), 0)} of price`}
            contentStyle={{ background: "var(--surface)", border: "1px solid var(--rule-strong)", fontSize: 12.5 }} />
          {order.map((m) => {
            const focus = isFocus(m, selected, baseline);
            return (
              <Line key={m} dataKey={m} stroke={modelColor(m, selected, baseline)} strokeWidth={focus ? 2.5 : 1.25}
                dot={{ r: focus ? 4 : 3, fill: modelColor(m, selected, baseline), stroke: "var(--paper)" }} isAnimationActive={false}>
                <LabelList dataKey={m} content={endLabel(data.length - 1, modelLabel(m), offs.get(m) ?? 0, focus)} />
              </Line>
            );
          })}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
