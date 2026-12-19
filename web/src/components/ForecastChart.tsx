"use client";

import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { DataTable } from "@/components/DataTable";
import { fmtDay, fmtNum, weekday } from "@/lib/format";
import { modelLabel } from "@/lib/models";
import { addDays, daysBetween } from "@/lib/reorder";
import { useNarrow } from "@/lib/useMedia";
import type { Metadata, SeriesFile } from "@/lib/types";

interface Point {
  date: string;
  actual: number | null;
  forecast: number | null;
  b80: [number, number] | null;
  b95: [number, number] | null;
}

function buildPoints(s: SeriesFile): Point[] {
  const pts: Point[] = s.history.units_sold.map((v, i) => ({
    date: addDays(s.history.start, i),
    actual: v,
    forecast: null,
    b80: null,
    b95: null,
  }));
  s.forecast.daily.forEach((f, i) => {
    pts.push({
      date: addDays(s.forecast.start, i),
      actual: null,
      forecast: f,
      b80: [s.forecast.lower_80[i], s.forecast.upper_80[i]],
      b95: [s.forecast.lower_95[i], s.forecast.upper_95[i]],
    });
  });
  return pts;
}

const AXIS = { fontSize: 12.5, fill: "var(--ink-2)" };

function ChartTooltip({ active, payload }: { active?: boolean; payload?: { payload: Point }[] }) {
  if (!active || !payload?.length) return null;
  const p = payload[0].payload;
  return (
    <div className="rounded border border-rule-strong bg-surface px-3 py-2 text-xs shadow-sm">
      <div className="font-medium text-ink">
        {weekday(p.date)} {fmtDay(p.date)}
      </div>
      {p.actual !== null && <div className="text-ink-2">Sold: <span className="text-ink">{fmtNum(p.actual, 0)}</span></div>}
      {p.forecast !== null && (
        <>
          <div className="text-ink-2">Forecast: <span className="text-ink">{fmtNum(p.forecast, 1)}</span></div>
          {p.b80 && <div className="text-ink-2">80% range: {fmtNum(p.b80[0], 1)}–{fmtNum(p.b80[1], 1)}</div>}
          {p.b95 && <div className="text-ink-2">95% range: {fmtNum(p.b95[0], 1)}–{fmtNum(p.b95[1], 1)}</div>}
        </>
      )}
    </div>
  );
}

export function ForecastChart({ series, meta }: { series: SeriesFile; meta: Metadata }) {
  const narrow = useNarrow();
  const pts = buildPoints(series);
  const first = pts[0].date;
  const last = pts[pts.length - 1].date;
  const events = meta.events.filter((e) => e.date >= first && e.date <= last);
  // One marker per day; two events on one day share it.
  const eventDays = [...new Set(events.map((e) => e.date))];
  const eventNo = new Map(eventDays.map((d, i) => [d, i + 1]));
  // Markers within a few days of each other share one label ("1, 2") so numbers never overlap.
  const markerLabel = new Map<string, string>();
  let lead = "";
  for (const d of eventDays) {
    if (lead && daysBetween(lead, d) <= (narrow ? 6 : 3)) {
      markerLabel.set(lead, `${markerLabel.get(lead)},${eventNo.get(d)}`);
      markerLabel.set(d, "");
    } else {
      lead = d;
      markerLabel.set(d, String(eventNo.get(d)));
    }
  }
  const step = narrow ? 14 : 7;
  const ticks = pts.filter((_, i) => i % step === (pts.length - 1) % step).map((p) => p.date);
  const origin = series.forecast.origin;

  return (
    <figure>
      <div className="h-[300px] w-full sm:h-[340px]" data-testid="forecast-chart">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={pts} margin={{ top: 44, right: 12, bottom: 0, left: 0 }} accessibilityLayer>
            <XAxis
              dataKey="date"
              ticks={ticks}
              tickFormatter={fmtDay}
              tick={AXIS}
              tickLine={false}
              axisLine={{ stroke: "var(--rule-strong)" }}
              interval={0}
              minTickGap={8}
            />
            <YAxis tick={AXIS} tickLine={false} axisLine={false} width={40} allowDecimals={false} />
            {eventDays.map((d) => (
              <ReferenceLine
                key={d}
                x={d}
                stroke="var(--rule-strong)"
                strokeDasharray="2 3"
                label={{ value: markerLabel.get(d), position: "top", fontSize: 12.5, fill: "var(--ink-2)" }}
              />
            ))}
            <Area dataKey="b95" stroke="none" fill="var(--primary)" fillOpacity={0.12} isAnimationActive={false} activeDot={false} />
            <Area dataKey="b80" stroke="none" fill="var(--primary)" fillOpacity={0.22} isAnimationActive={false} activeDot={false} />
            <Line dataKey="actual" stroke="var(--ink)" strokeWidth={1.5} dot={false} isAnimationActive={false} connectNulls={false} />
            <Line dataKey="forecast" stroke="var(--primary)" strokeWidth={2} dot={false} isAnimationActive={false} />
            <ReferenceLine
              x={origin}
              stroke="var(--ink)"
              strokeWidth={1}
              label={{ value: `Data ends ${fmtDay(origin)}`, position: "top", fontSize: 12.5, fill: "var(--ink)", fontWeight: 500, dy: -20 }}
            />
            <Tooltip content={<ChartTooltip />} cursor={{ stroke: "var(--rule-strong)" }} isAnimationActive={false} />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2">
        <span className="inline-flex items-center gap-1.5">
          <svg width="18" height="8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="var(--ink)" strokeWidth="1.5" /></svg>
          Units sold
        </span>
        <span className="inline-flex items-center gap-1.5">
          <svg width="18" height="8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke="var(--primary)" strokeWidth="2" /></svg>
          Forecast ({modelLabel(series.forecast.model)})
        </span>
        <span className="inline-flex items-center gap-1.5">
          <svg width="18" height="10" aria-hidden="true"><rect width="18" height="10" fill="var(--primary)" fillOpacity="0.22" /></svg>
          80% range
        </span>
        <span className="inline-flex items-center gap-1.5">
          <svg width="18" height="10" aria-hidden="true"><rect width="18" height="10" fill="var(--primary)" fillOpacity="0.12" /></svg>
          95% range
        </span>
      </figcaption>
      {eventDays.length > 0 && (
        <ol className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-2" aria-label="Calendar events marked on the chart">
          {eventDays.map((d) => (
            <li key={d}>
              <span className="font-medium text-ink">{eventNo.get(d)}</span> {fmtDay(d)}:{" "}
              {events.filter((e) => e.date === d).map((e) => e.name).join(", ")}
            </li>
          ))}
        </ol>
      )}
      <DataTable
        summary="Show the chart as a table"
        caption={`Daily units sold and forecast for ${series.series_id}`}
        columns={["Date", "Units sold", "Forecast", "80% range", "95% range", "Event"]}
        rows={pts.map((p) => [
          `${weekday(p.date)} ${fmtDay(p.date)}`,
          p.actual === null ? "" : fmtNum(p.actual, 0),
          p.forecast === null ? "" : fmtNum(p.forecast, 1),
          p.b80 ? `${fmtNum(p.b80[0], 1)}–${fmtNum(p.b80[1], 1)}` : "",
          p.b95 ? `${fmtNum(p.b95[0], 1)}–${fmtNum(p.b95[1], 1)}` : "",
          events.filter((e) => e.date === p.date).map((e) => e.name).join(", "),
        ])}
      />
    </figure>
  );
}
