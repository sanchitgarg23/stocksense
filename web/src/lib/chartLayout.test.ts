import { describe, expect, test } from "bun:test";
import inventory from "../../public/data/inventory.json";
import { labelOffsets, niceAxis } from "./chartLayout";

const GAP = 15;
const LABEL_W = 110;

type End = { model: string; x: number; y: number };

/** Placed label positions in pixels, as the chart draws them. */
function placed(ends: End[], xd: [number, number], yd: [number, number], plot: { w: number; h: number }) {
  const offs = labelOffsets(ends, xd, yd, plot, GAP, LABEL_W);
  return ends.map((e) => ({
    x: ((e.x - xd[0]) / (xd[1] - xd[0])) * plot.w,
    y: (1 - (e.y - yd[0]) / (yd[1] - yd[0])) * plot.h + (offs.get(e.model) ?? 0),
  }));
}

function expectSeparated(pos: { x: number; y: number }[]) {
  for (let i = 0; i < pos.length; i++)
    for (let j = i + 1; j < pos.length; j++)
      if (Math.abs(pos[i].x - pos[j].x) < LABEL_W) expect(Math.abs(pos[i].y - pos[j].y)).toBeGreaterThanOrEqual(GAP - 0.5);
}

describe("labelOffsets (regression: the Results build hung here)", () => {
  test("inputs that made the old loop spin forever terminate and are spread apart", () => {
    // Two labels at pixel y = 59.29071365638183: there (y + 15) - y < 15 in floating point, so the old
    // "repeat until nothing moves" loop found the same clash forever. Found by search; checked to spin
    // in the old code. With y = 0 on a [0, 1] axis, the pixel y is exactly the plot height.
    const h = 59.29071365638183;
    expect(h + GAP - h).toBeLessThan(GAP);
    for (const n of [2, 6]) {
      const ends = Array.from({ length: n }, (_, i) => ({ model: `m${i}`, x: 0.5, y: 0 }));
      const t0 = performance.now();
      const pos = placed(ends, [0, 1], [0, 1], { w: 820, h });
      expect(performance.now() - t0).toBeLessThan(50);
      expectSeparated(pos);
    }
  });

  test("floating-point positions that round badly stay separated", () => {
    const ends = [0.1, 0.1 + 1e-12, 0.30000000000000004, 0.3, 0.2 + 0.1].map((y, i) => ({ model: `m${i}`, x: 0.5, y }));
    expectSeparated(placed(ends, [0, 1], [0, 0.4], { w: 190, h: 370 }));
  });

  test("labels far apart in x are not moved", () => {
    const ends = [{ model: "a", x: 0, y: 0.5 }, { model: "b", x: 1, y: 0.5 }];
    const offs = labelOffsets(ends, [0, 1], [0, 1], { w: 820, h: 330 }, GAP, LABEL_W);
    expect([...offs.values()]).toEqual([0, 0]);
  });

  for (const plot of [{ w: 820, h: 330 }, { w: 190, h: 370 }]) {
    test(`exported trade-off chart labels do not overlap (${plot.w}px plot)`, () => {
      const rows = inventory.tradeoff.filter((r) => r.lead_time_days === inventory.settings.lead_time_days);
      const models = [...new Set(rows.map((r) => r.model))];
      const ends = models.map((m) => {
        const s = rows.filter((r) => r.model === m).sort((a, b) => a.service_level - b.service_level);
        const last = s[s.length - 1];
        return { model: m, x: last.avg_stock_units as number, y: last.fill_rate as number };
      });
      const xa = niceAxis(Math.min(...rows.map((r) => r.avg_stock_units as number)), Math.max(...rows.map((r) => r.avg_stock_units as number)), 1000);
      const ya = niceAxis(Math.min(...rows.map((r) => r.fill_rate as number)), Math.max(...rows.map((r) => r.fill_rate as number)), 0.005);
      expectSeparated(placed(ends, xa.domain, ya.domain, plot));
    });
  }
});

describe("niceAxis", () => {
  test("rounds out to the step and ticks evenly", () => {
    expect(niceAxis(6537, 14982, 1000)).toEqual({ domain: [6000, 15000], ticks: [6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000] });
    const y = niceAxis(0.964, 0.997, 0.005);
    expect(y.domain[0]).toBeCloseTo(0.96, 10);
    expect(y.domain[1]).toBeCloseTo(1.0, 10);
    expect(y.ticks.length).toBe(9);
  });
});
