// Pure layout helpers for the Results charts (no React), so they can be unit-tested.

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
export function labelOffsets(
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
    // Each pass moves the label below one clashing neighbour. y only grows, by more than 0.5 px a pass,
    // so a neighbour once passed never clashes again: at most one pass per placed label. (An unbounded
    // "repeat until nothing moves" loop here hung the build: with floating-point error, q.y + gap - q.y
    // can come out just under gap, so the same neighbour clashed forever.)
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
