// Formatting for numbers and dates. Dates are ISO strings from the JSON and
// are formatted in UTC, so no time zone can move them by a day.

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December"];

function parts(iso: string): [number, number, number] {
  const [y, m, d] = iso.split("-").map(Number);
  return [y, m, d];
}

/** "22 May 2016" */
export function fmtDate(iso: string): string {
  const [y, m, d] = parts(iso);
  return `${d} ${MONTHS_LONG[m - 1]} ${y}`;
}

/** "22 May" */
export function fmtDay(iso: string): string {
  const [, m, d] = parts(iso);
  return `${d} ${MONTHS[m - 1]}`;
}

/** "22 May 2016" with a short month. */
export function fmtDateShort(iso: string): string {
  const [y, m, d] = parts(iso);
  return `${d} ${MONTHS[m - 1]} ${y}`;
}

export function weekday(iso: string): string {
  return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][new Date(`${iso}T00:00:00Z`).getUTCDay()];
}

const intFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export function fmtInt(x: number | null | undefined): string {
  return x === null || x === undefined || Number.isNaN(x) ? "–" : intFmt.format(Math.round(x));
}

export function fmtNum(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(x);
}

/** 0.994 -> "99.4%" */
export function fmtPct(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return `${fmtNum(x * 100, digits)}%`;
}

/** Signed with a true minus sign: -0.109 -> "−10.9%". */
export function fmtSignedPct(x: number, digits = 1): string {
  const s = fmtPct(Math.abs(x), digits);
  return x < 0 ? `−${s}` : x > 0 ? `+${s}` : s;
}

export function fmtSigned(x: number, digits = 2): string {
  const s = fmtNum(Math.abs(x), digits);
  return x < 0 ? `−${s}` : x > 0 ? `+${s}` : s;
}

/** US dollars; used only for simulated costs. */
export function fmtUsd(x: number | null | undefined, digits = 0): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  return `$${fmtNum(x, digits)}`;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${fmtInt(n)} ${n === 1 ? one : many}`;
}
