/** Sub-path the site is served under ("" or e.g. "/stocksense"), fixed at build time. */
export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

/** URL of a file in public/data for client-side fetches. */
export function dataUrl(file: string): string {
  return `${BASE_PATH}/data/${file}`;
}
