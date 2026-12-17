import type { NextConfig } from "next";

// Static export. NEXT_PUBLIC_BASE_PATH lets the site live under a sub-path
// such as /stocksense (set by `make web`); empty means the domain root.
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const config: NextConfig = {
  output: "export",
  basePath: basePath || undefined,
  trailingSlash: true,
  images: { unoptimized: true },
  reactStrictMode: true,
  poweredByHeader: false,
};

export default config;
