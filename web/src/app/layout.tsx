import type { Metadata as PageMetadata, Viewport } from "next";
import localFont from "next/font/local";
import type { ReactNode } from "react";
import { RunwayPatterns } from "@/components/Runway";
import { SiteFooter } from "@/components/SiteFooter";
import { SiteHeader } from "@/components/SiteHeader";
import { getMetadata } from "@/lib/data";
import { fmtDate } from "@/lib/format";
import "./globals.css";

// IBM Plex Sans, self-hosted (SIL Open Font License, src/fonts/OFL.txt).
const plex = localFont({
  src: [
    { path: "../fonts/ibm-plex-sans-latin-400-normal.woff2", weight: "400", style: "normal" },
    { path: "../fonts/ibm-plex-sans-latin-500-normal.woff2", weight: "500", style: "normal" },
    { path: "../fonts/ibm-plex-sans-latin-600-normal.woff2", weight: "600", style: "normal" },
  ],
  variable: "--font-plex",
  display: "swap",
});

export function generateMetadata(): PageMetadata {
  const meta = getMetadata();
  return {
    title: { default: "StockSense", template: "%s · StockSense" },
    description: `Historical demo: daily demand forecasts and reorder recommendations for ${meta.dataset.name} items, data to ${fmtDate(meta.last_sales_date)}. Stock and costs are simulated.`,
  };
}

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f7f8f6" },
    { media: "(prefers-color-scheme: dark)", color: "#0f1513" },
  ],
};

// Set the theme before first paint: a saved choice, else the system setting.
const THEME_SCRIPT = `try{var t=localStorage.getItem("theme");if(t!=="light"&&t!=="dark"){t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  const meta = getMetadata();
  return (
    <html lang="en-GB" className={plex.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="min-h-screen bg-paper text-base text-ink antialiased">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-3 focus:z-50 focus:bg-surface focus:px-3 focus:py-2 focus:text-sm"
        >
          Skip to content
        </a>
        <RunwayPatterns />
        <SiteHeader dataEnd={fmtDate(meta.last_sales_date)} />
        <main id="main" className="mx-auto w-full max-w-[1200px] px-4 pb-16 pt-8 sm:px-6 lg:px-8">
          {children}
        </main>
        <SiteFooter meta={meta} />
      </body>
    </html>
  );
}
