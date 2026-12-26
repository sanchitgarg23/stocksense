"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useId, useState } from "react";

const NAV = [
  { href: "/", label: "Overview" },
  { href: "/simulator/", label: "Simulator" },
  { href: "/bulk/", label: "Your data" },
  { href: "/results/", label: "Results" },
  { href: "/method/", label: "Method" },
];

function isActive(pathname: string, href: string): boolean {
  const p = pathname.endsWith("/") ? pathname : `${pathname}/`;
  if (href === "/") return p === "/" || p.startsWith("/product/");
  return p.startsWith(href);
}

type Theme = "light" | "dark";

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme | null>(null);
  useEffect(() => {
    setTheme(document.documentElement.dataset.theme === "dark" ? "dark" : "light");
  }, []);
  const next: Theme = theme === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      onClick={() => {
        document.documentElement.dataset.theme = next;
        try {
          localStorage.setItem("theme", next);
        } catch {
          /* private mode: the choice lasts for this page only */
        }
        setTheme(next);
      }}
      className="inline-flex h-9 items-center gap-2 rounded border border-rule px-3 text-sm text-ink hover:border-rule-strong"
      aria-label={theme ? `Switch to ${next} theme` : "Switch theme"}
      data-testid="theme-toggle"
    >
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M8 1.75a6.25 6.25 0 0 1 0 12.5z" fill="currentColor" />
      </svg>
      <span>{theme === "dark" ? "Dark" : theme === "light" ? "Light" : "Theme"}</span>
    </button>
  );
}

export function SiteHeader({ dataEnd }: { dataEnd: string }) {
  const pathname = usePathname() ?? "/";
  const [open, setOpen] = useState(false);
  const menuId = useId();

  useEffect(() => setOpen(false), [pathname]);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const links = (mobile: boolean) =>
    NAV.map((n) => {
      const active = isActive(pathname, n.href);
      return (
        <li key={n.href}>
          <Link
            href={n.href}
            aria-current={active ? "page" : undefined}
            className={
              mobile
                ? `block border-b border-rule py-3 text-base ${active ? "font-semibold text-ink" : "text-ink-2"}`
                : `relative inline-flex h-14 items-center text-sm ${
                    active
                      ? "font-semibold text-ink after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-primary"
                      : "text-ink-2 hover:text-ink"
                  }`
            }
          >
            {n.label}
          </Link>
        </li>
      );
    });

  return (
    <header className="border-b border-rule bg-paper">
      <div className="mx-auto flex h-14 w-full max-w-[1200px] items-center gap-6 px-4 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-2 text-base font-semibold tracking-tight text-ink">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <rect x="1" y="3" width="16" height="3" fill="var(--ink)" />
            <rect x="1" y="8" width="11" height="3" fill="var(--primary)" />
            <rect x="1" y="13" width="6" height="3" fill="var(--ink-2)" />
          </svg>
          StockSense
        </Link>
        <nav aria-label="Main" className="hidden flex-1 md:block">
          <ul className="flex gap-6">{links(false)}</ul>
        </nav>
        <div className="ml-auto flex items-center gap-2 md:ml-0">
          <ThemeToggle />
          <button
            type="button"
            className="inline-flex h-9 items-center rounded border border-rule px-3 text-sm md:hidden"
            aria-expanded={open}
            aria-controls={menuId}
            onClick={() => setOpen((o) => !o)}
            data-testid="menu-button"
          >
            {open ? "Close" : "Menu"}
          </button>
        </div>
      </div>
      <nav id={menuId} aria-label="Main" hidden={!open} className="border-t border-rule px-4 pb-2 sm:px-6 md:hidden">
        <ul>{links(true)}</ul>
      </nav>
      <div className="border-t border-rule">
        <p
          className="mx-auto flex w-full max-w-[1200px] flex-wrap gap-x-4 gap-y-0.5 px-4 py-1.5 text-xs text-ink-2 sm:px-6 lg:px-8"
          data-testid="demo-banner"
        >
          {pathname.startsWith("/bulk") ? (
            <>
              <span className="font-medium text-ink">Your files stay in this browser</span>
              <span>Simple forecast method, not tested on your data</span>
            </>
          ) : (
            <>
              <span className="font-medium text-ink">Historical demo: data to {dataEnd}</span>
              <span>Stock, orders and costs are simulated</span>
            </>
          )}
        </p>
      </div>
    </header>
  );
}
