"use client";

// Page state kept in the URL query string, so a filtered list or a simulator
// setting can be shared as a link. Values equal to the defaults are left out.
// The static HTML renders the defaults; the URL is read after hydration.
import { useCallback, useEffect, useRef, useState } from "react";

export type UrlState = Record<string, string>;

function readUrl<T extends UrlState>(defaults: T): T {
  const params = new URLSearchParams(window.location.search);
  const out = { ...defaults };
  for (const k of Object.keys(defaults)) {
    const v = params.get(k);
    if (v !== null) (out as UrlState)[k] = v;
  }
  return out;
}

function writeUrl<T extends UrlState>(state: T, defaults: T): void {
  const params = new URLSearchParams(window.location.search);
  for (const k of Object.keys(defaults)) {
    if (state[k] === defaults[k] || state[k] === "") params.delete(k);
    else params.set(k, state[k]);
  }
  const q = params.toString();
  const url = `${window.location.pathname}${q ? `?${q}` : ""}${window.location.hash}`;
  window.history.replaceState(window.history.state, "", url);
}

export function useUrlState<T extends UrlState>(defaults: T): {
  state: T;
  ready: boolean;
  set: (patch: Partial<T>) => void;
  reset: () => void;
} {
  const defaultsRef = useRef(defaults);
  const [state, setState] = useState<T>(defaults);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    setState(readUrl(defaultsRef.current));
    setReady(true);
    const onPop = () => setState(readUrl(defaultsRef.current));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const set = useCallback((patch: Partial<T>) => {
    setState((prev) => {
      const next = { ...prev, ...patch } as T;
      writeUrl(next, defaultsRef.current);
      return next;
    });
  }, []);

  const reset = useCallback(() => {
    writeUrl(defaultsRef.current, defaultsRef.current);
    setState(defaultsRef.current);
  }, []);

  return { state, ready, set, reset };
}
