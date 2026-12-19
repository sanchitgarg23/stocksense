"use client";

import { useEffect, useState } from "react";

/** True while the media query matches. False during the static render, then updated after hydration. */
export function useMedia(query: string): boolean {
  const [match, setMatch] = useState(false);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const update = () => setMatch(mq.matches);
    update();
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, [query]);
  return match;
}

/** Phone-width layout (below Tailwind's sm breakpoint, 640px). */
export const useNarrow = (): boolean => useMedia("(max-width: 639.98px)");
