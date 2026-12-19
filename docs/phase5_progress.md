# Phase 5 progress (website)

Branch `phase-5-web`. Updated and committed after each step, so work survives
a session ending. Models, frozen rules and past results are not changed.

## Done

- [x] Stock status rules in Python and TypeScript, 18 shared hand-computed
      cases (`web/src/lib/reorder_cases.json`). Status counts at the defaults
      (7-day lead time, 95% service level): Critical 2, At risk 13, Order 71,
      Healthy 4. Stock on order counts from its arrival day.
- [x] Export additions (schema 1.1.0): status, bound runway, status counts,
      backtest windows, calendar events, cost bootstrap by lost-sale rate.
      Forecasts, stock and orders identical to the Phase 4 export.
- [x] Site scaffold: Next.js static export, Tailwind tokens (light and dark
      designed separately), self-hosted IBM Plex Sans, 5 text sizes, demo
      banner on every page, stock runway component, not-found page.
- [x] Overview: summary sentence (only Critical and At risk count as needing
      attention), ranked list, search, store/category/status filters, sort,
      lead time and service level, all in the URL.
- [x] Product pages (90, static): order and reason, runway, forecast chart
      with events and table alternative, past accuracy.
- [x] Full Python suite and web tests pass at the start of this session.

## Left

- [x] Simulator page (inputs in the URL, loading/error/missing states, calculation table, reset)
- [x] Results page (stock and fill rate first; three equal caveats; trade-off, lead time, accuracy, coverage, cost sensitivity)
- [x] Method page (data, backtest timeline, freezes, order and status rules, assumptions, limitations, shift-warning experiment)
- [x] Screenshots: every page at 375, 768, 1440 px, light and dark (`web/scripts/screenshots.mjs`); no sideways scroll at any width
- [x] Design review round 1. The 10 worst problems, by user impact, all fixed:
      1. Overview: the runway header text overlapped its 0/7/14/21/28 scale.
      2. Overview on phones: seven filters filled the first screen, so the
         first product was below the fold. Now only search shows, with a
         "Filters" button.
      3. Overview on phones: rows had no runway scale; the scale now heads
         the list at every width.
      4. Overview on phones: "Stock 12 + 6" was cryptic; now "On hand 12, on
         order 6".
      5. Product and Simulator: runway date labels collided on phones; now
         two short lines ("Day 7" / "29 May") and the on-order note is a
         caption below.
      6. Forecast chart: "Data ends" collided with event numbers, and events a
         day apart overlapped; events close together now share a label, and
         phones get fortnightly date ticks.
      7. Results on phones: the trade-off chart was squeezed and its axis
         title clipped; narrower margins, a taller plot, shorter title, label
         leader lines.
      8. Results: the lead-time table had 7 columns and scrolled sideways on
         phones; split into a cost table and a fill-rate table.
      9. Product accuracy sentence reported only WAPE, where XGBoost looked
         worse, while RMSSE disagreed; it now says so when the two disagree.
      10. Method timeline on phones: end dates overlapped and the forecast
          label overflowed its bar.
- [x] Design review round 2. Ten remaining problems, by user impact:
      1. Nothing on the Overview said what the site is; a one-line kicker
         now does ("Reorder list for 90 Walmart products ...").
      2. Results at 768 px: headline figures wrapped ("10,502 / units").
      3. Results: the "XGBoost" tag beside each figure was ambiguous; the
         baseline is now "against 12,376 units for Weekday-mean-4".
      4. Results at 768 px: the three caveats were squeezed into narrow
         columns; they stack until 1024 px.
      5. Simulator on tablets: inputs ran full width above the result, so a
         change and its effect were a screen apart; side by side from 768 px.
      6. Simulator: the on-order count field was too narrow at 768 px.
      7. Method: "(Bound level: 95%)" repeated on every status, even where
         unused; stated once.
      8. Results charts: labels moved apart had no link to their points;
         leader lines added.
      9. Method timeline on phones: the forecast bar label overflowed.
      10. Lead-time note on Results claimed costs always rise; now shown only
          if the data say so for every model.
      10-second check at 375 and 1440 px: the first screen shows what the
      site is, that HOBBIES_1_370_TX_1 comes first, and to order 51 units.
- [x] Browser tests (`web/e2e/site.spec.ts`, Playwright on installed Chrome): filtering, status recalculation, opening a product, simulator, shared URLs, not-found, theme, mobile navigation and filters, skip link, sub-path loading. 25 pass.
- [x] Accessibility: axe (WCAG 2.1 A/AA) on 6 pages x 2 themes, no violations. Lighthouse 13.9 (`web/scripts/lighthouse.mjs`, scores in `docs/lighthouse.json`): performance 95-100 mobile, 100 desktop; accessibility, best practices and SEO 100. Measured on a local server.
- [x] Sub-path build check: built with `NEXT_PUBLIC_BASE_PATH=/stocksense`; tests run under that path with no failed requests.
- [x] `make web`, `make web-test` (also web-serve, web-lighthouse, web-screenshots); final screenshots in `docs/screenshots`
- [x] Merged into main (fast-forward) and pushed to GitHub with phase-5-web and the phase3-frozen and phase4-frozen tags.

## GitHub

Repository: https://github.com/sanchitgarg23/stocksense (renamed from `stock`).

## Audit follow-up (19 Dec 2026)

- [x] Regression test for the Results build hang. The chart-label spacing
      loop ran forever when two labels sat at a pixel y where
      `(y + 15) - y < 15` in floating point. Fixed earlier with a bounded loop
      but with no test. The helpers now live in `web/src/lib/chartLayout.ts`;
      `chartLayout.test.ts` uses an input proven to spin the old loop
      (pixel y = 59.29071365638183), plus the exported trade-off data at
      desktop and phone sizes.
- [x] Reran every check with saved logs (`make checks`, `docs/verification/`), 19 Dec 2026 11:44-11:47 IST at b0047cd: all passed.
- [x] README test and Lighthouse figures now come from those logs, with the date and commit.
