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
- [ ] Screenshots: every page at 375, 768, 1440 px, light and dark
- [ ] Design review round 1 (10 worst problems, incl. overlapping runway header)
- [ ] Design review round 2
- [ ] Browser tests (filtering, product, simulator, shared URLs, theme, mobile nav)
- [ ] Accessibility checks (axe) and Lighthouse scores
- [ ] Sub-path build check (/stocksense)
- [ ] `make web`, `make web-test`
- [ ] Merge into main; push when a GitHub remote exists

## GitHub

No remote is configured, and this machine has no GitHub sign-in (no SSH key
accepted, no `gh`). Pushing needs the owner to create the repository and sign
in.
