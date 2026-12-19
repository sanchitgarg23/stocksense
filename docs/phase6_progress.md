# Phase 6 progress (launch)

Branch `phase-6-launch`, fast-forwarded into `main` after each step and pushed.
Models, frozen rules and past results are not changed.

- [x] README test and Lighthouse lines from the logged run of 19 Dec 2026
      (`docs/verification/`).
- [ ] Repository renamed to `stocksense`: links updated. When this step ran,
      GitHub still served the repository as `sanchitgarg23/stock` and
      `sanchitgarg23/stocksense` returned 404, so the git remote stays on the
      old address (GitHub redirects it after a rename). The site's base path
      is `/stocksense`; the Pages build takes it from the repository name.
- [x] CI (GitHub Actions): `.github/workflows/ci.yml`. Ruff (correctness rules) and pytest on synthetic fixtures, with a guard that fails if real data is present; web type check, bun tests, static build, Playwright. pip, npm cache. Badge in README. Lint found 2 issues: an unused test import (removed) and an unused variable in compare.py (renamed `_selected`; its lookup still runs, so behaviour is unchanged).
- [ ] GitHub Pages deployment and live-site check
- [x] On-order marker: a hollow square with "+N" above the runway and a dashed line through it, nudged inside the bar on day 1 (was a thin grey line hidden on the left edge). Phone accuracy table: each model becomes a block of "column: value" lines below 640px (ARIA table roles kept). Browser tests for both. New screenshots of the changed pages only (product, simulator, results).
- [x] MIT LICENSE (code only); README "Data and licences": M5 follows Kaggle's competition rules, raw files not included, and exactly which derived values the site JSON contains. 30-second GIF of Overview -> Product -> Simulator (`docs/flow.gif`, `web/scripts/record_flow.mjs`, Chrome screencast + ffmpeg).
- [ ] Repository description and topics: need the owner's GitHub sign-in; text in the Phase 6 report.
- [ ] Interview pack (`docs/interview.md`)
