# Phase 6 progress (launch)

Branch `phase-6-launch`, fast-forwarded into `main` after each step and pushed.
Models, frozen rules and past results are not changed.

- [x] README test and Lighthouse lines from the logged run of 19 Dec 2026
      (`docs/verification/`).
- [x] Repository renamed to `stocksense` by the owner; git remote now
      https://github.com/sanchitgarg23/stocksense.git (fetch, tags and push
      checked). Links in README and docs use the new name. Site base path is
      `/stocksense`; the Pages build takes it from the repository name.
- [x] CI (GitHub Actions): `.github/workflows/ci.yml`. Ruff (correctness rules) and pytest on synthetic fixtures, with a guard that fails if real data is present; web type check, bun tests, static build, Playwright. pip, npm cache. Badge in README. Lint found 2 issues: an unused test import (removed) and an unused variable in compare.py (renamed `_selected`; its lookup still runs, so behaviour is unchanged).
- [x] GitHub Pages deployment and live-site check (see below). `.github/workflows/pages.yml` is in place (build from `main` with the committed JSON, base path from the repository name). Its first run failed at `configure-pages` with "Get Pages site failed ... Not Found": Pages is not yet switched to "GitHub Actions" in the repository settings, which only the owner can do. Live link added to the top of the README.
- CI result: run #4 on `main` at a49e1f4 passed, both jobs (https://github.com/sanchitgarg23/stocksense/actions/runs/50454547368). Runs 1–3 were cancelled by later pushes (one run per branch at a time).
- Checks rerun with `make checks` on 19 Dec 2026, 11:59–12:03 IST, at a49e1f4: 321 Python tests, 27 web unit tests, 27 browser tests passed (3 phone-only skipped in the desktop run); README updated.
- [x] On-order marker: a hollow square with "+N" above the runway and a dashed line through it, nudged inside the bar on day 1 (was a thin grey line hidden on the left edge). Phone accuracy table: each model becomes a block of "column: value" lines below 640px (ARIA table roles kept). Browser tests for both. New screenshots of the changed pages only (product, simulator, results).
- [x] MIT LICENSE (code only); README "Data and licences": M5 follows Kaggle's competition rules, raw files not included, and exactly which derived values the site JSON contains. 30-second GIF of Overview -> Product -> Simulator (`docs/flow.gif`, `web/scripts/record_flow.mjs`, Chrome screencast + ffmpeg).
- [ ] Repository description and topics: need the owner's GitHub sign-in; text in the Phase 6 report.
- [x] Interview pack (`docs/interview.md`): 3 resume bullets and 12 questions, every figure from the exported JSON or the check logs.

## Live-site check, 19 Dec 2026 (after the owner enabled Pages; deploy run #5 passed)

https://sanchitgarg23.github.io/stocksense/, checked with Playwright in Google Chrome:

- All routes answer 200: Overview, Results, Method, Simulator, product pages;
  `/results` redirects to `/results/`; unknown paths and unknown product IDs
  give the site's 404 page. Data files (`metadata.json`, `overview.json`,
  `model_comparison.json`, `inventory.json`, `series/*.json`) load as JSON.
- Overview shows "15 of 90 products need attention: 2 critical and 13 at
  risk" with 90 product rows. Four product links clicked from the list (rows
  1, 8, 43, 90, one of each status) open the right page with chart and
  runway; each status matches `overview.json`.
- Direct reload of `/product/FOODS_3_090_CA_1/`: 200, same content.
- Shared simulator URL `?id=FOODS_3_090_CA_1&oh=40&oo=10&od=3&lt=14&sl=0.98`
  restores every input; editing on-hand updates the URL, and the new URL
  reproduces the same order in a new tab. Product -> simulator link carries
  the product and lead time.
- Dark mode follows the system setting; the toggle switches it and the choice
  persists across pages.
- 375 px phone: no horizontal page overflow on any page; the Results accuracy
  table has no inner scroll; the menu opens.
- No failed requests other than cancelled Next.js prefetches, and no console
  errors except the expected 404 on the unknown-path check.
- No broken path found, so nothing was changed or redeployed.
- README: CI badge shows "passing"; every external link answers 200 and every
  relative link points to a tracked file.
- `make checks` left its local static server running after it finished
  (it stopped the subshell, not the server). Fixed with `exec` in
  `scripts/run_checks.sh`.
