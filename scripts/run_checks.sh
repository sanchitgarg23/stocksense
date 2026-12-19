#!/usr/bin/env bash
# Run every check and keep its full output, so each figure quoted in the README
# has a log behind it. Logs go to docs/verification/<check>.log, each headed by
# the command, the commit and the start time, and ending with the exit code.
# Also refreshes docs/lighthouse.json and docs/screenshots/.
# Usage: scripts/run_checks.sh   (from the repo root; needs .venv, bun, Chrome)
set -uo pipefail

OUT=docs/verification
BASE_PATH=${WEB_BASE_PATH:-/stocksense}
PORT=${WEB_PORT:-4173}
mkdir -p "$OUT"
commit="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . ':!docs/verification' || echo ' + uncommitted changes')"
failed=()

run() {
  local name=$1; shift
  local log="$OUT/$name.log"
  {
    echo "# command: $*"
    echo "# commit:  $commit"
    echo "# started: $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo
  } > "$log"
  "$@" >> "$log" 2>&1
  local status=$?
  printf '\n# finished: %s, exit code %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$status" >> "$log"
  echo "$name: exit $status ($log)"
  [ "$status" -eq 0 ] || failed+=("$name")
}

run python-tests .venv/bin/python -m pytest -q
run web-build make web WEB_BASE_PATH="$BASE_PATH"
run web-unit-tests bash -c "cd web && bun test src"
run browser-tests bash -c "cd web && WEB_BASE_PATH=$BASE_PATH npx playwright test"

# Lighthouse and screenshots need the built site served.
(cd web && exec node scripts/serve.mjs --base "$BASE_PATH" --port "$PORT") > "$OUT/serve.tmp" 2>&1 &  # exec: $! is the server itself, so the trap stops it
server=$!
trap 'kill $server 2>/dev/null; rm -f "$OUT/serve.tmp"' EXIT
for _ in $(seq 1 50); do curl -sf "http://localhost:$PORT$BASE_PATH/" > /dev/null && break; sleep 0.2; done

run lighthouse bash -c "cd web && node scripts/lighthouse.mjs http://localhost:$PORT$BASE_PATH ../docs/lighthouse.json"
rm -rf docs/screenshots
run screenshots bash -c "cd web && node scripts/screenshots.mjs ../docs/screenshots http://localhost:$PORT$BASE_PATH"

if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED: ${failed[*]}"
  exit 1
fi
echo "All checks passed."
