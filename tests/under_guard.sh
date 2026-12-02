#!/usr/bin/env bash
# under_guard.sh — run a test suite while asserting that pre-existing
# llm-router instances (and their model listeners) survive untouched.
#
# Usage:
#   bash tests/under_guard.sh <suite command...>
#   bash tests/under_guard.sh python tests/test_idle_stop.py
#   bash tests/under_guard.sh bash tests/run_test.sh
#
# Before running the suite it snapshots:
#   * every `llm-router serve` / `run` (router instance) process
#   * every `llm-router watch` process
#   * every dashboard server (foreground CLI and the `-d` uvicorn child)
#   * the listener pids on the live model ports 8080 (splash) / 8081 (llama)
# After the suite it requires every pre-existing entry to be byte-identical
# in the post-snapshot (same pid, same command). If the suite killed or
# restarted ANY pre-existing process — e.g. an unscoped `llm-router stop`
# reaching a live router — the guard fails with exit 3, regardless of the
# suite's own result. Otherwise the suite's exit code is returned.
#
# On a machine with no live instances (e.g. CI) the snapshot is empty and
# the guard is a no-op pass.
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"

MODEL_PORTS=(8080 8081)

snapshot() {
  {
    ps -A -o pid= -o command= \
      | grep -E "llm_router (serve|run|watch|dashboard)\b|llm_router\.dashboard:|llm-router dashboard" \
      | grep -v grep
    for p in "${MODEL_PORTS[@]}"; do
      lsof -nP -iTCP:"$p" -sTCP:LISTEN -t 2>/dev/null | sed "s/^/LISTEN-$p /"
    done
  } | sort | uniq
}

echo "under_guard: snapshotting pre-existing router/watch/dashboard/model processes..."
pre="$(snapshot)"
if [ -n "$pre" ]; then
  echo "under_guard: protecting:"
  echo "$pre" | sed 's/^/    /'
else
  echo "under_guard: no pre-existing instances found (guard is a no-op, e.g. CI)"
fi

"$@"
rc=$?

post="$(snapshot)"

missing=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if ! grep -qxF "$line" <<<"$post"; then
    echo "GUARD FAIL: pre-existing process gone or changed during the test run:" >&2
    echo "    $line" >&2
    missing=1
  fi
done <<<"$pre"

if [ "$missing" -ne 0 ]; then
  echo "under_guard: FAILED (exit 3) — the suite touched pre-existing llm-router/model processes." >&2
  echo "under_guard: usual cause: an unscoped 'llm-router stop' (or dashboard stop) in test cleanup." >&2
  exit 3
fi
echo "under_guard: OK — pre-existing instances untouched."
exit "$rc"
