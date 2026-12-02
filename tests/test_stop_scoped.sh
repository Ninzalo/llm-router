#!/usr/bin/env bash
# Regression: `llm-router stop --port N` must reap ONLY the router on port N.
#
# The ps-scan leg of the stop discovery used to ignore the port scope: it
# matched EVERY `serve`/`run` server process on the machine, so a scoped
# `stop --port 18xxx` (used by the test suites' cleanup) SIGTERMed the live
# user router on another port, whose graceful shutdown then stopped the model
# the user was actively using. This test proves a scoped stop is surgical:
#
#   A = :18795  daemon (`llm-router run`, has a pidfile)
#   B = :18796  foreground `serve` (NO pidfile — discovered by the ps scan)
#
# `llm-router stop --port 18796` must stop B and leave A (and anything else)
# running. A/B discovery legs are both covered: B proves the ps-scan leg is
# scoped, A proves a scoped stop of a *different* port leaves the pidfile-leg
# instance alone.
#
# Safety: the script only ever (a) stops instances scoped to 18795/18796 and
# (b) kills whatever listens on 18795/18796. It NEVER runs an unscoped
# `llm-router stop`, so a live router/model on other ports is out of reach.
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
export PATH="$(dirname "$PY"):$PATH"

PORT_A=18795
PORT_B=18796
BLOG="$SCRIPT_DIR/stop_scoped_serve_$PORT_B.log"
FAILURES=0

kill_port() {
  local pids
  pids="$(lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | tr '\n' ' ')"
  [ -n "${pids// /}" ] && kill -TERM $pids 2>/dev/null
}

port_open() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN -t >/dev/null 2>&1
}

health() {
  curl -sf --max-time 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

wait_health() {
  for _ in $(seq 1 60); do
    if health "$1"; then return 0; fi
    sleep 0.5
  done
  return 1
}

check() { # check <cond: 0/1> <label>
  if [ "$1" -eq 0 ]; then
    echo "PASS: $2"
  else
    echo "FAIL: $2"
    FAILURES=$((FAILURES + 1))
  fi
}

pid_a=""
pid_b=""
cleanup() {
  [ -n "$pid_b" ] && kill "$pid_b" 2>/dev/null
  "$PY" -m llm_router stop --port "$PORT_A" >/dev/null 2>&1 || true
  "$PY" -m llm_router stop --port "$PORT_B" >/dev/null 2>&1 || true
  kill_port "$PORT_A"
  kill_port "$PORT_B"
}
trap cleanup EXIT

echo "[1/5] cleaning test ports $PORT_A/$PORT_B..."
kill_port "$PORT_A"
kill_port "$PORT_B"
rm -f "$BLOG"
sleep 1

echo "[2/5] starting instance A (daemon, pidfile) on $PORT_A..."
"$PY" -m llm_router run --config config.test.yaml --host 127.0.0.1 --port "$PORT_A" --no-preload
check $? "daemon A started (run rc=0)"
wait_health "$PORT_A"; check $? "instance A :$PORT_A healthy"

echo "[3/5] starting instance B (foreground serve, no pidfile) on $PORT_B..."
"$PY" -m llm_router serve --config config.test.yaml --host 127.0.0.1 --port "$PORT_B" --no-preload \
  >"$BLOG" 2>&1 &
pid_b=$!
wait_health "$PORT_B"; check $? "instance B :$PORT_B healthy"
pid_a="$(lsof -nP -iTCP:"$PORT_A" -sTCP:LISTEN -t 2>/dev/null | head -1)"

echo "[4/5] llm-router stop --port $PORT_B  (scoped to B only)..."
"$PY" -m llm_router stop --port "$PORT_B"
for _ in $(seq 1 20); do port_open "$PORT_B" || break; sleep 0.5; done
check "$([ -n "$pid_b" ] && ! kill -0 "$pid_b" 2>/dev/null && ! port_open "$PORT_B"; echo $?)" \
  "instance B :$PORT_B is down"
check "$(health "$PORT_A"; echo $?)" \
  "instance A :$PORT_A is STILL UP after the scoped stop (other routers are untouched)"
if [ -n "$pid_a" ]; then
  check "$(kill -0 "$pid_a" 2>/dev/null; echo $?)" \
    "instance A's original pid ($pid_a) is still alive (same process, not a restart)"
fi

echo "[5/5] stopping instance A (scoped)..."
"$PY" -m llm_router stop --port "$PORT_A"
for _ in $(seq 1 20); do port_open "$PORT_A" || break; sleep 0.5; done
check "$(! port_open "$PORT_A"; echo $?)" "instance A :$PORT_A down after scoped stop"

echo
if [ "$FAILURES" -eq 0 ]; then
  echo "RESULT: PASS — a scoped stop reaps exactly the scoped instance"
else
  echo "RESULT: FAIL ($FAILURES failure(s))"
fi
exit "$FAILURES"
