#!/usr/bin/env python3
"""
Validate TRANSIENT MODEL STATES: the "starting" / "stopping" lifecycle tags
the dashboard shows in the model Status column.

Feature under test
------------------
The manager reports a per-model transient ``state`` via /admin/status:

  * ``"starting"`` — from spawn until the backend is ready (or the start
    fails; the state is always cleared, so no stale tag can linger);
  * ``"stopping"`` — from SIGTERM until the process has actually exited;
  * absent (None) — the model is settled (stopped, running, or adopted).

The dashboard renders these as yellow tags (statusBadge in dashboard.html);
this suite validates the BACKEND half: the state is observable during the
transitional windows and cleared afterwards, and untouched models never get
a state at all.

How it runs (hermetic, isolated)
--------------------------------
A real router on an isolated 18xxx port with **mock** backends — the live
:8080 / :8081 servers are never touched. The slow-start model uses the
mock's ``--delay`` (binds its port only after the delay, so the startup
window is wide), the slow-stop model ``--term-delay`` (holds SIGTERM before
exiting, so the teardown window is wide). The start/stop admin calls block
until done, so each is fired from a background thread while the main thread
polls /admin/status — exactly how the dashboard observes the transition.

Checks
------
 1. STARTING: "starting" is observable while the slow model spawns
    (before its port is bound)
 2. STARTING: during the window the process is already up (running=True)
    but not yet serving (port closed)
 3. READY: after start returns, the state is cleared (None), the model is
    running and serving its marker
 4. STOPPING: "stopping" is observable while the slow-exit model is torn
    down (its port is still open — SIGTERM held)
 5. GONE: after stop returns, the state is cleared (None), not running,
    port closed
 6. NO SPURIOUS STATE: a model that was never started reports state=None
 7. the router stayed healthy throughout
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import httpx
import yaml

# The Hermes terminal may inject a PYTHONPATH that shadows the project venv with
# a broken interpreter's site-packages. Strip it so the router + mock subprocesses
# import the project's own deps. No-op in CI (unset there).
os.environ.pop("PYTHONPATH", None)

ROOT = os.path.dirname(os.path.abspath(__file__))          # tests/
PY = sys.executable
MOCK = os.path.join(ROOT, "mock_llm.py")

ROUTER_PORT = 18800          # isolated router port (not used by other suites)
PORT_SLOW = 18123            # mock backend for "slow": --delay 4 --term-delay 3
PORT_PLAIN = 18124           # mock backend for "plain": never started here
BASE = f"http://127.0.0.1:{ROUTER_PORT}"

START_DELAY = 4.0            # mock binds PORT_SLOW only after this (startup window)
TERM_DELAY = 3.0             # mock holds SIGTERM this long before exiting

PASSED = 0
FAILED = 0


def check(cond, label, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"PASS: {label}")
    else:
        FAILED += 1
        print(f"FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def get_json(url, timeout=4.0):
    r = httpx.get(url, timeout=timeout)
    return r.status_code, (r.json() if r.status_code == 200 else None)


def wait_http(url, tries=80, delay=0.25):
    for _ in range(tries):
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(delay)
    return False


def free_port(port: int) -> None:
    """Kill anything bound to `port` (leftover mock / router) — stray-port safe."""
    subprocess.run(["pkill", "-f", f"mock_llm.py.*--port {port}\\b"], capture_output=True)
    subprocess.run(
        [PY, "-m", "llm_router", "stop", "--port", str(port)],
        capture_output=True, timeout=30,
    )
    time.sleep(0.4)


def port_open(port: int) -> bool:
    s = socket.socket()
    s.settimeout(1.0)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def kill_proc(p) -> None:
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        p.wait(timeout=8)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass


def model_status(status: dict, name: str) -> dict:
    for m in status.get("models", []):
        if m.get("name") == name:
            return m
    return {}


def admin_status() -> dict:
    return httpx.get(f"{BASE}/admin/status", timeout=5.0).json()


def backend_model(port: int):
    """The model id the MOCK backend on `port` reports (its --model value)."""
    try:
        r = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=3.0)
        code, body = r.status_code, (r.json() if r.status_code == 200 else None)
    except Exception:
        return None
    if code != 200 or not isinstance(body, dict):
        return None
    data = body.get("data") or []
    return (data[0].get("id") if data else None)


def write_cfg(path) -> None:
    doc = {
        "router": {
            "host": "127.0.0.1",
            "port": ROUTER_PORT,
            "preload": False,
            "default_model": "slow",
            "log_dir": "./logs",
        },
        "models": [
            {"name": "slow",
             "command": (f"{PY} {MOCK} --host 127.0.0.1 --port {PORT_SLOW} "
                         f"--model s1 --delay {START_DELAY} --term-delay {TERM_DELAY}"),
             "upstream_model": "s1", "context_length": 4096},
            {"name": "plain",
             "command": f"{PY} {MOCK} --host 127.0.0.1 --port {PORT_PLAIN} --model p1",
             "upstream_model": "p1", "context_length": 4096},
        ],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    os.replace(tmp, path)              # atomic, like the dashboard's save


def admin_call(path: str, result: dict, done: threading.Event) -> None:
    """POST an admin endpoint from a background thread (it blocks until the
    model is ready / stopped); record the status code; set `done`."""
    try:
        result["code"] = httpx.post(f"{BASE}{path}", timeout=60).status_code
    except Exception as e:
        result["err"] = repr(e)
    finally:
        done.set()


def observe_transition(name: str, done: threading.Event, timeout=45.0) -> list:
    """Poll /admin/status until the background admin call finishes; return the
    (state, running, port_open) samples seen during the transition."""
    samples = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not done.is_set():
        m = model_status(admin_status(), name)
        samples.append((m.get("state"), m.get("running"), port_open(PORT_SLOW)))
        time.sleep(0.15)
    return samples


def main() -> int:
    for p in (ROUTER_PORT, PORT_SLOW, PORT_PLAIN):
        free_port(p)

    tmp = tempfile.mkdtemp(prefix="llm_router_states_")
    cfg_path = os.path.join(tmp, "config.yaml")
    rlog = open(os.path.join(tmp, "router.log"), "ab")
    write_cfg(cfg_path)

    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", cfg_path,
         "--port", str(ROUTER_PORT)],
        stdout=rlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=tmp,
    )
    try:
        if not wait_http(f"{BASE}/health"):
            check(False, "router /health came up", "never healthy")
            return 1

        # --- 1+2. STARTING: observable while the slow model spawns ---------
        res, done = {}, threading.Event()
        t = threading.Thread(target=admin_call,
                             args=("/admin/models/slow/start", res, done))
        t.start()
        samples = observe_transition("slow", done)
        t.join(timeout=30)

        states = [s[0] for s in samples]
        check("starting" in states,
              "STARTING: 'starting' is observable in /admin/status while the "
              "model spawns (before its backend is ready)",
              f"states={sorted(set(map(str, states)))}")
        check(any(s == "starting" and run and not pop
                  for s, run, pop in samples),
              "STARTING: during the window the process is up (running=True) "
              "but not yet serving (port closed)",
              f"samples={samples[:6]}")

        # --- 3. READY: state cleared once the model serves ----------------
        m = model_status(admin_status(), "slow")
        check(res.get("code") == 200 and m.get("state") is None
              and m.get("running") and port_open(PORT_SLOW)
              and backend_model(PORT_SLOW) == "s1",
              "READY: after start returns, the state is cleared (None), the "
              "model is running and serving its marker",
              f"res={res} slow={m} port={port_open(PORT_SLOW)}")

        # --- 4+5. STOPPING: observable while the slow-exit model is torn --
        res2, done2 = {}, threading.Event()
        t2 = threading.Thread(target=admin_call,
                              args=("/admin/models/slow/stop", res2, done2))
        t2.start()
        samples2 = observe_transition("slow", done2)
        t2.join(timeout=30)

        states2 = [s[0] for s in samples2]
        check("stopping" in states2,
              "STOPPING: 'stopping' is observable in /admin/status while the "
              "model is torn down",
              f"states={sorted(set(map(str, states2)))}")
        check(any(s == "stopping" and pop
                  for s, run, pop in samples2),
              "STOPPING: during the window the backend is still up "
              "(slow SIGTERM exit — port still open)",
              f"samples={samples2[:6]}")

        # --- 6. GONE + no spurious state on an untouched model ------------
        m = model_status(admin_status(), "slow")
        mp = model_status(admin_status(), "plain")
        check(res2.get("code") == 200 and m.get("state") is None
              and not m.get("running") and not port_open(PORT_SLOW),
              "GONE: after stop returns, the state is cleared (None), the "
              "model is not running and its port is closed",
              f"res={res2} slow={m} port={port_open(PORT_SLOW)}")
        check(mp.get("state") is None and not mp.get("running"),
              "NO SPURIOUS STATE: a model that was never started reports "
              "state=None (no lingering tag)",
              f"plain={mp}")

        # --- 7. router healthy throughout ---------------------------------
        code, _ = get_json(f"{BASE}/health")
        check(code == 200, "router healthy after every step", f"code={code}")
    finally:
        kill_proc(router)
        for p in (ROUTER_PORT, PORT_SLOW, PORT_PLAIN):
            free_port(p)
        rlog.close()
        try:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass

    print(f"\nRESULT: {PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())