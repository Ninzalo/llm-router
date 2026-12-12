#!/usr/bin/env python3
"""
Validate SAFE RESTART of a running model when its LAUNCH config changes.

Feature under test
------------------
Editing a model's startup ``command`` (or ``env``) in the config — e.g. through
the dashboard's Config tab — must make the running model pick up the new command
WITHOUT a router restart, and WITHOUT endangering anything:

  * a model whose ``command``/``env`` changed AND that the router itself started
    (owned) AND that is currently running is **restarted in place**: the old
    process is fully stopped, then a fresh one is spawned with the new command;
  * in-flight requests are given a grace window to **drain** first, so a
    generation in progress is not cut off mid-response;
  * a model the router did **not** start (an adopted / external backend) is
    **never** restarted — the router only ever kills processes it owns;
  * edits that do NOT touch the launch config (context_length, reasoning_effort,
    kind, idle_stop_seconds, …) are applied in place with **no** restart.

How it runs (hermetic, isolated)
--------------------------------
A real router runs on an isolated 18xxx port with **mock** backends
(tests/mock_llm.py) — no real GGUF models, and the live :8080 / :8081 servers
are never touched. The mock's ``--model`` value is echoed by its ``/v1/models``,
so flipping ``--model v1`` -> ``--model v2`` in the command is a verifiable
marker that the NEW process (not the old one) is serving. ``--respond-delay``
simulates a slow generation so the drain can be observed. Everything is cleaned
up (mocks are pkill'd by port pattern), so no stray 18xxx listener is left.

Checks
------
 1. baseline: the default model is preloaded, owned, and serving its command's
    model marker
 2. RESTART: changing ``command`` replaces the running process (new marker)
 3. RESTART: the replacement has a NEW pid (the old process fully exited)
 4. NO-RESTART: a non-launch edit (context_length) keeps the SAME process
 5. RESTART: changing ``env`` also restarts the model
 6. DRAIN: a request in flight when the command changes still completes (200)
 7. DRAIN: the restart is applied after the drain (backend = new marker)
 8. EXTERNAL: a command change does NOT restart an adopted external backend
 9. the router stayed healthy throughout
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

# Poll the config every 0.5s in this test (production default is 30s) so the
# restart assertions below stay fast without weakening what they verify.
os.environ["LLM_ROUTER_CONFIG_WATCH_INTERVAL"] = "0.5"
# Keep the drain grace short enough for a fast test, long enough to be meaningful.
os.environ["LLM_ROUTER_RESTART_GRACE_S"] = "20"

ROOT = os.path.dirname(os.path.abspath(__file__))          # tests/
PY = sys.executable
MOCK = os.path.join(ROOT, "mock_llm.py")

ROUTER_PORT = 18798          # isolated router port (not used by other suites)
PORT_M1 = 18110              # mock backend for the owned model "m1"
PORT_EXT = 18111             # mock backend for the external model "m_ext"
BASE = f"http://127.0.0.1:{ROUTER_PORT}"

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
    """The model id the MOCK backend on `port` reports (its --model value).

    This is the restart marker: it reflects the process actually bound to the
    port, i.e. the command the router last spawned there.
    """
    try:
        code, body = get_json(f"http://127.0.0.1:{port}/v1/models", timeout=3.0)
    except Exception:
        return None
    if code != 200 or not isinstance(body, dict):
        return None
    data = body.get("data") or []
    return (data[0].get("id") if data else None)


def wait_backend_model(port: int, marker, timeout=25.0):
    """Poll the mock backend on `port` until it reports `marker`."""
    deadline = time.monotonic() + timeout
    val = None
    while time.monotonic() < deadline:
        val = backend_model(port)
        if val == marker:
            return val
        time.sleep(0.4)
    return val


def wait_pid_change(name: str, old_pid, timeout=25.0):
    """Poll /admin/status until `name` is running again with a pid != old_pid."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        m = model_status(admin_status(), name)
        pid = m.get("pid")
        if m.get("running") and pid is not None and pid != old_pid:
            return pid
        time.sleep(0.4)
    return None


def wait_v1_models_field(name: str, field, value, timeout=15.0):
    """Poll the router's /v1/models until `name`'s `field` == value."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            code, body = get_json(f"{BASE}/v1/models", timeout=3.0)
        except Exception:
            code, body = None, None
        if code == 200 and isinstance(body, dict):
            for m in body.get("data", []):
                if m.get("id") == name and m.get(field) == value:
                    return True
        time.sleep(0.4)
    return False


def mock_cmd(port: int, marker: str, extra: str = "") -> str:
    return f"{PY} {MOCK} --host 127.0.0.1 --port {port} --model {marker}{extra}"


def write_cfg(path, models, default="m1", preload=True):
    doc = {
        "router": {
            "host": "127.0.0.1",
            "port": ROUTER_PORT,
            "preload": preload,
            "default_model": default,
            "log_dir": "./logs",
        },
        "models": models,
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    os.replace(tmp, path)              # atomic, like the dashboard's save


def chat_async(model: str, wait: float = 30.0) -> dict:
    """POST a chat completion in a background thread; returns {thread, result}."""
    out: dict = {}

    def run():
        try:
            r = httpx.post(
                f"{BASE}/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": "ping"}]},
                timeout=wait,
            )
            out["result"] = (r.status_code, r.text[:120])
        except Exception as e:
            out["result"] = (-1, f"{type(e).__name__}: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    out["thread"] = t
    return out


def main() -> int:
    for p in (ROUTER_PORT, PORT_M1, PORT_EXT):
        free_port(p)

    tmp = tempfile.mkdtemp(prefix="llm_router_restart_")
    cfg_path = os.path.join(tmp, "config.yaml")
    rlog = open(os.path.join(tmp, "router.log"), "ab")

    # Baseline config: m1 (default, preloaded) on PORT_M1 with marker "v1";
    # m_ext is configured but NOT preloaded (we adopt it externally later).
    write_cfg(cfg_path, [
        {"name": "m1", "command": mock_cmd(PORT_M1, "v1"), "context_length": 131072},
        {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
    ])

    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", cfg_path,
         "--port", str(ROUTER_PORT)],
        stdout=rlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=tmp,
    )
    ext_proc = None
    try:
        if not wait_http(f"{BASE}/health"):
            check(False, "router /health came up", "never healthy")
            return 1

        # --- 1. baseline: m1 preloaded, owned, serving marker "v1" ---
        got = None
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            m = model_status(admin_status(), "m1")
            if m.get("running"):
                got = m
                break
            time.sleep(0.4)
        check(bool(got) and got.get("managed") is True,
              "baseline: m1 is preloaded, running and router-owned",
              f"m1={got}")
        pid1 = (got or {}).get("pid")
        check(wait_backend_model(PORT_M1, "v1") == "v1",
              "baseline: m1's backend serves its command's model marker (v1)",
              f"backend={backend_model(PORT_M1)}")

        # --- 2 + 3. RESTART on command change: v1 -> v2, new pid ---
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v2"), "context_length": 131072},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
        ])
        check(wait_backend_model(PORT_M1, "v2") == "v2",
              "RESTART: changing `command` replaces the running process (now v2)",
              f"backend={backend_model(PORT_M1)}")
        pid2 = wait_pid_change("m1", pid1)
        check(pid2 is not None,
              "RESTART: the replacement is a NEW process (new pid; old one exited)",
              f"pid1={pid1} pid2={pid2}")

        # --- 4. NO restart for a non-launch edit (context_length) ---
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v2"), "context_length": 200000},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
        ])
        refl = wait_v1_models_field("m1", "context_length", 200000)
        check(refl,
              "NO-RESTART: context_length edit is applied live (no restart needed)",
              "context_length not reflected")
        m = model_status(admin_status(), "m1")
        check(m.get("pid") == pid2 and m.get("running"),
              "NO-RESTART: a non-launch edit keeps the SAME process (pid unchanged)",
              f"pid before={pid2} after={m.get('pid')}")

        # --- 5. RESTART on env change ---
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v2"),
             "context_length": 200000, "env": {"LLM_ROUTER_TEST_ENV": "1"}},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
        ])
        pid3 = wait_pid_change("m1", pid2)
        check(pid3 is not None,
              "RESTART: changing `env` also restarts the model (new pid)",
              f"pid2={pid2} pid3={pid3}")

        # --- 6 + 7. DRAIN: an in-flight request completes before the restart ---
        # Make m1 slow (5s per reply), wait for it to be serving "v3", then fire
        # a request and change the command WHILE that request is in flight.
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v3", extra=" --respond-delay 5"),
             "context_length": 200000},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
        ])
        check(wait_backend_model(PORT_M1, "v3") == "v3",
              "drain setup: m1 restarted into the slow (respond-delay) v3 build",
              f"backend={backend_model(PORT_M1)}")

        req = chat_async("m1")            # ~5s generation, now in flight
        time.sleep(1.0)                   # let the request reach the backend
        inflight = model_status(admin_status(), "m1")
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v4"),
             "context_length": 200000},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext")},
        ])
        req["thread"].join(30)
        code, text = req.get("result", (-1, "no result"))
        check(code == 200,
              "DRAIN: the in-flight request completed (200) — not cut off by the restart",
              f"code={code} text={text!r}")
        check(wait_backend_model(PORT_M1, "v4") == "v4",
              "DRAIN: the restart was applied after the drain (backend now v4)",
              f"backend={backend_model(PORT_M1)}")

        # --- 8. EXTERNAL backend is NEVER restarted ---
        # Start a mock OUTSIDE the router on PORT_EXT, let the router adopt it,
        # then change m_ext's command: the external process must be left alone.
        elog = open(os.path.join(tmp, "ext_mock.log"), "ab")
        ext_proc = subprocess.Popen(
            [PY, MOCK, "--host", "127.0.0.1", "--port", str(PORT_EXT), "--model", "m_ext"],
            stdout=elog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=tmp,
        )
        check(wait_http(f"http://127.0.0.1:{PORT_EXT}/health", tries=40),
              "external setup: the out-of-router mock on PORT_EXT is up")
        # Adopt it (this also stops m1, which is fine — m1 is no longer needed).
        httpx.post(f"{BASE}/admin/models/m_ext/start", timeout=60)
        m = model_status(admin_status(), "m_ext")
        check(bool(m.get("external")) and bool(m.get("running")),
              "external setup: m_ext is adopted as an external (not router-owned) model",
              f"m_ext={m}")
        ext_pid = ext_proc.pid
        # Change m_ext's launch command. It is EXTERNAL, so the router must not
        # touch the running process.
        write_cfg(cfg_path, [
            {"name": "m1", "command": mock_cmd(PORT_M1, "v4"), "context_length": 200000},
            {"name": "m_ext", "command": mock_cmd(PORT_EXT, "m_ext-v2")},
        ])
        time.sleep(3.0)   # give the watcher time to (wrongly) restart it, if it would
        alive = ext_proc.poll() is None
        marker = backend_model(PORT_EXT)
        m = model_status(admin_status(), "m_ext")
        check(alive and marker == "m_ext" and bool(m.get("external")),
              "EXTERNAL: a command change does NOT restart an adopted external model",
              f"alive={alive} marker={marker} external={m.get('external')}")

        # --- 9. router stayed healthy throughout ---
        code, _ = get_json(f"{BASE}/health")
        check(code == 200, "router healthy after every restart / reload", f"code={code}")
        elog.close()
    finally:
        kill_proc(router)
        kill_proc(ext_proc)
        for p in (ROUTER_PORT, PORT_M1, PORT_EXT):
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