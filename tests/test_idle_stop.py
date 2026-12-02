#!/usr/bin/env python3
"""
Validate per-model idle auto-stop (``idle_stop_seconds``).

Feature
-------
A model entry can set ``idle_stop_seconds: N``. When the model has **answered
no prompt for N seconds** — i.e. N seconds after the response to the last
``/v1/chat/completions`` request was fully delivered (NOT N seconds after its
last log line) — AND no request to that model is in flight, the router stops
the model to free RAM. The idle clock starts when the model became ready, so
a model that is still loading is "running" and is never auto-stopped. The
next request lazily restarts it (the active pointer is left in place, so the
*same* model comes back). Only models the router itself started are ever
touched; an adopted external backend is never auto-stopped.

This test runs an ISOLATED router on :18788 with mock backends on
:18084-18087 (tests/config.idle.yaml; never touches the real :8080/:8081
servers):

  idle-a : router-owned, idle_stop_seconds=4, every reply delayed 8 s
           (its log is quiet WHILE a request is in flight)
  idle-b : NO idle_stop_seconds
  idle-c : started EXTERNALLY by this test -> adopted by the router
  idle-d : router-owned, idle_stop_seconds=4, heartbeat log line every 1 s
           (log mtime ALWAYS fresh) -> must still be auto-stopped

Checks
------
  1. /admin/status exposes idle_stop_seconds per model (4 / None / 4 / 4)
  2. a request IN FLIGHT is never idle-stopped, even though it has long
     outlived the idle window since the previous answer
  3. after the in-flight request finishes, the idle model is auto-stopped
     N s after the last ANSWERED prompt
  4. the active pointer still names that model after the auto-stop (the next
     request must restart *this* model, not the default)
  5. the next request lazily restarts the model and it serves again
  6. an adopted (external) backend is never auto-stopped
  7. a model WITHOUT idle_stop_seconds is never auto-stopped
  8. bad idle_stop_seconds values (0, negative, non-numeric) are rejected by
     config validation; a positive integer is accepted
  9. a model whose log is still being written (fresh mtime) is auto-stopped
     N s after its last answered prompt: the idle clock is NOT the log mtime
 10. a STREAMING answer resets the idle clock (model survives the window
     after the streamed response completes, then is stopped)
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))          # tests/ (this script's dir)
# Ensure the config's `python3 mock_llm.py` model commands resolve to THIS python
# (the venv/runner that has the deps), not a bare system python.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
PY = sys.executable
MOCK = os.path.join(ROOT, "mock_llm.py")
CFG = os.path.join(ROOT, "config.idle.yaml")

ROUTER_PORT = 18788
PORT_A, PORT_B, PORT_C, PORT_D = 18084, 18085, 18086, 18087
BASE = f"http://127.0.0.1:{ROUTER_PORT}"
IDLE = 4                # idle_stop_seconds for idle-a / idle-c (config.idle.yaml)
RESPOND_DELAY = 8       # idle-a's per-request delay (config.idle.yaml)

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
    """Kill anything currently bound to `port` (leftover mock / router)."""
    subprocess.run(["pkill", "-f", f"mock_llm.py.*--port {port}\\b"], capture_output=True)
    subprocess.run(
        [PY, "-m", "llm_router", "stop", "--port", str(port)],
        capture_output=True, timeout=30,
    )
    time.sleep(0.5)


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


def chat(model: str, wait: float = 30.0) -> tuple:
    """POST a (non-streaming) chat completion; returns (status_code, text)."""
    r = httpx.post(
        f"{BASE}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "ping"}]},
        timeout=wait,
    )
    try:
        data = r.json()
        text = data["choices"][0]["message"]["content"]
    except Exception:
        text = r.text
    return r.status_code, text


def chat_async(model: str) -> dict:
    """Same as chat(), in a background thread (for in-flight timing)."""
    out = {}
    def run():
        out["result"] = chat(model)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    out["thread"] = t
    return out


def chat_stream(model: str, wait: float = 30.0) -> tuple:
    """POST a STREAMING chat completion; returns (status_code, full_text).

    The router's idle clock must reset when the LAST chunk of such a response
    has been delivered — this exercises that path (hermes streams by default).
    """
    with httpx.stream(
        "POST",
        f"{BASE}/v1/chat/completions",
        json={"model": model, "stream": True,
              "messages": [{"role": "user", "content": "ping"}]},
        timeout=wait,
    ) as r:
        text = ""
        for line in r.iter_lines():
            if line.startswith("data: "):
                payload = line[len("data: "):].strip()
                if payload == "[DONE]":
                    break
                try:
                    delta = json.loads(payload)["choices"][0]["delta"].get("content")
                    if delta:
                        text += delta
                except Exception:
                    pass
        return r.status_code, text


def wait_until(fn, timeout=20.0, label="condition"):
    """Poll fn() every 0.5 s until it returns a truthy value or timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = fn()
        if v:
            return v
        time.sleep(0.5)
    return fn()


def start_router():
    log = open(os.path.join(ROOT, "idle_stop_router.log"), "ab")
    p = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", CFG, "--port", str(ROUTER_PORT)],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=ROOT,
    )
    return p, log


def start_external_mock(model: str, port: int):
    log = open(os.path.join(ROOT, "idle_stop_ext_mock.log"), "ab")
    p = subprocess.Popen(
        [PY, MOCK, "--host", "127.0.0.1", "--port", str(port), "--model", model],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=ROOT,
    )
    return p, log


def check_config_validation() -> None:
    """load_config must reject bad idle_stop_seconds and accept a good one."""
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, ".."))
    from llm_router.config import load_config
    base = {
        "router": {"port": 18999, "default_model": "x",
                   "log_dir": os.path.join(ROOT, "logs.idleval")},
        "models": [{"name": "x", "upstream_model": "x", "port": 18099,
                    "command": f"{PY} {MOCK} --host 127.0.0.1 --port 18099 --model x"}],
    }
    tmp = tempfile.mkdtemp(prefix="idleval-")
    try:
        for bad in (0, -5, "1800", 1800.0, True):
            d = yaml.safe_load(yaml.safe_dump(base))
            d["models"][0]["idle_stop_seconds"] = bad
            path = os.path.join(tmp, "_bad.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(d, f)
            try:
                load_config(path)
                check(False, f"config validation rejects idle_stop_seconds={bad!r}")
            except ValueError:
                check(True, f"config validation rejects idle_stop_seconds={bad!r}")
        d = yaml.safe_load(yaml.safe_dump(base))
        d["models"][0]["idle_stop_seconds"] = 1800
        path = os.path.join(tmp, "_ok.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(d, f)
        cfg = load_config(path)
        check(cfg.models[0].idle_stop_seconds == 1800,
              "config validation accepts idle_stop_seconds=1800")
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    for p in (ROUTER_PORT, PORT_A, PORT_B, PORT_C, PORT_D):
        free_port(p)

    router, rlog = start_router()
    ext_c = None
    try:
        if not wait_http(f"{BASE}/health"):
            check(False, "router /health came up", "never healthy")
            return 1
        # preload starts idle-a in the background; wait for it to be running
        got = wait_until(
            lambda: (lambda s: model_status(s, "idle-a").get("running"))(admin_status()),
            timeout=30.0,
        )
        check(bool(got), "idle-a (default) is running after preload")
        st = admin_status()

        # --- 1. status exposes the new per-model field
        check(model_status(st, "idle-a").get("idle_stop_seconds") == IDLE,
              "status: idle-a exposes idle_stop_seconds=4")
        check(model_status(st, "idle-b").get("idle_stop_seconds") is None,
              "status: idle-b exposes idle_stop_seconds=None (unset)")
        check(model_status(st, "idle-c").get("idle_stop_seconds") == IDLE,
              "status: idle-c exposes idle_stop_seconds=4")
        check(model_status(st, "idle-d").get("idle_stop_seconds") == IDLE,
              "status: idle-d exposes idle_stop_seconds=4")

        # --- 2. in-flight protection: request takes 8 s; more than IDLE s
        #        have passed since the model's last answer while it runs.
        r1 = chat_async("idle-a")
        time.sleep(6.0)   # 6 s into an 8 s request: idle condition already met
        m = model_status(admin_status(), "idle-a")
        check(bool(m.get("running")),
              "in-flight request is NEVER idle-stopped",
              f"running={m.get('running')} at t+6s of an {RESPOND_DELAY}s request")
        r1["thread"].join(30)
        code, text = r1["result"]
        check(code == 200 and "[mock:mock-a]" in text,
              "in-flight request completed (200, model rewrite intact)",
              f"code={code} text={text[:80]!r}")

        # --- 3. auto-stop IDLE s after the last ANSWERED prompt
        stopped = wait_until(
            lambda: not model_status(admin_status(), "idle-a").get("running"),
            timeout=20.0,
        )
        check(bool(stopped),
              f"idle model auto-stopped {IDLE}s after the last answered prompt")
        m = model_status(admin_status(), "idle-a")
        check(not port_open(PORT_A), "auto-stopped model's port is closed",
              f"port {PORT_A} still open")

        # --- 4. the active pointer survives the auto-stop (same model resumes)
        check(admin_status().get("active") == "idle-a",
              "active pointer still names idle-a after the auto-stop")

        # --- 5. next request lazily restarts the model and it serves again
        r2 = chat_async("idle-a")
        r2["thread"].join(30)
        code, text = r2["result"]
        check(code == 200 and "[mock:mock-a]" in text,
              "next request lazily restarted the model and it served again",
              f"code={code} text={text[:80]!r}")
        check(port_open(PORT_A), "restarted model's port is open again")

        # --- 6. an adopted (external) backend is never auto-stopped
        ext_c, _ = start_external_mock("mock-c", PORT_C)
        check(wait_http(f"http://127.0.0.1:{PORT_C}/health", tries=40),
              "external mock (idle-c backend) is up")
        code, text = chat("idle-c")
        check(code == 200 and "[mock:mock-c]" in text,
              "request to idle-c adopted by the router and served",
              f"code={code} text={text[:80]!r}")
        m = model_status(admin_status(), "idle-c")
        check(bool(m.get("external")) and bool(m.get("running")),
              "idle-c is marked external + running (adopted, not spawned)")
        time.sleep(2 * IDLE + 2)   # well beyond the idle window
        m = model_status(admin_status(), "idle-c")
        check(bool(m.get("running")) and port_open(PORT_C),
              "adopted (external) backend is NEVER auto-stopped",
              f"running={m.get('running')} port_open={port_open(PORT_C)}")

        # --- 7. a model WITHOUT the setting is never auto-stopped
        r = httpx.post(f"{BASE}/admin/switch", json={"model": "idle-b"}, timeout=60)
        check(r.status_code == 200, "switch to idle-b (no idle_stop_seconds)")
        check(bool(model_status(admin_status(), "idle-b").get("running")),
              "idle-b is running after switch")
        time.sleep(2 * IDLE + 2)
        check(bool(model_status(admin_status(), "idle-b").get("running")),
              "model WITHOUT idle_stop_seconds is never auto-stopped")

        # --- 9. log activity must NOT keep the model alive: idle-d writes a
        #        heartbeat line every 1 s, so its log mtime is ALWAYS fresh,
        #        but it must still be stopped IDLE s after its last answer.
        #        Its single request is STREAMING (the real client's path), so
        #        this also proves a streamed answer resets the clock.
        r = httpx.post(f"{BASE}/admin/switch", json={"model": "idle-d"}, timeout=60)
        check(r.status_code == 200, "switch to idle-d (heartbeat-logging model)")
        code, text = chat_stream("idle-d")
        check(code == 200 and "[mock:mock-d]" in text,
              "streaming request to idle-d answered (200, model rewrite intact)",
              f"code={code} text={text[:80]!r}")
        t_answer = time.time()
        # Still inside the idle window after the streamed answer completed:
        # if the streaming answer had NOT reset the clock, the model would
        # have been stopped IDLE s after it became ready (≈ before this point).
        time.sleep(IDLE / 2 + 1)
        m = model_status(admin_status(), "idle-d")
        check(bool(m.get("running")),
              "streaming answer resets the idle clock (model alive ~3s after it)",
              f"running={m.get('running')} at t+{time.time() - t_answer:.1f}s "
              f"of a {IDLE}s window")
        stopped = wait_until(
            lambda: not model_status(admin_status(), "idle-d").get("running"),
            timeout=20.0,
        )
        check(bool(stopped),
              f"idle-d auto-stopped {IDLE}s after its last answered prompt, "
              f"even though its log is still being written")
        logp = os.path.join(ROOT, "logs.idle", "idle-d.log")
        if os.path.exists(logp):
            log_age = time.time() - os.path.getmtime(logp)
            check(log_age < 3.0,
                  "idle-d's log mtime was still FRESH (<3s old) when it was "
                  "stopped — the idle clock is not the log",
                  f"log age {log_age:.1f}s")
        else:
            check(False, "idle-d log file exists for the mtime assertion",
                  f"missing {logp}")

        # --- 8. config validation of the new field
        check_config_validation()
    finally:
        kill_proc(router)
        kill_proc(ext_c)
        for p in (ROUTER_PORT, PORT_A, PORT_B, PORT_C, PORT_D):
            free_port(p)

    print(f"\nRESULT: {PASSED} passed, {FAILED} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
