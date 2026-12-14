#!/usr/bin/env python3
"""
Validate LIVE config reload: add / remove / edit models take effect on a RUNNING
router without a restart, so a client's `/model --refresh` (GET /v1/models) shows
the new / updated / deleted model.

Feature under test
------------------
The router watches its config file (``cfg.source``) and re-applies it when it
changes on disk (``ModelManager.reload_from_file`` + the watcher task in
``app.py``). This is what makes edits made through the dashboard's Config tab
(the dashboard writes the config atomically with ``os.replace``) live: the next
``GET /v1/models`` reflects them. An invalid intermediate config is rejected and
the previous config is kept, so a bad edit never takes the router down.

How it runs (mock-free, hermetic)
---------------------------------
``preload: false`` is used, so the router never spawns a model backend — the test
exercises purely the model-LIST live-reload (no mock processes, no model ports
bound). Only the router itself runs, on an isolated 18xxx port; the live
:8080 / :8081 servers are never touched. A temporary config file is written and
rewritten as the test adds / removes / edits / breaks models.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time

import httpx
import yaml

# The Hermes terminal may inject a PYTHONPATH that shadows the project venv with
# a broken interpreter's site-packages. Strip it so the router subprocess (and
# this process) import the project's own deps. No-op in CI (unset there).
os.environ.pop("PYTHONPATH", None)

# Poll the config every 0.5s in this test (the production default is 30s) so the
# reload assertions below stay fast without weakening what they verify.
os.environ["LLM_ROUTER_CONFIG_WATCH_INTERVAL"] = "0.5"

PY = sys.executable
ROUTER_PORT = 18797          # isolated router port (not used by other suites)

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


def model_ids(router_port):
    """Set of model ids currently listed by the router's /v1/models."""
    code, body = get_json(f"http://127.0.0.1:{router_port}/v1/models")
    if code != 200 or not isinstance(body, dict):
        return None
    return {m.get("id") for m in body.get("data", [])}


def model_obj(router_port, name):
    code, body = get_json(f"http://127.0.0.1:{router_port}/v1/models")
    if code != 200 or not isinstance(body, dict):
        return None
    for m in body.get("data", []):
        if m.get("id") == name:
            return m
    return None


def wait_until(fn, timeout=10.0, delay=0.4):
    """Poll fn() until it returns a truthy value or timeout; return the value."""
    deadline = time.monotonic() + timeout
    val = None
    while time.monotonic() < deadline:
        val = fn()
        if val:
            return val
        time.sleep(delay)
    return val


def wait_for_ids(router_port, expected, timeout=10.0, delay=0.4):
    """Poll /v1/models until its id set equals ``expected``; return the set
    (the last-seen set if the timeout expires without a match)."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = model_ids(router_port)
        if last == expected:
            return last
        time.sleep(delay)
    return last


def m(name, port, **kw):
    d = {"name": name, "command": f"dummy-never-started --port {port}"}
    d.update(kw)
    return d


def write_cfg(path, models, default="m1"):
    doc = {
        "router": {
            "host": "127.0.0.1",
            "port": ROUTER_PORT,
            "preload": False,          # never spawn a backend — pure list-reload test
            "default_model": default,
            "log_dir": "./logs",
        },
        "models": models,
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    os.replace(tmp, path)              # atomic, like the dashboard's save


def kill_proc(p):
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


def main():
    # Make sure no leftover router squats on our port.
    subprocess.run(
        [PY, "-m", "llm_router", "stop", "--port", str(ROUTER_PORT)],
        capture_output=True, timeout=30,
    )
    time.sleep(0.3)

    tmp = tempfile.mkdtemp(prefix="llm_router_live_reload_")
    cfg_path = os.path.join(tmp, "config.yaml")
    rlog = open(os.path.join(tmp, "router.log"), "ab")

    # Initial config: m1 (default) + m2, preload off, dummy commands.
    write_cfg(cfg_path, [
        m("m1", 18101, context_length=131072),
        m("m2", 18102, context_length=65536),
    ])

    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", cfg_path,
         "--port", str(ROUTER_PORT)],
        stdout=rlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=tmp,
    )
    try:
        if not wait_http(f"http://127.0.0.1:{ROUTER_PORT}/health"):
            check(False, "router /health came up", "never healthy")
            return

        # --- baseline: both models listed ---
        ids = wait_for_ids(ROUTER_PORT, {"m1", "m2"})
        check(ids == {"m1", "m2"},
              "baseline: /v1/models lists m1 + m2", f"ids={ids}")

        # --- ADD m3 -> appears live ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=131072),
            m("m2", 18102, context_length=65536),
            m("m3", 18103, context_length=65536),
        ])
        ids = wait_for_ids(ROUTER_PORT, {"m1", "m2", "m3"})
        check(ids == {"m1", "m2", "m3"},
              "ADD: newly added model m3 shows up live (no restart)", f"ids={ids}")

        # --- REMOVE m2 -> disappears live ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=131072),
            m("m3", 18103, context_length=65536),
        ])
        ids = wait_for_ids(ROUTER_PORT, {"m1", "m3"})
        check(ids == {"m1", "m3"},
              "REMOVE: deleted model m2 disappears live", f"ids={ids}")

        # --- EDIT m1 context_length 131072 -> 200000 -> reflected live ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=200000),
            m("m3", 18103, context_length=65536),
        ])
        edited = wait_until(
            lambda: (model_obj(ROUTER_PORT, "m1") or {}).get("context_length") == 200000
        )
        check(edited is True,
              "EDIT: changed context_length for m1 is reflected live",
              f"m1={model_obj(ROUTER_PORT, 'm1')}")

        # --- INVALID config (default_model missing) -> rejected, list unchanged ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=200000),
            m("m3", 18103, context_length=65536),
        ], default="ghost-model")
        time.sleep(3.0)   # give the watcher time to (fail to) apply it
        ids = model_ids(ROUTER_PORT)
        check(ids == {"m1", "m3"},
              "INVALID: bad config rejected, previous model list kept", f"ids={ids}")
        obj = model_obj(ROUTER_PORT, "m1")
        check((obj or {}).get("context_length") == 200000,
              "INVALID: rejected config did not clobber m1's settings", f"m1={obj}")

        # --- RESTORE a valid config -> reloads again ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=131072),
            m("m3", 18103, context_length=65536),
            m("m4", 18104, context_length=65536),
        ])
        ids = wait_for_ids(ROUTER_PORT, {"m1", "m3", "m4"})
        check(ids == {"m1", "m3", "m4"},
              "RESTORE: valid config after a rejected one reloads", f"ids={ids}")

        # --- POST /admin/reload: the dashboard's save path forces an immediate
        # reload, so clients see new values without waiting for the watcher ---
        write_cfg(cfg_path, [
            m("m1", 18101, context_length=262144),
            m("m3", 18103, context_length=65536),
            m("m4", 18104, context_length=65536),
        ])
        r = httpx.post(f"http://127.0.0.1:{ROUTER_PORT}/admin/reload", timeout=5.0)
        check(r.status_code == 200 and (r.json() or {}).get("ok") is True,
              "ADMIN RELOAD: POST /admin/reload reports ok", r.text[:200])
        obj = model_obj(ROUTER_PORT, "m1")
        check((obj or {}).get("context_length") == 262144,
              "ADMIN RELOAD: new context_length is live right after the call",
              f"m1={obj}")

        # --- router still healthy (a rejected/edits reload never crashed it) ---
        code, _ = get_json(f"http://127.0.0.1:{ROUTER_PORT}/health")
        check(code == 200, "router still healthy after all reloads", f"code={code}")
    finally:
        kill_proc(router)
        rlog.close()
        # Leave no stray router / test port behind.
        subprocess.run(
            [PY, "-m", "llm_router", "stop", "--port", str(ROUTER_PORT)],
            capture_output=True, timeout=30,
        )
        time.sleep(0.3)
        try:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass

    print(f"\n=== {PASSED} passed, {FAILED} failed ===")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()