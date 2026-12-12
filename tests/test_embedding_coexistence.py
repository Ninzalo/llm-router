#!/usr/bin/env python3
"""
Validate EMBEDDING-MODEL LIFECYCLE: boot autostart + coexistence with chat.

Feature under test
------------------
Embedding servers (``kind: embedding``) are infrastructure: clients (e.g.
honcho) often talk to their port DIRECTLY, so no request would ever lazily
start them. The router must therefore:

  * **autostart** every embedding model on boot — independently of ``preload``
    (which only governs the default CHAT model);
  * let them **coexist** with chat models: memory-safe switching stops the
    other CHAT model before a new chat one loads, but never touches embedding
    models (and embedding activation never stops chat models);
  * **never make an embedding model "the active model"** — the active pointer
    (the fallback for model-less requests, reported by /health) stays on chat;
  * still allow **explicit admin stop** of an embedding model, and stop owned
    embedding models on router shutdown (guaranteed by mgr.shutdown()).

How it runs (hermetic, isolated)
--------------------------------
A real router runs on an isolated 18xxx port with **mock** backends
(tests/mock_llm.py) — no real GGUF models, and the live :8080 / :8081 servers
are never touched. ``preload: false`` in the test config proves autostart is
embedding-specific (chat stays lazy). The mock serves /v1/embeddings so the
end-to-end round trip through the router can be verified. Everything is
cleaned up (mocks are pkill'd by port pattern), so no stray 18xxx listener.

Checks
------
 1. AUTOSTART: the embedding model is up on boot WITHOUT any request
    (preload is off), router-owned, serving its command's model marker
 2. AUTOSTART: the chat model is NOT preloaded (preload:false honoured)
 3. ACTIVE POINTER: /health does not report the embedding model as active
 4. CHAT: a chat request lazily starts the chat model while the embedding
    model keeps co-running (coexistence), and the chat model becomes active
 5. EMBEDDINGS: POST /v1/embeddings through the router returns a vector;
    the active pointer is unchanged (still the chat model)
 6. CHAT-SWITCH: chat->chat switching still stops the old chat model
    (memory-safe within chat) and leaves the embedding model running
 7. ADMIN STOP: explicitly stopping the embedding model takes it down and
    does not affect the running chat model
 8. AFTER-STOP: chat requests still work after the embedding model stopped
 9. the router stayed healthy throughout
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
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

ROUTER_PORT = 18799          # isolated router port (not used by other suites)
PORT_CHAT1 = 18120           # mock backend for chat model "chat1" (default)
PORT_CHAT2 = 18121           # mock backend for chat model "chat2"
PORT_EMB = 18122             # mock backend for embedding model "emb"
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
    """The model id the MOCK backend on `port` reports (its --model value)."""
    try:
        code, body = get_json(f"http://127.0.0.1:{port}/v1/models", timeout=3.0)
    except Exception:
        return None
    if code != 200 or not isinstance(body, dict):
        return None
    data = body.get("data") or []
    return (data[0].get("id") if data else None)


def wait_running(name: str, timeout=25.0):
    """Poll /admin/status until `name` is running; return its status dict."""
    deadline = time.monotonic() + timeout
    m = {}
    while time.monotonic() < deadline:
        m = model_status(admin_status(), name)
        if m.get("running"):
            return m
        time.sleep(0.4)
    return m


def wait_backend_model(port: int, marker, timeout=25.0):
    """Poll the mock on `port` until it reports `marker` (it binds ~1s after
    spawn, while /admin/status already shows running=True)."""
    deadline = time.monotonic() + timeout
    val = None
    while time.monotonic() < deadline:
        val = backend_model(port)
        if val == marker:
            return val
        time.sleep(0.4)
    return val


def wait_stopped(name: str, timeout=20.0):
    """Poll /admin/status until `name` is NOT running; return its status dict."""
    deadline = time.monotonic() + timeout
    m = {}
    while time.monotonic() < deadline:
        m = model_status(admin_status(), name)
        if not m.get("running"):
            return m
        time.sleep(0.4)
    return m


def mock_cmd(port: int, marker: str) -> str:
    return f"{PY} {MOCK} --host 127.0.0.1 --port {port} --model {marker}"


def write_cfg(path, preload=False):
    doc = {
        "router": {
            "host": "127.0.0.1",
            "port": ROUTER_PORT,
            "preload": preload,
            "default_model": "chat1",
            "log_dir": "./logs",
        },
        "models": [
            {"name": "chat1", "command": mock_cmd(PORT_CHAT1, "c1"),
             "upstream_model": "c1", "context_length": 131072},
            {"name": "chat2", "command": mock_cmd(PORT_CHAT2, "c2"),
             "upstream_model": "c2", "context_length": 131072},
            {"name": "emb", "command": mock_cmd(PORT_EMB, "e1"),
             "upstream_model": "e1", "kind": "embedding", "context_length": 4096},
        ],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False)
    os.replace(tmp, path)              # atomic, like the dashboard's save


def chat(model: str, timeout=20.0):
    r = httpx.post(
        f"{BASE}/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": "ping"}],
              "stream": False},
        timeout=timeout,
    )
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except Exception:
        content = r.text[:120]
    return r.status_code, content


def main() -> int:
    for p in (ROUTER_PORT, PORT_CHAT1, PORT_CHAT2, PORT_EMB):
        free_port(p)

    tmp = tempfile.mkdtemp(prefix="llm_router_embed_")
    cfg_path = os.path.join(tmp, "config.yaml")
    rlog = open(os.path.join(tmp, "router.log"), "ab")
    write_cfg(cfg_path, preload=False)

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

        # --- 1. AUTOSTART: embedding model up on boot, no request made yet ---
        m = wait_running("emb")
        check(bool(m.get("running")) and m.get("managed") is True,
              "AUTOSTART: embedding model is up on boot WITHOUT any request "
              "(preload:false) and is router-owned",
              f"emb={m}")
        check(wait_backend_model(PORT_EMB, "e1") == "e1" and port_open(PORT_EMB),
              "AUTOSTART: the embedding backend serves its command's model "
              "marker (e1) on its configured port",
              f"port_open={port_open(PORT_EMB)} backend={backend_model(PORT_EMB)}")

        # --- 2. AUTOSTART is embedding-specific: chat stays lazy ---
        m = model_status(admin_status(), "chat1")
        check(not m.get("running") and not port_open(PORT_CHAT1),
              "AUTOSTART: chat model is NOT preloaded (preload:false honoured — "
              "only embedding models autostart)",
              f"chat1={m} 18120={port_open(PORT_CHAT1)}")

        # --- 3. ACTIVE POINTER: an embedding model never becomes active ---
        h = httpx.get(f"{BASE}/health", timeout=5).json()
        running = [x["name"] for x in admin_status()["models"] if x["running"]]
        check(h.get("active") != "emb" and running == ["emb"],
              "ACTIVE POINTER: with only the embedding model up, /health does "
              "not report it as active (active stays a chat-model concept)",
              f"health={h} running={running}")

        # --- 4. CHAT: lazily starts chat1; embedding keeps co-running ---
        code, content = chat("chat1")
        m1 = model_status(admin_status(), "chat1")
        memb = model_status(admin_status(), "emb")
        h = httpx.get(f"{BASE}/health", timeout=5).json()
        check(code == 200 and content.startswith("[mock:c1]"),
              "CHAT: a chat request lazily starts the chat model and gets its "
              "answer back",
              f"code={code} content={content!r}")
        check(m1.get("running") and memb.get("running") and port_open(PORT_EMB),
              "COEXIST: the chat model started while the embedding model keeps "
              "running (kinds never stop each other)",
              f"chat1={m1.get('running')} emb={memb.get('running')}")
        check(h.get("active") == "chat1",
              "ACTIVE POINTER: the chat model became active (embedding did not "
              "steal or hold the pointer)",
              f"health={h}")

        # --- 5. EMBEDDINGS round trip through the router ---
        r = httpx.post(f"{BASE}/v1/embeddings",
                       json={"model": "emb", "input": "hello"}, timeout=15)
        ok_body = False
        try:
            vec = r.json()["data"][0]["embedding"]
            ok_body = isinstance(vec, list) and len(vec) > 0
        except Exception:
            pass
        h = httpx.get(f"{BASE}/health", timeout=5).json()
        check(r.status_code == 200 and ok_body,
              "EMBEDDINGS: POST /v1/embeddings through the router returns a "
              "vector from the embedding model",
              f"code={r.status_code} body={r.text[:120]!r}")
        check(h.get("active") == "chat1",
              "EMBEDDINGS: an embedding call does NOT change the active model",
              f"health={h}")

        # --- 6. CHAT-SWITCH: memory-safe within chat, embedding untouched ---
        code, content = chat("chat2")
        m1 = wait_stopped("chat1")
        m2 = model_status(admin_status(), "chat2")
        memb = model_status(admin_status(), "emb")
        check(code == 200 and content.startswith("[mock:c2]"),
              "CHAT-SWITCH: switching chat models works (chat2 answers)",
              f"code={code} content={content!r}")
        check((not m1.get("running")) and (not port_open(PORT_CHAT1)),
              "CHAT-SWITCH: the old chat model was stopped and confirmed exited "
              "(memory-safe switching still applies within the chat kind)",
              f"chat1={m1} 18120={port_open(PORT_CHAT1)}")
        check(m2.get("running") and memb.get("running") and port_open(PORT_EMB),
              "CHAT-SWITCH: a chat switch does NOT stop the embedding model "
              "(it keeps serving honcho-style direct clients)",
              f"chat2={m2.get('running')} emb={memb.get('running')}")

        # --- 7. ADMIN STOP: explicit stop still works on embedding models ---
        r = httpx.post(f"{BASE}/admin/models/emb/stop", timeout=30)
        memb = wait_stopped("emb")
        m2 = model_status(admin_status(), "chat2")
        check(r.status_code == 200 and (not memb.get("running"))
              and (not port_open(PORT_EMB)),
              "ADMIN STOP: explicitly stopping the embedding model takes it "
              "down (port closed, not running)",
              f"code={r.status_code} emb={memb} 18122={port_open(PORT_EMB)}")
        check(m2.get("running") and port_open(PORT_CHAT2),
              "ADMIN STOP: stopping the embedding model does NOT affect the "
              "running chat model",
              f"chat2={m2}")

        # --- 8. chat still works after the embedding model is gone ---
        code, content = chat("chat2")
        check(code == 200 and content.startswith("[mock:c2]"),
              "AFTER-STOP: chat requests still work after the embedding model "
              "was stopped",
              f"code={code} content={content!r}")

        # --- 9. router healthy throughout ---
        code, _ = get_json(f"{BASE}/health")
        check(code == 200, "router healthy after every step", f"code={code}")
    finally:
        kill_proc(router)
        for p in (ROUTER_PORT, PORT_CHAT1, PORT_CHAT2, PORT_EMB):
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