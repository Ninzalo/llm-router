#!/usr/bin/env python3
"""
Regression: concurrent requests for different models sharing one backend
port must not get `model_not_found`.

Bug
---
Several configured models share one splash port (e.g. :8080). The proxy
handler called `ensure_active()` and then forwarded, with no lock between
the two steps. Two concurrent requests for different models raced: one
activated, the other switched the backend, then the first forwarded its
own upstream_model to a backend now serving the other model — splash
answered 404 model_not_found (observed 296 times in the live
Muse-Glimmer log).

Fix
---
`ModelManager.forward_gate` is held across activation AND upstream send
initiation in the proxy path; it releases once upstream headers arrive,
so body streaming stays ungated.

This test uses a strict splash-like mock on an 18xxx port that 404s any
chat request whose `model` is not the id it serves (mock_llm.py echoes
any model, so it cannot reproduce the bug). Two router models share the
port with different upstream ids; concurrent alternating requests must
all return 200 with their own upstream model.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
PY = sys.executable

SHARED_PORT = 18140
ROUTER_PORT = 18797

STRICT_MOCK = r'''
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--delay", type=float, default=0.0)
args = ap.parse_args()
if args.delay:
    time.sleep(args.delay)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._send(200, {"object": "list", "data": [{"id": args.model}]})
        else:
            self._send(404, {"error": "not found"})
    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            data = {}
        if data.get("model") != args.model:
            self._send(404, {"error": {"message": f"model {data.get('model')} not found",
                                       "type": "invalid_request_error",
                                       "code": "model_not_found"}})
            return
        self._send(200, {"id": "chatcmpl-strict", "object": "chat.completion",
                         "model": args.model,
                         "choices": [{"index": 0, "message": {"role": "assistant",
                                                             "content": "ok"},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                   "total_tokens": 2}})

ThreadingHTTPServer((args.host, args.port), H).serve_forever()
'''

failures = 0
passes = 0


def check(cond, label, detail=""):
    global failures, passes
    if cond:
        passes += 1
        print(f"  ok  {label}")
    else:
        failures += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def wait_http(url, timeout=30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def chat(port, model, timeout=60.0):
    try:
        r = httpx.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=timeout,
                       json={"model": model, "messages": [{"role": "user", "content": "hi"}],
                             "max_tokens": 1, "stream": False})
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else {})
    except Exception as e:
        return 0, {"error": repr(e)}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="forward-gate-"))
    mock_path = tmp / "strict_mock.py"
    mock_path.write_text(STRICT_MOCK)
    cfg_path = tmp / "config.yaml"
    def model_cmd(upstream):
        return (f"{PY} {mock_path} --host 127.0.0.1 --port {SHARED_PORT} "
                f"--model {upstream} --delay 0.5")
    cfg = {
        "router": {"host": "127.0.0.1", "port": ROUTER_PORT, "api_key": "",
                   "default_model": "model-a", "startup_timeout": 30,
                   "health_interval": 0.2, "log_dir": str(tmp / "logs"),
                   "keep_inactive_stopped": True, "preload": False},
        "models": [
            {"name": "model-a", "upstream_model": "strict-id-a",
             "command": model_cmd("strict-id-a")},
            {"name": "model-b", "upstream_model": "strict-id-b",
             "command": model_cmd("strict-id-b")},
        ],
    }
    cfg_path.write_text(yaml.safe_dump(cfg))

    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", str(cfg_path),
         "--host", "127.0.0.1", "--port", str(ROUTER_PORT), "--no-preload"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        check(wait_http(f"http://127.0.0.1:{ROUTER_PORT}/health"),
              "router health up", f"port {ROUTER_PORT}")
        # Sequential sanity first.
        st, body = chat(ROUTER_PORT, "model-a")
        check(st == 200 and body.get("model") == "strict-id-a",
              "sequential model-a -> 200 with upstream id", f"{st} {body}")
        st, body = chat(ROUTER_PORT, "model-b")
        check(st == 200 and body.get("model") == "strict-id-b",
              "sequential model-b -> 200 with upstream id", f"{st} {body}")

        # Concurrent alternating requests: the race window is the switch.
        jobs = ["model-a" if i % 2 == 0 else "model-b" for i in range(24)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda m: chat(ROUTER_PORT, m), jobs))
        bad = [(m, st, b) for m, (st, b) in zip(jobs, results) if st != 200]
        check(not bad, f"concurrent {len(jobs)} alternating requests all 200",
              f"bad={bad[:3]}")
        wrong = [(m, b.get("model")) for m, (st, b) in zip(jobs, results)
                 if st == 200 and b.get("model") != f"strict-id-{m[-1]}"]
        check(not wrong, "every concurrent response echoes its own upstream id",
              f"wrong={wrong[:3]}")
    finally:
        router.terminate()
        try:
            router.wait(timeout=10)
        except Exception:
            router.kill()
            router.wait(timeout=5)

    print(f"\nRESULT: {passes} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
