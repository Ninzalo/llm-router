#!/usr/bin/env python3
"""Regression tests for YAML `null` handling and Codex adapter unit fixes.

  * load_config: an explicit `null` for router/dashboard host, health_path,
    log_dir, listen or port must fall back to the default instead of being
    stringified to the literal "None" (the dashboard's config editor writes
    null when a field is cleared).
  * Codex adapter: a Responses-style dict tool_choice is translated to the
    chat-completions shape; _map_usage tolerates non-dict detail payloads.

Pure units — no servers, no ports.
"""
from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, os.path.join(ROOT, ".."))

import yaml  # noqa: E402

from llm_router.config import load_config  # noqa: E402
from llm_router.adapters.codex import _map_usage, _responses_to_chat  # noqa: E402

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


def main():
    # ---- config nulls -----------------------------------------------------
    d = tempfile.mkdtemp()
    path = os.path.join(d, "c.yaml")
    with open(path, "w") as f:
        yaml.safe_dump({
            "router": {"host": None, "api_key": None, "health_path": None,
                       "log_dir": None, "port": None},
            "dashboard": {"host": None, "port": None},
            "adapters": {"codex": {"listen": None, "port": None}},
            "models": [{"name": "m", "command": "sleep 60 --port 18080"}],
        }, f)
    cfg = load_config(path)
    check(cfg.host == "127.0.0.1", "config: router.host null -> default", repr(cfg.host))
    check(cfg.health_path == "/health", "config: health_path null -> default", repr(cfg.health_path))
    check(cfg.log_dir == os.path.join(d, "logs"), "config: log_dir null -> default",
          repr(cfg.log_dir))
    check(cfg.port == 8787, "config: router.port null -> default", repr(cfg.port))
    check(cfg.api_key == "", "config: api_key null -> empty", repr(cfg.api_key))
    check(cfg.dashboard.host == "127.0.0.1", "config: dashboard.host null -> default",
          repr(cfg.dashboard.host))
    check(cfg.dashboard.port == 8799, "config: dashboard.port null -> default",
          repr(cfg.dashboard.port))
    check(cfg.adapters["codex"].listen == "0.0.0.0", "config: adapter listen null -> default",
          repr(cfg.adapters["codex"].listen))
    check(cfg.adapters["codex"].port == 8790, "config: adapter port null -> derived default",
          repr(cfg.adapters["codex"].port))

    # ---- codex tool_choice -------------------------------------------------
    chat, _ = _responses_to_chat(
        {"model": "x", "input": "hi",
         "tool_choice": {"type": "function", "name": "do_thing"},
         "tools": [{"type": "function", "name": "do_thing",
                    "parameters": {"type": "object", "properties": {}}}]},
        [{"type": "message", "role": "user", "content": "hi"}], "upstream")
    check(chat.get("tool_choice") == {"type": "function", "function": {"name": "do_thing"}},
          "codex: dict tool_choice translated to chat shape", repr(chat.get("tool_choice")))
    chat, _ = _responses_to_chat(
        {"model": "x", "input": "hi", "tool_choice": "required"},
        [{"type": "message", "role": "user", "content": "hi"}], "upstream")
    check(chat.get("tool_choice") == "required", "codex: string tool_choice passes through",
          repr(chat.get("tool_choice")))

    # ---- codex usage --------------------------------------------------------
    try:
        u = _map_usage({"prompt_tokens": 3, "completion_tokens": 4,
                        "prompt_tokens_details": "bogus",
                        "completion_tokens_details": 42})
        check(u["input_tokens"] == 3 and u["output_tokens"] == 4
              and u["total_tokens"] == 7 and u["input_tokens_details"]["cached_tokens"] == 0
              and u["output_tokens_details"]["reasoning_tokens"] == 0,
              "_map_usage: non-dict details tolerated", repr(u))
    except Exception as e:
        check(False, "_map_usage: non-dict details tolerated", repr(e))

    print(f"\nRESULT: {passes} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
