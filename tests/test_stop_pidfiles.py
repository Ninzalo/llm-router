#!/usr/bin/env python3
"""Regression: scoped stops must not wipe other instances' pidfiles.

`llm-router stop --port N` / `dashboard stop --port N` used to unlink every
router-*.pid / the shared dashboard.pid, deleting the daemon source of
still-running instances on other ports. These tests monkeypatch the process
collection so no live router is ever signalled.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, os.path.join(ROOT, ".."))

import llm_router.__main__ as M  # noqa: E402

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


def _sleep():
    # Own session: cmd_stop's SIGKILL escalation uses killpg(), which must
    # target ONLY this fake router. Without start_new_session the fake
    # shares the test shell's process group on Linux CI runners (no job
    # control) and killpg kills the test itself. A reaper thread reaps the
    # child as soon as it dies, so cmd_stop's _pid_alive poll sees the
    # death immediately instead of waiting out the full grace on a zombie.
    import threading
    p = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
    threading.Thread(target=p.wait, daemon=True).start()
    return p


def main():
    tmp = tempfile.mkdtemp()
    os.environ["LLM_ROUTER_STATE_DIR"] = tmp
    p1, p2 = _sleep(), _sleep()
    try:
        Path(tmp, "router-18795.pid").write_text(str(p1.pid))
        Path(tmp, "router-18796.pid").write_text(str(p2.pid))
        orig_collect, orig_watch = M._collect_router_pids, M._collect_watch_pids
        M._collect_router_pids = lambda port=None: [p1.pid]
        M._collect_watch_pids = lambda port=None: []
        try:
            rc = M.cmd_stop(argparse.Namespace(port=18795, config=None, timeout=None))
        finally:
            M._collect_router_pids, M._collect_watch_pids = orig_collect, orig_watch
        check(rc == 0, "stop: scoped stop returns 0", f"rc={rc}")
        check(not Path(tmp, "router-18795.pid").exists(), "stop: stopped instance's pidfile removed")
        check(Path(tmp, "router-18796.pid").exists(),
              "stop: scoped stop keeps other instance's pidfile")
        p1.wait(timeout=10)  # SIGTERM landed; child reaped here

        # dashboard: scoped stop of a foreground dashboard must keep the
        # shared pidfile when it names the still-running default dashboard.
        p3 = _sleep()
        Path(tmp, "dashboard.pid").write_text(str(p3.pid))
        orig_dash = M._collect_dashboard_pids
        M._collect_dashboard_pids = lambda port=None: [p1.pid]  # already dead pid
        try:
            rc = M.cmd_dashboard_stop(argparse.Namespace(port=18750))
        finally:
            M._collect_dashboard_pids = orig_dash
        check(rc == 0, "dashboard stop: scoped stop returns 0", f"rc={rc}")
        check(Path(tmp, "dashboard.pid").exists(),
              "dashboard stop: scoped stop keeps other dashboard's pidfile")
        p3.kill(); p3.wait()
    finally:
        for p in (p1, p2):
            if p.poll() is None:
                p.kill(); p.wait()

    print(f"\nRESULT: {passes} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
