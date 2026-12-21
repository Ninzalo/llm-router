#!/usr/bin/env python3
"""
Download-manager tests — `llm-router download "<command>"` and the dashboard's
Download tab backend.

Covers the pieces that make a download command do only the download work:

  * derive_name — the label taken from a command's --model / -hf / hf:// URL;
  * commands that exit on their own (the `hf download` shape): exit 0 -> done,
    exit N -> failed, output lands in the per-download log;
  * commands that go on to serve (the `splash serve` / `llama serve` shape):
    stopped at the server step, detected either by a server-ready marker in
    the output or by the process group opening a listening TCP socket; the
    final state is `downloaded` and the process group is really gone;
  * duplicate-command guard, user stop, log tail;
  * the CLI surface (`download --help` prints the command's help).

Isolated 18xxx ports only. Never touches the real router (:8787/:8788), the
live codex adapters (:8790/:8791), or the splash/llama servers (:8080/:8081).
"""
from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))          # tests/
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
PY = sys.executable

from unittest import mock

from llm_router.download import (
    TERMINAL_STATES, DownloadManager, build_download_command, detect_engine,
    derive_name, installed_engines, parse_command_port, port_in_use,
    suggest_download_port, validate_download_command,
)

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


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def pick_18xxx():
    """A free port in the test range (the suites' convention)."""
    for p in range(18960, 18999):
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            s.close()
            return p
        except OSError:
            s.close()
    raise RuntimeError("no free 18xxx port")


def wait_state(mgr, dl_id, states, timeout=15.0):
    """Poll until the record's state is in `states` (or timeout)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = mgr.get(dl_id)
        if r and r["state"] in states:
            return r
        time.sleep(0.2)
    return mgr.get(dl_id)


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    print("download: derive_name")
    check(derive_name("splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M")
          == "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "derive_name: --model")
    check(derive_name("llama serve -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 --port 8081")
          == "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0", "derive_name: -hf")
    check(derive_name("hf download hf://unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/")
          == "unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL", "derive_name: hf:// URL")
    check(derive_name("some odd command") == "some odd command", "derive_name: fallback prefix")

    with tempfile.TemporaryDirectory(prefix="dl-test-") as tmp:
        mgr = DownloadManager(tmp)
        try:
            # ---- command that exits on its own (the `hf download` shape)
            r = mgr.start(f"{PY} -c 'print(\"fetching files\"); print(\"download ok\")'")
            r = wait_state(mgr, r["id"], TERMINAL_STATES)
            check(r and r["state"] == "done", "exit-0 command ends done", str(r and r["state"]))
            check(r and r["exit_code"] == 0, "exit-0 command records exit code 0")
            text, size = mgr.log_tail(r["id"])
            check("download ok" in text and size > 0, "exit-0 command output is logged")

            r = mgr.start(f"{PY} -c 'import sys; print(\"boom\", file=sys.stderr); sys.exit(3)'")
            r = wait_state(mgr, r["id"], TERMINAL_STATES)
            check(r and r["state"] == "failed", "exit-3 command ends failed", str(r and r["state"]))
            check(r and r["exit_code"] == 3, "exit-3 command records exit code 3")

            # ---- duplicate guard while one is running
            slow = mgr.start(f"{PY} -c 'import time; time.sleep(20)'")
            try:
                mgr.start(f"{PY} -c 'import time; time.sleep(20)'")
                check(False, "duplicate running command is refused")
            except ValueError:
                check(True, "duplicate running command is refused")
            check(mgr.stop(slow["id"]) is True, "user stop of a running download")
            r = wait_state(mgr, slow["id"], TERMINAL_STATES)
            check(r and r["state"] == "stopped", "user stop ends stopped", str(r and r["state"]))

            # ---- server-ready marker stops a serve-style command
            code = ("import time,sys; "
                    "print('13:22:58 Ready · unsloth/X · context 128K · http://0.0.0.0:18999'); "
                    "sys.stdout.flush(); time.sleep(60)")
            r = mgr.start(shlex.join([PY, "-c", code]))
            r = wait_state(mgr, r["id"], TERMINAL_STATES)
            check(r and r["state"] == "downloaded",
                  "marker: serve-style command ends downloaded", str(r and r["state"]))
            check(r and r["stop_reason"] == "server-ready marker", "marker: stop reason recorded",
                  str(r and r["stop_reason"]))
            check(r and not pid_alive(r["pid"]), "marker: process group is gone")

            # ---- listening-socket fallback stops any server
            port = pick_18xxx()
            r = mgr.start(shlex.join([PY, "-m", "http.server", str(port), "--bind", "127.0.0.1"]))
            r = wait_state(mgr, r["id"], TERMINAL_STATES, timeout=20)
            check(r and r["state"] == "downloaded",
                  "socket: listening server is stopped at its start", str(r and r["state"]))
            check(r and r["stop_reason"] == "listening socket", "socket: stop reason recorded",
                  str(r and r["stop_reason"]))
            check(r and not pid_alive(r["pid"]), "socket: process group is gone")
            # and the port is really free again
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", port))
                check(True, "socket: port released after the stop")
            except OSError as e:
                check(False, "socket: port released after the stop", str(e))
            finally:
                s.close()

            # ---- concurrent downloads coexist (distinct commands)
            a = mgr.start(f"{PY} -c 'import time; time.sleep(8)'", name="one")
            b = mgr.start(f"{PY} -c 'import time; time.sleep(9)'", name="two")
            time.sleep(1.0)
            ids = {x["id"] for x in mgr.list()}
            check(a["id"] in ids and b["id"] in ids and a["id"] != b["id"],
                  "concurrent: two downloads run at once")
            check(len(mgr.list()) >= 3, "concurrent: list reports every download")
            mgr.stop(a["id"])
            mgr.stop(b["id"])

            # ---- splash: stops at the serve-phase start, warm-up skipped
            fake = os.path.join(tmp, "splash")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\n"
                        "echo 'Loading · fake/model'\n"
                        "sleep 20\n")
            os.chmod(fake, 0o755)
            r = mgr.start(shlex.join([fake]))
            r = wait_state(mgr, r["id"], TERMINAL_STATES)
            check(r and r["state"] == "downloaded",
                  "splash: stopped at serve-phase start", str(r and r["state"]))
            check(r and r["stop_reason"] == "serve-phase start (splash)",
                  "splash: stop reason is the serve-phase start",
                  str(r and r["stop_reason"]))
            check(r and not pid_alive(r["pid"]), "splash: process group is gone")

            # ---- splash skips the listening-socket fallback (splash binds
            #      early but activates only after warm-up)
            port2 = pick_18xxx()
            os.makedirs(os.path.join(tmp, "bin"), exist_ok=True)
            fake2 = os.path.join(tmp, "bin", "splash")
            with open(fake2, "w") as f:
                f.write("#!/bin/sh\n"
                        f"exec {PY} -m http.server {port2} --bind 127.0.0.1\n")
            os.chmod(fake2, 0o755)
            r = mgr.start(shlex.join([fake2]))
            time.sleep(5.0)  # longer than a few socket-poll cycles
            rec = mgr.get(r["id"])
            check(rec and rec["state"] == "running",
                  "splash: listening socket does NOT stop a splash command",
                  str(rec and rec["state"]))
            check(mgr.stop(r["id"]) is True, "splash: manual stop still works")
            r = wait_state(mgr, r["id"], TERMINAL_STATES)
            check(r and r["state"] == "stopped", "splash: manual stop ends stopped",
                  str(r and r["state"]))

            # ---- _term_group signals the group even when the leader is a
            #      zombie: a descendant spawned after the first SIGTERM must
            #      still be killed (regression: gating on proc.poll() made
            #      the overdue SIGKILL a no-op)
            orphan = subprocess.Popen(
                ["/bin/sh", "-c", "sleep 20 & exit 0"],
                start_new_session=True, stdout=subprocess.DEVNULL)
            time.sleep(0.5)  # leader exits, sleep 20 stays in its group
            check(orphan.poll() is not None, "orphan: leader already dead")
            children = []
            for ln in subprocess.run(["ps", "-eo", "pid=,pgid=,command="],
                                     capture_output=True, text=True).stdout.splitlines():
                parts = ln.split(None, 2)
                if len(parts) == 3 and parts[1] == str(orphan.pid) \
                        and "sleep 20" in parts[2]:
                    children.append(int(parts[0]))
            check(bool(children), "orphan: a sleep 20 descendant is alive")
            mgr._procs["orphan"] = orphan
            mgr._term_group("orphan", signal.SIGKILL)
            deadline = time.time() + 5
            while time.time() < deadline and any(
                    subprocess.run(["ps", "-p", str(c)], capture_output=True).returncode == 0
                    for c in children):
                time.sleep(0.2)
            check(not any(subprocess.run(["ps", "-p", str(c)], capture_output=True).returncode == 0
                          for c in children),
                  "_term_group: kills descendants of a dead leader")
            mgr._procs.pop("orphan", None)

            # ---- history removal: per-row delete and clear-all
            gone = mgr.start(f"{PY} -c 'import time; time.sleep(20)'", name="gone")
            time.sleep(0.5)
            check(mgr.remove(gone["id"]) is True, "remove: live download removed")
            check(mgr.get(gone["id"]) is None and gone["id"] not in
                  {x["id"] for x in mgr.list()}, "remove: record gone from list")
            deadline = time.time() + 10
            while time.time() < deadline and pid_alive(gone["pid"]):
                time.sleep(0.2)
            check(not pid_alive(gone["pid"]), "remove: stopped download's process is gone")
            check(mgr.remove("no-such-id") is False, "remove: unknown id -> False")
            d1 = mgr.start(f"{PY} -c 'print(1)'")
            wait_state(mgr, d1["id"], TERMINAL_STATES)
            d2 = mgr.start(f"{PY} -c 'import time; time.sleep(20)'", name="d2")
            time.sleep(0.5)
            n = mgr.clear()
            check(n >= 3 and mgr.list() == [], "clear: history emptied", str(n))
            deadline = time.time() + 10
            while time.time() < deadline and (pid_alive(d2["pid"])):
                time.sleep(0.2)
            check(not pid_alive(d2["pid"]), "clear: live download's process is gone")

            # ---- _pump with an already-removed record: drains + reaps, no KeyError
            proc = subprocess.Popen([PY, "-c", "print('x'); import time; time.sleep(0.3)"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                mgr._pump("dl-removed", proc)
                check(proc.poll() is not None,
                      "_pump: removed record -> process reaped, no crash")
            except Exception as e:
                check(False, "_pump: removed record -> process reaped, no crash", repr(e))
            check("dl-removed" not in mgr._procs, "_pump: removed record leaves no _procs entry")

            # ---- _procs entry is cleaned up once a download finishes
            d3 = mgr.start(f"{PY} -c 'print(2)'")
            wait_state(mgr, d3["id"], TERMINAL_STATES)
            check(d3["id"] not in mgr._procs, "_procs: entry dropped when download finishes")

            # ---- clear() must not signal finished downloads (recycled pid risk)
            keeper = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True,
                                      stdout=subprocess.DEVNULL)
            mgr._procs["finished"] = keeper
            mgr._records["finished"] = {"id": "finished", "state": "done", "pid": keeper.pid}
            try:
                mgr.clear()
                check(pid_alive(keeper.pid), "clear: finished download's process untouched")
            finally:
                keeper.kill()
                keeper.wait()
        finally:
            mgr.close()

    # ---- engine detection / command construction / safety validation
    from llm_router import download as DL
    check(detect_engine("splash serve --model x") == "splash", "detect: splash")
    check(detect_engine("/opt/homebrew/bin/llama serve -hf x") == "llama", "detect: llama by basename")
    check(detect_engine("llama-cli serve") == "llama", "detect: llama-cli alias")
    check(detect_engine("hf download hf://o/r") == "hf", "detect: hf")
    check(detect_engine("huggingface-cli download x") == "hf", "detect: huggingface-cli alias")
    check(detect_engine("curl http://x") is None, "detect: unsupported -> None")
    check(detect_engine("") is None, "detect: empty -> None")
    check(parse_command_port("x --port 1234") == 1234, "port parse: --port N")
    check(parse_command_port("x --port=1235") == 1235, "port parse: --port=N")
    check(parse_command_port("x") is None, "port parse: absent -> None")
    bound = socket.socket(); bound.bind(("127.0.0.1", 0))
    busy_port = bound.getsockname()[1]
    try:
        check(port_in_use(busy_port), "port_in_use: bound port is in use")
    finally:
        bound.close()
    check(not port_in_use(free_port()), "port_in_use: free port is free")
    sug = suggest_download_port()
    check(18080 <= sug < 18180 and not port_in_use(sug),
          "suggest_download_port: first free port in the download range", str(sug))
    with mock.patch.object(DL, "port_in_use", lambda p: p == 18080):
        check(suggest_download_port() == 18081,
              "suggest_download_port: skips a busy port")
    check(build_download_command("splash", "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", port=18080)
          == "splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --host 127.0.0.1 --port 18080",
          "build: splash sets host+port explicitly")
    check(build_download_command("llama", "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0", host="0.0.0.0", port=18081)
          == "llama serve -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 --host 0.0.0.0 --port 18081",
          "build: llama sets host+port explicitly")
    check(build_download_command("hf", "hf://unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/")
          == "hf download unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/", "build: hf strips hf://")
    check(build_download_command("hf", "org/repo:Q4_K_M") == "hf download org/repo",
          "build: hf drops the :QUANT suffix (whole-repo download)")
    try:
        build_download_command("splash", "org/repo"); check(False, "build: splash without port raises")
    except ValueError:
        check(True, "build: splash without port raises")
    try:
        build_download_command("curl", "org/repo"); check(False, "build: unsupported engine raises")
    except ValueError:
        check(True, "build: unsupported engine raises")
    with mock.patch.object(DL.shutil, "which", lambda b: "/usr/bin/" + b if b in ("splash", "hf") else None):
        check([e["name"] for e in installed_engines()] == ["splash", "llama", "hf"],
              "installed_engines: all three supported engines listed")
        check({e["name"]: e["installed"] for e in installed_engines()}
              == {"splash": True, "llama": False, "hf": True},
              "installed_engines: reports per-engine install state")
        check(validate_download_command("hf download org/repo")["ok"] is True,
              "validate: installed engine, no port -> ok")
        v = validate_download_command("llama serve -hf org/repo --port 18080")
        check(v["ok"] is False and "not installed" in v["error"], "validate: missing binary refused", v["error"])
        v = validate_download_command("curl http://x")
        check(v["ok"] is False and "unsupported" in v["error"], "validate: unsupported engine refused", v["error"])
        bound2 = socket.socket(); bound2.bind(("127.0.0.1", 0))
        try:
            v = validate_download_command(f"splash serve --model o/r --port {bound2.getsockname()[1]}")
            check(v["ok"] is False and "already in use" in v["error"],
                  "validate: explicit port in use refused", v["error"])
        finally:
            bound2.close()

    # ---- CLI surface
    p = subprocess.run([PY, "-m", "llm_router", "download", "--help"],
                       capture_output=True, text=True, cwd=ROOT + "/..")
    check(p.returncode == 0 and "# llm-router download" in p.stdout,
          "cli: `download --help` prints the command help", p.stdout[:80])

    print(f"\nRESULT: {passes} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())