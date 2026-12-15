#!/usr/bin/env python3
"""tests/test_dashboard_restart.py — `llm-router dashboard restart` round-trip.

Hermetic: own state dir (LLM_ROUTER_STATE_DIR -> isolated dashboard.pid),
tests/config.dash.yaml, and ports 18950/18951. Checks:
  1. restart of a running `-d` dashboard: rc 0, old pid gone, new pid healthy,
     pidfile updated to the new server
  2. restart --port scoping: a restart on port A leaves a dashboard on port B
     untouched (same pid, still healthy)
  3. restart of a stopped dashboard: simply starts one
  4. final `dashboard stop` leaves nothing listening
  5. the dashboard's own restart/update-check endpoints (header buttons)
  6. launchd-style dashboard (no --port in the command line): found by the
     port-scoped stop via lsof; a restart delegates to a respawning
     supervisor instead of spawning a duplicate
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CFG = os.path.join(HERE, "config.dash.yaml")
PORT = 18950
OTHER = 18951
STATE = tempfile.mkdtemp(prefix="dash_restart_state_")
CLI = [sys.executable, "-m", "llm_router"]
ENV = dict(os.environ, LLM_ROUTER_STATE_DIR=STATE)

FAIL = 0


def check(name, cond):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAIL = 1


def run(*args, timeout=90):
    return subprocess.run(CLI + list(args), env=ENV, capture_output=True,
                          text=True, timeout=timeout, cwd=ROOT)


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def wait_health(port, tries=60, delay=0.5):
    for _ in range(tries):
        if health(port):
            return True
        time.sleep(delay)
    return False


def listener_pid(port):
    try:
        out = subprocess.check_output(["lsof", "-ti", f":{port}", "-sTCP:LISTEN"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None


def pidfile_pid():
    try:
        with open(os.path.join(STATE, "dashboard.pid")) as f:
            return int(f.read().strip())
    except Exception:
        return None


def start_dash(port):
    r = run("dashboard", "-c", CFG, "--port", str(port), "--no-browser", "-d")
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        return False
    return wait_health(port)


# --- 1. restart a running -d dashboard
check("start dashboard A (18950)", start_dash(PORT))
pid_a1 = listener_pid(PORT)
check("A listening, pid found", pid_a1 is not None)
r = run("dashboard", "restart", "-c", CFG, "--port", str(PORT))
check("restart rc 0", r.returncode == 0)
check("restart reports background start", "started in the background" in r.stdout)
check("A healthy after restart", wait_health(PORT))
pid_a2 = listener_pid(PORT)
check("new pid differs from old", pid_a2 is not None and pid_a2 != pid_a1)
try:
    os.kill(pid_a1, 0)
    old_alive = True
except OSError:
    old_alive = False
check("old pid gone", not old_alive)
check("pidfile updated to the new server", pid_a2 is not None and pidfile_pid() == pid_a2)

# --- 2. scoped restart leaves another port's dashboard untouched
check("start dashboard B (18951)", start_dash(OTHER))
pid_b = listener_pid(OTHER)
r = run("dashboard", "restart", "-c", CFG, "--port", str(PORT))
check("scoped restart rc 0", r.returncode == 0)
check("A healthy after scoped restart", wait_health(PORT))
check("B untouched (same pid, still healthy)",
      listener_pid(OTHER) == pid_b and health(OTHER))

# --- 3. restart of a stopped dashboard starts one
run("dashboard", "stop", "-c", CFG, "--port", str(PORT))
time.sleep(0.5)
check("A stopped", not health(PORT) and listener_pid(PORT) is None)
r = run("dashboard", "restart", "-c", CFG, "--port", str(PORT))
check("restart-from-stopped rc 0", r.returncode == 0)
check("A healthy (started from stopped)", wait_health(PORT))

# --- 5. the dashboard's own restart endpoint (the header button's backend)
def post_json(port, path, timeout=15):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST", data=b"")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.load(r)


def get_json(port, path, timeout=25):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, json.load(r)


pid_a3 = listener_pid(PORT)
st, body = post_json(PORT, "/api/dashboard/restart")
check("restart endpoint returns ok+restarting",
      st == 200 and body.get("ok") and body.get("restarting"))
pid_new = None
for _ in range(60):
    time.sleep(0.5)
    p = listener_pid(PORT)
    if p is not None and p != pid_a3 and health(PORT):
        pid_new = p
        break
check("endpoint restart brought A back on a new pid", pid_new is not None)
check("endpoint restart left B untouched",
      listener_pid(OTHER) == pid_b and health(OTHER))
st, body = get_json(PORT, "/api/update/check")
check("update-check endpoint responds", st == 200 and ("current" in body or "error" in body))

# --- 6. launchd-style dashboard: the service form carries no --port in its
#       command line (it binds the config's dashboard port). The port-scoped
#       stop must still find it (lsof), and a restart must delegate to a
#       respawning supervisor instead of spawning a duplicate.
PORT2 = 18952
CFG2 = os.path.join(STATE, "config.dash2.yaml")
with open(CFG) as f:
    _txt = f.read()
_txt = re.sub(r"(dashboard:\s*\n\s*host:\s*127\.0\.0\.1\s*\n\s*port:\s*)\d+",
              r"\g<1>" + str(PORT2), _txt, count=1)
with open(CFG2, "w") as f:
    f.write(_txt)

log2 = open(os.path.join(STATE, "dash2.log"), "ab")
p2 = subprocess.Popen([sys.executable, "-m", "llm_router", "dashboard",
                       "-c", CFG2, "--no-browser"],
                      env=ENV, stdout=log2, stderr=subprocess.STDOUT,
                      start_new_session=True)
check("6a: launchd-form dashboard healthy", wait_health(PORT2))
check("6a: listener pid found", listener_pid(PORT2) is not None)
r = run("dashboard", "stop", "-c", CFG2, "--port", str(PORT2))
check("6a: scoped stop SIGTERMs the --port-less dashboard",
      r.returncode == 0 and "sent SIGTERM" in r.stdout)
gone = False
for _ in range(20):
    if p2.poll() is not None:
        gone = True
        break
    time.sleep(0.25)
check("6a: process exited", gone)
check("6a: port free after stop", listener_pid(PORT2) is None)

SUP = os.path.join(STATE, "sup_18952.sh")
with open(SUP, "w") as f:
    f.write("#!/bin/bash\n"
            "while :; do\n"
            f'  "{sys.executable}" -m llm_router dashboard -c "{CFG2}" '
            f'--no-browser >> "{os.path.join(STATE, "dash2.log")}" 2>&1 &\n'
            "  wait $!\n"
            "done\n")
sup = subprocess.Popen(["bash", SUP], env=ENV, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, start_new_session=True)
check("6b: supervisor's dashboard healthy", wait_health(PORT2))
pid_s1 = listener_pid(PORT2)
check("6b: first instance pid found", pid_s1 is not None)
r = run("dashboard", "restart", "-c", CFG2, "--port", str(PORT2))
check("6b: restart rc 0", r.returncode == 0)
check("6b: restart delegated to the supervisor", "supervisor" in r.stdout)
pid_s2, ok = None, False
for _ in range(30):
    time.sleep(0.5)
    p = listener_pid(PORT2)
    if p is not None and p != pid_s1 and health(PORT2):
        pid_s2, ok = p, True
        break
check("6b: supervisor's new instance serves", ok)
try:
    _n = len(subprocess.check_output(["lsof", "-ti", f":{PORT2}", "-sTCP:LISTEN"],
                                     text=True, stderr=subprocess.DEVNULL).split())
except Exception:
    _n = -1
check("6b: exactly one listener (no duplicate spawn)", _n == 1)
check("6b: pidfile updated to the supervisor's instance", pidfile_pid() == pid_s2)
sup.kill()
sup.wait(timeout=10)
run("dashboard", "stop", "-c", CFG2, "--port", str(PORT2))
check("6b: cleanup left nothing on 18952", listener_pid(PORT2) is None)

# --- cleanup
run("dashboard", "stop", "-c", CFG, "--port", str(PORT))
run("dashboard", "stop", "-c", CFG, "--port", str(OTHER))
time.sleep(0.5)
check("nothing listening after final stop",
      listener_pid(PORT) is None and listener_pid(OTHER) is None)

print("RESULT:", "ALL DASHBOARD RESTART CHECKS PASSED" if FAIL == 0 else "FAILURES PRESENT")
sys.exit(FAIL)