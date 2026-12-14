#!/usr/bin/env python3
"""tests/test_update_cli.py — `llm-router update` against a fake local origin.

Hermetic: a temp bare "origin" + a clone; the file:// remote means the GitHub
API is skipped and the highest local v* tag wins. --skip-install is always
passed so the real venv is never touched. Checks:
  1. a behind checkout fast-forwards to the newest tag (code + pyproject
     version + stays on its branch, not detached)
  2. idempotent: a second update reports up-to-date and changes nothing
  3. a dirty working tree is refused
  4. a dependency change + --skip-install warns and still updates
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLI = [sys.executable, "-m", "llm_router"]
FAIL = 0


def check(name, cond):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAIL = 1


def g(repo, *a, ident=False):
    cmd = ["git", "-C", str(repo)]
    if ident:
        cmd += ["-c", "user.email=t@t", "-c", "user.name=t"]
    return subprocess.run(cmd + list(a), capture_output=True, text=True)


def pyproj_version(repo):
    txt = (repo / "pyproject.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    return m.group(1) if m else None


def write_pyproj(repo, version, deps="[]"):
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "fake-router"\nversion = "{version}"\n'
        f'dependencies = {deps}\nrequires-python = ">=3.12"\n')


def run_update(repo, *extra):
    return subprocess.run(CLI + ["update", "--repo", str(repo), "--skip-install", *extra],
                          capture_output=True, text=True, timeout=120, cwd=str(ROOT),
                          env=dict(os.environ))


TMP = Path(tempfile.mkdtemp(prefix="update_cli_"))
ORIGIN = TMP / "origin.git"
WORK = TMP / "work"

try:
    subprocess.run(["git", "init", "--bare", "-q", str(ORIGIN)], check=True)
    subprocess.run(["git", "init", "-q", str(WORK)], check=True)

    # c1 @ 0.1.0 (tagged), then c2 @ 0.2.0 (tagged); origin gets both
    write_pyproj(WORK, "0.1.0")
    (WORK / "app.py").write_text("# v1\n")
    g(WORK, "add", "-A")
    g(WORK, "commit", "-qm", "v1", ident=True)
    g(WORK, "tag", "v0.1.0")
    write_pyproj(WORK, "0.2.0")
    (WORK / "app.py").write_text("# v2\n")
    g(WORK, "add", "-A")
    g(WORK, "commit", "-qm", "v2", ident=True)
    g(WORK, "tag", "v0.2.0")
    g(WORK, "remote", "add", "origin", str(ORIGIN))
    g(WORK, "push", "-q", "origin", "--all", "--tags")

    # put the work checkout BEHIND: branch back at v0.1.0, origin ahead at v0.2.0
    g(WORK, "reset", "--hard", "-q", "v0.1.0")
    branch = g(WORK, "symbolic-ref", "--short", "HEAD").stdout.strip()

    # --- 1. behind -> fast-forward to the newest tag
    r = run_update(WORK)
    out = r.stdout + r.stderr
    check("update rc 0", r.returncode == 0)
    check("update reports 0.1.0 -> 0.2.0", "0.1.0" in out and "0.2.0" in out)
    check("work pyproject now 0.2.0", pyproj_version(WORK) == "0.2.0")
    check("HEAD is the v0.2.0 commit",
          g(WORK, "rev-parse", "HEAD").stdout.strip() == g(WORK, "rev-parse", "v0.2.0").stdout.strip())
    check("stayed on its branch (not detached)",
          g(WORK, "symbolic-ref", "--short", "HEAD").stdout.strip() == branch)
    check("restart guidance printed", "dashboard restart" in out)

    # --- 2. idempotent
    r = run_update(WORK)
    out = r.stdout + r.stderr
    check("second update rc 0", r.returncode == 0)
    check("second update says up to date", "up to date" in out and "nothing to do" in out)
    check("second update changed nothing", pyproj_version(WORK) == "0.2.0")

    # --- 3. dirty tree refused
    (WORK / "app.py").write_text("# dirty\n")
    r = run_update(WORK)
    out = r.stdout + r.stderr
    check("dirty update refused (rc != 0)", r.returncode != 0)
    check("dirty refusal explains", "uncommitted" in out)
    g(WORK, "checkout", "-q", "--", "app.py")

    # --- 4. dependency change + --skip-install warns, still updates
    write_pyproj(WORK, "0.3.0", deps='["requests"]')
    (WORK / "app.py").write_text("# v3\n")
    g(WORK, "add", "-A")
    g(WORK, "commit", "-qm", "v3", ident=True)
    g(WORK, "tag", "v0.3.0")
    g(WORK, "push", "-q", "origin", "--all", "--tags")
    g(WORK, "reset", "--hard", "-q", "v0.2.0")
    r = run_update(WORK)
    out = r.stdout + r.stderr
    check("dep-change update rc 0", r.returncode == 0)
    check("dep-change update to 0.3.0", pyproj_version(WORK) == "0.3.0")
    check("dep-change warns about skipped reinstall", "skipped" in out)

finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("RESULT:", "ALL UPDATE CLI CHECKS PASSED" if FAIL == 0 else "FAILURES PRESENT")
sys.exit(FAIL)