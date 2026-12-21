#!/usr/bin/env python3
"""Installed-models (Models page) backend: HF-cache scan + guarded delete.

Covers llm_router.dashboard.list_installed_models / _model_cache_path and
the /api/models + /api/models/delete endpoints against a temp HF_HOME
cache — no real model files are ever touched.

Checks:
  * scan lists only `models--org--repo` dirs (datasets--* ignored), decodes
    repo ids, and reports sizes/file counts;
  * a missing hub scans as empty;
  * delete removes exactly the requested repo's directory and reports
    size_freed; a second delete is a 404;
  * malformed / traversal repo ids are 400 and never resolve outside hub.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
sys.path.insert(0, os.path.join(ROOT, ".."))

from fastapi.testclient import TestClient  # noqa: E402

from llm_router import dashboard as D  # noqa: E402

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


def _mk(hub, name, payload=b""):
    d = os.path.join(hub, name)
    os.makedirs(d, exist_ok=True)
    if payload:
        with open(os.path.join(d, "model.gguf"), "wb") as f:
            f.write(payload)
    return d


def main():
    tmp = tempfile.mkdtemp(prefix="installed-models-")
    try:
        hub = os.path.join(tmp, "hub")
        _mk(hub, "models--unsloth--Qwen3.8-27B-GGUF", b"x" * 1234)
        _mk(hub, "models--Qwen--Qwen3-Embedding-0.6B-GGUF", b"y" * 100)
        _mk(hub, "datasets--foo--bar", b"z" * 999)  # not a model repo
        os.makedirs(os.path.join(hub, "models--broken"), exist_ok=True)  # no repo part

        got = D.list_installed_models(tmp)
        check([m["repo_id"] for m in got]
              == ["Qwen/Qwen3-Embedding-0.6B-GGUF", "unsloth/Qwen3.8-27B-GGUF"],
              "scan lists only models--* dirs, sorted by repo id", str(got))
        by_id = {m["repo_id"]: m for m in got}
        check(by_id["unsloth/Qwen3.8-27B-GGUF"]["size_bytes"] == 1234
              and by_id["unsloth/Qwen3.8-27B-GGUF"]["files"] == 1,
              "scan reports size + file count", str(by_id))
        check(D.list_installed_models(os.path.join(tmp, "no-such-cache")) == [],
              "missing hub scans as empty")
        check(D._repo_id_from_cache_name("models--a--b--c") is None
              and D._repo_id_from_cache_name("models--a--b") == "a/b",
              "decode splits only on double-dash")

        for bad in ("../etc", "a/b/c", "no-slash", "a//b", ".hidden/x", "a/.", ""):
            check(D._model_cache_path(bad, tmp) is None, f"unsafe repo_id rejected: {bad!r}")
        check(D._model_cache_path("org/repo", tmp)
              == os.path.join(hub, "models--org--repo"),
              "valid repo_id resolves inside the hub")

        os.environ["HF_HOME"] = tmp
        client = TestClient(D.build_dashboard_app())
        r = client.get("/api/models")
        check(r.status_code == 200 and r.json()["cache_dir"] == hub
              and len(r.json()["models"]) == 2,
              "GET /api/models lists the temp hub", str(r.status_code))

        r = client.post("/api/models/delete", json={"repo_id": "../etc"})
        check(r.status_code == 400, "traversal delete rejected with 400", str(r.status_code))
        r = client.post("/api/models/delete", json={"repo_id": "ghost/model"})
        check(r.status_code == 404, "missing model delete is 404", str(r.status_code))
        r = client.post("/api/models/delete", json={"repo_id": "Qwen/Qwen3-Embedding-0.6B-GGUF"})
        check(r.status_code == 200 and r.json()["ok"] is True
              and r.json()["size_freed"] == 100,
              "delete removes the repo and reports size_freed", str(r.json()))
        check(not os.path.isdir(os.path.join(hub, "models--Qwen--Qwen3-Embedding-0.6B-GGUF"))
              and os.path.isdir(os.path.join(hub, "models--unsloth--Qwen3.8-27B-GGUF")),
              "delete removes only the requested repo")
        r = client.post("/api/models/delete", json={"repo_id": "Qwen/Qwen3-Embedding-0.6B-GGUF"})
        check(r.status_code == 404, "second delete is 404", str(r.status_code))
        r = client.get("/api/models")
        check([m["repo_id"] for m in r.json()["models"]] == ["unsloth/Qwen3.8-27B-GGUF"],
              "GET /api/models reflects the deletion", str(r.json()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nRESULT: {passes} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
