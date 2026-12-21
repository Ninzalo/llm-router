"""Web dashboard for the llm-router.

A *separate* FastAPI app (its own process) that observes and controls running
router instances. It:

* discovers running router instances (pidfiles in the state dir + a `ps` scan);
* reads each instance's ``/admin/status`` (models + which one is active);
* tails each model's log for timing lines — llama.cpp ``prompt eval time`` /
  ``eval time`` and splash-serve ``Done ... tok/s`` — and reports **current**
  + **average** pp (prompt) / tg (generation) token rates, both per instance
  and per running LLM;
* offers a structured config editor (with a raw-YAML mode) for the default
  config, a "run a new instance" form, and a live log viewer (router logs +
  each instance's LLM log).

It NEVER starts a router on its own — you click a button to do that.

Run it with ``llm-router dashboard`` (foreground), ``llm-router dashboard -d``
(detached), or stop it with ``llm-router dashboard stop``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from urllib.parse import quote

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from . import __version__
from .config import load_config, safe_filename, set_adapter_options
from .download import DownloadManager
from .__main__ import (
    _is_router_server, _log_file, _pid_alive, _pid_file, _read_pid,
    _running_instances, _state_dir, resolve_config,
)

logger = logging.getLogger("llm_router.dashboard")

DEFAULT_DASH_PORT = 8799
_SEED_CAP = 5 * 1024 * 1024   # at most this many bytes are read when first seeding a log


# --------------------------------------------------------------- rate parsing
_TOK_RE = re.compile(r"([\d.]+)\s*(?:tokens?/sec|t(?:o(?:k)?)?/s)", re.IGNORECASE)
# A field number that may carry thousands separators, e.g. "32,226" or "1.5".
_NUM_FIELD = r"[\d][\d,]*(?:\.\d+)?"


def parse_rate_line(line: str):
    """Return a list of ``(kind, tokens_per_sec)`` for a timing line, else None.

    ``kind`` is ``"prompt"`` (pp — prompt-processing speed) or ``"gen"``
    (tg — generation speed). Two log formats are recognised:

    * **splash serve** — the per-request ``Done`` line this project's models
      emit::

          13:24:11 Done · request 1 · input 32,226 · cached 0 · output 118 ·
          tools 15·5217171e · TTFT 54.1s · 46.2 tok/s · 6.2 tok/cycle

      yields ``gen = 46.2`` (the logged decode rate) and
      ``prompt = (32,226 - 0) / 54.1`` (new prompt tokens / time-to-first-token).
    * **llama.cpp** — per-iteration lines::

          prompt eval time = X ms / N tokens ( ... T tokens/sec)   -> prompt
          eval time = X ms / N tokens ( ... T tokens/sec)          -> gen

      (both the modern ``tokens/sec`` and legacy ``t/s`` rate spellings).

    Returns ``None`` for a line that carries no rate.
    """
    low = line.lower()

    # splash serve: a per-request "Done" line carrying a tok/s rate plus the
    # (input / cached / TTFT) fields needed to derive the prompt rate.
    if "tok/s" in low and "done" in low:
        return _parse_splash_done(low)

    # llama.cpp-style per-iteration line: a "prompt" / "eval" / "generation"
    # line carrying a rate the regex recognises (tokens/sec, token/sec,
    # tok/s, t/s). No rate present -> None.
    if "prompt" in low:
        kind = "prompt"
    elif "eval" in low or "generation" in low:
        kind = "gen"
    else:
        return None
    matches = _TOK_RE.findall(line)
    if not matches:
        return None
    try:
        return [(kind, float(matches[-1]))]
    except ValueError:
        return None


def _parse_splash_done(low: str):
    """Parse a splash ``Done`` line into ``[(kind, tok/s), ...]`` (or None).

    The line is not cleanly splittable (the "·" separator is reused inside
    fields like ``tools 15·<hash>``), so each value is pulled out by its field
    name. The prompt rate is derived rather than logged: it is the number of
    *new* (uncached) prompt tokens divided by the time-to-first-token.
    """
    rates = []
    m_tg = re.search(r"([\d.]+)\s*tok/s", low)
    if m_tg:
        try:
            rates.append(("gen", float(m_tg.group(1))))
        except ValueError:
            pass
    m_in = re.search(r"\binput\s+(" + _NUM_FIELD + ")", low)
    m_ca = re.search(r"\bcached\s+(" + _NUM_FIELD + ")", low)
    m_tt = re.search(r"\bttft\s+([\d.]+)\s*s\b", low)
    if m_in and m_ca and m_tt:
        try:
            new_tokens = float(m_in.group(1).replace(",", "")) - float(m_ca.group(1).replace(",", ""))
            ttft = float(m_tt.group(1))
            if ttft > 0 and new_tokens > 0:
                rates.append(("prompt", new_tokens / ttft))
        except ValueError:
            pass
    return rates or None


class RateTracker:
    """Tracks current + average pp/tg rates per model, persisting across restarts.

    pp = prompt-processing speed (new prompt tokens / time-to-first-token);
    tg = token-generation speed (decode tokens/sec). Keys are arbitrary strings
    (``"<port>:<model>"``). For each model we tail newly-appended bytes from its
    log and keep the most recent ``_SAMPLE_CAP`` rate pairs (one per request); a
    model's log is *appended* (never truncated) by the router.

    The pp/tg *averages* must never disappear on a model/router/dashboard restart
    (and must survive a model switch — a stopped model keeps its average even
    though it shows no current rate). They reset only for a model that was never
    started via the router before. To guarantee that, each model's rate window is
    persisted to ``<state_dir>/rates.json`` (keyed by the log file's real path);
    the live *current* rates are deliberately not persisted. On first sight of a
    model in a process we adopt its persisted window (so the average resumes
    exactly where it left off). ``sample`` (running models) returns a live current
    rate plus the average over the window; ``avg_snapshot`` (stopped models)
    returns the average with an empty current.
    """

    _SAMPLE_CAP = 50   # most recent rate pairs kept per model (feeds the average)
    _RECENT_CAP = 10   # most recent rates kept per instance (the hover table)
    _PERSIST = ("pos", "samples")   # the only fields written to disk (no current)

    def __init__(self, state_dir: str | None = None):
        self._st: dict[str, dict] = {}
        self._state_dir = state_dir
        self._dirty = False
        self._recent: dict[str, deque] = {}   # port -> most recent (model, pp, tg)

    def _fresh(self, key: str, pos: int) -> dict:
        return {
            "pos": pos, "samples": [],
            "cur_pp": None, "cur_tg": None,
        }

    # --------------------------------------------------------- persistence
    def _rates_path(self) -> str:
        assert self._state_dir is not None
        return os.path.join(self._state_dir, "rates.json")

    def _load_state(self, path_real: str):
        """Load a model's persisted rate window (or None if it was never tracked).

        Returns a fresh state whose window is the persisted one; the live current
        rates start empty (they are re-observed, not persisted). A pre-1.2.7 file
        stored running sums instead of a window; that format is detected and
        re-seeded from the log (pos reset to 0 so the whole appended history is
        read once, rebuilding the last ``_SAMPLE_CAP`` pairs).
        """
        if not self._state_dir:
            return None
        try:
            with open(self._rates_path(), "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        st = data.get(path_real) if isinstance(data, dict) else None
        if not isinstance(st, dict):
            return None
        samples = st.get("samples")
        if not isinstance(samples, list):
            # Old format (sums only) -> re-seed the window from the log.
            return {"pos": 0, "samples": [], "cur_pp": None, "cur_tg": None}
        pairs = [s for s in samples if isinstance(s, (list, tuple)) and len(s) == 2]
        pairs = [[pp, tg] for pp, tg in pairs][-self._SAMPLE_CAP:]
        try:
            pos = max(0, int(st.get("pos", 0)))
        except (TypeError, ValueError):
            pos = 0
        return {"pos": pos, "samples": pairs, "cur_pp": None, "cur_tg": None}

    def flush(self):
        """Persist every tracked model's rate window (pos + recent samples).

        Merges into the existing file (never deletes) so a model's averages
        survive even after it stops. Only ``_PERSIST`` fields are written — the
        live current rates are deliberately not stored.
        """
        if not self._state_dir or not self._dirty:
            return
        updated: dict[str, dict] = {}
        for st in self._st.values():
            p = st.get("_path")
            if p:
                updated[p] = {k: st[k] for k in self._PERSIST}
        if not updated:
            self._dirty = False
            return
        try:
            with open(self._rates_path(), "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data.update(updated)
        try:
            os.makedirs(self._state_dir, exist_ok=True)
            tmp = self._rates_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self._rates_path())
            self._dirty = False
        except OSError:
            pass

    def clear_all(self) -> int:
        """Erase every stored rate: the in-memory windows, the recent (hover)
        list, and the persisted ``rates.json``.

        The cleared averages stay empty until NEW requests arrive — each
        still-existing model log is re-aimed at its current end (``pos = file
        size``) so the window is NOT re-seeded from log history (the normal
        first-sight behaviour reads back up to ``_SEED_CAP`` bytes, which would
        immediately repopulate the average). Returns the number of model rate
        entries that were cleared.
        """
        paths: set = set()
        for st in self._st.values():
            p = st.get("_path")
            if p:
                paths.add(p)
        if self._state_dir:
            try:
                with open(self._rates_path(), "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    paths.update(str(k) for k in data)
            except (OSError, ValueError):
                pass
        count = len(paths)
        new = {}
        for p in paths:
            try:
                new[p] = {"pos": os.path.getsize(p), "samples": []}
            except OSError:
                new[p] = {"pos": 0, "samples": []}
        self._st.clear()
        self._recent.clear()
        self._dirty = False
        if self._state_dir:
            try:
                os.makedirs(self._state_dir, exist_ok=True)
                tmp = self._rates_path() + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(new, f)
                os.replace(tmp, self._rates_path())
            except OSError:
                pass
        return count

    # ------------------------------------------------------------- sampling
    def _tail(self, key: str, path: str):
        """Adopt the model's state (or create it) and tail newly-appended bytes.

        On first sight the persisted window is adopted (so the average resumes
        across a restart); a pre-1.2.7 file (sums only) is re-seeded from the log
        because its tail offset starts at 0. Returns the state, or None if the
        log path is missing.
        """
        if not path or not os.path.exists(path):
            return None
        try:
            size = os.path.getsize(path)
        except OSError:
            return None
        st = self._st.get(key)
        if st is None:
            path_real = os.path.realpath(path)
            persisted = self._load_state(path_real)
            if persisted is not None:
                st = persisted
                st["pos"] = min(st["pos"], size)   # never read ahead of the file
            else:
                st = self._fresh(key, max(0, size - _SEED_CAP))
            st["_path"] = path_real
            self._st[key] = st
        if size < st["pos"]:
            # Log rotated/truncated: keep the window; re-aim at the (new) tail so
            # we don't double-count new content.
            st["pos"] = max(0, size - _SEED_CAP)
        if size > st["pos"]:
            try:
                with open(path, "rb") as f:
                    f.seek(st["pos"])
                    data = f.read(size - st["pos"])
                st["pos"] = size
                self._absorb(key, data.decode("utf-8", "replace"))
                self._dirty = True
            except OSError:
                pass
        return st

    def sample(self, key: str, path: str):
        """Live rate snapshot for a running model: average over the window plus
        the current rates (latest request observed in this process)."""
        st = self._tail(key, path)
        return self._snapshot(st) if st else None

    def _absorb(self, key: str, text: str):
        st = self._st[key]
        port, _, model_name = key.partition(":")
        recent = self._recent.setdefault(port, deque(maxlen=self._RECENT_CAP))
        for line in text.splitlines():
            rates = parse_rate_line(line)
            if not rates:
                continue
            pp = tg = None
            for kind, val in rates:
                if kind == "prompt":
                    pp = val
                else:
                    tg = val
            if pp is None and tg is None:
                continue
            st["samples"].append([pp, tg])
            if len(st["samples"]) > self._SAMPLE_CAP:
                del st["samples"][: len(st["samples"]) - self._SAMPLE_CAP]
            if pp is not None:
                st["cur_pp"] = pp
            if tg is not None:
                st["cur_tg"] = tg
            recent.append({"model": model_name, "pp": pp, "tg": tg})

    def _snapshot(self, st: dict) -> dict | None:
        """Rate snapshot for a state: average over the recent window + the live
        current rates (empty until a request is observed in this process)."""
        pp_vals = [s[0] for s in st["samples"] if s[0] is not None]
        tg_vals = [s[1] for s in st["samples"] if s[1] is not None]
        if not pp_vals and not tg_vals:
            return None
        return {
            "pp_current": round(st["cur_pp"], 2) if st["cur_pp"] is not None else None,
            "tg_current": round(st["cur_tg"], 2) if st["cur_tg"] is not None else None,
            "pp_avg": round(sum(pp_vals) / len(pp_vals), 2) if pp_vals else None,
            "tg_avg": round(sum(tg_vals) / len(tg_vals), 2) if tg_vals else None,
            "pp_n": len(pp_vals), "tg_n": len(tg_vals),
        }

    def avg_snapshot(self, key: str, path: str):
        """Average-rate snapshot for a model that may be stopped: the average over
        its persisted window, with an *empty* current. Re-seeds from the log if
        the model was never tracked in this process. Returns None only if the
        model was never started via the router (no window exists anywhere)."""
        st = self._tail(key, path)
        if st is None:
            return None
        snap = self._snapshot(st)
        if snap:
            snap["pp_current"] = None
            snap["tg_current"] = None
        return snap

    def recent(self, port: str, limit: int | None = None):
        """Most recent (model, pp, tg) rate entries for an instance (hover table)."""
        d = self._recent.get(port)
        if not d:
            return []
        items = list(d)
        return items[-limit:] if limit else items

    def aggregate_avg(self, keys):
        """Instance-level average pooled across the recent windows of ``keys``
        (every model of the instance that has produced rates, running or stopped).
        Returns ``{"pp_avg","tg_avg","pp_n","tg_n"}`` or None if no samples yet."""
        pp_vals: list[float] = []
        tg_vals: list[float] = []
        for k in keys:
            st = self._st.get(k)
            if not st:
                continue
            for s in st["samples"]:
                if s[0] is not None:
                    pp_vals.append(s[0])
                if s[1] is not None:
                    tg_vals.append(s[1])
        if not pp_vals and not tg_vals:
            return None
        return {
            "pp_avg": round(sum(pp_vals) / len(pp_vals), 2) if pp_vals else None,
            "tg_avg": round(sum(tg_vals) / len(tg_vals), 2) if tg_vals else None,
            "pp_n": len(pp_vals), "tg_n": len(tg_vals),
        }


def _router_rate(active_rate, tracker, inst_keys):
    """Build the instance (router) rate object.

    The *current* pp/tg come from the active (currently-running) model (empty
    until a request is observed for it); the *average* pp/tg are pooled across
    ALL models of the instance that have produced rates (running or stopped —
    their windows persist). The average is therefore independent of the active
    model and survives a model switch even when the newly-active model has no
    rate yet. Returns None only when there is neither an active-model rate nor
    any pooled window.
    """
    agg = tracker.aggregate_avg(inst_keys) or {}
    if not active_rate and agg.get("pp_avg") is None and agg.get("tg_avg") is None:
        return None
    return {
        "pp_current": (active_rate or {}).get("pp_current"),
        "tg_current": (active_rate or {}).get("tg_current"),
        "pp_avg": agg.get("pp_avg"),
        "tg_avg": agg.get("tg_avg"),
        "pp_n": agg.get("pp_n") or (active_rate or {}).get("pp_n"),
        "tg_n": agg.get("tg_n") or (active_rate or {}).get("tg_n"),
    }


# ----------------------------------------------------------------- small utils
def _port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except Exception:
        return False


def _suggest_port(inst_ports, cfg_port: int) -> int:
    for off in range(1, 200):
        cand = cfg_port + off
        if cand not in inst_ports and not _port_in_use(cand):
            return cand
    for cand in range(8800, 9000):
        if cand not in inst_ports and not _port_in_use(cand):
            return cand
    return cfg_port + 1


def _log_id(path: str) -> str:
    return hashlib.sha1(os.path.realpath(path).encode()).hexdigest()[:16]


def _routers_for_port(port: int) -> list:
    """PIDs of the router instance bound to ``port``, scoped to that port only.

    Sources: the pidfile ``run`` writes for this port, plus any stray
    ``serve``/``run`` server whose command line carries ``--port <port>`` (or a
    pidfile/log name ``<port>``). The port is matched with a word boundary so
    port 1859 never matches 18591 — this never signals other-port instances.
    """
    pids: set = set()
    me = os.getpid()
    pid = _read_pid(_pid_file(port))
    if pid and pid != me and _pid_alive(pid):
        pids.add(pid)
    want = str(port)
    try:
        out = subprocess.check_output(
            ["ps", "-A", "-o", "pid=", "-o", "command="], text=True
        )
        for ln in out.splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) != 2 or not parts[0].isdigit():
                continue
            p = int(parts[0])
            if p in pids or p == me:
                continue
            cmd = parts[1]
            if not _is_router_server(cmd):
                continue
            toks = cmd.split()
            for i, t in enumerate(toks):
                if (t == "--port" and i + 1 < len(toks) and toks[i + 1] == want) or t == f"--port={want}":
                    pids.add(p)
                    break
    except Exception:
        pass
    return sorted(pids)


def _self_bind_hints():
    """(host, port) this dashboard process was started with, best-effort from
    its own command line — the `-d` uvicorn spawn always carries --host/--port;
    a foreground CLI run may omit flags that equal the config defaults."""
    host = port = None
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == "--host" and i + 1 < len(argv):
            host = argv[i + 1]
        elif a == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                pass
        elif a.startswith("--host="):
            host = a.split("=", 1)[1]
        elif a.startswith("--port="):
            try:
                port = int(a.split("=", 1)[1])
            except ValueError:
                pass
    return host, port


def _dash_bind():
    """The bind address this dashboard serves on: command-line hints first,
    then the config's dashboard section, then the defaults."""
    host, port = _self_bind_hints()
    if host is None or port is None:
        try:
            d = load_config(str(resolve_config())).dashboard
            host = host or d.host
            port = port or d.port
        except Exception:
            pass
    return host or "127.0.0.1", port or DEFAULT_DASH_PORT


# ------------------------------------------------------------------- HF cache
def _hf_cache_dir() -> str:
    """Root of the local Hugging Face cache (HF_HOME, else ~/.cache/huggingface)."""
    return os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface")


def _hub_dir(cache_dir: str | None = None) -> str:
    return os.path.join(cache_dir or _hf_cache_dir(), "hub")


def _repo_id_from_cache_name(name: str) -> str | None:
    """``models--unsloth--Qwen3.8-27B-GGUF`` -> ``unsloth/Qwen3.8-27B-GGUF``.

    HF encodes the ``/`` in a repo id as ``--``; each of org/repo may itself
    contain single dashes, so the split must be on the double-dash only.
    """
    if not name.startswith("models--"):
        return None
    parts = name[len("models--"):].split("--")
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0] + "/" + parts[1]


_REPO_PART_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]*$")


def _model_cache_path(repo_id: str, cache_dir: str | None = None) -> str | None:
    """Absolute hub path for ``org/repo``, or None for a malformed/unsafe id.

    The returned path is built purely from the validated parts, so a
    ``../``-style id can never escape the hub.
    """
    parts = repo_id.split("/")
    if len(parts) != 2 or any(not _REPO_PART_RE.match(p) for p in parts):
        return None
    return os.path.join(_hub_dir(cache_dir), "models--" + "--".join(parts))


def _dir_size(path: str) -> tuple[int, int]:
    """(total bytes, regular-file count) under path, not following symlinks."""
    total, files = 0, 0
    for root, _dirs, names in os.walk(path, followlinks=False):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))
                files += 1
            except OSError:
                pass
    return total, files


def _is_within(path: str, root: str) -> bool:
    """True if canonical `path` is `root` itself or inside it."""
    return path == root or path.startswith(root + os.sep)


def _symlink_targets(root: str) -> set[str]:
    """Canonical paths of everything symlinked under `root` (files and dirs)."""
    out: set[str] = set()
    for r, dirs, names in os.walk(root, followlinks=False):
        for n in names:
            p = os.path.join(r, n)
            if os.path.islink(p):
                out.add(os.path.realpath(p))
        for d in list(dirs):
            p = os.path.join(r, d)
            if os.path.islink(p):
                out.add(os.path.realpath(p))
                dirs.remove(d)  # do not descend into symlinked dirs
    return out


def _collect_real_files(root: str) -> dict[str, int]:
    """``{realpath: size}`` for every regular file under `root`, following
    symlinks, deduplicated by realpath (a blob linked from both `blobs/`
    and `snapshots/` counts once)."""
    out: dict[str, int] = {}
    for r, _dirs, names in os.walk(root, followlinks=False):
        for n in names:
            p = os.path.join(r, n)
            try:
                if os.path.isfile(p):  # follows symlinks
                    rp = os.path.realpath(p)
                    if rp not in out:
                        out[rp] = os.path.getsize(p)
            except OSError:
                pass
    return out


def delete_installed_model(repo_id: str, cache_dir: str | None = None) -> dict:
    """Delete one installed model's cache entry, blobs included.

    The HF hub keeps the real data in a *shared* ``hub/blobs/`` (and
    sometimes shared snapshot dirs): a repo's ``blobs/*`` and
    ``snapshots/*`` entries are symlinks into it, so a plain
    ``shutil.rmtree`` on the ``models--org--repo`` dir only unlinks those
    symlinks and the bytes survive. This first removes the repo tree,
    then deletes every in-hub symlink target the repo pointed at that no
    other repo (model or dataset) still references. Targets outside the
    hub, and targets still referenced elsewhere, are never touched.

    Raises ``ValueError`` for a malformed/unsafe id and
    ``FileNotFoundError`` when the model is not installed.
    """
    target = _model_cache_path(repo_id, cache_dir)
    if target is None:
        raise ValueError(f"invalid repo_id {repo_id!r}")
    if not os.path.isdir(target):
        raise FileNotFoundError(f"model {repo_id} not installed")
    hub_real = os.path.realpath(os.path.dirname(target))
    target_real = os.path.realpath(target)

    tree_files = _collect_real_files(target)  # sizes captured pre-deletion
    candidates = {
        rp for rp in _symlink_targets(target)
        if _is_within(rp, hub_real) and not _is_within(rp, target_real)
    }
    candidate_files: dict[str, int] = {}
    for rp in candidates:
        if os.path.isdir(rp) and not os.path.islink(rp):
            candidate_files.update(_collect_real_files(rp))
    sizes = dict(tree_files); sizes.update(candidate_files)

    shutil.rmtree(target)

    # The hub keeps per-repo download locks in hub/.locks/<repo dir>; drop
    # the deleted repo's lock dir too (lock files are inert once the repo
    # is gone, but stale dirs pile up otherwise).
    lock_dir = os.path.join(hub_real, ".locks", os.path.basename(target_real))
    if os.path.isdir(lock_dir):
        shutil.rmtree(lock_dir, ignore_errors=True)
    referenced: set[str] = set()
    try:
        siblings = os.listdir(hub_real)
    except OSError:
        siblings = []
    for entry in siblings:
        if entry.startswith(("models--", "datasets--")):
            p = os.path.join(hub_real, entry)
            if os.path.isdir(p):
                referenced |= _symlink_targets(p)

    deleted = {rp for rp in tree_files if _is_within(rp, target_real)}
    for rp in sorted(candidates):
        if rp in referenced or not os.path.lexists(rp):
            continue
        if os.path.isdir(rp) and not os.path.islink(rp):
            deleted.update(q for q in candidate_files if _is_within(q, rp))
            shutil.rmtree(rp, ignore_errors=True)
        else:
            deleted.add(rp)
            try:
                os.unlink(rp)
            except OSError:
                pass
    return {"ok": True, "repo_id": repo_id,
            "size_freed": sum(sizes.get(rp, 0) for rp in deleted)}


def list_installed_models(cache_dir: str | None = None) -> list[dict]:
    """All model repos present in the HF cache hub.

    Sorted by the model's own name (the part after ``org/``), not by the
    author — so ``Qwen3-Embedding`` sorts before ``Qwen3.8-27B`` even
    when the orgs differ. Case-insensitive, repo id as tie-break.
    """
    hub = _hub_dir(cache_dir)
    if not os.path.isdir(hub):
        return []
    out = []
    for name in sorted(os.listdir(hub)):
        repo_id = _repo_id_from_cache_name(name)
        if repo_id is None:
            continue
        path = os.path.join(hub, name)
        if not os.path.isdir(path):
            continue
        size, files = _dir_size(path)
        out.append({"repo_id": repo_id, "path": path,
                    "size_bytes": size, "files": files})
    out.sort(key=lambda m: (m["repo_id"].split("/", 1)[-1].lower(), m["repo_id"]))
    return out


# -------------------------------------------------------------------- the app
def _adapter_list_for_config(structured: dict, path: str) -> list[dict]:
    """Adapters available to a new instance: ``[{name, enabled, builtin}]``.

    Built-ins (e.g. codex) always appear — the router ships them even when
    the config has no ``adapters:`` section — plus any non-builtin names
    from the config. ``enabled`` comes from the loaded config when it
    parses, else from the raw ``adapters:`` mapping. Sorted by name.
    """
    from .adapter_manager import BUILTIN_ADAPTERS
    raw = (structured or {}).get("adapters") if isinstance(structured, dict) else None
    enabled: dict[str, bool] = {}
    if isinstance(raw, dict):
        for name, spec in raw.items():
            enabled[name] = bool(isinstance(spec, dict) and spec.get("enabled"))
    try:
        cfg = load_config(path)
        enabled = {name: bool(spec.enabled) for name, spec in cfg.adapters.items()}
    except Exception:
        pass
    names = set(BUILTIN_ADAPTERS) | set(enabled)
    return [{"name": n, "enabled": bool(enabled.get(n)), "builtin": n in BUILTIN_ADAPTERS}
            for n in sorted(names)]


def build_dashboard_app() -> FastAPI:
    app = FastAPI(title="llm-router dashboard", docs_url=None, openapi_url=None, redoc_url=None)
    tracker = RateTracker(state_dir=str(_state_dir()))
    app.state.tracker = tracker

    static_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "dashboard.html")
    try:
        with open(static_path, "r", encoding="utf-8") as f:
            html = f.read()
    except OSError:
        html = "<h1>llm-router dashboard</h1><p>static/dashboard.html missing</p>"

    # -------------------------------------------------------------- helpers
    def _default_cfg():
        try:
            return load_config(resolve_config())
        except Exception:
            return None

    def _gather_instances():
        """Synchronous: discover instances, query each /admin/status, sample rates.

        Returns the full payload for ``GET /api/instances`` (and the allowlists
        the log endpoints reuse).
        """
        cfg = _default_cfg()
        cfg_port = cfg.port if cfg else 8787
        insts = _running_instances()
        inst_ports = {i["port"] for i in insts}
        out = []
        for inst in insts:
            port = inst["port"]
            host = inst["host"]
            base = f"http://{host}:{port}"
            base_url = f"{base}/v1"
            reached = False
            status = None
            try:
                r = httpx.get(base + "/admin/status", timeout=3.0)
                if r.status_code == 200:
                    status = r.json()
                    reached = True
            except Exception:
                pass
            entry = {
                "port": port, "host": host, "base_url": base_url,
                "pid": inst["pid"], "sources": inst["sources"],
                "reached": reached, "active": None, "ready": False,
                "router": None, "models": [], "adapters": [],
                "router_log": os.fspath(_log_file(port)),
            }
            if status:
                # Adapters tied to this instance (proxied /admin/adapters).
                # Only ACTIVE (running) ones are included — the Overview
                # shows the section only when this list is non-empty. A
                # failed/stale adapters call leaves it empty rather than
                # failing the whole instance gather.
                try:
                    ar = httpx.get(base + "/admin/adapters", timeout=3.0)
                    if ar.status_code == 200:
                        for a in ar.json().get("adapters", []):
                            if not isinstance(a, dict) or not a.get("running"):
                                continue
                            listen = a.get("listen") or host
                            # A wildcard bind isn't dialable; show the
                            # instance's own host (adapters are reachable
                            # there) instead of 0.0.0.0.
                            if listen in ("0.0.0.0", "::", "*"):
                                listen = host
                            entry["adapters"].append({
                                "name": a.get("name"),
                                "base_url": f"http://{listen}:{a.get('port')}",
                                "port": a.get("port"),
                                "listen": a.get("listen"),
                                "running": True,
                                "state": a.get("state"),
                                "managed": a.get("managed"),
                                "external": a.get("external"),
                                "pid": a.get("pid"),
                            })
                except Exception:
                    pass
                active = status.get("active")
                entry["active"] = active
                entry["ready"] = bool(active)
                active_rate = None
                inst_keys = []
                for m in status.get("models", []):
                    key = f"{port}:{m['name']}"
                    if m.get("running"):
                        llm_rate = tracker.sample(key, m.get("log_path"))
                    else:
                        llm_rate = tracker.avg_snapshot(key, m.get("log_path"))
                    if m.get("active"):
                        active_rate = llm_rate
                    inst_keys.append(key)
                    entry["models"].append({
                        "name": m["name"], "kind": m.get("kind"),
                        "running": m.get("running"), "active": m.get("active"),
                        "state": m.get("state"),
                        "context_length": m.get("context_length"),
                        "managed": m.get("managed"), "external": m.get("external"),
                        "pid": m.get("pid"), "port": m.get("port"),
                        "base_url": m.get("base_url"), "log_path": m.get("log_path"),
                        "llm": llm_rate,
                    })
                # Instance (router) rate: current pp/tg from the active (running)
                # model; average pp/tg pooled across ALL models of the instance
                # that have produced rates (their windows persist after stop).
                entry["router"] = _router_rate(active_rate, tracker, inst_keys)
                entry["router_recent"] = tracker.recent(str(port))
            out.append(entry)
        tracker.flush()  # persist rate windows so averages survive restarts
        default_running = any(i["port"] == cfg_port and i["reached"] for i in out)
        return {
            "default": {
                "path": str((cfg.source if cfg else None) or resolve_config()),
                "port": cfg_port,
                "running": default_running,
            },
            "instances": out,
            "suggested_port": _suggest_port(inst_ports, cfg_port),
            "version": __version__,
        }

    def _idmap(data):
        m = {}
        for inst in data["instances"]:
            m[_log_id(inst["router_log"])] = os.path.realpath(inst["router_log"])
            for mo in inst["models"]:
                if mo.get("running") and mo.get("log_path"):
                    m[_log_id(mo["log_path"])] = os.path.realpath(mo["log_path"])
        return m

    def _spawn_router(config_path: str, port: int, preload, model_names=None, default_model=None) -> int:
        """Spawn ``llm-router run ...`` in the background; returns the launch pid."""
        config_path = os.fspath(config_path)
        cfg = load_config(config_path)
        run_cfg = config_path
        if model_names is not None:
            run_cfg = _write_instance_config(cfg, port, model_names, default_model)
        argv = [sys.executable, "-m", "llm_router", "run", "--config", run_cfg, "--port", str(port)]
        if preload is True:
            argv.append("--preload")
        elif preload is False:
            argv.append("--no-preload")
        logger.info("dashboard: starting router on :%d (config %s): %s", port, run_cfg, " ".join(argv))
        # `llm-router run` daemonizes itself (double-fork); Popen just triggers it.
        proc = subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, env=os.environ.copy(),
        )
        return proc.pid

    def _write_instance_config(cfg, port: int, model_names, default_model) -> str:
        """Write a per-instance config (a subset of the default's models)."""
        inst_dir = os.path.join(_state_dir(), "instances")
        os.makedirs(inst_dir, exist_ok=True)
        want = set(model_names)
        raw_models = (cfg.raw or {}).get("models", []) or []
        sel = [m for m in raw_models if isinstance(m, dict) and m.get("name") in want]
        if not sel:
            sel = raw_models
        names = {m.get("name") for m in sel if isinstance(m, dict)}
        if default_model and default_model in names:
            dm = default_model
        elif cfg.default_model in names:
            dm = cfg.default_model
        else:
            dm = sel[0]["name"] if sel else None
        doc = {
            "router": {
                "host": cfg.host, "port": port, "api_key": cfg.api_key,
                "default_model": dm, "startup_timeout": cfg.startup_timeout,
                "health_interval": cfg.health_interval, "health_path": cfg.health_path,
                "log_dir": cfg.log_dir, "keep_inactive_stopped": cfg.keep_inactive_stopped,
                "preload": cfg.preload, "shutdown_grace": cfg.shutdown_grace,
            },
            "models": sel,
        }
        path = os.path.join(inst_dir, f"instance-{port}.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        return path

    def _save_structured(router: dict, models: list, dashboard: dict | None = None) -> dict:
        path = os.fspath(resolve_config())
        existing = {}
        if os.path.exists(path):
            try:
                loaded = yaml.safe_load(open(path, encoding="utf-8").read())
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}
        existing["router"] = router
        existing["models"] = models
        if dashboard is not None:
            existing["dashboard"] = dashboard
        text = yaml.safe_dump(existing, sort_keys=False, allow_unicode=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            load_config(tmp)  # validate before committing
        except Exception as e:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return {"ok": False, "error": str(e)}
        if os.path.exists(path):
            try:
                shutil.copy2(path, path + ".bak")
            except OSError:
                pass
        os.replace(tmp, path)
        return {"ok": True, "path": path}

    def _save_raw(text: str) -> dict:
        path = os.fspath(resolve_config())
        try:
            yaml.safe_load(text)
        except Exception as e:
            return {"ok": False, "error": f"YAML parse error: {e}"}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            load_config(tmp)
        except Exception as e:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return {"ok": False, "error": str(e)}
        if os.path.exists(path):
            try:
                shutil.copy2(path, path + ".bak")
            except OSError:
                pass
        os.replace(tmp, path)
        return {"ok": True, "path": path}

    # ------------------------------------------------------------ endpoints
    @app.get("/", response_class=HTMLResponse)
    async def index():
        return html

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "llm-router dashboard", "version": __version__}

    @app.get("/api/update/check")
    async def api_update_check():
        """Newest GitHub release vs this checkout — the header's
        Check-for-updates button. Read-only: never fetches, never moves the
        checkout (`llm-router update` applies it)."""
        def _check():
            # Lazy import: the CLI's update helpers live in __main__ (main() is
            # guarded, so importing it has no side effects) — one source of
            # truth for release resolution instead of duplicating it here.
            from llm_router import __main__ as _cli
            repo = _cli._repo_root_for_module()
            if repo is None:
                return {"ok": False,
                        "error": "this install is not an editable git checkout"}
            tag, how = _cli._latest_release(repo)
            if not tag:
                return {"ok": False,
                        "error": "could not reach GitHub and no local v* tags"}
            data = _cli._pyproject_toml(repo)
            cur = (data or {}).get("project", {}).get("version") if data else None
            target = tag[1:] if tag.startswith("v") else tag
            cv, tv = _cli._ver_tuple(cur or ""), _cli._ver_tuple(target)
            return {"ok": True, "current": cur, "latest": tag, "how": how,
                    "available": bool(cv and tv and cv < tv),
                    "ahead": bool(cv and tv and cv > tv)}
        return await asyncio.to_thread(_check)

    @app.post("/api/dashboard/restart")
    async def api_dashboard_restart():
        """Restart THIS dashboard via the CLI's proven `dashboard restart`
        path, scoped to our own host/port/config. The spawn is delayed so the
        response reaches the browser first; the page polls /health and reloads
        onto the new code."""
        host, port = _dash_bind()
        cmd = [sys.executable, "-m", "llm_router", "dashboard", "restart",
               "--host", host, "--port", str(port)]
        cfg = os.environ.get("LLM_ROUTER_CONFIG")
        if cfg:
            cmd += ["-c", cfg]

        async def _spawn():
            await asyncio.sleep(0.75)  # let the response out before we die
            try:
                with open(_state_dir() / "dashboard-restart.log", "ab") as logf:
                    subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True,
                                     close_fds=True)
            except Exception:
                pass  # the page will notice the server never came back

        asyncio.create_task(_spawn())
        return {"ok": True, "restarting": True, "host": host, "port": port}

    @app.get("/api/instances")
    async def api_instances():
        return await asyncio.to_thread(_gather_instances)

    @app.post("/api/rates/clear")
    def api_clear_rates():
        """Erase all stored pp/tg rate windows (per model + instance averages).

        The cleared rates stay empty until new requests arrive (each model's log
        tail is re-aimed at its current end, so nothing is re-seeded from history).
        A sync ``def`` so the file I/O runs in a worker thread, not on the loop.
        """
        n = tracker.clear_all()
        return {"ok": True, "cleared": n}

    @app.get("/api/config")
    async def api_get_config():
        def _load():
            path = os.fspath(resolve_config())
            exists = os.path.exists(path)
            raw_text = ""
            if exists:
                with open(path, encoding="utf-8") as f:
                    raw_text = f.read()
            errors = None
            structured = None
            try:
                structured = yaml.safe_load(raw_text) or {}
                if not isinstance(structured, dict):
                    errors = "config root must be a mapping"
                    structured = {}
            except Exception as e:
                errors = f"YAML parse error: {e}"
                structured = {}
            if errors is None:
                try:
                    load_config(path)
                except Exception as e:
                    errors = str(e)
            return {
                "path": path, "exists": exists, "valid": errors is None, "errors": errors,
                "router": (structured or {}).get("router", {}) or {},
                "models": (structured or {}).get("models", []) or [],
                "dashboard": (structured or {}).get("dashboard", {}) or {},
                "adapters": _adapter_list_for_config(structured, path),
                "raw": raw_text,
            }
        return await asyncio.to_thread(_load)

    @app.put("/api/config")
    async def api_save_config(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "body must be a JSON object"}, status_code=400)
        router = body.get("router", {}) or {}
        models = body.get("models", []) or []
        dashboard = body.get("dashboard")  # None => keep the existing section
        return await asyncio.to_thread(_save_structured, router, models, dashboard)

    @app.put("/api/config/raw")
    async def api_save_config_raw(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("raw", ""), str):
            return JSONResponse({"ok": False, "error": "body must be a JSON object with a 'raw' string"}, status_code=400)
        text = body.get("raw", "")
        return await asyncio.to_thread(_save_raw, text)

    @app.post("/api/config/reload")
    def api_reload_instances():
        # Best-effort: tell every running router instance to live-reload its
        # config file NOW (the dashboard calls this right after a config save,
        # so clients see the new values without waiting for each router's
        # watcher tick). Routers without the endpoint (older versions) and
        # unreachable instances are reported in `failed`, never raised — the
        # watcher still picks the file up on its own.
        reloaded: list[int] = []
        failed: list[int] = []
        for inst in _running_instances():
            port = inst["port"]
            host = inst.get("host") or "127.0.0.1"
            try:
                r = httpx.post(f"http://{host}:{port}/admin/reload", timeout=5.0)
                (reloaded if r.status_code == 200 else failed).append(port)
            except Exception:
                failed.append(port)
        return {"ok": True, "reloaded": reloaded, "failed": failed}

    @app.post("/api/run-default")
    async def api_run_default():
        def _run():
            path = os.fspath(resolve_config())
            try:
                cfg = load_config(path)
            except Exception as e:
                return {"ok": False, "error": str(e)}
            port = cfg.port
            if _port_in_use(port):
                return {"ok": True, "already_running": True, "port": port}
            _spawn_router(path, port, preload=None)
            return {"ok": True, "already_running": False, "port": port}
        return await asyncio.to_thread(_run)

    @app.post("/api/run-instance")
    async def api_run_instance(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "body must be a JSON object"}, status_code=400)
        try:
            port = int(body.get("port") or 0)
        except (TypeError, ValueError):
            port = 0
        model_names = body.get("models") or None
        default_model = body.get("default_model")
        preload = body.get("preload")
        if not port:
            data = await asyncio.to_thread(_gather_instances)
            port = data["suggested_port"]
        if _port_in_use(port):
            return {"ok": False, "error": f"port {port} is already in use"}
        try:
            pid = await asyncio.to_thread(
                _spawn_router, resolve_config(), port, preload, model_names, default_model
            )
        except Exception as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "port": port, "launch_pid": pid}

    def _terminate_port(port: int):
        """SIGTERM the router instance(s) bound to ``port`` (pidfile or command
        line), wait up to the grace for them to exit, SIGKILL any straggler and
        drop the pidfile. Returns ``(pids, sigkill)``; raises ``PermissionError``
        if a pid cannot be signalled. Scoped to the port: only the instance
        whose pidfile or command line carries this port is touched, so other
        instances are unaffected. Shared by /api/instances/stop and
        /api/instances/restart."""
        pids = _routers_for_port(port)
        if not pids:
            return [], False
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except PermissionError:
                raise
        grace = 15.0
        remaining = set(pids)
        deadline = time.time() + grace
        while remaining and time.time() < deadline:
            for pid in list(remaining):
                if not _pid_alive(pid):
                    remaining.discard(pid)
            if remaining:
                time.sleep(0.25)
        sigkill = False
        for pid in remaining:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except Exception:
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
            sigkill = True
        try:
            _pid_file(port).unlink()
        except Exception:
            pass
        return pids, sigkill

    @app.post("/api/instances/stop")
    def stop_instance(req: dict):
        """Stop ONE running router instance by port.

        Sends SIGTERM (the router's graceful shutdown stops its active model),
        waits up to the grace for it to exit, then SIGKILLs any straggler.
        Scoped to the port: it only signals the instance whose pidfile or
        command line carries this port, so other instances are untouched.
        (A sync ``def`` so the blocking wait runs in a worker thread, not on
        the event loop.)"""
        port = req.get("port") if isinstance(req, dict) else None
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            return JSONResponse({"error": "port (int) required"}, 400)
        try:
            pids, sigkill = _terminate_port(port)
        except PermissionError:
            return JSONResponse({"error": f"cannot signal the instance on port {port} (permission)"}, 403)
        if not pids:
            return JSONResponse({"error": f"no running instance found on port {port}"}, 404)
        return JSONResponse({"ok": True, "stopped": pids, "sigkill": sigkill})

    @app.post("/api/instances/restart")
    async def api_restart_instance(request: Request):
        """Restart ONE router instance: terminate it (the same scoped SIGTERM
        path as /api/instances/stop), wait for the port to free, then start it
        again from its own config with the same spawn the Run buttons use.
        Restarting a discovered-but-dead instance simply starts it."""
        body = await request.json()
        try:
            port = int(body.get("port") or 0)
        except (TypeError, ValueError):
            port = 0
        if not port:
            return JSONResponse({"error": "port (int) required"}, 400)

        def _do():
            data = _gather_instances()
            default = data.get("default") or {}
            default_path = default.get("path") or os.fspath(resolve_config())
            if port == default.get("port"):
                path = default_path
            else:
                # an extra instance's own config (the Run Instance tab writes
                # it with a deterministic name); else fall back to the default
                cand = os.path.join(_state_dir(), "instances", f"instance-{port}.yaml")
                path = cand if os.path.exists(cand) else default_path
            was_running = any(i.get("port") == port for i in data.get("instances", []))
            stopped, sigkill = [], False
            if was_running:
                try:
                    stopped, sigkill = _terminate_port(port)
                except PermissionError:
                    return {"ok": False, "error": f"cannot signal the instance on port {port} (permission)"}
                if not stopped:
                    return {"ok": False, "error": f"cannot stop the instance on port {port}"}
                deadline = time.time() + 10.0
                while _port_in_use(port) and time.time() < deadline:
                    time.sleep(0.25)
                if _port_in_use(port):
                    return {"ok": False, "error": f"port {port} is still in use after the stop"}
            try:
                launch_pid = _spawn_router(path, port, preload=None)
            except Exception as e:
                return {"ok": False, "error": str(e)}
            return {"ok": True, "restarted": was_running, "port": port,
                    "path": path, "launch_pid": launch_pid,
                    "stopped": stopped, "sigkill": sigkill}

        return JSONResponse(await asyncio.to_thread(_do))

    @app.post("/api/instances/stop-model")
    def stop_model(req: dict):
        """Force-stop ONE model on a running router instance.

        Proxies to the instance's ``POST /admin/models/{name}/stop``: the
        router SIGTERMs the model process it started (SIGKILL after the grace
        period) and clears the active pointer. A model the router did not
        start (an adopted external) is never killed by the router — the proxy
        call is a no-op there by design. The model name is percent-encoded
        because real names carry ``repo:tag`` slashes. (A sync ``def`` so the
        blocking call runs in a worker thread, not on the event loop.)"""
        if not isinstance(req, dict):
            return JSONResponse({"error": "json body required"}, 400)
        port = req.get("port")
        model = req.get("model")
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            return JSONResponse({"error": "port (int) required"}, 400)
        if not isinstance(model, str) or not model:
            return JSONResponse({"error": "model (str) required"}, 400)
        inst = next((i for i in _running_instances() if i["port"] == port), None)
        if inst is None:
            return JSONResponse({"error": f"no running instance found on port {port}"}, 404)
        url = f"http://{inst['host']}:{port}/admin/models/{quote(model, safe='')}/stop"
        try:
            r = httpx.post(url, timeout=120.0)
        except Exception as e:
            return JSONResponse({"error": f"instance on :{port} unreachable: {e}",
                                 "port": port, "model": model}, 502)
        try:
            body = r.json()
        except Exception:
            body = {}
        if r.status_code == 200:
            return JSONResponse({"ok": True, "port": port, "model": model})
        return JSONResponse({"error": body.get("error") or f"router returned {r.status_code}",
                             "port": port, "model": model}, r.status_code)

    @app.get("/api/adapters")
    def api_adapters(port: int):
        """Adapter status for a running router instance (proxies its
        ``/admin/adapters``). Sync ``def`` so the blocking call runs in a worker
        thread. The Adapters tab targets a running instance — like the model
        controls — so with no instance on the port there is nothing to report.
        """
        inst = next((i for i in _running_instances() if i["port"] == port), None)
        if inst is None:
            return JSONResponse({"error": f"no running instance found on port {port}",
                                 "port": port}, 404)
        url = f"http://{inst['host']}:{port}/admin/adapters"
        try:
            r = httpx.get(url, timeout=30.0)
        except Exception as e:
            return JSONResponse({"error": f"instance on :{port} unreachable: {e}",
                                 "port": port}, 502)
        try:
            body = r.json()
        except Exception:
            body = {}
        if r.status_code == 200:
            return JSONResponse({"ok": True, "port": port,
                                 "adapters": body.get("adapters", [])})
        return JSONResponse({"error": body.get("error") or f"router returned {r.status_code}",
                             "port": port}, r.status_code)

    @app.post("/api/adapters/toggle")
    def api_adapters_toggle(req: dict):
        """Flip an adapter's ``enabled`` flag and/or set its bind address
        (persisted to the config) AND start/stop it on the running router.

        Mirrors the model stop-model proxy: write ``adapters.<name>`` with
        set_adapter_options (atomic, validated, ``.bak`` kept) into the
        SELECTED instance's own config (its ``serve`` command line carries
        ``--config``; the dashboard's own config is only a fallback), then
        proxy ``POST /admin/adapters/<name>/start|stop`` to the instance. The
        optional ``host``/``target_port`` are the ADAPTER's bind address (the
        ``port`` field is the router INSTANCE to manage); they are passed to
        the start route so an owned adapter is restarted onto the new address.
        With no running instance the config is still updated, so the adapter is
        picked up on the next router boot. (A sync ``def`` so the blocking
        calls run in a worker thread.)
        """
        if not isinstance(req, dict):
            return JSONResponse({"error": "json body required"}, 400)
        port = req.get("port")
        name = req.get("name")
        enabled = req.get("enabled")
        host = req.get("host")
        target_port = req.get("target_port")
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            return JSONResponse({"error": "port (int) required"}, 400)
        if not isinstance(name, str) or not name:
            return JSONResponse({"error": "name (str) required"}, 400)
        if not isinstance(enabled, bool):
            return JSONResponse({"error": "enabled (bool) required"}, 400)
        if host is not None and (not isinstance(host, str) or not host.strip()):
            return JSONResponse({"error": "host must be a non-empty string"}, 400)
        if target_port is not None and (
                not isinstance(target_port, int) or isinstance(target_port, bool)
                or target_port <= 0):
            return JSONResponse({"error": "target_port must be a positive integer"}, 400)
        listen = host.strip() if isinstance(host, str) else None
        # Persist to the SELECTED instance's own config (its `serve` command
        # line carries --config); fall back to the dashboard's config when the
        # instance is not running or was launched without one.
        inst = next((i for i in _running_instances() if i["port"] == port), None)
        cfg_path = os.fspath(inst["config"]) if inst and inst.get("config") \
            else os.fspath(resolve_config())
        wres = set_adapter_options(cfg_path, name, enabled=enabled,
                                   listen=listen, port=target_port)
        if not wres.get("ok"):
            return JSONResponse({"error": wres.get("error"),
                                 "port": port, "name": name}, 500)
        if inst is None:
            return JSONResponse({"ok": True, "port": port, "name": name,
                                 "enabled": enabled,
                                 "note": f"config updated; no running instance on :{port}"})
        action = "start" if enabled else "stop"
        url = f"http://{inst['host']}:{port}/admin/adapters/{quote(name, safe='')}/{action}"
        # pass the bind address to the start route so an owned adapter is
        # restarted onto it (only meaningful when starting)
        payload = None
        if action == "start" and (listen is not None or target_port is not None):
            payload = {}
            if listen is not None:
                payload["host"] = listen
            if target_port is not None:
                payload["port"] = target_port
        try:
            r = httpx.post(url, json=payload, timeout=120.0)
        except Exception as e:
            return JSONResponse({"error": f"instance on :{port} unreachable: {e}",
                                 "port": port, "name": name}, 502)
        try:
            body = r.json()
        except Exception:
            body = {}
        if r.status_code == 200:
            return JSONResponse({"ok": True, "port": port, "name": name,
                                 "enabled": enabled,
                                 "adapters": body.get("adapters", [])})
        return JSONResponse({"error": body.get("error") or f"router returned {r.status_code}",
                             "port": port, "name": name}, r.status_code)

    @app.get("/api/adapters/mapping")
    def api_adapters_mapping(port: int, name: str):
        """The model-mapping in effect for an adapter on a running instance
        (proxies the instance's ``/admin/adapters/{name}/mapping``)."""
        inst = next((i for i in _running_instances() if i["port"] == port), None)
        if inst is None:
            return JSONResponse({"error": f"no running instance found on port {port}",
                                 "port": port}, status_code=404)
        url = (f"http://{inst['host']}:{port}"
               f"/admin/adapters/{quote(name, safe='')}/mapping")
        try:
            r = httpx.get(url, timeout=30.0)
        except Exception as e:
            return JSONResponse({"error": f"instance on :{port} unreachable: {e}",
                                 "port": port, "name": name}, status_code=502)
        try:
            body = r.json()
        except Exception:
            body = {}
        if r.status_code == 200:
            return JSONResponse(body)
        return JSONResponse({"error": body.get("error") or f"router returned {r.status_code}",
                             "port": port, "name": name}, r.status_code)

    @app.post("/api/adapters/mapping")
    def api_adapters_mapping_set(req: dict):
        """Set an adapter's model-mapping on a running instance (proxies the
        instance's ``/admin/adapters/{name}/mapping``; the instance persists to
        config.yaml, live-reloads, and restarts the adapter onto the mapping)."""
        if not isinstance(req, dict):
            return JSONResponse({"error": "json body required"}, status_code=400)
        port = req.get("port")
        name = req.get("name")
        models = req.get("models")
        default_model = req.get("default_model")
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            return JSONResponse({"error": "port (int) required"}, status_code=400)
        if not isinstance(name, str) or not name:
            return JSONResponse({"error": "name (str) required"}, status_code=400)
        if models is not None and not isinstance(models, dict):
            return JSONResponse({"error": "models must be a mapping"}, status_code=400)
        inst = next((i for i in _running_instances() if i["port"] == port), None)
        if inst is None:
            return JSONResponse({"error": f"no running instance found on port {port}",
                                 "port": port}, status_code=404)
        url = (f"http://{inst['host']}:{port}"
               f"/admin/adapters/{quote(name, safe='')}/mapping")
        payload = {"models": models, "default_model": default_model}
        try:
            r = httpx.post(url, json=payload, timeout=120.0)
        except Exception as e:
            return JSONResponse({"error": f"instance on :{port} unreachable: {e}",
                                 "port": port, "name": name}, status_code=502)
        try:
            body = r.json()
        except Exception:
            body = {}
        if r.status_code == 200:
            return JSONResponse({"ok": True, "port": port, "name": name,
                                 "adapters": body.get("adapters", [])})
        return JSONResponse({"error": body.get("error") or f"router returned {r.status_code}",
                             "port": port, "name": name}, r.status_code)

    # -------------------------------------------------------------- downloads
    # Model downloads (the Download tab + `llm-router download`): run a
    # download command and stop it at the server step. The manager lives in
    # the dashboard process so several downloads can run at once and their
    # logs are viewable here; the CLI uses the same class standalone.
    def _downloads_mgr():
        mgr = getattr(app.state, "downloads", None)
        if mgr is None:
            cfg = _default_cfg()
            log_dir = (getattr(cfg, "log_dir", None) if cfg else None) or \
                os.path.join(_state_dir(), "downloads")
            mgr = DownloadManager(log_dir)
            app.state.downloads = mgr
        return mgr

    @app.get("/api/downloads")
    def api_downloads():
        return JSONResponse({"ok": True, "downloads": _downloads_mgr().list()})

    @app.get("/api/downloads/engines")
    def api_download_engines():
        """Supported download engines + whether each binary is installed."""
        from .download import installed_engines
        return JSONResponse({"ok": True, "engines": installed_engines()})

    @app.get("/api/downloads/preview")
    def api_download_preview(engine: str = "", model: str = "", host: str = "127.0.0.1",
                             port: str = ""):
        """Build (and safety-check) a constructor command without starting it.

        Used by the Download tab's live preview. Host is always the loopback
        and, when no port is given, the backend picks a free one — the user
        never types them. Returns the built command plus any validation
        error (unsupported engine, binary missing, port already in use) so
        the UI can warn before Start.
        """
        from .download import build_download_command, suggest_download_port, validate_download_command
        try:
            p = int(port) if str(port).strip() else suggest_download_port()
        except ValueError:
            return JSONResponse({"ok": False, "command": None, "error": f"invalid port {port!r}"})
        try:
            command = build_download_command(engine, model, host=host, port=p)
        except ValueError as e:
            return JSONResponse({"ok": False, "command": None, "error": str(e)})
        v = validate_download_command(command)
        return JSONResponse({"ok": v["ok"], "command": command,
                             "engine": v["engine"], "port": v["port"], "error": v["error"]})

    @app.post("/api/downloads")
    def api_downloads_start(req: dict):
        """Start a download.

        Either an explicit command — ``{"command": "...", "name": optional}``
        — or a constructor selection — ``{"engine", "model", "host",
        "port", "name"}`` — which is built into a command first. Both go
        through the engine/port safety check; a refusal is a 409.
        """
        from .download import build_download_command, suggest_download_port, validate_download_command
        if not isinstance(req, dict):
            return JSONResponse({"error": "json body required"}, status_code=400)
        command = req.get("command")
        if isinstance(command, str) and command.strip():
            pass  # explicit command below
        elif req.get("engine") or req.get("model"):
            try:
                # Host/port are backend-chosen (loopback + first free port)
                # unless the caller explicitly overrides them.
                command = build_download_command(
                    req.get("engine") or "", req.get("model") or "",
                    host=req.get("host") or "127.0.0.1",
                    port=req.get("port") or suggest_download_port())
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        else:
            return JSONResponse({"error": "command or engine+model required"},
                                status_code=400)
        v = validate_download_command(command)
        if not v["ok"]:
            return JSONResponse({"error": v["error"]}, status_code=409)
        try:
            rec = _downloads_mgr().start(command, name=req.get("name"))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=409)
        return JSONResponse({"ok": True, "download": rec})

    @app.post("/api/downloads/{dl_id}/stop")
    def api_downloads_stop(dl_id: str):
        mgr = _downloads_mgr()
        if mgr.get(dl_id) is None:
            return JSONResponse({"error": f"unknown download {dl_id}"}, status_code=404)
        if not mgr.stop(dl_id):
            return JSONResponse({"error": f"download {dl_id} is not running"},
                                status_code=409)
        return JSONResponse({"ok": True, "download": mgr.get(dl_id)})

    @app.post("/api/downloads/clear")
    def api_downloads_clear():
        """Drop the whole download history (live downloads are stopped first)."""
        removed = _downloads_mgr().clear()
        return JSONResponse({"ok": True, "removed": removed})

    @app.post("/api/downloads/{dl_id}/delete")
    def api_downloads_delete(dl_id: str):
        """Drop one record from the history (a live download is stopped first)."""
        if not _downloads_mgr().remove(dl_id):
            return JSONResponse({"error": f"unknown download {dl_id}"}, status_code=404)
        return JSONResponse({"ok": True, "id": dl_id})

    # ---------------- installed models (HF cache) ----------------
    @app.get("/api/models")
    def api_models():
        """Every model downloaded into the local Hugging Face cache hub.

        The dashboard's Models page lists these (``models--<org>--<repo>``
        directories under ``$HF_HOME/hub`` or ``~/.cache/huggingface/hub``)
        so a model can be fully uninstalled from the device.
        """
        return JSONResponse({"ok": True, "cache_dir": _hub_dir(),
                             "models": list_installed_models()})

    @app.post("/api/models/delete")
    def api_models_delete(req: dict):
        """Delete one installed model's cache directory (IRREVERSIBLE).

        ``{"repo_id": "org/repo"}``. Only a ``models--<org>--<repo>`` child
        of the hub is ever removed; anything else is rejected, and a
        missing model is a 404. The config entry (if any) is left alone —
        starting a model whose files were deleted re-downloads it.
        """
        if not isinstance(req, dict) or not isinstance(req.get("repo_id"), str):
            return JSONResponse({"error": "json body with repo_id required"},
                                status_code=400)
        target = _model_cache_path(req["repo_id"])
        if target is None:
            return JSONResponse({"error": f"invalid repo_id {req['repo_id']!r}"},
                                status_code=400)
        try:
            return JSONResponse(delete_installed_model(req["repo_id"]))
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except FileNotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=404)

    @app.get("/api/downloads/{dl_id}/log")
    def api_downloads_log(dl_id: str, nbytes: int = 16384):
        mgr = _downloads_mgr()
        if mgr.get(dl_id) is None:
            return JSONResponse({"error": f"unknown download {dl_id}"}, status_code=404)
        text, size = mgr.log_tail(dl_id, max(1024, min(nbytes, 1 << 20)))
        return JSONResponse({"ok": True, "id": dl_id, "text": text, "size": size})

    @app.get("/api/logs")
    async def api_logs():
        def _list():
            data = _gather_instances()
            logs = []
            for inst in data["instances"]:
                logs.append({
                    "id": _log_id(inst["router_log"]), "kind": "router",
                    "port": inst["port"], "label": f"router :{inst['port']}",
                    "path": inst["router_log"],
                    "exists": os.path.exists(inst["router_log"]),
                })
                for m in inst["models"]:
                    if m.get("running") and m.get("log_path"):
                        logs.append({
                            "id": _log_id(m["log_path"]), "kind": "llm",
                            "port": inst["port"], "model": m["name"],
                            "label": f"llm {m['name']}  (instance :{inst['port']})",
                            "path": m["log_path"],
                            "exists": os.path.exists(m["log_path"]),
                        })
            return {"logs": logs}
        return await asyncio.to_thread(_list)

    @app.get("/api/logs/stream")
    async def api_log_stream(request: Request):
        q = request.query_params
        log_id = q.get("id")
        try:
            lines = int(q.get("lines", "200"))
        except ValueError:
            lines = 200
        follow = q.get("follow", "1") != "0"
        lines = max(1, min(lines, 5000))
        data = await asyncio.to_thread(_gather_instances)
        path = _idmap(data).get(log_id)
        if not path or not os.path.exists(path):
            return JSONResponse({"error": "log not found or no longer running"}, status_code=404)

        async def gen():
            try:
                with open(path, "rb") as f:
                    f.seek(0, 2)
                    size = f.tell()
                    back = min(size, 64 * 1024)
                    f.seek(size - back)
                    tail = f.read().decode("utf-8", "replace")
                    for ln in tail.splitlines()[-lines:]:
                        yield ln + "\n"
                    last_pos = size
            except Exception as e:
                yield f"[error reading log] {e}\n"
                return
            if not follow:
                return
            while True:
                if not os.path.exists(path):
                    await asyncio.sleep(0.5)
                    continue
                try:
                    size = os.path.getsize(path)
                    if size < last_pos:
                        last_pos = 0
                    if size > last_pos:
                        with open(path, "rb") as f:
                            f.seek(last_pos)
                            new = f.read(size - last_pos)
                        last_pos = size
                        for ln in new.decode("utf-8", "replace").splitlines():
                            yield ln + "\n"
                except Exception:
                    pass
                await asyncio.sleep(0.4)

        return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")

    return app


# Module-level app instance so `uvicorn llm_router.dashboard:dashboard_app` can
# serve the detached (`-d`) dashboard, and `cmd_dashboard` can run it in the
# foreground. Building the app is pure object construction (no I/O at import).
dashboard_app = build_dashboard_app()
