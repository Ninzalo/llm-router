"""Model downloads: run a download command and stop it at the server step.

`llm-router download "<command>"` (and the dashboard's Download tab) run a
user-supplied command — typically one of:

* ``splash serve --model org/repo:QUANT``   — downloads, then serves
* ``llama serve -hf org/repo:QUANT …``      — downloads, then serves
* ``hf download hf://org/repo/path/``       — downloads and exits

The point is to do only the download work: commands that exit on their own
(``hf download``) run to completion, and commands that go on to start a server
are stopped as soon as the server step begins. The server step is detected two
ways, either suffices:

* a known "server ready" marker in the command's output (splash prints
  ``Ready · <model> · …``, llama.cpp prints ``listening on http://…``), or
* the process group opening a listening TCP socket (generic fallback for any
  other server).

``splash`` is the exception: it binds its socket without activating it and
activates it only AFTER warm-up, so neither trigger above fires until warming
has run. Its serve phase starts with ``Loading · <model>`` — printed once the
model is installed (download done) and before weights or warm-up — so for
splash commands that line is the stop point: download-only work, no warm-up.

The model stays on disk; no server is left holding RAM or a port. The manager
is plain threads (no asyncio) so the FastAPI dashboard routes and the CLI can
share it synchronously. Logs go to ``<log_dir>/download-<id>.log``.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
import uuid

# Markers that mean "the download is done and the server is coming up".
# Encoded to UTF-8 bytes at match time. Keep tight: a false positive kills a
# download that was still working.
SERVER_READY_PATTERNS = (
    "Ready \u00b7 ",                # splash: "Ready · <model> · context 128K · http://…"
    "listening on http",           # llama.cpp: "server_on_li: listening on http://…"
    "Uvicorn running on",          # uvicorn-based servers
    "Application startup complete",  # uvicorn/gunicorn startup banner
)

# splash binds its socket without activating it and activates it only after
# warm-up, so SERVER_READY_PATTERNS and the socket fallback both fire too
# late for it (warm-up would have run). Its serve phase opens with
# "Loading · <model>" — printed once the model is installed (download done)
# and before weights or warm-up — so for splash commands that line is the
# stop point: download-only work, warm-up skipped.
SPLASH_START_PATTERNS = ("Loading \u00b7 ",)

# States a download can end in; anything else is live.
TERMINAL_STATES = ("done", "failed", "downloaded", "stopped")

# Grace between SIGTERM and SIGKILL when stopping a detected server.
STOP_GRACE_SECONDS = 10.0

# How often the socket poller looks for a listening TCP socket.
SOCKET_POLL_SECONDS = 2.0

# Supported download engines: canonical key -> launcher binary on PATH.
# llama.cpp's binary is `llama` (subcommand `serve`); `llama-cli` is an
# alias accepted for detection. `huggingface-cli` is the legacy `hf` alias.
ENGINE_BINARIES = {"splash": "splash", "llama": "llama", "hf": "hf"}
ENGINE_LABELS = {"splash": "splash", "llama": "llama.cpp", "hf": "hf"}
_ENGINE_ALIASES = {
    "splash": "splash",
    "llama": "llama", "llama-cli": "llama",
    "hf": "hf", "huggingface-cli": "hf",
}

_PORT_RE = re.compile(r"--port[= ]([0-9]+)")


def detect_engine(command: str) -> str | None:
    """Canonical engine key for a download command, or None if unsupported.

    Detection is by argv[0] basename only; the subcommand / flags are the
    caller's business. Returns e.g. ``"splash"``, ``"llama"`` or ``"hf"``.
    """
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if not argv:
        return None
    return _ENGINE_ALIASES.get(os.path.basename(argv[0]))


def engine_installed(engine: str) -> bool:
    binary = ENGINE_BINARIES.get(engine)
    return bool(binary) and shutil.which(binary) is not None


def installed_engines() -> list[dict]:
    """Supported engines with whether their binary is on PATH."""
    return [
        {"name": key, "label": ENGINE_LABELS[key], "binary": ENGINE_BINARIES[key],
         "installed": engine_installed(key)}
        for key in ENGINE_BINARIES
    ]


def parse_command_port(command: str) -> int | None:
    """Explicit ``--port N`` / ``--port=N`` in a command, else None."""
    m = _PORT_RE.search(command)
    return int(m.group(1)) if m else None


def port_in_use(port: int) -> bool:
    """True if something already listens on `port` (bind probe on 0.0.0.0).

    A bind attempt fails with EADDRINUSE when any process listens on the
    port (loopback or wildcard); a successful bind proves it free and the
    probe socket is closed immediately.
    """
    if not isinstance(port, int) or not 1 <= port <= 65535:
        return True
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("0.0.0.0", port))
        return False
    except OSError:
        return True


def suggest_download_port(start: int = 18080, span: int = 100) -> int:
    """First free port in ``start..start+span-1`` (for download commands).

    The Download constructor no longer asks the user for a port: the
    backend picks one here so the generated command never collides with a
    running instance. Falls back to ``start`` if the whole range is busy
    (the safety check will then report it instead of starting blind).
    """
    for port in range(start, start + span):
        if not port_in_use(port):
            return port
    return start


def _require_port(port) -> int:
    try:
        port = int(port)
    except (TypeError, ValueError):
        raise ValueError("a valid --port is required for this engine") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"port {port} is out of range (1-65535)")
    return port


def build_download_command(engine: str, model: str, host: str = "127.0.0.1",
                           port: int | None = None) -> str:
    """Build the download command for a constructor selection.

    splash / llama.cpp get explicit ``--host`` / ``--port`` (the download
    is stopped before the server starts, but the values still matter for
    the port check and for what the command would bind). hf has no server
    step: ``hf download`` takes the repo (a ``:QUANT`` suffix selects a
    file for the serve engines only, so it is dropped for hf).
    """
    if engine not in ENGINE_BINARIES:
        supported = ", ".join(ENGINE_LABELS[e] for e in ENGINE_BINARIES)
        raise ValueError(f"unsupported engine {engine!r} — supported engines: {supported}")
    model = (model or "").strip()
    if not model:
        raise ValueError("model name is required")
    host = (host or "127.0.0.1").strip() or "127.0.0.1"
    if engine == "splash":
        return (f"splash serve --model {shlex.quote(model)} "
                f"--host {shlex.quote(host)} --port {_require_port(port)}")
    if engine == "llama":
        return (f"llama serve -hf {shlex.quote(model)} "
                f"--host {shlex.quote(host)} --port {_require_port(port)}")
    repo = model.removeprefix("hf://")
    head, sep, _quant = repo.rpartition(":")
    if sep and "/" not in _quant:  # `:QUANT` suffix, not a path segment
        repo = head
    return f"hf download {shlex.quote(repo)}"


def validate_download_command(command: str) -> dict:
    """Safety check for an explicit download command (API/CLI entry points).

    Returns ``{"ok", "engine", "port", "error"}``. Refuses unsupported
    engines, engines whose binary is not installed, and commands whose
    explicit ``--port`` is already in use. `DownloadManager.start` itself
    stays permissive (generic commands are legitimate there); this gate
    is what the dashboard and CLI run before starting.
    """
    command = (command or "").strip()
    if not command:
        return {"ok": False, "engine": None, "port": None, "error": "empty command"}
    engine = detect_engine(command)
    if engine is None:
        try:
            argv = shlex.split(command)
            got = os.path.basename(argv[0]) if argv else ""
        except ValueError:
            got = ""
        supported = ", ".join(ENGINE_LABELS[e] for e in ENGINE_BINARIES)
        return {"ok": False, "engine": None, "port": None,
                "error": f"unsupported download engine {got!r} — supported engines: {supported}"}
    if not engine_installed(engine):
        return {"ok": False, "engine": engine, "port": parse_command_port(command),
                "error": f"{ENGINE_LABELS[engine]} is not installed "
                         f"(no {ENGINE_BINARIES[engine]!r} binary found on PATH)"}
    port = parse_command_port(command)
    if port is not None and port_in_use(port):
        return {"ok": False, "engine": engine, "port": port,
                "error": f"port {port} is already in use"}
    return {"ok": True, "engine": engine, "port": port, "error": None}


def derive_name(command: str) -> str:
    """A human label for a download command: the model it names, else a prefix."""
    m = re.search(r"--?(?:model|hf)[= ](\S+)", command)
    if m:
        return m.group(1)
    m = re.search(r"hf://(\S+)", command)
    if m:
        return m.group(1).rstrip("/")
    return command.strip()[:60]


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return s[:48] or "dl"


def _is_splash_command(command: str) -> bool:
    """True when the command's argv[0] is the splash launcher."""
    try:
        argv = shlex.split(command)
    except ValueError:
        return False
    return bool(argv) and os.path.basename(argv[0]) == "splash"


def _pid_group_has_listener(pgid: int) -> bool:
    """True if any process in the given process group listens on a TCP port.

    The child is spawned with ``start_new_session=True`` so it leads its own
    process group; descendants that don't re-setsid inherit that group, which
    is what makes this work when a launcher (splash) spawns the actual server
    as a child.
    """
    try:
        ps = subprocess.run(["ps", "-eo", "pid=,pgid="],
                            capture_output=True, text=True, timeout=10)
        pids = [ln.split()[0] for ln in ps.stdout.splitlines()
                if len(ln.split()) == 2 and ln.split()[1] == str(pgid)]
        if not pids:
            pids = [str(pgid)]
        lo = subprocess.run(["lsof", "-a", "-p", ",".join(pids),
                             "-iTCP", "-sTCP:LISTEN"],
                            capture_output=True, text=True, timeout=10)
        return bool(lo.stdout.strip())
    except Exception:
        return False


class DownloadManager:
    """Runs download commands, watches for the server step, stops it there."""

    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._records: dict[str, dict] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._poll_stop = threading.Event()
        self._poller = threading.Thread(target=self._poll_sockets, daemon=True,
                                        name="download-sockets")
        self._poller.start()

    def close(self):
        self._poll_stop.set()

    # ------------------------------------------------------------- queries
    def list(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in sorted(self._records.values(),
                                            key=lambda r: r["started_at"],
                                            reverse=True)]

    def get(self, dl_id: str) -> dict | None:
        with self._lock:
            r = self._records.get(dl_id)
            return dict(r) if r else None

    def log_tail(self, dl_id: str, nbytes: int = 16384) -> tuple[str, int]:
        """Last ``nbytes`` of the download log plus the file size."""
        with self._lock:
            r = self._records.get(dl_id)
        if not r:
            return "", 0
        try:
            size = os.path.getsize(r["log_path"])
            with open(r["log_path"], "rb") as f:
                if size > nbytes:
                    f.seek(size - nbytes)
                data = f.read()
            return data.decode("utf-8", "replace"), size
        except OSError:
            return "", 0

    # ------------------------------------------------------------- control
    def start(self, command: str, name: str | None = None) -> dict:
        command = (command or "").strip()
        if not command:
            raise ValueError("empty command")
        with self._lock:
            for r in self._records.values():
                if r["state"] in ("running", "stopping") and r["command"] == command:
                    raise ValueError(
                        f"a download of the same command is already running ({r['id']})")
            name = (name or "").strip() or derive_name(command)
            dl_id = f"dl-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            rec = {
                "id": dl_id,
                "name": name,
                "command": command,
                "state": "running",
                "exit_code": None,
                "pid": None,
                "started_at": time.time(),
                "ended_at": None,
                "log_path": os.path.join(self.log_dir, dl_id + ".log"),
                "server_detected_at": None,
                "stop_reason": None,
                "log_size": 0,
                # splash stops at its serve-phase start ("Loading ·"), the
                # socket fallback and generic markers stay off for it.
                "splash": _is_splash_command(command),
            }
            self._records[dl_id] = rec
        try:
            proc = subprocess.Popen(
                shlex.split(command),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception as e:
            with self._lock:
                rec["state"] = "failed"
                rec["ended_at"] = time.time()
                rec["exit_code"] = None
                rec["stop_reason"] = f"spawn failed: {e}"
            raise ValueError(f"could not start command: {e}") from e
        with self._lock:
            rec["pid"] = proc.pid
        self._procs[dl_id] = proc
        threading.Thread(target=self._pump, args=(dl_id, proc), daemon=True,
                         name=f"download-{_slug(name)[:24]}").start()
        return dict(rec)

    def stop(self, dl_id: str) -> bool:
        """User-requested stop. Returns False for unknown/finished downloads."""
        with self._lock:
            rec = self._records.get(dl_id)
            if not rec or rec["state"] not in ("running", "stopping"):
                return False
            rec["state"] = "stopping"
            rec["stop_reason"] = rec["stop_reason"] or "user"
            rec["stopping_since"] = time.time()
        self._term_group(dl_id)
        return True

    def remove(self, dl_id: str) -> bool:
        """Drop a record from the history; a live download is stopped first.

        The log file stays on disk — removing a record only hides it from the
        list, it never deletes the command's output.
        """
        with self._lock:
            rec = self._records.pop(dl_id, None)
            if rec is None:
                return False
            proc = self._procs.pop(dl_id, None)
            live = rec["state"] in ("running", "stopping")
            if live:
                rec["state"] = "stopping"
                rec["stop_reason"] = rec["stop_reason"] or "user"
        if live and proc is not None:
            self._term_proc(proc)
        return True

    def clear(self) -> int:
        """Drop every record (live downloads are stopped first). Returns count."""
        with self._lock:
            total = len(self._records)
            live: list[str] = []
            for i in list(self._records):
                rec = self._records.pop(i)
                if rec["state"] in ("running", "stopping"):
                    rec["state"] = "stopping"
                    rec["stop_reason"] = rec["stop_reason"] or "user"
                    live.append(i)
        # Only signal live ones: a finished download's pid may have been
        # recycled as another process's group leader by now.
        for i in live:
            self._term_group(i)
        return total

    # ------------------------------------------------------------- internals
    def _term_group(self, dl_id: str, sig=signal.SIGTERM):
        proc = self._procs.get(dl_id)
        if proc is not None:
            self._term_proc(proc, sig)

    def _term_proc(self, proc: subprocess.Popen, sig=signal.SIGTERM):
        # Signal the whole group unconditionally: the leader may already be
        # dead (a zombie awaiting reap) while descendants spawned after the
        # first signal still hold the pipe and run. Gating on proc.poll()
        # would then swallow the overdue SIGKILL too. killpg on a vanished
        # group raises ProcessLookupError, swallowed below.
        try:
            os.killpg(proc.pid, sig)
        except Exception:
            pass

    def _begin_stop(self, dl_id: str, reason: str):
        """Server step detected: stop the process, remember why."""
        with self._lock:
            rec = self._records.get(dl_id)
            if not rec or rec["state"] != "running":
                return
            rec["state"] = "stopping"
            rec["server_detected_at"] = time.time()
            rec["stop_reason"] = reason
            rec["stopping_since"] = time.time()
        self._term_group(dl_id)

    def _pump(self, dl_id: str, proc: subprocess.Popen):
        """Copy the command's output to the log file; watch for markers."""
        # The record may already have been removed (delete/clear raced the
        # pump thread starting): drain + reap the process so it is never
        # left unsupervised, just without a record to update.
        rec = self._records.get(dl_id)
        if rec is None:
            try:
                while os.read(proc.stdout.fileno(), 4096):
                    pass
            except Exception:
                pass
            try:
                proc.stdout.close()
            except Exception:
                pass
            proc.wait()
            with self._lock:
                self._procs.pop(dl_id, None)
            return
        tail = b""
        try:
            with open(rec["log_path"], "wb") as fh:
                while True:
                    # os.read on the pipe fd: returns as soon as ANY data is
                    # available. BufferedReader.read(n) would block until n
                    # bytes or EOF, stalling short-output commands forever.
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    fh.write(chunk)
                    fh.flush()
                    with self._lock:
                        rec["log_size"] = os.fstat(fh.fileno()).st_size
                    tail = (tail + chunk)[-256:]
                    with self._lock:
                        live = rec["state"] == "running"
                    pats = SPLASH_START_PATTERNS if rec.get("splash") else SERVER_READY_PATTERNS
                    if live and self._marker_hit(tail, pats):
                        reason = ("serve-phase start (splash)" if rec.get("splash")
                                  else "server-ready marker")
                        self._begin_stop(dl_id, reason)
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
        rc = proc.wait()
        with self._lock:
            self._procs.pop(dl_id, None)
            if dl_id not in self._records:
                return
            rec = self._records[dl_id]
            rec["exit_code"] = rc
            rec["ended_at"] = time.time()
            if rec["state"] == "stopping":
                rec["state"] = "stopped" if rec["stop_reason"] == "user" else "downloaded"
            else:
                rec["state"] = "done" if rc == 0 else "failed"

    @staticmethod
    def _marker_hit(tail: bytes, patterns=SERVER_READY_PATTERNS) -> bool:
        for pat in patterns:
            if pat.encode("utf-8") in tail:
                return True
        return False

    def _poll_sockets(self):
        """Generic fallback: kill the process once it opens a listening socket."""
        while not self._poll_stop.wait(SOCKET_POLL_SECONDS):
            now = time.time()
            with self._lock:
                running = [(i, r["pid"]) for i, r in self._records.items()
                           if r["state"] == "running" and r["pid"] and not r.get("splash")]
                overdue = [(i, r["pid"]) for i, r in self._records.items()
                           if r["state"] == "stopping" and r["pid"]
                           and now - r.get("stopping_since", now) > STOP_GRACE_SECONDS]
            for dl_id, pid in running:
                if _pid_group_has_listener(pid):
                    self._begin_stop(dl_id, "listening socket")
            for dl_id, pid in overdue:
                self._term_group(dl_id, signal.SIGKILL)