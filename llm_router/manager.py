"""Process lifecycle management for local LLM backends.

The manager owns the processes it launches. At any point in time the router
keeps a single "active" model: switching to a model (re)starts it if needed and
stops every other *managed* model, so only one large model occupies RAM at once.

A model that is already listening on its port when the router starts (e.g. you
boots the router while an LLM is already up) is *adopted* as external: it is
routed to, but never killed by the router (it was not started by the router).
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import shlex
import signal
import time
from typing import Optional

import httpx

from .config import ModelSpec, RouterConfig, load_config, safe_filename

logger = logging.getLogger("llm_router.manager")


class ModelNotReady(Exception):
    """Raised when a model fails to become healthy within its startup timeout."""


class ModelManager:
    _IDLE_POLL_S = 2.0  # how often the idle auto-stop watchdog checks for idle models

    def __init__(self, cfg: RouterConfig):
        self.cfg = cfg
        self.specs: dict[str, ModelSpec] = {m.name: m for m in cfg.models}
        self.proc: dict[str, asyncio.subprocess.Process] = {}
        self.owned: set[str] = set()      # started (and killable) by the router
        self.external: set[str] = set()   # pre-existing, adopted, not killable
        # Transient lifecycle state per model: "starting" (spawned, not ready
        # yet) / "stopping" (teardown in progress). Reported via status() so
        # the dashboard can show yellow tags; absent (= not transitioning)
        # most of the time. Plain dict: single-key set/del are atomic under
        # the GIL, and a lost race here is cosmetic only.
        self.state: dict[str, str] = {}
        self.log_fds: dict[str, object] = {}
        self.active: Optional[str] = None
        self.lock = asyncio.Lock()
        # Serializes ensure_active() + upstream send initiation in the proxy
        # path. Several configured models share one backend port (e.g. splash
        # :8080): without this, two concurrent requests for different models
        # race — one activates, the other switches, then the first forwards
        # its upstream_model to a backend now serving the second model and
        # gets model_not_found. The gate is released as soon as the upstream
        # *headers* arrive (inside _forward); streaming the body stays
        # ungated so generations never block activations.
        self.forward_gate = asyncio.Lock()
        self._inflight: dict[str, int] = {}   # in-flight proxied requests per model
        self._last_answered: dict[str, float] = {}  # monotonic ts: last answered prompt (or ready)
        self._idle_task: Optional[asyncio.Task] = None
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(600.0, connect=10.0, read=600.0, write=60.0, pool=30.0)
        )

    # ------------------------------------------------------------- health
    async def _probe(self, spec: ModelSpec) -> bool:
        """Best-effort readiness probe against the backend's own endpoint."""
        paths = []
        if spec.health_path:
            paths.append(spec.health_path)
        paths.append(self.cfg.health_path)
        paths.append("/v1/models")
        seen = set()
        for path in paths:
            if path in seen:
                continue
            seen.add(path)
            url = spec.base_url + path
            try:
                r = await self.http.get(url, timeout=5.0)
                # 2xx-4xx means the server is up and answering; 5xx or no answer = not ready
                if r.status_code < 500:
                    return True
            except Exception:
                continue
        return False

    async def is_up(self, name: str) -> bool:
        spec = self.specs[name]
        if name in self.proc and self.proc[name].returncode is not None:
            return False
        return await self._probe(spec)

    # ------------------------------------------------- external model identity
    async def _identify_external(self, spec: ModelSpec) -> Optional[str]:
        """Best-effort: which *configured* model does the backend at ``spec``'s
        host:port actually serve?

        A port probe alone can't tell which model an already-listening backend is
        loading — several configured models may share one host:port (e.g. two GGUF
        variants pointed at the same server port). The backend advertises its
        loaded model via the OpenAI-compatible ``GET /v1/models`` endpoint, so we
        match the returned id(s) against the configured models to attribute the
        external/running state to the model that is really loaded there.

        Returns the matched configured model name, or ``None`` if the backend can't
        be reached or its model matches no configured model (the caller then falls
        back to assuming the port serves ``spec.name``).
        """
        for url in (f"{spec.base_url}/v1/models", f"{spec.base_url}/models"):
            try:
                r = await self.http.get(url, timeout=5.0)
            except Exception:
                continue
            if r.status_code != 200:
                continue
            try:
                data = r.json().get("data", [])
            except Exception:
                continue
            ids = [str(m.get("id") or m.get("name")) for m in data]
            ids = [i for i in ids if i]
            if not ids:
                continue
            matched = self._match_loaded_model(ids)
            if matched is not None:
                return matched
        return None

    def _match_loaded_model(self, ids: list[str]) -> Optional[str]:
        """Match backend-reported model id(s) to a configured model name.

        Tries, in order: exact (name / upstream_model), case-insensitive exact,
        then basename equality (a backend may report a full path, e.g.
        ``/models/qwen-q4km.gguf``). Returns the first matching configured model
        name (in config order) or ``None``.
        """
        if not ids:
            return None
        # 1) exact match on the exposed name or the upstream id
        for name, spec in self.specs.items():
            for lid in ids:
                if lid == name or lid == spec.upstream_model:
                    return name
        # 2) case-insensitive exact
        low = {lid.lower(): lid for lid in ids}
        for name, spec in self.specs.items():
            if name.lower() in low or (spec.upstream_model and spec.upstream_model.lower() in low):
                return name
        # 3) basename match (full path vs bare model id)
        for name, spec in self.specs.items():
            for cand in (name, spec.upstream_model):
                if not cand:
                    continue
                for lid in ids:
                    if os.path.basename(lid).lower() == os.path.basename(cand).lower():
                        return name
        return None

    # ------------------------------------------- in-flight request tracking
    def request_started(self, name: str) -> None:
        """A proxied request to ``name`` has begun (upstream stream is open)."""
        self._inflight[name] = self._inflight.get(name, 0) + 1

    def request_finished(self, name: str) -> None:
        """A proxied request to ``name`` ended (stream done, error, or client
        disconnect)."""
        n = self._inflight.get(name, 0)
        if n <= 1:
            self._inflight.pop(name, None)
        else:
            self._inflight[name] = n - 1

    def request_answered(self, name: str) -> None:
        """The response to a prompt for ``name`` was fully delivered to the
        client. This is the event that resets the idle auto-stop clock — the
        clock measures time since the last *answered prompt*, not since the
        model's last log line (a backend may keep logging, or go quiet in the
        log, independently of whether the user's prompt was answered)."""
        self._last_answered[name] = time.monotonic()

    # ---------------------------------------------------------- idle auto-stop
    def start_idle_watchdog(self) -> None:
        """Start the background task that auto-stops idle models (per-model
        ``idle_stop_seconds``). Idempotent."""
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_watchdog())

    async def _idle_watchdog(self) -> None:
        """Stop owned models that have answered no prompt for
        ``idle_stop_seconds`` — the user's definition of inactivity.

        Rules:
        * only models the router itself started (``owned``); adopted external
          backends are never touched (the router must not kill processes it did
          not start);
        * never while a proxied request to that model is in flight — a long
          generation must not be killed mid-request;
        * never while the model is still starting up — the idle clock starts
          when the model became ready, so a long load is "running", not idle;
        * the idle clock is the moment the response to the last prompt was
          fully delivered to the client (``request_answered``), NOT the model's
          log mtime: a backend that keeps logging while serving no prompts
          (heartbeats, keep-alive lines) can no longer cheat the watchdog, and
          a log that goes quiet early or keeps talking late no longer shifts
          the window;
        * stopping is just a plain ``stop()`` — the model starts again lazily on
          the next request (the active pointer is deliberately left in place,
          so the next request restarts *this* model, not the default one).
        """
        while True:
            await asyncio.sleep(self._IDLE_POLL_S)
            now = time.monotonic()
            for name, spec in list(self.specs.items()):
                idle_stop = spec.idle_stop_seconds
                if not idle_stop:
                    continue
                proc = self.proc.get(name)
                if name not in self.owned or proc is None or proc.returncode is not None:
                    continue
                if self._inflight.get(name, 0) > 0:
                    continue
                last = self._last_answered.get(name)
                if last is None:
                    continue
                idle_for = now - last
                if idle_for < idle_stop:
                    continue
                logger.info(
                    "model '%s' idle: no answered prompt for %.0fs "
                    "(idle_stop_seconds=%d) -> auto-stopping to free RAM "
                    "(it starts again on the next request)",
                    name, idle_for, idle_stop,
                )
                try:
                    async with self.lock:
                        p = self.proc.get(name)
                        if (
                            name in self.owned
                            and p is not None
                            and p.returncode is None
                            and self._inflight.get(name, 0) == 0
                        ):
                            await self.stop(name)
                except Exception as e:
                    logger.warning("idle auto-stop of model '%s' failed: %s", name, e)

    # ---------------------------------------------------------- live config reload
    async def reload_from_file(self) -> bool:
        """Live-reload the config from disk (add/remove/edit models while running).

        Re-reads and re-validates ``self.cfg.source``. On success the running
        ``RouterConfig`` object is updated **in place** — the FastAPI closures in
        ``app.py`` captured this very object, so ``/v1/models``, request routing,
        and ``api_key`` auth all pick up the new values immediately — and
        ``self.specs`` is rebuilt from the new model list.

        * **added** models appear in the list and become switchable (they are not
          auto-started);
        * **removed** models are unlisted; any the router had started are stopped
          to free RAM, and the active pointer is cleared if one was removed
          (adopted/external models are never killed, only unlisted);
        * **edited** models get their new settings (context_length,
          reasoning_effort, kind, idle_stop_seconds, …) applied to subsequent
          requests with no restart; when a model's *launch* config (``command``
          or ``env`` — exactly what the router spawns with) changed and the
          router had it running, it is **safely restarted** in place: in-flight
          requests are drained first (bounded grace), only owned models are
          touched, and the old process fully exits before the new one spawns.
          External/adopted backends are never restarted.

        An invalid config (e.g. a ``default_model`` that no longer exists) is
        rejected and the previous config is kept. Returns ``True`` when the new
        config was applied, ``False`` when it was rejected or unavailable.
        """
        path = self.cfg.source
        if not path:
            return False
        try:
            new_cfg = load_config(path)
        except Exception as e:
            logger.warning(
                "config live-reload REJECTED — keeping the current config: %s", e
            )
            return False
        async with self.lock:
            old_specs = self.specs
            # Update the running cfg object in place (the same object the app's
            # request handlers closed over) so every reader sees the new values.
            for f in dataclasses.fields(self.cfg):
                setattr(self.cfg, f.name, getattr(new_cfg, f.name))
            self.specs = {m.name: m for m in self.cfg.models}
            old_names = set(old_specs)
            new_names = set(self.specs)
            added = [m.name for m in self.cfg.models if m.name not in old_names]
            removed = old_names - new_names
            changed = [
                n for n in (new_names & old_names) if old_specs[n] != self.specs[n]
            ]
            # Which edited models must be RESTARTED, not just updated in place?
            # command + env are exactly what _spawn() runs, so a changed command
            # or env only takes effect on a fresh process. Only models the router
            # itself started (owned) and is still running qualify; external or
            # adopted backends are never restarted by the router.
            restart_needed = [
                n for n in changed
                if (old_specs[n].command != self.specs[n].command
                    or old_specs[n].env != self.specs[n].env)
                and n in self.owned
                and self.proc.get(n) is not None
                and self.proc[n].returncode is None
            ]
            # Prune removed models: stop anything the router started (free RAM),
            # clear the active pointer, drop bookkeeping. External/adopted models
            # are never killed by the router, so they are only unlisted.
            for name in sorted(removed):
                if name in self.owned:
                    try:
                        await self.stop(name)
                    except Exception as e:
                        logger.warning(
                            "live-reload: error stopping removed model '%s': %s", name, e
                        )
                if self.active == name:
                    self.active = None
                self.external.discard(name)
                self._last_answered.pop(name, None)
            if added:
                logger.info("live-reload: added model(s): %s", ", ".join(added))
            if removed:
                logger.info("live-reload: removed model(s): %s", ", ".join(sorted(removed)))
            if changed:
                _restart_set = set(restart_needed)
                in_place = sorted(n for n in changed if n not in _restart_set)
                if in_place:
                    logger.info(
                        "live-reload: updated model(s): %s (new settings apply to "
                        "subsequent requests; the running process is untouched)",
                        ", ".join(in_place),
                    )
                if restart_needed:
                    logger.info(
                        "live-reload: launch config changed for %s -> restarting "
                        "to apply the new command", ", ".join(sorted(restart_needed)),
                    )
            if not (added or removed or changed):
                logger.info("live-reload: config reloaded (no model-list changes)")
        # Restart OUTSIDE the reload lock — each restart takes the lock itself
        # (drain -> stop -> start). Sequential: models are never loaded two at a
        # time, and one model's failed restart does not block the others.
        for name in restart_needed:
            try:
                await self._restart_for_config_change(name)
            except Exception as e:
                logger.error(
                    "live-reload: error restarting '%s' after its config change: %s",
                    name, e,
                )
        return True

    # ---------------------------------------------------------- restart after a launch-config change
    @staticmethod
    def _restart_grace_s() -> float:
        """Seconds to let in-flight requests drain before restarting a model whose
        launch config changed (default 60, env-overridable).

        ``LLM_ROUTER_RESTART_GRACE_S`` overrides it (the LLM_ROUTER_* env
        convention); a non-numeric or non-positive value falls back to 60.
        """
        raw = os.environ.get("LLM_ROUTER_RESTART_GRACE_S")
        if raw:
            try:
                val = float(raw)
            except ValueError:
                val = 0.0
            if val > 0:
                return val
        return 60.0

    async def _restart_for_config_change(self, name: str) -> None:
        """Restart an owned, running model after its launch command/env changed.

        The config watcher calls this when a model's ``command`` or ``env``
        (exactly what ``_spawn`` runs) was edited on disk — a new launch command
        only takes effect on a fresh process. Safety rules, the same ones the
        idle watchdog follows:

        * only models the router started (``owned``) are touched — external or
          adopted backends are never restarted;
        * in-flight requests get a grace window (``_restart_grace_s``) to drain
          first, so a generation in progress is not cut off; if the model is
          still busy when the grace expires it is restarted anyway and the
          in-flight response is interrupted (logged);
        * the old process is fully exited (``stop`` confirms it) before the new
          one is spawned — never two copies of the model in memory at once;
        * if the new command fails to start, the failure is logged loudly and the
          model stays down until the command is fixed — a bad edit surfaces
          instead of being silently ignored (same as a failed switch).
        """
        grace = self._restart_grace_s()
        deadline = time.monotonic() + grace
        while self._inflight.get(name, 0) > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.25)
        if self._inflight.get(name, 0) > 0:
            logger.warning(
                "model '%s' is still serving a request after a %.0fs grace "
                "window; restarting it anyway — the in-flight response will be "
                "interrupted", name, grace,
            )
        async with self.lock:
            # Re-check under the lock: the model may have been stopped, switched
            # away from, or removed while we were draining.
            proc = self.proc.get(name)
            if (
                name not in self.specs
                or name not in self.owned
                or proc is None
                or proc.returncode is not None
            ):
                return
            logger.info("restarting model '%s' to apply its new launch config", name)
            await self.stop(name)
            try:
                await self.start(name, wait=True)
                logger.info("model '%s' restarted with its new launch config", name)
            except ModelNotReady as e:
                logger.error(
                    "model '%s' failed to restart with its new launch config: %s "
                    "— it is DOWN until the command is fixed (see its log)",
                    name, e,
                )

    # ---------------------------------------------------------- lifecycle
    async def start(self, name: str, wait: bool = True) -> str:
        """Start (or adopt) a model. Returns when it is healthy if ``wait``.

        Returns the name of the model that ended up running: normally ``name``,
        but if ``name``'s host:port is already serving an *external* backend that
        is loading a **different** configured model, that model is adopted instead
        (``name`` cannot start on a busy port) and is returned.
        """
        spec = self.specs[name]
        alive = name in self.proc and self.proc[name].returncode is None

        if not alive:
            # Already listening externally? Adopt instead of spawning a conflict.
            if await self._probe(spec):
                # The port is up, but a port probe alone cannot say WHICH model is
                # actually loaded there -- several configured models may share one
                # host:port. Ask the backend so the external/running state is
                # attributed to the model that is really loaded, not whichever
                # configured model happens to share the port.
                loaded = await self._identify_external(spec)
                if loaded is not None and loaded != name and loaded in self.specs:
                    if loaded not in self.external:
                        self.external.add(loaded)
                    logger.warning(
                        "model '%s' cannot start: port %s is already serving external "
                        "model '%s' -> adopting '%s' as the running external model and "
                        "leaving '%s' stopped",
                        name, spec.base_url, loaded, loaded, name,
                    )
                    return loaded
                self.external.add(name)
                logger.info(
                    "model '%s' already listening at %s -> adopted as external "
                    "(router will route to it but will not kill it)",
                    name, spec.base_url,
                )
                return name
            # Transient lifecycle state (the dashboard's yellow "starting"
            # tag): from spawn until ready — cleared even when the start
            # fails, so a stale tag never lingers. The adopt paths above
            # returned early: nothing is starting there.
            self.state[name] = "starting"
            try:
                await self._spawn(name)
                if wait:
                    await self._wait_ready(name)
            finally:
                self.state.pop(name, None)
        elif wait:
            # Already running: just (re-)confirm readiness.
            await self._wait_ready(name)
        # The idle auto-stop clock for a freshly (re)started model starts NOW,
        # when it is ready to serve — not at spawn: a model that is still
        # loading is "running" and must never be auto-stopped mid-startup.
        # (An already-running model keeps its clock, which is reset by each
        # answered prompt; adopted external models are never auto-stopped.)
        if not alive:
            self._last_answered[name] = time.monotonic()
        return name

    async def _spawn(self, name: str) -> None:
        spec = self.specs[name]
        argv = shlex.split(spec.command)
        env = {**os.environ, **{k: str(v) for k, v in spec.env.items()}}
        log_path = os.path.join(self.cfg.log_dir, safe_filename(name) + ".log")
        logf = open(log_path, "ab")
        logger.info("starting model '%s': %s", name, spec.command)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                env=env,
                stdout=logf,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
                start_new_session=True,  # own process group so we can kill the whole tree
                cwd=(self.cfg.base_dir or None),  # resolve relative commands next to the config
            )
        except Exception:
            logf.close()  # don't leak the fd on a failed spawn
            raise
        prev_log = self.log_fds.get(name)
        if prev_log is not None and prev_log is not logf:
            try:
                prev_log.close()
            except Exception:
                pass
        self.proc[name] = proc
        self.owned.add(name)
        self.external.discard(name)
        self.log_fds[name] = logf
        logger.info("model '%s' spawned (pid %s)", name, proc.pid)

    async def _wait_ready(self, name: str) -> None:
        spec = self.specs[name]
        timeout = spec.startup_timeout or self.cfg.startup_timeout
        deadline = time.monotonic() + timeout
        log_path = os.path.join(self.cfg.log_dir, safe_filename(name) + ".log")
        while time.monotonic() < deadline:
            if name in self.proc and self.proc[name].returncode is not None:
                raise ModelNotReady(
                    f"model '{name}' exited early (code {self.proc[name].returncode}); "
                    f"see {log_path}"
                )
            if await self._probe(spec):
                logger.debug("model '%s' ready at %s", name, spec.base_url)
                return
            await asyncio.sleep(self.cfg.health_interval)
        raise ModelNotReady(f"model '{name}' not ready within {timeout:.0f}s")

    async def stop(self, name: str) -> bool:
        """Stop a model. Only kills processes the router started itself."""
        if name in self.proc:
            proc = self.proc[name]
            if proc.returncode is None:
                pid = proc.pid
                # Transient lifecycle state (the dashboard's yellow
                # "stopping" tag): set while the process is torn down,
                # cleared as soon as it exited — also on failure (finally).
                self.state[name] = "stopping"
                try:
                    logger.info("stopping model '%s' (pid %s)", name, pid)
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=self.cfg.shutdown_grace)
                    except asyncio.TimeoutError:
                        logger.warning("model '%s' did not exit; sending SIGKILL", name)
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
                        except Exception:
                            pass
                        await proc.wait()
                finally:
                    self.state.pop(name, None)
            self.proc.pop(name, None)
            self.owned.discard(name)
            self._last_answered.pop(name, None)
            fd = self.log_fds.pop(name, None)
            if fd is not None:
                try:
                    fd.close()
                except Exception:
                    pass
            return True
        if name in self.external:
            logger.warning(
                "model '%s' is external (not started by the router); leaving it running",
                name,
            )
        return False

    async def ensure_active(self, name: str) -> str:
        """Make ``name`` the active model.

        Memory-safe switching applies **within the chat kind**: any other
        router-*owned* chat model is stopped FIRST — and completely — before
        the target is started, so two large chat models never occupy RAM at
        the same time. Adopted (external) models are never killed; if one is
        still up it is left running.

        Embedding models are excluded from that mutual stopping: they are
        small, several may be configured, and clients often talk to their
        ports DIRECTLY (bypassing the router), so nothing would ever lazily
        start them. They coexist with chat models and with each other, are
        autostarted on boot (see app.py), and are only stopped explicitly
        (admin stop) or on router shutdown.

        Only a CHAT model becomes "the active model" (the fallback target for
        model-less requests, and what ``/health`` reports); an embedding model
        is brought up on demand without stealing the active pointer.

        Returns the model that ended up serving. Normally ``name``; but if
        ``name``'s port is already occupied by an external backend serving a
        different configured model, that model is returned instead (the
        requested model cannot start on a busy port).
        """
        if name not in self.specs:
            raise KeyError(name)
        spec = self.specs[name]
        async with self.lock:
            if self.cfg.keep_inactive_stopped and spec.kind == "chat":
                # Memory-safe chat switching: stop the other CHAT model(s)
                # completely before bringing this one up, so exactly one large
                # chat model is ever in RAM. Embedding models never participate
                # (see docstring).
                for other in list(self.specs):
                    if other == name:
                        continue
                    if self.specs[other].kind != "chat":
                        continue
                    if other in self.proc and self.proc[other].returncode is None:
                        await self.stop(other)
                    elif other in self.external:
                        logger.info(
                            "external model '%s' still running; not managed by router", other
                        )
            active = await self.start(name, wait=True)
            if spec.kind == "chat":
                self.active = active
                logger.debug("active model is now '%s'", active)
            if active != name:
                logger.warning(
                    "requested model '%s' could not be activated (its port is already "
                    "serving external model '%s'); the active model is now '%s'",
                    name, active, self.active,
                )
            return active

    # ------------------------------------------------------------ reporting
    def status(self) -> dict:
        out = []
        for name, spec in self.specs.items():
            running = (
                (name in self.proc and self.proc[name].returncode is None)
                or (name in self.external)
            )
            out.append(
                {
                    "name": name,
                    "upstream_model": spec.upstream_model,
                    "base_url": spec.base_url,
                    "port": spec.port,
                    "default": name == self.cfg.default_model,
                    "context_length": spec.context_length,
                    "reasoning_effort": spec.reasoning_effort,
                    "kind": spec.kind,
                    "idle_stop_seconds": spec.idle_stop_seconds,
                    "running": running,
                    "managed": name in self.owned,
                    "external": name in self.external,
                    "active": self.active == name,
                    "state": self.state.get(name),
                    "pid": self.proc[name].pid if name in self.proc else None,
                    "log_path": os.path.join(self.cfg.log_dir, safe_filename(name) + ".log"),
                }
            )
        return {"active": self.active, "models": out, "log_dir": self.cfg.log_dir}

    async def shutdown(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            try:
                await self._idle_task
            except (asyncio.CancelledError, Exception):
                pass
            self._idle_task = None
        owned = list(self.owned)
        logger.info(
            "shutting down: stopping %d owned model(s): %s",
            len(owned), ", ".join(owned) if owned else "(none)",
        )
        async with self.lock:
            for name in owned:
                try:
                    await self.stop(name)
                except Exception as e:
                    # One model's stop failing must not prevent the others from
                    # being cleaned up on shutdown.
                    logger.warning(
                        "error while stopping model '%s' on shutdown: %s", name, e
                    )
        try:
            await self.http.aclose()
        except Exception:
            pass
