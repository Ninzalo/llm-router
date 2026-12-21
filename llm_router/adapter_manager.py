"""Process lifecycle management for adapter servers (e.g. the Codex adapter).

Adapters are small stdlib-only HTTP servers the router runs as subprocesses,
translating a client API into the router's OpenAI-compatible /v1. They are
managed with the same ownership semantics as models:

* the router owns the processes it spawns (``owned``) and may stop them;
* an adapter already listening on its port when the router starts (e.g. a
  launchd-managed codex adapter) is *adopted* as external — reported, but
  never killed (the router never stops a process it did not start);
* ``enabled`` in config gates autostart on router boot; the dashboard toggle
  and ``llm-router adapter run|stop`` flip it and act immediately.

Unlike models there is no "active" pointer, no idle auto-stop, and no
exactly-one-in-RAM constraint: adapters are cheap forwarders that coexist.

ADAPTERS ARE "AVAILABLE" VIA A BUILT-IN REGISTRY. ``BUILTIN_ADAPTERS`` names
the adapters bundled with the router (module ``llm_router.adapters.<name>`` +
default settings). The dashboard and CLI list every built-in as *available*;
the config's optional ``adapters:`` section overrides each one's settings and
sets ``enabled``. A config entry for a non-builtin name is also honoured, so
advanced users can wire in a custom adapter module.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shlex
import signal
import sys
import time

import httpx

from .config import ADAPTER_PORT_OFFSET, AdapterSpec, RouterConfig, load_config

logger = logging.getLogger("llm_router.adapter_manager")


class AdapterNotReady(Exception):
    """Raised when an adapter fails to become healthy within its startup window."""


# Seconds to wait for an adapter's /health to answer after spawn.
_ADAPTER_STARTUP_TIMEOUT = 30.0

# This module lives in the llm_router package dir; adapters live in its
# `adapters/` subpackage (module <name>.py + default config <name>_config.json).
_ADAPTERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapters")

# Adapters bundled with the router. Each key is the module name spawned as
# `python -m llm_router.adapters.<name>`; the value carries the default listen
# address used when the config's `adapters:` section does not override it.
# The default BIND PORT is not listed here: it is derived per router instance
# (router.port + ADAPTER_PORT_OFFSET) so two instances on one host never fight
# over the same adapter port. These are the "available adapters" the dashboard
# and CLI list.
BUILTIN_ADAPTERS: dict[str, dict] = {
    "codex": {"listen": "0.0.0.0"},
}


def _module_path(name: str) -> str:
    return os.path.join(_ADAPTERS_DIR, f"{name}.py")


def _module_exists(name: str) -> bool:
    return os.path.exists(_module_path(name))


def _bundled_config_path(name: str) -> str:
    """Default adapter config shipped inside the package (``adapters/<name>_config.json``)."""
    return os.path.join(_ADAPTERS_DIR, f"{name}_config.json")


def _default_spec(name: str, router_port: int = 8787) -> AdapterSpec:
    """Default spec for a built-in adapter (enabled off; per-instance port).

    The default bind port is derived from the router's own port (see
    ``ADAPTER_PORT_OFFSET``) so that multiple router instances on one host each
    get their own adapter port instead of colliding on one built-in default.
    """
    b = BUILTIN_ADAPTERS.get(name, {})
    return AdapterSpec(
        name=name,
        enabled=False,
        port=router_port + ADAPTER_PORT_OFFSET,
        listen=str(b.get("listen", "0.0.0.0")),
        config=None,
    )


def _mapping_fp(spec: AdapterSpec):
    """Stable fingerprint of a spec's model-mapping overrides, for launch-sig
    comparison. ``None`` when the spec carries no ``models``/``default_model``
    overrides. Equal mappings fingerprint equal, so the config watcher's
    reconcile restarts an owned adapter when its mapping changes on disk."""
    if spec.models is None and spec.default_model is None:
        return None
    blob = json.dumps({"models": spec.models, "default_model": spec.default_model},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class AdapterManager:
    def __init__(self, cfg: RouterConfig):
        self.cfg = cfg
        self.proc: dict[str, asyncio.subprocess.Process] = {}
        self.owned: set[str] = set()      # started (and killable) by the router
        self.external: set[str] = set()   # pre-existing / adopted, not killable
        self.state: dict[str, str] = {}   # transient "starting" / "stopping"
        self.log_fds: dict[str, object] = {}
        self._launch_sig: dict[str, tuple] = {}  # (port, listen, config) spawned with
        self.lock = asyncio.Lock()
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))

    # ---------------------------------------------------------- registry
    def available_specs(self) -> dict[str, AdapterSpec]:
        """Every adapter the router can run: built-ins + config overrides.

        Built-in adapters whose module is present are always listed (default
        spec when the config has no entry). A config ``adapters:`` entry
        overrides the built-in's defaults, and a config entry for a non-builtin
        name is honoured too (so a custom ``llm_router.adapters.<name>`` module
        can be wired in). This is the list the dashboard and CLI show.
        """
        specs: dict[str, AdapterSpec] = {}
        for name in BUILTIN_ADAPTERS:
            if _module_exists(name):
                specs[name] = _default_spec(name, self.cfg.port)
        for name, spec in self.cfg.adapters.items():
            specs[name] = spec   # config overrides the built-in default
        return specs

    def _spec(self, name: str) -> AdapterSpec:
        return self.available_specs()[name]

    # ------------------------------------------------------------- health
    @staticmethod
    def _probe_host(spec: AdapterSpec) -> str:
        # 0.0.0.0 / :: are bind addresses, not connect targets.
        if spec.listen in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return spec.listen

    async def _probe(self, spec: AdapterSpec) -> bool:
        url = f"http://{self._probe_host(spec)}:{spec.port}/health"
        try:
            r = await self.http.get(url, timeout=5.0)
            return r.status_code < 500
        except Exception:
            return False

    def _config_path(self, spec: AdapterSpec) -> str:
        if spec.config:
            p = spec.config
            return p if os.path.isabs(p) else os.path.join(self.cfg.base_dir or ".", p)
        return _bundled_config_path(spec.name)

    def _adapter_log_path(self, name: str) -> str:
        """Per-instance adapter log file.

        Instances on one host commonly share ``log_dir`` (the Run Instance tab
        copies it from the source config); a fixed ``adapter-<name>.log`` would
        interleave every instance's adapter into the same file.
        """
        return os.path.join(self.cfg.log_dir, f"adapter-{name}-{self.cfg.port}.log")

    def _render_config(self, spec: AdapterSpec) -> str:
        """Config-file path for THIS launch of *spec*.

        With no model-mapping overrides this is just :meth:`_config_path` (the
        spec's ``config`` or the bundled default). When the spec carries
        ``models``/``default_model`` overrides (config.yaml ``adapters.<name>``),
        the base JSON is loaded, the overrides applied, and the result written
        to a managed file under ``<base_dir>/adapters/`` — the package's bundled
        config is never modified. Falls back to the base path if the render
        cannot be written.
        """
        base = self._config_path(spec)
        if spec.models is None and spec.default_model is None:
            return base
        try:
            with open(base, encoding="utf-8") as f:
                doc = json.load(f)
        except Exception as e:
            logger.warning("adapter '%s': cannot read base config %s (%s); using it unchanged",
                           spec.name, base, e)
            return base
        if not isinstance(doc, dict):
            return base
        if spec.models is not None:
            doc["models"] = spec.models
        if spec.default_model is not None:
            doc["default_model"] = spec.default_model
        out_dir = os.path.join(self.cfg.base_dir or ".", "adapters")
        out = os.path.join(out_dir, f"{spec.name}_config.json")
        try:
            os.makedirs(out_dir, exist_ok=True)
            tmp = out + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, out)
            return out
        except Exception as e:
            logger.warning("adapter '%s': cannot write rendered config %s (%s); using base",
                           spec.name, out, e)
            return base

    # ---------------------------------------------------------- lifecycle
    async def start(self, name: str, *, host: str | None = None,
                    port: int | None = None, wait: bool = True) -> str:
        """Start (or adopt) an adapter. Returns when healthy if ``wait``.

        ``host``/``port`` optionally override the configured bind address for
        this launch (``llm-router adapter run --host/--port`` and the
        dashboard's bind inputs); an owned adapter already running on a
        different address is restarted onto the new one. If the adapter's port
        is already serving (e.g. a launchd-managed copy), it is adopted as
        external and left running — never double-spawned. Callers that need
        mutual exclusion hold ``self.lock``.
        """
        base = self._spec(name)
        spec = base
        if host is not None or port is not None:
            spec = AdapterSpec(
                name=base.name, enabled=base.enabled,
                port=int(port) if port is not None else base.port,
                listen=host if host is not None else base.listen,
                config=base.config,
                models=base.models, default_model=base.default_model,
            )
        if name in self.external:
            # Adopted as external: the router never spawns or moves it. If it
            # actually died (its supervisor went away), drop the stale adoption
            # so this call can take over.
            if await self._probe(base):
                return name
            logger.info("adapter '%s' was external but is no longer answering; taking over", name)
            self.external.discard(name)
        alive = name in self.proc and self.proc[name].returncode is None
        if (alive and name in self.owned
                and self._launch_sig.get(name) != (spec.port, spec.listen, spec.config, _mapping_fp(spec))):
            logger.info("adapter '%s' bind address changed -> restarting onto %s:%d",
                        name, spec.listen, spec.port)
            await self.stop(name)
            alive = False
        if not alive:
            if await self._probe(spec):
                self.external.add(name)
                self.owned.discard(name)
                logger.info(
                    "adapter '%s' already listening at :%d -> adopted as external "
                    "(router reports it but will not kill it)", name, spec.port,
                )
                return name
            self.state[name] = "starting"
            try:
                await self._spawn(name, spec)
                if wait:
                    await self._wait_ready(name, spec)
            finally:
                self.state.pop(name, None)
        elif wait:
            await self._wait_ready(name, spec)
        return name

    async def _spawn(self, name: str, spec: AdapterSpec) -> None:
        cfg_path = self._render_config(spec)
        argv = [
            sys.executable, "-m", "llm_router.adapters." + name,
            "--config", cfg_path,
            "--host", spec.listen,
            "--port", str(spec.port),
            "--upstream", self.cfg.public_base_url,
        ]
        log_path = self._adapter_log_path(name)
        logf = open(log_path, "ab")
        logger.info("starting adapter '%s': %s", name, shlex.join(argv))
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=logf,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
                start_new_session=True,  # own process group so we can kill the whole tree
                cwd=(self.cfg.base_dir or None),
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
        self._launch_sig[name] = (spec.port, spec.listen, spec.config, _mapping_fp(spec))
        logger.info("adapter '%s' spawned (pid %s), log %s", name, proc.pid, log_path)

    async def _wait_ready(self, name: str, spec: AdapterSpec) -> None:
        log_path = self._adapter_log_path(name)
        deadline = time.monotonic() + _ADAPTER_STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if name in self.proc and self.proc[name].returncode is not None:
                raise AdapterNotReady(
                    f"adapter '{name}' exited early (code {self.proc[name].returncode}); "
                    f"see {log_path}"
                )
            if await self._probe(spec):
                logger.debug("adapter '%s' ready at :%d", name, spec.port)
                return
            await asyncio.sleep(0.5)
        raise AdapterNotReady(
            f"adapter '{name}' not ready within {_ADAPTER_STARTUP_TIMEOUT:.0f}s"
        )

    async def stop(self, name: str) -> bool:
        """Stop an adapter. Only kills processes the router started itself."""
        if name in self.proc:
            proc = self.proc[name]
            if proc.returncode is None:
                pid = proc.pid
                self.state[name] = "stopping"
                try:
                    logger.info("stopping adapter '%s' (pid %s)", name, pid)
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
                        logger.warning("adapter '%s' did not exit; sending SIGKILL", name)
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
                        except Exception:
                            pass
                        await proc.wait()
                finally:
                    self.state.pop(name, None)
            self.proc.pop(name, None)
            self.owned.discard(name)
            self._launch_sig.pop(name, None)
            fd = self.log_fds.pop(name, None)
            if fd is not None:
                try:
                    fd.close()
                except Exception:
                    pass
            return True
        if name in self.external:
            logger.warning(
                "adapter '%s' is external (not started by the router); leaving it running",
                name,
            )
        return False

    # ---------------------------------------------------------- reconcile
    async def reconcile(self) -> None:
        """Align running adapters with config: start enabled+stopped, stop
        disabled+owned-running, restart an owned adapter whose launch config
        (port/listen/config) changed. Called by the config watcher after a
        live-reload, and on boot to autostart enabled adapters."""
        async with self.lock:
            for name, spec in list(self.available_specs().items()):
                proc = self.proc.get(name)
                running = proc is not None and proc.returncode is None
                sig = (spec.port, spec.listen, spec.config, _mapping_fp(spec))
                try:
                    if spec.enabled and not running and name not in self.external:
                        await self.start(name)
                    elif not spec.enabled and running and name in self.owned:
                        await self.stop(name)
                    elif (running and name in self.owned
                          and self._launch_sig.get(name) != sig):
                        logger.info(
                            "reconcile: launch config changed for adapter '%s' -> restarting",
                            name,
                        )
                        await self.stop(name)
                        await self.start(name)
                except Exception as e:
                    logger.error("reconcile: adapter '%s' error: %s", name, e)

    def sync_adapters_from_disk(self) -> None:
        """Pull the on-disk ``adapters:`` section into the in-memory config.

        The dashboard toggle persists ``enabled`` to config.yaml and only then
        calls /start|/stop, while ``status()`` reports ``enabled`` from this
        snapshot — which otherwise refreshes solely when the config watcher
        notices the file (debounced, observed up to ~20s). Without this sync
        the dashboard card keeps showing the pre-toggle ``enabled`` flag for
        seconds after a toggle, i.e. the switch appears not to flip.
        """
        if not self.cfg.source:
            return
        try:
            self.cfg.adapters = load_config(self.cfg.source).adapters
        except Exception as e:
            logger.warning("adapter sync: config reload failed: %s", e)

    # ---------------------------------------------------------- reporting
    def status(self) -> dict:
        out = []
        builtin = set(BUILTIN_ADAPTERS)
        for name, spec in self.available_specs().items():
            proc = self.proc.get(name)
            running = (
                (proc is not None and proc.returncode is None)
                or (name in self.external)
            )
            # Report where the adapter is ACTUALLY running. A router-spawned
            # adapter may have been started with a bind-address override
            # (`adapter run --host/--port` or the dashboard's bind inputs), so
            # prefer its launch signature over the (possibly not-yet-reloaded)
            # config spec. External adapters keep the config/default address.
            port, listen = spec.port, spec.listen
            if name in self.owned and proc is not None and proc.returncode is None:
                sig = self._launch_sig.get(name)
                if sig:
                    port, listen = sig[0], sig[1]
            out.append({
                "name": name,
                "enabled": spec.enabled,
                "port": port,
                "listen": listen,
                "running": running,
                "managed": name in self.owned,
                "external": name in self.external,
                "builtin": name in builtin,
                "state": self.state.get(name),
                "pid": proc.pid if proc is not None else None,
                "log_path": self._adapter_log_path(name),
            })
        return {"adapters": out}

    async def shutdown(self) -> None:
        owned = list(self.owned)
        if owned:
            logger.info(
                "shutting down: stopping %d owned adapter(s): %s",
                len(owned), ", ".join(owned),
            )
        async with self.lock:
            for name in owned:
                try:
                    await self.stop(name)
                except Exception as e:
                    logger.warning(
                        "error while stopping adapter '%s' on shutdown: %s", name, e
                    )
        try:
            await self.http.aclose()
        except Exception:
            pass