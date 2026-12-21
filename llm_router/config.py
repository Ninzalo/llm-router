"""Configuration loading and validation for the local LLM router.

A config file is a YAML document with two top-level keys:

    router:    router-level settings (port, default model, timeouts, auth, ...)
    models:    a list of preconfigured local LLM backends

Each model entry needs at minimum:

    name:    the id exposed to the client (what you type in /model,
             and what is returned by GET /v1/models).
    command: the full startup command *with arguments*, e.g.
             "splash serve --model X --host 127.0.0.1 --port 8080 ..."

The host/port the backend listens on is taken from an explicit ``host``/``port``
field if present, otherwise it is parsed out of ``--host`` / ``--port`` in the
command string. ``upstream_model`` (optional) is the model id that is sent to the
local server in the request body; it defaults to ``name``.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml

# Match "--port 8080", "--port=8080".
_PORT_RE = re.compile(r"--port[= ]([0-9]+)")
# Match "--host 127.0.0.1", "--host=0.0.0.0".
_HOST_RE = re.compile(r"--host[= ]([A-Za-z0-9.\-]+)")

# A client will refuse to make a model the active one unless its advertised
# context window is at least this.
# A *chat* model below this cannot be selected as the active model.
MIN_CONTEXT_LEN = 64_000

# Reasoning-effort levels a `custom` provider may send/accept.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# Model kinds. "chat" models are active-model candidates (listed in
# GET /v1/models). "embedding" models are managed by the router (start/stop,
# /v1/embeddings) but are NOT offered in the chat picker, because they
# can never serve /v1/chat/completions.
KINDS = ("chat", "embedding")


@dataclass
class ModelSpec:
    name: str
    command: str
    upstream_model: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    startup_timeout: Optional[float] = None
    health_path: Optional[str] = None
    context_length: Optional[int] = None   # advertised via /v1/models
    reasoning_effort: Optional[str] = None  # model's default reasoning effort (forwarded)
    kind: str = "chat"                      # "chat" or "embedding"
    idle_stop_seconds: Optional[int] = None  # auto-stop N s after the last answered prompt (clock starts when the model is ready); None = never
    env: dict[str, str] = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        host = self.host or "127.0.0.1"
        return f"http://{host}:{self.port}"


def safe_filename(name: str) -> str:
    """Sanitize a model name for use as a flat log filename.

    A Hugging Face model id like ``unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`` contains
    ``/`` and ``:``; used verbatim in ``<log_dir>/<name>.log`` it becomes a
    nested or invalid path. Map any character outside ``[A-Za-z0-9._-]`` to ``-``
    so the result is a single, safe filename component (the name is only a log
    filename here — the model id used in /v1/models and routing is left as-is).
    """
    return re.sub(r"[^A-Za-z0-9._-]", "-", name) or "_"


def _parse_command(command: str):
    """Extract (host, port) from --host/--port flags in a command string."""
    host_m = _HOST_RE.search(command)
    port_m = _PORT_RE.search(command)
    return (
        host_m.group(1) if host_m else None,
        int(port_m.group(1)) if port_m else None,
    )


def _resolve_host_port(spec: ModelSpec) -> ModelSpec:
    cmd_host, cmd_port = _parse_command(spec.command)
    if spec.host is None:
        spec.host = cmd_host or "127.0.0.1"
    if spec.port is None:
        spec.port = cmd_port
    if spec.port is None:
        raise ValueError(
            f"model '{spec.name}': could not determine the port it listens on. "
            f"Set 'port' explicitly or include '--port <n>' in the command."
        )
    if not spec.upstream_model:
        spec.upstream_model = spec.name
    return spec


@dataclass
class DashboardConfig:
    """Defaults for the web dashboard (`llm-router dashboard`).

    Optional ``dashboard:`` section in the config file. CLI flags on
    ``llm-router dashboard`` (--host/--port/--no-browser) override these for
    a single run; the web dashboard's Config tab edits them back here.
    """
    host: str = "127.0.0.1"
    port: int = 8799
    browser: bool = True


# When the config omits ``adapters.<name>.port``, the adapter's default bind
# port is derived from the router's own port (router.port + this offset), so
# that multiple router instances on one host do not all collide on the same
# built-in default: 8787 -> 8790 (the historical default), 8788 -> 8791, ...
# An explicit ``port:`` in the config always wins.
ADAPTER_PORT_OFFSET = 3


@dataclass
class AdapterSpec:
    """A managed adapter process (e.g. the Codex app adapter).

    Adapters are small stdlib-only HTTP servers the router starts/stops as
    subprocesses (like models). An adapter translates one client's API surface
    (the Codex app's Responses API) into the router's OpenAI-compatible /v1 and
    forwards — it never participates in the model lifecycle. ``enabled`` gates
    autostart on router boot; the dashboard toggle and ``llm-router adapter
    run|stop`` flip it and act immediately.
    """
    name: str
    enabled: bool = False
    port: int = 8790
    listen: str = "0.0.0.0"
    config: Optional[str] = None   # adapter JSON config path; None = bundled default
    models: Optional[dict] = None          # model-mapping overrides: alias -> upstream (str) or {upstream, description}
    default_model: Optional[str] = None    # model-mapping override: alias served when a client asks for an unknown model


@dataclass
class RouterConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str = ""
    default_model: Optional[str] = None
    startup_timeout: float = 600.0
    health_interval: float = 1.0
    health_path: str = "/health"
    log_dir: str = "./logs"
    keep_inactive_stopped: bool = True
    preload: bool = True              # preload the default model on start (override: --preload/--no-preload)
    shutdown_grace: float = 10.0
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)  # web dashboard defaults
    adapters: dict[str, AdapterSpec] = field(default_factory=dict)  # managed adapter processes
    models: list[ModelSpec] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    source: str = ""    # absolute path of the config file
    base_dir: str = ""  # directory of the config file (cwd for spawned models)

    @property
    def public_base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"


def _parse_kind(name: str, raw) -> str:
    kind = str(raw or "chat").strip().lower()
    if kind in ("embeddings", "embed"):
        kind = "embedding"
    if kind not in KINDS:
        raise ValueError(f"model '{name}': kind must be one of {KINDS} (got {raw!r})")
    return kind


def _parse_reasoning_effort(name: str, raw):
    if raw is None or str(raw).strip() == "":
        return None
    eff = str(raw).strip().lower()
    if eff not in REASONING_EFFORTS:
        raise ValueError(
            f"model '{name}': reasoning_effort must be one of {REASONING_EFFORTS} (got {raw!r})"
        )
    return eff


def _parse_idle_stop(name: str, raw):
    """Per-model idle auto-stop: seconds after the last *answered prompt*
    (or after the model became ready, until the first answer) after which the
    router stops the model to free RAM (the next request starts it again)."""
    if raw is None or str(raw).strip() == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"model '{name}': idle_stop_seconds must be a positive integer (seconds); got {raw!r}")
    return raw


def load_config(path: str) -> RouterConfig:
    path = os.path.abspath(path)
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping with 'router' and 'models'")

    r = data.get("router", {}) or {}
    models_raw = data.get("models", []) or []
    if not models_raw:
        raise ValueError("config must define a non-empty 'models' list")

    models: list[ModelSpec] = []
    seen: set[str] = set()
    for i, m in enumerate(models_raw):
        if not isinstance(m, dict) or "name" not in m or "command" not in m:
            raise ValueError(f"models[{i}] must be a mapping with 'name' and 'command'")
        name = str(m["name"])
        if name in seen:
            raise ValueError(f"duplicate model name: '{name}'")
        seen.add(name)
        models.append(
            ModelSpec(
                name=name,
                command=str(m["command"]),
                upstream_model=m.get("upstream_model") or m.get("upstream"),
                host=m.get("host"),
                port=int(m["port"]) if m.get("port") is not None else None,
                startup_timeout=(
                    float(m["startup_timeout"]) if m.get("startup_timeout") is not None else None
                ),
                health_path=m.get("health_path"),
                context_length=(
                    int(m["context_length"]) if m.get("context_length") is not None else None
                ),
                reasoning_effort=_parse_reasoning_effort(name, m.get("reasoning_effort")),
                kind=_parse_kind(name, m.get("kind", "chat")),
                idle_stop_seconds=_parse_idle_stop(name, m.get("idle_stop_seconds")),
                env=dict(m.get("env", {}) or {}),
            )
        )

    d = data.get("dashboard")
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise ValueError("config 'dashboard' section must be a mapping")
    try:
        dash_port = int(d.get("port") if d.get("port") is not None else 8799)
    except (TypeError, ValueError):
        raise ValueError(f"config dashboard.port must be an integer (got {d.get('port')!r})")
    if dash_port <= 0:
        raise ValueError("config dashboard.port must be a positive integer")
    dash_cfg = DashboardConfig(
        host=str(d.get("host") or "127.0.0.1"),
        port=dash_port,
        browser=bool(d.get("browser", True)),
    )

    adapters_raw = data.get("adapters", {}) or {}
    if not isinstance(adapters_raw, dict):
        raise ValueError("config 'adapters' section must be a mapping of name -> settings")
    adapters: dict[str, AdapterSpec] = {}
    for aname, a in adapters_raw.items():
        a = a or {}
        if not isinstance(a, dict):
            raise ValueError(f"adapters.{aname} must be a mapping")
        try:
            aport = int(a.get("port") if a.get("port") is not None
                        else (int(r.get("port") or 8787) + ADAPTER_PORT_OFFSET))
        except (TypeError, ValueError):
            raise ValueError(f"adapters.{aname}.port must be an integer (got {a.get('port')!r})")
        if aport <= 0:
            raise ValueError(f"adapters.{aname}.port must be a positive integer")
        models_raw = a.get("models")
        if models_raw is not None and not isinstance(models_raw, dict):
            raise ValueError(
                f"adapters.{aname}.models must be a mapping of alias -> upstream model"
            )
        adapters[str(aname)] = AdapterSpec(
            name=str(aname),
            enabled=bool(a.get("enabled", False)),
            port=aport,
            listen=str(a.get("listen") or "0.0.0.0"),
            config=(str(a["config"]) if a.get("config") else None),
            models=(dict(models_raw) if isinstance(models_raw, dict) else None),
            default_model=(str(a["default_model"]) if a.get("default_model") else None),
        )

    cfg = RouterConfig(
        host=str(r.get("host") or "127.0.0.1"),
        port=int(r.get("port") if r.get("port") is not None else 8787),
        api_key=str(r.get("api_key", "") or ""),
        default_model=r.get("default_model"),
        startup_timeout=float(r.get("startup_timeout", 600.0)),
        health_interval=float(r.get("health_interval", 1.0)),
        health_path=str(r.get("health_path") or "/health"),
        log_dir=str(r.get("log_dir") or "./logs"),
        keep_inactive_stopped=bool(r.get("keep_inactive_stopped", True)),
        preload=bool(r.get("preload", True)),
        shutdown_grace=float(r.get("shutdown_grace", 10.0)),
        dashboard=dash_cfg,
        adapters=adapters,
        models=models,
        raw=data,
    )

    for spec in cfg.models:
        _resolve_host_port(spec)
        if spec.context_length is not None and spec.context_length <= 0:
            raise ValueError(f"model '{spec.name}': context_length must be a positive integer")

    if cfg.default_model is None:
        cfg.default_model = models[0].name
    if cfg.default_model not in seen:
        raise ValueError(f"default_model '{cfg.default_model}' is not a configured model")

    cfg.source = path
    cfg.base_dir = os.path.dirname(path)
    if not os.path.isabs(cfg.log_dir):
        cfg.log_dir = os.path.join(cfg.base_dir, cfg.log_dir)
    cfg.log_dir = os.path.abspath(cfg.log_dir)
    os.makedirs(cfg.log_dir, exist_ok=True)
    return cfg


def set_adapter_options(path: str, name: str, *, enabled=None, port=None,
                        listen=None, models=None, default_model=None) -> dict:
    """Set ``adapters.<name>.{enabled,port,listen,models,default_model}`` in the
    config file at *path*, atomically.

    A read-modify-write of the given keys only: everything else in the
    document (router, models, dashboard, other adapters, and any other keys
    on this adapter) is preserved verbatim. Only the fields passed (non-None)
    are changed. The new content is validated with :func:`load_config` before
    the live file is replaced, and a ``.bak`` copy of the previous version is
    kept — the same contract the dashboard's config editor uses. Returns
    ``{"ok": True, "path": ...}`` or ``{"ok": False, "error": ...}``.

    Used by ``llm-router adapter run|stop`` (the enabled flag plus the
    optional --host/--port bind address) and the dashboard's Adapters tab
    (toggle + bind inputs), so an adapter's settings stay consistent no
    matter which control changes them.
    """
    if not os.path.exists(path):
        return {"ok": False, "error": f"no config file at {path}"}
    if (enabled is None and port is None and listen is None
            and models is None and default_model is None):
        return {"ok": False,
                "error": "nothing to set (pass enabled, port, listen, models, and/or default_model)"}
    if models is not None and not isinstance(models, dict):
        return {"ok": False, "error": "models must be a mapping of alias -> upstream model"}
    if default_model is not None:
        default_model = str(default_model)
    if port is not None:
        try:
            port = int(port)
        except (TypeError, ValueError):
            return {"ok": False, "error": f"port must be an integer (got {port!r})"}
        if port <= 0:
            return {"ok": False, "error": "port must be a positive integer"}
    if listen is not None:
        listen = str(listen).strip()
        if not listen:
            return {"ok": False, "error": "listen host must not be empty"}
    try:
        with open(path, encoding="utf-8") as f:
            existing = yaml.safe_load(f.read())
        if not isinstance(existing, dict):
            return {"ok": False, "error": "config root is not a mapping"}
    except Exception as e:
        return {"ok": False, "error": f"cannot read config: {e}"}
    adapters = existing.get("adapters")
    if not isinstance(adapters, dict):
        adapters = {}
    spec = adapters.get(name)
    spec = dict(spec) if isinstance(spec, dict) else {}
    if enabled is not None:
        spec["enabled"] = bool(enabled)
    if port is not None:
        spec["port"] = port
    if listen is not None:
        spec["listen"] = listen
    if models is not None:
        spec["models"] = models
    if default_model is not None:
        spec["default_model"] = default_model
    adapters[name] = spec
    existing["adapters"] = adapters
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
    try:
        shutil.copy2(path, path + ".bak")
    except OSError:
        pass
    os.replace(tmp, path)
    return {"ok": True, "path": path}


def set_adapter_enabled(path: str, name: str, enabled: bool) -> dict:
    """Set ``adapters.<name>.enabled`` atomically.

    Thin wrapper around :func:`set_adapter_options`; kept so the ``enabled``
    flag (which gates autostart on router boot) has a dedicated, obvious
    entry point for the CLI and the dashboard toggle.
    """
    return set_adapter_options(path, name, enabled=enabled)
