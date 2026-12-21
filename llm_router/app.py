"""FastAPI app for the local LLM router.

Exposes an OpenAI-compatible surface so a client can use it as a ``custom``
provider endpoint:

    GET  /v1/models           -> the list of *preconfigured* models (req #2)
    POST /v1/chat/completions -> forwarded to the active model   (req #7/#8)
    POST /v1/embeddings       -> forwarded to the model named in the request
    GET  /v1/health           -> router health

Any other path under the app is transparently forwarded to the active model at
the same logical path, so the router is a faithful proxy, not a chat-only stub.

Admin endpoints (for lifecycle control, req #3/#4/#5):

    GET  /admin/status
    GET  /admin/models
    POST /admin/switch                {"model": "<name>"}
    POST /admin/models/{name}/start
    POST /admin/models/{name}/stop
"""
from __future__ import annotations

import hashlib
import json
import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .config import MIN_CONTEXT_LEN, RouterConfig, set_adapter_options
from .manager import ModelManager, ModelNotReady
from .adapter_manager import AdapterManager, AdapterNotReady

logger = logging.getLogger("llm_router.app")


def _mgr(request: Request) -> ModelManager:
    return request.app.state.mgr


def _adapters(request: Request) -> AdapterManager:
    return request.app.state.adapters


def _logical_upstream_path(incoming: str) -> str:
    """Map an incoming path onto the upstream OpenAI path.

    Clients may use base_url with or without a trailing ``/v1``; both must land
    on the upstream's ``/v1/...`` route.
    """
    p = incoming.lstrip("/")
    if p.startswith("v1/"):
        return "/" + p
    return "/v1/" + p


def _model_from_body(body: bytes):
    """Extract the ``model`` field from a JSON body, if any."""
    if not body:
        return None
    try:
        data = json.loads(body)
    except Exception:
        return None
    if isinstance(data, dict) and "model" in data:
        return data["model"]
    return None


def _prepare_body(body: bytes, spec) -> bytes:
    """Prepare the outbound body for a configured model.

    * rewrites ``model`` to what the local server expects (req #7);
    * injects the model's *default* ``reasoning_effort`` (from config) when the
      client did not set one, so the model's default applies while
      the client can still override it per-request (req #3).
    """
    if not body:
        return body
    try:
        data = json.loads(body)
    except Exception:
        return body
    if not isinstance(data, dict):
        return body
    if "model" in data:
        data["model"] = spec.upstream_model
    if (
        "messages" in data
        and data.get("reasoning_effort") in (None, "")
        and spec.reasoning_effort
    ):
        data["reasoning_effort"] = spec.reasoning_effort
    return json.dumps(data).encode()


def _hash_file(path: str):
    """sha256 of a file's bytes, or ``None`` if it is absent/unreadable.

    Used by the config watcher to detect on-disk changes (the dashboard writes
    the config atomically via ``os.replace``, so a hash change always means a
    complete new version — never a half-written file).
    """
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


# Config-watcher poll interval (seconds). 30s by default; overridable via
# LLM_ROUTER_CONFIG_WATCH_INTERVAL so the test suite can exercise reload latency
# without waiting a full interval (matches the LLM_ROUTER_* env convention used
# for LLM_ROUTER_CONFIG / LLM_ROUTER_STATE_DIR).
_CONFIG_WATCH_INTERVAL_ENV = "LLM_ROUTER_CONFIG_WATCH_INTERVAL"
_CONFIG_WATCH_POLL_DEFAULT_S = 30.0


def _watch_poll_s() -> float:
    """Seconds between config-file hash checks (default 30, env-overridable).

    A non-numeric or non-positive ``LLM_ROUTER_CONFIG_WATCH_INTERVAL`` falls back
    to the 30s default rather than crashing the watcher.
    """
    raw = os.environ.get(_CONFIG_WATCH_INTERVAL_ENV)
    if raw:
        try:
            val = float(raw)
        except ValueError:
            val = 0.0
        if val > 0:
            return val
    return _CONFIG_WATCH_POLL_DEFAULT_S


async def _config_watcher(mgr: ModelManager, cfg: RouterConfig,
                          adapters: AdapterManager | None = None,
                          poll_s: float | None = None) -> None:
    """Poll the config file and live-reload it when it changes on disk.

    This is what makes ``add / remove / edit`` models in the config (e.g. through
    the dashboard's Config tab) take effect without a router restart: the next
    ``GET /v1/models`` — and therefore a client's ``/model --refresh`` — reflects
    the new model list. An invalid intermediate config is rejected by
    ``reload_from_file`` (the previous config is kept), so a bad edit never takes
    the router down.

    Checks the file's hash every ``poll_s`` seconds (default 30 — see
    ``_watch_poll_s``); a change is picked up on the first tick after it lands.
    """
    if poll_s is None:
        poll_s = _watch_poll_s()
    path = cfg.source
    if not path:
        return
    last = _hash_file(path)
    while True:
        await asyncio.sleep(poll_s)
        h = _hash_file(path)
        if h is None or h == last:
            continue
        last = h
        logger.info("config file changed on disk -> live-reloading model list")
        try:
            ok = await mgr.reload_from_file()
            # Adapters live in the same config file; reconcile them on the same
            # tick so an `adapters.<name>.enabled` edit (or a port/config change)
            # takes effect without a router restart. Only reconcile when the model
            # reload KEPT the new config (ok) — a rejected edit must not act on
            # half-applied state.
            if ok and adapters is not None:
                await adapters.reconcile()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning("config live-reload failed: %s", e)


async def _forward(mgr: ModelManager, request: Request, model_name: str) -> Response:
    spec = mgr.specs[model_name]
    url = spec.base_url + _logical_upstream_path(request.url.path)
    if request.url.query:
        url += "?" + request.url.query

    body = await request.body()
    fwd_body = _prepare_body(body, spec)

    fwd_headers = {}
    for k, v in request.headers.items():
        low = k.lower()
        if low in ("host", "content-length", "accept-encoding", "authorization"):
            continue
        fwd_headers[k] = v
    if fwd_body:
        fwd_headers["content-length"] = str(len(fwd_body))

    req = mgr.http.build_request(request.method, url, headers=fwd_headers, content=fwd_body)
    # Mark the request in flight BEFORE contacting the upstream: for a
    # non-streaming upstream response the whole generation happens inside
    # http.send() (stream=True only returns once headers arrive), and that is
    # exactly when the model's log is quiet and the idle watchdog must not
    # stop it. gen() only runs once the body starts flowing.
    mgr.request_started(model_name)
    # A request the client expects an answer to (a prompt): POST to
    # .../chat/completions. Only the FULL delivery of its response resets the
    # idle auto-stop clock — the "time since the last answered prompt" — while
    # other proxied calls (e.g. GET /v1/models) leave the clock untouched.
    is_prompt = (
        request.method == "POST"
        and request.url.path.rstrip("/").lower().endswith("chat/completions")
    )
    try:
        resp = await mgr.http.send(req, stream=True)
    except Exception:
        mgr.request_finished(model_name)
        raise

    out_headers = {}
    for k, v in resp.headers.items():
        if k.lower() in (
            "content-length", "transfer-encoding", "connection",
            "keep-alive", "content-encoding", "date",
        ):
            continue
        out_headers[k] = v

    async def gen():
        answered = False
        try:
            async for chunk in resp.aiter_raw():
                yield chunk
            # The loop finishing means the ENTIRE upstream body has been
            # delivered (non-streaming: the whole JSON; streaming: the final
            # [DONE] chunk). A failed request (error mid-stream, upstream 4xx)
            # never reaches this line, so it does not count as an answer.
            if is_prompt and resp.status_code < 400:
                answered = True
        except Exception:
            logger.exception("upstream stream error for model '%s'", model_name)
        finally:
            if answered:
                mgr.request_answered(model_name)
            mgr.request_finished(model_name)
            await resp.aclose()

    return StreamingResponse(gen(), status_code=resp.status_code, headers=out_headers)


def build_app(cfg: RouterConfig) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        mgr = ModelManager(cfg)
        app.state.mgr = mgr
        # Adapter processes (e.g. the Codex adapter) share the config file and
        # the same owned/external ownership semantics; managed alongside models.
        adapters = AdapterManager(cfg)
        app.state.adapters = adapters
        # Auto-stop models that go idle (per-model idle_stop_seconds) in the
        # background; it only acts on models with the setting enabled.
        mgr.start_idle_watchdog()
        # Live-reload: watch the config file and re-apply it when it changes on
        # disk (e.g. a model added/removed/edited through the dashboard's Config
        # tab), so /v1/models and routing always reflect the current config with
        # no router restart. Invalid edits are rejected (previous config kept).
        # Adapters in the same file are reconciled on the same tick.
        app.state.watcher_task = asyncio.create_task(_config_watcher(mgr, cfg, adapters))
        logger.info(
            "router starting; default model '%s' (public base %s)",
            cfg.default_model, cfg.public_base_url,
        )
        for m in cfg.models:
            if m.kind != "chat":
                logger.info(
                    "model '%s' is kind=%s (managed by the router, but not listed "
                    "in the /v1/models picker)", m.name, m.kind,
                )
            elif m.context_length is not None and m.context_length < MIN_CONTEXT_LEN:
                logger.warning(
                    "model '%s' advertises context_length=%d, below the client's "
                    "%d minimum — a client will refuse to select it as the active model "
                    "(mark it kind: embedding, or raise its real context window)",
                    m.name, m.context_length, MIN_CONTEXT_LEN,
                )
        # Start the default model in the background so the router is reachable
        # immediately: a daemonised `llm-router run` returns right away and
        # /health answers while the (possibly large) default model is loading.
        async def _preload() -> None:
            try:
                active = await mgr.ensure_active(cfg.default_model)   # req #3
                if active != cfg.default_model:
                    logger.warning(
                        "default model '%s' was not activated (its port is already "
                        "serving external model '%s'); active model is '%s'",
                        cfg.default_model, active, active,
                    )
                else:
                    logger.info("default model '%s' is active and ready", cfg.default_model)
            except Exception as e:
                logger.error("could not start default model '%s': %s", cfg.default_model, e)
        # Preload is optional: `router.preload` (config) sets the default, and the
        # --preload / --no-preload flags on `start`/`run` override it. When off,
        # nothing loads on boot — the first request lazily starts the model (the
        # /{path} forward handler calls ensure_active before proxying).
        app.state.preload_task = None
        if cfg.preload:
            app.state.preload_task = asyncio.create_task(_preload())
        else:
            logger.info(
                "preload disabled — no model loaded on boot; default model '%s' "
                "starts on the first request (or 'llm-router switch')",
                cfg.default_model,
            )

        # Embedding models are infrastructure, unlike chat models: clients
        # often talk DIRECTLY to their port (e.g. honcho -> :8081), so no
        # request would ever lazily start them. Autostart every embedding-kind
        # model in the background on boot — independent of `preload`, which only
        # governs the default CHAT model. ensure_active takes the manager lock,
        # so this can never race a request-path start into a double spawn; if
        # the port is already serving, the backend is adopted as external
        # (never killed). An embedding model never becomes "the active model".
        async def _autostart_embeddings() -> None:
            for m in cfg.models:
                if m.kind != "embedding":
                    continue
                try:
                    served = await mgr.ensure_active(m.name)
                    if served == m.name:
                        logger.info(
                            "embedding model '%s' is up at %s", m.name, m.base_url
                        )
                    else:
                        logger.info(
                            "embedding model '%s': port %s is already serving '%s' "
                            "-> adopted as external", m.name, m.base_url, served,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(
                        "could not start embedding model '%s': %s", m.name, e
                    )

        app.state.embedding_task = asyncio.create_task(_autostart_embeddings())

        # Adapters: autostart every `enabled` adapter in the background on boot.
        # reconcile() also adopts a pre-existing adapter already listening on its
        # port (e.g. a launchd-managed codex adapter) as external — reported but
        # never killed.
        async def _autostart_adapters() -> None:
            try:
                await adapters.reconcile()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error("adapter autostart failed: %s", e)

        app.state.adapter_task = asyncio.create_task(_autostart_adapters())
        yield
        # Stop the config watcher first so it cannot trigger a reload mid-shutdown.
        wtask = getattr(app.state, "watcher_task", None)
        if wtask is not None and not wtask.done():
            wtask.cancel()
            try:
                await wtask
            except (asyncio.CancelledError, Exception):
                pass
        task = getattr(app.state, "preload_task", None)
        if task is not None and not task.done():
            # The default model may still be loading (its process is already
            # spawned). Cancel the in-flight load so it can't block shutdown…
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                # A cancelled load raises CancelledError — a BaseException that
                # `except Exception` does NOT catch. If it escaped, `mgr.shutdown()`
                # below would be skipped and a model that was mid-startup would be
                # left running (orphaned) after `llm-router stop`.
                pass
        etask = getattr(app.state, "embedding_task", None)
        if etask is not None and not etask.done():
            # Same reasoning as the preload task: an embedding model may be
            # mid-spawn. Cancel it — mgr.shutdown() below stops every owned
            # model anyway, including one still in startup state.
            etask.cancel()
            try:
                await etask
            except (asyncio.CancelledError, Exception):
                pass
        atask = getattr(app.state, "adapter_task", None)
        if atask is not None and not atask.done():
            # An adapter may be mid-spawn (its process already exists). Cancel
            # the autostart task; adapters.shutdown() below stops every owned
            # adapter anyway, including one still in startup state.
            atask.cancel()
            try:
                await atask
            except (asyncio.CancelledError, Exception):
                pass
        # ALWAYS stop every model the router started, even if the load above was
        # cancelled mid-way: a model in startup state is still a real, running
        # process and must not survive the router's shutdown.
        await mgr.shutdown()
        # Stop every adapter the router started (owned). External/adopted
        # adapters (e.g. a launchd-managed codex adapter) are left running —
        # the router never kills a process it did not start.
        await adapters.shutdown()

    app = FastAPI(title="llm-router", version="1.29.0", lifespan=lifespan,
                  docs_url=None, openapi_url=None, redoc_url=None)

    def _authed(request: Request) -> bool:
        if not cfg.api_key:
            return True
        return request.headers.get("authorization", "") == f"Bearer {cfg.api_key}"

    # ------------------------------------------------------------ OpenAI surface
    @app.get("/v1/models")
    @app.get("/models")
    async def list_models(request: Request):
        if not _authed(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        mgr = _mgr(request)
        data = []
        for m in cfg.models:
            # Only "chat" models are offered to the /model picker. An
            # "embedding"-kind model can never be a valid active (chat) model,
            # so it stays out of the list — it is still managed (start/stop) and
            # served for /v1/embeddings, just not selectable in the picker.
            if m.kind != "chat":
                continue
            obj = {
                "id": m.name,
                "object": "model",
                "created": 0,
                "owned_by": "llm-router",
                "active": mgr.active == m.name,
            }
            if m.context_length:
                # clients read `context_length` (then context_window/max_context_length)
                # from the /v1/models object for custom endpoints.
                obj["context_length"] = m.context_length
                obj["max_context_length"] = m.context_length
            if m.reasoning_effort:
                # the model's default reasoning effort, advertised so clients can
                # see it (and override it per-request).
                obj["reasoning_effort"] = m.reasoning_effort
            data.append(obj)
        return {"object": "list", "data": data}

    @app.get("/v1/health")
    @app.get("/health")
    async def health(request: Request):
        mgr = _mgr(request)
        task = getattr(request.app.state, "preload_task", None)
        return {
            "status": "ok",
            "active": mgr.active,
            "ready": bool(mgr.active) and (task is None or task.done()),
            "managed": len(mgr.owned),
            "external": len(mgr.external),
        }

    @app.get("/")
    async def index():
        return {
            "service": "llm-router",
            "hint": "OpenAI-compatible. Use base_url %s ; see /admin/status"
            % cfg.public_base_url,
        }

    # ------------------------------------------------------------------- admin
    @app.get("/admin/status")
    async def admin_status(request: Request):
        return _mgr(request).status()

    @app.get("/admin/active")
    async def admin_active(request: Request):
        # Lightweight "who's active" probe for `llm-router watch --llm`. Kept out
        # of the access log (see __main__._SUPPRESSED_ACCESS_PATHS) so the
        # watcher's polling never floods the router log.
        mgr = _mgr(request)
        task = getattr(request.app.state, "preload_task", None)
        return {
            "active": mgr.active,
            "ready": bool(mgr.active) and (task is None or task.done()),
        }

    @app.get("/admin/models")
    async def admin_models(request: Request):
        st = _mgr(request).status()
        return {
            "active": st["active"],
            "models": [
                {
                    "name": m["name"],
                    "upstream_model": m["upstream_model"],
                    "base_url": m["base_url"],
                    "port": m["port"],
                    "default": m["default"],
                    "context_length": m.get("context_length"),
                    "active": m["active"],
                    "running": m["running"],
                }
                for m in st["models"]
            ],
        }

    @app.post("/admin/switch")
    async def admin_switch(request: Request):
        mgr = _mgr(request)
        try:
            data = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(data, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        name = data.get("model") or data.get("name")
        if name not in mgr.specs:
            return JSONResponse(
                {"error": f"unknown model '{name}'", "available": list(mgr.specs)},
                status_code=400,
            )
        try:
            await mgr.ensure_active(name)
        except ModelNotReady as e:
            return JSONResponse({"error": str(e), "model": name}, status_code=503)
        return mgr.status()

    @app.post("/admin/reload")
    async def admin_reload(request: Request):
        # Force an immediate live-reload of the config file. The dashboard calls
        # this right after a config save, so clients (e.g. a `/model --refresh`)
        # see the new values on their next request instead of waiting for the
        # watcher's next tick (default: up to 30 s away). Invalid files are
        # rejected by reload_from_file itself (previous config kept) -> ok:false.
        ok = await _mgr(request).reload_from_file()
        return {"ok": ok}

    @app.post("/admin/models/{name}/start")
    async def admin_start(name: str, request: Request):
        mgr = _mgr(request)
        if name not in mgr.specs:
            return JSONResponse(
                {"error": f"unknown model '{name}'", "available": list(mgr.specs)},
                status_code=400,
            )
        try:
            await mgr.ensure_active(name)
        except ModelNotReady as e:
            return JSONResponse({"error": str(e), "model": name}, status_code=503)
        return mgr.status()

    @app.post("/admin/models/{name}/stop")
    async def admin_stop(name: str, request: Request):
        mgr = _mgr(request)
        if name not in mgr.specs:
            return JSONResponse(
                {"error": f"unknown model '{name}'", "available": list(mgr.specs)},
                status_code=400,
            )
        await mgr.stop(name)
        if mgr.active == name:
            mgr.active = None
        return mgr.status()

    @app.get("/admin/adapters")
    async def admin_adapters(request: Request):
        return _adapters(request).status()

    @app.post("/admin/adapters/{name}/start")
    async def admin_adapter_start(name: str, request: Request):
        adapters = _adapters(request)
        if name not in adapters.available_specs():
            return JSONResponse(
                {"error": f"unknown adapter '{name}'",
                 "available": list(adapters.available_specs())},
                status_code=400,
            )
        # Optional bind-address override for this launch — the CLI's
        # `adapter run --host/--port` and the dashboard's bind inputs. An
        # owned adapter already running elsewhere is restarted onto it.
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        host = body.get("host")
        port = body.get("port")
        if port is not None:
            try:
                port = int(port)
            except (TypeError, ValueError):
                return JSONResponse(
                    {"error": f"port must be an integer (got {port!r})"},
                    status_code=400,
                )
        async with adapters.lock:
            try:
                await adapters.start(name, host=host, port=port)
            except AdapterNotReady as e:
                return JSONResponse({"error": str(e), "adapter": name}, status_code=503)
        # the dashboard persisted `enabled` before calling us: refresh the
        # in-memory snapshot so this response (and the next status poll)
        # reports it without waiting for the config watcher's debounce
        adapters.sync_adapters_from_disk()
        return adapters.status()

    @app.post("/admin/adapters/{name}/stop")
    async def admin_adapter_stop(name: str, request: Request):
        adapters = _adapters(request)
        if name not in adapters.available_specs():
            return JSONResponse(
                {"error": f"unknown adapter '{name}'",
                 "available": list(adapters.available_specs())},
                status_code=400,
            )
        async with adapters.lock:
            await adapters.stop(name)
        adapters.sync_adapters_from_disk()
        return adapters.status()

    @app.get("/admin/adapters/{name}/mapping")
    async def admin_adapter_mapping(name: str, request: Request):
        """The model-mapping in effect for an adapter: the bundled/base config's
        ``models`` + ``default_model``, overlaid with the spec's config.yaml
        overrides (``adapters.<name>.models`` / ``.default_model``). Read-only —
        the dashboard's mapping editor loads through here."""
        adapters = _adapters(request)
        specs = adapters.available_specs()
        if name not in specs:
            return JSONResponse(
                {"error": f"unknown adapter '{name}'",
                 "available": list(specs)},
                status_code=400,
            )
        spec = specs[name]
        models, default_model = {}, None
        try:
            with open(adapters._config_path(spec), encoding="utf-8") as f:
                doc = json.load(f)
            if isinstance(doc, dict):
                models = doc.get("models") or {}
                default_model = doc.get("default_model")
        except Exception:
            pass  # base config unreadable -> fall back to the spec overrides below
        if spec.models is not None:
            models = spec.models
        if spec.default_model is not None:
            default_model = spec.default_model
        return {"ok": True, "name": name, "models": models,
                "default_model": default_model}

    @app.post("/admin/adapters/{name}/mapping")
    async def admin_adapter_mapping_set(name: str, request: Request):
        """Set an adapter's model-mapping (``models`` + ``default_model``).

        Persists to config.yaml (``adapters.<name>``), then live-reloads the
        config in place and reconciles, so an owned running adapter is restarted
        onto the new mapping immediately (no wait for the watcher tick). The
        bundled config is never modified — the override is rendered into a
        managed file at spawn. Each ``models`` entry maps a client-facing alias
        to the real upstream model that masks behind it."""
        adapters = _adapters(request)
        mgr = _mgr(request)
        specs = adapters.available_specs()
        if name not in specs:
            return JSONResponse(
                {"error": f"unknown adapter '{name}'",
                 "available": list(specs)},
                status_code=400,
            )
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return JSONResponse({"error": "json body required"}, status_code=400)
        models = body.get("models")
        default_model = body.get("default_model")
        if models is not None and not isinstance(models, dict):
            return JSONResponse(
                {"error": "models must be a mapping of alias -> upstream model"},
                status_code=400,
            )
        if default_model is not None and not isinstance(default_model, str):
            return JSONResponse({"error": "default_model must be a string"},
                                status_code=400)
        wres = set_adapter_options(cfg.source, name, models=models,
                                   default_model=default_model)
        if not wres.get("ok"):
            return JSONResponse({"error": wres.get("error"), "adapter": name},
                                status_code=500)
        # Apply immediately: reload the config in place (the adapters manager
        # shares this cfg object), then reconcile so an owned running adapter is
        # restarted onto the new mapping. reconcile() takes the lock itself.
        try:
            await mgr.reload_from_file()
        except Exception as e:
            logger.warning("adapter '%s' mapping save: live-reload failed: %s", name, e)
        await adapters.reconcile()
        return adapters.status()

    # ------------------------------------------------------- transparent proxy
    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def forward(request: Request, path: str):
        if not _authed(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        mgr = _mgr(request)
        body = await request.body()
        requested = _model_from_body(body)
        if requested is not None:
            if requested in mgr.specs:
                target = requested
            else:
                # Req #4: only preconfigured models are allowed.
                return JSONResponse(
                    {"error": f"unknown model '{requested}'",
                     "available": list(mgr.specs)},
                    status_code=400,
                )
        elif mgr.active:
            target = mgr.active
        else:
            target = cfg.default_model
        # Hold the forward gate across activation AND the upstream send
        # initiation (see ModelManager.forward_gate): _forward returns once
        # upstream headers arrive, so body streaming stays ungated.
        async with mgr.forward_gate:
            try:
                # ensure_active returns the model actually serving on the port —
                # when a port is shared with a different external backend,
                # forwarding as the *requested* name would rewrite the body to
                # the wrong upstream_model.
                target = await mgr.ensure_active(target)
            except ModelNotReady as e:
                return JSONResponse({"error": str(e), "model": target}, status_code=503)
            return await _forward(mgr, request, target)

    return app
