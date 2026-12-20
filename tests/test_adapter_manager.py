#!/usr/bin/env python3
"""
Adapter integration tests — the codex adapter managed by the router.

Covers the pieces added for `llm-router adapter run|stop|status` and the
dashboard's Adapters tab:

  * config parsing of the optional `adapters:` section (defaults, overrides,
    validation errors) and the built-in adapter registry — codex is available
    WITHOUT a config section; a config entry overrides its defaults, and a
    config entry for a non-builtin name is honoured too;
  * set_adapter_enabled — the atomic single-key writer shared by the CLI and
    the dashboard toggle: preserves the rest of the document, validates with
    load_config before committing, keeps a .bak, and refuses to commit a config
    that won't load (leaving the original untouched);
  * the AdapterManager lifecycle against the REAL vendored codex adapter on an
    isolated 18xxx port: start (spawn + health), stop (owned -> killed),
    adopt-external (a process already on the port is reported, NEVER killed),
    shutdown (stops owned only), and reconcile (the boot-autostart / toggle
    path: enabled+stopped -> start, disabled+owned -> stop, launch-config
    change -> restart);
  * an end-to-end router-admin integration test: a test router started with the
    adapter enabled autostarts it on boot, and the /admin/adapters start/stop
    routes act on it (unknown adapter -> 400).

Isolated 18xxx ports only. Never touches the real router (:8787), the live
launchd codex adapter (:8790), or the splash/llama servers (:8080/:8081).
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import httpx
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))          # tests/
# Make any `python3 ...` model commands in a config resolve to THIS interpreter.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
PY = sys.executable

from llm_router.config import RouterConfig, AdapterSpec, load_config, set_adapter_enabled, set_adapter_options
from llm_router.adapter_manager import (
    AdapterManager, AdapterNotReady, BUILTIN_ADAPTERS,
    _module_exists, _bundled_config_path,
)

ADAPTER_PORT = 18790      # isolated test port — NOT the live launchd adapter's 8790
ROUTER_PORT = 18787       # fake upstream port handed to the adapter
ROUTER_ADMIN_PORT = 18788 # test router port for the integration test

PASSED = 0
FAILED = 0


def check(cond, label, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"PASS: {label}")
    else:
        FAILED += 1
        print(f"FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def free_port(port: int) -> None:
    """Kill any leftover adapter bound to `port` (previous run / stray)."""
    subprocess.run(["pkill", "-f", f"llm_router.adapters.codex.*--port {port}\\b"],
                   capture_output=True)
    time.sleep(0.3)


def wait_health(port: int, tries: int = 60, delay: float = 0.25) -> bool:
    """True once http://127.0.0.1:<port>/health answers 200 (router or adapter)."""
    for _ in range(tries):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(delay)
    return False


def kill_tree(p) -> None:
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        p.wait(timeout=6)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass


def make_cfg(tmp: str) -> RouterConfig:
    """A RouterConfig with the codex adapter on the isolated test port."""
    cfg = RouterConfig(
        host="127.0.0.1", port=ROUTER_PORT,
        adapters={"codex": AdapterSpec(name="codex", enabled=False,
                                       port=ADAPTER_PORT, listen="127.0.0.1")},
    )
    cfg.log_dir = tmp
    cfg.base_dir = tmp
    cfg.source = ""
    cfg.shutdown_grace = 5.0
    return cfg


def codex_of(am: AdapterManager) -> dict:
    for a in am.status()["adapters"]:
        if a["name"] == "codex":
            return a
    return {}


def base_cfg(adapters=None) -> dict:
    """A minimal VALID config dict; `adapters` omitted when None."""
    d = {
        "router": {"host": "127.0.0.1", "port": ROUTER_PORT, "default_model": "m1"},
        "models": [{"name": "m1", "upstream_model": "m1", "context_length": 131072,
                    "command": "python3 mock_llm.py --host 127.0.0.1 --port 18080 --model m1"}],
    }
    if adapters is not None:
        d["adapters"] = adapters
    return d


def write_cfg(path: str, d: dict) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)


# --------------------------------------------------------------- unit tests
def test_config_parse(tmp):
    p = os.path.join(tmp, "cfg_ok.yaml")
    write_cfg(p, base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT,
                                     "listen": "127.0.0.1"}}))
    cfg = load_config(p)
    a = cfg.adapters.get("codex")
    check(a is not None, "config: adapters section parsed into AdapterSpec")
    check(a is not None and a.enabled is True, "config: enabled flag parsed", str(a))
    check(a is not None and a.port == ADAPTER_PORT, "config: port parsed", str(a))
    check(a is not None and a.listen == "127.0.0.1", "config: listen parsed", str(a))
    check(a is not None and a.config is None, "config: config defaults to bundled (None)", str(a))

    # defaults when only the name is given
    p_d = os.path.join(tmp, "cfg_defaults.yaml")
    write_cfg(p_d, base_cfg({"codex": {}}))
    ad = load_config(p_d).adapters.get("codex")
    check(ad is not None and ad.port == ROUTER_PORT + 3,
          "config: adapter port defaults to router port + offset", str(ad))
    check(ad is not None and ad.listen == "0.0.0.0", "config: adapter listen defaults to 0.0.0.0", str(ad))
    check(ad is not None and ad.enabled is False, "config: adapter enabled defaults to False", str(ad))

    # no adapters section -> empty dict, but the built-in codex is still available
    p_none = os.path.join(tmp, "cfg_none.yaml")
    write_cfg(p_none, base_cfg(None))
    cfg_none = load_config(p_none)
    check(cfg_none.adapters == {}, "config: missing adapters section -> empty dict")
    check("codex" in AdapterManager(cfg_none).available_specs(),
          "registry: built-in codex available without a config section")

    # invalid port (non-numeric) -> ValueError
    p_bad = os.path.join(tmp, "cfg_bad_port.yaml")
    write_cfg(p_bad, base_cfg({"codex": {"port": "not-an-int"}}))
    try:
        load_config(p_bad)
        check(False, "config: non-numeric adapter port rejected")
    except ValueError:
        check(True, "config: non-numeric adapter port rejected")

    # non-positive port -> ValueError
    p_neg = os.path.join(tmp, "cfg_neg_port.yaml")
    write_cfg(p_neg, base_cfg({"codex": {"port": 0}}))
    try:
        load_config(p_neg)
        check(False, "config: zero adapter port rejected")
    except ValueError:
        check(True, "config: zero adapter port rejected")

    # adapters section that is not a mapping -> ValueError
    p_list = os.path.join(tmp, "cfg_list.yaml")
    write_cfg(p_list, base_cfg(["codex"]))
    try:
        load_config(p_list)
        check(False, "config: non-mapping adapters section rejected")
    except ValueError:
        check(True, "config: non-mapping adapters section rejected")


def test_set_adapter_enabled(tmp):
    # 1. flip an existing entry, preserve the rest, keep a .bak
    p = os.path.join(tmp, "cfg_toggle.yaml")
    write_cfg(p, base_cfg({"codex": {"enabled": False, "port": ADAPTER_PORT}}))
    r = set_adapter_enabled(p, "codex", True)
    check(r.get("ok") is True, "set_adapter_enabled: enable returns ok", str(r))
    after = yaml.safe_load(open(p))
    check(after["adapters"]["codex"]["enabled"] is True, "set_adapter_enabled: enabled flipped True")
    check(after["adapters"]["codex"]["port"] == ADAPTER_PORT, "set_adapter_enabled: port preserved")
    check(after["router"]["default_model"] == "m1", "set_adapter_enabled: router preserved")
    check(len(after["models"]) == 1, "set_adapter_enabled: models preserved")
    check(os.path.exists(p + ".bak"), "set_adapter_enabled: .bak backup created")
    check(not os.path.exists(p + ".tmp"), "set_adapter_enabled: no .tmp left behind")
    try:
        load_config(p)
        valid = True
    except Exception:
        valid = False
    check(valid, "set_adapter_enabled: written config still loads")

    # 2. creates the entry when the config has no adapters section at all
    p2 = os.path.join(tmp, "cfg_create.yaml")
    write_cfg(p2, base_cfg(None))
    r2 = set_adapter_enabled(p2, "codex", True)
    check(r2.get("ok") is True, "set_adapter_enabled: creates entry when absent", str(r2))
    after2 = yaml.safe_load(open(p2))
    check(after2.get("adapters", {}).get("codex", {}).get("enabled") is True,
          "set_adapter_enabled: new adapter entry written")

    # 3. refuses to commit a config that won't validate (original untouched)
    p3 = os.path.join(tmp, "cfg_invalid.yaml")
    bad = base_cfg({"codex": {"enabled": False}})
    bad["router"]["default_model"] = "does-not-exist"   # load_config would reject
    write_cfg(p3, bad)
    before = open(p3).read()
    r3 = set_adapter_enabled(p3, "codex", True)
    check(r3.get("ok") is False, "set_adapter_enabled: invalid config rejected", str(r3))
    check(open(p3).read() == before, "set_adapter_enabled: original untouched on rejection")
    check(not os.path.exists(p3 + ".tmp"), "set_adapter_enabled: no .tmp left on rejection")


def test_set_adapter_options(tmp):
    """The generalized writer behind `adapter run --host/--port` and the
    dashboard bind inputs: set enabled/port/listen, preserve everything else."""
    # 1. set all three at once, preserve the rest, keep a .bak
    p = os.path.join(tmp, "opts_all.yaml")
    write_cfg(p, base_cfg({"codex": {"enabled": False, "port": ADAPTER_PORT,
                                     "listen": "127.0.0.1"}}))
    r = set_adapter_options(p, "codex", enabled=True, port=ADAPTER_PORT + 5,
                            listen="0.0.0.0")
    check(r.get("ok") is True, "set_adapter_options: ok", str(r))
    after = yaml.safe_load(open(p))
    c = after["adapters"]["codex"]
    check(c["enabled"] is True, "set_adapter_options: enabled set")
    check(c["port"] == ADAPTER_PORT + 5, "set_adapter_options: port set")
    check(c["listen"] == "0.0.0.0", "set_adapter_options: listen set")
    check(after["router"]["default_model"] == "m1", "set_adapter_options: router preserved")
    check(len(after["models"]) == 1, "set_adapter_options: models preserved")
    check(os.path.exists(p + ".bak"), "set_adapter_options: .bak created")
    check(not os.path.exists(p + ".tmp"), "set_adapter_options: no .tmp left")
    try:
        load_config(p)
        valid = True
    except Exception:
        valid = False
    check(valid, "set_adapter_options: written config still loads")

    # 2. partial update: only the port changes, the other keys are preserved
    p2 = os.path.join(tmp, "opts_partial.yaml")
    write_cfg(p2, base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT,
                                      "listen": "127.0.0.1"}}))
    r2 = set_adapter_options(p2, "codex", port=ADAPTER_PORT + 7)
    check(r2.get("ok") is True, "set_adapter_options: partial update ok", str(r2))
    c2 = yaml.safe_load(open(p2))["adapters"]["codex"]
    check(c2["port"] == ADAPTER_PORT + 7, "set_adapter_options: partial port changed")
    check(c2["enabled"] is True, "set_adapter_options: partial enabled preserved")
    check(c2["listen"] == "127.0.0.1", "set_adapter_options: partial listen preserved")

    # 3. creates the entry when the config has no adapters section
    p3 = os.path.join(tmp, "opts_create.yaml")
    write_cfg(p3, base_cfg(None))
    r3 = set_adapter_options(p3, "codex", enabled=True, port=18799)
    check(r3.get("ok") is True, "set_adapter_options: creates entry when absent", str(r3))
    c3 = yaml.safe_load(open(p3))["adapters"]["codex"]
    check(c3.get("enabled") is True and c3.get("port") == 18799,
          "set_adapter_options: new entry written")

    # 4. invalid port rejected (original untouched, no .tmp)
    p4 = os.path.join(tmp, "opts_bad.yaml")
    write_cfg(p4, base_cfg({"codex": {"enabled": False}}))
    before = open(p4).read()
    r4 = set_adapter_options(p4, "codex", port=0)
    check(r4.get("ok") is False, "set_adapter_options: port=0 rejected", str(r4))
    check(open(p4).read() == before, "set_adapter_options: original untouched on rejection")
    check(not os.path.exists(p4 + ".tmp"), "set_adapter_options: no .tmp on rejection")

    # 5. no fields -> error (nothing to write)
    p5 = os.path.join(tmp, "opts_noop.yaml")
    write_cfg(p5, base_cfg({"codex": {"enabled": False}}))
    r5 = set_adapter_options(p5, "codex")
    check(r5.get("ok") is False, "set_adapter_options: no fields -> error", str(r5))


def test_registry_status(tmp):
    cfg = make_cfg(tmp)
    am = AdapterManager(cfg)
    specs = am.available_specs()
    check("codex" in specs, "registry: codex in available_specs")
    check(specs.get("codex") is not None and specs["codex"].port == ADAPTER_PORT,
          "registry: config override port used", str(specs.get("codex")))
    check("codex" in BUILTIN_ADAPTERS, "registry: codex is a built-in")
    check(_module_exists("codex"), "registry: codex module file exists")
    check(os.path.exists(_bundled_config_path("codex")), "registry: bundled codex config exists")

    st = am.status()
    check(isinstance(st.get("adapters"), list), "status: shape has an adapters list")
    c = codex_of(am)
    check(c.get("running") is False, "status: codex not running initially")
    check(c.get("enabled") is False, "status: codex disabled initially (from cfg)")
    check(c.get("managed") is False, "status: codex not managed initially")
    check(c.get("external") is False, "status: codex not external initially")
    check(c.get("builtin") is True, "status: codex marked builtin")
    check(c.get("port") == ADAPTER_PORT and c.get("listen") == "127.0.0.1",
          "status: codex port/listen reported")
    check(all(k in c for k in ("state", "pid", "log_path")),
          "status: codex has state/pid/log_path")

    # a custom (non-builtin) config adapter is honoured in the list
    cfg3 = make_cfg(tmp)
    cfg3.adapters["myadapter"] = AdapterSpec(name="myadapter", port=18791)
    am3 = AdapterManager(cfg3)
    check("myadapter" in am3.available_specs(), "registry: custom config adapter listed")
    check(any(x["name"] == "myadapter" for x in am3.status()["adapters"]),
          "status: custom config adapter listed")


# ----------------------------------------------------- lifecycle (real adapter)
async def test_lifecycle(tmp):
    free_port(ADAPTER_PORT)
    cfg = make_cfg(tmp)
    am = AdapterManager(cfg)
    ext = None
    try:
        # --- start: spawn + health ---
        try:
            await am.start("codex")
            check(True, "lifecycle: start codex raises no AdapterNotReady")
        except AdapterNotReady as e:
            check(False, "lifecycle: start codex", str(e))
        check(wait_health(ADAPTER_PORT), "lifecycle: adapter /health answers after start")
        c = codex_of(am)
        check(c.get("running") is True, "lifecycle: codex running after start", str(c))
        check(c.get("managed") is True, "lifecycle: codex is router-managed (owned)", str(c))
        check(c.get("external") is False, "lifecycle: codex not external (we spawned it)", str(c))
        check(isinstance(c.get("pid"), int), "lifecycle: codex has a pid", str(c.get("pid")))
        check(os.path.exists(am._adapter_log_path("codex")), "lifecycle: adapter log written")

        # --- stop: owned -> killed ---
        stopped = await am.stop("codex")
        check(stopped is True, "lifecycle: stop owned adapter returns True")
        check(not wait_health(ADAPTER_PORT, tries=10), "lifecycle: /health gone after stop")
        c = codex_of(am)
        check(c.get("running") is False, "lifecycle: codex stopped", str(c))
        check(c.get("managed") is False, "lifecycle: codex no longer managed after stop", str(c))

        # --- adopt-external: a process already on the port is adopted, never killed ---
        free_port(ADAPTER_PORT)
        log = open(os.path.join(tmp, "ext_adapter.log"), "wb")
        ext = subprocess.Popen(
            [PY, "-m", "llm_router.adapters.codex", "--config", _bundled_config_path("codex"),
             "--host", "127.0.0.1", "--port", str(ADAPTER_PORT),
             "--upstream", "http://127.0.0.1:1/v1"],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=tmp)
        check(wait_health(ADAPTER_PORT), "lifecycle: external adapter came up on the port")
        try:
            await am.start("codex")
            check(True, "lifecycle: start adopts the external adapter (no error)")
        except AdapterNotReady as e:
            check(False, "lifecycle: start adopts external", str(e))
        c = codex_of(am)
        check(c.get("running") is True, "lifecycle: adopted codex reported running", str(c))
        check(c.get("external") is True, "lifecycle: adopted codex is external", str(c))
        check(c.get("managed") is False, "lifecycle: adopted codex NOT router-managed", str(c))
        check(c.get("pid") is None, "lifecycle: adopted pid is None (router didn't spawn it)",
              str(c.get("pid")))
        # stop must NOT kill the external process
        stopped = await am.stop("codex")
        check(stopped is False, "lifecycle: stop on external returns False (not owned)")
        check(wait_health(ADAPTER_PORT, tries=10), "lifecycle: external STILL running after manager stop")
        check(ext.poll() is None, "lifecycle: external process still alive after manager stop")
    finally:
        if ext is not None:
            kill_tree(ext)
        await am.shutdown()
        free_port(ADAPTER_PORT)


async def test_reconcile(tmp):
    free_port(ADAPTER_PORT)
    cfg = make_cfg(tmp)      # enabled=False
    am = AdapterManager(cfg)
    try:
        # disabled + stopped -> reconcile leaves it stopped (no autostart)
        await am.reconcile()
        check(codex_of(am).get("running") is False, "reconcile: disabled adapter not autostarted")

        # enable -> reconcile starts it (the boot-autostart / toggle-on path)
        cfg.adapters["codex"].enabled = True
        await am.reconcile()
        check(wait_health(ADAPTER_PORT), "reconcile: enabling + reconcile autostarts the adapter")
        c = codex_of(am)
        check(c.get("running") is True and c.get("managed") is True,
              "reconcile: adapter running+managed after enable", str(c))

        # disable -> reconcile stops the owned adapter (the toggle-off path)
        cfg.adapters["codex"].enabled = False
        await am.reconcile()
        check(not wait_health(ADAPTER_PORT, tries=10), "reconcile: disabling + reconcile stops the adapter")
        check(codex_of(am).get("running") is False, "reconcile: adapter stopped after disable",
              str(codex_of(am)))

        # re-enable, then change the launch config -> owned adapter is restarted
        cfg.adapters["codex"].enabled = True
        await am.reconcile()
        check(wait_health(ADAPTER_PORT), "reconcile: re-enabled adapter started again")
        old_pid = codex_of(am).get("pid")
        cfg.adapters["codex"].port = ADAPTER_PORT + 1
        await am.reconcile()
        check(not wait_health(ADAPTER_PORT, tries=6), "reconcile: old port freed after launch-config change")
        check(wait_health(ADAPTER_PORT + 1, tries=20), "reconcile: adapter restarted on the new port")
        new_pid = codex_of(am).get("pid")
        check(old_pid != new_pid, "reconcile: launch-config change restarted the process",
              f"{old_pid} vs {new_pid}")
    finally:
        await am.shutdown()
        free_port(ADAPTER_PORT)
        free_port(ADAPTER_PORT + 1)


# ------------------------------------------------- bind-address override (real adapter)
async def test_bind_override(tmp):
    """`start(name, port=X)` moves an OWNED adapter onto X (and status reports
    the live address); an adopted-EXTERNAL adapter is never moved or
    double-spawned by a bind override."""
    NEW_PORT = ADAPTER_PORT + 2
    free_port(ADAPTER_PORT)
    free_port(NEW_PORT)
    cfg = make_cfg(tmp)
    am = AdapterManager(cfg)
    ext = None
    try:
        # --- owned adapter: a port override restarts it onto the new port ---
        await am.start("codex")
        check(wait_health(ADAPTER_PORT), "bind-override: adapter up on configured port")
        old_pid = codex_of(am).get("pid")
        await am.start("codex", port=NEW_PORT)
        check(wait_health(NEW_PORT), "bind-override: adapter up on override port")
        check(not wait_health(ADAPTER_PORT, tries=6), "bind-override: old port freed")
        new_pid = codex_of(am).get("pid")
        check(old_pid != new_pid, "bind-override: process restarted (new pid)")
        c = codex_of(am)
        check(c.get("port") == NEW_PORT,
              "bind-override: status reports the live (override) port", str(c))
        check(c.get("managed") is True, "bind-override: still router-managed after move")
        await am.stop("codex")

        # --- external adapter: a bind override must NOT move it or spawn a copy ---
        log = open(os.path.join(tmp, "ext_bind.log"), "wb")
        ext = subprocess.Popen(
            [PY, "-m", "llm_router.adapters.codex", "--config", _bundled_config_path("codex"),
             "--host", "127.0.0.1", "--port", str(ADAPTER_PORT),
             "--upstream", "http://127.0.0.1:1/v1"],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=tmp)
        check(wait_health(ADAPTER_PORT), "bind-override: external adapter came up")
        await am.start("codex")                    # adopt the external adapter
        check(codex_of(am).get("external") is True, "bind-override: adopted external")
        await am.start("codex", port=NEW_PORT)     # override on external -> no move, no spawn
        check(wait_health(ADAPTER_PORT, tries=6),
              "bind-override: external STILL on its own port")
        check(not wait_health(NEW_PORT, tries=6),
              "bind-override: override did NOT spawn a second adapter")
        c = codex_of(am)
        check(c.get("external") is True and c.get("managed") is False,
              "bind-override: external stays external after override", str(c))
        check(ext.poll() is None, "bind-override: external process still alive")
    finally:
        if ext is not None:
            kill_tree(ext)
        await am.shutdown()
        free_port(ADAPTER_PORT)
        free_port(NEW_PORT)


def test_mapping(tmp):
    """Model-mapping overrides: set_adapter_options persists models/default_model,
    load_config parses them, and AdapterManager._render_config merges the override
    into the bundled config and writes a MANAGED file (the bundled config is never
    modified; with no overrides the render is the bundled path itself)."""
    # --- set_adapter_options persists the mapping; load_config parses it ---
    p = os.path.join(tmp, "map_opts.yaml")
    write_cfg(p, base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT,
                                     "listen": "127.0.0.1"}}))
    models = {"gpt-6.3-astra": {"upstream": "Qwen4-35B-A3B:Q4_XL",
                                "description": "Flagship"}}
    res = set_adapter_options(p, "codex", models=models, default_model="gpt-6.3-astra")
    check(res.get("ok") is True, "mapping: set_adapter_options(models) -> ok", str(res))
    a = load_config(p).adapters.get("codex")
    check(a is not None and a.models == models, "mapping: models parsed from config",
          str(a and a.models))
    check(a is not None and a.default_model == "gpt-6.3-astra",
          "mapping: default_model parsed from config", str(a and a.default_model))

    # --- a non-mapping models value is rejected (original left intact) ---
    res = set_adapter_options(p, "codex", models="not-a-dict")
    check(res.get("ok") is False, "mapping: non-mapping models rejected", str(res))
    a = load_config(p).adapters.get("codex")
    check(a is not None and a.models == models,
          "mapping: rejected write left the config intact", str(a and a.models))

    # --- _render_config merges the override into a managed file ---
    cfg = make_cfg(tmp)
    spec = cfg.adapters["codex"]
    spec.models = models
    spec.default_model = "gpt-6.3-astra"
    am = AdapterManager(cfg)
    out = am._render_config(spec)
    check(out == os.path.join(tmp, "adapters", "codex_config.json"),
          "mapping: rendered to the managed path", str(out))
    check(out != _bundled_config_path("codex"),
          "mapping: render never targets the bundled config")
    check(os.path.exists(out), "mapping: rendered file exists")
    with open(out) as f:
        rj = json.load(f)
    check(rj.get("models") == models, "mapping: rendered models = the override",
          str(rj.get("models")))
    check(rj.get("default_model") == "gpt-6.3-astra",
          "mapping: rendered default_model = the override", str(rj.get("default_model")))
    check("upstream" in rj, "mapping: render keeps the base config's other keys")

    # --- no overrides -> the render is the bundled path (no managed file) ---
    check(am._render_config(AdapterSpec(name="codex")) == _bundled_config_path("codex"),
          "mapping: no overrides -> bundled (base) path")


# ------------------------------------------------- router-admin integration
async def test_router_admin(tmp):
    free_port(ADAPTER_PORT)
    cfg_path = os.path.join(tmp, "router_cfg.yaml")
    d = base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT, "listen": "127.0.0.1"}})
    d["router"]["port"] = ROUTER_ADMIN_PORT
    d["router"]["preload"] = False        # no model startup — adapters only
    d["router"]["log_dir"] = tmp
    write_cfg(cfg_path, d)

    rlog = open(os.path.join(tmp, "router.log"), "ab")
    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", cfg_path, "--port", str(ROUTER_ADMIN_PORT)],
        stdout=rlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=ROOT)
    base = f"http://127.0.0.1:{ROUTER_ADMIN_PORT}"
    try:
        check(wait_health(ROUTER_ADMIN_PORT, tries=80), "router-admin: test router came up")

        # the enabled adapter is autostarted on boot (background reconcile task)
        check(wait_health(ADAPTER_PORT, tries=40),
              "router-admin: enabled adapter autostarted on router boot")
        st = httpx.get(base + "/admin/adapters", timeout=5).json()
        c = next((a for a in st.get("adapters", []) if a["name"] == "codex"), {})
        check(c.get("running") is True, "router-admin: codex running (autostarted)", str(c))
        check(c.get("managed") is True, "router-admin: autostarted codex is router-managed", str(c))

        # stop via the admin API
        r = httpx.post(base + "/admin/adapters/codex/stop", timeout=30)
        check(r.status_code == 200, "router-admin: POST stop -> 200", str(r.status_code))
        c = next((a for a in r.json().get("adapters", []) if a["name"] == "codex"), {})
        check(c.get("running") is False, "router-admin: codex stopped via admin API", str(c))
        check(not wait_health(ADAPTER_PORT, tries=10), "router-admin: /health gone after admin stop")

        # start via the admin API
        r = httpx.post(base + "/admin/adapters/codex/start", timeout=30)
        check(r.status_code == 200, "router-admin: POST start -> 200", str(r.status_code))
        check(wait_health(ADAPTER_PORT, tries=40), "router-admin: adapter running after admin start")

        # start with a bind-address override -> the adapter moves to the new port
        NEW_PORT = ADAPTER_PORT + 2
        free_port(NEW_PORT)
        r = httpx.post(base + "/admin/adapters/codex/start",
                       json={"port": NEW_PORT, "host": "127.0.0.1"}, timeout=30)
        check(r.status_code == 200, "router-admin: POST start with bind override -> 200",
              str(r.status_code))
        check(wait_health(NEW_PORT, tries=40), "router-admin: adapter bound to override port")
        c = next((a for a in r.json().get("adapters", []) if a["name"] == "codex"), {})
        check(c.get("port") == NEW_PORT, "router-admin: status reports override port", str(c))
        check(not wait_health(ADAPTER_PORT, tries=6),
              "router-admin: old port freed after bind change")
        free_port(NEW_PORT)

        # unknown adapter -> 400 (with the available list)
        r = httpx.post(base + "/admin/adapters/nope/start", timeout=10)
        check(r.status_code == 400, "router-admin: unknown adapter -> 400", str(r.status_code))
        check("codex" in (r.json().get("available") or []),
              "router-admin: 400 lists available adapters")
    finally:
        kill_tree(router)
        rlog.close()
        free_port(ADAPTER_PORT)


async def test_mapping_admin(tmp):
    """GET/POST /admin/adapters/{name}/mapping end-to-end: GET returns the
    effective mapping; POST persists an override to config.yaml, live-reloads,
    and restarts the adapter onto it (the rendered managed config + a follow-up
    GET reflect it; the process is restarted onto the new mapping)."""
    free_port(ADAPTER_PORT)
    cfg_path = os.path.join(tmp, "map_router_cfg.yaml")
    d = base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT, "listen": "127.0.0.1"}})
    d["router"]["port"] = ROUTER_ADMIN_PORT
    d["router"]["preload"] = False        # no model startup — adapters only
    d["router"]["log_dir"] = tmp
    write_cfg(cfg_path, d)

    rlog = open(os.path.join(tmp, "map_router.log"), "ab")
    router = subprocess.Popen(
        [PY, "-m", "llm_router", "serve", "--config", cfg_path, "--port", str(ROUTER_ADMIN_PORT)],
        stdout=rlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True, cwd=ROOT)
    base = f"http://127.0.0.1:{ROUTER_ADMIN_PORT}"

    def codex_of_admin():
        st = httpx.get(base + "/admin/adapters", timeout=5).json()
        return next((a for a in st.get("adapters", []) if a["name"] == "codex"), {})

    try:
        check(wait_health(ROUTER_ADMIN_PORT, tries=80), "mapping-admin: test router came up")
        check(wait_health(ADAPTER_PORT, tries=40), "mapping-admin: adapter autostarted")

        # GET mapping -> the bundled config's models + default_model
        r = httpx.get(base + "/admin/adapters/codex/mapping", timeout=10)
        check(r.status_code == 200, "mapping-admin: GET mapping -> 200", str(r.status_code))
        m = r.json()
        check(m.get("ok") is True, "mapping-admin: GET mapping ok", str(m))
        check(isinstance(m.get("models"), dict) and bool(m["models"]),
              "mapping-admin: GET mapping returns the bundled models", str(m))
        check(bool(m.get("default_model")),
              "mapping-admin: GET mapping returns default_model", str(m))

        old_pid = codex_of_admin().get("pid")

        # POST a new mapping -> persisted + adapter restarted onto it
        new_models = {"gpt-test-alias": {"upstream": "Qwen4-35B-A3B:Q4_XL",
                                         "description": "test mask"}}
        r = httpx.post(base + "/admin/adapters/codex/mapping",
                       json={"models": new_models, "default_model": "gpt-test-alias"},
                       timeout=60)
        check(r.status_code == 200, "mapping-admin: POST mapping -> 200", str(r.status_code))

        # persisted to config.yaml
        a2 = load_config(cfg_path).adapters.get("codex")
        check(a2 is not None and a2.models == new_models,
              "mapping-admin: POST persisted models to config.yaml", str(a2 and a2.models))
        check(a2 is not None and a2.default_model == "gpt-test-alias",
              "mapping-admin: POST persisted default_model", str(a2 and a2.default_model))

        # GET mapping now reflects the override
        m = httpx.get(base + "/admin/adapters/codex/mapping", timeout=10).json()
        check(m.get("models") == new_models,
              "mapping-admin: GET mapping reflects the override", str(m))
        check(m.get("default_model") == "gpt-test-alias",
              "mapping-admin: GET mapping default reflects the override", str(m))

        # the rendered managed config exists + carries the mapping
        rendered = os.path.join(tmp, "adapters", "codex_config.json")
        check(os.path.exists(rendered),
              "mapping-admin: rendered config written on restart", rendered)
        if os.path.exists(rendered):
            with open(rendered) as f:
                rj = json.load(f)
            check(rj.get("models") == new_models,
                  "mapping-admin: rendered config carries the mapping", str(rj.get("models")))

        # adapter restarted onto the new mapping and is healthy
        check(wait_health(ADAPTER_PORT, tries=40),
              "mapping-admin: adapter healthy after mapping change")
        new_pid = codex_of_admin().get("pid")
        check(new_pid is not None and new_pid != old_pid,
              "mapping-admin: adapter process restarted (new pid)",
              f"{old_pid} -> {new_pid}")

        # unknown adapter -> 400 (GET and POST)
        check(httpx.get(base + "/admin/adapters/nope/mapping", timeout=10).status_code == 400,
              "mapping-admin: unknown adapter GET -> 400")
        check(httpx.post(base + "/admin/adapters/nope/mapping", json={"models": {}},
                         timeout=10).status_code == 400,
              "mapping-admin: unknown adapter POST -> 400")
    finally:
        kill_tree(router)
        rlog.close()
        free_port(ADAPTER_PORT)


def test_sync_from_disk(tmp):
    # The dashboard persists `enabled` to config.yaml BEFORE calling
    # /start|/stop; the manager's in-memory snapshot must pick that up
    # immediately (sync_adapters_from_disk), else status() reports the
    # pre-toggle flag until the config watcher's debounce fires (~20s).
    cfg_path = os.path.join(tmp, "sync_config.yaml")
    write_cfg(cfg_path, base_cfg({"codex": {"enabled": True, "port": ADAPTER_PORT}}))
    mgr = AdapterManager(load_config(cfg_path))
    check(mgr.cfg.adapters["codex"].enabled is True, "sync: baseline enabled=true")
    set_adapter_enabled(cfg_path, "codex", False)   # the dashboard's write
    check(load_config(cfg_path).adapters["codex"].enabled is False,
          "sync: on-disk flip visible to a fresh load")
    mgr.sync_adapters_from_disk()
    check(mgr.cfg.adapters["codex"].enabled is False,
          "sync: in-memory snapshot follows the on-disk flip",
          str(mgr.cfg.adapters["codex"].enabled))
    st = mgr.status()
    lst = st["adapters"] if isinstance(st, dict) and "adapters" in st else st
    ent = next(a for a in lst if a.get("name") == "codex")
    check(ent.get("enabled") is False,
          "sync: status() reports the fresh enabled flag", str(ent))
    # a corrupt config file must not blow up the sync or clobber the snapshot
    with open(cfg_path, "w") as f:
        f.write("adapters: [oops\n")
    mgr.sync_adapters_from_disk()
    check(mgr.cfg.adapters["codex"].enabled is False,
          "sync: unreadable config keeps the previous snapshot")


def test_instance_port_derivation(tmp):
    """Multiple router instances on one host must not share an adapter port.

    The default adapter port is derived from the router's own port
    (router.port + ADAPTER_PORT_OFFSET) in BOTH the config-override path and
    the built-in registry path; an explicit ``port:`` always wins. Adapter log
    files are per-instance too (shared log_dir would interleave them).
    """
    from llm_router.config import ADAPTER_PORT_OFFSET

    other = ROUTER_PORT + 1
    p = os.path.join(tmp, "cfg_instance.yaml")
    d = base_cfg({"codex": {}})
    d["router"]["port"] = other
    write_cfg(p, d)
    cfg = load_config(p)
    check(cfg.adapters["codex"].port == other + ADAPTER_PORT_OFFSET,
          "ports: config entry without port derives router port + offset",
          str(cfg.adapters["codex"]))

    # built-in registry path (no adapters section at all) derives too
    p_none = os.path.join(tmp, "cfg_instance_none.yaml")
    d2 = base_cfg(None)
    d2["router"]["port"] = other
    write_cfg(p_none, d2)
    mgr = AdapterManager(load_config(p_none))
    check(mgr.available_specs()["codex"].port == other + ADAPTER_PORT_OFFSET,
          "ports: built-in spec without config derives router port + offset",
          str(mgr.available_specs()["codex"]))

    # explicit port still wins over the derived default
    p_exp = os.path.join(tmp, "cfg_instance_explicit.yaml")
    d3 = base_cfg({"codex": {"port": 19999}})
    d3["router"]["port"] = other
    write_cfg(p_exp, d3)
    check(load_config(p_exp).adapters["codex"].port == 19999,
          "ports: explicit port overrides the derived default")

    # adapter logs are per-instance so a shared log_dir cannot interleave them
    mgr2 = AdapterManager(cfg)
    check(mgr2._adapter_log_path("codex").endswith(f"adapter-codex-{other}.log"),
          "ports: adapter log file carries the router port",
          mgr2._adapter_log_path("codex"))


async def main():
    with tempfile.TemporaryDirectory(prefix="adapter_test_") as tmp:
        test_config_parse(tmp)
        test_instance_port_derivation(tmp)
        test_set_adapter_enabled(tmp)
        test_set_adapter_options(tmp)
        test_mapping(tmp)
        test_registry_status(tmp)
        test_sync_from_disk(tmp)
        await test_lifecycle(tmp)
        await test_reconcile(tmp)
        await test_bind_override(tmp)
        await test_router_admin(tmp)
        await test_mapping_admin(tmp)
    print(f"\n=== {PASSED} passed, {FAILED} failed ===")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    asyncio.run(main())