<div align="center">

# llm-router

**One OpenAI-compatible endpoint for every local model you run — hot-swapping between them so only one big model lives in RAM at a time.**

[![CI](https://github.com/Ninzalo/llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninzalo/llm-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![OpenAI-compatible](https://img.shields.io/badge/API-OpenAI--compatible-10a37f.svg)](#api)

A lightweight **router + lifecycle manager** for local LLM backends. Point any
OpenAI-compatible client at a single URL; llm-router decides which model is
*actually* running — starting, stopping, and switching between your chat and
embedding models on demand, and keeping exactly one memory-hungry model loaded
so your machine stays responsive.

</div>

---

## Why llm-router?

Running several local models is easy right up until they collide. A 27B chat
model and an embedding server can each be fine on their own — together they
thrash your RAM, and nothing orchestrates *which* one should be awake.
llm-router is the missing layer:

- **Memory-safe model switching.** One large chat model is loaded at a time.
  Switching to a different chat model *stops the current one first*, then
  waits for it to exit and free its memory before the new one loads — so you
  never hold two big models in RAM at once. Embedding servers are exempt:
  small, autostarted on boot, and never stopped by a chat switch.
- **A drop-in OpenAI endpoint.** Clients speak plain OpenAI protocol against
  `http://127.0.0.1:8787/v1`. No SDKs, no glue code — just point `base_url` at
  it (Hermes, OpenWebUI, Continue, anything OpenAI-compatible).
- **Owns *or* adopts — your call.** llm-router can launch and supervise a model
  itself, or adopt a server you started elsewhere (a `launchd`/`systemd` unit,
  another terminal). Adopted models are never stopped by the router.
- **Live config reload.** Add, edit, or remove a model in `config.yaml` (or via
  the dashboard) and the router picks it up on the next poll — no router
  restart, no dropped connections. `/v1/models` reflects the change
  immediately. Change a running model's startup `command` or `env` and the
  router **restarts that model safely in place**: in-flight requests drain
  first, the old process is confirmed exited before the new one loads, and a
  model it didn't start is never touched.
- **A real web dashboard.** Manage instances and models, switch the active one,
  and edit config from the browser — no terminal required.
- **Shuts down cleanly, every time.** Owned backends are torn down on `Ctrl-C`,
  `SIGTERM`, and even `SIGKILL`, with orphaned children reaped. No zombie
  servers hogging your GPU/RAM after you're done.

## How it works

```
        your clients  (Hermes · OpenWebUI · Continue · any OpenAI client)
                              │
                              │  OpenAI protocol
                              │  /v1/chat/completions · /v1/models · /v1/embeddings
                              ▼
                 ┌────────────────────────────┐
                 │         llm-router         │   one endpoint · 127.0.0.1:8787
                 │   routes · switches · owns │
                 └──────────────┬─────────────┘
              owns / adopts     │
        ┌───────────────────────┴───────────────────────┐
        ▼                                                ▼
 ┌────────────────┐                            ┌────────────────────┐
 │  splash :8080  │   ← chat model             │   llama.cpp :8081  │  ← embedding model
 │  loaded on     │     ONE in RAM at a time   │   (separate, small)│
 │  demand        │     (memory-safe switch)   │   autostart+coexists│
 └────────────────┘                            └────────────────────┘
```

The router is a thin proxy with a brain: it forwards OpenAI traffic to whichever
backend is active, rewrites the model id per request, and manages the
*lifecycle* of the backends it owns. Runtime state (pids and logs) lives in
`~/.config/llm-router/` (override: `$LLM_ROUTER_STATE_DIR`), so `stop` and
`watch` work from any directory. Your `config.yaml` stays the single source of
truth for which models exist.

## Quickstart

### 1. Install

```bash
curl -fsSL https://raw.githubusercontent.com/Ninzalo/llm-router/main/install.sh | bash
```

The installer clones the repo to `~/llm-router`, creates a virtualenv, installs
the `llm-router` command, symlinks it onto your `PATH` (`~/.local/bin`), and
drops a starter `config.yaml`. It's idempotent — re-run it any time to update.

Prefer to do it yourself?

```bash
git clone https://github.com/Ninzalo/llm-router.git && cd llm-router
./install.sh                      # or: python3 -m venv .venv && ./.venv/bin/pip install -e .
```

### 2. Configure

Open the config in your editor and list your models:

```bash
llm-router config       # opens config.yaml in $EDITOR
llm-router check        # validate it — nothing is started
```

A minimal example (a chat model + an embedding model):

```yaml
router:
  host: 127.0.0.1
  port: 8787
  default_model: qwen            # loaded on boot
  preload: true

models:
  - name: qwen                   # the name your client selects
    command: splash serve --model unsloth/Qwen3-8B-GGUF --host 127.0.0.1 --port 8080 --max-context 64000
    context_length: 64000

  - name: embedder
    kind: embedding              # hidden from the picker; autostarted on boot, coexists with chat
    command: llama-server --model qwen3-embedding --host 127.0.0.1 --port 8081
    context_length: 8192
```

### 3. Run

```bash
llm-router run          # background service; the default model loads in the background
llm-router status       # confirm it's up and which model is active
```

### 4. Connect

Point your client at the router:

```
base_url:  http://127.0.0.1:8787/v1
api_key:   (whatever you set as router.api_key — or leave blank if unset)
```

That's it. Select `qwen` in your client's model picker and chat. Switch models
any time with `llm-router switch <name>` or from the dashboard.

## Features

| | |
|---|---|
| **OpenAI-compatible proxy** | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`, `/health` — stream and non-stream, pass-through of `temperature`, `top_p`, `max_tokens`, `stop`, tools, etc. |
| **Memory-safe switching** | Exactly one large chat model in RAM; the previous one is stopped and *confirmed exited* before the next loads. Embedding servers coexist — kinds never stop each other. Concurrent requests can't race a backend switch mid-forward (activation is serialized with the upstream send). |
| **Owned or adopted backends** | Launch + supervise a model, or adopt a server running elsewhere; adopted models are never killed by the router. |
| **Adapters** | Small translation servers the router runs alongside your models. The built-in `codex` adapter exposes the OpenAI `/v1` surface to the Codex desktop app (Responses API) — toggle it from the CLI or dashboard, with per-instance port derivation and model-name masking. |
| **Live config reload** | Config edits (dashboard or hand-edited) apply within seconds — add/remove/edit models with no router restart. Invalid edits are rejected, never crash the router. |
| **Safe restart on command change** | Edit a running model's startup `command`/`env` and the router restarts it in place — in-flight requests drain first, the old process is confirmed exited before the new one loads, adopted/external models are never touched. |
| **Model picker semantics** | Advertises `context_length` (clients require ≥ 64000 to accept a chat model) and injects a sensible `reasoning_effort` when the client omits it. |
| **Chat & embedding kinds** | Embedding models are hidden from the picker but routable by name, **autostarted on boot** (clients often talk straight to their port), and never stopped by chat switching. |
| **Idle auto-stop** | Optionally stop a model after N seconds of log silence; the router restarts it on the next request. |
| **Web dashboard** | Browser UI: Overview (instances, models, pp/tg rates, active adapters), Run-instance form, drag-and-drop config editor, an installed-models page, a download manager, adapter toggles, and live logs — run/stop and switch without a terminal; status tags include transitional starting/stopping states. |
| **Robust shutdown** | Owned backends torn down on `SIGINT`/`SIGTERM`/`SIGKILL`; orphaned process groups reaped. |
| **HF-style naming** | Models are referenced by `repo:tag` (e.g. `unsloth/Qwen3-8B-GGUF:Q4_K_M`); the router maps names to upstream ids. |
| **Installed-model management** | The dashboard's Models page lists every model in the local Hugging Face cache with size and files, and uninstalls one (confirmation-gated, irreversible) — deleting the repo *and* its orphaned shared-blob files, so disk space is really reclaimed. |
| **Model downloads** | `llm-router download` and the dashboard's Download tab fetch a model and stop at the server step (no server left running). A constructor builds the command from an engine (`splash`, `llama.cpp`, `hf` — detected from what's installed) and a model name; host and port are chosen by the backend, and explicit ports are refused if already in use. History is kept and can be cleared. |
| **Quiet by default** | Per-instance and per-model logs go to files; the console stays clean. `llm-router watch` follows them. |
| **Zero-config discovery** | `config.yaml` is auto-resolved (`--config` → `$LLM_ROUTER_CONFIG` → `~/.config/llm-router/` → repo), so the CLI works from any directory. |

## CLI

| Command | What it does |
|---|---|
| `llm-router run` | Start the router as a background service (logs to a file). |
| `llm-router serve` | Run in the foreground (blocking; used by `run`; also for launchd). |
| `llm-router watch` | Follow the router log — add `--llm` for the active model's own log. |
| `llm-router stop` | Stop all router instances (a graceful shutdown stops the active model). |
| `llm-router stop-model <model>` | Stop one model via the running router (the router keeps running). |
| `llm-router switch <model>` | Make a preconfigured model the active one (memory-safe). |
| `llm-router status` | Show status of all running instances (`--port N` for one, `--json`). |
| `llm-router models` | List preconfigured models (name, kind, target, context, reasoning). |
| `llm-router check` | Validate the config and print the resolved specs (no server). |
| `llm-router config` | Open the config in `$EDITOR` (`--print` to just show its path). |
| `llm-router dashboard` | Web dashboard: instances, models, pp/tg rates, config editor, live logs. |
| `llm-router dashboard restart` | Stop the running dashboard and start it again in the background (starts one if none is running). |
| `llm-router update` | Update this checkout to the latest GitHub release (fast-forward; re-installs only if dependencies changed), then restart processes to run the new code. |
| `llm-router adapter list\|run <name>\|stop <name>\|status` | List adapters and their state; start/stop one now (and set its autostart), or show state. The built-in `codex` adapter needs no config. |
| `llm-router download "<command>"` | Download a model: run a download command (e.g. `splash serve --model org/repo:QUANT`) and stop it as soon as its server step begins, so only the download happens. Refuses unsupported engines and explicit ports already in use. |

Global flags: `--config P` / `--path P` (config path), `--host H` / `--port N`
(override the bind), `--preload` / `--no-preload` (force the default model on/off
at boot). Run `llm-router <command> --help` for the full flag set.

## Configuration

The config is a single YAML file, auto-resolved in this order:

```
--config  →  $LLM_ROUTER_CONFIG  →  ~/.config/llm-router/config.yaml  →  <repo>/config.yaml
```

Relative paths in the config (`log_dir`, a model `command`) resolve against the
config file's own directory.

### `router:` — the service

| Key | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | Bind address. Set `0.0.0.0` to expose on the network (**set `api_key` first** — see [Security](#security)). |
| `port` | `8787` | The router's public port. |
| `api_key` | `null` | If non-empty, every `/v1` request must send `Authorization: Bearer *** |
| `default_model` | — | Chat model loaded on boot (a `name` under `models:`; embedding models can't be the default). |
| `preload` | `true` | Start the default model in the background on boot. (Chat only — `kind: embedding` models are always autostarted on boot.) |
| `startup_timeout` | `120` | Seconds to wait for the default model to become ready. |
| `health_interval` | `1` | Seconds between readiness probes. |
| `keep_inactive_stopped` | `true` | Stop the other chat model before a new one loads (memory-safe). Embedding models are excluded — they coexist. |
| `log_dir` | `./logs` | Where per-instance / per-model logs are written. |

### `models:` — the backends

Each entry is one model. The router parses `--host`/`--port` out of `command`
unless you set them explicitly.

| Key | Meaning |
|---|---|
| `name` | The id your client selects (and what `/v1/models` advertises). |
| `upstream_model` | The model id sent to the backend (defaults to `name`). |
| `command` | The full command that starts this model's OpenAI-compatible server. |
| `context_length` | Advertised via `/v1/models`; chat models need ≥ 64000 to be selectable. The dashboard's **Context length** field accepts shorthand (`256K`, `1.5M` — binary units) or plain tokens; the YAML always stores the parsed integer. |
| `kind` | `chat` (default) or `embedding`. |
| `reasoning_effort` | Default reasoning effort, injected when the client omits it. |
| `host` / `port` | Override the bind parsed from `command`. |
| `env` | Extra `KEY=VALUE` environment for the backend process. |
| `idle_stop_seconds` | Auto-stop after N seconds of log silence (router-started models only). |

### `dashboard:` — the web UI

| Key | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | Dashboard bind address (separate from the router). |
| `port` | `8799` | Dashboard port. |
| `browser` | `true` | Auto-open the browser on start. |

### `adapters:` — managed translation servers (optional)

Adapters are small servers the router runs alongside your models as managed
subprocesses. The built-in `codex` adapter exposes the router's OpenAI `/v1`
to the Codex desktop app (which speaks the Responses API) and is always
available with **no config needed** — this section only overrides its settings
and autostart:

```yaml
adapters:
  codex:
    enabled: false          # autostart when the router boots
    port: 8790              # omit to derive per instance: router.port + 3
    listen: 0.0.0.0         # bind address
    default_model: gpt-6.3-astra   # served for unknown client model names
    models:                 # client-facing aliases → real upstream models
      gpt-6.3-astra: Qwen4-35B-A3B:Q4_XL
```

An adapter already running under another supervisor is adopted as external:
reported, but never stopped by the router. Toggle from the CLI
(`llm-router adapter run|stop codex`) or the dashboard's Adapters tab.

A complete annotated template lives in [`config.example.yaml`](config.example.yaml).

## Connecting clients

llm-router speaks the OpenAI protocol, so any OpenAI-compatible client works.
Set the client's base URL to:

```
http://127.0.0.1:8787/v1
```

Two details worth knowing:

- **The model picker.** Clients that let you choose a model read `/v1/models`
  and will refuse to make a *chat* model active unless it advertises
  `context_length ≥ 64000`. llm-router enforces this so the picker only shows
  models that will actually work.
- **Reasoning effort.** If your client doesn't send `reasoning_effort`, the
  router injects the model's configured default, so models that support
  thinking/reasoning behave sensibly out of the box.

If you set `router.api_key`, send it as a Bearer token
(`Authorization: Bearer *** — most clients have an "API key" field for this.

## Web dashboard

```bash
llm-router dashboard           # opens http://127.0.0.1:8799
llm-router dashboard restart   # stop the running one, start it again in the background
```

A single-page UI for running and managing the router from the browser:

- **Overview** — every running instance and its configured models (the active
  one labelled), sorted chat-first then by context length, each with its
  configured context length (shortened, e.g. `256K`), current **and** average
  prompt/generation (pp/tg) rates per instance and per model — averages are
  computed over the last **50** samples. Model status tags show `active` /
  `running` / `stopped`, plus yellow **starting** / **stopping** tags while a
  model is spawning or being torn down. When an adapter is running, an
  **Adapters** table appears under the instance with its base URL. Base URLs
  (router and adapter) are clickable — click to copy, with a confirmation toast.
- **Run instance** — start a new router instance from a form: port, default /
  active model, preload toggle, the LLMs to include (chat first, embeddings
  last), and adapter toggles at the end. Changed adapter toggles are applied to
  the new instance immediately. Every instance card also has **Restart** and
  **Stop** buttons, and each running, router-owned model's row has its own
  **Stop** button (in-flight requests are cut off; models the router didn't
  start are never killed). The dashboard is its own process and never
  auto-starts a router.
- **Config editor** — edit `config.yaml` in the browser with validation; a save
  takes effect immediately — the dashboard pings every running router to
  live-reload on save (the 30 s config watcher remains as a backstop), so no
  router restart is needed and clients like `/model --refresh` see the new
  values on their next request. Editing a running model's `command`/`env`
  safely restarts that model. Model cards can be reordered by drag-and-drop or
  with the ▲/▼ arrows (the end cards' outward arrows are disabled).
- **Models** — every model downloaded into the local Hugging Face cache, with
  size and file count, auto-refreshing every 5 seconds while the tab is open
  (plus a manual Refresh). The trash icon uninstalls a model — after a
  confirmation warning that deletion is irreversible — removing its repo
  directory **and** the shared-blob files only it referenced, so the disk space
  is actually freed.
- **Download** — fetch models without leaving the browser. A constructor picks
  an installed engine (`splash`, `llama.cpp`, `hf`), a model name, and builds
  the command (preview shown live); host and port are chosen by the backend, and
  an explicit command is refused if its engine is unsupported or its `--port` is
  already in use. Downloads stop at the server step, so no server is left
  running; history is listed and can be cleared.
- **Adapters** — per-adapter toggles for the built-in `codex` adapter (start /
  stop now and set autostart), its port, and its model-name masking.
- **Live logs** — watch router and model logs in place.
- **Header** — **Check for updates** asks GitHub whether a newer release
  exists (read-only — `llm-router update` applies it), and **Restart
  dashboard** restarts the web dashboard itself: the page reconnects on the
  new code, which is what you want right after an update (the UI is cached
  at startup). Under launchd it delegates to the supervisor's respawn
  instead of spawning a duplicate.

It runs on its own `dashboard.host:dashboard.port` (separate from the router),
so exposing the router doesn't expose the dashboard.

## API

### OpenAI surface

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | List models (name, context length, kind). |
| `POST /v1/chat/completions` | Chat (stream + non-stream). |
| `POST /v1/completions` | Text completions. |
| `POST /v1/embeddings` | Embeddings (routed to the model named in the request). |
| `GET /health` | Router + active-backend health. |

### Admin / lifecycle API

A small JSON API (used by the CLI and dashboard) for control-plane operations:
`/admin/status`, `/admin/models`, `/admin/active`, `/admin/switch`, and
`/admin/models/{name}/start` / `/admin/models/{name}/stop`. These live off the
`/v1` surface and are not part of the OpenAI protocol. Config changes need no
endpoint — the running router reloads `config.yaml` automatically.

## Process model & safety

llm-router distinguishes two kinds of backends:

- **Owned** — the router launched the process. It supervises it and reaps it
  if it orphans. A chat-model switch stops the previous *chat* model; an
  embedding model is only stopped by an explicit stop or router shutdown.
- **Adopted** — the router detected an existing server on a configured
  `host:port` that it did *not* start (e.g. a `launchd`/`systemd` unit or
  another terminal). It routes to it but **never stops it.**

You can run your embedding server either way: under a service manager (the
router adopts it and never interferes), or router-owned — `kind: embedding`
models are autostarted on boot and coexist with chat models, so clients that
talk straight to the embedding port (honcho, etc.) always find it up.

**Shutdown guarantees.** On `SIGINT`/`SIGTERM`, the router stops the models it
owns and exits. Even on `SIGKILL` (where no handler runs), owned process groups
are torn down and orphaned children reaped, so you don't leave a multi-GB server
running after the router is gone.

## Security

- **By default the router binds to `127.0.0.1`** — only this machine can reach
  it. That's the safe default; leave it that way unless you need network access.
- **Exposing on the network?** Set `router.host: 0.0.0.0` **and** a non-empty
  `router.api_key`. With an empty key there is *no authentication* — anyone on
  the network could use your models. With a key set, every `/v1` request must
  carry `Authorization: Bearer *** (enforced on `/v1/models` and all
  forwarded routes).
- **Clients connect to a real address,** not `0.0.0.0`. `0.0.0.0` is a bind
  address; point clients at your machine's LAN IP or hostname (e.g.
  `http://192.168.1.10:8787/v1`).
- **The dashboard is separate.** It has its own `dashboard.host` (default
  `127.0.0.1`) and is an admin surface that can edit config and start/stop
  processes — keep it on localhost unless you have a specific reason not to.

## Requirements

- **Python 3.12+** (the installer will use a newer one if present).
- **git** and **curl** (for the one-line installer).
- An OpenAI-compatible local backend — [Splash](https://github.com/incoai/splash)
  (Apple silicon), [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (`llama-server`), or anything else that serves `/v1`.
- macOS or Linux.

## Development

```bash
git clone https://github.com/Ninzalo/llm-router.git && cd llm-router
./install.sh                 # editable install into .venv
source .venv/bin/activate

# UI tests (jsdom)
npm install && node tests/ui_test.js

# Backend test suites (hermetic — isolated 18xxx ports, temp state)
python tests/test_idle_stop.py
python tests/test_external_detect.py
python tests/test_live_reload.py
python tests/test_restart_on_command_change.py
python tests/test_forward_gate.py        # concurrent switches on a shared port
python tests/test_installed_models.py    # Models page scan + blob-aware delete
python tests/test_download.py            # download constructor + safety checks
bash tests/run_test.sh                    # core suite
```

The test suites are hermetic by design: they spin up the router on isolated
ports with temporary state and never touch a live instance. CI runs the full
matrix (Python 3.12 + 3.15, Node 20 + 22) on every push and release tag.

## License

[MIT](LICENSE) © 2026 Ninzalo
