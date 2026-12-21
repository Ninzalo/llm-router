#!/usr/bin/env node
/* Functional UI test for llm_router/static/dashboard.html using jsdom.
   Loads the real HTML, stubs window.fetch with canned API data, and
   exercises every feature. Exits 0 if all checks pass, 1 otherwise. */
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const HTML = fs.readFileSync(path.join(__dirname, "..", "llm_router", "static", "dashboard.html"), "utf-8");

let failures = 0, passes = 0;
function check(name, cond) {
  if (cond) { passes++; console.log("  ok  " + name); }
  else { failures++; console.log("FAIL  " + name); }
}

function makeData(running) {
  return {
    instances: running ? {
      default: { port: 18590, path: "/cfg/dash.yaml", running: true },
      instances: [{
        port: 18590, base_url: "http://127.0.0.1:18590", reached: true, pid: 12345,
        sources: ["pidfile"], active: "qwen-local",
        router: { pp_current: 21.5, tg_current: 101.2, pp_avg: 22.1, tg_avg: 99.8 },
        router_recent: [
          { model: "qwen-local", pp: 21.5, tg: 101.2 },
          { model: "qwen-local", pp: 22.1, tg: 99.8 }
        ],
        models: [
          { name: "qwen-local", kind: "chat", external: true, port: 18501, pid: 111, active: true, running: true,
            context_length: 262144,
            llm: { pp_current: 21.5, tg_current: 101.2, pp_avg: 22.1, tg_avg: 99.8 } },
          { name: "embed-local", kind: "embedding", external: true, port: 18502, pid: 222, active: false, running: false,
            context_length: 4096,
            llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } }
        ],
        adapters: [
          { name: "codex", base_url: "http://127.0.0.1:9100", port: 9100, listen: "0.0.0.0",
            running: true, state: null, managed: true, external: false, pid: 4242 }
        ]
      }],
      suggested_port: 18591, version: "0.1"
    } : {
      default: { port: 18590, path: "/cfg/dash.yaml", running: false },
      instances: [], suggested_port: 18591, version: "0.1"
    },
    config: {
      path: "/cfg/dash.yaml", valid: true, errors: [],
      router: { host: "127.0.0.1", port: 18590, api_key: "", default_model: "qwen-local", startup_timeout: 30,
        health_interval: 2, health_path: "/health", log_dir: "/tmp/logs", shutdown_grace: 10,
        keep_inactive_stopped: true, preload: true },
      models: [
        { name: "qwen-local", command: "python mock_llm.py --port 18501", upstream_model: "qwen-local",
          host: "127.0.0.1", port: 18501, startup_timeout: 25, health_path: "/health", context_length: 65536, kind: "chat", env: {}, idle_stop_seconds: 1800 },
        { name: "embed-local", command: "python mock_llm.py --port 18502", port: 18502, kind: "embedding",
          context_length: 8192, env: { FOO: "bar" } }
      ],
      dashboard: { host: "127.0.0.1", port: 18930, browser: false },
      adapters: [
        { name: "codex", enabled: false, builtin: true }
      ],
      raw: "router:\n  port: 18590\n"
    },
    logs: { logs: [
      { id: "router-18590", kind: "router", label: "router :18590", exists: true },
      { id: "llm-18501", kind: "llm", label: "qwen-local (:18501)", exists: true }
    ] },
    adapters: {
      ok: true, port: 18590,
      adapters: [
        { name: "codex", enabled: false, port: 8790, listen: "0.0.0.0",
          running: false, managed: false, external: false, builtin: true,
          state: null, pid: null, log_path: "/tmp/logs/adapter-codex.log" }
      ]
    },
    mapping: {
      ok: true, name: "codex",
      models: {
        "gpt-6.3-astra": { upstream: "Qwen4-35B-A3B:Q4_XL", description: "Flagship" },
        "gpt-5.5": "Qwen3.8-27B:UD-Q4_K_M"
      },
      default_model: "gpt-6.3-astra"
    },
    downloads: {
      ok: true,
      downloads: [
        { id: "dl-1", name: "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
          command: "splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
          state: "running", exit_code: null, pid: 4321, log_path: "/tmp/logs/download-dl-1.log" }
      ]
    },
    models: {
      ok: true,
      cache_dir: "/Users/test/.cache/huggingface/hub",
      models: [
        { repo_id: "unsloth/Qwen3.8-27B-GGUF",
          path: "/Users/test/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF",
          size_bytes: 16384000, files: 3 },
        { repo_id: "Qwen/Qwen3-Embedding-0.6B-GGUF",
          path: "/Users/test/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B-GGUF",
          size_bytes: 536870912, files: 2 }
      ]
    },
    calls: []   // records (url, method, body) for action assertions
  };
}

function buildDom(data) {
  const enc = new TextEncoder();
  const dom = new JSDOM(HTML, {
    runScripts: "dangerously",
    pretendToBeVisual: true,
    url: "http://127.0.0.1/",
    beforeParse(window) {
      window.matchMedia = window.matchMedia || ((q) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} }));
      window.confirm = () => true;   // stub the Stop-instance confirmation dialog
      window.TextDecoder = TextDecoder;
      window.TextEncoder = TextEncoder;
      window.AbortController = AbortController;
      let adapterPhase = null; // 0 = first GET after a toggle serves a transient state
      let adapterDir = true;   // direction of the last toggle POST
      let dlSeq = 1;           // next synthetic download id (dl-2, dl-3, ...)
      window.fetch = async (url, opts) => {
        const method = (opts && opts.method) || "GET";
        let body;
        try { body = opts && opts.body ? JSON.parse(opts.body) : undefined; } catch (e) { body = opts && opts.body; }
        data.calls.push({ url: String(url), method, body });
        if (String(url).includes("/api/logs/stream")) {
          const chunks = [enc.encode('llama.cpp prompt eval time = 100 ms | 20.0 t/s\n')];
          let i = 0;
          return { ok: true, status: 200, body: { getReader: () => ({ read: async () => i < chunks.length ? { done: false, value: chunks[i++] } : { done: true, value: undefined } }) } };
        }
        let out;
        if (method === "PUT" && url === "/api/config") out = { ok: true, path: "/cfg/dash.yaml" };
        else if (method === "PUT" && url === "/api/config/raw") out = { ok: true, path: "/cfg/dash.yaml" };
        else if (method === "POST" && url === "/api/config/reload") out = { ok: true, reloaded: [18590], failed: [] };
        else if (url === "/api/instances") out = data.instances;
        else if (url === "/api/config") out = data.config;
        else if (url === "/api/logs") out = data.logs;
        else if (url === "/api/run-default") out = { ok: true, already_running: false, port: 18590 };
        else if (url === "/api/instances/restart") out = { ok: true, restarted: true, port: (body || {}).port, stopped: [999] };
        else if (url === "/api/update/check") out = { ok: true, current: "1.17.0", latest: "v1.18.0", how: "GitHub release", available: true, ahead: false };
        else if (url === "/api/dashboard/restart") out = { ok: true, restarting: true, host: "127.0.0.1", port: 18590 };
        else if (url === "/api/run-instance") out = { ok: true, port: 18591, launch_pid: 99 };
        else if (url === "/api/rates/clear") out = { ok: true, cleared: 2 };
        else if (String(url).startsWith("/api/adapters?")) {
          // simulate the async adapter restart after a toggle: the router
          // persists `enabled` only after the start/stop call returns, so the
          // first read lags (stale enabled flag) and may report a transient
          // state; later reads report the settled card
          if (adapterPhase !== null) {
            adapterPhase++;
            const first = adapterPhase === 1;
            const ad = adapterDir
              ? { name: "codex", enabled: true, port: 9100, listen: "127.0.0.1",
                  running: !first, managed: true, external: false, builtin: true,
                  state: first ? "starting" : null, pid: 4242, log_path: "/tmp/logs/adapter-codex.log" }
              : { name: "codex", enabled: !first, port: 9100, listen: "127.0.0.1",
                  running: false, managed: true, external: false, builtin: true,
                  state: null, pid: null, log_path: "/tmp/logs/adapter-codex.log" };
            out = { ok: true, port: 18590, adapters: [ad] };
          } else out = data.adapters;
        }
        else if (String(url).startsWith("/api/adapters/mapping?")) out = data.mapping;
        else if (method === "POST" && url === "/api/adapters/toggle") { out = { ok: true, name: (body || {}).name, enabled: (body || {}).enabled }; adapterDir = (body || {}).enabled !== false; adapterPhase = 0; }
        else if (method === "POST" && url === "/api/adapters/mapping") out = { ok: true, name: (body || {}).name, adapters: [] };
        else if (url === "/api/models" && method === "GET") out = data.models;
        else if (url === "/api/models/delete" && method === "POST") {
          const i = data.models.models.findIndex(m => m.repo_id === (body || {}).repo_id);
          const removed = i >= 0 ? data.models.models.splice(i, 1)[0] : null;
          out = removed ? { ok: true, repo_id: removed.repo_id, size_freed: removed.size_bytes }
                        : { ok: false, error: "model not installed" };
        }
        else if (String(url).startsWith("/api/downloads/") && String(url).includes("/log")) out = { ok: true, id: "dl-1", text: "fetching 45% …", size: 17 };
        else if (url === "/api/downloads" && method === "GET") out = data.downloads;
        else if (url === "/api/downloads/engines") out = { ok: true, engines: [
          { name: "splash", label: "splash", binary: "splash", installed: true },
          { name: "llama", label: "llama.cpp", binary: "llama", installed: false },
          { name: "hf", label: "hf", binary: "hf", installed: true }
        ] };
        else if (String(url).startsWith("/api/downloads/preview?")) {
          const q = new URLSearchParams(String(url).split("?")[1]);
          const engine = q.get("engine") || "", model = q.get("model") || "",
                host = q.get("host") || "127.0.0.1", port = q.get("port") || "18080";
          if (!model) out = { ok: false, command: null, error: "model name is required" };
          else if (engine === "hf") out = { ok: true, command: "hf download " + model.replace(/^hf:\/\//, "").split(":")[0], engine, port: null, error: null };
          else if (!["splash", "llama"].includes(engine) || !port) out = { ok: false, command: null, error: "bad preview" };
          else if (port === "18590") out = { ok: false, command: (engine === "splash" ? "splash serve --model " + model : "llama serve -hf " + model) + " --host " + host + " --port " + port, engine, port: Number(port), error: "port " + port + " is already in use" };
          else out = { ok: true, command: (engine === "splash" ? "splash serve --model " + model : "llama serve -hf " + model) + " --host " + host + " --port " + port, engine, port: Number(port), error: null };
        }
        else if (url === "/api/downloads" && method === "POST") {
          const nid = "dl-" + (++dlSeq);
          const rec = { id: nid, name: (body || {}).name || "new-download",
            command: (body || {}).command, state: "running", exit_code: null,
            pid: 5555, log_path: "/tmp/logs/download-" + nid + ".log" };
          data.downloads.downloads.unshift(rec);
          out = { ok: true, download: rec };
        }
        else if (method === "POST" && /^\/api\/downloads\/[^/]+\/stop$/.test(url)) {
          const id = url.split("/")[3];
          const rec = data.downloads.downloads.find(x => x.id === id);
          if (rec) { rec.state = "stopped"; rec.pid = null; }
          out = { ok: true, download: rec };
        }
        else if (url === "/api/downloads/clear" && method === "POST") {
          const removed = data.downloads.downloads.length;
          data.downloads.downloads.length = 0;
          out = { ok: true, removed };
        }
        else if (method === "POST" && /^\/api\/downloads\/[^/]+\/delete$/.test(url)) {
          const id = url.split("/")[3];
          const i = data.downloads.downloads.findIndex(x => x.id === id);
          if (i >= 0) data.downloads.downloads.splice(i, 1);
          out = { ok: i >= 0, id };
        }
        else out = { ok: true };
        return { ok: true, status: 200, json: async () => out, text: async () => JSON.stringify(out) };
      };
    }
  });
  return dom;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  /* ---------- Scenario A: default instance RUNNING ---------- */
  console.log("Scenario A: default instance running");
  const A = makeData(true);
  const dom = buildDom(A);
  const w = dom.window, d = w.document;
  await sleep(500); // let init() resolve its fetches

  check("theme applied (light by default)", (d.documentElement.getAttribute("data-theme") || "") === "light");
  check("theme btn present", !!d.querySelector("#themeBtn"));
  check("tooltip box appended", !!d.querySelector(".tipbox"));
  const tipSet = new Set(Array.from(d.querySelectorAll(".tip")).map(t => t.getAttribute("data-tip")));
  check("tooltips reduced to the intended set (5-25)", d.querySelectorAll(".tip").length >= 5 && d.querySelectorAll(".tip").length <= 25, "count=" + d.querySelectorAll(".tip").length);
  check("added: router health_interval tooltip", tipSet.has("Seconds between readiness probes to each model backend. The router polls the model Health path every this many seconds until it answers; lower = faster readiness detection, higher = less polling load."));
  check("added: router shutdown_grace tooltip", tipSet.has("Seconds the router waits for a model to exit cleanly after SIGTERM before forcing it with SIGKILL on stop/shutdown."));
  check("added: model env tooltip", tipSet.has("Extra environment variables (KEY=VALUE, one per line) passed to this model backend when it starts — e.g. FLASH_ATTN=1, NUM_THREADS=8, or an HF token."));
  check("removed: theme button tooltip gone", !d.querySelector("#themeBtn").hasAttribute("data-tip"));
  check("removed: 'Current prompt' metric tooltip gone", !tipSet.has("Most recent prompt-processing speed (tokens/sec) — how fast this instance is chewing through the prompt."));
  // Task 1: Overview -> Running Instances -> active model badge tooltip removed
  check("task1: active-model tooltip removed from tip set", !tipSet.has("This model is the instance's active model — /v1 requests are routed to it right now."));
  check("7 tabs present, Models between Config and Download",
        [...d.querySelectorAll(".tabs button")].map(b => b.dataset.tab).join(",")
        === "overview,run,config,models,download,adapters,logs");
  check("adapters tab present", !!d.querySelector('.tabs button[data-tab="adapters"]'));

  // overview rendering
  check("instance card rendered", d.querySelectorAll("#instances .card").length === 1);
  // header: "Opened with config: <path>" (replaces the old "default config: ...")
  check("header: shows 'Opened with config: <path>'", d.querySelector("#cfgpath").textContent === "Opened with config: /cfg/dash.yaml");
  check("header: old 'default config:' label removed", !/default config:/.test(d.querySelector("#cfgpath").textContent));
  // Running-instances auto-refresh must be 5s (not the old 2s)
  check("auto-refresh: meta says 'every 5s'", /Auto-refreshing every 5s/.test(HTML));
  check("auto-refresh: polling interval is 5000ms", /setInterval\([\s\S]*?\}, 5000\);/.test(HTML) && !/setInterval\([\s\S]*?\}, 2000\);/.test(HTML));
  check("auto-refresh: tooltip says '5 seconds'", /Refreshes every 5 seconds\./.test(HTML));
  check("auto-refresh: no leftover 'every 2s' text", !/every 2s|every 2 seconds/.test(HTML));
  const card = d.querySelector("#instances .card");
  check("card shows :18590", /:18590/.test(card.textContent));
  check("card shows active model qwen-local", /active: qwen-local/.test(card.textContent));
  check("model table has qwen-local row", /qwen-local/.test(d.querySelector("#instances table").textContent));
  const thsA = Array.from(d.querySelectorAll("#instances table th")).map((t) => t.textContent);
  check("context column sits right of the model name", thsA[0] === "Model" && thsA[1] === "Context", JSON.stringify(thsA));
  const rowQ = Array.from(d.querySelectorAll("#instances table tbody tr")).find((tr) => /qwen-local/.test(tr.textContent));
  const rowE = Array.from(d.querySelectorAll("#instances table tbody tr")).find((tr) => /embed-local/.test(tr.textContent));
  check("context cell shortened from config (262144 -> 256K)", !!rowQ && rowQ.children[1].textContent === "256K", rowQ && rowQ.children[1].textContent);
  check("context cell shortened (4096 -> 4K)", !!rowE && rowE.children[1].textContent === "4K", rowE && rowE.children[1].textContent);
  check("fmtCtx edge cases (M suffix, decimals, small, null)",
        dom.window.fmtCtx(1048576) === "1M" && dom.window.fmtCtx(1572864) === "1.5M"
        && dom.window.fmtCtx(111000) === "108.4K" && dom.window.fmtCtx(512) === "512"
        && dom.window.fmtCtx(null) === "—" && dom.window.fmtCtx(0) === "—");
  const qNameSpan = d.querySelector("#instances table tbody .mname");
  check("model name renders in a truncating span with full-name tooltip",
        !!qNameSpan && qNameSpan.getAttribute("title") === "qwen-local" && qNameSpan.textContent === "qwen-local");
  check("status cell is nowrap so the stop button never wraps to a new line",
        !!d.querySelector("#instances table td.st"));
  check("model table shows current pp 21.50", /21\.50/.test(card.textContent));
  check("model table shows avg tg 99.80", /99\.80/.test(card.textContent));
  check("router metric block present", d.querySelectorAll("#instances .metric").length === 4);
  check("task1: router rate block renders values (not —)", (()=>{ const g=card.querySelector(".grid"); return g && /101\.2/.test(g.textContent) && /22\.10/.test(g.textContent) && !/—/.test(g.textContent); })());
  // ---- Rate "last rates" hover window: hovering the router's Avg pp / Avg tg
  // reveals a floating table (model | pp | tg) of the recent rates. ----
  const hovers = Array.from(d.querySelectorAll('#instances .metric.rate-hover'));
  check("router Avg pp/tg cells are hoverable (.rate-hover, data-port=18590)", hovers.length === 2 && hovers.every(h => h.getAttribute('data-port') === '18590'), "count=" + hovers.length);
  const rateboxEl = d.querySelector('.ratebox');
  check("ratebox floating window is in the DOM", !!rateboxEl);
  // The rate hover window is grey-ish via its own --ratebox-bg (not the white
  // --tipbg), in BOTH themes, so its light text stays readable.
  check("ratebox bg is grey-ish in both themes (own --ratebox-bg, not white --tipbg)",
    /:root\{[^}]*--ratebox-bg:#4b5563/.test(HTML)
    && /\[data-theme="dark"\]\{[^}]*--ratebox-bg:#3d4451/.test(HTML)
    && /\.ratebox\{[^}]*background:var\(--ratebox-bg\)/.test(HTML),
    "ratebox grey bg var missing");
  if (rateboxEl) {
    // Hover "Avg pp" -> the table shows the pp column only (model | pp), no tg.
    hovers[0].dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
    check("hover Avg pp -> table shows the pp column only (no tg)",
      rateboxEl.style.display === 'block' && /model/.test(rateboxEl.textContent) && /pp/.test(rateboxEl.textContent) && !/tg/.test(rateboxEl.textContent),
      "display=" + rateboxEl.style.display + " html=" + rateboxEl.innerHTML);
    check("hover Avg pp -> lists qwen-local pp 21.50 (not the tg value 101.20)",
      /qwen-local/.test(rateboxEl.textContent) && /21\.50/.test(rateboxEl.textContent) && !/101\.20/.test(rateboxEl.textContent), rateboxEl.innerHTML);
    // Hover "Avg tg" -> the table shows the tg column only (model | tg), no pp.
    hovers[1].dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
    check("hover Avg tg -> table shows the tg column only (no pp)",
      rateboxEl.style.display === 'block' && /model/.test(rateboxEl.textContent) && /tg/.test(rateboxEl.textContent) && !/pp/.test(rateboxEl.textContent),
      rateboxEl.innerHTML);
    check("hover Avg tg -> lists qwen-local tg 101.20 (not the pp value 21.50)",
      /qwen-local/.test(rateboxEl.textContent) && /101\.20/.test(rateboxEl.textContent) && !/21\.50/.test(rateboxEl.textContent), rateboxEl.innerHTML);
    hovers[1].dispatchEvent(new w.MouseEvent('mouseout', { bubbles: true }));
    check("mouseout hides the ratebox", rateboxEl.style.display === 'none', "display=" + rateboxEl.style.display);
  }
  check("embedding row present", /embed-local/.test(card.textContent));
  // Adapters tied to the running instance: active (running) ones show with
  // their base_url under the instance card.
  const adSec = card.querySelector('.inst-adapters');
  check("overview: adapters section shown when an adapter is active", !!adSec && /Adapters/.test(adSec.textContent));
  check("overview: adapters section lists codex with its base_url",
    !!adSec && /codex/.test(adSec.textContent) && /http:\/\/127\.0\.0\.1:9100/.test(adSec.textContent),
    adSec ? adSec.textContent : "(no section)");
  check("overview: adapters section is inside the instance card, below the models table",
    !!adSec && !!card.querySelector('table') && (card.querySelector('table').compareDocumentPosition(adSec) & 4) !== 0);
  // Click-to-copy base URLs: router + adapter URLs copy and show a 3s toast.
  const copiedUrls = [];
  Object.defineProperty(w.navigator, 'clipboard', {
    value: { writeText: async (t) => { copiedUrls.push(t); } }, configurable: true });
  const routerUrlEl = card.querySelector('[data-copy="http://127.0.0.1:18590"]');
  check("overview: router base_url is click-to-copy", !!routerUrlEl && routerUrlEl.classList.contains('copyable'));
  const adapterUrlEl = adSec && adSec.querySelector('[data-copy="http://127.0.0.1:9100"]');
  check("overview: adapter base_url is click-to-copy", !!adapterUrlEl && adapterUrlEl.classList.contains('copyable'));
  const toast = d.querySelector('#copyToast');
  check("copy: toast hidden initially", !!toast && !toast.classList.contains('show'));
  if (routerUrlEl) routerUrlEl.click();
  await sleep(50);
  check("copy: clicking router base_url writes it to the clipboard",
    JSON.stringify(copiedUrls) === JSON.stringify(["http://127.0.0.1:18590"]), JSON.stringify(copiedUrls));
  check("copy: toast confirms the copied router base_url",
    !!toast && toast.classList.contains('show') && /Base URL copied: http:\/\/127\.0\.0\.1:18590/.test(toast.textContent),
    toast ? toast.textContent : "(no toast)");
  if (adapterUrlEl) adapterUrlEl.click();
  await sleep(50);
  check("copy: clicking adapter base_url writes it to the clipboard",
    copiedUrls[copiedUrls.length - 1] === "http://127.0.0.1:9100", JSON.stringify(copiedUrls));
  check("copy: toast confirms the copied adapter base_url",
    !!toast && /Base URL copied: http:\/\/127\.0\.0\.1:9100/.test(toast.textContent),
    toast ? toast.textContent : "(no toast)");
  await sleep(3100);
  check("copy: toast hides after 3s", !!toast && !toast.classList.contains('show'));
  const activeBadge = d.querySelector('#instances .badge.active');
  check("task1: active badge itself carries no ? tooltip", !!activeBadge && activeBadge.querySelectorAll('.tip').length === 0);
  // Stop-instance button (new feature)
  check("running instance has Stop button", !!d.querySelector('#instances [data-stop="18590"]'));
  d.querySelector('#instances [data-stop="18590"]').click();
  await sleep(60);
  check("Stop -> POST /api/instances/stop {port:18590}", A.calls.some(c => c.url === "/api/instances/stop" && c.method === "POST" && c.body && c.body.port === 18590));
  check("Stop -> status shown on #ovStatus", /Stopped instance on :18590/.test(d.querySelector("#ovStatus").textContent));
  check("running instance has a Restart button next to Stop",
        !!d.querySelector('#instances [data-restart="18590"]')
        && /Restart/.test(d.querySelector('#instances [data-restart="18590"]').textContent));
  check("Restart icon rendered as a sized span (.ricon)",
        !!d.querySelector('#instances [data-restart="18590"] .ricon'));
  d.querySelector('#instances [data-restart="18590"]').click();
  await sleep(150);
  check("Restart -> POST /api/instances/restart {port:18590}",
        A.calls.some(c => c.url === "/api/instances/restart" && c.method === "POST" && c.body && c.body.port === 18590));
  check("Restart -> status shown on #ovStatus", /Restarted the instance on :18590/.test(d.querySelector("#ovStatus").textContent));
  // Clear-rates button (new feature) — clears all stored avg pp/tg rates
  check("Clear rates button present in Overview", !!d.querySelector("#clearRatesBtn"));
  d.querySelector("#clearRatesBtn").click();
  await sleep(60);
  check("Clear rates -> POST /api/rates/clear", A.calls.some(c => c.url === "/api/rates/clear" && c.method === "POST"));
  check("Clear rates -> status shows the cleared count", /Cleared stored rates for 2 model\(s\)\./.test(d.querySelector("#ovStatus").textContent));
  check("Clear rates -> button re-enabled after the action", !d.querySelector("#clearRatesBtn").disabled);
  check("banner: default running", (d.querySelector("#banner").className || "").includes("run") && /default running/i.test(d.querySelector("#banner").textContent));
  check("no run-default btn when running (pop-up hidden)", !d.querySelector("#runDefaultBtnPop") && !d.querySelector("#noInstPop.on"));

  // run form
  check("run port prefilled with suggested 18591", d.querySelector("#runPort").value === "18591");
  check("run model checkboxes (2)", d.querySelectorAll("#runModels .runModel").length === 2);
  check("run default select populated (chat models only — embedding excluded)", d.querySelectorAll("#runDefault option").length === 1);

  // config tab
  const cfgRouterInputs = d.querySelectorAll("#routerForm [data-field]").length;
  check("router form has fields (>=11)", cfgRouterInputs >= 11);
  check("router port value = 18590", d.querySelector('#routerForm [data-field="port"]').value === "18590");
  check("2 model cards in config", d.querySelectorAll("#modelsForm .model-card").length === 2);
  check("raw yaml populated", d.querySelector("#rawYaml").value.includes("port: 18590"));
  check("config marked valid", /valid/.test(d.querySelector("#cfgValid").textContent));
  check("default model is a dropdown (select)", d.querySelector('#routerForm [data-field="default_model"]').tagName === "SELECT");
  // Task 2: Preload default model had two identical ? tooltips; keep only the upper (field-label) one
  const preloadInput = d.querySelector('#routerForm .switch input[data-field="preload"]');
  const preloadSpan = preloadInput ? preloadInput.nextElementSibling : null;
  check("task2: preload switch span has NO ? tooltip (lower duplicate removed)", !!preloadSpan && preloadSpan.querySelectorAll('.tip').length === 0 && preloadSpan.textContent === 'Preload default model');
  const preloadLabel = Array.from(d.querySelectorAll('#routerForm .field')).find(l => l.textContent.includes('Preload default model'));
  check("task2: preload field label keeps its ? tooltip (upper one kept)", !!preloadLabel && preloadLabel.querySelectorAll('.tip').length === 1);
  check("model card: host field removed", !d.querySelector('#modelsForm [data-mf="host"]'));
  check("model card: port field removed", !d.querySelector('#modelsForm [data-mf="port"]'));
  check("model card: command field present", !!d.querySelector('#modelsForm [data-mf="command"]'));
  const idleInp = d.querySelector('#modelsForm [data-mf="idle_stop_seconds"]');
  check("model card: idle_stop_seconds field present", !!idleInp);
  check("model card: idle_stop_seconds value = 1800", !!idleInp && idleInp.value === "1800");
  // Task 3: all checkboxes are now iOS-style green/red sliders (native checkbox, restyled)
  const cssText = Array.from(d.querySelectorAll('style')).map(s => s.textContent).join('');
  check("task3: slider CSS present (appearance:none + rounded track)", /input\[type=checkbox\]\{[^}]*appearance:none/.test(cssText) && /input\[type=checkbox\]\{[^}]*border-radius:12px/.test(cssText));
  check("task3: on-state is green (#34c759)", /input\[type=checkbox\]:checked\{background:#34c759\}/.test(cssText));
  check("task3: off-state is red (#ff453a)", /input\[type=checkbox\]\{[^}]*background:#ff453a/.test(cssText));
  check("task3: knob slides right when on (translateX(18px))", /input\[type=checkbox\]:checked::before\{transform:translateX\(18px\)\}/.test(cssText));
  check("task3: checkboxes remain semantic checkboxes (state intact)", d.querySelectorAll('#routerForm input[type="checkbox"]').length === 2 && d.querySelector('#routerForm input[data-field="preload"]').checked === true && d.querySelector('#routerForm input[data-field="keep_inactive_stopped"]').checked === true);
  // "No instances running" pop-up CSS: in-flow card below the page selector; hidden by
  // default (display:none), .on puts it in the flow, .shown fades/slides the inner in
  check("popup CSS: in-flow (display:none by default; .on -> display:block)", /#noInstPop\{[^}]*display:none/.test(cssText) && /#noInstPop\.on\{[^}]*display:block/.test(cssText));
  check("popup CSS: shown state fades the inner card in (opacity:1)", /#noInstPop\.shown \.pop-inner\{[^}]*opacity:1/.test(cssText));
  check("popup element present in DOM", !!d.querySelector("#noInstPop"));
  // Task 4: empty text inputs show informative placeholders; optional fields marked "(optional)"
  const apiKeyInput = d.querySelector('#routerForm [data-field="api_key"]');
  check("task4: empty api_key shows (optional) placeholder", !!apiKeyInput && apiKeyInput.value === '' && /optional/i.test(apiKeyInput.getAttribute('placeholder')));
  const hostInput = d.querySelector('#routerForm [data-field="host"]');
  check("task4: filled host still has placeholder attr (hidden by value)", !!hostInput && !!hostInput.getAttribute('placeholder') && hostInput.value === '127.0.0.1');
  const embedCard = Array.from(d.querySelectorAll('#modelsForm .model-card')).find(c => (c.querySelector('[data-mf="name"]') || {}).value === 'embed-local');
  const upInput = embedCard && embedCard.querySelector('[data-mf="upstream_model"]');
  check("task4: empty model upstream_model shows (optional) placeholder", !!upInput && upInput.value === '' && /optional/i.test(upInput.getAttribute('placeholder')));
  const embedIdle = embedCard && embedCard.querySelector('[data-mf="idle_stop_seconds"]');
  check("model card: empty idle_stop_seconds shows (optional) placeholder", !!embedIdle && embedIdle.value === '' && /optional/i.test(embedIdle.getAttribute('placeholder')));
  const cmd0 = d.querySelector('#modelsForm [data-mf="command"]');
  check("task4: command input has a placeholder attr", !!cmd0 && !!cmd0.getAttribute('placeholder'));
  const env0 = d.querySelector('#modelsForm [data-mf="env"]');
  check("task4: env textarea has (optional) placeholder", !!env0 && /optional/i.test(env0.getAttribute('placeholder')));
  check("task4: runPort has a placeholder attr", !!d.querySelector('#runPort') && !!d.querySelector('#runPort').getAttribute('placeholder'));
  // Task 3: Command moved to its own full-width line (out of the grid) sitting above Env
  const mc0 = d.querySelector('#modelsForm .model-card');
  check("command NOT in the model grid (full-width now)", !!mc0 && !mc0.querySelector('.fgrid [data-mf="command"]'));
  const cmdEl = mc0 && mc0.querySelector('[data-mf="command"]');
  const envEl = mc0 && mc0.querySelector('[data-mf="env"]');
  check("command input is monospace (wider command line)", !!cmdEl && /monospace/.test(cmdEl.style.fontFamily));
  check("command is above env (DOM order)", !!cmdEl && !!envEl && !!(envEl.compareDocumentPosition(cmdEl) & w.Node.DOCUMENT_POSITION_PRECEDING));
  // dashboard section (new feature)
  check("dashboard form present with 3 fields", d.querySelectorAll("#dashboardForm [data-df]").length === 3);
  check("dashboard port value = 18930", d.querySelector('#dashboardForm [data-df="port"]').value === "18930");
  check("dashboard host value = 127.0.0.1", d.querySelector('#dashboardForm [data-df="host"]').value === "127.0.0.1");
  const dbCheck = d.querySelector('#dashboardForm [data-df="browser"]');
  check("dashboard browser is a checkbox", dbCheck && dbCheck.type === "checkbox");
  check("dashboard browser unchecked (config browser:false)", dbCheck && dbCheck.checked === false);
  // Task 1: the 3 Dashboard field tooltips (Host/Port/browser) are removed
  check("dashboard fields have NO ? tooltips", d.querySelectorAll("#dashboardForm .tip").length === 0);
  // Task 2: dynamically-built tips (built after page load) must show on hover (event delegation)
  const tipbox = d.querySelector('.tipbox');
  const dynRouterTip = d.querySelector('#routerForm .tip');
  check("router form has a dynamic .tip", !!dynRouterTip);
  if (dynRouterTip && tipbox) {
    dynRouterTip.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
    check("hover dynamic router tip -> tipbox shows with text", tipbox.style.display === 'block' && tipbox.textContent.length > 10);
    dynRouterTip.dispatchEvent(new w.MouseEvent('mouseout', { bubbles: true }));
    check("mouseout hides the tipbox", tipbox.style.display === 'none');
  }
  const dynModelTip = d.querySelector('#modelsForm .tip');
  check("model card has a dynamic .tip", !!dynModelTip);
  if (dynModelTip && tipbox) {
    dynModelTip.dispatchEvent(new w.MouseEvent('mouseover', { bubbles: true }));
    check("hover dynamic model tip -> tipbox shows", tipbox.style.display === 'block');
    dynModelTip.dispatchEvent(new w.MouseEvent('mouseout', { bubbles: true }));
  }

  // tab switching
  const tabBtn = (t) => Array.from(d.querySelectorAll(".tabs button")).find((b) => b.dataset.tab === t);
  tabBtn("config").click(); await sleep(30);
  check("click Config -> #tab-config active", d.querySelector("#tab-config").classList.contains("active"));
  tabBtn("run").click(); await sleep(30);
  check("click Run -> #tab-run active", d.querySelector("#tab-run").classList.contains("active"));
  tabBtn("overview").click(); await sleep(30);
  check("click Overview -> #tab-overview active", d.querySelector("#tab-overview").classList.contains("active"));
  tabBtn("logs").click(); await sleep(30);
  check("click Logs -> #tab-logs active", d.querySelector("#tab-logs").classList.contains("active"));

  // logs
  check("log list rendered (2 items)", d.querySelectorAll("#logsList .log-item").length === 2);
  check("log item has Watch button", /Watch/.test(d.querySelector("#logsList .log-item button").textContent));
  // watch the router log (first item)
  d.querySelector("#logsList .log-item button").click();
  await sleep(150);
  check("log viewer opened", d.querySelector("#viewer").classList.contains("on"));
  check("task3: Auto-scroll is in the bubble (.log-fab)", !!d.querySelector("#viewer .log-fab #autoScroll"));
  check("task3b: .log-fab pinned to top-right corner (top+right, no bottom/left)", (function(){ const css=Array.from(d.querySelectorAll('style')).map(s=>s.textContent).join(''); const m=css.match(/\.viewer\s*\.log-fab\{[^}]*\}/); return !!(m && /top:/.test(m[0]) && /right:/.test(m[0]) && !/bottom:/.test(m[0]) && !/left:/.test(m[0])); })());
  check("task3: in-header 'Stop' button removed", !d.querySelector("#viewer #stopWatch"));
  check("log body has streamed line", /t\/s/.test(d.querySelector("#logbody").textContent));
  check("stream fetch called", A.calls.some((c) => c.url.includes("/api/logs/stream")));
  // toggle: after the first click the log-item button is now "Stop watching" (danger)
  const watchBtn2 = d.querySelector("#logsList .log-item button");
  check("watch toggle: button now 'Stop watching' (danger)", /Stop watching/.test(watchBtn2.textContent) && watchBtn2.classList.contains("danger"));
  // stopping now happens via the list's "Stop watching" button (the in-viewer Stop button was removed)
  watchBtn2.click(); await sleep(60);
  check("stop (via list 'Stop watching') closes viewer", !d.querySelector("#viewer").classList.contains("on"));

  // task 2: the live-log watch auto-closes when its target stops (e.g. `llm-router stop`)
  await sleep(80); // let refreshLogs() re-render the list back to "Watch" buttons
  d.querySelector("#logsList .log-item button").click(); await sleep(120);
  check("task2: viewer reopened for auto-close test", d.querySelector("#viewer").classList.contains("on"));
  check("task2: watched id still in list -> watch kept", w.maybeAutoCloseWatch({ logs: [{ id: "router-18590" }] }) === false && d.querySelector("#viewer").classList.contains("on"));
  check("task2: watched id gone (target stopped) -> watch auto-closes", w.maybeAutoCloseWatch({ logs: [] }) === true && !d.querySelector("#viewer").classList.contains("on"));

  // config: mode toggle to raw
  tabBtn("config").click(); await sleep(30);
  const rawBtn = Array.from(d.querySelectorAll(".mode-toggle button")).find((b) => b.dataset.mode === "raw");
  rawBtn.click();
  check("raw mode: raw pane visible", d.querySelector("#cfgRaw").style.display !== "none");
  check("raw mode: structured pane hidden", d.querySelector("#cfgStructured").style.display === "none");

  // add model
  const structBtn = Array.from(d.querySelectorAll(".mode-toggle button")).find((b) => b.dataset.mode === "structured");
  structBtn.click();
  const before = d.querySelectorAll("#modelsForm .model-card").length;
  d.querySelector("#addModelBtn").click();
  check("add model -> card count increments", d.querySelectorAll("#modelsForm .model-card").length === before + 1);

  // pin: a typed context_length must round-trip into the save payload
  const qcard = Array.from(d.querySelectorAll(".model-card")).find((c) => {
    const hd = c.querySelector("[data-hd]"); return hd && hd.textContent === "qwen-local";
  });
  const ctxIn = qcard && qcard.querySelector('[data-mf="context_length"]');
  check("config form: qwen-local card has a context_length input", !!ctxIn);
  if (ctxIn) ctxIn.value = "999";

  // save structured config
  d.querySelector("#saveCfgBtn").click();
  await sleep(60);
  const put = A.calls.find((c) => c.url === "/api/config" && c.method === "PUT");
  check("save -> PUT /api/config with {router,models}", !!put && !!put.body.router && Array.isArray(put.body.models));
  check("save -> PUT body includes dashboard", !!put && !!put.body.dashboard && put.body.dashboard.port === 18930 && put.body.dashboard.browser === false);
  check("save -> PUT body carries idle_stop_seconds=1800 on qwen-local", !!put && Array.isArray(put.body.models) && put.body.models.some(m => m.name === "qwen-local" && m.idle_stop_seconds === 1800));
  check("save -> PUT body omits idle_stop_seconds on embed-local (empty field dropped)", !!put && Array.isArray(put.body.models) && put.body.models.some(m => m.name === "embed-local" && !("idle_stop_seconds" in m)));
  check("save -> PUT body carries the typed context_length (999) on qwen-local", !!put && Array.isArray(put.body.models) && put.body.models.some(m => m.name === "qwen-local" && m.context_length === 999));
  check("save status shown", /Saved to/.test(d.querySelector("#cfgStatus").textContent));
  const rlCall = A.calls.find((c) => c.url === "/api/config/reload" && c.method === "POST");
  check("save -> immediate live-reload ping to the dashboard", !!rlCall);
  check("save status reports the triggered live-reload", /Live-reload triggered on :18590/.test(d.querySelector("#cfgStatus").textContent));

  // shorthand context lengths: "128K"/"1.5M" save as parsed integers; an
  // invalid entry blocks the save (no PUT) with a clear error. Note: a
  // successful save re-renders the cards, so re-query the input each time.
  const getCtx = () => {
    const c = Array.from(d.querySelectorAll(".model-card")).find((x) => {
      const hd = x.querySelector("[data-hd]"); return hd && hd.textContent === "qwen-local";
    });
    return c && c.querySelector('[data-mf="context_length"]');
  };
  getCtx().value = "128K";
  d.querySelector("#saveCfgBtn").click();
  await sleep(60);
  const put2 = A.calls.filter((c) => c.url === "/api/config" && c.method === "PUT").pop();
  check("save -> shorthand 128K saves as 131072", !!put2 && put2.body.models.some((m) => m.name === "qwen-local" && m.context_length === 131072), put2 && JSON.stringify((put2.body.models.find((m) => m.name === "qwen-local") || {}).context_length));
  getCtx().value = "1.5M";
  d.querySelector("#saveCfgBtn").click();
  await sleep(60);
  const put3 = A.calls.filter((c) => c.url === "/api/config" && c.method === "PUT").pop();
  check("save -> shorthand 1.5M saves as 1572864", !!put3 && put3.body.models.some((m) => m.name === "qwen-local" && m.context_length === 1572864));
  const callsBefore = A.calls.length;
  getCtx().value = "256KK";
  d.querySelector("#saveCfgBtn").click();
  await sleep(60);
  const stEl = d.querySelector("#cfgStatus");
  check("invalid context_length -> save blocked (no PUT sent)", A.calls.length === callsBefore, `${A.calls.length - callsBefore} extra calls`);
  check("invalid context_length -> clear error shown", /Context length on model 'qwen-local'/.test(stEl.textContent) && stEl.className.includes("err"), stEl.textContent);
  check("parseCtx edge cases (suffixes, case, plain, empty, invalid)",
        dom.window.parseCtx("256K") === 262144 && dom.window.parseCtx("256k") === 262144
        && dom.window.parseCtx("111K") === 113664 && dom.window.parseCtx("1.5M") === 1572864
        && dom.window.parseCtx("2G") === 2147483648 && dom.window.parseCtx("262144") === 262144
        && dom.window.parseCtx("") === null
        && Number.isNaN(dom.window.parseCtx("256KK")) && Number.isNaN(dom.window.parseCtx("-5"))
        && Number.isNaN(dom.window.parseCtx("0")) && Number.isNaN(dom.window.parseCtx("K")));

  // theme toggle
  const beforeTheme = d.documentElement.getAttribute("data-theme");
  d.querySelector("#themeBtn").click();
  check("theme toggles", d.documentElement.getAttribute("data-theme") !== beforeTheme);

  dom.window.close();

  /* ---------- Scenario B: default instance NOT running ---------- */
  console.log("Scenario B: no instances running");
  const B = makeData(false);
  const domB = buildDom(B);
  const d2 = domB.window.document;
  await sleep(500);
  check("empty-state message shown", /No router instances/.test(d2.querySelector("#instances").textContent));
  // Pop-up replaces the inline "not running" banner when nothing is running
  check("popup: shown when no instances (class 'on')", d2.querySelector("#noInstPop").classList.contains("on"));
  check("popup: says 'No instances running' + 'One-click start'", /No instances running/.test(d2.querySelector("#noInstPop").textContent) && /One-click start/.test(d2.querySelector("#noInstPop").textContent));
  check("popup: has Run default button", !!d2.querySelector("#runDefaultBtnPop"));
  check("popup: 'no instances' badge restored on the left", !!d2.querySelector("#noInstPop .badge") && /no instances/.test(d2.querySelector("#noInstPop .badge").textContent));
  check("popup: aria-hidden cleared while shown", d2.querySelector("#noInstPop").getAttribute("aria-hidden") === "false");
  check("inline banner hidden when nothing running", d2.querySelector("#banner").style.display === "none");
  // Regression: the pop-up must NOT auto-start the instance on load.
  // (Old bug: updateNoInstPop called startDefaultInstance(), which immediately
  //  POSTed /api/run-default — so `stop` was impossible, because the 5s poller
  //  rebuilt the pop-up and re-fired run-default. The instance now starts only
  //  on an explicit click of the button.)
  check("popup: does NOT auto-start on load (no /api/run-default POST yet)",
        !B.calls.some((c) => c.url === "/api/run-default" && c.method === "POST"));
  // click the pop-up's run-default button
  d2.querySelector("#runDefaultBtnPop").click();
  await sleep(80);
  check("run-default -> POST /api/run-default called", B.calls.some((c) => c.url === "/api/run-default" && c.method === "POST"));
  domB.window.close();

  console.log("\nScenario C: shared-port external model detection (dashboard rendering)");
  // Mirrors the user-reported bug: two models share one backend port (:18095);
  // qwen-q4km is the one loaded EXTERNALLY there. After the fix the dashboard
  // must show qwen-q4km as active + external and qwen-q4kxl as stopped.
  const C = makeData(true);
  C.instances = {
    default: { port: 18795, path: "/cfg/adopt.yaml", running: true },
    instances: [{
      port: 18795, base_url: "http://127.0.0.1:18795", reached: true, pid: 777,
      sources: ["pidfile"], active: "qwen-q4km",
      models: [
        { name: "qwen-q4km", kind: "chat", external: true, port: 18095, pid: null, active: true, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "qwen-q4kxl", kind: "chat", external: false, port: 18095, pid: null, active: false, running: false,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } }
      ]
    }],
    suggested_port: 18796, version: "0.1"
  };
  const domC = buildDom(C);
  const dC = domC.window.document;
  await sleep(500);
  const rowsC = Array.from(dC.querySelectorAll("#instances table tr"));
  const rowKm = rowsC.find(tr => tr.textContent.includes("qwen-q4km"));
  const rowKxl = rowsC.find(tr => tr.textContent.includes("qwen-q4kxl"));
  check("adopt: qwen-q4km row rendered", !!rowKm);
  check("adopt: qwen-q4km shows 'active' badge", !!rowKm && !!rowKm.querySelector(".badge.active"));
  check("adopt: qwen-q4km shows 'external' hint", !!rowKm && /external/.test(rowKm.textContent));
  check("adopt: qwen-q4kxl row rendered", !!rowKxl);
  check("adopt: qwen-q4kxl shows 'stopped' badge", !!rowKxl && !!rowKxl.querySelector(".badge.stopped"));
  check("adopt: qwen-q4kxl has NO 'active' badge", !!rowKxl && !rowKxl.querySelector(".badge.active"));
  check("adopt: qwen-q4kxl has NO 'external' hint", !!rowKxl && !/external/.test(rowKxl.textContent));
  check("adopt: instance active-model badge shows qwen-q4km", /active: qwen-q4km/.test(dC.querySelector("#instances").textContent));
  domC.window.close();

  /* ---------- Scenario D: pop-up dismisses when an instance starts ---------- */
  console.log("Scenario D: pop-up dismisses (slides up) when an instance starts");
  const D = makeData(false);           // starts with nothing running
  const domD = buildDom(D);
  const dD = domD.window.document;
  await sleep(500);
  check("dismiss: pop-up shown initially (no instances)", dD.querySelector("#noInstPop").classList.contains("on"));
  // simulate an instance coming up: the next /api/instances poll now returns one
  D.instances.default.running = true;
  D.instances.instances = [
    { port: 18590, base_url: "http://127.0.0.1:18590", reached: true, pid: 12345, sources: ["pidfile"], active: "qwen-local",
      models: [ { name: "qwen-local", kind: "chat", external: false, port: 18501, pid: 111, active: true, running: true,
        llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } } ] }
  ];
  await domD.window.eval("refreshOverview()");
  await sleep(400);   // let the 300ms fade-out timer finish so the pop-up leaves the flow
  check("dismiss: pop-up faded out (no longer .shown) after instance start", !dD.querySelector("#noInstPop").classList.contains("shown"));
  check("dismiss: pop-up out of the flow (no longer .on) after fade", !dD.querySelector("#noInstPop").classList.contains("on"));
  check("dismiss: running banner shown after instance start", (dD.querySelector("#banner").className || "").includes("run"));
  check("dismiss: no adapters section when instance reports no adapters", !dD.querySelector('#instances .inst-adapters'));
  domD.window.close();

  /* ---------- Scenario M: Models page — list, manual refresh, uninstall ---------- */
  console.log("\nScenario M: Models page (installed models + uninstall)");
  const M = makeData(true);
  const domM = buildDom(M);
  const dM = domM.window.document;
  await sleep(400);
  check("models: tab present between config and download",
    [...dM.querySelectorAll(".tabs button")].map(b => b.dataset.tab).join(",")
    === "overview,run,config,models,download,adapters,logs");
  check("models: section present and hidden until selected", !!dM.querySelector("#tab-models")
    && !dM.querySelector("#tab-models").classList.contains("active"));
  // Switch to the Models tab: refreshModels() fires and renders the fixture.
  dM.querySelector('.tabs button[data-tab="models"]').click();
  await sleep(300);
  check("models: section becomes active on tab click", dM.querySelector("#tab-models").classList.contains("active"));
  check("models: rows rendered from /api/models",
    /unsloth\/Qwen3\.8-27B-GGUF/.test(dM.querySelector("#modelsList").textContent)
    && /Qwen\/Qwen3-Embedding-0\.6B-GGUF/.test(dM.querySelector("#modelsList").textContent));
  check("models: sorted by model name (not author) — Qwen3-Embedding before Qwen3.8",
    dM.querySelector("#modelsList").textContent.indexOf("Qwen/Qwen3-Embedding-0.6B-GGUF")
    < dM.querySelector("#modelsList").textContent.indexOf("unsloth/Qwen3.8-27B-GGUF"));
  check("models: sizes formatted (16 MB, 512 MB)",
    /16 MB/.test(dM.querySelector("#modelsList").textContent)
    && /512 MB/.test(dM.querySelector("#modelsList").textContent));
  check("models: meta reports count + cache dir",
    /2 models in \/Users\/test\/\.cache\/huggingface\/hub/.test(dM.querySelector("#modelsMeta").textContent));
  const trashBtns = Array.from(dM.querySelectorAll("#modelsList [data-del-model]"));
  check("models: every row has a trash icon on the right",
    trashBtns.length === 2 && trashBtns.every(b => b.closest("tr").lastElementChild === b.closest("td")));
  check("models: trash buttons carry the repo_id",
    trashBtns.map(b => b.dataset.delModel).join(",")
    === "Qwen/Qwen3-Embedding-0.6B-GGUF,unsloth/Qwen3.8-27B-GGUF");
  // Cancelled confirm: no delete POST, row stays.
  const unslothTrash = trashBtns.find(b => b.dataset.delModel === "unsloth/Qwen3.8-27B-GGUF");
  let confirmMsg = "";
  domM.window.confirm = (msg) => { confirmMsg = msg; return false; };
  unslothTrash.click();
  await sleep(100);
  check("models: confirm dialog names the model and warns IRREVERSIBLE",
    /unsloth\/Qwen3\.8-27B-GGUF/.test(confirmMsg) && /IRREVERSIBLE/.test(confirmMsg)
    && /permanently deletes/.test(confirmMsg), confirmMsg.slice(0, 120));
  check("models: cancelling the confirm sends no delete POST",
    !M.calls.some(c => c.url === "/api/models/delete"));
  check("models: cancelled row stays in the list", /unsloth\/Qwen3\.8-27B-GGUF/.test(dM.querySelector("#modelsList").textContent));
  // Confirmed: delete POST with the repo_id, row removed after refresh.
  domM.window.confirm = () => true;
  unslothTrash.click();
  await sleep(300);
  check("models: confirmed trash POSTs /api/models/delete with repo_id",
    M.calls.some(c => c.url === "/api/models/delete" && c.method === "POST" && c.body && c.body.repo_id === "unsloth/Qwen3.8-27B-GGUF"));
  check("models: deleted row disappears after refresh",
    !/unsloth\/Qwen3\.8-27B-GGUF/.test(dM.querySelector("#modelsList").textContent)
    && /Qwen\/Qwen3-Embedding-0\.6B-GGUF/.test(dM.querySelector("#modelsList").textContent));
  check("models: status confirms the uninstall",
    /Uninstalled unsloth\/Qwen3\.8-27B-GGUF/.test(dM.querySelector("#modelsStatus").textContent));
  // Manual refresh button re-fetches the list.
  const beforeRefresh = M.calls.filter(c => c.url === "/api/models").length;
  dM.querySelector("#refreshModelsBtn").click();
  await sleep(200);
  check("models: manual Refresh re-fetches /api/models",
    M.calls.filter(c => c.url === "/api/models").length > beforeRefresh);
  domM.window.close();

  /* ---------- Scenario R: Config reorder + Run Instance layout/adapters ---------- */
  console.log("\nScenario R: Config card reorder + Run Instance layout");
  const R = makeData(true);
  const domR = buildDom(R);
  const dR = domR.window.document;
  await sleep(400);
  const cardNames = () => Array.from(dR.querySelectorAll("#modelsForm .model-card"))
    .map(c => (c.querySelector('[data-mf="name"]') || {}).value);
  const cardUp = i => dR.querySelectorAll("#modelsForm .model-card")[i].querySelector('[data-move="-1"]');
  const cardDown = i => dR.querySelectorAll("#modelsForm .model-card")[i].querySelector('[data-move="1"]');
  check("config: cards start in config order", JSON.stringify(cardNames()) === JSON.stringify(["qwen-local", "embed-local"]), JSON.stringify(cardNames()));
  check("config: first card up-arrow greyed out (disabled), down enabled",
    cardUp(0).disabled && !cardDown(0).disabled);
  check("config: last card down-arrow greyed out (disabled), up enabled",
    cardDown(1).disabled && !cardUp(1).disabled);
  check("config: every card has a drag handle", dR.querySelectorAll("#modelsForm .drag-handle").length === 2);
  check("config: arrows sit between the drag handle and the model name",
    Array.from(dR.querySelectorAll("#modelsForm .model-card")).every(c => {
      const kids = [...c.querySelector("h3").children];
      const h = kids.findIndex(el => el.classList.contains("drag-handle"));
      const up = kids.findIndex(el => el.dataset.move === "-1");
      const down = kids.findIndex(el => el.dataset.move === "1");
      const name = kids.findIndex(el => el.dataset.hd !== undefined);
      return h === 0 && up === 1 && down === 2 && name === 3;
    }));
  cardDown(0).click();   // move qwen-local below embed-local
  check("config: down-arrow moves the card below the next model",
    JSON.stringify(cardNames()) === JSON.stringify(["embed-local", "qwen-local"]), JSON.stringify(cardNames()));
  check("config: arrow states refresh after a move",
    cardUp(0).disabled && cardDown(0).disabled === false && cardUp(1).disabled === false && cardDown(1).disabled);
  cardUp(1).click();     // move it back up
  check("config: up-arrow moves the card above the previous model",
    JSON.stringify(cardNames()) === JSON.stringify(["qwen-local", "embed-local"]), JSON.stringify(cardNames()));
  // Drag & drop: drag qwen-local onto embed-local's lower half (drop-after).
  const [srcCard, dstCard] = dR.querySelectorAll("#modelsForm .model-card");
  const dt = { effectAllowed: '', dropEffect: '', setData() {} };  // jsdom has no DataTransfer
  const mkDrag = (type, target, clientY) => {
    const ev = new domR.window.Event(type, {bubbles: true, cancelable: true});
    Object.defineProperty(ev, 'dataTransfer', {value: dt});
    Object.defineProperty(ev, 'clientY', {value: clientY});
    target.dispatchEvent(ev);
  };
  mkDrag('dragstart', srcCard, 0);
  mkDrag('dragover', dstCard, 10000);   // below midpoint -> drop-after
  mkDrag('drop', dstCard, 10000);
  mkDrag('dragend', srcCard, 0);
  check("config: drag-and-drop reorders cards",
    JSON.stringify(cardNames()) === JSON.stringify(["embed-local", "qwen-local"]), JSON.stringify(cardNames()));
  domR.window.close();

  // Run Instance: top row inline (Port | Default | Preload), kind-sorted
  // LLMs table, Adapters table at the end.
  const R2 = makeData(true);
  // deliberately unsorted: embedding first, then two chat models
  R2.config.models = [
    { name: "r-emb", command: "x", kind: "embedding", env: {} },
    { name: "r-chat-a", command: "x", kind: "chat", env: {} },
    { name: "r-chat-b", command: "x", kind: "chat", env: {} }
  ];
  const domR2 = buildDom(R2);
  const dR2 = domR2.window.document;
  await sleep(400);
  const runRows = Array.from(dR2.querySelectorAll("#runModels tbody tr"))
    .map(tr => tr.querySelector(".runModel").value);
  check("run: LLMs rendered as a table with toggles",
    dR2.querySelectorAll("#runModels tbody tr").length === 3
    && dR2.querySelectorAll("#runModels .runModel").length === 3);
  check("run: LLMs sorted chat first, embedding last",
    JSON.stringify(runRows) === JSON.stringify(["r-chat-a", "r-chat-b", "r-emb"]), JSON.stringify(runRows));
  check("run: no Size/Files columns in the LLMs table",
    !/Size|Files/.test(dR2.querySelector("#runModels").textContent));
  check("run: form stacks full-width sections (not a multi-column grid)",
        !dR2.querySelector("#runForm").classList.contains("fgrid"));
  const topRow = dR2.querySelector("#runPort").closest(".row");
  check("run: Port, Default and Preload are in one inline row",
    !!topRow && !!topRow.querySelector("#runDefault") && !!topRow.querySelector("#runPreload"));
  check("run: top row is top-aligned so the Default label lines up with Port/Preload",
    topRow.style.alignItems === "flex-start");
  const adapterRows = Array.from(dR2.querySelectorAll("#runAdapters tbody tr"));
  check("run: Adapters list rendered after the LLMs, with a toggle",
    !!dR2.querySelector("#runAdapters") && adapterRows.length === 1
    && !!adapterRows[0].querySelector(".runAdapter")
    && dR2.querySelector("#runForm").textContent.indexOf("LLMs to include")
      < dR2.querySelector("#runForm").textContent.indexOf("Adapters"));
  // Launch: check the codex toggle (initially off), run the instance, and
  // expect a toggle POST for codex on the new port.
  const codexToggle = dR2.querySelector('#runAdapters .runAdapter[data-name="codex"]');
  check("run: codex toggle starts unchecked (disabled in config)",
    !!codexToggle && !codexToggle.checked);
  codexToggle.checked = true;
  dR2.querySelector("#runBtn").click();
  await sleep(300);
  check("run: started instance POSTs /api/run-instance",
    R2.calls.some(c => c.url === "/api/run-instance" && c.method === "POST"));
  check("run: checked adapter is launched via /api/adapters/toggle on the new port",
    R2.calls.some(c => c.url === "/api/adapters/toggle" && c.method === "POST"
      && c.body && c.body.name === "codex" && c.body.enabled === true
      && c.body.port === 18591),
    JSON.stringify(R2.calls.filter(c => c.url.includes("toggle"))));
  domR2.window.close();

  /* ---------- Scenario E: transient starting/stopping tags ---------- */
  console.log("\nScenario E: yellow starting/stopping tags on the overview");
  const E = makeData(true);
  E.instances = {
    default: { port: 18800, path: "/cfg/states.yaml", running: true },
    instances: [{
      port: 18800, base_url: "http://127.0.0.1:18800", reached: true, pid: 888,
      sources: ["pidfile"], active: "m-active",
      models: [
        { name: "m-start", kind: "chat", external: false, port: 18123, pid: 1, active: false, running: true, state: "starting",
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "m-stop", kind: "chat", external: false, port: 18124, pid: 2, active: false, running: true, state: "stopping",
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "m-active", kind: "chat", external: false, port: 18125, pid: 3, active: true, running: true, state: "stopping",
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "m-plain", kind: "chat", external: false, port: 18126, pid: null, active: false, running: false,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "m-weird", kind: "chat", external: false, port: 18127, pid: 5, active: false, running: true, state: "restarting",
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } }
      ]
    }],
    suggested_port: 18801, version: "0.1"
  };
  const domE = buildDom(E);
  const dE = domE.window.document;
  await sleep(500);
  const rowsE = Array.from(dE.querySelectorAll("#instances table tr"));
  const rowStart = rowsE.find(tr => tr.textContent.includes("m-start"));
  const rowStop = rowsE.find(tr => tr.textContent.includes("m-stop"));
  const rowActive = rowsE.find(tr => tr.textContent.includes("m-active"));
  const rowPlain = rowsE.find(tr => tr.textContent.includes("m-plain"));
  const rowWeird = rowsE.find(tr => tr.textContent.includes("m-weird"));
  check("tags: m-start row rendered", !!rowStart);
  check("tags: starting model shows 'starting' badge",
        !!rowStart && !!rowStart.querySelector(".badge.starting")
        && rowStart.querySelector(".badge.starting").textContent.trim() === "starting");
  check("tags: starting model has NO 'running' badge (tag takes its place)",
        !!rowStart && !rowStart.querySelector(".badge.running"));
  check("tags: stopping model shows 'stopping' badge",
        !!rowStop && !!rowStop.querySelector(".badge.stopping")
        && rowStop.querySelector(".badge.stopping").textContent.trim() === "stopping");
  check("tags: stopping model has NO 'running' badge",
        !!rowStop && !rowStop.querySelector(".badge.running"));
  check("tags: ACTIVE model mid-restart shows 'active' AND 'stopping' (alongside)",
        !!rowActive && !!rowActive.querySelector(".badge.active")
        && !!rowActive.querySelector(".badge.stopping"));
  check("tags: settled model shows 'stopped', no transient tag",
        !!rowPlain && !!rowPlain.querySelector(".badge.stopped")
        && !rowPlain.querySelector(".badge.starting") && !rowPlain.querySelector(".badge.stopping"));
  check("tags: unknown state falls back to 'running' (no transient badge)",
        !!rowWeird && !!rowWeird.querySelector(".badge.running")
        && !rowWeird.querySelector(".badge.starting") && !rowWeird.querySelector(".badge.stopping"));
  domE.window.close();

  /* ---------- Scenario F: per-model force-stop button (running router-owned models) ---------- */
  console.log("\nScenario F: stop button on every running router-owned model");
  const F = makeData(true);
  F.instances = {
    default: { port: 18810, path: "/cfg/f.yaml", running: true },
    instances: [{
      port: 18810, base_url: "http://127.0.0.1:18810", reached: true, pid: 999,
      sources: ["pidfile"], active: "f-active",
      models: [
        { name: "f-active", kind: "chat", external: false, port: 18130, pid: 1, active: true, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-idle", kind: "chat", external: false, port: 18131, pid: 2, active: false, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-ext", kind: "chat", external: true, port: 18132, pid: null, active: true, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-mid", kind: "chat", external: false, port: 18133, pid: 4, active: true, running: true, state: "stopping",
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-down", kind: "chat", external: false, port: 18134, pid: null, active: false, running: false,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-emb", kind: "embedding", external: false, port: 18135, pid: 6, active: false, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } },
        { name: "f-very-long-model-name-that-would-otherwise-push-the-stop-button-onto-a-wrapped-line", kind: "chat", external: false, port: 18136, pid: 7, active: false, running: true,
          llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } }
      ]
    }],
    suggested_port: 18811, version: "0.1"
  };
  const domF = buildDom(F);
  const dF = domF.window.document;
  await sleep(500);
  const rowsF = Array.from(dF.querySelectorAll("#instances table tr"));
  const rowOf = (n) => rowsF.find(tr => tr.textContent.includes(n));
  const rAct = rowOf("f-active"), rIdle = rowOf("f-idle"), rExt = rowOf("f-ext"),
        rMid = rowOf("f-mid"), rDown = rowOf("f-down"), rEmb = rowOf("f-emb");
  check("stopbtn: active model's row has a Stop button", !!rAct && !!rAct.querySelector('[data-stop-model]'));
  check("stopbtn: button carries the instance port + model name",
        !!rAct && rAct.querySelector('[data-stop-model]').dataset.stopModel === "18810"
        && rAct.querySelector('[data-stop-model]').dataset.model === "f-active");
  const btnAct = rAct && rAct.querySelector('[data-stop-model]');
  check("stopbtn: model button is compact icon-only (no text)",
        !!btnAct && btnAct.classList.contains('icon') && btnAct.textContent.trim() === "■");
  check("stopbtn: instance-level stop button keeps its text label",
        !!dF.querySelector('[data-stop]') && /Stop/.test(dF.querySelector('[data-stop]').textContent));
  check("stopbtn: ANY running router-owned model gets a button (not just the active one)",
        !!rIdle && !!rIdle.querySelector('[data-stop-model]'));
  check("stopbtn: running embedding model gets a button (it is never 'active')",
        !!rEmb && !!rEmb.querySelector('[data-stop-model]'));
  const rLong = rowOf("f-very-long");
  check("stopbtn: long-named model's button stays in the same nowrap status cell",
        !!rLong && !!rLong.querySelector("td.st button[data-stop-model]"));
  const longSpan = rLong && rLong.querySelector(".mname");
  check("long name: truncating span keeps the FULL name in its tooltip",
        !!longSpan && longSpan.classList.contains("mname")
        && longSpan.getAttribute("title") === "f-very-long-model-name-that-would-otherwise-push-the-stop-button-onto-a-wrapped-line");
  check("stopbtn: external active model has NO button (router never kills externals)",
        !!rExt && !rExt.querySelector('[data-stop-model]'));
  check("stopbtn: model mid-stop (state=stopping) has NO button",
        !!rMid && !rMid.querySelector('[data-stop-model]'));
  check("stopbtn: stopped model has NO button", !!rDown && !rDown.querySelector('[data-stop-model]'));
  rAct.querySelector('[data-stop-model]').click();
  await sleep(150);
  check("stopbtn: click -> POST /api/instances/stop-model {port, model}",
        F.calls.some(c => c.url === "/api/instances/stop-model" && c.method === "POST"
          && c.body && c.body.port === 18810 && c.body.model === "f-active"));
  domF.window.close();

  /* ---------- Scenario G: embedding models excluded from the Default model pickers ---------- */
  console.log("\nScenario G: Default model picker excludes embedding models");
  const G = makeData(true);
  G.config.models = [
    { name: "g-chat-a", command: "x", upstream_model: "g-chat-a", context_length: 4096, kind: "chat" },
    { name: "g-emb", command: "x", upstream_model: "g-emb", context_length: 4096, kind: "embedding" },
    { name: "g-chat-c", command: "x", upstream_model: "g-chat-c", context_length: 4096, kind: "chat" }
  ];
  G.config.router.default_model = "g-chat-a";
  const domG = buildDom(G);
  const dG = domG.window.document;
  await sleep(400);
  const selG = dG.querySelector('#routerForm [data-field="default_model"]');
  const valsG = Array.from(selG.options).map(o => o.value);
  check("picker: options are the chat models only",
        JSON.stringify(valsG) === JSON.stringify(["g-chat-a", "g-chat-c"]), JSON.stringify(valsG));
  check("picker: embedding model absent from the list", !valsG.includes("g-emb"));
  check("picker: configured chat default is selected", selG.value === "g-chat-a");
  check("picker: no warning for a valid chat default",
        !/embedding model/.test(selG.parentElement.textContent));
  // Run Instance form: the default picker excludes embeddings too, and the
  // include-checkbox sync keeps them out.
  const runSel = dG.querySelector("#runDefault");
  const runVals = Array.from(runSel.options).map(o => o.value);
  check("run form: default picker excludes the embedding model",
        !runVals.includes("g-emb") && runVals.includes("g-chat-a") && runVals.includes("g-chat-c"),
        JSON.stringify(runVals));
  const cbA = Array.from(dG.querySelectorAll("#runModels .runModel")).find(c => c.value === "g-chat-a");
  cbA.click();   // uncheck -> change -> syncRunDefault
  await sleep(50);
  const runVals2 = Array.from(runSel.options).map(o => o.value);
  check("run form: sync keeps only the checked chat models",
        JSON.stringify(runVals2) === JSON.stringify(["g-chat-c"]), JSON.stringify(runVals2));
  domG.window.close();

  // Variant: the configured default IS an embedding model — it must not be
  // listed; the warning explains the rewrite on save.
  const G2 = makeData(true);
  G2.config.models = G.config.models;
  G2.config.router.default_model = "g-emb";
  const domG2 = buildDom(G2);
  const dG2 = domG2.window.document;
  await sleep(400);
  const selG2 = dG2.querySelector('#routerForm [data-field="default_model"]');
  const valsG2 = Array.from(selG2.options).map(o => o.value);
  check("picker(emb-default): embedding default NOT listed", !valsG2.includes("g-emb"), JSON.stringify(valsG2));
  check("picker(emb-default): first chat model is the would-be save value",
        selG2.value === "g-chat-a", String(selG2.value));
  check("picker(emb-default): warning explains the rewrite",
        /embedding model/.test(selG2.parentElement.textContent)
        && /g-chat-a/.test(selG2.parentElement.textContent),
        selG2.parentElement.textContent.slice(0, 160));
  domG2.window.close();

  // ---- Header: Check-for-updates + dashboard Restart buttons. LAST block on
  // purpose: the restart click starts a background /health poll whose fetches
  // must not perturb any earlier call assertions.
  const H = makeData();
  const domH = buildDom(H);
  const dH = domH.window.document;
  await sleep(400);
  check("header has Check-for-updates button", !!dH.querySelector('#checkUpdBtn'));
  check("header has dashboard Restart button", !!dH.querySelector('#dashRestartBtn'));
  const hbtns = Array.from(dH.querySelectorAll('header button')).map(x => x.id);
  check("header buttons sit beside the theme toggle",
        hbtns.includes('checkUpdBtn') && hbtns.includes('dashRestartBtn')
        && hbtns.indexOf('themeBtn') === hbtns.length - 1
        && hbtns.indexOf('checkUpdBtn') < hbtns.indexOf('dashRestartBtn'));
  dH.querySelector('#checkUpdBtn').click();
  await sleep(150);
  check("Check for updates -> GET /api/update/check",
        H.calls.some(c => c.url === "/api/update/check" && c.method === "GET"));
  check("Check for updates -> status shows the newer release",
        /update available: v1\.18\.0/.test(dH.querySelector("#updStatus").textContent));
  // the result fades out after 60 s — fast-forward that timer
  const origST = domH.window.setTimeout.bind(domH.window);
  let clearFn = null;
  domH.window.setTimeout = (fn, ms, ...a) =>
    ms === 60000 ? (clearFn = fn, origST(fn, 10, ...a)) : origST(fn, ms, ...a);
  dH.querySelector('#checkUpdBtn').click();
  await sleep(150);
  check("Check for updates -> status auto-clears after 60 s",
        clearFn !== null && dH.querySelector("#updStatus").textContent === "");
  dH.querySelector('#dashRestartBtn').click();
  await sleep(150);
  check("dashboard Restart -> POST /api/dashboard/restart",
        H.calls.some(c => c.url === "/api/dashboard/restart" && c.method === "POST"));
  check("dashboard Restart -> busy state on the button",
        /restarting/.test(dH.querySelector("#dashRestartBtn").textContent));
  domH.window.close();

  /* ---------- Adapters tab (rendering + toggle) ---------- */
  console.log("Scenario: Adapters tab");
  const AD = makeData(true);
  const domAd = buildDom(AD);
  const wAd = domAd.window, dAd = wAd.document;
  await sleep(500); // let init() resolve its fetches
  check("adapters: tab button present", !!dAd.querySelector('.tabs button[data-tab="adapters"]'));
  dAd.querySelector('.tabs button[data-tab="adapters"]').click();
  await sleep(250); // let refreshAdapters fetches resolve
  check("adapters: section activated on tab click",
        dAd.querySelector("#tab-adapters").classList.contains("active"));
  check("adapters: instance selector populated for the running instance",
        dAd.querySelector("#adapterInst").options.length === 1
        && dAd.querySelector("#adapterInst").value === "18590");
  const adRow = dAd.querySelector('#adapters [data-adapter-toggle="codex"]');
  check("adapters: codex row rendered with a toggle", !!adRow);
  check("adapters: toggle unchecked when the adapter is disabled", !!adRow && adRow.checked === false);
  const adText = dAd.querySelector("#adapters").textContent;
  check("adapters: row shows a stopped badge", /stopped/.test(adText));
  check("adapters: row shows the not-started-by-router owner state",
        /not started by the router/.test(adText));
  // bind-address inputs render with the adapter's current host/port
  check("adapters: bind host input rendered with current value",
        (dAd.querySelector('#adapters [data-adapter-host="codex"]') || {}).value === "0.0.0.0");
  check("adapters: bind port input rendered with current value",
        (dAd.querySelector('#adapters [data-adapter-target="codex"]') || {}).value === "8790");
  check("adapters: bind Save button rendered",
        !!dAd.querySelector('#adapters [data-adapter-save="codex"]'));
  // model-mapping editor (codex): rows render from the effective mapping
  const mapRoot = dAd.querySelector('#adapters [data-adapter-map="codex"]');
  check("adapters: mapping editor rendered for codex", !!mapRoot);
  check("adapters: mapping rows rendered (object + string values)",
        !!mapRoot && mapRoot.querySelectorAll("[data-map-row]").length === 2);
  const mapAlias0 = mapRoot && mapRoot.querySelector("[data-map-row] [data-map-alias]");
  check("adapters: first mapping alias rendered", !!mapAlias0 && mapAlias0.value === "gpt-6.3-astra");
  const mapUp0 = mapRoot && mapRoot.querySelector("[data-map-row] [data-map-upstream]");
  check("adapters: first mapping upstream rendered", !!mapUp0 && mapUp0.value === "Qwen4-35B-A3B:Q4_XL");
  check("adapters: mapping default input populated",
        !!mapRoot && mapRoot.querySelector("[data-map-default]").value === "gpt-6.3-astra");
  // status lines auto-hide after STATUS_TTL_MS (production: 30s); tests
  // shorten it so the expiry is observable
  wAd.STATUS_TTL_MS = 1200;
  // Add mapping -> a new empty row appears
  mapRoot.querySelector("[data-map-add]").click();
  await sleep(50);
  check("adapters: Add mapping appends a row",
        mapRoot.querySelectorAll("[data-map-row]").length === 3);
  // edit the new row + Save -> POST /api/adapters/mapping carries models + default
  const mapRows = mapRoot.querySelectorAll("[data-map-row]");
  const mapNew = mapRows[mapRows.length - 1];
  mapNew.querySelector("[data-map-alias]").value = "gpt-new";
  mapNew.querySelector("[data-map-upstream]").value = "SomeModel:Q4";
  mapRoot.querySelector("[data-map-save]").click();
  await sleep(150);
  const adStMap = dAd.querySelector("#adStatus");
  check("adapters: Save mapping shows a green status line",
        /ok/.test(adStMap.className) && /Mapping saved/.test(adStMap.textContent));
  const mapCall = AD.calls.find(c => c.url === "/api/adapters/mapping" && c.method === "POST");
  check("adapters: Save mapping -> POST /api/adapters/mapping {port, name}",
        !!mapCall && mapCall.body && mapCall.body.port === 18590 && mapCall.body.name === "codex");
  check("adapters: Save mapping body carries edited models (new string + preserved description) + default",
        !!mapCall && mapCall.body.models
        && mapCall.body.models["gpt-new"] === "SomeModel:Q4"
        && mapCall.body.models["gpt-6.3-astra"]
        && mapCall.body.models["gpt-6.3-astra"].upstream === "Qwen4-35B-A3B:Q4_XL"
        && mapCall.body.models["gpt-6.3-astra"].description === "Flagship"
        && mapCall.body.default_model === "gpt-6.3-astra");
  // change the bind address + Save -> POST carries host + target_port
  dAd.querySelector('#adapters [data-adapter-host="codex"]').value = "127.0.0.1";
  dAd.querySelector('#adapters [data-adapter-target="codex"]').value = "9100";
  dAd.querySelector('#adapters [data-adapter-save="codex"]').click();
  await sleep(200);
  check("adapters: Save -> POST /api/adapters/toggle {port, name, host, target_port}",
        AD.calls.some(c => c.url === "/api/adapters/toggle" && c.method === "POST"
          && c.body && c.body.port === 18590 && c.body.name === "codex"
          && c.body.host === "127.0.0.1" && c.body.target_port === 9100));
  // flip the toggle on (re-query: the Save re-rendered the row) -> starts via the router
  const adRow2 = dAd.querySelector('#adapters [data-adapter-toggle="codex"]');
  adRow2.checked = true;
  adRow2.dispatchEvent(new wAd.Event("change"));
  await sleep(200);
  check("adapters: toggle is greyed out and unclickable while starting",
        dAd.querySelector('#adapters [data-adapter-toggle="codex"]').disabled === true);
  check("adapters: toggle -> POST /api/adapters/toggle {port:18590, name:'codex', enabled:true}",
        AD.calls.some(c => c.url === "/api/adapters/toggle" && c.method === "POST"
          && c.body && c.body.port === 18590 && c.body.name === "codex" && c.body.enabled === true));
  await sleep(800);   // past the first settle poll (~+800ms)
  const adStTog = dAd.querySelector("#adStatus");
  check("adapters: toggle status survives the settle polls (not wiped mid-restart)",
        /ok/.test(adStTog.className) && adStTog.textContent.length > 0);
  await sleep(600);   // ~+1400 total: card settled, status past its TTL
  // settle polling regression: the router restarts adapters asynchronously, so
  // the card must reach the settled running state WITHOUT a manual page refresh
  // (a single re-render used to race the restart and leave the stale card up)
  await sleep(1400);
  const adText3 = dAd.querySelector("#adapters").textContent;
  const adRow3 = dAd.querySelector('#adapters [data-adapter-toggle="codex"]');
  check("adapters: settle polling refreshes the card to running without a page reload",
        /running/.test(adText3) && /4242/.test(adText3));
  check("adapters: settle re-render keeps the toggle checked", !!adRow3 && adRow3.checked === true);
  check("adapters: toggle re-enabled once the state settles", !!adRow3 && adRow3.disabled === false);
  // disable cycle: the switch must flip to unchecked + stopped without a
  // reload even though the first read lags (stale enabled flag)
  const adRow4 = dAd.querySelector('#adapters [data-adapter-toggle="codex"]');
  adRow4.checked = false;
  adRow4.dispatchEvent(new wAd.Event("change"));
  await sleep(400);
  const adStOff = dAd.querySelector("#adStatus");
  check("adapters: disable shows a green status line right away",
        /ok/.test(adStOff.className) && adStOff.textContent.length > 0);
  await sleep(1000);   // past the 1200ms TTL: the line clears itself
  const adRow5 = dAd.querySelector('#adapters [data-adapter-toggle="codex"]');
  const adText4 = dAd.querySelector("#adapters").textContent;
  check("adapters: disable settle flips the switch off and the badge to stopped without a reload",
        !!adRow5 && adRow5.checked === false && /stopped/.test(adText4));
  // an empty success message must not render an empty coloured bar
  const adStatus = dAd.querySelector("#adStatus");
  check("adapters: empty status line stays hidden (no empty green bar)",
        !!adStatus && adStatus.className === "status" && adStatus.textContent === "");
  domAd.window.close();

  /* ---------- Download tab (rendering + start/stop/log) ---------- */
  console.log("Scenario: Download tab");
  const DL = makeData(true);
  const domDl = buildDom(DL);
  const wDl = domDl.window, dDl = wDl.document;
  await sleep(500); // let init() resolve its fetches
  const tabBtns = [...dDl.querySelectorAll(".tabs button")].map(b => b.dataset.tab);
  check("downloads: tab button present", tabBtns.includes("download"));
  check("downloads: tab sits between Config and Adapters",
        tabBtns.indexOf("config") < tabBtns.indexOf("download")
        && tabBtns.indexOf("download") < tabBtns.indexOf("adapters"));
  dDl.querySelector('.tabs button[data-tab="download"]').click();
  await sleep(250); // let refreshDownloads resolve
  check("downloads: section activated on tab click",
        dDl.querySelector("#tab-download").classList.contains("active"));
  check("downloads: running row rendered from the API list",
        /unsloth\/Qwen3\.8-27B-GGUF:UD-Q4_K_M/.test(dDl.querySelector("#dlList").textContent)
        && /downloading/.test(dDl.querySelector("#dlList").textContent));
  check("downloads: running row offers Stop and Log",
        !!dDl.querySelector('#dlList [data-dl-stop="dl-1"]')
        && !!dDl.querySelector('#dlList [data-dl-log="dl-1"]'));
  // empty command is rejected with a red bar, no POST
  dDl.querySelector("#dlCommand").value = "";
  dDl.querySelector("#dlStart").click();
  await sleep(120);
  check("downloads: empty command shows an error and sends no POST",
        /err/.test(dDl.querySelector("#dlStatus").className)
        && !DL.calls.some(c => c.url === "/api/downloads" && c.method === "POST"));
  // start a download: POST carries the command; the row appears after refresh
  dDl.querySelector("#dlCommand").value = "hf download hf://unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/";
  dDl.querySelector("#dlName").value = "qwen4";
  dDl.querySelector("#dlStart").click();
  await sleep(250);
  check("downloads: Start POSTs /api/downloads {command,name}",
        DL.calls.some(c => c.url === "/api/downloads" && c.method === "POST"
          && c.body && c.body.command.includes("hf download") && c.body.name === "qwen4"));
  check("downloads: green status line after start",
        /ok/.test(dDl.querySelector("#dlStatus").className));
  check("downloads: inputs cleared after start",
        dDl.querySelector("#dlCommand").value === "" && dDl.querySelector("#dlName").value === "");
  check("downloads: new row rendered in the list",
        /qwen4/.test(dDl.querySelector("#dlList").textContent)
        && !!dDl.querySelector('#dlList [data-dl-stop="dl-2"]'));
  // Constructor: engine selector shows installed state, model builds a preview
  // with explicit host/port, and Start POSTs engine+model (no command field).
  check("downloads: engine selector lists splash/llama.cpp/hf with install state",
        dDl.querySelectorAll("#dlEngine option").length === 3
        && /not installed/.test([...dDl.querySelectorAll("#dlEngine option")].find(o => o.value === "llama").textContent));
  check("downloads: first installed engine preselected", dDl.querySelector("#dlEngine").value === "splash");
  dDl.querySelector("#dlModel").value = "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M";
  dDl.querySelector("#dlModel").dispatchEvent(new wDl.Event("input", {bubbles: true}));
  await sleep(200);
  check("downloads: preview builds a splash command with backend-chosen host+port",
        dDl.querySelector("#dlPreview").textContent
          === "splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --host 127.0.0.1 --port 18080",
        dDl.querySelector("#dlPreview").textContent);
  check("downloads: no manual host/port inputs (backend chooses them)",
        !dDl.querySelector("#dlHost") && !dDl.querySelector("#dlPort"));
  dDl.querySelector("#dlStart").click();
  await sleep(250);
  check("downloads: constructor Start POSTs engine+model only (no command/host/port)",
        DL.calls.some(c => c.url === "/api/downloads" && c.method === "POST"
          && c.body && c.body.engine === "splash"
          && c.body.model === "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"
          && !("command" in c.body) && !("host" in c.body) && !("port" in c.body)),
        JSON.stringify(DL.calls.filter(c => c.url === "/api/downloads").pop()));
  // hf previews a bare download; the model field is cleared after a start.
  dDl.querySelector("#dlEngine").value = "hf";
  dDl.querySelector("#dlModel").value = "org/repo:Q4_K_M";
  dDl.querySelector("#dlEngine").dispatchEvent(new wDl.Event("change", {bubbles: true}));
  await sleep(200);
  check("downloads: hf previews 'hf download org/repo'",
        dDl.querySelector("#dlPreview").textContent === "hf download org/repo",
        dDl.querySelector("#dlPreview").textContent);
  // log viewer: clicking Log shows the tail pre with the command's output
  dDl.querySelector('#dlList [data-dl-log="dl-1"]').click();
  await sleep(200);
  check("downloads: Log click reveals the log pre with output",
        dDl.querySelector("#dlLog").style.display === "block"
        && /fetching 45%/.test(dDl.querySelector("#dlLog").textContent));
  dDl.querySelector('#dlList [data-dl-log="dl-1"]').click();
  await sleep(150);
  check("downloads: Log click again hides the log pre",
        dDl.querySelector("#dlLog").style.display === "none");
  // stop a running download: POST stop, badge flips to stopped, Stop disappears
  dDl.querySelector('#dlList [data-dl-stop="dl-1"]').click();
  await sleep(250);
  check("downloads: Stop POSTs /api/downloads/dl-1/stop",
        DL.calls.some(c => c.url === "/api/downloads/dl-1/stop" && c.method === "POST"));
  const dlText = dDl.querySelector("#dlList").textContent;
  check("downloads: stopped row shows the stopped badge and no Stop button",
        /stopped/.test(dlText) && !dDl.querySelector('#dlList [data-dl-stop="dl-1"]'));
  // history management: per-row trash icon (top-right) + Clear history
  check("downloads: every row carries a trash icon",
        dDl.querySelectorAll('#dlList [data-dl-del]').length >= 1);
  check("downloads: Start/Clear live in their own action row, not the explicit-command row",
        dDl.querySelector("#dlStart").parentElement !== dDl.querySelector("#dlCommand").parentElement
        && dDl.querySelector("#dlClear").parentElement === dDl.querySelector("#dlStart").parentElement
        && dDl.querySelector("#dlStart").parentElement.style.borderTop !== "");
  const dlRowHdr = dDl.querySelector('#dlList [data-dl-del="dl-1"]').closest(".row");
  check("downloads: trash icon sits at the row's top-right corner",
        dlRowHdr.lastElementChild === dDl.querySelector('#dlList [data-dl-del="dl-1"]'));
  dDl.querySelector('#dlList [data-dl-del="dl-3"]').click();
  await sleep(250);
  check("downloads: trash POSTs delete and drops the row",
        DL.calls.some(c => c.url === "/api/downloads/dl-3/delete" && c.method === "POST")
        && !dDl.querySelector('#dlList [data-dl-del="dl-3"]'));
  dDl.querySelector("#dlClear").click();
  await sleep(250);
  check("downloads: Clear history POSTs clear and empties the list",
        DL.calls.some(c => c.url === "/api/downloads/clear" && c.method === "POST")
        && /No downloads yet/.test(dDl.querySelector("#dlList").textContent));
  domDl.window.close();

  // Scenario: Overview model rows sorted chat->embedding, then context low->high
  {
    const S = makeData(true);
    const mk = (name, kind, ctx) => ({ name, kind, external: true, port: 18510,
      pid: null, active: false, running: false, state: "stopped",
      context_length: ctx,
      llm: { pp_current: null, tg_current: null, pp_avg: null, tg_avg: null } });
    // deliberately unsorted: embedding first, big chat before small, a chat
    // with no context, and a third kind that should trail both groups
    S.instances.instances[0].models = [
      mk("emb-8k", "embedding", 8192),
      mk("chat-256k", "chat", 262144),
      mk("chat-4k", "chat", 4096),
      mk("emb-4k", "embedding", 4096),
      mk("chat-128k", "chat", 131072),
      mk("chat-unk", "chat", null),
      mk("rerank-4k", "rerank", 4096),
    ];
    const domS = buildDom(S);
    const dS = domS.window.document;
    await sleep(500); // let init() resolve /api/instances and render Overview
    const rows = [...dS.querySelectorAll("#instances tbody tr")]
      .filter(tr => { const th = tr.closest("table")?.querySelector("th"); return th && th.textContent.trim() === "Model"; })
      .map(tr => {
      const cells = [...tr.children].map(td => td.textContent.trim());
      return { name: cells[0], ctx: cells[1], kind: cells[2] };
    });
    check("overview: model rows sorted chat->embedding, context low->high",
          JSON.stringify(rows.map(r => r.name))
            === JSON.stringify(["chat-4k", "chat-128k", "chat-256k", "chat-unk",
                                "emb-4k", "emb-8k", "rerank-4k"]),
          JSON.stringify(rows.map(r => r.name)));
    check("overview: sorted contexts display 4K, 128K, 256K, —, 4K, 8K, 4K",
          JSON.stringify(rows.map(r => r.ctx))
            === JSON.stringify(["4K", "128K", "256K", "—", "4K", "8K", "4K"]),
          JSON.stringify(rows.map(r => r.ctx)));
    check("overview: kind badges follow the sorted order",
          JSON.stringify(rows.map(r => r.kind))
            === JSON.stringify(["chat", "chat", "chat", "chat",
                                "embedding", "embedding", "rerank"]),
          JSON.stringify(rows.map(r => r.kind)));
    domS.window.close();
  }

  console.log(`\nRESULT: ${passes} passed, ${failures} failed`);
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error("test crashed:", e); process.exit(1); });
