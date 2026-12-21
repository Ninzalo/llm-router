#!/usr/bin/env python3
"""codex-adapter — front llm-router with GPT-style model names.

The ChatGPT (Codex) app's custom-provider support speaks the OpenAI API and
expects GPT-family model names; llm-router serves local models under their
real names. This adapter sits in between:

    ChatGPT app  ->  codex-adapter (0.0.0.0:8790)  ->  llm-router (127.0.0.1:8787)

Endpoints (both ``/v1/...`` and bare ``/...`` forms are accepted, so any
client base-URL convention works):

    GET  /v1/models             masked model list (GPT-style ids)
    GET  /v1/models/<id>        one masked model
    POST /v1/chat/completions   proxied; model ids rewritten both ways
                                (streaming SSE passed through, model field masked)
    POST /v1/responses          OpenAI Responses API, translated to/from chat
                                completions (streaming + non-streaming):
                                - function AND custom tools, incl. the app's
                                  ``additional_tools`` input items and
                                  ``namespace`` tool groups (flattened);
                                - custom tools are surfaced as proper
                                  ``custom_tool_call`` items with their free-form
                                  ``input`` unwrapped from the internal
                                  {"input": ...} argument wrapper;
                                - ``reasoning_content`` deltas (thinking models)
                                  become ``reasoning`` output items with
                                  summary text — never output text;
                                - ``previous_response_id`` via a small
                                  in-memory LRU store.
    POST /v1/embeddings         proxied (model mapped / defaulted)
    GET  /health                adapter + upstream status

Design notes:
  * The ChatGPT app (Codex CLI inside it, wire_api=responses) declares its
    tools as ``additional_tools`` input items whose ``tools`` arrays contain
    ``namespace`` groups wrapping ``custom``/``function`` tool defs. Custom
    tools take free-form text input; chat completions requires JSON-object
    arguments, so each custom tool is presented to the model as a function
    with a single required string property ``input``. When the model calls
    it, the wrapper is unwrapped back to raw text for the ``custom_tool_call``
    item the app receives (and re-wrapped when replaying history).
  * ``reasoning_content`` deltas on the plain chat/completions proxy path
    pass through untouched.
  * Stdlib only; Python 3.9+.
"""

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__version__ = "1.2.1"

LOG = logging.getLogger("codex-adapter")

DEFAULT_CONFIG = {
    "listen": {"host": "0.0.0.0", "port": 8790},
    "upstream": "http://127.0.0.1:8787/v1",
    "api_key": None,            # if set, clients must send Bearer ***
    "upstream_api_key": None,   # if set, sent as Bearer *** upstream
    "embedding_model": "qwen3-embedding",  # default for /v1/embeddings
    "fallback_to_default": True,  # unknown model -> default model instead of 404
    "default_model": None,      # alias; defaults to the first chat model
    "request_timeout": 600,     # seconds (per socket op) for upstream calls
    "store_limit": 64,          # max previous_response_id exchanges kept
    "models": {},               # alias -> upstream name | {upstream, ...}
    # Appended to the system prompt on /v1/responses so the local model keeps
    # acting instead of ending the turn by narrating its next step (the reason
    # Codex sessions stall mid-task). Set to null/"" in config.json to disable.
    "agent_nudge": (
        "Operating agreement: you are an autonomous agent that completes tasks "
        "by calling tools. Never end your turn with a sentence describing an "
        "action you have not executed yet — including \"Let me check...\", "
        "\"I will now...\", \"Now finding...\", \"Clicking it.\", \"Next, "
        "<action>...\", or \"then I'll determine...\". If any sentence in your "
        "reply describes a pending or next action, perform that action with a "
        "tool call in this same reply. This applies most strictly to the final "
        "step of a task: never announce the last click, call, or check and end "
        "the turn — execute it. Only finish with a plain message when the task "
        "is genuinely complete and no action remains."
    ),
}

_ROLE_MAP = {
    "user": "user",
    "assistant": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
}

# Item types that exist in the Responses API but have no local equivalent /
# are not needed for a text completion round trip. (custom_tool_call,
# custom_tool_call_output and additional_tools are handled explicitly.)
_SKIPPED_ITEM_TYPES = {
    "reasoning", "item_reference", "computer_call", "computer_call_output",
    "image_generation_call", "mcp_call", "mcp_call_output",
    "local_shell_call", "local_shell_call_output",
    "tool_search_call", "tool_search_output", "web_search_call",
    "compaction", "configuration_update", "compaction_trigger",
    "context_compaction", "agent_message",
}


def _uid(prefix):
    return prefix + uuid.uuid4().hex[:24]


def _status_of(resp):
    s = getattr(resp, "status", None)
    if s is None:
        s = getattr(resp, "code", None)
    try:
        return int(s)
    except (TypeError, ValueError):
        return 200


class ResponseStore:
    """Small LRU store of Responses-API exchanges for previous_response_id."""

    def __init__(self, cap=64):
        self._d = OrderedDict()
        self._cap = max(1, int(cap))
        self._lock = threading.Lock()

    def put(self, rid, items):
        if not rid:
            return
        with self._lock:
            self._d[rid] = list(items)
            self._d.move_to_end(rid)
            while len(self._d) > self._cap:
                self._d.popitem(last=False)

    def get(self, rid):
        with self._lock:
            return self._d.get(rid)


class AppState:
    def __init__(self, cfg):
        self.cfg = cfg
        upstream = str(cfg.get("upstream") or "").rstrip("/")
        if upstream and not upstream.endswith("/v1"):
            upstream += "/v1"
        self.upstream = upstream
        self.timeout = cfg.get("request_timeout") or 600

        self.models = OrderedDict()  # alias -> spec dict (insertion order)
        for alias, spec in (cfg.get("models") or {}).items():
            if isinstance(spec, str):
                spec = {"upstream": spec}
            if not isinstance(spec, dict):
                continue
            spec = dict(spec)
            spec.setdefault("upstream", alias)
            spec.setdefault("kind", "chat")
            self.models[str(alias).strip()] = spec
        self._by_lower = {a.lower(): a for a in self.models}

        self.default_alias = cfg.get("default_model")
        if self.default_alias not in self.models:
            chat = [a for a, s in self.models.items() if s.get("kind", "chat") == "chat"]
            self.default_alias = chat[0] if chat else next(iter(self.models), None)

        self.store = ResponseStore(cfg.get("store_limit") or 64)

    def resolve(self, name, kind="chat"):
        """Map a client model name to (echo_alias, upstream_name).

        Returns (None, None) when the name is unknown and no fallback applies.
        On fallback the *requested* name is echoed back so the masking stays
        complete from the client's point of view.
        """
        if name is None:
            name = ""
        if not isinstance(name, str):
            name = str(name)
        alias = self._by_lower.get(name.strip().lower())
        if alias is not None:
            return alias, self.models[alias]["upstream"]
        if kind == "chat" and self.cfg.get("fallback_to_default") and self.default_alias:
            spec = self.models[self.default_alias]
            LOG.warning("unknown model %r — falling back to %s (%s)",
                        name, self.default_alias, spec["upstream"])
            return name, spec["upstream"]
        return None, None

    def spec_of(self, name):
        if not isinstance(name, str):
            return None
        alias = self._by_lower.get(name.strip().lower())
        return self.models.get(alias)

    def available(self, kind="chat"):
        return [a for a, s in self.models.items() if s.get("kind", "chat") == kind]


def _upstream_request(state, method, path, body=None, timeout=None, headers=None):
    url = state.upstream + path
    if body is None:
        data = None
    elif isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    else:
        data = json.dumps(body).encode("utf-8")
    req = Request(url, data=data, method=method)
    req.add_header("Accept", "*/*")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    key = state.cfg.get("upstream_api_key")
    if key:
        req.add_header("Authorization", "Bearer " + str(key))
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    return urlopen(req, timeout=timeout or state.timeout)


# --------------------------------------------------------------------------
# translation helpers
# --------------------------------------------------------------------------

def _rewrite_sse_line(line, echo_model):
    """Mask the model field of one SSE ``data:`` line."""
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return line
    payload = stripped[5:].strip()
    if not payload or payload == b"[DONE]":
        return line
    try:
        obj = json.loads(payload.decode("utf-8"))
    except Exception:
        return line
    if not isinstance(obj, dict) or not isinstance(obj.get("model"), str):
        return line
    if obj["model"] == echo_model:
        return line
    obj["model"] = echo_model
    indent = line[: len(line) - len(line.lstrip())]
    if line.endswith(b"\r\n"):
        tail = b"\r\n"
    elif line.endswith(b"\n"):
        tail = b"\n"
    else:
        tail = b""
    return indent + b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + tail


def _rewrite_model_field(data, echo_model):
    """Mask the model field of a buffered JSON body."""
    try:
        obj = json.loads(data.decode("utf-8"))
    except Exception:
        return data
    if isinstance(obj, dict) and isinstance(obj.get("model"), str) and obj["model"] != echo_model:
        obj["model"] = echo_model
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return data


def _flatten_text(content):
    """Responses-API content (str | parts list) -> plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    texts = []
    notes = []
    for part in content:
        if not isinstance(part, dict):
            texts.append(str(part))
            continue
        pt = part.get("type")
        if pt in ("input_text", "output_text", "text", "summary_text"):
            texts.append(part.get("text") or "")
        elif pt in ("input_image", "output_image", "image_url"):
            notes.append("[image omitted]")
        elif pt in ("input_file", "output_file"):
            notes.append("[file omitted]")
        else:
            texts.append("")
    out = "".join(texts)
    if notes:
        out += (("\n" if out else "") + "\n".join(notes))
    return out


def _content_to_chat(content):
    """Responses-API message content -> chat message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    text_parts = []
    mixed = []
    has_non_text = False
    for part in content:
        if not isinstance(part, dict):
            mixed.append({"type": "text", "text": str(part)})
            continue
        pt = part.get("type")
        if pt in ("input_text", "output_text", "text"):
            t = part.get("text") or ""
            text_parts.append(t)
            mixed.append({"type": "text", "text": t})
        elif pt in ("input_image", "image_url"):
            has_non_text = True
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if url:
                mixed.append({"type": "image_url", "image_url": {"url": url}})
            elif part.get("file_id"):
                mixed.append({"type": "text",
                              "text": "[image file_id=%s not resolvable locally]" % part.get("file_id")})
            else:
                mixed.append({"type": "text", "text": "[image]"})
        else:
            mixed.append({"type": "text", "text": "[%s omitted]" % (pt or "part")})
    if not has_non_text:
        return "".join(text_parts)
    return mixed


# Custom tools take free-form text input; chat completions requires JSON
# object arguments, so they are presented to the model as a function with
# this single-property schema and unwrapped on the way back out.
_CUSTOM_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "input": {
            "type": "string",
            "description": "The tool's raw input text, exactly as the tool expects it.",
        },
    },
    "required": ["input"],
}


def _flatten_tool_defs(tools, out, custom_names, seen):
    """Flatten namespace groups; convert function + custom tool defs."""
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")
        if ttype == "namespace":
            _flatten_tool_defs(t.get("tools") or [], out, custom_names, seen)
        elif ttype == "function":
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            name = fn.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            params = fn.get("parameters")
            entry = {"type": "function", "function": {
                "name": name,
                "parameters": params if params is not None
                else {"type": "object", "properties": {}},
            }}
            if fn.get("description"):
                entry["function"]["description"] = fn["description"]
            if fn.get("strict") is not None:
                entry["function"]["strict"] = fn["strict"]
            out.append(entry)
        elif ttype == "custom":
            name = t.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            custom_names.add(name)
            entry = {"type": "function", "function": {
                "name": name,
                "parameters": json.loads(json.dumps(_CUSTOM_INPUT_SCHEMA)),
            }}
            if t.get("description"):
                entry["function"]["description"] = t["description"]
            out.append(entry)
        else:
            LOG.info("dropping unsupported tool type %r (name=%r) — "
                     "not available on local models", ttype, t.get("name"))


def _convert_tools(tools):
    """Tool defs (Responses API shape, any nesting) -> (chat tools, custom names)."""
    out = []
    custom_names = set()
    seen = set()
    _flatten_tool_defs(tools, out, custom_names, seen)
    return out, custom_names


def _extract_item_tools(items):
    """Collect tool defs from ``additional_tools`` input items (the ChatGPT
    app's way of declaring tools mid-conversation)."""
    out = []
    for item in items:
        if isinstance(item, dict) and item.get("type") == "additional_tools":
            defs = item.get("tools")
            if isinstance(defs, list):
                out.extend(defs)
    return out


def _unwrap_custom_input(args_str):
    """Unwrap the internal {"input": "..."} argument wrapper -> raw input."""
    if not args_str:
        return ""
    try:
        obj = json.loads(args_str)
    except Exception:
        return args_str
    if isinstance(obj, dict) and isinstance(obj.get("input"), str):
        return obj["input"]
    return args_str


def _responses_to_chat(body, items, upstream_name, nudge=None):
    """Build a chat-completions request from a Responses-API request.

    Returns (chat_body, custom_tool_names).
    """
    messages = []
    instr = body.get("instructions")
    sys_content = instr.strip() if isinstance(instr, str) and instr.strip() else ""
    if isinstance(nudge, str) and nudge.strip():
        sys_content = ((sys_content + "\n\n" + nudge.strip())
                       if sys_content else nudge.strip())
    if sys_content:
        messages.append({"role": "system", "content": sys_content})

    pending_calls = []

    def flush_calls():
        if pending_calls:
            messages.append({"role": "assistant", "content": None,
                             "tool_calls": list(pending_calls)})
            del pending_calls[:]

    for item in items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype is None and ("role" in item or "content" in item):
            itype = "message"
        if itype == "message":
            flush_calls()
            role = _ROLE_MAP.get(str(item.get("role", "user")).lower(), "user")
            messages.append({"role": role, "content": _content_to_chat(item.get("content"))})
        elif itype == "function_call":
            pending_calls.append({
                "id": item.get("call_id") or _uid("call_"),
                "type": "function",
                "function": {
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments") or "",
                },
            })
        elif itype == "custom_tool_call":
            # Re-wrap the free-form input so history matches what the model
            # emits for this tool (the {"input": ...} wrapper).
            raw_in = item.get("input")
            if raw_in is None:
                raw_in = item.get("arguments") or ""
            if not isinstance(raw_in, str):
                raw_in = json.dumps(raw_in, ensure_ascii=False)
            pending_calls.append({
                "id": item.get("call_id") or _uid("call_"),
                "type": "function",
                "function": {
                    "name": item.get("name") or "",
                    "arguments": json.dumps({"input": raw_in}, ensure_ascii=False),
                },
            })
        elif itype in ("function_call_output", "custom_tool_call_output"):
            flush_calls()
            content = item.get("output")
            if content is None:
                content = item.get("input")
            messages.append({
                "role": "tool",
                "tool_call_id": item.get("call_id") or "",
                "content": _flatten_text(content),
            })
        elif itype == "additional_tools":
            continue  # tool defs already extracted via _extract_item_tools
        elif itype in _SKIPPED_ITEM_TYPES:
            continue
        else:
            LOG.info("skipping unknown input item type %r: %.300s",
                     itype, json.dumps(item, ensure_ascii=False))
    flush_calls()

    chat = {"model": upstream_name, "messages": messages}
    all_tools = list(body.get("tools") or []) + _extract_item_tools(items)
    tools, custom_names = _convert_tools(all_tools)
    if tools:
        chat["tools"] = tools
    tc = body.get("tool_choice")
    if isinstance(tc, dict) and tc.get("type") == "function" and tc.get("name"):
        # Responses shape {type, name} -> chat shape nested under "function"
        chat["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    elif tc is not None and tc != "auto":
        chat["tool_choice"] = tc
    for key in ("temperature", "top_p", "stop"):
        if body.get(key) is not None:
            chat[key] = body[key]
    mot = body.get("max_output_tokens")
    if mot is None:
        mot = body.get("max_tokens")
    if mot is not None:
        chat["max_tokens"] = mot
    return chat, custom_names


def _map_usage(u):
    """chat-completions usage -> Responses API usage."""
    if not isinstance(u, dict):
        u = {}
    inp = u.get("prompt_tokens") or u.get("input_tokens") or 0
    out = u.get("completion_tokens") or u.get("output_tokens") or 0
    tot = u.get("total_tokens") or (inp + out)
    def _safe_details(d):
        return d if isinstance(d, dict) else {}
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        "input_tokens_details": {
            "cached_tokens": _safe_details(u.get("prompt_tokens_details")).get("cached_tokens") or 0,
        },
        "output_tokens_details": {
            "reasoning_tokens": _safe_details(u.get("completion_tokens_details")).get("reasoning_tokens") or 0,
        },
    }


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "codex-adapter/" + __version__
    state = None  # bound in main()

    # ---- plumbing ----

    def address_string(self):
        return self.client_address[0]

    def log_message(self, fmt, *args):
        LOG.debug("%s - %s", self.address_string(), fmt % args)

    def _path(self):
        return self.path.split("?", 1)[0]

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Max-Age", "86400")

    def _authorized(self):
        key = self.state.cfg.get("api_key")
        if not key:
            return True
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip() == str(key)
        return self.headers.get("x-api-key") == str(key)

    def _send(self, status, body=b"", content_type="application/json", sse=False):
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", content_type)
        if sse:
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        else:
            if body is None:
                body = b""
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    def _send_json(self, status, obj):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _error(self, status, message, err_type="invalid_request_error",
               code=None, param=None):
        err = {"message": message, "type": err_type}
        if param:
            err["param"] = param
        if code:
            err["code"] = code
        self._send_json(status, {"error": err})

    def _read_body(self):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            buf = b""
            while True:
                line = self.rfile.readline(65536).strip()
                if not line:
                    break
                try:
                    size = int(line.split(b";")[0], 16)
                except ValueError:
                    return None
                if size == 0:
                    self.rfile.readline(65536)
                    break
                chunk = self.rfile.read(size)
                if chunk is None or len(chunk) < size:
                    return None
                buf += chunk
                self.rfile.readline(65536)  # trailing CRLF
            return buf
        cl = self.headers.get("Content-Length")
        if cl:
            try:
                n = int(cl)
            except ValueError:
                return None
            return self.rfile.read(n) if n > 0 else b""
        return b""

    def _read_json(self):
        raw = self._read_body()
        if raw is None:
            self._error(400, "could not read request body")
            return None
        if not raw.strip():
            self._error(400, "empty request body")
            return None
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._error(400, "request body is not valid JSON")
            return None
        if not isinstance(obj, dict):
            self._error(400, "request body must be a JSON object")
            return None
        return obj

    def _relay(self, err):
        """Forward an upstream HTTPError (status + body) to the client."""
        status = _status_of(err)
        try:
            data = err.read()
        except Exception:
            data = b""
        ct = (err.headers.get("Content-Type") or "application/json").split(";")[0].strip()
        self._send(status, data, content_type=ct or "application/json")
        LOG.warning("upstream error %d relayed to client", status)

    def _unknown_model(self, name):
        avail = ", ".join(self.state.available("chat")) or "(none configured)"
        return self._error(
            404,
            "Unknown model '%s'. Available models: %s." % (name, avail),
            "invalid_request_error", "model_not_found", "model",
        )

    # ---- routing ----

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = self._path().rstrip("/")
        pl = p.lower()
        if pl == "":
            return self._root()
        if pl.endswith("/health") or pl == "/health":
            return self._health()
        if not self._authorized():
            return self._error(401, "invalid or missing API key",
                               "authentication_error", "invalid_api_key")
        if "/models/" in pl:
            return self._model_get(pl.rsplit("/models/", 1)[-1])
        if pl.endswith("/models") or pl == "/models":
            return self._models()
        self._error(404, "no such endpoint: %s" % p, "invalid_request_error", "not_found")

    def do_POST(self):
        p = self._path().rstrip("/")
        pl = p.lower()
        known = (pl.endswith("/chat/completions") or pl.endswith("/responses")
                 or pl.endswith("/embeddings"))
        if not known:
            return self._error(404, "no such endpoint: %s" % p,
                               "invalid_request_error", "not_found")
        body = self._read_json()
        if body is None:
            return
        if not self._authorized():
            return self._error(401, "invalid or missing API key",
                               "authentication_error", "invalid_api_key")
        if pl.endswith("/chat/completions"):
            self._handle_chat(body)
        elif pl.endswith("/responses"):
            self._handle_responses(body)
        else:
            self._handle_embeddings(body)

    # ---- GET endpoints ----

    def _root(self):
        self._send_json(200, {
            "service": "codex-adapter",
            "version": __version__,
            "description": "OpenAI-compatible GPT-named mask of llm-router "
                           "for the ChatGPT/Codex app custom provider",
            "upstream": self.state.upstream,
            "models": self.state.available("chat"),
            "endpoints": ["/v1/models", "/v1/chat/completions",
                          "/v1/responses", "/v1/embeddings", "/health"],
        })

    def _health(self):
        try:
            r = _upstream_request(self.state, "GET", "/health", timeout=3)
            up = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            up = {"status": "unreachable", "error": str(e)}
        self._send_json(200, {"status": "ok", "adapter": __version__, "upstream": up})

    def _model_entry(self, alias, spec, upstream_models):
        entry = {"id": alias, "object": "model", "created": 0, "owned_by": "llm-router"}
        if spec.get("description"):
            entry["description"] = spec["description"]
        um = upstream_models.get(spec["upstream"], {}) if upstream_models else {}
        cl = um.get("context_length") or spec.get("context_length")
        if cl:
            entry["context_length"] = cl
            entry["max_context_length"] = um.get("max_context_length") or cl
        if isinstance(um.get("active"), bool):
            entry["active"] = um["active"]
        return entry

    def _fetch_upstream_models(self):
        try:
            r = _upstream_request(self.state, "GET", "/models", timeout=5)
            data = json.loads(r.read().decode("utf-8"))
            return {m.get("id"): m for m in data.get("data", []) if isinstance(m, dict)}
        except Exception as e:
            LOG.warning("upstream /models fetch failed: %s", e)
            return {}

    def _models(self):
        up = self._fetch_upstream_models()
        data = []
        for alias, spec in self.state.models.items():
            if spec.get("kind", "chat") != "chat":
                continue  # embeddings models are not offered in the picker
            data.append(self._model_entry(alias, spec, up))
        self._send_json(200, {"object": "list", "data": data})

    def _model_get(self, alias_lower):
        up = self._fetch_upstream_models()
        for alias, spec in self.state.models.items():
            if alias.lower() == alias_lower and spec.get("kind", "chat") == "chat":
                return self._send_json(200, self._model_entry(alias, spec, up))
        self._error(404, "Model '%s' not found." % alias_lower,
                    "invalid_request_error", "model_not_found")

    # ---- POST /v1/chat/completions ----

    def _handle_chat(self, body):
        state = self.state
        name = body.get("model")
        echo, upstream_name = state.resolve(name, "chat")
        if echo is None:
            return self._unknown_model(name)
        fwd = dict(body)
        fwd["model"] = upstream_name
        stream = bool(fwd.get("stream"))
        t0 = time.time()
        try:
            resp = _upstream_request(state, "POST", "/chat/completions", fwd)
        except HTTPError as e:
            return self._relay(e)
        except (URLError, OSError) as e:
            LOG.error("upstream request failed: %s", e)
            return self._error(502, "upstream unreachable: %s" % e,
                               "server_error", "upstream_error")
        status = _status_of(resp)
        ctype_full = resp.headers.get("Content-Type") or "application/json"
        if stream and "event-stream" in ctype_full:
            self._send(200, b"", content_type="text/event-stream", sse=True)
            lines = 0
            try:
                for raw in resp:
                    if not raw:
                        continue
                    self.wfile.write(_rewrite_sse_line(raw, echo))
                    self.wfile.flush()
                    lines += 1
            except (BrokenPipeError, ConnectionResetError):
                LOG.info("client went away mid-stream (%s)", echo)
            except OSError as e:
                LOG.warning("chat stream error: %s", e)
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
            LOG.info("POST /chat/completions stream model=%s lines=%d %.2fs",
                     echo, lines, time.time() - t0)
            return
        data = resp.read()
        data = _rewrite_model_field(data, echo)
        self._send(status, data,
                   content_type=ctype_full.split(";")[0].strip() or "application/json")
        LOG.info("POST /chat/completions model=%s stream=%s status=%d %.2fs",
                 echo, stream, status, time.time() - t0)

    # ---- POST /v1/responses ----

    def _handle_responses(self, body):
        state = self.state
        name = body.get("model")
        echo, upstream_name = state.resolve(name, "chat")
        if echo is None:
            return self._unknown_model(name)
        stream = bool(body.get("stream"))

        inp = body.get("input")
        if inp is None:
            inp = []
        if isinstance(inp, str):
            inp = [{"type": "message", "role": "user", "content": inp}]
        if not isinstance(inp, list):
            return self._error(400, "input must be a string or an array of items",
                               "invalid_request_error", "invalid_input")
        prev_id = body.get("previous_response_id")
        if prev_id:
            prev = state.store.get(prev_id)
            if prev is None:
                return self._error(404, "previous response not found: %s" % prev_id,
                                   "invalid_request_error", "previous_response_not_found")
            inp = list(prev) + list(inp)

        chat_body, custom_names = _responses_to_chat(
            body, inp, upstream_name, state.cfg.get("agent_nudge"))
        tool_names = ",".join((t.get("function") or {}).get("name", "?")
                              for t in chat_body.get("tools") or [])
        LOG.info("responses request: model=%s stream=%s items=%d tools=%d [%s]",
                 name, stream, len(inp), len(chat_body.get("tools") or []), tool_names)
        resp_id = _uid("resp_")
        created = int(time.time())
        if stream:
            self._responses_stream(chat_body, body, inp, resp_id, created, echo, custom_names)
        else:
            self._responses_once(chat_body, body, inp, resp_id, created, echo, custom_names)

    def _response_obj(self, body, resp_id, created, echo, output, usage,
                      status="completed", incomplete=None):
        return {
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": status,
            "error": None,
            "incomplete_details": incomplete,
            "instructions": body.get("instructions"),
            "model": echo,
            "output": output,
            "output_text": "".join(
                p.get("text", "")
                for it in output if it.get("type") == "message"
                for p in (it.get("content") or []) if isinstance(p, dict)
            ),
            "parallel_tool_calls": bool(body.get("parallel_tool_calls", False)),
            "previous_response_id": body.get("previous_response_id"),
            "reasoning": None,
            "store": False,
            "temperature": body.get("temperature"),
            "text": {"format": {"type": "text"}},
            "tool_choice": body.get("tool_choice"),
            "tools": body.get("tools") or [],
            "truncation": "disabled",
            "usage": usage,
            "metadata": body.get("metadata") or {},
        }

    def _output_items_from_message(self, msg, custom_names):
        """chat message -> Responses output items (reasoning, text, tool calls)."""
        out_items = []
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            out_items.append({
                "id": _uid("rs_"), "type": "reasoning", "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning}],
            })
        text = _flatten_text(msg.get("content"))
        if text:
            out_items.append({
                "id": _uid("msg_"), "type": "message", "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            })
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = fn.get("arguments") or ""
            call_id = tc.get("id") or _uid("call_")
            if name in custom_names:
                out_items.append({
                    "id": _uid("ct_"), "type": "custom_tool_call",
                    "call_id": call_id, "name": name,
                    "input": _unwrap_custom_input(args),
                    "status": "completed",
                })
            else:
                out_items.append({
                    "id": _uid("fc_"), "type": "function_call",
                    "call_id": call_id, "name": name,
                    "arguments": args, "status": "completed",
                })
        return out_items

    def _responses_once(self, chat_body, body, items, resp_id, created, echo,
                        custom_names):
        state = self.state
        t0 = time.time()
        try:
            resp = _upstream_request(state, "POST", "/chat/completions", chat_body)
        except HTTPError as e:
            return self._relay(e)
        except (URLError, OSError) as e:
            LOG.error("upstream request failed: %s", e)
            return self._error(502, "upstream unreachable: %s" % e,
                               "server_error", "upstream_error")
        status = _status_of(resp)
        raw = resp.read()
        if status >= 400:
            return self._send(status, raw,
                              content_type=(resp.headers.get("Content-Type")
                                            or "application/json").split(";")[0].strip())
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}
        choices = data.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = first.get("message") or {}
        finish = first.get("finish_reason")

        out_items = self._output_items_from_message(msg, custom_names)
        incomplete = {"reason": "max_output_tokens"} if finish == "length" else None
        result = self._response_obj(
            body, resp_id, created, echo, out_items, _map_usage(data.get("usage")),
            status="incomplete" if finish == "length" else "completed",
            incomplete=incomplete,
        )
        state.store.put(resp_id, items + out_items)
        self._send_json(200, result)
        LOG.info("POST /responses model=%s stream=False items=%d %.2fs",
                 echo, len(out_items), time.time() - t0)

    def _responses_stream(self, chat_body, body, items, resp_id, created, echo,
                          custom_names):
        state = self.state
        chat_body["stream"] = True
        # Ask the router for usage in the final SSE chunk; without this the
        # app records 0 tokens for every response (blinds context tracking).
        chat_body["stream_options"] = {"include_usage": True}
        t0 = time.time()
        try:
            resp = _upstream_request(state, "POST", "/chat/completions", chat_body)
        except HTTPError as e:
            return self._relay(e)
        except (URLError, OSError) as e:
            LOG.error("upstream request failed: %s", e)
            return self._error(502, "upstream unreachable: %s" % e,
                               "server_error", "upstream_error")
        status = _status_of(resp)
        if status >= 400:
            raw = resp.read()
            return self._send(
                status, raw,
                content_type=(resp.headers.get("Content-Type")
                              or "application/json").split(";")[0].strip())

        self._send(200, b"", content_type="text/event-stream", sse=True)
        seq = [0]
        all_items = OrderedDict()  # output_index -> item (mutable while open)
        next_oi = [0]
        tool_by_idx = {}
        text_state = {"oi": None, "id": None, "buf": []}
        reason_state = {"oi": None, "id": None, "buf": []}
        usage = None
        finish_reason = None
        chunks = 0
        failed = None
        disconnected = False

        def emit(etype, payload):
            payload = dict(payload)
            payload["type"] = etype
            payload.setdefault("sequence_number", seq[0])
            seq[0] += 1
            line = "event: %s\ndata: %s\n\n" % (etype, json.dumps(payload, ensure_ascii=False))
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        def public(item):
            return {k: v for k, v in item.items() if not k.startswith("_")}

        def new_item(item):
            oi = next_oi[0]
            next_oi[0] += 1
            all_items[oi] = item
            return oi

        def close_reasoning():
            if reason_state["oi"] is None:
                return
            text = "".join(reason_state["buf"])
            oi = reason_state["oi"]
            item = all_items[oi]
            emit("response.reasoning_summary_text.done",
                 {"item_id": item["id"], "output_index": oi, "summary_index": 0,
                  "text": text})
            emit("response.reasoning_summary_part.done",
                 {"item_id": item["id"], "output_index": oi, "summary_index": 0,
                  "part": {"type": "summary_text", "text": text}})
            item["summary"] = [{"type": "summary_text", "text": text}]
            item["status"] = "completed"
            emit("response.output_item.done",
                 {"item_id": item["id"], "output_index": oi, "item": public(item)})
            reason_state.update({"oi": None, "id": None, "buf": []})

        def close_text():
            if text_state["oi"] is None:
                return
            text = "".join(text_state["buf"])
            oi = text_state["oi"]
            item = all_items[oi]
            emit("response.output_text.done",
                 {"item_id": item["id"], "output_index": oi, "content_index": 0, "text": text})
            emit("response.content_part.done",
                 {"item_id": item["id"], "output_index": oi, "content_index": 0,
                  "part": {"type": "output_text", "text": text}})
            item["content"] = [{"type": "output_text", "text": text}]
            item["status"] = "completed"
            emit("response.output_item.done",
                 {"item_id": item["id"], "output_index": oi, "item": public(item)})
            text_state.update({"oi": None, "id": None, "buf": []})

        def close_tool(ent):
            if ent.get("closed"):
                return
            item = ent["item"]
            oi = ent["oi"]
            if ent.get("custom"):
                # Custom tool: surface the complete free-form input in one
                # added+done pair (no per-fragment delta events).
                item["input"] = _unwrap_custom_input(ent.get("args", ""))
                item["status"] = "completed"
                emit("response.output_item.added",
                     {"output_index": oi, "item": public(item)})
                emit("response.output_item.done",
                     {"item_id": item["id"], "output_index": oi, "item": public(item)})
            else:
                emit("response.function_call_arguments.done",
                     {"item_id": item["id"], "output_index": oi,
                      "arguments": item["arguments"]})
                item["status"] = "completed"
                emit("response.output_item.done",
                     {"item_id": item["id"], "output_index": oi, "item": public(item)})
            ent["closed"] = True

        base = self._response_obj(body, resp_id, created, echo, [], None)
        base["status"] = "in_progress"
        try:
            emit("response.created", {"response": base})
            emit("response.in_progress", {"response": base})
        except (BrokenPipeError, ConnectionResetError):
            disconnected = True
            try:
                resp.close()
            except Exception:
                pass
            LOG.info("client went away before responses-stream started (%s)", echo)
            return

        try:
            for raw in resp:
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except Exception:
                    continue
                if not isinstance(chunk, dict):
                    continue
                chunks += 1
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta") or {}

                    # --- reasoning (thinking) deltas -> reasoning item ---
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        if reason_state["oi"] is None:
                            item = {"id": _uid("rs_"), "type": "reasoning",
                                    "status": "in_progress", "summary": []}
                            oi = new_item(item)
                            reason_state.update({"oi": oi, "id": item["id"], "buf": []})
                            emit("response.output_item.added",
                                 {"output_index": oi, "item": public(item)})
                            emit("response.reasoning_summary_part.added",
                                 {"item_id": item["id"], "output_index": oi,
                                  "summary_index": 0,
                                  "part": {"type": "summary_text", "text": ""}})
                        reason_state["buf"].append(rc)
                        emit("response.reasoning_summary_text.delta",
                             {"item_id": reason_state["id"],
                              "output_index": reason_state["oi"],
                              "summary_index": 0, "delta": rc})

                    # --- text deltas -> message item ---
                    content = delta.get("content")
                    if isinstance(content, list):
                        content = _flatten_text(content)
                    if isinstance(content, str) and content:
                        if text_state["oi"] is None:
                            close_reasoning()
                            item = {"id": _uid("msg_"), "type": "message",
                                    "role": "assistant", "status": "in_progress",
                                    "content": []}
                            oi = new_item(item)
                            text_state.update({"oi": oi, "id": item["id"], "buf": []})
                            emit("response.output_item.added",
                                 {"output_index": oi, "item": public(item)})
                            emit("response.content_part.added",
                                 {"item_id": item["id"], "output_index": oi,
                                  "content_index": 0,
                                  "part": {"type": "output_text", "text": ""}})
                        text_state["buf"].append(content)
                        emit("response.output_text.delta",
                             {"item_id": text_state["id"],
                              "output_index": text_state["oi"],
                              "content_index": 0, "delta": content})

                    # --- tool call deltas ---
                    for tcd in delta.get("tool_calls") or []:
                        if not isinstance(tcd, dict):
                            continue
                        idx = tcd.get("index", 0)
                        ent = tool_by_idx.get(idx)
                        fn = tcd.get("function") or {}
                        if ent is None:
                            close_reasoning()
                            close_text()
                            name = fn.get("name") or ""
                            is_custom = name in custom_names
                            if is_custom:
                                item = {"id": _uid("ct_"), "type": "custom_tool_call",
                                        "call_id": tcd.get("id") or _uid("call_"),
                                        "name": name, "input": "",
                                        "status": "in_progress"}
                            else:
                                item = {"id": _uid("fc_"), "type": "function_call",
                                        "call_id": tcd.get("id") or _uid("call_"),
                                        "name": name, "arguments": "",
                                        "status": "in_progress"}
                            oi = new_item(item)
                            ent = {"item": item, "oi": oi, "closed": False,
                                   "custom": is_custom, "args": ""}
                            tool_by_idx[idx] = ent
                            if not is_custom:
                                emit("response.output_item.added",
                                     {"output_index": oi, "item": public(item)})
                        args = fn.get("arguments")
                        if args:
                            if ent.get("custom"):
                                ent["args"] += args
                            else:
                                ent["item"]["arguments"] += args
                                emit("response.function_call_arguments.delta",
                                     {"item_id": ent["item"]["id"],
                                      "output_index": ent["oi"], "delta": args})
                    fr = ch.get("finish_reason")
                    if fr:
                        finish_reason = fr
                        if fr == "tool_calls":
                            close_reasoning()
                            for ent in list(tool_by_idx.values()):
                                close_tool(ent)
                        elif fr == "stop":
                            close_reasoning()
                            close_text()
        except (BrokenPipeError, ConnectionResetError):
            disconnected = True
            LOG.info("client went away mid responses-stream (%s)", echo)
        except OSError as e:
            LOG.warning("responses stream upstream error: %s", e)
            failed = str(e)
        finally:
            try:
                resp.close()
            except Exception:
                pass

        close_reasoning()
        close_text()
        for ent in tool_by_idx.values():
            close_tool(ent)
        final_items = [public(v) for v in all_items.values()]

        if not disconnected and failed is None:
            result = self._response_obj(
                body, resp_id, created, echo, final_items, _map_usage(usage),
                status="incomplete" if finish_reason == "length" else "completed",
                incomplete={"reason": "max_output_tokens"} if finish_reason == "length" else None,
            )
            try:
                emit("response.completed", {"response": result})
            except (BrokenPipeError, ConnectionResetError):
                disconnected = True
        elif failed is not None and not disconnected:
            fr_obj = self._response_obj(body, resp_id, created, echo, final_items, None)
            fr_obj["status"] = "failed"
            fr_obj["error"] = {"code": "server_error", "message": failed}
            try:
                emit("response.failed", {"response": fr_obj})
            except (BrokenPipeError, ConnectionResetError):
                pass

        state.store.put(resp_id, items + final_items)
        LOG.info("POST /responses stream model=%s chunks=%d items=%d %.2fs",
                 echo, chunks, len(final_items), time.time() - t0)

    # ---- POST /v1/embeddings ----

    def _handle_embeddings(self, body):
        state = self.state
        name = body.get("model")
        spec = state.spec_of(name)
        if spec is not None:
            alias = [a for a, s in state.models.items() if s is spec][0]
            upstream_name = spec["upstream"]
        else:
            upstream_name = state.cfg.get("embedding_model")
            alias = name if isinstance(name, str) else ""
            if not upstream_name:
                return self._error(400, "no embedding model configured",
                                   "invalid_request_error", "model_not_found")
            LOG.info("embeddings: model %r not in map; using %r", name, upstream_name)
        fwd = dict(body)
        fwd["model"] = upstream_name
        t0 = time.time()
        try:
            resp = _upstream_request(state, "POST", "/embeddings", fwd)
        except HTTPError as e:
            return self._relay(e)
        except (URLError, OSError) as e:
            LOG.error("upstream request failed: %s", e)
            return self._error(502, "upstream unreachable: %s" % e,
                               "server_error", "upstream_error")
        data = resp.read()
        if alias:  # no alias (model-less request): keep the upstream's echo
            data = _rewrite_model_field(data, alias)
        self._send(_status_of(resp), data, content_type="application/json")
        LOG.info("POST /embeddings model=%s %.2fs", name, time.time() - t0)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def _load_config(path):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if not path:
        return cfg, None
    if not os.path.exists(path):
        LOG.warning("config file not found: %s — using defaults", path)
        return cfg, path
    try:
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
        if not isinstance(user, dict):
            raise ValueError("config root must be a JSON object")
        for k, v in user.items():
            if k == "listen" and isinstance(v, dict):
                merged = dict(cfg.get("listen") or {})
                merged.update(v)
                cfg["listen"] = merged
            else:
                cfg[k] = v
    except Exception as e:
        LOG.error("bad config %s (%s) — using defaults", path, e)
    return cfg, path


def main(argv=None):
    default_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    ap = argparse.ArgumentParser(
        description="codex-adapter: GPT-named OpenAI-compatible mask of llm-router "
                    "for the ChatGPT/Codex app")
    ap.add_argument("--config", default=default_cfg,
                    help="path to config.json (default: alongside this script)")
    ap.add_argument("--host", help="override listen host")
    ap.add_argument("--port", type=int, help="override listen port")
    ap.add_argument("--upstream", help="override upstream base URL")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cfg, cfg_path = _load_config(args.config)
    if args.host or args.port:
        listen = dict(cfg.get("listen") or {})
        if args.host:
            listen["host"] = args.host
        if args.port:
            listen["port"] = args.port
        cfg["listen"] = listen
    if args.upstream:
        cfg["upstream"] = args.upstream

    if not cfg.get("models"):
        LOG.error("no models configured (looked at %s) — nothing to serve", cfg_path)
        return 1

    state = AppState(cfg)
    Handler.state = state
    host = (cfg.get("listen") or {}).get("host", "0.0.0.0")
    port = int((cfg.get("listen") or {}).get("port", 8790))

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        LOG.error("cannot bind %s:%s — %s", host, port, e)
        return 1
    server.daemon_threads = True

    def _sigterm(_signum, _frame):
        raise SystemExit(0)  # clean exit so launchd KeepAlive does not respawn

    signal.signal(signal.SIGTERM, _sigterm)

    LOG.info("codex-adapter v%s listening on http://%s:%d -> %s",
             __version__, host, port, state.upstream)
    LOG.info("masked models: %s",
             ", ".join("%s -> %s" % (a, s["upstream"]) for a, s in state.models.items()))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())