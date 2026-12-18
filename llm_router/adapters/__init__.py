"""Adapter processes managed by the router (e.g. the Codex app adapter).

Each adapter is a small stdlib-only HTTP server run as its own subprocess
(spawned by :class:`llm_router.adapter_manager.AdapterManager`). An adapter
translates one client's API surface into another's and forwards to the
router's own OpenAI-compatible ``/v1`` — it never participates in the model
lifecycle (exactly-one-active, idle auto-stop, …); it is a pure forwarder the
router starts, stops, and health-probes like any other managed process.
"""