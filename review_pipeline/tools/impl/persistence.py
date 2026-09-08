"""
Cluster 8 — persistence & tracing. Declared, but deliberately never bound to an agent.

These are runtime concerns, not model capabilities. A model that can write the pipeline's
cache can poison the next run's inputs, and a model that can rewrite its own trace can hide
what it did. The capability is exposed to the pipeline as ``ctx.cache`` plus automatic
``ctx.trace`` appends in the adapter; the tags keep these out of every agent binding.
"""
from __future__ import annotations

from review_pipeline.tools.spec import declare_stub

_S = {"type": "string"}
_ORCH = ("orchestration", "persistence")

declare_stub(
    "cache_lookup", cluster="persistence", tags=(*_ORCH, "cache", "read"),
    description="Pipeline-internal: read a cached artifact by key. Not exposed to agents.",
    returns="{key, hit, value}",
    params={"type": "object", "properties": {
        "key": {**_S, "description": "Cache key."},
        "namespace": {**_S, "description": "Cache namespace."},
    }, "required": ["key"]},
)

declare_stub(
    "cache_write", cluster="persistence", tags=(*_ORCH, "cache", "write"),
    description="Pipeline-internal: persist an artifact under a key. Not exposed to agents.",
    returns="{key, written}",
    params={"type": "object", "properties": {
        "key": {**_S, "description": "Cache key."},
        "value": {"type": "object", "description": "JSON-serializable value."},
        "namespace": {**_S, "description": "Cache namespace."},
    }, "required": ["key", "value"]},
)

declare_stub(
    "record_agent_trace", cluster="persistence", tags=(*_ORCH, "trace", "audit"),
    description=(
        "Pipeline-internal: append a step to the run trace. The adapter records every tool "
        "call automatically, so agents never call this."
    ),
    returns="{recorded}",
    params={"type": "object", "properties": {
        "event": {**_S, "description": "Event name."},
        "payload": {"type": "object", "description": "Event detail."},
    }, "required": ["event"]},
)
