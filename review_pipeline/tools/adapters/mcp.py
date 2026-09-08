"""
MCP adapter — expose registry tools to Claude Agent SDK agents.

``create_sdk_mcp_server`` passes a dict ``input_schema`` through verbatim when it carries a
string ``"type"`` and ``"properties"``, so ``ToolDef.params`` is handed over unchanged; no
schema translation happens here.

This module is also the **structural** layer of the leakage defense. Binding a
ground-truth-reading tool requires BOTH an explicit ``allow_ground_truth=True`` at the call
site AND a context built by ``ToolContext.for_evaluation``. Because
``ToolContext.for_scoring`` hard-sets ``evaluation_mode=False`` and does not accept it as a
parameter, the scoring path cannot satisfy the second condition — so the raise below is
unreachable from ``scorer.py`` rather than merely un-triggered.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Sequence

from claude_agent_sdk import create_sdk_mcp_server, tool as sdk_tool

from review_pipeline.tools.registry import get_registry
from review_pipeline.tools.spec import LeakageError, ToolContext, ToolDef

logger = logging.getLogger(__name__)

#: Hard ceiling on tools bound to one agent. Handing a model all 51 is precisely what
#: tool-RAG exists to avoid: it dilutes selection and inflates every turn's context, which
#: the Agent SDK re-bills on each subsequent turn.
MAX_TOOLS_PER_AGENT = 8


@dataclass(frozen=True)
class McpServerBinding:
    server: Any
    name: str
    allowed_tools: list[str]
    tools: tuple[ToolDef, ...]
    ctx: ToolContext


def _check_permitted(td: ToolDef, ctx: ToolContext, allow_ground_truth: bool) -> None:
    if td.leaks_ground_truth and not (allow_ground_truth and ctx.evaluation_mode):
        raise LeakageError(
            f"Tool {td.name!r} reads evaluation ground truth (human reviews / decisions) "
            "and cannot be exposed to this context. Build the context with "
            "ToolContext.for_evaluation() and pass allow_ground_truth=True if this really "
            "is offline analysis."
        )
    if td.filesystem and not ctx.allow_filesystem:
        raise LeakageError(
            f"Tool {td.name!r} accesses the filesystem, which is disabled for this context "
            "(the human reviews live on disk next to the pipeline)."
        )


def _truncate(payload: str, limit: int) -> str:
    if len(payload) <= limit:
        return payload
    return payload[:limit] + f"\n...[truncated {len(payload) - limit} chars]"


def build_mcp_server(
    ctx: ToolContext,
    tools: Sequence[ToolDef],
    *,
    server_name: str = "paper",
    allow_ground_truth: bool = False,
    max_tools: int = MAX_TOOLS_PER_AGENT,
) -> McpServerBinding:
    """Wrap ``tools`` in an in-process MCP server bound to ``ctx``."""
    selected = list(tools)[:max_tools]
    for td in selected:
        _check_permitted(td, ctx, allow_ground_truth)

    handlers = []
    for td in selected:
        handlers.append(_make_handler(td, ctx, allow_ground_truth))

    server = create_sdk_mcp_server(name=server_name, version="1.0.0", tools=handlers)
    return McpServerBinding(
        server=server,
        name=server_name,
        allowed_tools=[td.mcp_name(server_name) for td in selected],
        tools=tuple(selected),
        ctx=ctx,
    )


def _make_handler(td: ToolDef, ctx: ToolContext, allow_ground_truth: bool):
    """Build the SDK handler for one tool, closing over the def and the run context."""

    @sdk_tool(td.name, td.model_description(), td.params)
    async def _handler(args: dict) -> dict:
        try:
            # Re-check at call time, not just at bind time: cheap, and it means a
            # mis-wired binding fails closed on every invocation rather than once.
            _check_permitted(td, ctx, allow_ground_truth)

            if ctx.n_calls >= ctx.max_calls:
                return _err(f"Tool-call budget exhausted ({ctx.max_calls}). "
                            "Finish with the evidence you have.")
            ctx.n_calls += 1

            kwargs = dict(args or {})
            kwargs.pop("ctx", None)
            if td.is_async:
                result = await td.impl(ctx, **kwargs)
            else:
                result = await asyncio.to_thread(td.impl, ctx, **kwargs)

            payload = json.dumps(result, ensure_ascii=False, default=str)
            ctx.trace.append({
                "tool": td.name,
                "args": {k: _brief(v) for k, v in kwargs.items()},
                "ok": bool(isinstance(result, dict) and result.get("ok", True)),
            })
            return {"content": [{"type": "text",
                                 "text": _truncate(payload, ctx.max_result_chars)}]}

        except TypeError as exc:
            # Almost always a bad argument name from the model; tell it what is accepted.
            allowed = ", ".join(sorted(td.params.get("properties", {})))
            return _err(f"Invalid arguments for {td.name}: {exc}. Accepted: {allowed}.")
        except Exception as exc:                                   # noqa: BLE001
            logger.warning("[toolrag] %s failed: %s", td.name, exc)
            ctx.trace.append({"tool": td.name, "ok": False, "error": str(exc)})
            return _err(f"{td.name} failed: {exc}")

    return _handler


def _err(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _brief(v: Any) -> Any:
    if isinstance(v, str) and len(v) > 120:
        return v[:120] + "…"
    return v


def is_leaky(tool_name: str) -> bool:
    """True if an ``mcp__<server>__<tool>`` name refers to a restricted tool.

    Used by ``scorer._gate_tool`` as the runtime layer of the leakage defense.
    """
    bare = tool_name.rsplit("__", 1)[-1]
    td = get_registry().find(bare)
    return bool(td and (td.leaks_ground_truth or td.filesystem))
