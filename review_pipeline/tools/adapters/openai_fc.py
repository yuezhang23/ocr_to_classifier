"""
OpenAI function-calling adapter — lets the DeepSeek/OpenAI-compatible stages actually RUN
tools, not merely be forced into a structured reply.

Before this, every stage made exactly one call with one schema and read the arguments back.
``run_tool_loop`` adds the missing piece: execute the calls the model asks for, feed the
results back, and stop when it emits the designated final tool.

Two defaults are set from what the pipeline already knows about DeepSeek (recorded in
``section_prep``): ``tool_choice="auto"``, because a forced tool_choice returns HTTP 400
under thinking mode, and ``thinking=False``, because reasoning tokens exhaust the budget
before the tool call is emitted.
"""
from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

from review_pipeline.tools.registry import get_registry
from review_pipeline.tools.spec import LeakageError, ToolContext, ToolDef

logger = logging.getLogger(__name__)


def to_openai_schema(td: ToolDef) -> dict[str, Any]:
    return td.openai_schema()


def build_openai_tools(tds: Sequence[ToolDef]) -> list[dict[str, Any]]:
    return [td.openai_schema() for td in tds]


def dispatch(
    name: str,
    arguments: str | dict | None,
    ctx: ToolContext,
    *,
    registry=None,
    allow_ground_truth: bool = False,
) -> Any:
    """Execute one tool call synchronously.

    ``arguments`` accepts the raw ``tool_call.function.arguments`` JSON string exactly as
    the API returns it, so callers never have to parse it themselves.
    """
    reg = registry or get_registry()
    td = reg.find(name)
    if td is None:
        return {"ok": False, "tool": name, "error": "not_found",
                "detail": f"Unknown tool {name!r}."}
    if td.impl is None:
        return {"ok": False, "tool": name, "error": "unavailable",
                "detail": f"{name} is an output schema, not a callable tool."}

    if td.leaks_ground_truth and not (allow_ground_truth and ctx.evaluation_mode):
        raise LeakageError(f"Tool {name!r} reads evaluation ground truth.")
    if td.filesystem and not ctx.allow_filesystem:
        raise LeakageError(f"Tool {name!r} needs filesystem access, which is disabled here.")

    if isinstance(arguments, str):
        try:
            kwargs = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return {"ok": False, "tool": name, "error": "invalid_args",
                    "detail": f"Arguments were not valid JSON: {exc}"}
    else:
        kwargs = dict(arguments or {})
    kwargs.pop("ctx", None)

    ctx.n_calls += 1
    try:
        if td.is_async:
            return asyncio.run(td.impl(ctx, **kwargs))
        return td.impl(ctx, **kwargs)
    except TypeError as exc:
        allowed = ", ".join(sorted(td.params.get("properties", {})))
        return {"ok": False, "tool": name, "error": "invalid_args",
                "detail": f"{exc}. Accepted arguments: {allowed}."}
    except NotImplementedError as exc:
        return {"ok": False, "tool": name, "error": "unavailable", "detail": str(exc)}
    except Exception as exc:                                        # noqa: BLE001
        logger.warning("[toolrag] %s failed: %s", name, exc)
        return {"ok": False, "tool": name, "error": "internal", "detail": str(exc)}


@dataclass
class ToolLoopResult:
    final_args: dict | None = None
    final_text: str = ""
    messages: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    n_iters: int = 0
    stop_reason: str = ""


def run_tool_loop(
    vendor,
    *,
    system: str,
    user: str,
    tools: Sequence[ToolDef],
    ctx: ToolContext,
    final_tool: str | ToolDef | dict | None = None,
    max_iters: int = 6,
    max_tokens: int = 4096,
    thinking: bool = False,
    tool_choice: Any = "auto",
    allow_ground_truth: bool = False,
) -> ToolLoopResult:
    """Run a model/tool conversation until it calls ``final_tool`` or stops.

    ``final_tool`` may be a registry name, a ``ToolDef``, or a raw OpenAI schema dict (so
    the existing ``REVIEW_TOOL``/``SCORE_TOOL`` schemas can terminate the loop unchanged).
    Its parsed arguments come back as ``final_args`` — the same shape the single-shot
    stages already consume.
    """
    final_name, final_schema = _resolve_final(final_tool)
    schemas = build_openai_tools(tools)
    if final_schema is not None:
        schemas.append(final_schema)

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    out = ToolLoopResult(messages=messages)

    for i in range(1, max(1, max_iters) + 1):
        out.n_iters = i
        response = vendor.chat_messages(
            messages=messages, max_tokens=max_tokens, tools=schemas,
            tool_choice=tool_choice, thinking=thinking, require_tool_call=False,
        )
        msg = response.choices[0].message
        calls = msg.tool_calls or []

        if not calls:
            out.final_text = msg.content or ""
            out.stop_reason = "no_tool_call"
            return out

        messages.append({
            "role": "assistant",
            "content": msg.content or None,
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ],
        })

        for call in calls:
            name = call.function.name
            if final_name and name == final_name:
                try:
                    out.final_args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    logger.warning("[toolrag] final tool args unparseable: %s", exc)
                    out.final_args = None
                out.stop_reason = "final_tool"
                return out

            result = dispatch(name, call.function.arguments, ctx,
                              allow_ground_truth=allow_ground_truth)
            out.calls.append({"tool": name, "arguments": call.function.arguments})
            payload = json.dumps(result, ensure_ascii=False, default=str)
            if len(payload) > ctx.max_result_chars:
                payload = payload[:ctx.max_result_chars] + '..."[truncated]"'
            messages.append({
                "role": "tool", "tool_call_id": call.id, "name": name, "content": payload,
            })

        if ctx.n_calls >= ctx.max_calls:
            out.stop_reason = "call_budget"
            return out

    out.stop_reason = "max_iters"
    return out


def _resolve_final(final_tool) -> tuple[str | None, dict | None]:
    if final_tool is None:
        return None, None
    if isinstance(final_tool, ToolDef):
        return final_tool.name, final_tool.openai_schema()
    if isinstance(final_tool, dict):
        return final_tool.get("function", {}).get("name"), final_tool
    td = get_registry().find(str(final_tool))
    if td is not None:
        return td.name, td.openai_schema()
    return str(final_tool), None
