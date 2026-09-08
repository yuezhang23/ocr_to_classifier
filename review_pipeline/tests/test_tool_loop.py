"""
The OpenAI-path tool loop, driven by a scripted fake vendor (no network).

This is the piece that did not exist before: ``llm_chat`` could only force a single
structured reply, and raised if the model answered in prose. ``run_tool_loop`` executes
the calls the model makes, feeds results back, and stops on the designated final tool.
"""
from __future__ import annotations

import json
import types
import unittest

from review_pipeline.tests._fixtures import any_paper, read, requires_any
from review_pipeline.tools import REVIEW_TOOL, ToolContext, get_registry
from review_pipeline.tools.adapters.openai_fc import run_tool_loop

_FINAL_ARGS = {
    "summary": "s", "strengths": ["a", "b"], "weaknesses": ["c", "d"],
    "questions": ["q"], "limitations_and_societal_impact": "l",
    "rating": 6, "confidence": 4, "ethics_flag": False,
}


def _call(name, args, cid):
    return types.SimpleNamespace(
        id=cid, function=types.SimpleNamespace(name=name, arguments=json.dumps(args))
    )


def _resp(calls=None, content=None):
    msg = types.SimpleNamespace(tool_calls=calls, content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class _ScriptedVendor:
    """Replays a fixed list of responses, recording what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.calls_seen = []
        self.turn = 0

    def chat_messages(self, messages, max_tokens, tools, **kw):
        self.turn += 1
        self.calls_seen.append(list(messages))
        return self.script[min(self.turn - 1, len(self.script) - 1)]


@requires_any
class TestToolLoop(unittest.TestCase):
    def setUp(self):
        self.md = read(any_paper())
        reg = get_registry()
        self.tools = [reg.get(n) for n in
                      ("list_sections", "get_section", "verify_quote_exact", "bm25_search_paper")]

    def _ctx(self):
        return ToolContext.for_stage(paper_id="t", paper_md=self.md, stage="review")

    def test_executes_tools_then_stops_on_final_tool(self):
        vendor = _ScriptedVendor([
            _resp([_call("list_sections", {}, "c1")]),
            _resp([_call("submit_review", _FINAL_ARGS, "c2")]),
        ])
        res = run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                            ctx=self._ctx(), final_tool=REVIEW_TOOL)
        self.assertEqual(res.stop_reason, "final_tool")
        self.assertEqual(res.final_args["rating"], 6)
        self.assertEqual([c["tool"] for c in res.calls], ["list_sections"])

    def test_tool_results_are_fed_back_to_the_model(self):
        vendor = _ScriptedVendor([
            _resp([_call("list_sections", {}, "c1")]),
            _resp([_call("submit_review", _FINAL_ARGS, "c2")]),
        ])
        run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                      ctx=self._ctx(), final_tool=REVIEW_TOOL)
        second_turn = vendor.calls_seen[1]
        roles = [m["role"] for m in second_turn]
        self.assertIn("assistant", roles)
        self.assertIn("tool", roles)
        payload = json.loads(next(m for m in second_turn if m["role"] == "tool")["content"])
        self.assertTrue(payload["ok"])
        self.assertGreater(payload["n_sections"], 0)

    def test_text_only_reply_ends_the_loop_without_raising(self):
        """The old llm_chat raised here; inside a loop this is a normal ending."""
        vendor = _ScriptedVendor([_resp(None, "I have finished my analysis.")])
        res = run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                            ctx=self._ctx(), final_tool=REVIEW_TOOL)
        self.assertEqual(res.stop_reason, "no_tool_call")
        self.assertIn("finished", res.final_text)
        self.assertIsNone(res.final_args)

    def test_loop_terminates_on_max_iters(self):
        vendor = _ScriptedVendor([_resp([_call("list_sections", {}, "loop")])])
        res = run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                            ctx=self._ctx(), final_tool=REVIEW_TOOL, max_iters=3)
        self.assertEqual(res.stop_reason, "max_iters")
        self.assertEqual(res.n_iters, 3)

    def test_call_budget_stops_the_loop(self):
        vendor = _ScriptedVendor([_resp([_call("list_sections", {}, "x")])])
        ctx = self._ctx()
        ctx.max_calls = 2
        res = run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                            ctx=ctx, final_tool=REVIEW_TOOL, max_iters=10)
        self.assertEqual(res.stop_reason, "call_budget")

    def test_bad_tool_name_is_reported_not_raised(self):
        vendor = _ScriptedVendor([
            _resp([_call("no_such_tool", {}, "c1")]),
            _resp([_call("submit_review", _FINAL_ARGS, "c2")]),
        ])
        res = run_tool_loop(vendor, system="s", user="u", tools=self.tools,
                            ctx=self._ctx(), final_tool=REVIEW_TOOL)
        self.assertEqual(res.stop_reason, "final_tool")
        payload = json.loads(
            next(m for m in res.messages if m.get("role") == "tool")["content"]
        )
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"], "not_found")

    def test_llm_chat_still_delegates_unchanged(self):
        """The single-shot path must keep its old behavior, including the raise."""
        from review_pipeline import clients
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(completions=types.SimpleNamespace(
                create=lambda **kw: _resp(None, "no tool call here")
            ))
        )
        with self.assertRaises(ValueError):
            clients.llm_chat(client, system="s", user="u", max_tokens=16,
                             tools=[REVIEW_TOOL], max_retries=1)


if __name__ == "__main__":
    unittest.main()
