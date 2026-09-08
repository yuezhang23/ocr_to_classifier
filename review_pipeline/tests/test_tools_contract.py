"""
Contract tests applied to every registered tool by introspection, plus the leakage defense.

An agent calls these tools unsupervised, so the contract matters more than any individual
behavior: a tool that raises ends the agent's turn, and a tool that returns a non-JSON
object breaks the transport.
"""
from __future__ import annotations

import json
import unittest

from review_pipeline.tests._fixtures import any_paper, read, requires_any
from review_pipeline.tools import ToolContext, get_registry, retrieve
from review_pipeline.tools.adapters.mcp import build_mcp_server, is_leaky
from review_pipeline.tools.adapters.openai_fc import dispatch


class TestRegistryShape(unittest.TestCase):
    def setUp(self):
        self.reg = get_registry()

    def test_catalog_is_populated(self):
        self.assertGreaterEqual(len(self.reg), 50)

    def test_names_unique_and_schemas_valid(self):
        names = [t.name for t in self.reg.all()]
        self.assertEqual(len(names), len(set(names)))
        for t in self.reg.all():
            self.assertEqual(t.params.get("type"), "object", t.name)
            self.assertIn("properties", t.params, t.name)
        # Every top-level property of a CALLABLE tool needs a description, or the model
        # cannot use it correctly. The legacy submit_* output schemas are excluded: they
        # predate the registry and their exact wording is baked into live stage prompts.
        for t in self.reg.all():
            if t.kind != "callable":
                continue
            for pname, prop in t.params["properties"].items():
                self.assertIn("description", prop, f"{t.name}.{pname} has no description")

    def test_every_benchmark_tool_is_flagged(self):
        for t in self.reg.all():
            if t.cluster == "benchmark":
                self.assertTrue(t.leaks_ground_truth, f"{t.name} must be flagged")

    def test_openai_schema_round_trips_through_json(self):
        for t in self.reg.all():
            json.dumps(t.openai_schema())


@requires_any
class TestToolContract(unittest.TestCase):
    """Every implemented tool: never raises, always JSON-serializable, always enveloped."""

    @classmethod
    def setUpClass(cls):
        cls.md = read(any_paper())
        cls.reg = get_registry()
        # A scoring context is not permitted to run ground-truth or filesystem tools, and
        # dispatch raises LeakageError for those BY DESIGN — a security boundary should
        # fail loudly, not return a soft error a model might ignore. The contract under
        # test here is "never raises when permitted to run", so restrict to that set.
        cls.tools = [
            t for t in cls.reg.all()
            if t.kind == "callable" and t.status == "implemented"
            and not t.leaks_ground_truth and not t.filesystem
        ]

    def _ctx(self):
        return ToolContext.for_scoring(paper_id="t", paper_md=self.md)

    def test_no_arguments_never_raises(self):
        for t in self.tools:
            with self.subTest(tool=t.name):
                out = dispatch(t.name, {}, self._ctx())
                self.assertIsInstance(out, dict)
                self.assertIn("ok", out)
                json.dumps(out, default=str)

    def test_garbage_arguments_never_raise(self):
        garbage = [
            {"quote": None}, {"quote": 12345}, {"nonexistent_arg": "x"},
            {"quote": "\x00\x01"}, {"text": "ok", "extra": object},
            {"top_k": "not-a-number"}, {"index": -999},
        ]
        for t in self.tools:
            for args in garbage:
                with self.subTest(tool=t.name, args=list(args)):
                    out = dispatch(t.name, dict(args), self._ctx())
                    self.assertIsInstance(out, dict)
                    self.assertIn("ok", out)

    def test_malformed_json_arguments(self):
        out = dispatch("verify_quote_exact", "{not json", self._ctx())
        self.assertFalse(out["ok"])
        self.assertEqual(out["error"], "invalid_args")

    def test_failures_always_explain_what_to_do(self):
        for t in self.tools:
            out = dispatch(t.name, {}, self._ctx())
            if not out["ok"]:
                self.assertTrue(out.get("error"), t.name)
                self.assertTrue((out.get("detail") or "").strip(), f"{t.name} gave no detail")

    def test_tools_report_unavailable_without_a_paper(self):
        empty = ToolContext.for_scoring(paper_id="none", paper_md="")
        for t in self.tools:
            if t.name in ("normalize_text", "submit_score", "parse_pdf"):
                continue
            with self.subTest(tool=t.name):
                out = dispatch(t.name, {}, empty)
                self.assertFalse(out["ok"])
                self.assertIn(out["error"], ("unavailable", "invalid_args", "not_found"))

    def test_large_input_is_handled(self):
        out = dispatch("verify_quote_exact", {"quote": "x" * 200_000}, self._ctx())
        self.assertIsInstance(out, dict)
        self.assertIn("ok", out)

    def test_tools_do_not_write_to_disk(self):
        """These are read-only by contract; enforce it rather than trust it."""
        import builtins
        real_open = builtins.open

        def guarded(file, mode="r", *a, **kw):
            if any(m in str(mode) for m in ("w", "a", "x", "+")):
                raise AssertionError(f"tool attempted to write {file}")
            return real_open(file, mode, *a, **kw)

        builtins.open = guarded
        try:
            for t in self.tools:
                dispatch(t.name, {}, self._ctx())
        finally:
            builtins.open = real_open


@requires_any
class TestMetadataFirewall(unittest.TestCase):
    """get_paper_metadata must never surface evaluation ground truth."""

    def test_no_ground_truth_keys_in_output(self):
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=read(any_paper()))
        blob = json.dumps(dispatch("get_paper_metadata", {}, ctx), default=str)
        for forbidden in ("average_rating", "official_values", "decision", "review_id"):
            self.assertNotIn(forbidden, blob, f"{forbidden} leaked into paper metadata")

    def test_undeclarable_fields_are_null_with_a_reason(self):
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=read(any_paper()))
        out = dispatch("get_paper_metadata", {}, ctx)
        self.assertIsNone(out["track"])
        self.assertIsNone(out["supplementary_present"])
        self.assertTrue(out["track_reason"])
        self.assertTrue(out["supplementary_reason"])


@requires_any
class TestLeakageDefense(unittest.TestCase):
    def setUp(self):
        self.md = read(any_paper())
        self.reg = get_registry()
        self.gt = self.reg.get("get_human_reviews")

    def test_scoring_context_cannot_enable_evaluation_mode(self):
        ctx = ToolContext.for_scoring(
            paper_id="t", paper_md=self.md,
            evaluation_mode=True, allow_filesystem=True,   # both must be ignored
        )
        self.assertFalse(ctx.evaluation_mode)
        self.assertFalse(ctx.allow_filesystem)

    def test_retrieval_never_returns_ground_truth_tools(self):
        for dim in ("originality", "claims_well_supported", "soundness_of_experiments"):
            hits = retrieve("human reviews ratings decision", dimension=dim, k=50,
                            include_stubs=True)
            self.assertEqual([h.tool.name for h in hits if h.tool.leaks_ground_truth], [])

    def test_adapter_refuses_even_with_allow_flag(self):
        from review_pipeline.tools.spec import LeakageError
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=self.md)
        with self.assertRaises(LeakageError):
            build_mcp_server(ctx, [self.gt])
        with self.assertRaises(LeakageError):
            build_mcp_server(ctx, [self.gt], allow_ground_truth=True)

    def test_filesystem_tool_blocked_from_scoring(self):
        from review_pipeline.tools.spec import LeakageError
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=self.md)
        with self.assertRaises(LeakageError):
            build_mcp_server(ctx, [self.reg.get("parse_pdf")])

    def test_evaluation_context_may_bind_ground_truth(self):
        ctx = ToolContext.for_evaluation(paper_id="t", paper_md=self.md)
        binding = build_mcp_server(ctx, [self.gt], allow_ground_truth=True)
        self.assertEqual(binding.allowed_tools, ["mcp__paper__get_human_reviews"])

    def test_dispatch_raises_on_leaky_tool_in_scoring_context(self):
        from review_pipeline.tools.spec import LeakageError
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=self.md)
        with self.assertRaises(LeakageError):
            dispatch("get_human_reviews", {"paper_id": "t"}, ctx)

    def test_is_leaky_recognizes_mcp_names(self):
        self.assertTrue(is_leaky("mcp__paper__get_human_reviews"))
        self.assertTrue(is_leaky("mcp__paper__parse_pdf"))
        self.assertFalse(is_leaky("mcp__paper__verify_quote_exact"))

    def test_max_tools_cap_is_enforced(self):
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=self.md)
        many = [t for t in self.reg.select() if not t.filesystem][:20]
        binding = build_mcp_server(ctx, many)
        self.assertLessEqual(len(binding.tools), 8)

    def test_stubs_are_excluded_by_default(self):
        self.assertTrue(all(t.status == "implemented" for t in self.reg.select()))


@requires_any
class TestCallBudget(unittest.TestCase):
    def test_budget_counts_down(self):
        ctx = ToolContext.for_scoring(paper_id="t", paper_md=read(any_paper()))
        ctx.max_calls = 3
        for _ in range(3):
            dispatch("list_sections", {}, ctx)
        self.assertEqual(ctx.n_calls, 3)


if __name__ == "__main__":
    unittest.main()
