"""Adversarial quote-verification tests.

Each case is a real failure mode of an LLM reviewer:
  verbatim   — an honest quote copied from the paper
  retyped    — an honest quote with OCR artifacts cleaned up (the common case)
  stitched   — two real passages joined into one fake "quote"
  fabricated — invented outright
  elided     — an honest quote with a declared ellipsis
  paraphrase — a restatement presented as a quotation

Similarity alone cannot separate these: the stitched case scored 0.58 on a real paper,
which is not decisively low. Contiguity is what convicts it.
"""
from __future__ import annotations

import re
import unittest

from review_pipeline.tests._fixtures import GOLDEN, read, requires_golden
from review_pipeline.tools import ToolContext
from review_pipeline.tools.impl import inpaper as I
from review_pipeline.tools.impl import quotes as Q


def _clean(s: str) -> str:
    s = re.sub(r"\\\((.*?)\\\)", lambda m: m.group(1), s)
    return re.sub(r"\s+", " ", s).strip()


@requires_golden
class TestQuoteVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = read(GOLDEN)
        cls.ctx = ToolContext.for_scoring(paper_id="100", paper_md=cls.md)
        cls.verbatim = cls.md[1062:1159]
        cls.retyped = ("approximately 91% of top-quartile n-gram novel expressions "
                       "are not judged as creative")
        cls.stitched = _clean(cls.md[1062:1120]) + " " + _clean(cls.md[6000:6070])
        cls.fabricated = ("our method achieves a 47.3% improvement over all prior "
                          "state-of-the-art baselines on every benchmark")
        cls.elided = _clean(cls.md[1062:1105]) + " ... " + _clean(cls.md[1110:1159])

    # ── verification ──────────────────────────────────────────────────────────
    def test_verbatim_matches_byte_for_byte(self):
        r = Q.verify_quote_exact(self.ctx, quote=self.verbatim)
        self.assertTrue(r["verified"])
        self.assertEqual(r["level"], "exact_original")

    def test_retyped_verifies_only_after_normalization(self):
        self.assertEqual(self.md.find(self.retyped), -1)
        r = Q.verify_quote_exact(self.ctx, quote=self.retyped)
        self.assertTrue(r["verified"], "a cleaned-up but honest quote must still verify")
        self.assertEqual(r["level"], "exact_normalized")

    def test_fabricated_does_not_verify(self):
        r = Q.verify_quote_exact(self.ctx, quote=self.fabricated)
        self.assertFalse(r["verified"])
        self.assertEqual(r["level"], "none")

    # ── contiguity ────────────────────────────────────────────────────────────
    def test_verbatim_is_contiguous(self):
        c = Q.check_span_contiguity(self.ctx, quote=self.verbatim)
        self.assertEqual(c["verdict"], "contiguous")
        self.assertEqual(c["n_fragments"], 1)

    def test_stitched_is_caught_by_the_gap_not_the_score(self):
        f = Q.fuzzy_match_span(self.ctx, quote=self.stitched)
        c = Q.check_span_contiguity(self.ctx, quote=self.stitched)
        self.assertEqual(c["verdict"], "stitched")
        self.assertGreaterEqual(c["n_fragments"], 2)
        self.assertGreater(c["max_gap_chars"], 1000)
        # The point of the test: the score is NOT low enough to reject on its own.
        score = f["best"]["score"] if f.get("best") else f.get("score", 0.0)
        self.assertGreater(score, 0.4, "stitched quotes score deceptively well")

    def test_declared_ellipsis_is_not_punished(self):
        c = Q.check_span_contiguity(self.ctx, quote=self.elided)
        self.assertTrue(c["declared_ellipsis"])
        self.assertIn(c["verdict"], ("elided", "contiguous", "near_contiguous"))

    def test_fabricated_is_unsupported(self):
        c = Q.check_span_contiguity(self.ctx, quote=self.fabricated)
        self.assertEqual(c["verdict"], "unsupported")

    # ── locating ──────────────────────────────────────────────────────────────
    def test_locate_span_reports_section_page_and_offsets(self):
        r = Q.locate_span(self.ctx, quote=self.retyped)
        self.assertTrue(r["found"])
        self.assertEqual(r["section_title"], "ABSTRACT")
        self.assertEqual(r["page"], 0)
        self.assertEqual(r["confidence"], "exact")
        # matched_text must come from the ORIGINAL markdown, artifacts intact.
        self.assertIn("\\(", r["matched_text"])

    def test_paraphrase_is_not_laundered_into_a_quote(self):
        r = Q.fuzzy_match_span(
            self.ctx,
            quote=("the authors show that novelty metrics based on word sequences "
                   "correlate poorly with human creativity judgments"),
        )
        self.assertFalse(r["found"])
        self.assertIsNone(r["best"])

    def test_short_quote_degrades_cleanly(self):
        r = Q.fuzzy_match_span(self.ctx, quote="the model")
        self.assertTrue(r["ok"])
        self.assertIn(r.get("reason"), ("quote_too_short_for_fuzzy", None))

    def test_surrounding_context(self):
        r = Q.get_surrounding_context(self.ctx, quote=self.retyped)
        self.assertTrue(r["ok"])
        self.assertTrue(r["before"] or r["after"])
        self.assertEqual(r["section_title"], "ABSTRACT")

    # ── the batch gate ────────────────────────────────────────────────────────
    def test_batch_gate_partitions_evidence(self):
        r = Q.reject_unverified_evidence(self.ctx, evidence=[
            {"id": "verbatim", "claim": "c", "quote": self.verbatim},
            {"id": "retyped", "claim": "c", "quote": self.retyped},
            {"id": "stitched", "claim": "c", "quote": self.stitched},
            {"id": "fabricated", "claim": "c", "quote": self.fabricated},
        ])
        accepted = {x["id"] for x in r["accepted"]}
        rejected = {x["id"] for x in r["rejected"]}
        self.assertIn("verbatim", accepted)
        self.assertIn("retyped", accepted)
        self.assertIn("stitched", rejected)
        self.assertIn("fabricated", rejected)

    def test_batch_gate_flags_wrong_section(self):
        r = Q.reject_unverified_evidence(self.ctx, evidence=[
            {"id": "x", "claim": "c", "quote": self.retyped, "cited_section": "Conclusion"},
        ])
        self.assertEqual(r["n_flagged"], 1, "a real quote cited to the wrong section is flagged")

    # ── search ────────────────────────────────────────────────────────────────
    def test_bm25_search_finds_a_passage(self):
        r = I.bm25_search_paper(self.ctx, query="expert writer annotations creativity", top_k=3)
        self.assertTrue(r["ok"])
        self.assertGreater(r["n_results"], 0)
        top = r["results"][0]
        self.assertIn("start", top["span"])
        self.assertIsNotNone(top["section_title"])


if __name__ == "__main__":
    unittest.main()
