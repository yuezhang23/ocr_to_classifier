"""Normalization and offset-map invariants.

The round-trip property is the single most important invariant in the whole tool layer:
every quote span an agent is shown is produced by mapping a normalized match back to the
original markdown, so if that mapping is wrong, every citation is silently wrong.
"""
from __future__ import annotations

import random
import unittest

from review_pipeline.tests._fixtures import (
    GOLDEN, corpus_files, read, requires_corpus, requires_golden,
)
from review_pipeline.paper_model.normalize import normalize_markdown, normalize_query


class TestRules(unittest.TestCase):
    """Golden cases for each rule, derived from artifacts measured in the corpus."""

    def n(self, s: str) -> str:
        return normalize_markdown(s).text

    def test_hyphen_space_collapse(self):
        # 12,472 occurrences across 40 corpus papers — the dominant OCR artifact.
        self.assertEqual(self.n("open- source"), self.n("open-source"))
        self.assertEqual(self.n("zero- shot"), self.n("zeroshot"))
        self.assertEqual(self.n("state - of - the - art"), self.n("state-of-the-art"))

    def test_math_delimiters_keep_body(self):
        self.assertEqual(self.n(r"\(n\) - gram"), self.n("n-gram"))
        self.assertEqual(self.n(r"\(91\%\)"), self.n("91%"))

    def test_html_tags_become_space(self):
        self.assertEqual(self.n("<td>a</td><td>b</td>"), "a b")
        self.assertEqual(self.n("a<br>b"), "a b")

    def test_page_split_removed(self):
        self.assertEqual(self.n("a\n<--- Page Split --->\nb"), "a b")

    def test_whitespace_collapse_and_quotes(self):
        self.assertEqual(self.n("a  \n\t b"), "a b")
        self.assertEqual(self.n("“q”"), '"q"')

    def test_image_placeholder_removed(self):
        self.assertEqual(self.n("a ![](images/2_0.jpg) b"), "a b")

    def test_idempotent(self):
        text = r"The \(n\) - gram open- source  <b>result</b>"
        once = self.n(text)
        self.assertEqual(self.n(once), once)

    def test_deterministic(self):
        text = r"repeat \(x\) - y"
        self.assertEqual(self.n(text), self.n(text))

    def test_empty_and_garbage(self):
        self.assertEqual(self.n(""), "")
        self.assertEqual(normalize_query(""), "")
        self.assertIsInstance(self.n("<<<>>>"), str)


@requires_golden
class TestGoldenQuote(unittest.TestCase):
    """The motivating case: a quote with zero raw matches must locate exactly."""

    QUOTE = ("approximately 91% of top-quartile n-gram novel expressions "
             "are not judged as creative")

    def setUp(self):
        self.md = read(GOLDEN)
        self.nt = normalize_markdown(self.md)

    def test_quote_absent_from_raw_markdown(self):
        self.assertEqual(self.md.find(self.QUOTE), -1)

    def test_quote_found_after_normalization_and_maps_back(self):
        q = normalize_query(self.QUOTE)
        i = self.nt.text.find(q)
        self.assertNotEqual(i, -1, "normalized quote should be present")
        a, b = self.nt.omap.to_original_span(i, i + len(q))
        original = self.md[a:b]
        self.assertIn("91", original)
        self.assertIn("gram", original)
        self.assertEqual(normalize_markdown(original).text.strip(), q)


@requires_corpus
class TestOffsetMapProperties(unittest.TestCase):
    N_FILES = 40
    N_SPANS = 40

    def test_roundtrip_and_monotonicity(self):
        random.seed(11)
        failures = 0
        checked = 0
        for path in corpus_files(self.N_FILES):
            md = read(path)
            nt = normalize_markdown(md)
            starts = list(nt.omap.norm_starts)
            self.assertEqual(starts, sorted(starts), f"{path.name}: map not monotonic")
            self.assertEqual(nt.omap.norm_len, len(nt.text))
            for o in nt.omap.orig_starts:
                self.assertTrue(0 <= o <= len(md))

            text = nt.text
            if len(text) < 300:
                continue
            for _ in range(self.N_SPANS):
                a = random.randrange(0, len(text) - 150)
                b = a + random.randrange(50, 150)
                sub = text[a:b].strip()
                if not sub:
                    continue
                checked += 1
                x, y = nt.omap.to_original_span(a, b)
                if sub not in normalize_markdown(md[x:y]).text:
                    failures += 1
        self.assertGreater(checked, 500, "expected a meaningful number of spans")
        # A tiny residue is tolerated: a span can begin mid-escape (e.g. on the '$' of
        # '\\$'), and re-normalizing that fragment legitimately drops the bare punctuation.
        self.assertLess(failures / checked, 0.002, f"{failures}/{checked} round-trips failed")


if __name__ == "__main__":
    unittest.main()
