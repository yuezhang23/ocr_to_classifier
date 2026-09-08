"""Structural parsing: page attribution, paper_prep parity, and extraction invariants."""
from __future__ import annotations

import re
import unittest
from bisect import bisect_left

from review_pipeline.tests._fixtures import (
    GOLDEN, corpus_files, read, requires_corpus, requires_golden,
)
from review_pipeline.paper_model import build_parsed_paper
from review_pipeline.paper_model.structure import build_page_index, section_spans
from review_pipeline.paper_prep import _split_major_sections

_IMG = re.compile(r"!\[\]\(images/(\d+)_(\d+)\.jpg\)")


@requires_corpus
class TestPageInvariant(unittest.TestCase):
    """The OCR page-split ordinal must equal the page baked into each image filename.

    This is what licenses treating page attribution as exact rather than interpolated. It
    holds for 3234/3234 placeholders across the corpus, and will break loudly if the OCR
    output format ever changes.
    """

    def test_image_page_matches_split_ordinal(self):
        ok = bad = 0
        for path in corpus_files(80):
            md = read(path)
            idx = build_page_index(md)
            if not idx:
                continue
            for m in _IMG.finditer(md):
                if bisect_left(idx, m.start()) == int(m.group(1)):
                    ok += 1
                else:
                    bad += 1
        self.assertGreater(ok, 100, "expected many image placeholders")
        self.assertEqual(bad, 0, f"{bad} image/page mismatches")

    def test_every_file_has_page_markers(self):
        missing = [p.name for p in corpus_files(80) if not build_page_index(read(p))]
        self.assertEqual(missing, [], f"files without page markers: {missing[:5]}")


@requires_corpus
class TestPaperPrepParity(unittest.TestCase):
    """``section_spans`` must reproduce ``paper_prep`` exactly, only adding offsets.

    Section titles are the key the scorer's per-dimension reading strategy is looked up by,
    so any drift between the two splitters would silently change what each agent reads.
    """

    def test_titles_and_bodies_identical(self):
        for path in corpus_files(60):
            md = read(path)
            ref = _split_major_sections(md)
            mine = section_spans(md)
            self.assertEqual(
                [s["title"] for s in ref], [t for t, _, _ in mine], f"titles differ in {path.name}"
            )
            for sec, (_, _, span) in zip(ref, mine):
                self.assertEqual(md[span.start:span.end], sec["raw"], f"body differs in {path.name}")


@requires_corpus
class TestExtractionInvariants(unittest.TestCase):
    def test_table_and_equation_counts(self):
        for path in corpus_files(60):
            md = read(path)
            p = build_parsed_paper(path.stem, md)
            self.assertEqual(len(p.tables), md.count("<table"), f"table count in {path.name}")
            # Display math nests (an array/cases block can open a second "\[" inside the
            # outer one), and the extractor keeps the OUTER region. So the equation count
            # is bounded by the number of openers and is strictly lower where nesting
            # occurs — it must never exceed it, which would mean double-counting.
            opens = len(re.findall(r"\\\[", md))
            self.assertLessEqual(len(p.equations), opens, f"equation count in {path.name}")
            self.assertGreaterEqual(len(p.equations) * 2, opens, f"too many dropped in {path.name}")

    def test_nested_display_math_is_not_split(self):
        """A nested \[..\[..\]..\] must yield ONE equation containing the inner block."""
        from review_pipeline.paper_model.structure import _display_math_spans
        md = r"text \[ outer \[ inner \] more \] tail"
        spans = _display_math_spans(md)
        self.assertEqual(len(spans), 1)
        body = md[spans[0][0]:spans[0][1]]
        self.assertIn("inner", body)
        self.assertIn("more", body)

    def test_equation_numbers_are_never_invented(self):
        # Only 9 of 4,979 corpus equations carry \tag{}, so printed numbers are not
        # recoverable. This asserts nobody later "improves" the parser into fabricating them.
        for path in corpus_files(40):
            p = build_parsed_paper(path.stem, read(path))
            self.assertTrue(all(e.printed_number is None for e in p.equations))

    def test_ids_are_unique_and_stable(self):
        for path in corpus_files(20):
            md = read(path)
            a = build_parsed_paper(path.stem, md)
            b = build_parsed_paper(path.stem, md)
            for attr in ("sections", "figures", "tables", "equations", "algorithms"):
                ids_a = [x.id for x in getattr(a, attr)]
                self.assertEqual(len(ids_a), len(set(ids_a)), f"duplicate {attr} ids")
                self.assertEqual(ids_a, [x.id for x in getattr(b, attr)], f"{attr} unstable")

    def test_spans_are_within_bounds(self):
        for path in corpus_files(20):
            md = read(path)
            p = build_parsed_paper(path.stem, md)
            for attr in ("sections", "figures", "tables", "equations"):
                for rec in getattr(p, attr):
                    self.assertTrue(0 <= rec.span.start <= rec.span.end <= len(md))


@requires_golden
class TestGoldenStructure(unittest.TestCase):
    def setUp(self):
        self.p = build_parsed_paper("100", read(GOLDEN))

    def test_sections_and_appendix(self):
        titles = [s.title for s in self.p.sections]
        self.assertIn("ABSTRACT", titles)
        self.assertIn("2 DATA", titles)
        self.assertIn("A DATA", titles)
        appendix = {s.title for s in self.p.sections if s.is_appendix}
        self.assertIn("A DATA", appendix)
        # "2 DATA" is body text, not appendix, despite normalizing to the same name.
        self.assertNotIn("2 DATA", appendix)

    def test_page_count_and_facts(self):
        self.assertEqual(self.p.facts.page_count, 30)
        self.assertTrue(self.p.facts.has_abstract)
        self.assertTrue(self.p.facts.has_references)
        self.assertTrue(self.p.facts.has_appendix)

    def test_figure_ids_follow_filenames(self):
        self.assertTrue(any(f.id == "fig_1_0" for f in self.p.figures))
        for f in self.p.figures:
            self.assertEqual(f.page, self.p.page_at(f.span.start))


if __name__ == "__main__":
    unittest.main()
