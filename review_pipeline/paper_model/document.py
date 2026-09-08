"""
``ParsedPaper`` — the immutable per-paper model every structure/quote tool reads.

Built once per paper (~30ms measured over the 300-paper corpus) and bound into the tool
context. Tools never construct, mutate, or write it.

Caching policy: the JSON form exists for **provenance**, not speed — it records exactly what
structure an agent was shown when a review needs auditing. The normalized text, offset map
and shingle index are deliberately NOT serialized: they rebuild deterministically in tens of
milliseconds, whereas persisting ~24k offset runs costs more than recomputing them and
risks a stale map silently mislocating every span. ``from_json`` therefore revalidates
against both the markdown hash and ``NORM_VERSION``.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from review_pipeline.paper_model.matching import ShingleIndex
from review_pipeline.paper_model.normalize import (
    NORM_VERSION,
    NormalizedText,
    OffsetMap,
    normalize_markdown,
)
from review_pipeline.paper_model.structure import (
    PAGE_BASIS_NONE,
    PAGE_BASIS_OCR,
    PAGE_BASIS_PDF,
    AlgorithmRec,
    EquationRec,
    FigureRec,
    SectionRec,
    Span,
    TableRec,
    build_algorithms,
    build_equations,
    build_figures,
    build_page_index,
    build_sections,
    build_tables,
    page_of,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PaperFacts:
    """Only what is genuinely derivable from the markdown.

    Deliberately absent: venue, track, and supplementary-material presence. Measured over
    145 corpus papers, zero carry a venue banner (the OCR strips it), and neither track nor
    supplementary status appears anywhere in the pipeline's inputs. Inventing them would be
    worse than returning None.
    """

    title: str | None
    title_source: str | None
    page_count: int
    char_count: int
    n_sections: int
    n_figures: int
    n_tables: int
    n_display_equations: int
    n_algorithms: int
    has_abstract: bool
    has_references: bool
    has_appendix: bool
    appendix_section_ids: tuple[str, ...]
    front_matter_lines: tuple[str, ...]


@dataclass(slots=True)
class ParsedPaper:
    paper_id: str
    md: str
    md_sha256: str
    source: str
    norm_version: str
    page_index: list[int]
    page_basis: str
    pdf_page_count: int | None
    sections: tuple[SectionRec, ...]
    figures: tuple[FigureRec, ...]
    tables: tuple[TableRec, ...]
    equations: tuple[EquationRec, ...]
    algorithms: tuple[AlgorithmRec, ...]
    facts: PaperFacts
    warnings: tuple[str, ...] = ()
    _norm: NormalizedText | None = field(default=None, repr=False)
    _shingles: ShingleIndex | None = field(default=None, repr=False)

    # ── lazily built matching surfaces ────────────────────────────────────────
    @property
    def normalized(self) -> NormalizedText:
        if self._norm is None:
            self._norm = normalize_markdown(self.md)
        return self._norm

    @property
    def norm(self) -> str:
        return self.normalized.text

    @property
    def omap(self) -> OffsetMap:
        return self.normalized.omap

    @property
    def shingles(self) -> ShingleIndex:
        if self._shingles is None:
            self._shingles = ShingleIndex(self.norm)
        return self._shingles

    # ── lookups ───────────────────────────────────────────────────────────────
    def page_at(self, offset: int) -> int | None:
        return page_of(self.page_index, offset)

    def section_at(self, offset: int) -> SectionRec | None:
        for s in self.sections:
            if s.span.start <= offset < s.span.end:
                return s
        return None

    def section_by_id(self, section_id: str) -> SectionRec | None:
        return next((s for s in self.sections if s.id == section_id), None)

    def page_note(self) -> dict[str, Any]:
        from review_pipeline.paper_model.structure import PAGE_BASIS_NOTE
        return {"page_basis": self.page_basis, "page_basis_note": PAGE_BASIS_NOTE}

    # ── serialization (provenance only; see module docstring) ─────────────────
    def to_json(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "md_sha256": self.md_sha256,
            "source": self.source,
            "norm_version": self.norm_version,
            "page_index": list(self.page_index),
            "page_basis": self.page_basis,
            "pdf_page_count": self.pdf_page_count,
            "sections": [_rec(s) for s in self.sections],
            "figures": [_rec(f) for f in self.figures],
            "tables": [_rec(t) for t in self.tables],
            "equations": [_rec(e) for e in self.equations],
            "algorithms": [_rec(a) for a in self.algorithms],
            "facts": asdict(self.facts),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_json(cls, data: dict, md: str, paper_id: str | None = None) -> "ParsedPaper | None":
        """Rehydrate only if the cache still describes THIS markdown and normalizer."""
        if not isinstance(data, dict):
            return None
        if data.get("md_sha256") != _sha(md):
            logger.info("[paper_model] cached parse is for different markdown; rebuilding")
            return None
        if data.get("norm_version") != NORM_VERSION:
            logger.info(
                "[paper_model] cached parse used %s, current is %s; rebuilding",
                data.get("norm_version"), NORM_VERSION,
            )
            return None
        return build_parsed_paper(paper_id or data.get("paper_id", ""), md,
                                  source=data.get("source", "cache"))


def _rec(obj) -> dict:
    d = asdict(obj)
    for k, v in list(d.items()):
        if isinstance(v, dict) and set(v) == {"start", "end"}:
            continue
        if isinstance(v, tuple):
            d[k] = [list(x) if isinstance(x, tuple) else x for x in v]
    return d


def _sha(md: str) -> str:
    return hashlib.sha256(md.encode("utf-8")).hexdigest()


_ABSTRACT_HINTS = ("abstract",)
_REFERENCE_HINTS = ("reference", "bibliograph")


def build_parsed_paper(
    paper_id: str, md: str, *, source: str = "markdown", pdf_path: str | None = None,
) -> ParsedPaper:
    """Parse markdown into the immutable model. Pure except for an optional PDF page check."""
    page_index = build_page_index(md)
    sections = build_sections(md, page_index)
    figures = build_figures(md, sections)
    tables = build_tables(md, sections, page_index)
    equations = build_equations(md, sections, page_index)
    algorithms = build_algorithms(md, sections, page_index)

    warnings: list[str] = []
    if not page_index:
        warnings.append("no_page_split_markers")
    unbalanced = md.count("\\(") - md.count("\\)")
    if unbalanced:
        warnings.append(f"unbalanced_inline_math:{unbalanced}")

    page_basis = PAGE_BASIS_OCR if page_index else PAGE_BASIS_NONE
    pdf_page_count = None
    if pdf_path:
        pdf_page_count, page_basis = _cross_check_pdf(pdf_path, page_index, page_basis, warnings)

    title, title_source = _extract_title(md, page_index)
    canon = {s.canonical for s in sections}
    facts = PaperFacts(
        title=title, title_source=title_source,
        page_count=len(page_index), char_count=len(md),
        n_sections=len(sections), n_figures=len(figures), n_tables=len(tables),
        n_display_equations=len(equations), n_algorithms=len(algorithms),
        has_abstract=any(h in c for c in canon for h in _ABSTRACT_HINTS),
        has_references=any(h in c for c in canon for h in _REFERENCE_HINTS),
        has_appendix=any(s.is_appendix for s in sections),
        appendix_section_ids=tuple(s.id for s in sections if s.is_appendix),
        front_matter_lines=_front_matter(md, sections),
    )

    return ParsedPaper(
        paper_id=paper_id, md=md, md_sha256=_sha(md), source=source,
        norm_version=NORM_VERSION, page_index=page_index, page_basis=page_basis,
        pdf_page_count=pdf_page_count, sections=tuple(sections), figures=tuple(figures),
        tables=tuple(tables), equations=tuple(equations), algorithms=tuple(algorithms),
        facts=facts, warnings=tuple(warnings),
    )


def _cross_check_pdf(pdf_path, page_index, page_basis, warnings) -> tuple[int | None, str]:
    """Compare the OCR page count against the real PDF, when one happens to exist.

    PyMuPDF is already a pipeline dependency, so this costs ~10ms and is the only way to
    tell whether the OCR dropped a page.
    """
    try:
        import fitz
        with fitz.open(pdf_path) as doc:
            count = doc.page_count
        if count == len(page_index):
            return count, PAGE_BASIS_PDF
        warnings.append(f"page_drift:{count - len(page_index)}")
        return count, page_basis
    except Exception as exc:                                   # noqa: BLE001
        logger.debug("[paper_model] PDF page cross-check skipped: %s", exc)
        return None, page_basis


def _extract_title(md: str, page_index: list[int]) -> tuple[str | None, str | None]:
    """First level-1 heading on page 0.

    Only 162/300 corpus papers have exactly one '#', and some emit '# Figure 6: ...'
    mid-document, so the constraint that matters is *on page 0*, not *unique*.
    """
    from review_pipeline.paper_model.structure import _HEADING_RE, _clean_title
    limit = page_index[0] if page_index else len(md)
    pos = 0
    for line in md[:limit].splitlines(keepends=True):
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) == 1:
            title = _clean_title(m.group(2))
            if title:
                return title, "h1_page0"
        pos += len(line)
    for line in md[:limit].splitlines():
        if line.strip():
            return line.strip().lstrip("# ").strip(), "first_line"
    return None, None


def _front_matter(md: str, sections) -> tuple[str, ...]:
    """Author/affiliation candidates. Low confidence by nature — ICLR is double-blind."""
    end = sections[0].span.end if sections else min(len(md), 2000)
    lines = [ln.strip() for ln in md[:end].splitlines() if ln.strip()]
    return tuple(ln for ln in lines if not ln.startswith("#"))[:12]
