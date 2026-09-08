"""
Structural extraction over OCR markdown: pages, sections, figures, tables, equations,
algorithm blocks.

Everything here is deterministic Python — no LLM, no network. Offsets are always into the
ORIGINAL markdown.

Page attribution is exact, not heuristic
----------------------------------------
The OCR backend (``DeepSeek-OCR-vllm/run_dpsk_ocr_pdf.py``) appends a literal
``<--- Page Split --->`` after every emitted page, incrementing the same counter it bakes
into ``images/<page>_<idx>.jpg``. Verified across all 300 corpus papers: every file carries
the markers, and ``bisect_left(splits, image_offset) == int(page)`` for all 3234 image
placeholders, with zero mismatches. So page-of-offset is a bisect, not an interpolation.

The one caveat is real and is surfaced on every page-bearing result: that loop skips
degenerate pages *before* incrementing the counter, so this is the **OCR-emitted** page
index, which can drift from the printed PDF page. It is a whole-document property, not
per-region uncertainty.
"""
from __future__ import annotations

import bisect
import html
import re
from dataclasses import dataclass

# Section-splitting POLICY is imported wholesale from paper_prep — this module only adds
# offset bookkeeping. Duplicating the predicates would let the two drift apart, and the
# scorer's section selections are keyed on paper_prep's exact titles.
from review_pipeline.paper_prep import (  # noqa: F401
    _HEADING_RE,
    _MAJOR_HEADING_LEVEL,
    _clean_title,
    _is_major_heading,
)
from review_pipeline.section_prep import _ALIASES, _normalize_section

PAGE_SPLIT = "<--- Page Split --->"
PAGE_BASIS_OCR = "ocr_emitted_index"
PAGE_BASIS_PDF = "pdf_verified"
PAGE_BASIS_NONE = "unavailable"

PAGE_BASIS_NOTE = (
    "0-based index over OCR-emitted pages. Pages the OCR stage skipped are not counted, "
    "so this may differ from the printed PDF page number."
)

_IMG_RE = re.compile(r"!\[\]\(images/(\d+)_(\d+)\.(?:jpg|jpeg|png)\)")
_TABLE_RE = re.compile(r"<table>.*?</table>", re.IGNORECASE)
_DISPLAY_MATH_RE = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
_FIG_CAPTION_RE = re.compile(
    r"<center>\s*(Figure|Fig\.?)\s*(\d+)\s*[:.]?\s*(.*?)</center>", re.IGNORECASE | re.DOTALL
)
_FIG_CAPTION_PLAIN_RE = re.compile(r"(?m)^\s*(Figure|Fig\.?)\s*(\d+)\s*[:.]\s*(.+)$")
_TABLE_CAPTION_RE = re.compile(r"(?m)^\s*Table\s*(\d+)\s*[:.]\s*(.+)$")
_ALGO_HEADING_RE = re.compile(r"(?mi)^#{0,6}\s*(Algorithm|Procedure)\s+([A-Z]?\.?\d+)")
_ALGO_CAPTION_RE = re.compile(r"(?mi)^\s*(Algorithm|Procedure)\s+([A-Z]?\.?\d+)\s*[: ]")
_TAG_RE = re.compile(r"<[^<>]{0,120}>")
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True, slots=True)
class SectionRec:
    id: str
    index: int
    title: str
    canonical: str
    alias: str | None
    level: int
    span: Span
    page_start: int | None
    page_end: int | None
    is_appendix: bool
    char_count: int


@dataclass(frozen=True, slots=True)
class FigureRec:
    id: str
    page: int
    index_on_page: int
    span: Span
    caption: str | None
    label: str | None
    section_id: str | None


@dataclass(frozen=True, slots=True)
class TableRec:
    id: str
    index: int
    span: Span
    page: int | None
    n_rows: int
    n_cols: int
    caption: str | None
    caption_position: str | None
    label: str | None
    section_id: str | None
    cells: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class EquationRec:
    id: str
    index: int
    display: bool
    latex: str
    span: Span
    page: int | None
    section_id: str | None
    printed_number: None = None      # never recoverable; see get_equations' note


@dataclass(frozen=True, slots=True)
class AlgorithmRec:
    id: str
    index: int
    label: str | None
    span: Span
    page: int | None
    section_id: str | None
    body: str
    source: str
    confidence: str = "heuristic"


# ── pages ────────────────────────────────────────────────────────────────────────
def build_page_index(md: str) -> list[int]:
    """Original offsets of each page-split marker, ascending."""
    return [m.start() for m in re.finditer(re.escape(PAGE_SPLIT), md)]


def page_of(page_index: list[int], offset: int) -> int | None:
    """0-based OCR-emitted page containing ``offset``; None when no markers exist."""
    if not page_index:
        return None
    return bisect.bisect_left(page_index, offset)


# ── sections (offsets retained; policy borrowed from paper_prep) ──────────────────
def section_spans(md: str) -> list[tuple[str, int, Span]]:
    """Same boundaries as ``paper_prep._split_major_sections``, with offsets kept.

    ``_split_major_sections`` strips whitespace off each body, which discards the offsets we
    need. Rather than re-anchor with ``md.find`` (ambiguous when a heading repeats), this
    walks the identical loop and records positions, delegating every *decision* to the
    imported predicates.
    """
    lines = md.splitlines(keepends=True)
    levels = {len(m.group(1)) for ln in lines if (m := _HEADING_RE.match(ln))}
    major_level = (
        _MAJOR_HEADING_LEVEL if _MAJOR_HEADING_LEVEL in levels
        else (min(levels) if levels else _MAJOR_HEADING_LEVEL)
    )

    out: list[tuple[str, int, Span]] = []
    cur_title: str | None = None
    cur_start = 0
    cur_level = major_level
    pos = 0
    buf_started = False

    def flush(end: int) -> None:
        if not buf_started:
            return
        raw = md[cur_start:end]
        stripped = raw.strip()
        if not stripped:
            return
        lead = len(raw) - len(raw.lstrip())
        title = cur_title if cur_title is not None else "Front Matter"
        out.append((title, cur_level, Span(cur_start + lead, cur_start + lead + len(stripped))))

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            title = _clean_title(m.group(2))
            if title and _is_major_heading(len(m.group(1)), title, major_level):
                flush(pos)
                cur_title = title
                cur_level = len(m.group(1))
                cur_start = pos
                buf_started = True
                pos += len(line)
                continue
        if not buf_started:
            buf_started = True
            cur_start = 0
            cur_level = major_level
        pos += len(line)
    flush(pos)

    if not out:
        stripped = md.strip()
        lead = len(md) - len(md.lstrip())
        return [("Full Paper", major_level, Span(lead, lead + len(stripped)))]
    return out


def build_sections(md: str, page_index: list[int]) -> list[SectionRec]:
    recs: list[SectionRec] = []
    seen_references = False
    for i, (title, level, span) in enumerate(section_spans(md)):
        canonical = _normalize_section(title)
        alias = _ALIASES.get(canonical)
        if alias == "References" or "reference" in canonical or "bibliograph" in canonical:
            seen_references = True
            is_appendix = False
        else:
            is_appendix = (
                alias == "Appendix / Supplementary"
                or "appendix" in canonical
                or "supplementary" in canonical
                # After the references, a bare letter-prefixed heading ("A DATA") is an
                # appendix section, whereas "2 DATA" earlier in the paper is not.
                or bool(seen_references and re.match(r"^[A-Z](?:\b|\.)", title))
            )
        recs.append(SectionRec(
            id=f"sec_{i}", index=i, title=title, canonical=canonical, alias=alias,
            level=level, span=span,
            page_start=page_of(page_index, span.start),
            page_end=page_of(page_index, max(span.start, span.end - 1)),
            is_appendix=is_appendix, char_count=span.end - span.start,
        ))
    return recs


def _section_id_at(sections: list[SectionRec], offset: int) -> str | None:
    for s in sections:
        if s.span.start <= offset < s.span.end:
            return s.id
    return None


# ── figures ──────────────────────────────────────────────────────────────────────
def build_figures(md: str, sections: list[SectionRec]) -> list[FigureRec]:
    out: list[FigureRec] = []
    for m in _IMG_RE.finditer(md):
        page, idx = int(m.group(1)), int(m.group(2))
        span = Span(m.start(), m.end())
        caption = label = None
        tail = md[m.end():m.end() + 600]
        cm = _FIG_CAPTION_RE.search(tail) or _FIG_CAPTION_PLAIN_RE.search(tail)
        if cm:
            label = f"Figure {cm.group(2)}"
            caption = _strip_tags(cm.group(3)).strip()
        out.append(FigureRec(
            id=f"fig_{page}_{idx}", page=page, index_on_page=idx, span=span,
            caption=caption, label=label,
            section_id=_section_id_at(sections, m.start()),
        ))
    return out


# ── tables ───────────────────────────────────────────────────────────────────────
def _strip_tags(s: str) -> str:
    return html.unescape(_TAG_RE.sub(" ", s)).strip()


def _parse_table(block: str) -> tuple[tuple[tuple[str, ...], ...], int, int]:
    rows: list[tuple[str, ...]] = []
    for rm in _ROW_RE.finditer(block):
        cells = tuple(
            html.unescape(
                re.sub(r"<br\s*/?>", "\n", cm.group(1), flags=re.IGNORECASE)
            ).strip()
            for cm in _CELL_RE.finditer(rm.group(1))
        )
        cells = tuple(_TAG_RE.sub("", c).strip() for c in cells)
        if cells:
            rows.append(cells)
    n_cols = max((len(r) for r in rows), default=0)
    return tuple(rows), len(rows), n_cols


def build_tables(md: str, sections: list[SectionRec], page_index: list[int]) -> list[TableRec]:
    out: list[TableRec] = []
    for i, m in enumerate(_TABLE_RE.finditer(md)):
        cells, n_rows, n_cols = _parse_table(m.group(0))
        caption = label = position = None
        after = _TABLE_CAPTION_RE.search(md[m.end():m.end() + 400])
        if after:
            label, caption, position = f"Table {after.group(1)}", after.group(2).strip(), "after"
        else:
            before_text = md[max(0, m.start() - 1200):m.start()]
            hits = list(_TABLE_CAPTION_RE.finditer(before_text))
            if hits:
                last = hits[-1]
                label, caption, position = f"Table {last.group(1)}", last.group(2).strip(), "before"
        out.append(TableRec(
            id=f"table_{i}", index=i, span=Span(m.start(), m.end()),
            page=page_of(page_index, m.start()), n_rows=n_rows, n_cols=n_cols,
            caption=caption, caption_position=position, label=label,
            section_id=_section_id_at(sections, m.start()), cells=cells,
        ))
    return out


# ── equations ────────────────────────────────────────────────────────────────────
def _display_math_spans(md: str, max_len: int = 8000) -> list[tuple[int, int]]:
    """Find ``\\[ ... \\]`` regions, honouring nesting.

    A non-greedy regex is wrong here: corpus papers contain nested display math (an array
    or cases block opening a second ``\\[`` inside the outer one), and the regex would
    return the INNER pair, splitting one equation into a fragment. This walks the
    delimiters and keeps depth, so the outermost region wins.

    ``max_len`` bounds the damage from an unbalanced opener: rather than swallowing the
    rest of the document, an over-long region is abandoned.
    """
    spans: list[tuple[int, int]] = []
    i, n = 0, len(md)
    while i < n - 1:
        if md[i] == "\\" and md[i + 1] == "[":
            depth, j = 1, i + 2
            while j < n - 1 and depth:
                if md[j] == "\\" and md[j + 1] == "[":
                    depth += 1
                    j += 2
                elif md[j] == "\\" and md[j + 1] == "]":
                    depth -= 1
                    j += 2
                else:
                    j += 1
                if j - i > max_len:
                    break
            if depth == 0:
                spans.append((i, j))
                i = j
                continue
        i += 1
    return spans


def build_equations(md: str, sections: list[SectionRec], page_index: list[int]) -> list[EquationRec]:
    """Display equations only.

    Inline math is ~8x more common and never carries a number, so indexing it would cost
    memory for no query value; ``get_equations`` exposes an on-demand inline scan instead.
    """
    out: list[EquationRec] = []
    for i, (start, end) in enumerate(_display_math_spans(md)):
        out.append(EquationRec(
            id=f"eq_{i}", index=i, display=True, latex=md[start + 2:end - 2].strip(),
            span=Span(start, end), page=page_of(page_index, start),
            section_id=_section_id_at(sections, start),
        ))
    return out


# ── algorithms ───────────────────────────────────────────────────────────────────
def build_algorithms(md: str, sections: list[SectionRec], page_index: list[int]) -> list[AlgorithmRec]:
    anchors: list[tuple[int, str, str]] = []
    for m in _ALGO_HEADING_RE.finditer(md):
        anchors.append((m.start(), f"{m.group(1).title()} {m.group(2)}", "heading"))
    for m in _ALGO_CAPTION_RE.finditer(md):
        if not any(abs(m.start() - a[0]) < 5 for a in anchors):
            anchors.append((m.start(), f"{m.group(1).title()} {m.group(2)}", "caption_line"))
    anchors.sort()

    out: list[AlgorithmRec] = []
    for i, (start, label, source) in enumerate(anchors):
        limit = anchors[i + 1][0] if i + 1 < len(anchors) else len(md)
        nxt_heading = md.find("\n## ", start + 1)
        if nxt_heading != -1:
            limit = min(limit, nxt_heading)
        end = min(limit, start + 3000)
        # Pseudocode is frequently rendered as an HTML table by the OCR stage; absorb a
        # table that starts right after the anchor so the body is not just the caption.
        tm = _TABLE_RE.search(md, start, min(len(md), start + 400))
        if tm and tm.end() > end:
            end = tm.end()
            source = "table"
        out.append(AlgorithmRec(
            id=f"algo_{i}", index=i, label=label, span=Span(start, end),
            page=page_of(page_index, start),
            section_id=_section_id_at(sections, start),
            body=md[start:end].strip(), source=source,
        ))
    return out
