"""
Cluster 1 — paper structure & ingestion (9 tools).

All deterministic reads over the ``ParsedPaper`` bound to the context. No LLM, no network.

Every tool returns a structured envelope and never raises: an agent calling a tool with a
bad argument should get an actionable ``detail`` telling it what to do next, not an
exception that ends its turn.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from review_pipeline.tools.spec import ToolContext, fail, ok, toolrag

logger = logging.getLogger(__name__)

_S = {"type": "string"}
_I = {"type": "integer"}

_PAGE_NOTE = (
    "Page numbers index OCR-emitted pages (0-based) and may differ from the printed PDF "
    "page if the OCR stage skipped a page."
)


def _need_paper(ctx: ToolContext, tool: str):
    paper = ctx.ensure_paper()
    if paper is None:
        return None, fail(
            tool, "unavailable",
            "No paper is loaded. Call parse_pdf with a markdown_path or pdf_path first.",
        )
    return paper, None


# ── parse_pdf ────────────────────────────────────────────────────────────────────
@toolrag(
    name="parse_pdf",
    cluster="structure",
    tags=("ingest", "load", "pdf", "markdown"),
    stages=("review", "score"),
    cost="gpu",
    filesystem=True,
    description=(
        "Load a paper for analysis. ACCEPTS MARKDOWN OR PDF: pass markdown_path for an "
        "already-converted .md/.mmd file (the normal case), or pdf_path to run OCR "
        "(requires a GPU backend and may be unavailable). Must be called before the other "
        "paper tools if no paper is already loaded."
    ),
    returns="{ok, paper_id, source, page_count, page_basis, n_sections, n_figures, n_tables, title, warnings}",
    params={
        "type": "object",
        "properties": {
            "markdown_path": {**_S, "description": "Path to a .md/.mmd file already converted from the PDF."},
            "pdf_path": {**_S, "description": "Path to a PDF; only used when no markdown is available."},
        },
        "required": [],
    },
)
def parse_pdf(ctx: ToolContext, markdown_path: str | None = None, pdf_path: str | None = None) -> dict:
    tool = "parse_pdf"

    # Already loaded (the pipeline binds paper_md up front) — report it.
    if ctx.paper is not None or ctx.paper_md:
        paper = ctx.ensure_paper()
        return _describe(tool, paper)

    if markdown_path:
        path = _resolve(ctx, markdown_path)
        if path is None:
            return fail(tool, "invalid_args", f"Path is outside the permitted roots: {markdown_path}")
        try:
            ctx.paper_md = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            return fail(tool, "not_found", f"Could not read {markdown_path}: {exc}")
        return _describe(tool, ctx.ensure_paper())

    if ctx.cache is not None:
        try:
            if ctx.cache.exists("ocr"):
                ctx.paper_md = ctx.cache.load("ocr")
                return _describe(tool, ctx.ensure_paper())
        except Exception as exc:                                  # noqa: BLE001
            logger.debug("[parse_pdf] cache lookup failed: %s", exc)

    if pdf_path:
        path = _resolve(ctx, pdf_path)
        if path is None:
            return fail(tool, "invalid_args", f"Path is outside the permitted roots: {pdf_path}")
        try:
            # Broad except is deliberate: ocr._load_backend() resolves the vLLM backend at
            # <repo-root>/DeepSeek-OCR-vllm/, but the upstream code actually ships under
            # DeepSeek-OCR-master/, so a stock checkout raises ImportError here by default.
            # This must degrade to a reportable result, never propagate.
            from review_pipeline import ocr
            md, _ = ocr.convert_pdf_to_markdown(
                ctx.paper_id, Path(path), Path(path).parent / f"{ctx.paper_id}_ocr_output"
            )
            ctx.paper_md = md
            return _describe(tool, ctx.ensure_paper(), source="ocr")
        except Exception as exc:                                  # noqa: BLE001
            return fail(
                tool, "unavailable",
                "OCR backend unavailable (needs a GPU, vLLM, and the DeepSeek-OCR-vllm "
                f"backend reachable at the repo root). Supply markdown_path instead. [{type(exc).__name__}]",
            )

    return fail(tool, "invalid_args", "Provide markdown_path or pdf_path.")


def _resolve(ctx: ToolContext, raw: str) -> str | None:
    """Confine a caller-supplied path to the allowed roots.

    Ground truth (human reviews, accept/reject labels) lives in the package directory that
    agents run with as cwd, so an unconstrained path argument is a leak vector on par with
    OpenReview access.
    """
    path = os.path.realpath(raw)
    if not ctx.allowed_roots:
        return path
    return next(
        (path for root in ctx.allowed_roots
         if path.startswith(os.path.realpath(root) + os.sep) or path == os.path.realpath(root)),
        None,
    )


def _describe(tool: str, paper, source: str | None = None) -> dict:
    f = paper.facts
    return ok(
        tool, paper_id=paper.paper_id, source=source or paper.source,
        title=f.title, title_source=f.title_source,
        page_count=f.page_count, pdf_page_count=paper.pdf_page_count,
        char_count=f.char_count, n_sections=f.n_sections, n_figures=f.n_figures,
        n_tables=f.n_tables, n_display_equations=f.n_display_equations,
        n_algorithms=f.n_algorithms, warnings=list(paper.warnings), **paper.page_note(),
    )


# ── list_sections ────────────────────────────────────────────────────────────────
@toolrag(
    name="list_sections",
    cluster="structure",
    tags=("outline", "sections", "navigate", "toc"),
    description=(
        "List every major section of the paper with its id, title, page range and size. "
        "Call this first to see what the paper contains before requesting section text."
    ),
    returns="{ok, n_sections, sections:[{id,index,title,canonical,page_start,page_end,char_count,is_appendix,preview}]}",
    params={
        "type": "object",
        "properties": {
            "include_appendix": {"type": "boolean", "description": "Include appendix sections (default true)."},
            "min_chars": {**_I, "description": "Skip sections shorter than this."},
        },
        "required": [],
    },
)
def list_sections(ctx: ToolContext, include_appendix: bool = True, min_chars: int = 0) -> dict:
    paper, err = _need_paper(ctx, "list_sections")
    if err:
        return err
    rows = []
    for s in paper.sections:
        if not include_appendix and s.is_appendix:
            continue
        if s.char_count < min_chars:
            continue
        body = paper.md[s.span.start:s.span.end]
        rows.append({
            "id": s.id, "index": s.index, "title": s.title, "canonical": s.canonical,
            "alias": s.alias, "page_start": s.page_start, "page_end": s.page_end,
            "char_count": s.char_count, "is_appendix": s.is_appendix,
            "preview": " ".join(body[:400].split())[:160],
        })
    return ok("list_sections", n_sections=len(rows), sections=rows, **paper.page_note())


# ── get_section ──────────────────────────────────────────────────────────────────
@toolrag(
    name="get_section",
    cluster="structure",
    tags=("sections", "text", "read"),
    description=(
        "Return the text of one section, by id (from list_sections), by index, or by name. "
        "Name lookup tolerates numbering and common synonyms ('methodology' finds "
        "'3 METHODS'). Long sections are paginated via offset."
    ),
    returns="{ok, id, title, page_start, page_end, span, text, truncated, next_offset, total_chars}",
    params={
        "type": "object",
        "properties": {
            "section_id": {**_S, "description": "Section id such as 'sec_3'."},
            "name": {**_S, "description": "Section title or a synonym."},
            "index": {**_I, "description": "0-based section index."},
            "mode": {"type": "string", "enum": ["raw", "text"],
                     "description": "'raw' = original markdown; 'text' = normalized prose."},
            "max_chars": {**_I, "description": "Maximum characters to return (default 20000)."},
            "offset": {**_I, "description": "Character offset within the section, for paging."},
        },
        "required": [],
    },
)
def get_section(
    ctx: ToolContext, section_id: str | None = None, name: str | None = None,
    index: int | None = None, mode: str = "raw", max_chars: int = 20_000, offset: int = 0,
) -> dict:
    tool = "get_section"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err

    sec = None
    if section_id:
        sec = paper.section_by_id(section_id)
        if sec is None:
            return fail(tool, "not_found", f"No section with id {section_id!r}. Call list_sections.")
    elif index is not None:
        if not (0 <= index < len(paper.sections)):
            return fail(tool, "not_found", f"index {index} out of range (0..{len(paper.sections)-1}).")
        sec = paper.sections[index]
    elif name:
        matches = _match_sections(paper, name)
        if not matches:
            return fail(
                tool, "not_found",
                f"No section matched {name!r}; call list_sections for the "
                f"{len(paper.sections)} available titles.",
            )
        if len(matches) > 1:
            # Real case: a paper can have both "2 DATA" and "A DATA" (body + appendix),
            # which normalize to the same name. Guessing would silently cite the wrong one.
            return fail(
                tool, "ambiguous",
                f"{name!r} matches {len(matches)} sections; re-call with section_id.",
                candidates=[
                    {"id": s.id, "title": s.title, "page_start": s.page_start,
                     "is_appendix": s.is_appendix}
                    for s in matches
                ],
            )
        sec = matches[0]
    else:
        return fail(tool, "invalid_args", "Provide section_id, index, or name.")

    body = paper.md[sec.span.start:sec.span.end]
    if mode == "text":
        from review_pipeline.paper_model.normalize import normalize_markdown
        body = normalize_markdown(body, lower=False).text

    offset = max(0, offset)
    chunk = body[offset:offset + max(1, max_chars)]
    end = offset + len(chunk)
    return ok(
        tool, id=sec.id, index=sec.index, title=sec.title, canonical=sec.canonical,
        page_start=sec.page_start, page_end=sec.page_end, is_appendix=sec.is_appendix,
        span=sec.span.as_dict(), text=chunk, total_chars=len(body),
        truncated=end < len(body), next_offset=end if end < len(body) else None,
        **paper.page_note(),
    )


def _match_sections(paper, name: str) -> list:
    from review_pipeline.section_prep import _ALIASES, _normalize_section
    want = _normalize_section(name)
    exact = [s for s in paper.sections if s.title.lower() == name.lower()]
    if exact:
        return exact
    canon = [s for s in paper.sections if s.canonical == want]
    if canon:
        return canon
    alias = _ALIASES.get(want)
    if alias:
        by_alias = [s for s in paper.sections if s.alias == alias]
        if by_alias:
            return by_alias
    return [s for s in paper.sections if want and want in s.canonical]


# ── get_figure ───────────────────────────────────────────────────────────────────
@toolrag(
    name="get_figure",
    cluster="structure",
    tags=("figure", "caption", "visual"),
    description=(
        "Return a figure's caption, page, owning section and surrounding text. The figure "
        "IMAGE ITSELF IS NOT AVAILABLE — the OCR stage strips image data and keeps only a "
        "position placeholder — so never describe what a figure depicts beyond its caption."
    ),
    returns="{ok, id, page, caption, label, section_id, context_before, context_after, image_available:false}",
    params={
        "type": "object",
        "properties": {
            "figure_id": {**_S, "description": "Figure id such as 'fig_2_0'."},
            "label": {**_S, "description": "Printed label such as 'Figure 3'."},
            "page": {**_I, "description": "Return figures on this page."},
            "context_chars": {**_I, "description": "Characters of surrounding text (default 800)."},
        },
        "required": [],
    },
)
def get_figure(
    ctx: ToolContext, figure_id: str | None = None, label: str | None = None,
    page: int | None = None, context_chars: int = 800,
) -> dict:
    tool = "get_figure"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not paper.figures:
        return fail(tool, "not_found", "This paper has no figure placeholders.")

    cands = list(paper.figures)
    if figure_id:
        cands = [f for f in cands if f.id == figure_id]
    if label:
        want = label.strip().lower()
        cands = [f for f in cands if (f.label or "").lower() == want]
    if page is not None:
        cands = [f for f in cands if f.page == page]
    if not cands:
        return fail(
            tool, "not_found",
            "No figure matched. Available ids: " + ", ".join(f.id for f in paper.figures[:20]),
        )

    f = cands[0]
    w = max(0, context_chars)
    sec = paper.section_by_id(f.section_id) if f.section_id else None
    return ok(
        tool, id=f.id, page=f.page, page_label=(f.page + 1), index_on_page=f.index_on_page,
        caption=f.caption, label=f.label, section_id=f.section_id,
        section_title=(sec.title if sec else None), span=f.span.as_dict(),
        context_before=paper.md[max(0, f.span.start - w):f.span.start],
        context_after=paper.md[f.span.end:f.span.end + w],
        image_available=False,
        note="Image bytes are stripped by the OCR stage; only the placeholder position, "
             "caption and surrounding text are available. " + _PAGE_NOTE,
        matches=[x.id for x in cands],
        **paper.page_note(),
    )


# ── get_table ────────────────────────────────────────────────────────────────────
@toolrag(
    name="get_table",
    cluster="structure",
    tags=("table", "results", "numbers", "data"),
    description=(
        "Return a table's parsed cells, caption, page and owning section. Tables are stored "
        "as HTML by the OCR stage and are parsed into a grid here; ask for "
        "format='markdown' to get a readable pipe table."
    ),
    returns="{ok, id, index, page, label, caption, n_rows, n_cols, cells, rendered, id_basis}",
    params={
        "type": "object",
        "properties": {
            "table_id": {**_S, "description": "Table id such as 'table_3'."},
            "label": {**_S, "description": "Printed label such as 'Table 2'."},
            "index": {**_I, "description": "0-based table index in document order."},
            "section_id": {**_S, "description": "Restrict to tables in this section."},
            "format": {"type": "string", "enum": ["cells", "markdown", "html"],
                       "description": "'cells' (default) returns the parsed grid, "
                                      "'markdown' renders a readable pipe table, "
                                      "'html' returns the original block."},
        },
        "required": [],
    },
)
def get_table(
    ctx: ToolContext, table_id: str | None = None, label: str | None = None,
    index: int | None = None, section_id: str | None = None, format: str = "cells",
) -> dict:
    tool = "get_table"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not paper.tables:
        return fail(tool, "not_found", "This paper has no tables.")

    cands = list(paper.tables)
    if table_id:
        cands = [t for t in cands if t.id == table_id]
    if index is not None:
        cands = [t for t in cands if t.index == index]
    if label:
        want = label.strip().lower()
        cands = [t for t in cands if (t.label or "").lower() == want]
    if section_id:
        cands = [t for t in cands if t.section_id == section_id]
    if not cands:
        return fail(
            tool, "not_found",
            f"No table matched. This paper has {len(paper.tables)} tables (table_0..table_{len(paper.tables)-1}).",
        )

    t = cands[0]
    rendered = None
    if format == "markdown":
        rendered = _as_markdown(t.cells)
    elif format == "html":
        rendered = paper.md[t.span.start:t.span.end]
    return ok(
        tool, id=t.id, index=t.index, page=t.page,
        page_label=(t.page + 1 if t.page is not None else None),
        label=t.label, caption=t.caption, caption_position=t.caption_position,
        n_rows=t.n_rows, n_cols=t.n_cols,
        cells=[list(r) for r in t.cells], rendered=rendered,
        section_id=t.section_id, span=t.span.as_dict(),
        id_basis="document_order",
        note=(f"'{t.id}' is table #{t.index} in document order. Printed table numbers are "
              "only available when a caption was parsed (about 70% of tables). " + _PAGE_NOTE),
        matches=[x.id for x in cands],
    )


def _as_markdown(cells) -> str:
    if not cells:
        return ""
    width = max(len(r) for r in cells)
    def row(r):
        padded = list(r) + [""] * (width - len(r))
        return "| " + " | ".join(c.replace("\n", " ").replace("|", "\\|") for c in padded) + " |"
    out = [row(cells[0]), "|" + "---|" * width]
    out += [row(r) for r in cells[1:]]
    return "\n".join(out)


# ── get_equations ────────────────────────────────────────────────────────────────
@toolrag(
    name="get_equations",
    cluster="structure",
    tags=("equation", "math", "formal", "latex"),
    description=(
        "Return the paper's display equations as LaTeX, with page and section. NOTE: the "
        "OCR stage does not preserve printed equation numbers, so 'eq_12' means the 13th "
        "display equation in document order, never 'Equation 12' as printed."
    ),
    returns="{ok, n_total, equations:[{id,index,latex,page,section_id,span,printed_number:null}], printed_numbers_available:false}",
    params={
        "type": "object",
        "properties": {
            "section_id": {**_S, "description": "Restrict to one section."},
            "page": {**_I, "description": "Restrict to one page."},
            "equation_id": {**_S, "description": "Return a single equation by id."},
            "limit": {**_I, "description": "Maximum equations to return (default 50)."},
            "offset": {**_I, "description": "Offset for paging."},
        },
        "required": [],
    },
)
def get_equations(
    ctx: ToolContext, section_id: str | None = None, page: int | None = None,
    equation_id: str | None = None, limit: int = 50, offset: int = 0,
) -> dict:
    tool = "get_equations"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err

    eqs = list(paper.equations)
    if equation_id:
        eqs = [e for e in eqs if e.id == equation_id]
    if section_id:
        eqs = [e for e in eqs if e.section_id == section_id]
    if page is not None:
        eqs = [e for e in eqs if e.page == page]
    if not eqs:
        return fail(
            tool, "not_found",
            f"No display equations matched (paper has {len(paper.equations)}).",
            n_total=len(paper.equations),
        )

    offset = max(0, offset)
    window = eqs[offset:offset + max(1, limit)]
    return ok(
        tool, n_total=len(eqs),
        equations=[{
            "id": e.id, "index": e.index, "display": e.display, "latex": e.latex,
            "page": e.page, "page_label": (e.page + 1 if e.page is not None else None),
            "section_id": e.section_id, "span": e.span.as_dict(), "printed_number": None,
        } for e in window],
        truncated=offset + len(window) < len(eqs),
        printed_numbers_available=False,
        note="Equation numbering is not preserved by the OCR stage; ids are document order. "
             + _PAGE_NOTE,
        **paper.page_note(),
    )


# ── get_algorithm_block ──────────────────────────────────────────────────────────
@toolrag(
    name="get_algorithm_block",
    cluster="structure",
    tags=("algorithm", "pseudocode", "procedure", "method"),
    description=(
        "Return a pseudocode/algorithm block with its label, page and section. Block "
        "boundaries are HEURISTIC: the OCR stage often renders pseudocode as an HTML "
        "table, so treat the extent as approximate."
    ),
    returns="{ok, id, label, page, section_id, body, source, confidence:'heuristic'}",
    params={
        "type": "object",
        "properties": {
            "algorithm_id": {**_S, "description": "Algorithm id such as 'algo_0'."},
            "label": {**_S, "description": "Printed label such as 'Algorithm 1'."},
            "section_id": {**_S, "description": "Restrict to one section."},
        },
        "required": [],
    },
)
def get_algorithm_block(
    ctx: ToolContext, algorithm_id: str | None = None, label: str | None = None,
    section_id: str | None = None,
) -> dict:
    tool = "get_algorithm_block"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not paper.algorithms:
        return fail(tool, "not_found", "No algorithm blocks were detected in this paper.")

    cands = list(paper.algorithms)
    if algorithm_id:
        cands = [a for a in cands if a.id == algorithm_id]
    if label:
        want = label.strip().lower()
        cands = [a for a in cands if (a.label or "").lower() == want]
    if section_id:
        cands = [a for a in cands if a.section_id == section_id]
    if not cands:
        return fail(
            tool, "not_found",
            "No algorithm matched. Available: " + ", ".join(
                f"{a.id}({a.label})" for a in paper.algorithms[:10]
            ),
        )

    a = cands[0]
    return ok(
        tool, id=a.id, index=a.index, label=a.label, page=a.page,
        page_label=(a.page + 1 if a.page is not None else None),
        section_id=a.section_id, body=a.body, span=a.span.as_dict(),
        source=a.source, confidence=a.confidence,
        note="Algorithm block boundaries are heuristic; pseudocode is often rendered as an "
             "HTML table by the OCR stage. " + _PAGE_NOTE,
        matches=[x.id for x in cands],
    )


# ── get_appendix ─────────────────────────────────────────────────────────────────
@toolrag(
    name="get_appendix",
    cluster="structure",
    tags=("appendix", "supplementary", "sections"),
    description=(
        "List the paper's appendix sections, or return one appendix section's text. Note "
        "that an appendix is part of the paper itself and is NOT the same as separately "
        "submitted supplementary material, which this pipeline cannot see."
    ),
    returns="{ok, has_appendix, n_appendix_sections, sections:[...], text?, truncated?}",
    params={
        "type": "object",
        "properties": {
            "section_id": {**_S, "description": "Appendix section id; omit to list them all."},
            "max_chars": {**_I, "description": "Maximum characters (default 20000)."},
            "offset": {**_I, "description": "Offset for paging."},
        },
        "required": [],
    },
)
def get_appendix(
    ctx: ToolContext, section_id: str | None = None, max_chars: int = 20_000, offset: int = 0,
) -> dict:
    tool = "get_appendix"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    appendix = [s for s in paper.sections if s.is_appendix]
    if not appendix:
        return ok(tool, has_appendix=False, n_appendix_sections=0, sections=[],
                  detail_note="This paper has no appendix sections.")
    if section_id is None:
        return ok(
            tool, has_appendix=True, n_appendix_sections=len(appendix),
            sections=[{
                "id": s.id, "title": s.title, "page_start": s.page_start,
                "page_end": s.page_end, "char_count": s.char_count,
            } for s in appendix],
            **paper.page_note(),
        )
    if not any(s.id == section_id for s in appendix):
        return fail(
            tool, "not_found",
            f"{section_id!r} is not an appendix section. Appendix ids: "
            + ", ".join(s.id for s in appendix),
        )
    return get_section(ctx, section_id=section_id, max_chars=max_chars, offset=offset)


# ── get_paper_metadata ───────────────────────────────────────────────────────────
@toolrag(
    name="get_paper_metadata",
    cluster="structure",
    tags=("metadata", "title", "pages", "venue", "overview"),
    description=(
        "Return document-level facts derived FROM THE PAPER ITSELF: title, page count, "
        "section titles, and counts of figures/tables/equations. Venue, track and "
        "supplementary-material status are NOT derivable from the paper and come back null "
        "with a reason — do not guess them."
    ),
    returns="{ok, title, page_count, n_sections, section_titles, venue, venue_source, track:null, supplementary_present:null, ...}",
    params={"type": "object", "properties": {}, "required": []},
)
def get_paper_metadata(ctx: ToolContext) -> dict:
    tool = "get_paper_metadata"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    f = paper.facts
    return ok(
        tool,
        title=f.title, title_source=f.title_source,
        page_count=f.page_count, pdf_page_count=paper.pdf_page_count,
        char_count=f.char_count,
        n_sections=f.n_sections,
        section_titles=[s.title for s in paper.sections],
        n_figures=f.n_figures, n_tables=f.n_tables,
        n_display_equations=f.n_display_equations, n_algorithms=f.n_algorithms,
        has_abstract=f.has_abstract, has_references=f.has_references,
        has_appendix=f.has_appendix, appendix_section_ids=list(f.appendix_section_ids),
        front_matter_lines=list(f.front_matter_lines),
        front_matter_confidence="low",
        front_matter_note="Submissions are typically double-blind, so author lines are "
                          "usually anonymized; not parsed into structured authors.",
        # Measured: 0 of 145 corpus papers carry a venue banner on page 0 — the OCR strips
        # it. So this is whatever the pipeline was configured with, never an inference.
        venue=ctx.venue,
        venue_source=("config" if ctx.venue else None),
        track=None,
        track_available=False,
        track_reason="Track is not present in the OCR markdown or in pipeline metadata.",
        supplementary_present=None,
        supplementary_reason="Cannot be determined from the paper PDF/markdown alone; an "
                             "appendix section is not supplementary material.",
        warnings=list(paper.warnings),
        **paper.page_note(),
    )
