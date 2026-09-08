"""Cluster 3 — in-paper retrieval. ``bm25_search_paper`` is implemented; the rest are stubs."""
from __future__ import annotations

from review_pipeline.paper_model.normalize import normalize_markdown
from review_pipeline.tools.retrieval import BM25, bm25_tokens
from review_pipeline.tools.spec import ToolContext, declare_stub, fail, ok, toolrag

_S = {"type": "string"}
_I = {"type": "integer"}

_WINDOW = 900          # chars per pseudo-document
_STRIDE = 600          # overlap so a passage is never split across every window


@toolrag(
    name="bm25_search_paper",
    cluster="inpaper",
    tags=("search", "find", "keyword", "retrieve", "passage", "bm25"),
    description=(
        "Keyword-search the paper and return the best-matching passages with their section "
        "and page. Use this to FIND a passage before quoting it; then verify the exact "
        "wording with verify_quote_exact."
    ),
    returns="{ok, n_results, results:[{rank,score,span,page,section_id,section_title,text}]}",
    params={
        "type": "object",
        "properties": {
            "query": {**_S, "description": "Keywords or a phrase to search for."},
            "top_k": {**_I, "description": "Number of passages to return (default 5)."},
            "section_id": {**_S, "description": "Restrict the search to one section."},
        },
        "required": ["query"],
    },
)
def bm25_search_paper(ctx: ToolContext, query: str, top_k: int = 5, section_id: str | None = None) -> dict:
    tool = "bm25_search_paper"
    paper = ctx.ensure_paper()
    if paper is None:
        return fail(tool, "unavailable", "No paper is loaded. Call parse_pdf first.")
    if not isinstance(query, str) or not query.strip():
        return fail(tool, "invalid_args", "Provide a non-empty 'query'.")

    lo, hi = 0, len(paper.norm)
    if section_id:
        sec = paper.section_by_id(section_id)
        if sec is None:
            return fail(tool, "not_found", f"No section {section_id!r}. Call list_sections.")
        lo = paper.omap.to_normalized(sec.span.start)
        hi = paper.omap.to_normalized(sec.span.end)

    windows = [(s, min(hi, s + _WINDOW)) for s in range(lo, max(lo + 1, hi), _STRIDE)]
    windows = [(a, b) for a, b in windows if b > a]
    if not windows:
        return fail(tool, "not_found", "Nothing to search in that range.")

    index = BM25([bm25_tokens(paper.norm[a:b]) for a, b in windows])
    scores = index.scores(bm25_tokens(normalize_markdown(query).text))
    ranked = sorted(zip(windows, scores), key=lambda p: -p[1])[:max(1, int(top_k or 5))]

    results = []
    for rank, ((a, b), score) in enumerate(ranked, 1):
        if score <= 0:
            continue
        x, y = paper.omap.to_original_span(a, b)
        sec = paper.section_at(x)
        page = paper.page_at(x)
        results.append({
            "rank": rank, "score": round(score, 4),
            "span": {"start": x, "end": y},
            "page": page, "page_label": (page + 1 if page is not None else None),
            "section_id": (sec.id if sec else None),
            "section_title": (sec.title if sec else None),
            "text": paper.md[x:y],
        })
    if not results:
        return ok(tool, n_results=0, results=[],
                  note="No passage matched those keywords. Try fewer or more common terms.")
    return ok(tool, n_results=len(results), results=results, **paper.page_note())


declare_stub(
    "semantic_search_paper", cluster="inpaper",
    tags=("search", "semantic", "embedding", "retrieve"),
    description="Find passages semantically related to a query, even without shared keywords.",
    returns="{results:[{span,page,section_id,text,similarity}]}",
    params={"type": "object", "properties": {
        "query": {**_S, "description": "Natural-language description of what to find."},
        "top_k": {**_I, "description": "Number of passages (default 5)."},
    }, "required": ["query"]},
)

declare_stub(
    "search_within_section", cluster="inpaper",
    tags=("search", "section", "scoped"),
    description="Search for a term inside one named section only.",
    returns="{results:[{span,offset_in_section,text}]}",
    params={"type": "object", "properties": {
        "section_id": {**_S, "description": "Section to search."},
        "query": {**_S, "description": "Term or phrase."},
    }, "required": ["section_id", "query"]},
)

declare_stub(
    "find_claim_evidence", cluster="inpaper",
    tags=("claim", "evidence", "support", "verify"),
    dimensions=("claims_well_supported", "soundness_of_experiments"),
    description="Given a claim, locate the passages, tables or figures in the paper that support or contradict it.",
    returns="{claim, supporting:[{span,section_id,text,stance}], verdict}",
    params={"type": "object", "properties": {
        "claim": {**_S, "description": "The claim to find evidence for."},
        "top_k": {**_I, "description": "Number of candidates (default 5)."},
    }, "required": ["claim"]},
)
