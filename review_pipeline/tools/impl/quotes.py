"""
Cluster 2 — quote verification (7 tools).

The problem these exist to solve: a reviewing agent that "quotes" the paper is frequently
quoting something that is not in it — either invented outright, or stitched together from
passages hundreds of lines apart. Both read fluently and neither survives a check.

Matching happens on normalized text (see ``paper_model.normalize``), but every span and
every excerpt returned to the caller is sliced from the ORIGINAL markdown, so the agent
always sees exactly what the paper says.

Two independent signals are needed, because either alone is fooled:

* **similarity** catches invention (a fabricated quote scores ~0)
* **contiguity** catches stitching — measured on a real paper, a quote assembled from two
  places 1245 characters apart still scored 0.62, which is not decisively low. It is the
  gap, not the score, that convicts it.
"""
from __future__ import annotations

import re

from review_pipeline.paper_model.matching import fuzzy_locate, segment_fragments
from review_pipeline.paper_model.normalize import normalize_markdown
from review_pipeline.tools.spec import ToolContext, fail, ok, toolrag

_S = {"type": "string"}
_I = {"type": "integer"}
_N = {"type": "number"}

# Similarity bands. Tuned against measured cases: a verbatim slice scores 1.00, a lightly
# retyped quote 0.996, a two-piece stitch 0.62, an invention 0.00.
SCORE_HIGH = 0.93
SCORE_FLOOR = 0.80

# A faithful quote still fragments when the author dropped an inline citation or a footnote
# marker, so a small undeclared gap is normal. Anything larger is stitching.
GAP_NEAR = 40
GAP_STITCH = 200

_ELLIPSIS_RE = re.compile(r"\.\.\.|…|\[\s*\.\.\.\s*\]")


def _need_paper(ctx: ToolContext, tool: str):
    paper = ctx.ensure_paper()
    if paper is None:
        return None, fail(
            tool, "unavailable",
            "No paper is loaded. Call parse_pdf with a markdown_path or pdf_path first.",
        )
    return paper, None


def _confidence(score: float) -> str:
    if score >= 1.0:
        return "exact"
    if score >= SCORE_HIGH:
        return "high"
    if score >= SCORE_FLOOR:
        return "medium"
    return "low"


def _locate(paper, quote: str):
    """Normalize a quote and find its best location. Returns (q_norm, MatchResult)."""
    q_norm = normalize_markdown(quote).text.strip()
    if not q_norm:
        return q_norm, None
    return q_norm, fuzzy_locate(q_norm, paper.norm, paper.shingles, threshold=SCORE_FLOOR)


def _where(paper, norm_start: int, norm_end: int) -> dict:
    """Map a normalized span back to original offsets plus section/page context."""
    a, b = paper.omap.to_original_span(norm_start, norm_end)
    sec = paper.section_at(a)
    p_start, p_end = paper.page_at(a), paper.page_at(max(a, b - 1))
    return {
        "span": {"start": a, "end": b},
        "matched_text": paper.md[a:b],
        "section_id": (sec.id if sec else None),
        "section_title": (sec.title if sec else None),
        "section_canonical": (sec.canonical if sec else None),
        "char_offset_in_section": (a - sec.span.start if sec else None),
        "page": p_start,
        "page_label": (p_start + 1 if p_start is not None else None),
        "page_end": p_end,
        "spans_pages": (p_start is not None and p_end is not None and p_end != p_start),
    }


# ── normalize_text ───────────────────────────────────────────────────────────────
@toolrag(
    name="normalize_text",
    cluster="quotes",
    tags=("normalize", "whitespace", "hyphen", "ocr", "diagnose"),
    description=(
        "Apply the same normalization the paper index uses, and report which rules fired. "
        "Use this to understand why a literal string search failed: OCR inserts spaces "
        "after hyphens ('open- source') and wraps inline math in LaTeX delimiters, so "
        "text that looks identical often is not."
    ),
    returns="{ok, normalized, original_length, normalized_length, transformations:[{rule,count}]}",
    params={
        "type": "object",
        "properties": {
            "text": {**_S, "description": "Text to normalize."},
            "lowercase": {"type": "boolean", "description": "Lowercase the result (default true)."},
        },
        "required": ["text"],
    },
)
def normalize_text(ctx: ToolContext, text: str, lowercase: bool = True) -> dict:
    if not isinstance(text, str) or not text:
        return fail("normalize_text", "invalid_args", "Provide a non-empty 'text'.")
    nt = normalize_markdown(text, lower=lowercase)
    return ok(
        "normalize_text", normalized=nt.text,
        original_length=len(text), normalized_length=len(nt.text),
        transformations=[
            {"rule": k, "count": v}
            for k, v in sorted(nt.transformations.items(), key=lambda kv: -kv[1])
        ],
    )


# ── verify_quote_exact ───────────────────────────────────────────────────────────
@toolrag(
    name="verify_quote_exact",
    cluster="quotes",
    tags=("verify", "quote", "evidence", "citation", "hallucination"),
    description=(
        "Check whether a quote actually appears in the paper. Reports whether it matched "
        "byte-for-byte or only after OCR normalization — both count as verified. Call this "
        "before citing any passage; if it does not verify, do not use the quote."
    ),
    returns="{ok, verified, level:'exact_original'|'exact_normalized'|'none', occurrences, matches:[{span,page,section_id,snippet}]}",
    params={
        "type": "object",
        "properties": {
            "quote": {**_S, "description": "The exact passage you intend to cite."},
            "section_id": {**_S, "description": "Optional: require the match to be in this section."},
        },
        "required": ["quote"],
    },
)
def verify_quote_exact(ctx: ToolContext, quote: str, section_id: str | None = None) -> dict:
    tool = "verify_quote_exact"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not isinstance(quote, str) or not quote.strip():
        return fail(tool, "invalid_args", "Provide a non-empty 'quote'.")

    if quote in paper.md:
        level = "exact_original"
    else:
        level = None

    q_norm = normalize_markdown(quote).text.strip()
    if not q_norm:
        return fail(tool, "invalid_args", "The quote normalized to empty text.")

    starts: list[int] = []
    at = paper.norm.find(q_norm)
    while at != -1 and len(starts) < 25:
        starts.append(at)
        at = paper.norm.find(q_norm, at + 1)

    if not starts:
        return ok(
            tool, verified=False, level="none", occurrences=0, matches=[],
            normalized_quote=q_norm,
            note="Not found even after normalization. Try fuzzy_match_span to see how "
                 "close the nearest passage is, and check_span_contiguity to test whether "
                 "the quote was assembled from separate places.",
        )

    level = level or "exact_normalized"
    matches = []
    for s in starts:
        w = _where(paper, s, s + len(q_norm))
        if section_id and w["section_id"] != section_id:
            continue
        matches.append({
            "span": w["span"], "page": w["page"], "page_label": w["page_label"],
            "section_id": w["section_id"], "section_title": w["section_title"],
            "snippet": w["matched_text"][:400],
        })

    if section_id and not matches:
        return ok(
            tool, verified=False, level="none", occurrences=0, matches=[],
            normalized_quote=q_norm,
            note=f"The quote exists in the paper but not in section {section_id!r}.",
        )

    return ok(
        tool, verified=True, level=level, occurrences=len(matches), matches=matches,
        normalized_quote=q_norm,
        note=("Matched byte-for-byte." if level == "exact_original" else
              "Matched only after OCR normalization (hyphen spacing, LaTeX delimiters, "
              "whitespace). This still counts as verified.")
             + (f" Appears {len(matches)} times — cite the right one." if len(matches) > 1 else ""),
        **paper.page_note(),
    )


# ── locate_span ──────────────────────────────────────────────────────────────────
@toolrag(
    name="locate_span",
    cluster="quotes",
    tags=("locate", "span", "offset", "page", "section", "cite"),
    description=(
        "Find where a quote lives in the paper: section, page and character offsets. Falls "
        "back to approximate matching when the quote is not verbatim. Use this to attribute "
        "evidence to a specific place."
    ),
    returns="{ok, found, method, score, confidence, span, page, section_id, section_title, matched_text}",
    params={
        "type": "object",
        "properties": {
            "quote": {**_S, "description": "The passage to locate."},
            "prefer_section_id": {**_S, "description": "Prefer a match inside this section."},
        },
        "required": ["quote"],
    },
)
def locate_span(ctx: ToolContext, quote: str, prefer_section_id: str | None = None) -> dict:
    tool = "locate_span"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not isinstance(quote, str) or not quote.strip():
        return fail(tool, "invalid_args", "Provide a non-empty 'quote'.")

    q_norm, res = _locate(paper, quote)
    if res is None:
        return fail(tool, "invalid_args", "The quote normalized to empty text.")
    if not res.found:
        return ok(
            tool, found=False, method="none", score=round(res.score, 4),
            confidence="low", reason=res.reason,
            note="Could not locate this quote. It may be paraphrased rather than quoted, "
                 "or not from this paper at all.",
        )

    w = _where(paper, res.norm_start, res.norm_end)
    other = 0
    if res.method == "exact_normalized":
        at = paper.norm.find(q_norm)
        while at != -1:
            other += 1
            at = paper.norm.find(q_norm, at + 1)
        other = max(0, other - 1)

    return ok(
        tool, found=True, method=res.method, score=round(res.score, 4),
        confidence=_confidence(res.score),
        normalized_span={"start": res.norm_start, "end": res.norm_end},
        other_occurrences=other,
        preferred_section_match=(
            None if not prefer_section_id else w["section_id"] == prefer_section_id
        ),
        **w, **paper.page_note(),
    )


# ── fuzzy_match_span ─────────────────────────────────────────────────────────────
@toolrag(
    name="fuzzy_match_span",
    cluster="quotes",
    tags=("fuzzy", "approximate", "similarity", "quote", "verify"),
    description=(
        "Find the closest passage in the paper to a quote and score the similarity 0-1. "
        "Scores near 1.0 mean the quote is genuine but lightly retyped. A score of 0 with "
        "reason 'no_seed_match' means nothing resembling it exists — this tool verifies "
        "QUOTES, not paraphrases, and will not offer a near-miss as a substitute."
    ),
    returns="{ok, found, best:{score,confidence,span,page,section_id,matched_text}, threshold, method}",
    params={
        "type": "object",
        "properties": {
            "quote": {**_S, "description": "The passage to match."},
            "threshold": {**_N, "description": "Minimum similarity to count as found (default 0.80)."},
        },
        "required": ["quote"],
    },
)
def fuzzy_match_span(ctx: ToolContext, quote: str, threshold: float = SCORE_FLOOR) -> dict:
    tool = "fuzzy_match_span"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not isinstance(quote, str) or not quote.strip():
        return fail(tool, "invalid_args", "Provide a non-empty 'quote'.")

    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = SCORE_FLOOR

    q_norm = normalize_markdown(quote).text.strip()
    res = fuzzy_locate(q_norm, paper.norm, paper.shingles, threshold=threshold)
    if not res.found:
        return ok(
            tool, found=False, best=None, threshold=threshold,
            method="shingle_seed+difflib", score=round(res.score, 4), reason=res.reason,
            note="No passage met the threshold. A paraphrase will not match here by design.",
        )
    w = _where(paper, res.norm_start, res.norm_end)
    return ok(
        tool, found=True, threshold=threshold, method="shingle_seed+difflib",
        best={
            "score": round(res.score, 4), "confidence": _confidence(res.score),
            "normalized_span": {"start": res.norm_start, "end": res.norm_end}, **w,
        },
        **paper.page_note(),
    )


# ── check_span_contiguity ────────────────────────────────────────────────────────
@toolrag(
    name="check_span_contiguity",
    cluster="quotes",
    tags=("contiguity", "stitched", "fabrication", "evidence", "verify"),
    description=(
        "Test whether a quote is one continuous passage of the paper or was assembled from "
        "pieces found in different places. This catches the common failure where separate "
        "sentences are joined into a single fake 'quote' — such a quote can still score "
        "moderately well on similarity, so check contiguity too."
    ),
    returns="{ok, verdict, n_fragments, coverage, max_gap_chars, out_of_order, crosses_sections, fragments:[...]}",
    params={
        "type": "object",
        "properties": {
            "quote": {**_S, "description": "The passage to test."},
            "max_gap_chars": {**_I, "description": "Largest undeclared gap still treated as contiguous (default 40)."},
        },
        "required": ["quote"],
    },
)
def check_span_contiguity(ctx: ToolContext, quote: str, max_gap_chars: int = GAP_NEAR) -> dict:
    tool = "check_span_contiguity"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not isinstance(quote, str) or not quote.strip():
        return fail(tool, "invalid_args", "Provide a non-empty 'quote'.")

    try:
        max_gap_chars = max(0, int(max_gap_chars))
    except (TypeError, ValueError):
        max_gap_chars = GAP_NEAR

    declared = bool(_ELLIPSIS_RE.search(quote))
    q_norm = normalize_markdown(quote).text.strip()
    frags, unmatched = segment_fragments(q_norm, paper.norm)
    total = max(1, len(q_norm))
    coverage = sum(f.quote_end - f.quote_start for f in frags) / total
    unmatched_ratio = unmatched / total

    if not frags:
        return ok(
            tool, verdict="unsupported", n_fragments=0, coverage=0.0,
            unmatched_chars=unmatched, unmatched_ratio=round(unmatched_ratio, 4),
            max_gap_chars=None, out_of_order=False, crosses_sections=False,
            crosses_pages=False, declared_ellipsis=declared, fragments=[],
            detail="No part of this quote was found in the paper.",
        )

    rows = []
    for f in frags:
        w = _where(paper, f.norm_start, f.norm_end)
        rows.append({
            "quote_start": f.quote_start, "quote_end": f.quote_end,
            "span": w["span"], "page": w["page"], "section_id": w["section_id"],
            "section_title": w["section_title"], "text": w["matched_text"][:300],
            "_end": w["span"]["end"], "_start": w["span"]["start"],
        })

    gaps, out_of_order = [], False
    for i in range(len(rows) - 1):
        gap = rows[i + 1]["_start"] - rows[i]["_end"]
        if gap < 0:
            out_of_order = True
        gaps.append(gap)
        rows[i]["gap_to_next"] = gap
        rows[i]["gap_declared"] = declared
    if rows:
        rows[-1]["gap_to_next"] = None
        rows[-1]["gap_declared"] = False
    for r in rows:
        r.pop("_end", None)
        r.pop("_start", None)

    # A declared ellipsis is legitimate scholarly elision, so its gaps do not convict.
    effective = [g for g in gaps if g >= 0] if not declared else []
    max_gap = max(effective) if effective else (max([g for g in gaps if g >= 0], default=0) if not declared else 0)

    if out_of_order:
        verdict = "out_of_order"
        detail = "Parts of this quote appear in the paper in a different order than quoted."
    elif unmatched_ratio > 0.25:
        verdict = "unsupported"
        detail = f"{unmatched_ratio:.0%} of the quote was not found in the paper."
    elif len(frags) == 1 and unmatched == 0:
        verdict = "contiguous"
        detail = "The quote is one continuous passage of the paper."
    elif declared and all(g >= 0 for g in gaps):
        verdict = "elided"
        detail = "The quote uses an explicit ellipsis; the gaps are declared."
    elif max_gap > GAP_STITCH or (len(frags) >= 3 and max_gap > max_gap_chars):
        verdict = "stitched"
        detail = (f"The quote was assembled from {len(frags)} separate passages, up to "
                  f"{max_gap} characters apart. Do not cite it as a single quotation.")
    elif max_gap <= max_gap_chars and unmatched_ratio <= 0.10:
        verdict = "near_contiguous"
        detail = "Effectively continuous; small gaps are consistent with a dropped citation."
    else:
        verdict = "stitched"
        detail = f"Fragments are up to {max_gap} characters apart."

    return ok(
        tool, verdict=verdict, n_fragments=len(frags), coverage=round(coverage, 4),
        unmatched_chars=unmatched, unmatched_ratio=round(unmatched_ratio, 4),
        max_gap_chars=max_gap, out_of_order=out_of_order,
        crosses_sections=len({r["section_id"] for r in rows}) > 1,
        crosses_pages=len({r["page"] for r in rows}) > 1,
        declared_ellipsis=declared, fragments=rows, detail=detail,
    )


# ── get_surrounding_context ──────────────────────────────────────────────────────
@toolrag(
    name="get_surrounding_context",
    cluster="quotes",
    tags=("context", "surrounding", "read", "quote"),
    description=(
        "Return the text immediately before and after a located passage, so a quote can be "
        "read in context and not misinterpreted. Accepts either a span from locate_span or "
        "the quote itself."
    ),
    returns="{ok, span, page, section_id, before, match, after}",
    params={
        "type": "object",
        "properties": {
            "quote": {**_S, "description": "The passage (located internally)."},
            "start": {**_I, "description": "Original start offset, from locate_span."},
            "end": {**_I, "description": "Original end offset, from locate_span."},
            "before_chars": {**_I, "description": "Characters before (default 600)."},
            "after_chars": {**_I, "description": "Characters after (default 600)."},
            "snap_to": {"type": "string", "enum": ["none", "sentence", "paragraph"],
                        "description": "Expand outward to a readable boundary."},
        },
        "required": [],
    },
)
def get_surrounding_context(
    ctx: ToolContext, quote: str | None = None, start: int | None = None,
    end: int | None = None, before_chars: int = 600, after_chars: int = 600,
    snap_to: str = "sentence",
) -> dict:
    tool = "get_surrounding_context"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err

    if start is None or end is None:
        if not quote:
            return fail(tool, "invalid_args", "Provide either 'quote' or both 'start' and 'end'.")
        _, res = _locate(paper, quote)
        if res is None or not res.found:
            return fail(tool, "not_found", "Could not locate that quote; call locate_span first.")
        w = _where(paper, res.norm_start, res.norm_end)
        start, end = w["span"]["start"], w["span"]["end"]

    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError):
        return fail(tool, "invalid_args", "'start' and 'end' must be integers.")
    start = max(0, min(start, len(paper.md)))
    end = max(start, min(end, len(paper.md)))

    sec = paper.section_at(start)
    lo_bound = sec.span.start if sec else 0
    hi_bound = sec.span.end if sec else len(paper.md)

    lo = max(lo_bound, start - max(0, before_chars))
    hi = min(hi_bound, end + max(0, after_chars))
    if snap_to == "paragraph":
        nl = paper.md.rfind("\n\n", lo_bound, lo)
        lo = nl + 2 if nl != -1 else lo
        nl = paper.md.find("\n\n", hi, hi_bound)
        hi = nl if nl != -1 else hi
    elif snap_to == "sentence":
        dot = max(paper.md.rfind(". ", lo_bound, lo), paper.md.rfind("\n", lo_bound, lo))
        lo = dot + 1 if dot != -1 else lo
        dot = paper.md.find(". ", hi, hi_bound)
        hi = dot + 1 if dot != -1 else hi

    page = paper.page_at(start)
    return ok(
        tool, span={"start": start, "end": end},
        page=page, page_label=(page + 1 if page is not None else None),
        section_id=(sec.id if sec else None), section_title=(sec.title if sec else None),
        before=paper.md[lo:start], match=paper.md[start:end], after=paper.md[end:hi],
        truncated_at_section_boundary=(lo == lo_bound or hi == hi_bound),
        **paper.page_note(),
    )


# ── reject_unverified_evidence ───────────────────────────────────────────────────
@toolrag(
    name="reject_unverified_evidence",
    cluster="quotes",
    tags=("verify", "evidence", "gate", "batch", "hallucination", "reject"),
    description=(
        "Check a batch of claim/quote pairs against the paper in one call and partition them "
        "into accepted, flagged and rejected. Run this over all your intended evidence "
        "BEFORE writing a review, and drop everything it rejects. A quote is rejected if it "
        "cannot be found OR if it was stitched together from separate passages, however "
        "plausible it reads."
    ),
    returns="{ok, n_total, n_accepted, n_flagged, n_rejected, accepted:[...], flagged:[...], rejected:[...]}",
    params={
        "type": "object",
        "properties": {
            "evidence": {
                "type": "array",
                "description": "Claim/quote pairs to verify.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {**_S, "description": "Your identifier for this item."},
                        "claim": {**_S, "description": "The claim the quote is meant to support."},
                        "quote": {**_S, "description": "The passage quoted from the paper."},
                        "cited_section": {**_S, "description": "Section you believe it came from."},
                    },
                    "required": ["quote"],
                },
            },
            "policy": {"type": "string", "enum": ["strict", "lenient"],
                       "description": "'strict' (default) rejects stitched quotes outright; "
                                      "'lenient' downgrades them to flagged."},
        },
        "required": ["evidence"],
    },
)
def reject_unverified_evidence(ctx: ToolContext, evidence: list, policy: str = "strict") -> dict:
    tool = "reject_unverified_evidence"
    paper, err = _need_paper(ctx, tool)
    if err:
        return err
    if not isinstance(evidence, list) or not evidence:
        return fail(tool, "invalid_args", "Provide a non-empty 'evidence' list.")

    accepted, flagged, rejected = [], [], []
    for i, item in enumerate(evidence):
        if not isinstance(item, dict):
            rejected.append({"id": str(i), "reason": "malformed_item", "verdict": "unsupported"})
            continue
        quote = (item.get("quote") or "").strip()
        rec = {
            "id": item.get("id") or str(i),
            "claim": item.get("claim"),
            "quote": quote,
        }
        if not quote:
            rejected.append({**rec, "reason": "empty_quote", "verdict": "unsupported", "score": 0.0})
            continue

        _, res = _locate(paper, quote)
        score = res.score if res else 0.0
        cont = check_span_contiguity(ctx, quote=quote)
        verdict = cont.get("verdict", "unsupported")
        rec.update({
            "score": round(score, 4), "verdict": verdict,
            "n_fragments": cont.get("n_fragments"),
            "max_gap_chars": cont.get("max_gap_chars"),
        })

        bad_contiguity = verdict in ("stitched", "out_of_order", "unsupported")
        if bad_contiguity and not (policy == "lenient" and verdict == "stitched"):
            rejected.append({**rec, "reason": cont.get("detail") or verdict})
            continue

        if res and res.found:
            w = _where(paper, res.norm_start, res.norm_end)
            rec.update({
                "span": w["span"], "page": w["page"],
                "section_id": w["section_id"], "section_title": w["section_title"],
                "method": res.method,
            })
            cited = item.get("cited_section")
            if cited and not _section_matches(paper, cited, w["section_id"]):
                flagged.append({**rec, "reason": f"quote is in {w['section_title']!r}, not {cited!r}"})
            elif bad_contiguity:
                flagged.append({**rec, "reason": f"contiguity={verdict} (lenient policy)"})
            elif score >= SCORE_HIGH:
                accepted.append(rec)
            else:
                flagged.append({**rec, "reason": f"similarity {score:.2f} is below {SCORE_HIGH}"})
        else:
            rejected.append({
                **rec, "reason": f"not found in the paper (best similarity {score:.2f})",
            })

    return ok(
        tool, n_total=len(evidence), n_accepted=len(accepted),
        n_flagged=len(flagged), n_rejected=len(rejected),
        accepted=accepted, flagged=flagged, rejected=rejected,
        policy=policy,
        thresholds={"accept_score": SCORE_HIGH, "floor_score": SCORE_FLOOR,
                    "gap_near": GAP_NEAR, "gap_stitch": GAP_STITCH},
        detail=(f"{len(rejected)} of {len(evidence)} evidence items could not be verified "
                f"against the paper." if rejected else
                f"All {len(evidence)} evidence items verified."),
    )


def _section_matches(paper, cited: str, section_id: str | None) -> bool:
    if not section_id:
        return False
    sec = paper.section_by_id(section_id)
    if sec is None:
        return False
    from review_pipeline.section_prep import _normalize_section
    want = _normalize_section(cited)
    return want in sec.canonical or sec.canonical in want or cited.lower() in sec.title.lower()
