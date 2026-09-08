"""
Cluster 6 — reviewer-citation benchmark. All stubs, and ALL ground-truth readers.

These tools read the human peer reviews and accept/reject labels in ``metadata_300.json``,
which are exactly what the pipeline's output is scored against. A dimension agent that
reaches one of them is grading with the answer key, so every tool here is declared
``leaks_ground_truth=True`` and ``stages=("eval",)``.

That flag is not a convention. ``ToolDef.__post_init__`` refuses to construct a
``benchmark`` tool without it; ``registry.select`` drops flagged tools before ranking; the
MCP adapter raises ``LeakageError`` rather than binding one to a non-evaluation context;
and ``scorer._gate_tool`` denies them at call time. Only ``ToolContext.for_evaluation``
unlocks them, and the scoring path cannot construct one.
"""
from __future__ import annotations

from review_pipeline.tools.spec import declare_stub

_S = {"type": "string"}
_I = {"type": "integer"}
_EVAL = ("eval",)
_TAGS = ("ground-truth", "evaluation-only", "benchmark")

declare_stub(
    "get_human_reviews", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "reviews"),
    description="EVALUATION ONLY. Return the human peer reviews recorded for a paper.",
    returns="{paper_id, reviews:[{review_id,summary,strengths,weaknesses,rating,confidence}]}",
    params={"type": "object", "properties": {
        "paper_id": {**_S, "description": "Paper identifier."},
    }, "required": ["paper_id"]},
)

declare_stub(
    "extract_review_quotes", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "quotes", "spans"),
    description="EVALUATION ONLY. Extract the passages a human review quotes or refers to.",
    returns="{review_id, quotes:[{text,kind,offset_in_review}]}",
    params={"type": "object", "properties": {
        "review_id": {**_S, "description": "Review identifier."},
        "paper_id": {**_S, "description": "Paper identifier."},
    }, "required": ["paper_id"]},
)

declare_stub(
    "align_review_span_to_paper", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "align", "spans"),
    description="EVALUATION ONLY. Align a span quoted in a human review to its location in the paper.",
    returns="{aligned, span, section_id, score}",
    params={"type": "object", "properties": {
        "quote": {**_S, "description": "Text quoted in the review."},
        "paper_id": {**_S, "description": "Paper identifier."},
    }, "required": ["quote", "paper_id"]},
)

declare_stub(
    "compute_span_recall", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "metric", "recall"),
    description="EVALUATION ONLY. Fraction of human-cited paper spans that a generated review also cites.",
    returns="{recall, n_reference_spans, n_matched}",
    params={"type": "object", "properties": {
        "predicted_spans": {"type": "array", "items": {"type": "object"},
                            "description": "Spans cited by the generated review."},
        "reference_spans": {"type": "array", "items": {"type": "object"},
                            "description": "Spans cited by the human reviews."},
    }, "required": ["predicted_spans", "reference_spans"]},
)

declare_stub(
    "compute_span_iou", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "metric", "iou", "overlap"),
    description="EVALUATION ONLY. Intersection-over-union between predicted and reference span sets.",
    returns="{iou, per_span:[{iou,predicted,reference}]}",
    params={"type": "object", "properties": {
        "predicted_spans": {"type": "array", "items": {"type": "object"},
                            "description": "Spans cited by the generated review."},
        "reference_spans": {"type": "array", "items": {"type": "object"},
                            "description": "Spans cited by the human reviews."},
    }, "required": ["predicted_spans", "reference_spans"]},
)

declare_stub(
    "get_decision_label", cluster="benchmark", leaks_ground_truth=True, stages=_EVAL,
    tags=(*_TAGS, "decision", "label", "accept-reject"),
    description="EVALUATION ONLY. Return the recorded accept/reject decision and average rating.",
    returns="{paper_id, decision, average_rating}",
    params={"type": "object", "properties": {
        "paper_id": {**_S, "description": "Paper identifier."},
    }, "required": ["paper_id"]},
)
