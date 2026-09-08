"""
Cluster 7 — scoring & aggregation.

``submit_score`` is real: it is the structured-output channel every Stage-9b dimension agent
finishes through, writing into ``ctx.scratch`` (the role ``scorer._make_dimension_recorder``'s
closure used to play).

The rest are declared but tagged ``orchestration`` and are deliberately never bound to an
agent. Handing ``score_dimension`` to a dimension-scoring agent invites it to call itself,
and letting a model run ``aggregate_scores``/``calibrate_score`` lets it adjust the number
after the fact rather than reason to it. Those belong to the pipeline, not the model.

The seven legacy ``submit_*`` output schemas are registered here too, as
``kind="output_schema"`` pointing at the very same dicts the stages already import — one
source of truth, two views.
"""
from __future__ import annotations

from review_pipeline.tools import schemas
from review_pipeline.tools.registry import get_registry
from review_pipeline.tools.spec import ToolContext, ToolDef, declare_stub, fail, ok, toolrag

_S = {"type": "string"}
_I = {"type": "integer"}
_ORCH = ("orchestration",)


@toolrag(
    name="submit_score",
    cluster="scoring",
    tags=("submit", "score", "final", "rationale"),
    stages=("score",),
    description=(
        "Record your FINAL rationale and integer score (1-10) for the single dimension you "
        "were asked to judge. Write the rationale FIRST and let the score follow from it. "
        "Call this exactly once, when you are done."
    ),
    returns="{ok, recorded:true}",
    params={
        "type": "object",
        "properties": {
            "rationale": {**_S, "description": "2-4 sentence evidence-grounded justification, written before choosing the score."},
            "score": {**_I, "minimum": 1, "maximum": 10,
                      "description": "Integer 1-10 that follows from the rationale above."},
        },
        "required": ["rationale", "score"],
    },
)
def submit_score(ctx: ToolContext, rationale: str, score: int) -> dict:
    ctx.scratch["rationale"] = str(rationale or "").strip()
    try:
        ctx.scratch["score"] = max(1, min(10, int(score)))
    except (TypeError, ValueError):
        ctx.scratch["score"] = None
        return fail("submit_score", "invalid_args",
                    f"score must be an integer 1-10, got {score!r}. Call submit_score again.")
    return ok("submit_score", recorded=True,
              detail_note="Score recorded. You may stop now.")


declare_stub(
    "get_rubric", cluster="scoring", tags=("rubric", "criteria", "guidance"),
    description="Return the scoring rubric for a dimension, optionally specialized to a venue.",
    returns="{dimension, venue, criteria, scale}",
    params={"type": "object", "properties": {
        "dimension": {**_S, "description": "Dimension key."},
        "venue": {**_S, "description": "Venue name."},
    }, "required": ["dimension"]},
)

declare_stub(
    "score_dimension", cluster="scoring", tags=(*_ORCH, "score"),
    description="Pipeline-internal: score one dimension end to end. Not exposed to scoring agents.",
    returns="{dimension, rationale, score}",
    params={"type": "object", "properties": {
        "dimension": {**_S, "description": "Dimension key."},
    }, "required": ["dimension"]},
)

declare_stub(
    "calibrate_score", cluster="scoring", tags=(*_ORCH, "calibration"),
    description="Pipeline-internal: calibrate a raw score against a venue's distribution.",
    returns="{raw, calibrated, basis}",
    params={"type": "object", "properties": {
        "score": {**_I, "description": "Raw score."},
        "dimension": {**_S, "description": "Dimension key."},
    }, "required": ["score"]},
)

declare_stub(
    "aggregate_scores", cluster="scoring", tags=(*_ORCH, "aggregate"),
    description="Pipeline-internal: combine per-dimension scores into an overall rating.",
    returns="{overall, per_dimension, method}",
    params={"type": "object", "properties": {
        "scores": {"type": "object", "description": "Mapping of dimension to score."},
    }, "required": ["scores"]},
)

declare_stub(
    "flag_interagent_disagreement", cluster="scoring", tags=(*_ORCH, "disagreement"),
    description="Pipeline-internal: flag dimensions where independent agents disagreed sharply.",
    returns="{flagged:[{dimension,spread,scores}]}",
    params={"type": "object", "properties": {
        "scores": {"type": "object", "description": "Per-agent scores by dimension."},
    }, "required": ["scores"]},
)

declare_stub(
    "compose_review_text", cluster="scoring", tags=(*_ORCH, "compose", "write"),
    description="Pipeline-internal: render verified evidence and scores into review prose.",
    returns="{summary, strengths, weaknesses, questions}",
    params={"type": "object", "properties": {
        "scores": {"type": "object", "description": "Per-dimension scores and rationales."},
        "evidence": {"type": "array", "items": {"type": "object"},
                     "description": "Verified evidence items."},
    }, "required": ["scores"]},
)


# ── legacy structured-output schemas, registered as one more view of the same dicts ──
_OUTPUT_SCHEMAS = [
    (schemas.QUERY_TOOL, "query", ("search", "arxiv", "queries")),
    (schemas.RELEVANCE_TOOL, "relevance", ("relevance", "ranking")),
    (schemas.PLAN_TOOL, "plan", ("planning", "summarization")),
    (schemas.REVIEW_TOOL, "review", ("review", "iclr", "final")),
    (schemas.SCORE_TOOL, "score", ("score", "dimensions")),
    (schemas.SECTION_IMPORTANCE_TOOL, "score", ("sections", "reading-strategy")),
]
# schemas.DIMENSION_SCORE_TOOL is intentionally NOT registered: its function is also named
# "submit_score", which would collide with the live callable above, and its only consumer
# (scorer_deepseek.py) no longer exists in the tree. It stays exported from schemas.py for
# backward compatibility.

for _schema, _stage, _tags in _OUTPUT_SCHEMAS:
    _fn = _schema["function"]
    get_registry().register(ToolDef(
        name=_fn["name"], description=_fn["description"], params=_fn["parameters"],
        cluster="scoring", kind="output_schema", impl=None, stages=(_stage,),
        tags=("output-schema", *_tags),
        returns="Structured output conforming to this schema.",
    ))
