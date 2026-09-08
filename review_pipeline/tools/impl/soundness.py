"""Cluster 5 — soundness & reproducibility. All stubs."""
from __future__ import annotations

from review_pipeline.tools.spec import declare_stub

_S = {"type": "string"}
_B = {"type": "boolean"}
_SOUND = ("soundness_of_experiments", "claims_well_supported")

declare_stub(
    "extract_experimental_setup", cluster="soundness",
    tags=("experiments", "setup", "reproducibility", "hyperparameters"), dimensions=_SOUND,
    description="Extract the experimental setup: datasets, models, hyperparameters, training regime and evaluation protocol.",
    returns="{datasets, models, hyperparameters, protocol, missing:[...]}",
    params={"type": "object", "properties": {
        "section_id": {**_S, "description": "Restrict to one section."},
    }, "required": []},
)

declare_stub(
    "check_baseline_coverage", cluster="soundness",
    tags=("baselines", "comparison", "experiments", "fairness"), dimensions=_SOUND,
    description="List the baselines the paper compares against and flag obvious omissions or weak/untuned comparisons.",
    returns="{baselines:[{name,where,tuned}], missing_suggestions:[...], verdict}",
    params={"type": "object", "properties": {}, "required": []},
)

declare_stub(
    "check_statistical_claims", cluster="soundness",
    tags=("statistics", "significance", "error-bars", "p-value", "seeds"), dimensions=_SOUND,
    description=(
        "Audit statistical reporting: p-values, confidence intervals, error bars, number of "
        "seeds and sample sizes, and flag claims of improvement made without them."
    ),
    returns="{claims:[{text,span,has_error_bars,has_p_value,n,issue}], verdict}",
    params={"type": "object", "properties": {
        "section_id": {**_S, "description": "Restrict to one section."},
    }, "required": []},
)

declare_stub(
    "extract_dataset_mentions", cluster="soundness",
    tags=("datasets", "benchmarks", "data"), dimensions=_SOUND,
    description="List every dataset and benchmark the paper uses, with where each is mentioned.",
    returns="{datasets:[{name,span,section_id,role}]}",
    params={"type": "object", "properties": {}, "required": []},
)

declare_stub(
    "check_artifact_availability", cluster="soundness",
    tags=("code", "data", "artifact", "reproducibility", "open-science"),
    dimensions=("value_to_research_community", "soundness_of_experiments"),
    description="Find code/data/model release links and judge whether the work is practically reproducible.",
    returns="{code_links, data_links, has_code, has_data, verdict}",
    params={"type": "object", "properties": {}, "required": []},
)

declare_stub(
    "check_compute_disclosure", cluster="soundness",
    tags=("compute", "hardware", "cost", "reproducibility"), dimensions=_SOUND,
    description="Check whether the paper discloses hardware, training time and compute cost.",
    returns="{disclosed, hardware, training_time, estimated_cost, spans:[...]}",
    params={"type": "object", "properties": {}, "required": []},
)

declare_stub(
    "check_ethics_statement", cluster="soundness",
    tags=("ethics", "broader-impact", "risk", "societal"),
    dimensions=("value_to_research_community",),
    description="Locate and assess the ethics / broader-impact statement, including dual-use and bias discussion.",
    returns="{present, section_id, text, covers:{dual_use,bias,privacy,consent}, verdict}",
    params={"type": "object", "properties": {}, "required": []},
)
