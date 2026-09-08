"""Cluster 4 — external literature & novelty. All stubs; each needs a network client."""
from __future__ import annotations

from review_pipeline.tools.spec import declare_stub

_S = {"type": "string"}
_I = {"type": "integer"}
_NOVELTY = ("originality", "contextualization_relative_to_prior_work")

declare_stub(
    "search_arxiv", cluster="literature", network=True, cost="network",
    tags=("arxiv", "search", "literature", "prior-art"), dimensions=_NOVELTY,
    description="Search arXiv for papers matching a query and return titles, abstracts and ids.",
    returns="{results:[{arxiv_id,title,abstract,authors,published}]}",
    params={"type": "object", "properties": {
        "query": {**_S, "description": "Search phrase."},
        "max_results": {**_I, "description": "Number of results (default 10)."},
    }, "required": ["query"]},
)

declare_stub(
    "search_semantic_scholar", cluster="literature", network=True, cost="network",
    tags=("semantic-scholar", "search", "literature", "citations"), dimensions=_NOVELTY,
    description="Search Semantic Scholar for papers, with citation counts and venue metadata.",
    returns="{results:[{paper_id,title,abstract,year,venue,citation_count}]}",
    params={"type": "object", "properties": {
        "query": {**_S, "description": "Search phrase."},
        "max_results": {**_I, "description": "Number of results (default 10)."},
    }, "required": ["query"]},
)

declare_stub(
    "search_openreview", cluster="literature", network=True, cost="network",
    leaks_ground_truth=True, stages=("eval",),
    tags=("openreview", "reviews", "ground-truth", "evaluation-only"),
    description=(
        "EVALUATION ONLY. Search OpenReview for submissions and their review threads. This "
        "reads human peer reviews and decisions, which are the evaluation ground truth, so "
        "it is never available to a scoring agent."
    ),
    returns="{results:[{forum_id,title,decision,reviews}]}",
    params={"type": "object", "properties": {
        "query": {**_S, "description": "Title or forum id."},
        "venue": {**_S, "description": "Venue such as 'ICLR 2025'."},
    }, "required": ["query"]},
)

declare_stub(
    "find_similar_papers", cluster="literature", network=True, cost="network",
    tags=("similar", "related-work", "novelty"), dimensions=_NOVELTY,
    description="Find papers similar to this one, to assess how crowded the problem area is.",
    returns="{results:[{title,year,venue,similarity,why}]}",
    params={"type": "object", "properties": {
        "top_k": {**_I, "description": "Number of papers (default 10)."},
    }, "required": []},
)

declare_stub(
    "check_prior_art", cluster="literature", network=True, cost="network",
    tags=("novelty", "prior-art", "originality", "external"), dimensions=_NOVELTY,
    description=(
        "Test a specific novelty claim against the published literature and report the "
        "closest prior work, so 'first to do X' claims can be checked rather than assumed."
    ),
    returns="{claim, matches:[{title,venue,year,url,similarity,why}], verdict}",
    params={"type": "object", "properties": {
        "claim": {**_S, "description": "The novelty claim to test."},
        "top_k": {**_I, "description": "Number of candidates (default 5)."},
        "year_before": {**_I, "description": "Only consider work published before this year."},
    }, "required": ["claim"]},
)

declare_stub(
    "resolve_doi", cluster="literature", network=True, cost="network",
    tags=("doi", "reference", "resolve", "citation"),
    description="Resolve a DOI to its canonical bibliographic record.",
    returns="{doi, title, authors, year, venue, url, resolved}",
    params={"type": "object", "properties": {
        "doi": {**_S, "description": "The DOI to resolve."},
    }, "required": ["doi"]},
)

declare_stub(
    "verify_reference_exists", cluster="literature", network=True, cost="network",
    tags=("reference", "citation", "hallucination", "verify", "bibliography"),
    dimensions=("contextualization_relative_to_prior_work",),
    description=(
        "Check that a cited reference is a real publication. Detects hallucinated or "
        "garbled citations in the bibliography."
    ),
    returns="{reference, exists, matched:{title,authors,year,venue,url}, confidence}",
    params={"type": "object", "properties": {
        "reference": {**_S, "description": "The reference string as printed in the bibliography."},
    }, "required": ["reference"]},
)

declare_stub(
    "get_venue_acceptance_stats", cluster="literature", network=True, cost="network",
    tags=("venue", "statistics", "calibration", "acceptance"),
    description="Return historical acceptance rates and score distributions for a venue, for calibration.",
    returns="{venue, year, submissions, accepted, acceptance_rate, score_distribution}",
    params={"type": "object", "properties": {
        "venue": {**_S, "description": "Venue name, e.g. 'ICLR'."},
        "year": {**_I, "description": "Year."},
    }, "required": ["venue"]},
)
