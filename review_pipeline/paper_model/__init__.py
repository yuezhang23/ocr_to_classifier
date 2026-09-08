"""Deterministic parsing layer over OCR-produced paper markdown."""
from review_pipeline.paper_model.document import (  # noqa: F401
    ParsedPaper,
    PaperFacts,
    build_parsed_paper,
)
from review_pipeline.paper_model.normalize import (  # noqa: F401
    NORM_VERSION,
    NormalizedText,
    OffsetMap,
    normalize_markdown,
    normalize_query,
)
from review_pipeline.paper_model.structure import Span  # noqa: F401

__all__ = [
    "ParsedPaper", "PaperFacts", "build_parsed_paper", "Span",
    "NormalizedText", "OffsetMap", "normalize_markdown", "normalize_query",
    "NORM_VERSION",
]
