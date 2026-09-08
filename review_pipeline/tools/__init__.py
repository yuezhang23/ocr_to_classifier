"""
Tool layer for the review pipeline.

Two kinds of "tool" live here, and the distinction matters:

* **Output schemas** (``schemas.py``) — the original OpenAI-style function schemas whose
  only job is to force a model to emit structured JSON (``submit_search_queries``,
  ``submit_review``, ``submit_dimension_scores``, …). They are not executable.
* **Callable tools** (``impl/``) — real Python functions an agent can invoke to read the
  paper, verify a quote, search literature, and so on. These are registered in a
  :class:`~review_pipeline.tools.registry.ToolRegistry` and surfaced to models through
  either adapter (in-process MCP for the Claude Agent SDK, or OpenAI function calling).

Everything the pre-registry code imported from ``review_pipeline.tools`` is re-exported
below, so ``from review_pipeline.tools import DIMENSIONS, SCORE_TOOL`` keeps working.

NOTE: this module must NOT import ``impl`` at module scope. The tool implementations
import pipeline modules (``paper_prep``, ``clients``, …) which in turn import this
package, so eager loading would create an import cycle. ``registry.get_registry()``
imports them lazily on first access instead.
"""
from __future__ import annotations

# ── Backward-compatible surface (pre-registry callers depend on every name here) ──
from review_pipeline.tools.schemas import (  # noqa: F401
    DIMENSIONS,
    SCORE_SCALE_GUIDE,
    SELECTION_DIMENSION_COLUMNS,
    QUERY_TOOL,
    RELEVANCE_TOOL,
    PLAN_TOOL,
    REVIEW_TOOL,
    SCORE_TOOL,
    DIMENSION_SCORE_TOOL,
    SECTION_IMPORTANCE_TOOL,
    SECTION_IMPORTANCE_RULE,
    ALL_TOOLS,
)
# Underscore names are not carried by ``import *``, and scorer.py reads
# ``_tools._DIMENSION_DESCRIPTIONS`` directly — so re-export it explicitly.
from review_pipeline.tools.schemas import _DIMENSION_DESCRIPTIONS  # noqa: F401

# ── Registry surface (lazy; see note above) ───────────────────────────────────────
from review_pipeline.tools.spec import (  # noqa: F401
    Cluster,
    Cost,
    LeakageError,
    ToolContext,
    ToolDef,
    ToolError,
    declare_stub,
    toolrag,
)
from review_pipeline.tools.registry import get_registry, select  # noqa: F401
from review_pipeline.tools.retrieval import Retrieved, explain, retrieve  # noqa: F401

__all__ = [
    # schemas
    "DIMENSIONS", "SCORE_SCALE_GUIDE", "SELECTION_DIMENSION_COLUMNS",
    "QUERY_TOOL", "RELEVANCE_TOOL", "PLAN_TOOL", "REVIEW_TOOL", "SCORE_TOOL",
    "DIMENSION_SCORE_TOOL", "SECTION_IMPORTANCE_TOOL", "SECTION_IMPORTANCE_RULE",
    "ALL_TOOLS",
    # spec
    "ToolDef", "ToolContext", "Cluster", "Cost", "LeakageError", "ToolError",
    "toolrag", "declare_stub",
    # registry / retrieval
    "get_registry", "select", "retrieve", "explain", "Retrieved",
]
