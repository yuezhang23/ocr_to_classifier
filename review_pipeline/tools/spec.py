"""
Tool specification: the single definition a tool is declared with, plus the per-run
context its implementation is bound to.

One ``ToolDef`` serves BOTH execution surfaces. That works because
``claude_agent_sdk.create_sdk_mcp_server`` passes an ``input_schema`` through verbatim when
it is a dict carrying a string ``"type"`` and ``"properties"`` — i.e. a real JSON Schema
object. The same dict drops straight into OpenAI's
``{"type": "function", "function": {"parameters": ...}}``. So ``ToolDef.params`` is a plain
JSON Schema and neither adapter needs a translation layer.

Safety
------
``leaks_ground_truth`` marks tools that read the human peer reviews / accept-reject labels in
``metadata_300.json``. Those are the evaluation targets: a Stage-9b scoring agent that reads
them is grading with the answer key. The flag is enforced at four independent layers (see
``adapters/mcp.py``); the structural one is that :meth:`ToolContext.for_scoring` hard-sets
``evaluation_mode=False`` and does not accept it as a parameter, so the scoring path cannot
construct a context that unlocks such a tool.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

from review_pipeline.tools.schemas import DIMENSIONS

Cluster = Literal[
    "structure", "quotes", "inpaper", "literature",
    "soundness", "benchmark", "scoring", "persistence",
]
Cost = Literal["free", "cheap", "llm", "network", "gpu"]

#: Clusters whose tools read ground truth by definition.
_GROUND_TRUTH_CLUSTERS = frozenset({"benchmark"})


class ToolError(Exception):
    """Raised inside a tool implementation for an expected, reportable failure."""


class LeakageError(RuntimeError):
    """A ground-truth-reading tool was about to be exposed to a non-evaluation context."""


@dataclass(frozen=True, slots=True)
class ToolDef:
    """One tool: what it is called, what it accepts, what it is allowed to touch."""

    name: str
    description: str
    params: dict[str, Any]                      # JSON Schema object
    cluster: Cluster
    tags: tuple[str, ...] = ()
    dimensions: tuple[str, ...] = ()            # () == relevant to every dimension
    stages: tuple[str, ...] = ()
    kind: Literal["callable", "output_schema"] = "callable"
    status: Literal["implemented", "stub"] = "implemented"
    leaks_ground_truth: bool = False
    filesystem: bool = False
    network: bool = False
    cost: Cost = "free"
    returns: str = ""
    impl: Callable[..., Any] | None = None
    version: str = "1"

    def __post_init__(self) -> None:
        if not isinstance(self.params, dict) or self.params.get("type") != "object":
            raise ValueError(f"{self.name}: params must be a JSON Schema object")
        if "properties" not in self.params:
            raise ValueError(f"{self.name}: params must declare 'properties'")
        unknown = set(self.dimensions) - set(DIMENSIONS)
        if unknown:
            raise ValueError(f"{self.name}: unknown dimensions {sorted(unknown)}")
        # A benchmark tool reads human reviews by definition; refuse to let one be
        # declared without the flag that keeps it away from scoring agents.
        if self.cluster in _GROUND_TRUTH_CLUSTERS and not self.leaks_ground_truth:
            raise ValueError(
                f"{self.name}: cluster '{self.cluster}' reads ground truth and must set "
                "leaks_ground_truth=True"
            )
        if self.kind == "callable" and self.impl is None:
            raise ValueError(f"{self.name}: callable tool needs an impl")

    # ── adapter views ──────────────────────────────────────────────────────────
    def openai_schema(self) -> dict[str, Any]:
        """Render as an OpenAI function-calling tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.model_description(),
                "parameters": self.params,
            },
        }

    def mcp_name(self, server: str = "paper") -> str:
        """Fully-qualified name the Agent SDK exposes this tool under."""
        return f"mcp__{server}__{self.name}"

    def model_description(self) -> str:
        """Description as the model sees it, with the return shape appended."""
        text = self.description.strip()
        if self.returns:
            text = f"{text}\n\nReturns: {self.returns}"
        if self.status == "stub":
            text = f"[NOT IMPLEMENTED] {text}"
        return text

    # ── retrieval view ─────────────────────────────────────────────────────────
    def index_text(self) -> str:
        """Text BM25 indexes. The name is repeated as a cheap field boost."""
        return " ".join(
            (self.name, self.name, " ".join(self.tags), self.cluster, self.description)
        )

    @property
    def is_async(self) -> bool:
        return self.impl is not None and inspect.iscoroutinefunction(self.impl)


# ─────────────────────────────────────────────────────────────────────────────────
@dataclass
class ToolContext:
    """Per-run state every tool implementation is bound to.

    Bound by closure (the pattern ``scorer._make_dimension_recorder`` already uses), not a
    ``ContextVar``: the seven dimension agents run under ``asyncio.gather`` and the MCP
    handler is invoked from the SDK's own task, so context-variable propagation is not
    guaranteed. A closure is deterministic.
    """

    paper_id: str
    paper: Any = None                       # ParsedPaper; built by paper_model
    paper_md: str = ""
    paper_sections: dict | None = None
    summaries: dict | None = None
    dimension: str | None = None
    vendor: Any = None
    clients: Any = None
    cache: Any = None
    venue: str | None = None

    # ── capability gates ──────────────────────────────────────────────────────
    evaluation_mode: bool = False           # the ONLY key unlocking leaks_ground_truth
    allow_filesystem: bool = False
    allowed_roots: tuple[str, ...] = ()

    # ── budgets ───────────────────────────────────────────────────────────────
    max_result_chars: int = 8_000
    max_calls: int = 40

    # ── mutable per-run state ─────────────────────────────────────────────────
    scratch: dict[str, Any] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    n_calls: int = 0

    # ── paper accessors ───────────────────────────────────────────────────────
    def ensure_paper(self):
        """Return the ParsedPaper, building it from ``paper_md`` on first use.

        Returns None when no markdown is available; tools surface that as
        ``error="unavailable"`` rather than raising.
        """
        if self.paper is None and self.paper_md:
            from review_pipeline.paper_model import build_parsed_paper
            self.paper = build_parsed_paper(self.paper_id, self.paper_md)
        return self.paper

    def sections(self) -> list[dict]:
        """Section dicts, preferring a pre-built ``paper_sections`` stage artifact."""
        if self.paper_sections:
            return self.paper_sections.get("sections", [])
        paper = self.ensure_paper()
        if paper is None:
            return []
        return [
            {"title": s.title, "raw": paper.md[s.span.start:s.span.end], "summary": ""}
            for s in paper.sections
        ]

    # ── constructors: the capability gates live here, not at the call site ─────
    @classmethod
    def for_scoring(
        cls, *, paper_id: str, paper_md: str = "", paper=None,
        paper_sections: dict | None = None, summaries: dict | None = None,
        dimension: str | None = None, **kw,
    ) -> "ToolContext":
        """Stage-9b context.

        Hard-sets ``evaluation_mode=False``, ``allow_filesystem=False`` and
        ``clients=None``. These are deliberately NOT parameters: a scoring context cannot
        be constructed with ground-truth or filesystem access, which is what makes the
        adapter's ``LeakageError`` unreachable from the scoring path.
        """
        kw.pop("evaluation_mode", None)
        kw.pop("allow_filesystem", None)
        kw.pop("clients", None)
        return cls(
            paper_id=paper_id, paper=paper, paper_md=paper_md,
            paper_sections=paper_sections, summaries=summaries, dimension=dimension,
            evaluation_mode=False, allow_filesystem=False, clients=None, **kw,
        )

    @classmethod
    def for_stage(
        cls, *, paper_id: str, paper_md: str = "", stage: str | None = None,
        clients=None, cache=None, vendor=None, venue: str | None = None, **kw,
    ) -> "ToolContext":
        """Pipeline-stage context (query/relevance/plan/summary/review)."""
        kw.pop("evaluation_mode", None)
        return cls(
            paper_id=paper_id, paper_md=paper_md, clients=clients, cache=cache,
            vendor=vendor, venue=venue, evaluation_mode=False, **kw,
        )

    @classmethod
    def for_evaluation(cls, *, paper_id: str, paper_md: str = "", **kw) -> "ToolContext":
        """Offline-analysis context (review_scoring.py, align_review_4_standard.py).

        The ONLY constructor that enables ground-truth tools. Never use it on a path that
        produces a score the pipeline will be evaluated on.
        """
        kw.pop("evaluation_mode", None)
        return cls(paper_id=paper_id, paper_md=paper_md, evaluation_mode=True, **kw)


# ─────────────────────────────────────────────────────────────────────────────────
def toolrag(
    *, cluster: Cluster, description: str, params: dict[str, Any],
    name: str | None = None, tags: Sequence[str] = (),
    dimensions: Sequence[str] = (), stages: Sequence[str] = (),
    cost: Cost = "free", leaks_ground_truth: bool = False,
    filesystem: bool = False, network: bool = False,
    returns: str = "", status: Literal["implemented", "stub"] = "implemented",
):
    """Register a function as a callable tool. Returns the function unchanged.

    Returning the raw function (rather than a wrapper) keeps implementations directly
    unit-testable: tests call ``structure.get_section(ctx, index=2)`` with no adapter.
    """
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        from review_pipeline.tools.registry import get_registry
        get_registry().register(ToolDef(
            name=name or fn.__name__, description=description, params=params,
            cluster=cluster, tags=tuple(tags), dimensions=tuple(dimensions),
            stages=tuple(stages), cost=cost, leaks_ground_truth=leaks_ground_truth,
            filesystem=filesystem, network=network, returns=returns,
            status=status, impl=fn,
        ))
        return fn
    return deco


def declare_stub(
    name: str, *, cluster: Cluster, description: str, params: dict[str, Any],
    tags: Sequence[str] = (), dimensions: Sequence[str] = (),
    stages: Sequence[str] = (), cost: Cost = "free",
    leaks_ground_truth: bool = False, filesystem: bool = False,
    network: bool = False, returns: str = "",
) -> ToolDef:
    """Declare a tool that is fully specified but not yet implemented.

    Stubs are excluded from every agent binding (``select`` defaults to
    ``include_stubs=False``), so the ``NotImplementedError`` is unreachable at runtime —
    it exists so the catalog is honest and so landing the tool later is a one-line change
    from ``declare_stub`` to ``@toolrag`` with no call-site edits.
    """
    def _not_implemented(ctx: ToolContext, **kwargs):
        raise NotImplementedError(f"{name} is declared but not implemented")

    from review_pipeline.tools.registry import get_registry
    td = ToolDef(
        name=name, description=description, params=params, cluster=cluster,
        tags=tuple(tags), dimensions=tuple(dimensions), stages=tuple(stages),
        cost=cost, leaks_ground_truth=leaks_ground_truth, filesystem=filesystem,
        network=network, returns=returns, status="stub", impl=_not_implemented,
    )
    get_registry().register(td)
    return td


# ── Result envelope helpers (every tool returns one of these) ────────────────────
def ok(tool: str, **payload) -> dict[str, Any]:
    return {"ok": True, "tool": tool, "error": None, "detail": None, **payload}


def fail(tool: str, error: str, detail: str, **payload) -> dict[str, Any]:
    """A structured failure. ``error="not_found"`` is a NORMAL outcome, not a crash.

    ``detail`` should always tell the agent what to do next.
    """
    return {"ok": False, "tool": tool, "error": error, "detail": detail, **payload}
