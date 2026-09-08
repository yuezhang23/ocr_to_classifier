"""
The tool registry: one process-wide catalog of every declared tool, plus deterministic
tag-based selection over it.

Selection here is the *routing* half of the tool-RAG design — filters are exact and the
result order is stable, so a prompt built from it is cacheable. The *ranking* half (BM25 /
embeddings over the filtered set) lives in ``retrieval.py``.

Lazy loading: ``impl/`` modules import ``paper_prep`` / ``clients`` / ``config``, all of
which import ``review_pipeline.tools``. Importing them at package-import time would be a
cycle (and would pay ``config``'s import-time ``AutoTokenizer.from_pretrained`` cost on
every ``from review_pipeline.tools import DIMENSIONS``). ``_ensure_loaded`` defers it to
the first registry access instead.
"""
from __future__ import annotations

import logging
import threading
from typing import Iterable, Sequence

from review_pipeline.tools.spec import ToolDef

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Name → :class:`ToolDef`, with deterministic filtered selection."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}
        self._revision = 0
        self._lock = threading.RLock()

    # ── registration ───────────────────────────────────────────────────────────
    def register(self, td: ToolDef) -> ToolDef:
        with self._lock:
            existing = self._tools.get(td.name)
            if existing is not None and existing is not td:
                raise ValueError(f"duplicate tool name: {td.name!r}")
            self._tools[td.name] = td
            self._revision += 1
        return td

    @property
    def revision(self) -> int:
        """Bumped on every registration; retrieval caches its index against this."""
        return self._revision

    # ── lookup ─────────────────────────────────────────────────────────────────
    def get(self, name: str) -> ToolDef:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(f"unknown tool: {name!r}") from None

    def find(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def all(self) -> list[ToolDef]:
        return sorted(self._tools.values(), key=_sort_key)

    def names(self) -> list[str]:
        return [t.name for t in self.all()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    # ── selection (deterministic tag routing) ──────────────────────────────────
    def select(
        self, *,
        cluster: str | Iterable[str] | None = None,
        dimension: str | None = None,
        stage: str | None = None,
        tags: str | Iterable[str] | None = None,
        kind: str | None = "callable",
        include_stubs: bool = False,
        allow_ground_truth: bool = False,
        allow_filesystem: bool = True,
        names: Sequence[str] | None = None,
    ) -> list[ToolDef]:
        """Filter the catalog. Every criterion is ANDed; ``cluster``/``tags`` OR internally.

        ``allow_ground_truth=False`` (the default) drops ground-truth-reading tools BEFORE
        anything else sees them — layer 2 of the leakage defense. A scoring agent's tool
        list can therefore never *contain* one, quite apart from the adapter's hard bar.
        """
        clusters = _as_set(cluster)
        want_tags = _as_set(tags)
        out: list[ToolDef] = []

        for td in self._tools.values():
            if names is not None and td.name not in names:
                continue
            if not allow_ground_truth and td.leaks_ground_truth:
                continue
            if not allow_filesystem and td.filesystem:
                continue
            if not include_stubs and td.status == "stub":
                continue
            if kind is not None and td.kind != kind:
                continue
            if clusters and td.cluster not in clusters:
                continue
            if stage is not None and td.stages and stage not in td.stages:
                continue
            if dimension is not None and td.dimensions and dimension not in td.dimensions:
                continue
            if want_tags and not want_tags & set(td.tags):
                continue
            out.append(td)

        return sorted(out, key=_sort_key)


def _sort_key(td: ToolDef) -> tuple[str, str]:
    return (td.cluster, td.name)


def _as_set(v: str | Iterable[str] | None) -> set[str]:
    if v is None:
        return set()
    if isinstance(v, str):
        return {v}
    return set(v)


# ── module singleton ──────────────────────────────────────────────────────────────
_REGISTRY = ToolRegistry()
_loaded = False
_load_lock = threading.Lock()


def _ensure_loaded() -> None:
    """Import the implementation modules exactly once (registration is a side effect)."""
    global _loaded
    if _loaded:
        return
    with _load_lock:
        if _loaded:
            return
        _loaded = True          # set first: impl imports may re-enter get_registry()
        try:
            import review_pipeline.tools.impl  # noqa: F401
        except Exception:
            _loaded = False
            raise


def get_registry() -> ToolRegistry:
    """The process-wide registry, with implementations loaded."""
    _ensure_loaded()
    return _REGISTRY


def select(**kw) -> list[ToolDef]:
    """Convenience wrapper for ``get_registry().select(...)``."""
    return get_registry().select(**kw)
