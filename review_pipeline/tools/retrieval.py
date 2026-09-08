"""
Tool-RAG retrieval: pick the handful of tools an agent should actually carry.

Hybrid, in one call:

1. **Hard tag filter** via ``registry.select`` — deterministic routing (cluster, dimension,
   stage, tags). This is also where ground-truth tools are dropped.
2. **Empty task string** → return the filtered set in stable order. Cheap and reproducible.
3. **Non-empty task** → BM25 over the *filtered* set only.
4. **Embeddings**, blended in only when a backend is registered AND ``TOOLRAG_EMBEDDINGS=1``.
   Off by default, so the common path pulls in no extra dependency and the fallback when a
   backend is missing is BM25 rather than a crash.

BM25 is implemented here in ~40 lines rather than taking a dependency on ``rank_bm25``
(which is not installed): the corpus is ~51 short documents, so the constant factors are
irrelevant and the vocabulary is entirely ours.
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

from review_pipeline.tools.registry import ToolRegistry, get_registry
from review_pipeline.tools.spec import ToolDef

logger = logging.getLogger(__name__)

# Short function words plus tool-catalog boilerplate that appears in nearly every
# description and therefore carries no discriminative signal.
_STOPWORDS = frozenset("""
a an the and or of for to in on at by with from into is are be as it its this that
return returns given use used using when which what any all each per via
tool paper text
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def bm25_tokens(text: str) -> list[str]:
    """Lowercase word tokens, with snake_case and camelCase split apart.

    Splitting matters here: a query for "verify quote" must reach a tool named
    ``verify_quote_exact``, and "priorArt" must reach ``check_prior_art``.
    """
    out: list[str] = []
    for raw in _TOKEN_RE.findall(_CAMEL_RE.sub(" ", text.replace("_", " "))):
        tok = raw.lower()
        if len(tok) > 1 and tok not in _STOPWORDS:
            out.append(tok)
    return out


class BM25:
    """Okapi BM25 over a small in-memory corpus."""

    __slots__ = ("k1", "b", "corpus", "df", "idf", "lengths", "avgdl", "n")

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.corpus = [list(doc) for doc in corpus]
        self.n = len(self.corpus)
        self.lengths = [len(d) for d in self.corpus]
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        self.df: dict[str, int] = {}
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1
        # Floored at a small positive value so a term present in every document
        # contributes ~nothing instead of going negative.
        self.idf = {
            t: max(1e-9, math.log(1.0 + (self.n - d + 0.5) / (d + 0.5)))
            for t, d in self.df.items()
        }

    def scores(self, query: Sequence[str]) -> list[float]:
        out = [0.0] * self.n
        if not self.n or not self.avgdl:
            return out
        for i, doc in enumerate(self.corpus):
            if not doc:
                continue
            freqs: dict[str, int] = {}
            for term in doc:
                freqs[term] = freqs.get(term, 0) + 1
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
            total = 0.0
            for term in query:
                f = freqs.get(term)
                if not f:
                    continue
                total += self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm)
            out[i] = total
        return out


# ── optional embedding backend ────────────────────────────────────────────────────
class EmbeddingBackend(Protocol):
    def embed(self, texts: Sequence[str]) -> list[Sequence[float]]: ...


_backend: EmbeddingBackend | None = None
_backend_lock = threading.Lock()


def set_embedding_backend(backend: EmbeddingBackend | None) -> None:
    """Install (or clear) the optional embedding backend. Off by default."""
    global _backend
    with _backend_lock:
        _backend = backend
    _INDEX_CACHE.clear()


def _embeddings_enabled() -> bool:
    return _backend is not None and os.getenv("TOOLRAG_EMBEDDINGS", "0") == "1"


# ── index cache, invalidated by registry revision ─────────────────────────────────
_INDEX_CACHE: dict[tuple, tuple[BM25, list[ToolDef]]] = {}
_cache_lock = threading.Lock()


def _bm25_for(tools: Sequence[ToolDef], revision: int) -> BM25:
    key = (revision, tuple(t.name for t in tools))
    with _cache_lock:
        hit = _INDEX_CACHE.get(key)
        if hit is not None:
            return hit[0]
        index = BM25([bm25_tokens(t.index_text()) for t in tools])
        if len(_INDEX_CACHE) > 64:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = (index, list(tools))
        return index


@dataclass(frozen=True)
class Retrieved:
    tool: ToolDef
    score: float
    reason: str          # "tag" | "pinned" | "bm25:0.83" | "hybrid:0.79"


def _minmax(xs: Sequence[float]) -> list[float]:
    if not xs:
        return []
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-12:
        return [0.0] * len(xs)
    return [(x - lo) / (hi - lo) for x in xs]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1e-12
    nb = math.sqrt(sum(y * y for y in b)) or 1e-12
    return num / (na * nb)


def retrieve(
    task: str = "", *, k: int = 8,
    cluster=None, dimension: str | None = None, stage: str | None = None,
    tags=None, include_stubs: bool = False, allow_ground_truth: bool = False,
    allow_filesystem: bool = True,
    pin: Sequence[str] = (), registry: ToolRegistry | None = None,
) -> list[Retrieved]:
    """Return up to ``k`` tools for a task, most relevant first.

    ``pin`` names are prepended verbatim and do not consume the ``k`` budget — that is how
    a mandatory tool (``submit_score``) is guaranteed present regardless of ranking.
    """
    reg = registry or get_registry()
    candidates = reg.select(
        cluster=cluster, dimension=dimension, stage=stage, tags=tags,
        include_stubs=include_stubs, allow_ground_truth=allow_ground_truth,
        allow_filesystem=allow_filesystem,
    )

    pinned: list[Retrieved] = []
    pin_set = set(pin)
    if pin_set:
        for name in pin:
            td = reg.find(name)
            if td is not None:
                pinned.append(Retrieved(td, float("inf"), "pinned"))
            else:
                logger.warning("[toolrag] pinned tool not found: %s", name)
        candidates = [t for t in candidates if t.name not in pin_set]

    if not task.strip():
        return pinned + [Retrieved(t, 0.0, "tag") for t in candidates[:k]]

    if not candidates:
        return pinned

    query = bm25_tokens(task)
    if not query:
        return pinned + [Retrieved(t, 0.0, "tag") for t in candidates[:k]]

    raw = _bm25_for(candidates, reg.revision).scores(query)
    norm = _minmax(raw)
    label = "bm25"

    if _embeddings_enabled():
        try:
            alpha = float(os.getenv("TOOLRAG_HYBRID_ALPHA", "0.6"))
            vecs = _backend.embed([t.index_text() for t in candidates] + [task])
            qv = vecs[-1]
            sims = _minmax([_cosine(v, qv) for v in vecs[:-1]])
            norm = [alpha * b + (1 - alpha) * s for b, s in zip(norm, sims)]
            label = "hybrid"
        except Exception as exc:                      # noqa: BLE001
            # Falling back to BM25 is strictly better than failing the agent's turn.
            logger.warning("[toolrag] embedding backend failed, using BM25: %s", exc)

    ranked = sorted(
        zip(candidates, norm), key=lambda p: (-p[1], p[0].cluster, p[0].name)
    )
    scored = [
        Retrieved(t, s, f"{label}:{s:.3f}") for t, s in ranked[:k] if s > 0.0
    ]
    if not scored:
        # Nothing lexically matched. Returning the tag-filtered set beats returning
        # nothing: the filters already established these tools are in scope.
        scored = [Retrieved(t, 0.0, "tag") for t, _ in ranked[:k]]
    return pinned + scored


def explain(task: str, **filters) -> str:
    """Human-readable score breakdown. For debugging which tools a prompt will carry."""
    hits = retrieve(task, **filters)
    if not hits:
        return f"no tools matched task={task!r} filters={filters}"
    width = max(len(h.tool.name) for h in hits)
    lines = [f"task={task!r} filters={filters}"]
    lines += [
        f"  {h.tool.name:<{width}}  {h.score:>7.3f}  {h.reason:<12} [{h.tool.cluster}]"
        for h in hits
    ]
    return "\n".join(lines)
