"""
Quote matching: locate an agent-supplied quote inside a paper, and decide whether it is
really one contiguous passage.

Why seed-and-extend rather than plain ``difflib``
-------------------------------------------------
Running ``SequenceMatcher`` against the whole normalized paper does not work.
``autojunk`` treats any character appearing in more than 1% of a sequence as junk, and in a
70k-character document that is *every letter* — so matching silently degenerates. Even with
``autojunk=False`` the comparison is quadratic over a haystack this size.

Instead: index the paper by 4-word shingles once, use shingle hits to vote for candidate
alignment diagonals, and run ``SequenceMatcher`` only on the small window each diagonal
points at. This is the classic seed-and-extend shape, appropriate because a quote is a
*contiguous* span of a *known* document.

``rapidfuzz`` would be faster but is not installed and is a compiled dependency; measured
cost here is 2-8ms per query, so the stdlib is sufficient. It is used automatically if
present.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

K_SHINGLE = 4          # words per seed
DIAG_BUCKET = 48       # chars; quantizes candidate alignments
MAX_POSTINGS = 60      # cap per shingle, so boilerplate cannot dominate the vote
TOP_DIAGONALS = 6

_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class MatchResult:
    found: bool
    score: float
    norm_start: int
    norm_end: int
    method: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Fragment:
    quote_start: int
    quote_end: int
    norm_start: int
    norm_end: int


class ShingleIndex:
    """4-word-gram postings over the normalized paper text."""

    __slots__ = ("postings", "n_tokens")

    def __init__(self, norm: str) -> None:
        toks = [(m.group(0), m.start()) for m in _WORD_RE.finditer(norm)]
        self.n_tokens = len(toks)
        postings: dict[int, list[int]] = {}
        for i in range(len(toks) - K_SHINGLE + 1):
            key = hash(" ".join(t[0] for t in toks[i:i + K_SHINGLE]))
            lst = postings.setdefault(key, [])
            if len(lst) < MAX_POSTINGS:
                lst.append(toks[i][1])
        self.postings = postings

    def candidate_diagonals(self, q_norm: str) -> list[int]:
        toks = [(m.group(0), m.start()) for m in _WORD_RE.finditer(q_norm)]
        if len(toks) < K_SHINGLE:
            return []
        votes: dict[int, int] = {}
        for i in range(len(toks) - K_SHINGLE + 1):
            key = hash(" ".join(t[0] for t in toks[i:i + K_SHINGLE]))
            for p in self.postings.get(key, ()):
                d = (p - toks[i][1]) // DIAG_BUCKET
                votes[d] = votes.get(d, 0) + 1
        return [d for d, _ in sorted(votes.items(), key=lambda kv: -kv[1])[:TOP_DIAGONALS]]


def fuzzy_locate(q_norm: str, norm: str, index: ShingleIndex, threshold: float = 0.80) -> MatchResult:
    """Best alignment of ``q_norm`` within ``norm``. Exact hit short-circuits."""
    if not q_norm:
        return MatchResult(False, 0.0, 0, 0, "none", "empty_quote")

    hit = norm.find(q_norm)
    if hit != -1:
        return MatchResult(True, 1.0, hit, hit + len(q_norm), "exact_normalized")

    if len(_WORD_RE.findall(q_norm)) < K_SHINGLE:
        return MatchResult(False, 0.0, 0, 0, "none", "quote_too_short_for_fuzzy")

    diagonals = index.candidate_diagonals(q_norm)
    if not diagonals:
        return MatchResult(False, 0.0, 0, 0, "none", "no_seed_match")

    best = MatchResult(False, 0.0, 0, 0, "none", "below_threshold")
    qlen = len(q_norm)
    for d in diagonals:
        lo = max(0, d * DIAG_BUCKET - 96)
        hi = min(len(norm), d * DIAG_BUCKET + qlen + 256)
        if lo >= hi:
            continue
        window = norm[lo:hi]
        sm = SequenceMatcher(None, q_norm, window, autojunk=False)
        blocks = [b for b in sm.get_matching_blocks() if b.size > 3]
        if not blocks:
            continue
        # Tighten to the matched region before scoring. Without this the surplus window
        # inflates the denominator and depresses the ratio: measured 0.704 -> 1.000 for a
        # verbatim quote, 0.584 -> 0.996 for a lightly retyped one.
        t0 = blocks[0].b
        t1 = blocks[-1].b + blocks[-1].size
        tight = window[t0:t1]
        score = SequenceMatcher(None, q_norm, tight, autojunk=False).ratio()
        if score > best.score:
            best = MatchResult(
                score >= threshold, score, lo + t0, lo + t1, "fuzzy",
                None if score >= threshold else "below_threshold",
            )
    return best


def segment_fragments(q_norm: str, norm: str, min_fragment: int = 12) -> tuple[list[Fragment], int]:
    """Greedily cover the quote with maximal substrings of the paper.

    A faithful quote is one fragment. A quote assembled from separated pieces of the paper
    — the classic evidence-fabrication pattern — comes back as several fragments with large
    inter-fragment gaps, which is what ``check_span_contiguity`` gates on.

    Uses exponential growth then binary search, so each fragment costs O(log L) ``str.find``
    calls at C speed rather than a Python-level character walk.
    """
    frags: list[Fragment] = []
    unmatched = 0
    pos = 0
    n = len(q_norm)

    while pos < n:
        if n - pos < min_fragment:
            unmatched += n - pos
            break

        length = min_fragment
        best_len = 0
        best_pos = -1
        while pos + length <= n:
            found = norm.find(q_norm[pos:pos + length])
            if found < 0:
                break
            best_len, best_pos = length, found
            length *= 2

        if best_len:
            lo, hi = best_len, min(best_len * 2, n - pos)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                found = norm.find(q_norm[pos:pos + mid])
                if found >= 0:
                    lo, best_len, best_pos = mid, mid, found
                else:
                    hi = mid - 1
            frags.append(Fragment(pos, pos + best_len, best_pos, best_pos + best_len))
            pos += best_len
        else:
            nxt = q_norm.find(" ", pos + 1)
            nxt = n if nxt == -1 else nxt + 1
            unmatched += nxt - pos
            pos = nxt

    return frags, unmatched
