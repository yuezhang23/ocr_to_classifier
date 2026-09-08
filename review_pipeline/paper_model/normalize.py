"""
Markdown normalization with an exact, reversible offset map.

Why this module exists
----------------------
Quotes an agent produces almost never match the OCR markdown byte-for-byte. Measured over
40 corpus papers, the dominant artifact is a spurious space *after* a hyphen — 12,472
occurrences of ``open- source`` / ``zero- shot`` / ``n- gram`` — followed by LaTeX
delimiters wrapping inline math (``\\(91\\%\\)``). A realistic quote such as
"approximately 91% of top-quartile n-gram novel expressions" has **zero** exact matches in
the raw markdown and matches cleanly only after normalization.

Notably absent from this corpus (all measured at zero): ligatures, soft hyphens, non-breaking
spaces, and end-of-line dehyphenation — DeepSeek-OCR already rejoins wrapped lines. So the
usual "dehyphenation" step is the wrong operation here; what is needed is hyphen-space
*collapse*. The ligature/zero-width rules below are kept as cheap insurance, not because
this corpus needs them.

Design
------
A single left-to-right scan with rule dispatch, NOT chained ``re.sub`` passes. Chained
substitution cannot produce an offset map without re-deriving positions after every pass,
and a single combined regex is subtly wrong (alternation order decides which rule wins, and
math bodies never get re-normalized). One scan produces the text and the map together, in
O(n), and makes rule precedence explicit.

Every normalized character records the index of the original character it came from, so a
match found in normalized space maps back to an exact span of the original markdown. All
text ever shown to a caller is sliced from the ORIGINAL markdown; the normalized form is
only ever a matching surface.
"""
from __future__ import annotations

import array
import bisect
import unicodedata
from dataclasses import dataclass, field

#: Bump on ANY change to the rules below. Cached parses carrying a different value are
#: rebuilt rather than trusted — a stale offset map silently mislocates every span, which
#: is far worse than recomputing 43ms of work.
NORM_VERSION = "nv1"

PAGE_SPLIT = "<--- Page Split --->"

_MAX_TAG_LEN = 120                      # bound so a stray '<' cannot eat the document
_ZERO_WIDTH = frozenset("­​‌‍﻿")
_HYPHENS = frozenset("-‐‑‒–—―−")
_MD_NOISE = frozenset("*`#_$~")
_UNICODE_SPACES = frozenset("      　")

_QUOTE_FOLD = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "′": "'", "″": '"',
}


@dataclass(frozen=True, slots=True)
class OffsetMap:
    """normalized index → original index, stored run-compressed.

    The mapping is piecewise linear with slope 1: a run only breaks where characters were
    deleted or where one source character expanded into several. Measured on the corpus
    that is ~27k runs for a typical paper (mean) and ~52k worst case, versus one entry per
    character — so two int arrays plus a bisect is both smaller and fast enough.
    """

    norm_starts: array.array          # 'i', ascending
    orig_starts: array.array          # 'i', parallel to norm_starts
    norm_len: int
    orig_len: int

    def to_original(self, n: int) -> int:
        """Map a normalized index to its original index. O(log runs)."""
        if not self.norm_starts:
            return 0
        n = max(0, min(n, max(0, self.norm_len - 1)))
        k = bisect.bisect_right(self.norm_starts, n) - 1
        if k < 0:
            return self.orig_starts[0]
        return self.orig_starts[k] + (n - self.norm_starts[k])

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open normalized span to a half-open ORIGINAL span.

        The end is mapped from ``end - 1`` and then advanced by one, so the returned slice
        includes the final matched glyph. Mapping ``end`` directly would land on whatever
        follows the match — often past a deleted region — and truncate it.
        """
        if self.norm_len == 0 or start >= end:
            return (0, 0)
        a = self.to_original(start)
        b = self.to_original(min(end, self.norm_len) - 1) + 1
        if b < a:
            a, b = b, a
        return (max(0, a), min(self.orig_len, max(b, a)))

    def to_normalized(self, o: int) -> int:
        """Map an original index to a normalized one.

        Lossy by construction: deleted regions (tags, page splits, hyphens) have no
        normalized image, so this snaps forward to the next surviving character.
        """
        if not self.orig_starts:
            return 0
        k = bisect.bisect_right(self.orig_starts, o) - 1
        if k < 0:
            return 0
        run_start_n = self.norm_starts[k]
        run_start_o = self.orig_starts[k]
        run_len = (
            self.norm_starts[k + 1] - run_start_n
            if k + 1 < len(self.norm_starts)
            else self.norm_len - run_start_n
        )
        delta = o - run_start_o
        if delta < 0:
            return run_start_n
        return min(self.norm_len, run_start_n + min(delta, max(run_len, 0)))

    @property
    def n_runs(self) -> int:
        return len(self.norm_starts)


@dataclass(slots=True)
class NormalizedText:
    text: str
    omap: OffsetMap
    transformations: dict[str, int] = field(default_factory=dict)

    def to_original_span(self, a: int, b: int) -> tuple[int, int]:
        return self.omap.to_original_span(a, b)


def _compress(flat: list[int], norm_len: int, orig_len: int) -> OffsetMap:
    """Run-compress a per-character map into (norm_start, orig_start) run starts."""
    norm_starts = array.array("i")
    orig_starts = array.array("i")
    prev_o = -10**9
    for i, o in enumerate(flat):
        if o != prev_o + 1:
            norm_starts.append(i)
            orig_starts.append(o)
        prev_o = o
    return OffsetMap(norm_starts, orig_starts, norm_len, orig_len)


def normalize_markdown(md: str, *, lower: bool = True) -> NormalizedText:
    """Normalize OCR markdown for matching, retaining an exact offset map.

    Rule order (each numbered rule is tried at the current position, first match wins):

    1. ``<--- Page Split --->``   → drop, emit a space boundary
    2. HTML tag ``<...>``         → drop, emit a space
    3. image placeholder          → drop, emit a space
    4. LaTeX delimiters           → drop, emit a space; the math BODY is kept as text
    5. markdown noise ``*`` etc.  → drop, no space
    6. zero-width / soft hyphen   → drop, no space
    7. whitespace                 → drop, latch one space
    8. hyphen join                → drop hyphen AND surrounding space when both sides alnum
    9. otherwise                  → fold quotes/dashes, NFKC, casefold, emit

    Structural deletions must precede the whitespace rule or a removed tag leaves a double
    space. The hyphen join must be able to *cancel* a pending space, so it runs before the
    space is flushed. Case folding and NFKC come last because they are the only rules that
    can turn one source character into several.
    """
    out: list[str] = []
    flat: list[int] = []
    counts: dict[str, int] = {}
    pending_space = False
    i = 0
    n = len(md)

    def bump(rule: str) -> None:
        counts[rule] = counts.get(rule, 0) + 1

    while i < n:
        c = md[i]

        # 1. page split marker (page boundaries are tracked separately, in original coords)
        if c == "<" and md.startswith(PAGE_SPLIT, i):
            i += len(PAGE_SPLIT)
            pending_space = True
            bump("page_split_removed")
            continue

        # 2. HTML tag — bounded and newline-free so a stray '<' stays literal.
        #    Collapsing <br> and </td><td> to a space is what makes table cell text
        #    searchable as ordinary prose.
        if c == "<":
            j = md.find(">", i + 1, i + _MAX_TAG_LEN)
            if j != -1 and "\n" not in md[i + 1:j]:
                i = j + 1
                pending_space = True
                bump("html_tag_removed")
                continue

        # 3. image placeholder ![](images/2_0.jpg)
        if c == "!" and md.startswith("![](", i):
            j = md.find(")", i + 4)
            if j != -1 and j - i < 200:
                i = j + 1
                pending_space = True
                bump("image_placeholder_removed")
                continue

        # 4. LaTeX delimiters \( \) \[ \] — body retained, so \(N\) - gram -> "ngram"
        if c == "\\" and i + 1 < n:
            nxt = md[i + 1]
            if nxt in "()[]":
                i += 2
                pending_space = True
                bump("math_delimiter_removed")
                continue
            if nxt in "%_&#{}$":          # escaped punctuation: keep the character
                pending_space = _flush(out, flat, pending_space, i)
                out.append(nxt)
                # Maps to the escaped CHARACTER (i+1), not the backslash. Mapping to the
                # backslash would make a span whose LAST char is an escape truncate to the
                # backslash alone; the cost of this choice is only that a span STARTING
                # exactly on an escape omits the leading backslash, which is cosmetic.
                flat.append(i + 1)
                i += 2
                bump("latex_escape_unwrapped")
                continue

        # 5. markdown emphasis / code / heading marks
        if c in _MD_NOISE:
            i += 1
            bump("markdown_noise_removed")
            continue

        # 6. zero-width and soft hyphen
        if c in _ZERO_WIDTH:
            i += 1
            bump("zero_width_removed")
            continue

        # 7. whitespace — collapsing is implicit in the latch
        if c.isspace() or c in _UNICODE_SPACES:
            i += 1
            pending_space = True
            continue

        # 8. hyphen join: "open- source" / "open - source" / "open-source" all fold to
        #    "opensource". The OCR spacing is ambiguous about whether the source had a
        #    hyphen at all, so rather than guess we erase the distinction on BOTH the
        #    paper and the query — the transform is applied identically to each.
        if c in _HYPHENS:
            j = i + 1
            while j < n and (md[j].isspace() or md[j] in _UNICODE_SPACES):
                j += 1
            if out and out[-1].isalnum() and j < n and md[j].isalnum():
                i = j
                pending_space = False        # cancel any space latched before the hyphen
                bump("hyphen_join")
                continue
            # not a join: fall through and emit a plain '-'
            pending_space = _flush(out, flat, pending_space, i)
            out.append("-")
            flat.append(i)
            i += 1
            continue

        # 9. emit
        pending_space = _flush(out, flat, pending_space, i)
        folded = _QUOTE_FOLD.get(c)
        if folded is not None:
            bump("quote_folded")
            out.append(folded)
            flat.append(i)
            i += 1
            continue

        if ord(c) > 127:
            expanded = unicodedata.normalize("NFKC", c)
            bump("nfkc_normalized")
            for ch in expanded:
                ch = ch.lower() if lower else ch
                for sub in ch:
                    out.append(sub)
                    flat.append(i)          # every expansion char maps to the same source
            i += 1
            continue

        out.append(c.lower() if lower else c)
        flat.append(i)
        i += 1

    text = "".join(out)
    return NormalizedText(text, _compress(flat, len(text), len(md)), counts)


def _flush(out: list[str], flat: list[int], pending: bool, src: int) -> bool:
    """Emit at most one space for a run of removed/whitespace characters."""
    if pending and out:
        out.append(" ")
        flat.append(src)
    return False


def normalize_query(text: str) -> str:
    """Normalize an agent-supplied quote using the EXACT same rules as the paper.

    Using a different (even 'equivalent') code path here is the classic way a verification
    tool starts producing false negatives, so this is a thin wrapper, not a reimplementation.
    """
    return normalize_markdown(text).text
