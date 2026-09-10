"""Claim-level alignment: every claim in every review, matched across sources.

`baseline_alignment.py` compares the baselines to the human reviews in aggregate —
scores, decisions, topic coverage. This module goes one level down, to the individual
claims. It reads all five sources (`out/ai_scientist_reviews/`,
`out/deepreview_reviews/`, `out/REva_reviews/`, this repo's own pipeline in
`out/deepseek_truncated_1prompt.json` — reported as `our_pipeline` — and the real
ICLR reviews in `metadata_300.json`), splits their text into **excerpts** (one bullet,
or one sentence of a rationale), and turns those excerpts into **claims**.

A claim is a stance, conclusion or opinion about the paper *together with* the
supporting evidence or explanation drawn from what the paper presents, and it has to
bear on the paper's overall quality or significance. "The experiments are weak" is not
a claim; "the experiments cannot support the generality claim because all five
benchmarks are single-domain" is. Excerpts asserting nothing of the kind (summary,
headings, filler) are set aside as non-claims and counted, not silently dropped.

Against the human claim set as ground truth, it then reports per paper:

  * how much of it each system recovers (recall / precision / F1, with recall also
    weighted by how many human reviewers asserted the claim),
  * where a system takes the **opposite side** of a claim the humans also made
    (the conflicts — the failure mode a score correlation cannot show),
  * how well each claim is evidenced (specific pointer / vague / none), and
  * the partition of every claim: unanimous, human-only, one system alone, etc.

Matching is semantic, not lexical: one DeepSeek call per paper does it, because
"no error bars" and "results are single-run" assert the same claim and no TF-IDF
threshold merges them. Results are cached per paper under `out/argument_cache/`,
keyed by a hash of the excerpt set plus a prompt version, so re-runs are free but a
change to the claim definition invalidates them.

    python -m review_pipeline.argument_alignment [--limit N] [--papers 4,9,16]
                                                 [--workers 4] [--force-rerun]
    python -m review_pipeline.argument_alignment --report-only   # rebuild, no API calls
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from review_pipeline.baseline_alignment import (
    ACCEPT_THRESHOLD,
    LABELS,
    SOURCES,
    TAXONOMY,
    _bullets,
    _mean,
    fmt,
    load_all,
    table,
)
from review_pipeline import claim_venn
from review_pipeline.clients import get_tool_call, llm_chat, setup_analysis_client

logger = logging.getLogger(__name__)

OUT = Path(__file__).resolve().parent / "out"
CACHE = OUT / "argument_cache"
OUR_PIPELINE_FILE = OUT / "deepseek_truncated_1prompt.json"

# This repo's own pipeline is a fourth system under comparison, so it is added to
# the three external baselines here rather than in baseline_alignment.SOURCES —
# that module's corpus report stays exactly as it was.
OUR = "our_pipeline"
ALL_SOURCES = SOURCES + [OUR]
# Order matters: human first so it reads as the reference column everywhere.
KEYS = ["human"] + ALL_SOURCES
LABELS = {**LABELS, OUR: "our_pipeline"}
PREFIX = {"human": "H", "ai_scientist": "A", "deepreview": "D", "reva": "R", OUR: "P"}
SHORT = {"human": "Human", "ai_scientist": "AI-S", "deepreview": "DR", "reva": "REva",
         OUR: "Ours"}
TOPICS = list(TAXONOMY) + ["other"]

# One paper yields ~200 excerpts across the five sources; the cap only bites on the
# most verbose REva transcripts and is recorded in the JSON dump when it does.
MAX_EXCERPTS_PER_SOURCE = 90


# --------------------------------------------------------------------------
# our own pipeline (a different output shape)
# --------------------------------------------------------------------------
def load_our_pipeline(path: Path = OUR_PIPELINE_FILE) -> dict[str, dict[str, Any]]:
    """Load this repo's Stage-9b scores: 7 dimensions of {rationale, score} per paper.

    Unlike the three external baselines this emits no strengths/weaknesses lists and no
    rating — the review content lives inside the per-dimension rationales, and the only
    number is the 1-10 dimension score. So the claims are the rationale sentences (their
    stance is read off the wording, since nothing labels them as praise or criticism) and
    the overall score is the mean of the seven dimensions, thresholded at the same
    ACCEPT_THRESHOLD the other score-only baselines use.
    """
    raw = json.loads(Path(path).read_text())
    out: dict[str, dict[str, Any]] = {}
    for pid, entry in raw.items():
        dims = {k: v for k, v in entry.items() if isinstance(v, dict) and "score" in v}
        if not dims:
            continue
        overall = _mean([float(v["score"]) for v in dims.values()])
        out[str(pid)] = {
            "decision": "Accept" if overall >= ACCEPT_THRESHOLD else "Reject",
            "overall": overall,
            "confidence": None,
            "dimension_scores": {k: float(v["score"]) for k, v in dims.items()},
            "dimension_rationales": {k: v.get("rationale", "") for k, v in dims.items()},
            "strengths": [],
            "weaknesses": [],
            "questions": [],
            "n_reviewers": 1,
            "parse_mode": "dimension_rationales",
        }
    return out


def _sentences(text: str) -> list[str]:
    """Rationale prose -> individual claims, one sentence each."""
    out: list[str] = []
    for chunk in _bullets(text):
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", chunk):
            sent = sent.strip()
            if len(sent) > 25:
                out.append(sent)
    return out


_NEGATIVE_CUES = ("lack", "missing", "no ", "not ", "fail", "unclear", "limited", "absent",
                  "without", "weak", "concern", "insufficient", "unsupported", "would benefit",
                  "should", "however", "but ")


def _guess_stance(text: str) -> str:
    """Fallback only: used when the model omits a stance on a rationale claim."""
    low = text.lower()
    return "negative" if any(c in low for c in _NEGATIVE_CUES) else "positive"


# --------------------------------------------------------------------------
# claims
# --------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower())[:160]


def collect_excerpts(rec: dict[str, Any], source: str) -> tuple[list[dict[str, Any]], int]:
    """Flatten one source's review text into identified excerpts.

    An excerpt is the raw unit the reviewers wrote — one bullet, or one sentence of a
    rationale. The clustering step is what turns excerpts into claims.

    Duplicates are merged rather than dropped: `count` is how many times that source
    said it, which is the consensus weight used later (a weakness three ICLR reviewers
    name is not worth the same as one aside).
    """
    seen: dict[str, dict[str, Any]] = {}
    order: list[dict[str, Any]] = []
    # (field, polarity, texts): the external baselines and the humans label their claims
    # by which list they appear in; our pipeline does not, so its rationale sentences
    # carry polarity None and the clustering model reads the stance off the wording.
    groups = [(f, pol, rec.get(f, [])) for f, pol in
              (("strengths", "positive"), ("weaknesses", "negative"))]
    groups += [(dim, None, _sentences(text))
               for dim, text in rec.get("dimension_rationales", {}).items()]
    for field, polarity, texts in groups:
        for text in texts:
            text = " ".join(text.split())
            if len(text) < 15:
                continue
            if text.endswith(":") and len(text.split()) <= 6:
                continue  
            key = _norm(text)
            if key in seen:
                seen[key]["count"] += 1
                continue
            claim = {"source": source, "field": field, "polarity": polarity,
                     "text": text[:600], "count": 1}
            seen[key] = claim
            order.append(claim)
    for i, c in enumerate(order[:MAX_EXCERPTS_PER_SOURCE], 1):
        c["id"] = f"{PREFIX[source]}{i}"
    return order[:MAX_EXCERPTS_PER_SOURCE], len(order)


def paper_excerpts(data: dict, pid: str) -> tuple[dict[str, dict], dict[str, int]]:
    excerpts: dict[str, dict] = {}
    dropped: dict[str, int] = {}
    for src in KEYS:
        kept, total = collect_excerpts(data[src][pid], src)
        for c in kept:
            excerpts[c["id"]] = c
        if total > len(kept):
            dropped[src] = total - len(kept)
    return excerpts, dropped


# --------------------------------------------------------------------------
# LLM clustering
# --------------------------------------------------------------------------
CLUSTER_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_claims",
        "description": (
            "Group review excerpts that assert the same claim about the paper, state each "
            "claim once, and grade every excerpt's stance and evidence."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "description": "One entry per distinct claim about the paper.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {
                                "type": "string",
                                "description": (
                                    "The claim in one sentence, <=35 words, in two parts: the "
                                    "verdict about the paper, then the evidence or reasoning from "
                                    "the paper that backs it. E.g. 'Results are not statistically "
                                    "credible: all numbers in Table 2 come from a single run with "
                                    "no seeds or error bars.' Never a bare topic."
                                ),
                            },
                            "topic": {"type": "string", "enum": TOPICS},
                            "members": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "excerpt_id": {"type": "string"},
                                        "stance": {
                                            "type": "string",
                                            "enum": ["positive", "negative"],
                                            "description": "positive = this excerpt counts the aspect in the paper's favour; negative = against it.",
                                        },
                                        "evidence": {
                                            "type": "string",
                                            "enum": ["specific", "vague", "none"],
                                            "description": "specific = cites a concrete locus (a table/figure/section/number/equation/baseline name); vague = gestures at the paper generally; none = bare assertion.",
                                        },
                                    },
                                    "required": ["excerpt_id", "stance", "evidence"],
                                },
                            },
                        },
                        "required": ["claim", "topic", "members"],
                    },
                },
                "non_claims": {
                    "type": "array",
                    "description": (
                        "Ids of excerpts that assert no claim about the paper's quality or "
                        "significance - pure summary of what the paper does, section headings, "
                        "procedural remarks, or content-free filler."
                    ),
                    "items": {"type": "string"},
                },
            },
            "required": ["claims"],
        },
    },
}

_SYSTEM = """\
You are analysing peer reviews of one research paper. Several reviewers — some human, some \
automated systems — each wrote about it, and their text has been split into numbered excerpts.

Your job is to turn those excerpts into CLAIMS about the paper.

A claim has two parts and is worthless without both:
  1. a stance, conclusion or opinion about the paper, and
  2. the supporting evidence or explanation — what the paper actually presents that makes the \
stance true.
It must bear on the paper's overall quality or significance. "The experiments are weak" is not a \
claim, it is a stance with nothing behind it; "The experiments cannot support the generality claim \
because all five benchmarks are single-domain" is a claim. State each claim in one sentence, at \
most 35 words, verdict first, then the grounds.

Group excerpts that assert the SAME claim, so that one rebuttal would answer all of them. Different \
wording is expected ("results are single-run" and "no error bars are reported" assert one claim). \
Sharing a topic is NOT enough: "the CIFAR baseline is outdated" and "no ImageNet experiments" are \
two claims and must not be merged. Prefer more claims over fewer — a wrong merge destroys the \
analysis, a missed merge only splits it.

Write the claim in the direction the excerpts actually take. When the excerpts grouped under one \
claim disagree — some counting the aspect for the paper, some against — state the claim in the \
direction most of them take and end it with "(disputed)".

Excerpts that assert no claim about quality or significance — pure description of what the paper \
does, section headings, procedural or meta remarks, filler — go in `non_claims`, not into a claim.

For every excerpt inside a claim also record:
  stance   — positive if that excerpt counts the aspect in the paper's favour, negative if against \
it. Read it off the excerpt's own wording, not from which list it came in, and note that criticism \
of PRIOR WORK is usually positive for this paper.
  evidence — specific if it points at a concrete locus in the paper (a named table, figure, section, \
equation, number, dataset or baseline); vague if it refers to the work only in general terms; none if \
it is a bare assertion.

Rules:
  * Every excerpt id appears exactly once: in one claim, or in `non_claims`.
  * An excerpt no other excerpt matches still becomes its own single-member claim, written to the \
same standard. Do not force merges.
  * Do not invent excerpt ids.
"""


def _tag(excerpt: dict) -> str:
    """How an excerpt is introduced in the prompt: which list, or which rationale."""
    if excerpt["field"] == "strengths":
        return "strength"
    if excerpt["field"] == "weaknesses":
        return "weakness"
    return f"{excerpt['field'].replace('_', ' ')} rationale"


def _cluster_prompt(excerpts: dict[str, dict]) -> str:
    lines = []
    for key in KEYS:
        mine = [c for c in excerpts.values() if c["source"] == key]
        if not mine:
            continue
        lines.append(f"\n=== Reviewer source: {LABELS[key]} ({len(mine)} excerpts) ===")
        for c in mine:
            rep = f" (said {c['count']}x)" if c["count"] > 1 else ""
            lines.append(f"[{c['id']}] ({_tag(c)}{rep}) {c['text']}")
    return (
        "Review excerpts about the paper, grouped by who wrote them:\n"
        + "\n".join(lines)
        + "\n\nTurn every excerpt id above into claims."
    )


# Bump whenever the prompt or the tool schema changes meaning. It is part of the cache
# key because the fingerprint otherwise only covers the input text: a reworded prompt
# would silently keep serving clusters built to the old definition.
_PROMPT_VERSION = 2


def _fingerprint(excerpts: dict[str, dict]) -> str:
    blob = "\n".join(f"{k}|{v['text']}" for k, v in sorted(excerpts.items()))
    return f"v{_PROMPT_VERSION}-" + hashlib.sha256(blob.encode()).hexdigest()[:16]


# DeepSeek reasons by default and would spend the entire completion budget doing it —
# 155 claims produced 16k reasoning tokens and no tool call at all. Reasoning off, the
# same call answers in ~30s. A forced tool_choice 400s while thinking is on, so
# "auto" plus llm_chat's no-tool-call retry is what actually gets structured output back.
_NO_THINKING = {"thinking": {"type": "disabled"}}


def _call(client, system: str, user: str, max_tokens: int = 32768,
          attempts: int = 3) -> tuple[list[dict], list[str]]:
    # 16k was not enough once the fifth source went in: paper 635 truncated mid-JSON and
    # the tool-call arguments failed to parse. With reasoning disabled the whole budget is
    # output, so raising it costs nothing on the papers that do not need it.
    #
    # A 20k-character argument string also comes back corrupt now and then — an unescaped
    # quote mid-object, not truncation — and one bad sample would otherwise cost the whole
    # paper, so resample instead of failing.
    for attempt in range(1, attempts + 1):
        response = llm_chat(
            client,
            system=system,
            user=user,
            max_tokens=max_tokens,
            tools=[CLUSTER_TOOL],
            tool_choice="auto",
            thinking=False,
            extra_body=_NO_THINKING,
        )
        try:
            payload = _parse_args(get_tool_call(response).function.arguments)
        except json.JSONDecodeError as exc:
            logger.warning("unparseable tool arguments (attempt %d/%d): %s",
                           attempt, attempts, exc)
            if attempt == attempts:
                raise
            continue
        return payload.get("claims", []), [str(x) for x in payload.get("non_claims", [])]


def _parse_args(raw: str) -> dict:
    """Parse tool-call arguments, tolerating trailing junk.

    DeepSeek occasionally appends a stray closing brace after an otherwise complete
    object ("Extra data: char 19943"). Decoding the first value and ignoring the rest
    recovers a full payload instead of throwing away 20k tokens of good output.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        obj, end = json.JSONDecoder().raw_decode(raw)
        logger.warning("tool arguments had %d trailing chars; ignored", len(raw) - end)
        return obj


def read_cache(pid: str, excerpts: dict[str, dict]) -> tuple[list[dict], list[str]] | None:
    """Return this paper's logged claims if they were built from these exact excerpts.

    Every LLM result is written to `out/argument_cache/<pid>.json`, so rebuilding the
    report — new tables, reworded captions, a changed verdict rule — is pure local
    computation. The vendor is only consulted for a paper whose excerpts changed or
    that has never been run.
    """
    path = CACHE / f"{pid}.json"
    if not path.exists():
        return None
    try:
        cached = json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("paper %s: cache file is corrupt, will re-ask", pid)
        return None
    if cached.get("fingerprint") != _fingerprint(excerpts):
        return None
    return cached["claims"], cached.get("non_claims", [])


def cluster_paper(client, pid: str, excerpts: dict[str, dict],
                  force: bool = False) -> tuple[list[dict], list[str]]:
    """Turn one paper's excerpts into claims, cached on the excerpt-set fingerprint."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{pid}.json"
    fp = _fingerprint(excerpts)
    if not force:
        hit = read_cache(pid, excerpts)
        if hit is not None:
            return hit
    if client is None:
        raise RuntimeError(f"paper {pid} is not cached and --report-only forbids an LLM call")

    claims, non = _call(client, _SYSTEM, _cluster_prompt(excerpts))
    non = [x for x in non if x in excerpts]
    claims, missing = _assign(claims, excerpts, skip=set(non))
    if missing:
        # A dropped excerpt would silently become an "X-only" claim, which is exactly
        # the quantity this report is about — so sweep the stragglers back in rather
        # than letting _repair bury them as singletons.
        extra, extra_non = _call(client, _SYSTEM, _sweep_prompt(claims, excerpts, missing))
        non += [x for x in extra_non if x in excerpts and x not in non]
        claims, missing = _assign(claims + extra, excerpts, skip=set(non))
        if missing:
            logger.warning("paper %s: %d excerpts still unplaced after sweep", pid, len(missing))
    claims = _repair(claims, excerpts, pid, skip=set(non))
    # The excerpts go in too: the cache is then a complete record of what was asked and
    # what came back, which is what makes a rebuild reproducible and reviewable by hand.
    path.write_text(json.dumps({
        "fingerprint": fp,
        "prompt_version": _PROMPT_VERSION,
        "excerpts": {eid: {"source": e["source"], "text": e["text"], "count": e["count"]}
                     for eid, e in excerpts.items()},
        "claims": claims,
        "non_claims": non,
    }, indent=1))
    return claims, non


def _assign(claims: list[dict], excerpts: dict[str, dict],
            skip: set[str] = frozenset()) -> tuple[list[dict], list[str]]:
    """Keep the first placement of each valid excerpt id; report what is still unplaced."""
    placed: set[str] = set()
    kept = []
    for cl in claims:
        members = [m for m in cl.get("members", [])
                   if str(m.get("excerpt_id", "")).strip() in excerpts
                   and not (str(m["excerpt_id"]).strip() in placed
                            or placed.add(str(m["excerpt_id"]).strip()))]
        if members:
            kept.append({**cl, "members": members})
    return kept, [eid for eid in excerpts if eid not in placed and eid not in skip]


def _sweep_prompt(claims: list[dict], excerpts: dict[str, dict], missing: list[str]) -> str:
    existing = "\n".join(
        f"- {cl['claim']} [{cl['topic']}] (has {', '.join(m['excerpt_id'] for m in cl['members'][:6])})"
        for cl in claims)
    left = "\n".join(f"[{eid}] ({_tag(excerpts[eid])}) {excerpts[eid]['text']}" for eid in missing)
    return (
        "These claims have already been formed from the same paper's reviews:\n"
        + existing
        + "\n\nThe following excerpts were left unassigned. Place every one of them: reuse an "
          "existing claim by repeating its exact wording and topic, open a new claim when none of "
          "the above asserts the same thing, or list it in `non_claims` if it asserts nothing "
          "about the paper's quality or significance. Only the excerpts listed here — do not "
          "re-emit the ones already placed above.\n"
        + left
    )


def _repair(claims: list[dict], excerpts: dict[str, dict], pid: str,
            skip: set[str] = frozenset()) -> list[dict]:
    """Drop hallucinated ids and duplicate assignments; re-add anything unassigned.

    The partition has to be total over the excerpts the model did not explicitly set
    aside, otherwise "human-alone" is silently undercounted by whatever it forgot.
    """
    out: list[dict] = []
    placed: set[str] = set()
    for cl in claims:
        members = []
        for m in cl.get("members", []):
            eid = str(m.get("excerpt_id", "")).strip()
            if eid not in excerpts or eid in placed:
                continue
            placed.add(eid)
            members.append({
                "excerpt_id": eid,
                "stance": m.get("stance") if m.get("stance") in ("positive", "negative")
                          else excerpts[eid]["polarity"] or _guess_stance(excerpts[eid]["text"]),
                "evidence": m.get("evidence") if m.get("evidence") in ("specific", "vague", "none")
                            else "none",
            })
        if members:
            out.append({"claim": (cl.get("claim") or "unstated").strip(),
                        "topic": cl.get("topic") if cl.get("topic") in TOPICS else "other",
                        "members": members})
    # The sweep pass repeats a claim verbatim to rejoin it, so fold identically-worded
    # claims together before anything counts sources.
    merged: dict[str, dict] = {}
    folded: list[dict] = []
    for cl in out:
        key = re.sub(r"[^a-z0-9]", "", cl["claim"].lower())
        if key in merged:
            merged[key]["members"] += cl["members"]
        else:
            merged[key] = cl
            folded.append(cl)
    out = folded

    missing = [eid for eid in excerpts if eid not in placed and eid not in skip]
    for eid in missing:
        c = excerpts[eid]
        out.append({"claim": c["text"][:120], "topic": "other", "recovered": True,
                    "members": [{"excerpt_id": eid,
                                 "stance": c["polarity"] or _guess_stance(c["text"]),
                                 "evidence": "none"}]})
    if missing:
        logger.warning("paper %s: %d excerpts unassigned by the model, kept as singletons",
                       pid, len(missing))
    return out


# --------------------------------------------------------------------------
# per-paper analysis (deterministic, on top of the clusters)
# --------------------------------------------------------------------------
def analyse_paper(pid: str, excerpts: dict[str, dict], claims: list[dict],
                  non_claims: list[str] | None = None) -> dict[str, Any]:
    """Turn raw claims into per-claim verdicts and per-system scores."""
    rows: list[dict[str, Any]] = []
    for cl in claims:
        per_src: dict[str, dict[str, Any]] = {}
        for m in cl["members"]:
            c = excerpts[m["excerpt_id"]]
            e = per_src.setdefault(c["source"], {"ids": [], "weight": 0, "stances": [],
                                                 "evidence": [], "texts": []})
            e["ids"].append(m["excerpt_id"])
            e["weight"] += c["count"]
            e["stances"].append(m["stance"])
            e["evidence"].append(m["evidence"])
            e["texts"].append(c["text"])
        for e in per_src.values():
            pos = e["stances"].count("positive")
            neg = e["stances"].count("negative")
            e["stance"] = "positive" if pos > neg else "negative" if neg > pos else "mixed"
            e["best_evidence"] = ("specific" if "specific" in e["evidence"]
                                 else "vague" if "vague" in e["evidence"] else "none")
        srcs = set(per_src)
        stances = {s: per_src[s]["stance"] for s in srcs}
        conflict = len({v for v in stances.values() if v != "mixed"}) > 1
        # The claim already states its own direction; this is that direction as the
        # sources voted it, so a reader never has to infer it from the sign columns.
        votes = Counter(v for v in stances.values() if v != "mixed")
        direction = ("disputed" if conflict else
                     "strength" if votes.get("positive") else "weakness")
        rows.append({
            "claim": cl["claim"], "topic": cl["topic"], "sources": sorted(srcs),
            "by_source": per_src, "conflict": conflict, "direction": direction,
            "human_stance": stances.get("human"),
            "n_systems": len(srcs - {"human"}),
            "verdict": _verdict(srcs, conflict),
        })

    scores = {s: _score_source(rows, s) for s in ALL_SOURCES}
    return {"paper": pid, "claims": rows, "scores": scores,
            "non_claims": list(non_claims or []),
            "partition": Counter(r["verdict"] for r in rows)}


def _verdict(srcs: set[str], conflict: bool) -> str:
    """Which partition class a claim falls into.

    `unanimous` means corroborated, not universal: a human claim that even one system
    also asserts, on the same side, is verified — the systems are being tested against
    the reviewers one at a time, not asked to agree with each other. How many systems
    back it is kept separately (`n_systems`) and broken out in Table 2, so the strength
    of the corroboration is not lost by folding the old `human+baseline` class in here.
    """
    if conflict:
        return "conflict"
    if "human" in srcs and len(srcs) > 1:
        return "unanimous"
    if srcs == {"human"}:
        return "human-only"
    if "human" not in srcs and len(srcs) > 1:
        return "systems-only"
    return f"{next(iter(srcs))}-only"


def _score_source(rows: list[dict], src: str) -> dict[str, Any]:
    """Score one baseline against the human argument set on this paper."""
    human = [r for r in rows if "human" in r["sources"]]
    mine = [r for r in rows if src in r["sources"]]
    shared = [r for r in mine if "human" in r["sources"]]
    conflicts = [r for r in shared if r["conflict"]]

    hw = sum(r["by_source"]["human"]["weight"] for r in human) or 1
    hw_hit = sum(r["by_source"]["human"]["weight"] for r in shared)
    rec = len(shared) / len(human) if human else None
    prec = len(shared) / len(mine) if mine else None
    f1 = 2 * rec * prec / (rec + prec) if rec and prec else 0.0
    ev = [m["best_evidence"] for r in mine for m in [r["by_source"][src]]]
    ev_shared = [r["by_source"][src]["best_evidence"] for r in shared]
    ev_alone = [r["by_source"][src]["best_evidence"] for r in mine if "human" not in r["sources"]]

    def spec(xs: list[str]) -> float | None:
        return xs.count("specific") / len(xs) if xs else None

    return {
        "n_args": len(mine),
        "n_human_args": len(human),
        "matched": len(shared),
        "recall": rec,
        "weighted_recall": hw_hit / hw,
        "precision": prec,
        "f1": f1,
        "conflicts": len(conflicts),
        "conflict_rate": len(conflicts) / len(shared) if shared else None,
        "alone": len(mine) - len(shared),
        "evidence_specific": spec(ev),
        "evidence_specific_shared": spec(ev_shared),
        "evidence_specific_alone": spec(ev_alone),
        "agreement": f1 * (1 - (len(conflicts) / len(shared) if shared else 0.0)),
    }


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _cell(row: dict, src: str) -> str:
    e = row["by_source"].get(src)
    if not e:
        return "."
    sign = {"positive": "+", "negative": "-", "mixed": "+/-"}[e["stance"]]
    n = f"x{e['weight']}" if e["weight"] > 1 else ""
    mark = {"specific": "*", "vague": "", "none": "?"}[e["best_evidence"]]
    return f"{sign}{n}{mark}"


def _pct(x: float | None, nd: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def build_report(data: dict, results: dict[str, dict], dropped: dict,
                 claims_of: dict[str, dict] | None = None,
                 chart_dir: Path | None = None) -> tuple[str, dict]:
    ids = sorted(results, key=int)
    claims_of = claims_of or {}
    regions_by_paper = {p: claim_venn.region_counts(results[p]["claims"]) for p in ids}
    # What each region is *about*, for the large per-paper diagrams. Keyed the same way
    # region_counts keys are, so the renderer can look a region up directly.
    topics_by_paper: dict[str, dict[str, Counter]] = {}
    for p in ids:
        per_region: dict[str, Counter] = defaultdict(Counter)
        for r in results[p]["claims"]:
            srcs = set(r["sources"])
            key = ("H" if "human" in srcs else "") \
                + ("O" if OUR in srcs else "") \
                + ("B" if srcs.intersection(SOURCES) else "")
            if key:
                per_region[key][r["topic"]] += 1
        topics_by_paper[p] = dict(per_region)
    L: list[str] = []
    dump: dict[str, Any] = {"papers": ids, "per_paper": {}, "corpus": {}}

    L.append("# Claim-level alignment: four review systems against the human reviews\n")
    L.append(f"**{len(ids)} papers.** The review text of all five sources — three external "
             "baselines, `our_pipeline`, and the real ICLR reviews — is split into excerpts "
             "(one bullet, or one sentence of a rationale), and one DeepSeek call per paper turns "
             "those excerpts into **claims**. A claim is a verdict about the paper *plus* the "
             "evidence or reasoning from the paper that backs it, stated in one sentence, and it "
             "has to bear on the paper's overall quality or significance — \"the experiments are "
             "weak\" is not a claim, \"the experiments cannot support the generality claim because "
             "all five benchmarks are single-domain\" is. Excerpts that assert nothing of the kind "
             "(paper summary, headings, filler) are set aside and counted at the end of each "
             "paper's section.\n")
    L.append("The human claim set is then ground truth: a claim counts as *matched* when a system "
             "asserts it too, and *conflicting* when the system takes the opposite side of it.\n")
    L.append("`our_pipeline` enters differently from the other three: it emits no strengths/weaknesses "
             "lists, so its claims are the sentences of its seven per-dimension rationales, and its "
             "score is the mean of those seven dimensions thresholded at "
             f"{ACCEPT_THRESHOLD:.1f}. Those rationales are written to justify a score rather than to "
             "enumerate review points, which is worth remembering when reading its precision.\n")
    L.append("Every claim is prefixed with the direction the sources put it in — `[strength]`, "
             "`[weakness]` or `[disputed]` — so the sign columns never have to be read against the "
             "wording. Note that criticism of *prior work* is a strength for this paper.\n")
    L.append("Cell notation, used in Table 4 and in every per-paper table: `+` that source counts "
             "the aspect in the paper's favour, `-` against it, `+/-` that source is internally "
             "split, `xN` the source contributed N excerpt occurrences to this claim (for the "
             "humans and the multi-reviewer baselines that tracks reviewer count; for "
             "`our_pipeline`, a single review, it counts rationale sentences; a near-identical "
             "repeat counts again), `*` at least one of those excerpts cites a specific locus, "
             "`?` none of them cite anything, no mark = vague, `.` the source never asserted this "
             "claim.\n")

    # --- Table 1: headline scorecard -------------------------------------
    L.append("\n## Table 1 - Claim alignment with the human review (corpus mean of per-paper values)\n")
    rows = []
    for s in ALL_SOURCES:
        sc = [results[p]["scores"][s] for p in ids]
        rows.append([
            LABELS[s],
            fmt(_mean([x["n_args"] for x in sc]), 1),
            fmt(_mean([x["matched"] for x in sc]), 1),
            _pct(_mean([x["recall"] for x in sc])),
            _pct(_mean([x["weighted_recall"] for x in sc])),
            _pct(_mean([x["precision"] for x in sc])),
            fmt(_mean([x["f1"] for x in sc])),
            fmt(sum(x["conflicts"] for x in sc), 0),
            _pct(_mean([x["conflict_rate"] for x in sc])),
            fmt(_mean([x["agreement"] for x in sc])),
        ])
    rows.append([LABELS["human"], fmt(_mean([results[p]["scores"][ALL_SOURCES[0]]["n_human_args"]
                                             for p in ids]), 1),
                 "-", "100%", "100%", "100%", "1.00", "0", "0%", "1.00"])
    L.append(table(["System", "Claims/paper", "Matched", "Recall", "Weighted recall",
                    "Precision", "F1", "Conflicts vs human", "Conflict rate", "Agreement"], rows))
    L.append("\n*Recall = share of the human claims the system also asserts; weighted recall "
             "weights each human claim by how many ICLR reviewers asserted it, so missing a "
             "point three reviewers made costs more. Precision = share of the system's own "
             "claims a human also made. `Conflicts vs human` counts only claims where this system "
             "opposes the humans, so it is not the row count of Table 4, which also holds "
             "system-vs-system conflicts. Conflict rate is over matched claims only. "
             "Agreement = F1 discounted by the conflict rate.*")
    dump["corpus"]["scorecard"] = {
        s: {k: _mean([results[p]["scores"][s][k] for p in ids])
            for k in ("recall", "weighted_recall", "precision", "f1", "conflict_rate",
                      "agreement", "n_args", "matched", "alone")}
        for s in ALL_SOURCES
    }

    # --- Table 2: the partition -------------------------------------------
    L.append("\n\n## Table 2 - Where every claim sits (all papers pooled)\n")
    total = Counter()
    for p in ids:
        total.update(results[p]["partition"])
    n_all = sum(total.values())
    backing = Counter(r["n_systems"] for p in ids for r in results[p]["claims"]
                      if r["verdict"] == "unanimous")

    def _row(label: str, n: int, indent: bool = False) -> list[str]:
        return [("&nbsp;&nbsp;↳ " if indent else "") + label,
                str(n), _pct(n / n_all, 1), fmt(n / len(ids), 1)]

    rows = [_row("unanimous (human + at least one system)", total.get("unanimous", 0))]
    for k in sorted(backing, reverse=True):
        rows.append(_row(f"backed by {k} of {len(ALL_SOURCES)} systems", backing[k], indent=True))
    for k in ["conflict", "human-only", "systems-only"] + [f"{s}-only" for s in ALL_SOURCES]:
        rows.append(_row(k.replace("ai_scientist", "AI-Scientist")
                          .replace("deepreview", "DeepReview").replace("reva", "REva"),
                         total.get(k, 0)))
    L.append(table(["Claim class", "Count", "% of all claims", "Per paper"], rows))
    L.append(f"\n*Total distinct claims across the corpus: **{n_all}**; the indented rows break "
             "the first one down and are already counted in it. `unanimous` = a human claim that "
             "at least one system also asserts on the same side — corroboration by any system "
             "verifies it, and the breakdown says how many did; `conflict` = asserted by more "
             "than one source, on opposing sides; `human-only` = not one of the four systems "
             "made it; `systems-only` = two or more systems assert a claim no human made; "
             "`<X>-only` = that system alone.*")
    dump["corpus"]["partition"] = dict(total)

    # --- Table 3: what each source finds alone ----------------------------
    L.append("\n\n## Table 3 - Topic profile of claims by who makes them\n")
    alone: dict[str, Counter] = {k: Counter() for k in KEYS}
    shared_t: Counter = Counter()
    systems_only: Counter = Counter()
    for p in ids:
        for r in results[p]["claims"]:
            if len(r["sources"]) == 1:
                alone[r["sources"][0]][r["topic"]] += 1
            elif "human" in r["sources"]:
                shared_t[r["topic"]] += 1
            else:
                # Multi-system claims with no human were previously counted in neither
                # column, so the rows did not add up to the corpus.
                systems_only[r["topic"]] += 1
    rows = []
    for t in TOPICS:
        tot = sum(alone[k][t] for k in KEYS) + shared_t[t] + systems_only[t]
        if not tot:
            continue
        rows.append([t, str(shared_t[t]), str(systems_only[t])]
                    + [str(alone[k][t]) for k in KEYS] + [str(tot)])
    rows.append(["**total**", str(sum(shared_t.values())), str(sum(systems_only.values()))]
                + [str(sum(alone[k].values())) for k in KEYS]
                + [str(sum(shared_t.values()) + sum(systems_only.values())
                       + sum(sum(alone[k].values()) for k in KEYS))])
    L.append(table(["Topic", "Human + system(s)", "Systems only (no human)"]
                   + [f"{SHORT[k]} alone" for k in KEYS] + ["All"], rows))
    L.append("\n*Every claim is counted exactly once, so the `All` column sums to the corpus. "
             "A topic with a large `Human alone` column and a small shared column is one the "
             "systems systematically miss; a large `<system> alone` column is what that system "
             "adds on its own, which may be insight or may be noise — Table 5 grades its evidence.*")
    dump["corpus"]["alone_topics"] = {k: dict(v) for k, v in alone.items()}
    dump["corpus"]["shared_topics"] = dict(shared_t)
    dump["corpus"]["systems_only_topics"] = dict(systems_only)

    # --- Table 4: every stance conflict -----------------------------------
    L.append("\n\n## Table 4 - Conflicts (same claim, opposite sides)\n")
    rows = []
    stance_mix: dict[str, list[str]] = {k: [] for k in KEYS}
    minority: Counter = Counter({k: 0 for k in KEYS})
    for p in ids:
        for r in results[p]["claims"]:
            for k, e in r["by_source"].items():
                stance_mix[k].append(e["stance"])
            if not r["conflict"]:
                continue
            rows.append([p, r["claim"][:170].replace("|", "/"), r["topic"]]
                        + [_cell(r, k) for k in KEYS])
            taken = {k: e["stance"] for k, e in r["by_source"].items() if e["stance"] != "mixed"}
            counts = Counter(taken.values())
            if len(counts) == 2 and min(counts.values()) == 1:
                minority[next(k for k, v in taken.items() if counts[v] == 1)] += 1
    if rows:
        L.append(table(["Paper", "Claim (as the majority of sources put it)", "Topic"]
                       + [SHORT[k] for k in KEYS], rows))
        L.append(f"\n*{len(rows)} conflicting claims; see the cell notation above ( `-x3` = three "
                 "excerpts from that source, all against the paper, none citing a specific locus). "
                 "The claim is worded in the direction most sources take, so the cells that "
                 "disagree with that wording are the dissenters. A conflict "
                 "against the `Human` column is a direct contradiction of the ICLR reviewers; a "
                 "conflict with no human column is two systems contradicting each other. A `+/-` "
                 "cell does not itself create the conflict — a source split against itself is "
                 "excluded when the opposing stances are counted.*")
        # A system that is positive far more often than the reviewers will collide with them
        # for that reason alone, so the skew belongs next to the conflicts it produces.
        L.append("\n*Stance mix and who dissents: "
                 + "; ".join(
                     f"{SHORT[k]} {_pct(_mean([float(v == 'positive') for v in stance_mix[k]]))} positive"
                     f", lone dissenter in {minority[k]}" for k in KEYS)
                 + f" of the {len(rows)}. `our_pipeline` draws its claims from rationales written "
                   "to justify a score rather than to enumerate review points, which skews it "
                   "positive relative to the reviewers — worth weighing before reading any "
                   "disagreement of its as substantive.*")
    else:
        L.append("*No stance conflicts found.*")
    dump["corpus"]["conflicts"] = [
        {"paper": p, "claim": r["claim"], "topic": r["topic"],
         "stances": {k: r["by_source"][k]["stance"] for k in r["by_source"]}}
        for p in ids for r in results[p]["claims"] if r["conflict"]
    ]

    # --- Table 5: evidence quality ----------------------------------------
    L.append("\n\n## Table 5 - Evidence quality (share of a source's claims citing a specific locus)\n")
    rows = []
    for s in ALL_SOURCES:
        sc = [results[p]["scores"][s] for p in ids]
        rows.append([LABELS[s],
                     _pct(_mean([x["evidence_specific"] for x in sc])),
                     _pct(_mean([x["evidence_specific_shared"] for x in sc])),
                     _pct(_mean([x["evidence_specific_alone"] for x in sc])),
                     fmt(_mean([x["alone"] for x in sc]), 1)])
    hum_ev, hum_ev_sh, hum_ev_al = [], [], []
    for p in ids:
        for r in results[p]["claims"]:
            e = r["by_source"].get("human")
            if not e:
                continue
            hit = e["best_evidence"] == "specific"
            hum_ev.append(hit)
            (hum_ev_sh if len(r["sources"]) > 1 else hum_ev_al).append(hit)
    rows.append([LABELS["human"], _pct(_mean([float(x) for x in hum_ev])),
                 _pct(_mean([float(x) for x in hum_ev_sh])),
                 _pct(_mean([float(x) for x in hum_ev_al])),
                 fmt(len(hum_ev_al) / len(ids), 1)])
    L.append(table(["Source", "All its claims", "Claims humans also make",
                    "Claims it makes alone", "Alone claims/paper"], rows))
    L.append("\n*The gap between the last two columns is the interesting one: a system whose "
             "corroborated claims cite specific evidence but whose solo claims do not is "
             "speculating exactly where nothing checks it.*")

    # --- the overview grid, split on the real ICLR decision ---------------
    groups = [("Reject", "Rejected by ICLR"), ("Accept", "Accepted by ICLR")]
    grid_rows, pooled = [], {}
    for dec, label in groups:
        items = [(p, claim_venn.region_counts(results[p]["claims"])) for p in ids
                 if data["human"][p]["decision"] == dec]
        grid_rows.append((label, items))
        pooled[dec] = Counter()
        for _pid, c in items:
            pooled[dec].update(c)
    if chart_dir is not None and grid_rows and all(r[1] for r in grid_rows):
        if claim_venn.render_grid(grid_rows, chart_dir / "all_papers.png"):
            L.append("\n\n## Every paper at a glance, split by the real ICLR decision\n")
            L.append(f"![Claim overlap for all {len(ids)} papers]({chart_dir.name}/all_papers.png)\n")
            rows = []
            for key, label in claim_venn.REGIONS:
                cells = [label]
                for dec, _ in groups:
                    tot = sum(pooled[dec].values()) or 1
                    cells.append(f"{_pct(pooled[dec][key] / tot)} ({pooled[dec][key]})")
                rows.append(cells)
            L.append(table(["Region"] + [f"{lab} (pooled)" for _, lab in groups], rows))
            L.append("\n*Claims pooled within each group, so a verbose paper counts for more "
                     "than a terse one; the panels above give the per-paper split. Percentages "
                     "are of that group's claims.*")
            dump["corpus"]["venn_by_decision"] = {d: dict(v) for d, v in pooled.items()}

    # --- per-paper --------------------------------------------------------
    L.append("\n\n# Per-paper analysis\n")
    for p in ids:
        res = results[p]
        h = data["human"][p]
        head = [f"Human {h['overall']:.2f} ({h['decision']})"]
        for s in ALL_SOURCES:
            r = data[s][p]
            head.append(f"{SHORT[s]} {r['overall']:.2f} {r['decision'][0]}"
                        f"{'' if r['decision'] == h['decision'] else ' MISS'}")
        L.append(f"\n## Paper {p}\n")
        L.append(" | ".join(head) + "\n")

        rows = []
        for s in ALL_SOURCES:
            sc = res["scores"][s]
            rows.append([LABELS[s], str(sc["n_args"]), f"{sc['matched']}/{sc['n_human_args']}",
                         _pct(sc["recall"]), _pct(sc["weighted_recall"]), _pct(sc["precision"]),
                         fmt(sc["f1"]), str(sc["conflicts"]), str(sc["alone"]),
                         _pct(sc["evidence_specific"]), fmt(sc["agreement"])])
        L.append(table(["System", "Claims", "Matched", "Recall", "w-Recall", "Precision",
                        "F1", "Conflicts", "Alone", "Evidence", "Agreement"], rows))

        # Venn of who asserts what. The region table repeats the numbers in text: one
        # palette slot warns on contrast against the surface, and the relief rule makes
        # a table view mandatory when it does — it also keeps the section readable
        # wherever images do not render.
        regions = regions_by_paper[p]
        n_claims = sum(regions.values()) or 1
        if chart_dir is not None and claim_venn.render(p, regions, chart_dir / f"{p}.png",
                                                       topics=topics_by_paper[p]):
            L.append(f"\n![Claim overlap, paper {p}]({chart_dir.name}/{p}.png)\n")
        L.append(table(["Region", "Claims", "% of paper"],
                       [[label, str(regions[key]), _pct(regions[key] / n_claims)]
                        for key, label in claim_venn.REGIONS]))
        dump.setdefault("venn_regions", {})[p] = regions

        # Topic mix: which subjects this paper's claims are about, per source. The
        # corpus-level topic analysis lives in claim_topics.py; per paper there are only
        # ~3 claims per topic, so this is a profile, not a ranking to draw conclusions from.
        mix = {k: Counter() for k in KEYS}
        for r in res["claims"]:
            for k in r["sources"]:
                mix[k][r["topic"]] += 1
        seen_topics = [t for t in TOPICS if any(mix[k][t] for k in KEYS)]
        if seen_topics:
            L.append("")
            L.append(table(["Topic"] + [SHORT[k] for k in KEYS] + ["Claims"],
                           [[t] + [str(mix[k][t]) or "." for k in KEYS]
                            + [str(sum(1 for r in res["claims"] if r["topic"] == t))]
                            for t in seen_topics]))
            dump["per_paper"].setdefault(p, {})["topic_mix"] = {
                k: dict(v) for k, v in mix.items()}

        pri = {"conflict": 0, "unanimous": 1, "human-only": 2, "systems-only": 3}
        srows = sorted(res["claims"],
                       key=lambda r: (pri.get(r["verdict"], 4), -r["n_systems"],
                                      r["topic"], r["claim"].lower()))
        L.append("")
        L.append(table(["Claim", "Topic"] + [SHORT[k] for k in KEYS] + ["Verdict"],
                       [[f"[{r['direction']}] " + r["claim"].replace("|", "/"), r["topic"]]
                        + [_cell(r, k) for k in KEYS]
                        + [r["verdict"].replace("ai_scientist", "AI-S")
                             .replace("deepreview", "DR").replace("reva", "REva")
                             .replace("our_pipeline", "Ours")]
                        for r in srows]))
        notes = []
        if res.get("non_claims"):
            by_src = Counter(claims_of[p][e]["source"] for e in res["non_claims"]
                             if e in claims_of[p])
            notes.append(f"{len(res['non_claims'])} excerpts set aside as non-claims ("
                         + ", ".join(f"{SHORT[k]} {n}" for k, n in by_src.items()) + ")")
        if p in dropped and dropped[p]:
            notes.append("excerpt cap applied: "
                         + ", ".join(f"{SHORT[k]} -{n}" for k, n in dropped[p].items()))
        if notes:
            L.append("\n*" + "; ".join(notes) + ".*")
        dump["per_paper"][p] = {
            "scores": res["scores"],
            "partition": dict(res["partition"]),
            "non_claims": res.get("non_claims", []),
            "claims": [{"claim": r["claim"], "direction": r["direction"], "topic": r["topic"],
                        "verdict": r["verdict"], "sources": r["sources"],
                        "n_systems": r["n_systems"], "conflict": r["conflict"],
                        "by_source": {k: {"stance": v["stance"], "weight": v["weight"],
                                          "evidence": v["best_evidence"], "excerpts": v["texts"]}
                                      for k, v in r["by_source"].items()}}
                       for r in srows],
        }

    # --- headline ---------------------------------------------------------
    sc = dump["corpus"]["scorecard"]
    best_r = max(ALL_SOURCES, key=lambda s: sc[s]["recall"] or 0)
    best_p = max(ALL_SOURCES, key=lambda s: sc[s]["precision"] or 0)
    best_f = max(ALL_SOURCES, key=lambda s: sc[s]["f1"] or 0)
    hum_only = total.get("human-only", 0)
    L.append("\n\n## Headline\n")
    L.append(f"- **Best coverage of the human claims** is {LABELS[best_r]} at "
             f"{_pct(sc[best_r]['recall'])} recall ({_pct(sc[best_r]['weighted_recall'])} "
             f"consensus-weighted); best precision is {LABELS[best_p]} at "
             f"{_pct(sc[best_p]['precision'])}, best F1 {LABELS[best_f]} at {sc[best_f]['f1']:.2f}.")
    L.append(f"- **{_pct(hum_only / n_all, 1)} of all claims are human-only** "
             f"({hum_only} of {n_all}) - claims every one of the four systems missed.")
    L.append(f"- **{total.get('unanimous', 0)} human claims ({_pct(total.get('unanimous', 0) / n_all, 1)}) "
             f"are corroborated** by at least one system, of which {backing.get(len(ALL_SOURCES), 0)} "
             "are backed by all four.")
    L.append(f"- **{sum(1 for _ in dump['corpus']['conflicts'])} conflicts** - claims where "
             "sources take opposite sides of the same point (Table 4).")
    L.append("- **Each system's solo output dominates its own review**: "
             + ", ".join(f"{LABELS[s]} {sc[s]['alone']:.1f} of {sc[s]['n_args']:.1f} claims/paper "
                         f"unshared with humans" for s in ALL_SOURCES) + ".")

    return "\n".join(L) + "\n", dump


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--papers", type=str, default=None, help="Comma-separated paper ids.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4, help="Concurrent DeepSeek calls.")
    ap.add_argument("--force-rerun", action="store_true", help="Ignore the cache and re-ask.")
    ap.add_argument("--report-only", action="store_true",
                    help="Rebuild the report from the cache alone; never call the LLM. "
                         "Papers with no usable cache entry are skipped.")
    ap.add_argument("--vendor", type=str, default=None, help="LLM vendor (default DeepSeek).")
    ap.add_argument("--api", type=str, default=None, help="API key override.")
    ap.add_argument("--our-pipeline", type=Path, default=OUR_PIPELINE_FILE,
                    help="This repo's Stage-9b dimension scores (7 x {rationale, score} per paper).")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--no-charts", action="store_true",
                    help="Skip the per-paper Venn images (the region tables stay).")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data = load_all()
    data[OUR] = load_our_pipeline(args.our_pipeline)
    ids = sorted(set(data["human"]) & set.intersection(*(set(data[s]) for s in ALL_SOURCES)), key=int)
    if args.papers:
        want = {p.strip() for p in args.papers.split(",")}
        ids = [p for p in ids if p in want]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise SystemExit("no papers with output from all four systems and ground truth")

    excerpts_by_paper, dropped = {}, {}
    for pid in ids:
        excerpts_by_paper[pid], d = paper_excerpts(data, pid)
        if d:
            dropped[pid] = d

    # Work out what the cache already answers before building a client: a report rebuild
    # should not need an API key, let alone a round trip.
    stale = [] if args.force_rerun else [
        pid for pid in ids if read_cache(pid, excerpts_by_paper[pid]) is None]
    if args.force_rerun:
        stale = list(ids)
    logger.info("%d papers: %d served from cache, %d need the LLM",
                len(ids), len(ids) - len(stale), len(stale))
    if stale and args.report_only:
        logger.warning("--report-only: skipping %d uncached paper(s): %s",
                       len(stale), ", ".join(stale))
        ids = [pid for pid in ids if pid not in set(stale)]
        if not ids:
            raise SystemExit("--report-only, but no paper has a usable cache entry")

    client = None
    if stale and not args.report_only:
        client, _ = setup_analysis_client(vendor=args.vendor, api_key=args.api)

    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(cluster_paper, client, pid, excerpts_by_paper[pid],
                            args.force_rerun): pid for pid in ids}
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                claims, non = fut.result()
            except Exception as exc:  # one bad paper must not lose the other 20
                logger.error("paper %s failed: %s", pid, exc)
                continue
            results[pid] = analyse_paper(pid, excerpts_by_paper[pid], claims, non)
            if pid in set(stale):
                logger.info("paper %s: %d excerpts -> %d claims (+%d set aside)", pid,
                            len(excerpts_by_paper[pid]), len(claims), len(non))

    if not results:
        raise SystemExit("no papers analysed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report, dump = build_report(data, results, dropped, excerpts_by_paper,
                                chart_dir=None if args.no_charts
                                else args.output_dir / "claim_venn")
    (args.output_dir / "argument_alignment.md").write_text(report)
    (args.output_dir / "argument_alignment.json").write_text(json.dumps(dump, indent=2))
    print(report)
    print(f"\n[written] {args.output_dir/'argument_alignment.md'}"
          f"\n[written] {args.output_dir/'argument_alignment.json'}")


if __name__ == "__main__":
    main()
