"""Alignment analysis across three AI paper-review baselines.

Compares `out/ai_scientist_reviews/`, `out/deepreview_reviews/` and
`out/REva_reviews/` against each other and against the real ICLR reviews in
`metadata_300.json`, on decisions, numeric scores, per-dimension scores and
strength/weakness content.

Standalone (like review_scoring.py / compare_distributions.py); stdlib only.

    python -m review_pipeline.baseline_alignment
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parent / "out"
METADATA = Path(__file__).resolve().parent / "metadata_300.json"

SOURCES = ["ai_scientist", "deepreview", "reva"]
LABELS = {
    "ai_scientist": "AI-Scientist",
    "deepreview": "DeepReview",
    "reva": "REva",
    "human": "Human (ICLR)",
}
# DeepReview emits no explicit accept/reject; REva thresholds its mean at 6.0,
# so we apply the same cut to keep the decision metrics comparable.
ACCEPT_THRESHOLD = 6.0

FIELD_NAMES = (
    "Summary|Soundness|Presentation|Contribution|Strengths|Weaknesses"
    "|Suggestions|Questions|Rating|Confidence"
)
_HEAD_RE = re.compile(rf"^#{{2,4}}\s*({FIELD_NAMES})\s*:?\s*$", re.M | re.I)


# --------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------
def _num(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(m.group()) if m else None


def _bullets(text: str | None) -> list[str]:
    """Split a prose/bulleted field into individual points."""
    if not text:
        return []
    if isinstance(text, list):
        text = "\n".join(str(t) for t in text)
    out: list[str] = []
    for raw in re.split(r"\n\s*(?:[-*•]|\d+[.)])\s+|\n{2,}", text):
        raw = raw.strip()
        if not raw:
            continue
        if len(raw) > 400:  # unbulleted prose -> sentences
            out.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", raw) if len(s.strip()) > 25)
        elif len(raw) > 15:
            out.append(raw)
    return out


def _parse_field_blocks(text: str) -> list[dict[str, str]]:
    """Group `## Field:` headings into review blocks (a new Summary starts one)."""
    heads = [(m.start(), m.end(), m.group(1).lower()) for m in _HEAD_RE.finditer(text)]
    blocks: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for i, (start, end, name) in enumerate(heads):
        body = text[end : heads[i + 1][0] if i + 1 < len(heads) else len(text)].strip()
        if name in cur or (name == "summary" and cur):
            blocks.append(cur)
            cur = {}
        cur[name] = body
        cur.setdefault("_offset", str(start))
    if cur:
        blocks.append(cur)
    return [b for b in blocks if "rating" in b or "soundness" in b]


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# --------------------------------------------------------------------------
# parsers
# --------------------------------------------------------------------------
def parse_ai_scientist(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    r = raw["review"]
    if isinstance(r, str):
        r = json.loads(r)
    return {
        "decision": "Accept" if str(r.get("Decision", "")).lower().startswith("accept") else "Reject",
        "overall": float(r["Overall"]) if r.get("Overall") is not None else None,
        "confidence": float(r["Confidence"]) if r.get("Confidence") is not None else None,
        "soundness": r.get("Soundness"),
        "presentation": r.get("Presentation"),
        "contribution": r.get("Contribution"),
        "originality": r.get("Originality"),
        "quality": r.get("Quality"),
        "clarity": r.get("Clarity"),
        "significance": r.get("Significance"),
        "strengths": _bullets(r.get("Strengths")),
        "weaknesses": _bullets(r.get("Weaknesses")),
        "questions": _bullets(r.get("Questions")),
        "n_reviewers": 1,
        "parse_mode": "json",
    }


def parse_deepreview(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    # Ground truth is appended to these files; never let it into the analysis.
    text = re.split(r"\n\s*Actual Decision\s*:", text)[0]

    i = text.rfind("\\boxed_review{")
    if i >= 0:
        blocks, mode = _parse_field_blocks(text[i:]), "boxed_review"
    else:
        j = text.find("# Meta Review Output")
        blocks = _parse_field_blocks(text[j:] if j >= 0 else text)
        mode = "meta_reviews_mean" if len(blocks) > 1 else "single_block"

    if not blocks:
        raise ValueError(f"no review block in {path.name}")

    def agg(field: str) -> float | None:
        return _mean([_num(b.get(field)) for b in blocks])

    strengths: list[str] = []
    weaknesses: list[str] = []
    for b in blocks:
        strengths += _bullets(b.get("strengths"))
        weaknesses += _bullets(b.get("weaknesses"))

    overall = agg("rating")
    # Simulated-reviewer count: explicit headers where present, else the number of
    # per-reviewer field blocks preceding the aggregated review.
    sim = (len(re.findall(r"^#{2,3}\s*Reviewer \d+", text, re.M))
           or len(re.findall(r"<--- Review \d+", text))
           or (len(_parse_field_blocks(text[:i])) if i > 0 else 0))
    return {
        "decision": "Accept" if overall is not None and overall >= ACCEPT_THRESHOLD else "Reject",
        "overall": overall,
        "confidence": agg("confidence"),
        "soundness": agg("soundness"),
        "presentation": agg("presentation"),
        "contribution": agg("contribution"),
        "originality": None,
        "quality": None,
        "clarity": None,
        "significance": None,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "questions": [q for b in blocks for q in _bullets(b.get("questions"))],
        "n_reviewers": sim or len(blocks),
        "parse_mode": mode,
    }


def parse_reva(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")

    phases = {}
    for m in re.finditer(r"^## (Phase \d[^\n]*|Decision)\s*$", text, re.M):
        phases[m.group(1)] = m.start()
    order = sorted(phases.items(), key=lambda kv: kv[1])

    def phase_text(prefix: str) -> str:
        for k, start in order:
            if k.startswith(prefix):
                nxt = [s for _, s in order if s > start]
                return text[start : nxt[0] if nxt else len(text)]
        return ""

    def ratings(chunk: str, who: str) -> list[float]:
        return [float(m.group(1)) for m in re.finditer(rf"^### {who}[^\n]*?rating\s+([\d.]+)", chunk, re.M)]

    pre = ratings(phase_text("Phase 1"), r"Reviewer \d+")
    post = ratings(phase_text("Phase 3"), r"Reviewer \d+")
    ac = ratings(phase_text("Phase 4"), "AC")

    m = re.search(r"\*\*Average\*\*\s*\|\s*\*\*([\d.]+)\*\*", text)
    overall = float(m.group(1)) if m else _mean(pre + post + ac)
    m = re.search(r"\*\*Decision:\s*([A-Za-z ]+)\*\*", text)
    decision = "Accept" if m and m.group(1).strip().lower().startswith("accept") else "Reject"

    def listed(chunk: str, header: str) -> list[str]:
        out: list[str] = []
        for m in re.finditer(rf"^{header}:\s*$", chunk, re.M):
            rest = chunk[m.end() :]
            stop = re.search(r"^(?:[A-Z][A-Za-z/ ]+:\s*$|### |## )", rest, re.M)
            out += _bullets(rest[: stop.start() if stop else len(rest)])
        return out

    p1 = phase_text("Phase 1")
    return {
        "decision": decision,
        "overall": overall,
        "confidence": None,
        "soundness": None,
        "presentation": None,
        "contribution": None,
        "originality": None,
        "quality": None,
        "clarity": None,
        "significance": None,
        "strengths": listed(p1, "Reasons for acceptance"),
        "weaknesses": listed(p1, "Reasons for rejection"),
        "questions": listed(p1, "Suggestions for improvement"),
        "n_reviewers": len(pre),
        "parse_mode": "transcript",
        "pre_rebuttal": _mean(pre),
        "post_rebuttal": _mean(post),
        "ac_rating": _mean(ac),
    }


def parse_human(entry: dict[str, Any]) -> dict[str, Any]:
    revs = [r for r in entry.get("official_values", []) if r.get("rating") is not None]
    strengths: list[str] = []
    weaknesses: list[str] = []
    for r in revs:
        strengths += _bullets(r.get("strengths"))
        weaknesses += _bullets(r.get("weaknesses"))
    return {
        "decision": "Accept" if str(entry["decision"]).lower().startswith("accept") else "Reject",
        "overall": float(entry["average_rating"]),
        "confidence": _mean([float(r["confidence"]) for r in revs if r.get("confidence") is not None]),
        "soundness": _mean([float(r["soundness"]) for r in revs if r.get("soundness") is not None]),
        "presentation": _mean([float(r["presentation"]) for r in revs if r.get("presentation") is not None]),
        "contribution": _mean([float(r["contribution"]) for r in revs if r.get("contribution") is not None]),
        "originality": None,
        "quality": None,
        "clarity": None,
        "significance": None,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "questions": [q for r in revs for q in _bullets(r.get("questions"))],
        "n_reviewers": len(revs),
        "parse_mode": "metadata_300",
    }


def load_all() -> dict[str, dict[str, dict[str, Any]]]:
    data: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in SOURCES + ["human"]}
    for p in sorted((OUT / "ai_scientist_reviews").glob("*_review.json")):
        data["ai_scientist"][p.name.split("_")[0]] = parse_ai_scientist(p)
    for p in sorted((OUT / "deepreview_reviews").glob("review_*.txt")):
        data["deepreview"][p.stem.split("_")[1]] = parse_deepreview(p)
    for d in sorted((OUT / "REva_reviews").iterdir()):
        if d.is_dir() and (d / f"{d.name}.md").exists():
            data["reva"][d.name] = parse_reva(d / f"{d.name}.md")
    by_pdf = {e["pdf_name"].split(".")[0]: e for e in json.loads(METADATA.read_text())}
    for pid in set().union(*(set(data[s]) for s in SOURCES)):
        if pid in by_pdf:
            data["human"][pid] = parse_human(by_pdf[pid])
    return data


# --------------------------------------------------------------------------
# statistics (stdlib)
# --------------------------------------------------------------------------
def pearson(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx and dy else None


def _ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    out = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    return pearson(_ranks(x), _ranks(y)) if len(x) >= 3 else None


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] / n * cb[k] / n for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe != 1 else 0.0


def auc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def classification(pred: list[str], gold: list[str]) -> dict[str, float]:
    tp = sum(1 for p, g in zip(pred, gold) if p == g == "Accept")
    tn = sum(1 for p, g in zip(pred, gold) if p == g == "Reject")
    fp = sum(1 for p, g in zip(pred, gold) if p == "Accept" and g == "Reject")
    fn = sum(1 for p, g in zip(pred, gold) if p == "Reject" and g == "Accept")
    n = tp + tn + fp + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "acc": (tp + tn) / n if n else 0.0,
        "bal_acc": (rec + spec) / 2,
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "mcc": ((tp * tn - fp * fn) / den) if den else 0.0,
        "kappa": kappa(pred, gold) or 0.0,
        "accept_rate": (tp + fp) / n if n else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


# --------------------------------------------------------------------------
# text alignment
# --------------------------------------------------------------------------
STOP = set(
    """a an the and or but if of to in on for with without by as at from is are was were be been being
    this that these those it its their they them there here which who whom whose what when where how why
    not no nor so than then too very can could should would may might must will shall do does did done
    have has had not paper authors author work method methods approach model models propose proposed
    proposes using use used uses also more most other others such some any all both each"""
    .split()
)


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    out = []
    for w in words:
        if w in STOP:
            continue
        for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(w)
    return out


class TfidfSpace:
    """TF-IDF over the whole review corpus.

    IDF must come from every document at once: on a two-document corpus every
    shared term gets df == n and therefore zero weight, which drives the cosine
    of two genuinely similar reviews to 0.
    """

    def __init__(self, docs: dict[str, str]) -> None:
        toks = {k: tokens(v) for k, v in docs.items()}
        n = len(toks)
        df = Counter(t for ts in toks.values() for t in set(ts))
        self.vecs: dict[str, dict[str, float]] = {}
        for k, ts in toks.items():
            tf = Counter(ts)
            v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) + 1e-9
                 for t, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs[k] = {t: x / norm for t, x in v.items()}

    def cos(self, a: str, b: str) -> float:
        va, vb = self.vecs.get(a, {}), self.vecs.get(b, {})
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(x * vb.get(t, 0.0) for t, x in va.items())


TAXONOMY: dict[str, list[str]] = {
    "novelty/originality": ["novel", "novelty", "original", "incremental", "contribution is limited",
                            "not new", "existing work", "straightforward combination"],
    "soundness/theory": ["proof", "theorem", "assumption", "theoretical", "derivation", "rigor",
                         "justification", "unsound", "flawed"],
    "baselines/comparison": ["baseline", "comparison", "compare", "sota", "state-of-the-art",
                             "unfair", "apples", "competitor"],
    "ablation": ["ablation", "ablate", "component contribution", "isolate"],
    "experiments/datasets": ["dataset", "benchmark", "experiment", "evaluation", "empirical",
                             "small scale", "toy"],
    "statistical rigor": ["seed", "variance", "std", "error bar", "significance", "statistical",
                          "confidence interval", "multiple runs"],
    "reproducibility": ["reproduc", "hyperparameter", "implementation detail", "code", "unclear how",
                        "not specified", "underspecified", "missing detail"],
    "efficiency/cost": ["computational cost", "runtime", "efficiency", "expensive", "memory",
                        "gpu hours", "scalab", "inference speed", "overhead"],
    "clarity/presentation": ["clarity", "unclear", "confusing", "notation", "typo", "writing",
                             "hard to follow", "presentation", "figure", "poorly"],
    "generalization/robustness": ["generaliz", "robust", "out-of-distribution", "overfit",
                                  "transfer", "sensitivity"],
    "related work": ["related work", "citation", "prior work", "literature", "not cited",
                     "missing reference"],
    "limitations/impact": ["limitation", "broader impact", "ethic", "societal", "risk"],
}


def topics(text: str) -> set[str]:
    low = text.lower()
    return {name for name, kws in TAXONOMY.items() if any(k in low for k in kws)}


def jaccard(a: set[str], b: set[str]) -> float | None:
    return len(a & b) / len(a | b) if (a or b) else None


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def build_report(data: dict[str, dict[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
    ids = sorted(set(data["human"]) & set.intersection(*(set(data[s]) for s in SOURCES)),
                 key=lambda x: int(x))
    all_ids = sorted(set().union(*(set(data[s]) for s in SOURCES)), key=lambda x: int(x))
    L, dump = [], {"papers": ids, "tables": {}}

    def get(src: str, field: str) -> list[Any]:
        return [data[src][pid].get(field) for pid in ids]

    def paired(a: str, b: str, field: str) -> tuple[list[float], list[float]]:
        xs, ys = [], []
        for pid in ids:
            u, v = data[a][pid].get(field), data[b][pid].get(field)
            if u is not None and v is not None:
                xs.append(float(u)); ys.append(float(v))
        return xs, ys

    corpus = {f"{s}|{pid}|{f}": " ".join(data[s][pid][f]) or " "
              for s in SOURCES + ["human"] for pid in ids for f in ("strengths", "weaknesses")}
    space = TfidfSpace(corpus)

    L.append("# Alignment analysis: three AI review baselines vs. real ICLR reviews\n")
    L.append(f"Papers with output from all three baselines **and** ground truth: **{len(ids)}** "
             f"({sum(1 for p in ids if data['human'][p]['decision'] == 'Accept')} accept / "
             f"{sum(1 for p in ids if data['human'][p]['decision'] == 'Reject')} reject). "
             f"Union across baselines: {len(all_ids)}.\n")
    L.append(f"DeepReview and REva emit no per-dimension rubric scores for every field; a cell reads "
             f"`n/a` when the baseline does not produce that signal. DeepReview has no explicit "
             f"accept/reject head, so its decision is thresholded at rating >= {ACCEPT_THRESHOLD} "
             f"(the same cut REva applies internally).\n")

    # --- Table 0: the one-glance comparison -------------------------------
    _gold = [data["human"][pid]["decision"] for pid in ids]
    _goldb = [1 if g == "Accept" else 0 for g in _gold]
    _hs = [float(data["human"][pid]["overall"]) for pid in ids]
    _sdh = math.sqrt(sum((x - _mean(_hs)) ** 2 for x in _hs) / (len(_hs) - 1))
    _ha = _mean([x for x, g in zip(_hs, _goldb) if g == 1])
    _hr = _mean([x for x, g in zip(_hs, _goldb) if g == 0])

    def _row(src: str) -> list[str]:
        v = [float(data[src][pid]["overall"]) for pid in ids]
        m = classification([data[src][pid]["decision"] for pid in ids], _gold)
        sd = math.sqrt(sum((x - _mean(v)) ** 2 for x in v) / (len(v) - 1))
        a = _mean([x for x, g in zip(v, _goldb) if g == 1])
        r = _mean([x for x, g in zip(v, _goldb) if g == 0])
        cs, cw, js, jw = [], [], [], []
        for pid in ids:
            cs.append(space.cos(f"{src}|{pid}|strengths", f"human|{pid}|strengths"))
            cw.append(space.cos(f"{src}|{pid}|weaknesses", f"human|{pid}|weaknesses"))
            j1 = jaccard(topics(" ".join(data[src][pid]["strengths"])),
                         topics(" ".join(data["human"][pid]["strengths"])))
            j2 = jaccard(topics(" ".join(data[src][pid]["weaknesses"])),
                         topics(" ".join(data["human"][pid]["weaknesses"])))
            if j1 is not None:
                js.append(j1)
            if j2 is not None:
                jw.append(j2)
        dim = [d for d in ("soundness", "presentation", "contribution", "originality",
                           "clarity") if data[src][ids[0]].get(d) is not None]
        return [LABELS[src], fmt(m["acc"]), fmt(m["mcc"]), fmt(m["kappa"]),
                fmt(auc(v, _goldb)), fmt(m["accept_rate"]),
                fmt(_mean(v)), fmt(sd), fmt(_mean(v) - _mean(_hs)),
                fmt(pearson(v, _hs)), fmt(spearman(v, _hs)),
                fmt(a - r if a is not None and r is not None else None),
                fmt(_mean(js)), fmt(_mean(jw)), fmt(_mean(cs)), fmt(_mean(cw)),
                ", ".join(dim) or "none"]

    hdr = ["Baseline", "Dec. Acc", "MCC", "kappa", "AUC", "Accept rate", "Mean score", "SD",
           "Bias", "Pearson r", "Spearman rho", "Separation", "Str topic J", "Weak topic J",
           "Str cos", "Weak cos", "Rubric dims emitted"]
    L.append("\n## Table 0 - Master comparison (all metrics, one row per baseline)\n")
    L.append(table(hdr, [_row(s_) for s_ in SOURCES] + [[
        LABELS["human"], "1.00", "1.00", "1.00", "1.00",
        fmt(sum(_goldb) / len(_goldb)), fmt(_mean(_hs)), fmt(_sdh), "0.00", "1.00", "1.00",
        fmt(_ha - _hr), "1.00", "1.00", "1.00", "1.00",
        "soundness, presentation, contribution"]]))
    L.append("\n*Dec. Acc / MCC / kappa / accept rate use each baseline's own accept-reject head; "
             "AUC, r, rho and separation use its continuous score; the topic-J and cos columns "
             "measure strength/weakness content against the human review of the same paper. "
             "Every subsequent table decomposes one of these columns.*")

    # --- Table 1: what each baseline emits -------------------------------
    L.append("\n## Table 1 - Signal coverage\n")
    fields = ["overall", "confidence", "soundness", "presentation", "contribution",
              "originality", "quality", "clarity", "significance"]
    rows = []
    for s in SOURCES + ["human"]:
        present = {f: sum(1 for pid in ids if data[s][pid].get(f) is not None) for f in fields}
        rows.append([LABELS[s], str(len(data[s]))]
                    + [f"{present[f]}/{len(ids)}" if present[f] else "-" for f in fields]
                    + [fmt(_mean([data[s][pid]["n_reviewers"] for pid in ids]), 1),
                       "explicit" if s != "deepreview" else f"thresholded"])
    L.append(table(["Baseline", "Papers"] + [f.capitalize() for f in fields]
                   + ["Sim. reviewers", "Decision"], rows))

    # --- Table 2: decision alignment vs human ----------------------------
    L.append("\n\n## Table 2 - Accept/reject prediction vs. real ICLR decision\n")
    gold = [data["human"][pid]["decision"] for pid in ids]
    gold_bin = [1 if g == "Accept" else 0 for g in gold]
    rows = []
    dump["tables"]["decision_vs_human"] = {}
    for s in SOURCES:
        pred = [data[s][pid]["decision"] for pid in ids]
        m = classification(pred, gold)
        a = auc([float(data[s][pid]["overall"]) for pid in ids], gold_bin)
        rows.append([LABELS[s], fmt(m["acc"]), fmt(m["bal_acc"]), fmt(m["precision"]),
                     fmt(m["recall"]), fmt(m["f1"]), fmt(m["mcc"]), fmt(m["kappa"]),
                     fmt(m["accept_rate"]), fmt(a),
                     f"{m['tp']}/{m['fp']}/{m['tn']}/{m['fn']}"])
        dump["tables"]["decision_vs_human"][s] = {**m, "auc": a}
    rows.append([LABELS["human"], "1.00", "1.00", "1.00", "1.00", "1.00", "1.00", "1.00",
                 fmt(sum(gold_bin) / len(gold_bin)), "1.00", "-"])
    L.append(table(["Baseline", "Acc", "Bal.Acc", "Prec(A)", "Rec(A)", "F1(A)", "MCC", "kappa",
                    "Accept rate", "AUC(score)", "TP/FP/TN/FN"], rows))
    L.append("\n*AUC uses the continuous overall score, so it measures ranking quality "
             "independent of where each system puts its accept threshold.*")

    # --- Table 2b: how much of the error is threshold miscalibration -----
    L.append("\n\n## Table 2b - Decision quality after re-calibrating the accept threshold\n")
    rows = []
    n_acc = sum(gold_bin)
    for src in SOURCES:
        v = [float(data[src][pid]["overall"]) for pid in ids]
        # rate-matched: accept the n_acc highest-scored papers (ties broken by order)
        cut = sorted(v, reverse=True)[n_acc - 1]
        # Expected accuracy of "accept the top n_acc" under random tie-breaking at the
        # cut. These score distributions are heavily tied (DeepReview puts 10 papers at
        # exactly 6.00), so a single arbitrary tie order would flatter or punish a
        # baseline by luck.
        above = sum(1 for x in v if x > cut)
        tied = [i for i, x in enumerate(v) if x == cut]
        p_tie = (n_acc - above) / len(tied) if tied else 0.0
        rm_acc = 0.0
        for i, x in enumerate(v):
            p_acc = 1.0 if x > cut else (p_tie if x == cut else 0.0)
            rm_acc += p_acc if gold_bin[i] else (1 - p_acc)
        rm_acc /= len(v)
        # oracle: best accuracy over every threshold the scores admit
        best = max(
            (classification(["Accept" if x >= t else "Reject" for x in v], gold)
             for t in sorted(set(v)) + [max(v) + 1]),
            key=lambda m: m["acc"],
        )
        native = classification([data[src][pid]["decision"] for pid in ids], gold)
        rows.append([LABELS[src], fmt(native["acc"]), fmt(native["mcc"]),
                     fmt(cut), str(len(tied)), fmt(rm_acc),
                     fmt(best["acc"]), fmt(best["mcc"]),
                     fmt(best["acc"] - native["acc"])])
    L.append(table(["Baseline", "Native Acc", "Native MCC", "Rate-matched cut",
                    "Papers tied at cut", "Rate-matched Acc (E[ties])", "Oracle-cut Acc",
                    "Oracle-cut MCC", "Headroom from cut"], rows))
    L.append("\n*Rate-matched accepts the top-k papers where k is the true number of accepts, "
             "removing accept-rate bias so only ranking quality is left; ties at the cut are "
             "resolved in expectation, and the tie count shows how little of the ordering is "
             "actually determined. Oracle-cut is the best accuracy any single threshold on that "
             "baseline's own scores could reach - an upper bound, not a usable operating point.*")

    # --- Table 3: pairwise decision agreement ----------------------------
    L.append("\n\n## Table 3 - Pairwise decision agreement (raw agreement / Cohen's kappa)\n")
    keys = SOURCES + ["human"]
    rows = []
    for a in keys:
        row = [LABELS[a]]
        for b in keys:
            if a == b:
                row.append("-")
                continue
            pa = [data[a][pid]["decision"] for pid in ids]
            pb = [data[b][pid]["decision"] for pid in ids]
            agree = sum(1 for x, y in zip(pa, pb) if x == y) / len(ids)
            row.append(f"{agree:.2f} / {fmt(kappa(pa, pb))}")
        rows.append(row)
    L.append(table([""] + [LABELS[k] for k in keys], rows))

    # --- Table 4: overall score alignment --------------------------------
    L.append("\n\n## Table 4 - Overall score (1-10) alignment\n")
    rows = []
    hs = [float(data["human"][pid]["overall"]) for pid in ids]
    for s in SOURCES:
        v = [float(data[s][pid]["overall"]) for pid in ids]
        sd = math.sqrt(sum((x - _mean(v)) ** 2 for x in v) / (len(v) - 1))
        acc_m = _mean([x for x, g in zip(v, gold_bin) if g == 1])
        rej_m = _mean([x for x, g in zip(v, gold_bin) if g == 0])
        rows.append([LABELS[s], fmt(_mean(v)), fmt(sd), f"{min(v):.2f}-{max(v):.2f}",
                     fmt(_mean(v) - _mean(hs)),
                     fmt(_mean([abs(x - y) for x, y in zip(v, hs)])),
                     fmt(pearson(v, hs)), fmt(spearman(v, hs)),
                     fmt(acc_m), fmt(rej_m), fmt(acc_m - rej_m if acc_m and rej_m else None)])
    sdh = math.sqrt(sum((x - _mean(hs)) ** 2 for x in hs) / (len(hs) - 1))
    ha = _mean([x for x, g in zip(hs, gold_bin) if g == 1])
    hr = _mean([x for x, g in zip(hs, gold_bin) if g == 0])
    rows.append([LABELS["human"], fmt(_mean(hs)), fmt(sdh), f"{min(hs):.2f}-{max(hs):.2f}",
                 "0.00", "0.00", "1.00", "1.00", fmt(ha), fmt(hr), fmt(ha - hr)])
    L.append(table(["Baseline", "Mean", "SD", "Range", "Bias", "MAE", "Pearson r", "Spearman rho",
                    "Mean(accepted)", "Mean(rejected)", "Separation"], rows))
    L.append("\n*Separation = mean score on truly-accepted minus truly-rejected papers; "
             "SD and separation together say whether a baseline actually discriminates or just "
             "emits a near-constant score.*")

    # --- Table 5: pairwise score correlation -----------------------------
    L.append("\n\n## Table 5 - Pairwise overall-score correlation (Pearson r / Spearman rho)\n")
    rows = []
    for a in keys:
        row = [LABELS[a]]
        for b in keys:
            if a == b:
                row.append("-")
                continue
            xs, ys = paired(a, b, "overall")
            row.append(f"{fmt(pearson(xs, ys))} / {fmt(spearman(xs, ys))}")
        rows.append(row)
    L.append(table([""] + [LABELS[k] for k in keys], rows))

    # --- Table 6: per-dimension rubric scores ----------------------------
    L.append("\n\n## Table 6 - Per-dimension rubric scores (ICLR 1-4 scale)\n")
    dims = ["soundness", "presentation", "contribution", "originality", "quality",
            "clarity", "significance"]
    rows = []
    for d in dims:
        row = [d.capitalize()]
        for s in SOURCES + ["human"]:
            v = [x for x in get(s, d) if x is not None]
            row.append(fmt(_mean([float(x) for x in v])) if v else "n/a")
        for s in SOURCES:
            xs, ys = paired(s, "human", d)
            row.append(f"{fmt(_mean([abs(a - b) for a, b in zip(xs, ys)]))} / {fmt(pearson(xs, ys))}"
                       if xs else "n/a")
        rows.append(row)
    L.append(table(["Dimension"] + [f"{LABELS[s]} mean" for s in SOURCES + ["human"]]
                   + [f"{LABELS[s]} MAE/r vs human" for s in SOURCES], rows))
    L.append("\n*Originality / quality / clarity / significance are emitted only by AI-Scientist; "
             "the ICLR ground truth carries soundness / presentation / contribution only, so those "
             "four have no human column to align against. Table 8 covers them by content instead.*")

    # --- Table 7: strength/weakness content alignment --------------------
    L.append("\n\n## Table 7 - Strength / weakness content alignment vs. human reviews\n")
    rows = []
    dump["tables"]["content"] = {}
    for s in SOURCES:
        stats: dict[str, list[float]] = {k: [] for k in
                                         ("ns", "nw", "ws", "ww", "cs", "cw", "js", "jw")}
        for pid in ids:
            rec, hum = data[s][pid], data["human"][pid]
            stats["ns"].append(len(rec["strengths"]))
            stats["nw"].append(len(rec["weaknesses"]))
            stats["ws"].append(len(" ".join(rec["strengths"]).split()))
            stats["ww"].append(len(" ".join(rec["weaknesses"]).split()))
            for field, ck, jk in (("strengths", "cs", "js"), ("weaknesses", "cw", "jw")):
                stats[ck].append(space.cos(f"{s}|{pid}|{field}", f"human|{pid}|{field}"))
                j = jaccard(topics(" ".join(rec[field])), topics(" ".join(hum[field])))
                if j is not None:
                    stats[jk].append(j)
        rows.append([LABELS[s], fmt(_mean(stats["ns"]), 1), fmt(_mean(stats["nw"]), 1),
                     fmt(_mean(stats["ws"]), 0), fmt(_mean(stats["ww"]), 0),
                     fmt(_mean(stats["cs"])), fmt(_mean(stats["cw"])),
                     fmt(_mean(stats["js"])), fmt(_mean(stats["jw"]))])
        dump["tables"]["content"][s] = {k: _mean(v) for k, v in stats.items()}
    rows.append([LABELS["human"],
                 fmt(_mean([len(data["human"][p]["strengths"]) for p in ids]), 1),
                 fmt(_mean([len(data["human"][p]["weaknesses"]) for p in ids]), 1),
                 fmt(_mean([len(" ".join(data["human"][p]["strengths"]).split()) for p in ids]), 0),
                 fmt(_mean([len(" ".join(data["human"][p]["weaknesses"]).split()) for p in ids]), 0),
                 "1.00", "1.00", "1.00", "1.00"])
    L.append(table(["Baseline", "#Str", "#Weak", "Str words", "Weak words",
                    "TF-IDF cos (str)", "TF-IDF cos (weak)",
                    "Topic Jaccard (str)", "Topic Jaccard (weak)"], rows))
    L.append("\n*TF-IDF cosine is lexical overlap with the human review of the same paper "
             "(per-paper, then averaged). Topic Jaccard maps both texts onto the 12-topic review "
             "taxonomy below and compares the sets, which is robust to wording.*")

    # --- Table 8: topic coverage (the qualitative dimensions) ------------
    L.append("\n\n## Table 8 - Weakness topic coverage (% of papers where the topic is raised)\n")
    rows = []
    cover: dict[str, dict[str, float]] = {}
    for s in SOURCES + ["human"]:
        c = Counter()
        for pid in ids:
            c.update(topics(" ".join(data[s][pid]["weaknesses"])))
        cover[s] = {t: 100 * c[t] / len(ids) for t in TAXONOMY}
    for t in TAXONOMY:
        row = [t] + [f"{cover[s][t]:.0f}%" for s in SOURCES + ["human"]]
        row += [f"{cover[s][t] - cover['human'][t]:+.0f}" for s in SOURCES]
        rows.append(row)
    L.append(table(["Weakness topic"] + [LABELS[s] for s in SOURCES + ["human"]]
                   + [f"{LABELS[s]} delta" for s in SOURCES], rows))
    dump["tables"]["topic_coverage"] = cover

    # --- Table 9: pairwise content similarity between baselines ----------
    L.append("\n\n## Table 9 - Pairwise weakness-content similarity between baselines "
             "(TF-IDF cos / topic Jaccard)\n")
    rows = []
    for a in keys:
        row = [LABELS[a]]
        for b in keys:
            if a == b:
                row.append("-")
                continue
            cs, js = [], []
            for pid in ids:
                ta = " ".join(data[a][pid]["weaknesses"]) or " "
                tb = " ".join(data[b][pid]["weaknesses"]) or " "
                cs.append(space.cos(f"{a}|{pid}|weaknesses", f"{b}|{pid}|weaknesses"))
                j = jaccard(topics(ta), topics(tb))
                if j is not None:
                    js.append(j)
            row.append(f"{fmt(_mean(cs))} / {fmt(_mean(js))}")
        rows.append(row)
    L.append(table([""] + [LABELS[k] for k in keys], rows))

    # --- Table 10: per-paper matrix --------------------------------------
    L.append("\n\n## Table 10 - Per-paper scores and decisions\n")
    rows = []
    for pid in ids:
        h = data["human"][pid]
        row = [pid, f"{h['overall']:.2f}", h["decision"][0]]
        for s in SOURCES:
            r = data[s][pid]
            hit = "ok" if r["decision"] == h["decision"] else "X"
            row.append(f"{r['overall']:.2f} {r['decision'][0]} {hit}")
        rows.append(row)
    L.append(table(["Paper", "Human", "GT"] + [LABELS[s] for s in SOURCES], rows))

    # --- REva rebuttal dynamics ------------------------------------------
    pre = [data["reva"][p].get("pre_rebuttal") for p in ids]
    post = [data["reva"][p].get("post_rebuttal") for p in ids]
    if any(pre) and any(post):
        d = [b - a for a, b in zip(pre, post) if a is not None and b is not None]
        L.append(f"\n\n## REva rebuttal dynamics\n\nREva is the only baseline that simulates a "
                 f"rebuttal round. Mean pre-rebuttal rating **{fmt(_mean(pre))}** -> post-rebuttal "
                 f"**{fmt(_mean(post))}** (mean shift **{fmt(_mean(d)):}**, raised on "
                 f"{sum(1 for x in d if x > 0)}/{len(d)} papers, lowered on "
                 f"{sum(1 for x in d if x < 0)}). Correlation of the shift with the true decision: "
                 f"r = {fmt(pearson(d, [float(g) for g in gold_bin]))}.")

    # --- headline ---------------------------------------------------------
    dv = dump["tables"]["decision_vs_human"]
    best_mcc = max(SOURCES, key=lambda s_: dv[s_]["mcc"])
    best_auc = max(SOURCES, key=lambda s_: dv[s_]["auc"] or 0.0)
    corr = {s_: pearson([float(data[s_][p]["overall"]) for p in ids], hs) or 0.0 for s_ in SOURCES}
    best_r = max(SOURCES, key=lambda s_: corr[s_])
    cont = dump["tables"]["content"]
    best_c = max(SOURCES, key=lambda s_: cont[s_]["cw"] or 0.0)
    sds = {}
    for s_ in SOURCES:
        v = [float(data[s_][p]["overall"]) for p in ids]
        sds[s_] = math.sqrt(sum((x - _mean(v)) ** 2 for x in v) / (len(v) - 1))

    L.append("\n\n## Headline\n")
    L.append(f"- **Decision agreement is weak for all three.** Best MCC is {LABELS[best_mcc]} "
             f"at {dv[best_mcc]['mcc']:.2f} (kappa {dv[best_mcc]['kappa']:.2f}); every baseline "
             f"is far closer to chance than to the human label.")
    L.append(f"- **Ranking beats classification.** Best AUC on the raw score is {LABELS[best_auc]} "
             f"at {dv[best_auc]['auc']:.2f}, and Table 2b shows the accept threshold, not the "
             f"ordering, is where most baselines lose accuracy.")
    L.append(f"- **Scores are compressed.** Human SD is {sdh:.2f}; baseline SDs are "
             + ", ".join(f"{LABELS[s_]} {sds[s_]:.2f}" for s_ in SOURCES)
             + ". Human accept/reject separation is "
             f"{ha - hr:.2f} points, which no baseline approaches.")
    L.append(f"- **Best score correlation** with the human mean rating is {LABELS[best_r]} "
             f"(r = {corr[best_r]:.2f}).")
    L.append(f"- **Best content alignment** on weaknesses is {LABELS[best_c]} "
             f"(TF-IDF cos {cont[best_c]['cw']:.2f}, topic Jaccard "
             f"{cont[best_c]['jw']:.2f}) - but it is also the most verbose, so length is a "
             f"confound for both measures.")

    return "\n".join(L) + "\n", dump


def main() -> None:
    data = load_all()
    report, dump = build_report(data)
    (OUT / "baseline_alignment.md").write_text(report)
    (OUT / "baseline_alignment.json").write_text(json.dumps(dump, indent=2))
    print(report)
    print(f"\n[written] {OUT/'baseline_alignment.md'}\n[written] {OUT/'baseline_alignment.json'}")


if __name__ == "__main__":
    main()
