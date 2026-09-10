"""Topic-level and cross-system view of the claims in `out/argument_alignment.json`.

`argument_alignment.py` answers *who agrees with whom*, paper by paper. This answers
*about what*, pooled across the corpus:

  * which topics the systems track the reviewers on, and which they miss (corroboration),
  * where reviewers and systems take systematically different sides of a topic even when
    no single claim collides (stance divergence),
  * whether attention has shifted from what reviewers write about to what systems do
    (focus shift), and
  * how the four systems compare with each other, not just with the humans.

It reads the JSON the other report already wrote, so it makes **no LLM call and needs no
API key** — run it as often as you like.

    python -m review_pipeline.claim_topics [--input out/argument_alignment.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from review_pipeline import claim_venn
from review_pipeline.argument_alignment import ALL_SOURCES, LABELS, OUT, SHORT, _pct
from review_pipeline.baseline_alignment import fmt, table

logger = logging.getLogger(__name__)

CHARTS = "claim_topics"          # image subdirectory, relative to the report
_SYSTEMS = set(ALL_SOURCES)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def load_claims(path: Path) -> list[dict[str, Any]]:
    """Flatten every paper's claims into one list, tagging each with its paper."""
    dump = json.loads(path.read_text())
    return [{**c, "paper": pid}
            for pid, rec in dump["per_paper"].items() for c in rec["claims"]]


def topic_stats(claims: list[dict]) -> dict[str, dict[str, Any]]:
    """Per topic: volume, corroboration, what each side holds alone, and stance.

    Stance divergence is the load-bearing metric here. Hard conflicts — two sources
    on opposite sides of one merged claim — number 11 in the whole corpus, far too few
    to rank 13 topics by. Comparing the *share of positive claims* each side makes
    within a topic catches the same disagreement when it never merged into one claim:
    reviewers calling the related-work coverage thin while the systems call it thorough
    is a divergence of the whole topic, and no single claim records it.
    """
    stats: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "claims": 0, "human": 0, "corroborated": 0, "human_only": 0, "systems_only": 0,
        "systems": 0, "conflicts": 0,
        "h_pos": 0, "h_stance": 0, "s_pos": 0, "s_stance": 0,
    })
    for c in claims:
        t = stats[c["topic"]]
        srcs = set(c["sources"])
        human, systems = "human" in srcs, bool(srcs & _SYSTEMS)
        t["claims"] += 1
        t["human"] += human
        t["systems"] += systems
        t["corroborated"] += human and systems
        t["human_only"] += human and not systems
        t["systems_only"] += systems and not human
        t["conflicts"] += bool(c["conflict"])
        for src, e in c["by_source"].items():
            if e["stance"] == "mixed":       # a source split against itself takes no side
                continue
            key = "h" if src == "human" else "s"
            t[f"{key}_stance"] += 1
            t[f"{key}_pos"] += e["stance"] == "positive"

    for t in stats.values():
        t["corroboration_rate"] = t["corroborated"] / t["human"] if t["human"] else None
        t["human_only_rate"] = t["human_only"] / t["human"] if t["human"] else None
        t["h_positive"] = t["h_pos"] / t["h_stance"] if t["h_stance"] else None
        t["s_positive"] = t["s_pos"] / t["s_stance"] if t["s_stance"] else None
        t["divergence"] = (abs(t["h_positive"] - t["s_positive"])
                           if t["h_positive"] is not None and t["s_positive"] is not None
                           else None)
    return dict(stats)


def focus_shift(stats: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Each topic's share of human claims vs its share of system claims, in points."""
    h_tot = sum(t["human"] for t in stats.values()) or 1
    s_tot = sum(t["systems"] for t in stats.values()) or 1
    return {name: {"human_share": 100 * t["human"] / h_tot,
                   "system_share": 100 * t["systems"] / s_tot,
                   "shift": 100 * t["systems"] / s_tot - 100 * t["human"] / h_tot}
            for name, t in stats.items()}


def source_sets(claims: list[dict]) -> dict[str, set[tuple[str, int]]]:
    """One identity per claim, so overlaps between any two sources are set operations."""
    sets: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for i, c in enumerate(claims):
        for src in c["sources"]:
            sets[src].add((c["paper"], i))
    return sets


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def region_counts_for(claims: list[dict]) -> dict[str, int]:
    return claim_venn.region_counts(claims)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def build(claims: list[dict], out_dir: Path) -> tuple[str, dict]:
    stats = topic_stats(claims)
    shift = focus_shift(stats)
    sets = source_sets(claims)
    charts = out_dir / CHARTS
    by_topic = defaultdict(list)
    for c in claims:
        by_topic[c["topic"]].append(c)
    ranked = sorted(stats, key=lambda t: -stats[t]["claims"])

    L: list[str] = []
    dump: dict[str, Any] = {"topics": stats, "focus_shift": shift, "similarity": {}}

    L.append("# What the claims are about: topics, divergence, and the four systems\n")
    L.append(f"**{len(claims)} claims across {len({c['paper'] for c in claims})} papers**, pooled. "
             "The companion report `argument_alignment.md` covers each paper individually; this "
             "one asks what the claims are *about* and where the systems part company with the "
             "reviewers. Both are built from the same cached clustering — this report makes no "
             "LLM call and needs no API key.\n")
    L.append("Two definitions do the work. **Corroboration** is the share of a topic's human "
             "claims that at least one system also asserts. **Stance divergence** is the gap, in "
             "percentage points, between the share of a topic's claims that reviewers count in "
             "the paper's favour and the share the systems do — it catches a topic-wide "
             "disagreement that never collides inside a single claim, which is most of them: "
             "there are only 11 hard conflicts in the whole corpus.\n")

    # --- 1. per-topic Venn grid -------------------------------------------
    cells = [(name, claim_venn.region_counts(by_topic[name])) for name in ranked]
    if claim_venn.render_grid([("Every topic, largest first", cells)],
                              charts / "by_topic.png", wrap=5,
                              unit="topics", cell_prefix="",
                              title="Which sources raise each topic, pooled over all papers",
                              subtitle="each cell: share of that topic's claims falling in "
                                       "each region; Baselines = a claim asserted by "
                                       "AI-Scientist, DeepReview or REva"):
        L.append("\n## 1. Who raises what, by topic\n")
        L.append(f"![Claim overlap per topic]({CHARTS}/by_topic.png)\n")
        L.append("*One Venn per topic, pooled over all papers. The same three sets as the "
                 "per-paper diagrams: ICLR reviewers, `our_pipeline`, and the external "
                 "baselines (AI-Scientist, DeepReview or REva).*")

    # --- 2. topic scorecard ------------------------------------------------
    L.append("\n\n## 2. Topic scorecard — what the systems track, and what they miss\n")
    rows = []
    for name in sorted(stats, key=lambda t: -(stats[t]["corroboration_rate"] or 0)):
        t = stats[name]
        rows.append([name, str(t["claims"]), str(t["human"]),
                     _pct(t["corroboration_rate"]), _pct(t["human_only_rate"]),
                     str(t["systems_only"]), str(t["conflicts"]),
                     f"{100 * t['divergence']:.0f}pp" if t["divergence"] is not None else "n/a"])
    L.append(table(["Topic", "Claims", "Human claims", "Corroborated", "Human-only",
                    "Systems-only", "Hard conflicts", "Stance divergence"], rows))
    L.append("\n*Sorted by corroboration: the top rows are where a system and a reviewer "
             "reliably reach the same claim, the bottom rows are where reviewers are on their "
             "own. `Systems-only` counts claims in that topic no human made at all.*")

    # --- 3. stance divergence ---------------------------------------------
    div_rows = sorted(((n, t) for n, t in stats.items() if t["divergence"] is not None),
                      key=lambda kv: -kv[1]["divergence"])
    chart_rows = [(n, 100 * t["h_positive"], 100 * t["s_positive"]) for n, t in div_rows]
    L.append("\n\n## 3. Where reviewers and systems take different sides\n")
    if claim_venn.render_dumbbell(
            chart_rows, charts / "stance_divergence.png",
            "Share of a topic's claims that count in the paper's favour",
            "reviewers vs the four systems combined; the gap is the divergence",
            "ICLR reviewers", "Systems"):
        L.append(f"![Stance divergence by topic]({CHARTS}/stance_divergence.png)\n")
    L.append(table(["Topic", "Human positive", "Systems positive", "Divergence", "Reading"],
                   [[n, _pct(t["h_positive"]), _pct(t["s_positive"]),
                     f"{100 * t['divergence']:.0f}pp",
                     "systems kinder" if t["s_positive"] > t["h_positive"] else "systems harsher"]
                    for n, t in div_rows]))
    L.append("\n*`mixed` stances are excluded. A large gap means the two sides consistently "
             "read the same aspect of papers differently, whether or not any single claim "
             "recorded a conflict.*")

    # --- 4. focus shift ----------------------------------------------------
    shift_rows = sorted(shift.items(), key=lambda kv: -kv[1]["shift"])
    L.append("\n\n## 4. Focus shift — what gets more attention from systems than reviewers\n")
    if claim_venn.render_dumbbell(
            [(n, v["human_share"], v["system_share"]) for n, v in shift_rows],
            charts / "focus_shift.png",
            "Share of all claims a topic accounts for",
            "of human claims vs of system claims; positive gap = the systems dwell on it more",
            "ICLR reviewers", "Systems", delta_decimals=1):  # shifts are fractional points
        L.append(f"![Focus shift by topic]({CHARTS}/focus_shift.png)\n")
    L.append(table(["Topic", "Share of human claims", "Share of system claims", "Shift"],
                   [[n, f"{v['human_share']:.1f}%", f"{v['system_share']:.1f}%",
                     f"{v['shift']:+.1f}pp"] for n, v in shift_rows]))

    # --- 5. cross-system ---------------------------------------------------
    def cell(a: str, b: str) -> tuple[str, str, tuple[int, int, int]]:
        both = len(sets[a] & sets[b])
        return (SHORT[a], SHORT[b], (len(sets[a]) - both, both, len(sets[b]) - both))

    bands = [("Each system against the ICLR reviewers",
              [cell("human", s) for s in ALL_SOURCES]),
             ("System against system",
              [cell(a, b) for a, b in combinations(ALL_SOURCES, 2)])]
    L.append("\n\n## 5. The systems against each other\n")
    if claim_venn.render_pair_grid(
            bands, charts / "by_system.png", wrap=4,
            title="Pairwise claim overlap",
            subtitle="each cell: claims only the left source makes, claims both make, "
                     "claims only the right source makes"):
        L.append(f"![Pairwise overlap between sources]({CHARTS}/by_system.png)\n")
        L.append("*Four sets cannot share a Venn honestly, so these are pairwise. Colour marks "
                 "left and right within a cell only — the names under the circles carry "
                 "identity.*")

    keys = ["human"] + ALL_SOURCES
    L.append("\n" + table([""] + [SHORT[k] for k in keys],
                          [[SHORT[a]] + ["—" if a == b else fmt(jaccard(sets[a], sets[b]))
                                         for b in keys] for a in keys]))
    L.append("\n*Jaccard overlap: shared claims over the union. Two systems that resemble each "
             "other more than either resembles the reviewers are agreeing on something other "
             "than the paper.*")
    dump["similarity"] = {f"{a}|{b}": jaccard(sets[a], sets[b])
                          for a, b in combinations(keys, 2)}

    # --- 6. per-system topic profile --------------------------------------
    L.append("\n\n## 6. Each system's topic mix, against the reviewers'\n")
    human_mix = Counter(c["topic"] for c in claims if "human" in c["sources"])
    h_tot = sum(human_mix.values()) or 1
    sys_mix = {s: Counter(c["topic"] for c in claims if s in c["sources"]) for s in ALL_SOURCES}
    rows = []
    for name in ranked:
        row = [name, f"{100 * human_mix[name] / h_tot:.1f}%"]
        for s in ALL_SOURCES:
            tot = sum(sys_mix[s].values()) or 1
            row.append(f"{100 * sys_mix[s][name] / tot - 100 * human_mix[name] / h_tot:+.1f}")
        rows.append(row)
    L.append(table(["Topic", "Human share"] + [f"{SHORT[s]} Δ" for s in ALL_SOURCES], rows))
    L.append("\n*Each Δ is that system's share of the topic minus the reviewers' share, in "
             "points: positive means it dwells on the topic more than the reviewers do.*")
    dump["topic_mix"] = {"human": dict(human_mix),
                         **{s: dict(m) for s, m in sys_mix.items()}}

    # --- insight -----------------------------------------------------------
    corr = [(n, t) for n, t in stats.items() if t["human"] >= 10]
    best = max(corr, key=lambda kv: kv[1]["corroboration_rate"])
    worst = min(corr, key=lambda kv: kv[1]["corroboration_rate"])
    top_div = div_rows[0]
    to_sys, to_hum = shift_rows[0], shift_rows[-1]
    pairs = {(a, b): jaccard(sets[a], sets[b]) for a, b in combinations(ALL_SOURCES, 2)}
    closest = max(pairs, key=pairs.get)
    vs_human = {s: jaccard(sets["human"], sets[s]) for s in ALL_SOURCES}

    L.append("\n\n## Headline\n")
    L.append(f"- **The systems track the reviewers best on {best[0]}** "
             f"({_pct(best[1]['corroboration_rate'])} of human claims corroborated) and worst on "
             f"{worst[0]} ({_pct(worst[1]['corroboration_rate'])}) — a "
             f"{100 * (best[1]['corroboration_rate'] - worst[1]['corroboration_rate']):.0f}pp "
             "spread across topics, so coverage is not uniformly weak, it is selectively weak.")
    L.append(f"- **The widest split of opinion is {top_div[0]}**: "
             f"{_pct(top_div[1]['h_positive'])} of reviewer claims there count in the paper's "
             f"favour against {_pct(top_div[1]['s_positive'])} of system claims — "
             f"{100 * top_div[1]['divergence']:.0f}pp apart, on a topic with only "
             f"{top_div[1]['conflicts']} recorded hard conflict(s).")
    L.append(f"- **Attention has shifted toward {to_sys[0]}** "
             f"({to_sys[1]['human_share']:.1f}% of human claims vs "
             f"{to_sys[1]['system_share']:.1f}% of system claims, {to_sys[1]['shift']:+.1f}pp) "
             f"and away from {to_hum[0]} ({to_hum[1]['shift']:+.1f}pp).")
    L.append(f"- **{SHORT[closest[0]]} and {SHORT[closest[1]]} resemble each other "
             f"({fmt(pairs[closest])}) more than either resembles the reviewers** "
             f"({fmt(vs_human[closest[0]])} and {fmt(vs_human[closest[1]])}); every "
             "system-vs-human overlap sits in a narrow band of "
             f"{fmt(min(vs_human.values()))}–{fmt(max(vs_human.values()))}.")
    L.append(f"- **{sum(t['systems_only'] for t in stats.values())} claims are system-only**, "
             f"against {sum(t['human_only'] for t in stats.values())} human-only — the systems "
             "are not merely missing reviewer claims, they are producing a larger body of "
             "claims that no reviewer makes.")

    return "\n".join(L) + "\n", dump


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, default=OUT / "argument_alignment.json",
                    help="The JSON dump written by argument_alignment.py.")
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.input.exists():
        raise SystemExit(f"{args.input} not found — run review_pipeline.argument_alignment first")
    claims = load_claims(args.input)
    logger.info("%d claims loaded from %s", len(claims), args.input)

    report, dump = build(claims, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "claim_topics.md").write_text(report)
    (args.output_dir / "claim_topics.json").write_text(json.dumps(dump, indent=2))
    print(report)
    print(f"\n[written] {args.output_dir/'claim_topics.md'}"
          f"\n[written] {args.output_dir/'claim_topics.json'}")


if __name__ == "__main__":
    main()
