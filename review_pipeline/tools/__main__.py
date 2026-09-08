"""
Catalog CLI for the tool registry.

    python -m review_pipeline.tools --list
    python -m review_pipeline.tools --list --cluster quotes
    python -m review_pipeline.tools --query "verify a quote" --json

Lives in ``__main__`` rather than ``registry`` so that running it does not import
``registry`` a second time under a different module name, which would create a second,
empty registry singleton.
"""
from __future__ import annotations

import sys

from review_pipeline.tools.registry import get_registry


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Inspect the review-pipeline tool catalog.")
    p.add_argument("--list", action="store_true", help="List tools (default).")
    p.add_argument("--cluster", default=None, help="Filter by cluster.")
    p.add_argument("--dimension", default=None, help="Filter by scoring dimension.")
    p.add_argument("--tag", default=None, help="Filter by tag.")
    p.add_argument("--implemented", action="store_true", help="Implemented tools only.")
    p.add_argument("--json", action="store_true", help="Emit JSON.")
    p.add_argument("--query", default=None, help="Rank by relevance to this task string.")
    args = p.parse_args(argv)

    reg = get_registry()
    if args.query:
        from review_pipeline.tools.retrieval import retrieve
        hits = retrieve(
            args.query, k=20, cluster=args.cluster, dimension=args.dimension,
            tags=args.tag, include_stubs=not args.implemented, allow_ground_truth=True,
        )
        tools = [(h.tool, h.score, h.reason) for h in hits]
    else:
        sel = reg.select(
            cluster=args.cluster, dimension=args.dimension, tags=args.tag,
            include_stubs=not args.implemented, allow_ground_truth=True, kind=None,
        )
        tools = [(t, 0.0, "") for t in sel]

    if args.json:
        print(json.dumps([
            {
                "name": t.name, "cluster": t.cluster, "status": t.status,
                "kind": t.kind, "cost": t.cost, "tags": list(t.tags),
                "dimensions": list(t.dimensions),
                "leaks_ground_truth": t.leaks_ground_truth,
                "filesystem": t.filesystem, "network": t.network,
                "score": score, "reason": reason,
            }
            for t, score, reason in tools
        ], indent=2))
        return 0

    for t, score, reason in tools:
        flags = "".join((
            "G" if t.leaks_ground_truth else "-",
            "F" if t.filesystem else "-",
            "N" if t.network else "-",
        ))
        mark = "*" if t.status == "implemented" else " "
        extra = f"  {score:.3f} {reason}" if reason else ""
        print(f"{mark} {t.cluster:<12} {flags}  {t.name:<32} {t.kind:<14}{extra}")

    every = reg.all()
    callables = [t for t in every if t.kind == "callable"]
    done = sum(1 for t in callables if t.status == "implemented")
    schemas = len(every) - len(callables)
    leaky = sum(1 for t in every if t.leaks_ground_truth)
    print(
        f"\n{done}/{len(callables)} callable tools implemented, "
        f"{len(callables) - done} declared-only, {schemas} output schemas, "
        f"{leaky} ground-truth-restricted."
    )
    print("(* = implemented; flags = Ground-truth/Filesystem/Network)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
