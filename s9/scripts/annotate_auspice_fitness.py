#!/usr/bin/env python3
"""Annotate an Auspice v2 tree with model-predicted fitness, from a per-branch gamma aggregation.

Usage:
    annotate_auspice_fitness.py --auspice <auspice.json> --fitness <branch_fitness.json> \
        --out <annotated.auspice.json> [--round 4] [--coverage all|scored]

Reads ``branch_fitness.json`` (produced by score_gamma.py: ``{child_id: {branch_fitness, n_subs}, ...}`` plus a
``_meta`` entry) and walks the tree, joining each node to its scored branch by ``node_attrs.node_id.value ==
child_id`` (the Auspice node_id and the corpus child_id are the same sha256("{analysis}|{name}")[:20] hash).

Each non-root node gets two continuous node attributes:
  - ``branch_fitness``     — the fitness delta across the node's incoming branch (sum of gamma over that
                             branch's scored substitutions, parent -> node),
  - ``cumulative_fitness`` — the running root -> node sum of ``branch_fitness``.
With ``--coverage all`` (default), EVERY non-root node is annotated: a branch absent from the fitness map
(no-substitution, or an unscoreable parent) contributes delta 0, so ``cumulative_fitness`` is a COMPLETE
root -> node sum when scored against the uncapped corpus (every branch with substitutions is in the map). Use
``--coverage scored`` to annotate only nodes present in the map (a partial sum; the earlier behavior). The root
has no incoming branch and is never annotated.

Two continuous colorings are appended to ``meta.colorings`` so the attributes are selectable in auspice.us.
Stdlib only (no manifold / numpy); laptop-runnable. The tree is walked iteratively (no recursion-depth limit).
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auspice", required=True)
    ap.add_argument("--fitness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", type=int, default=4, help="decimal places for annotated values")
    ap.add_argument("--coverage", choices=("all", "scored"), default="all",
                    help="all: annotate every non-root node (absent branch -> 0; complete cumulative). "
                         "scored: only nodes present in the fitness map (partial cumulative).")
    args = ap.parse_args(argv)

    with open(args.auspice) as fh:
        tree = json.load(fh)
    with open(args.fitness) as fh:
        bf = json.load(fh)
    bf.pop("_meta", None)

    nd = args.round
    scored = zero = total = 0
    # iterative DFS carrying the parent's cumulative fitness; the root (is_root) has no incoming branch.
    stack = [(tree["tree"], 0.0, True)]
    while stack:
        node, parent_cum, is_root = stack.pop()
        total += 1
        attrs = node.setdefault("node_attrs", {})
        nid = (attrs.get("node_id") or {}).get("value")
        entry = bf.get(nid) if nid is not None else None
        delta = float(entry["branch_fitness"]) if entry is not None else 0.0
        cum = parent_cum + delta
        if not is_root and (args.coverage == "all" or entry is not None):
            attrs["branch_fitness"] = {"value": round(delta, nd)}
            attrs["cumulative_fitness"] = {"value": round(cum, nd)}
            scored += entry is not None
            zero += entry is None
        for child in node.get("children", []):
            stack.append((child, cum, False))

    # Make the two attributes selectable as continuous colorings in auspice.us.
    colorings = tree.setdefault("meta", {}).setdefault("colorings", [])
    have = {c.get("key") for c in colorings}
    for key, title in (("branch_fitness", "Branch fitness (Σγ)"),
                       ("cumulative_fitness", "Cumulative fitness (root→node)")):
        if key not in have:
            colorings.append({"key": key, "title": title, "type": "continuous"})

    with open(args.out, "w") as fh:
        json.dump(tree, fh)
    matched = len(set(bf) & _collect_node_ids(tree))
    print(f"annotated {scored + zero}/{total} nodes (coverage={args.coverage}): "
          f"{scored} scored + {zero} zero (no-sub/unscoreable); "
          f"{len(bf)} branches in fitness map, {matched} matched to this tree", flush=True)
    print(f"WROTE {args.out}", flush=True)
    return 0


def _collect_node_ids(tree: dict) -> set:
    ids, stack = set(), [tree["tree"]]
    while stack:
        n = stack.pop()
        v = (n.get("node_attrs", {}).get("node_id") or {}).get("value")
        if v is not None:
            ids.add(v)
        stack.extend(n.get("children", []))
    return ids


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
