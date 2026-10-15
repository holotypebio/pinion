#!/usr/bin/env python3
"""Annotate an Auspice v2 tree with per-node mutational-preference-profile embedding coordinates.

Usage:
    annotate_auspice_embedding.py --auspice <rbcL.fitness.auspice.json> \
        --embedding <preference_embedding.json> [<effect_shifts.json> ...] --out <rbcL.embedding.auspice.json>

Reads one or more context seams, each ``{"nodes": {node_id: {...}}}`` — ``preference_embedding.json``
(``rubisco/scripts/preference_profiles.py``: pc1, pc2, umap1, umap2, n_pos, ...) and optionally
``effect_shifts.json`` (``rubisco/scripts/effect_shifts.py``: shift_rms, n_reshaped of the branch into the node)
— merges their per-node records, and walks the tree, joining each node by ``node_attrs.node_id.value ==
<node_id>`` (the same hash the fitness annotator joins on). This is a FLAT per-node join — no cumulative/branch
semantics — so the root is annotated too (it has no shift).

Each matched node gets continuous node attributes: PC1/PC2 (and UMAP1/UMAP2 when present) from the preference
embedding, and the nucleotide-accessible positive-selection counts n_positive (γ>0), n_positive_strong (γ>1)
and n_positive_additive (the context-free baseline), plus the background shift at unchanged sites on the incoming
branch (shift_rms, n_reshaped). In auspice.us, a continuous attribute is selectable as a
color-by and as a scatterplot x/y axis, so PC1/PC2 can be set as the scatter axes to view the tree embedded in
preference space. Intended to run AFTER annotate_auspice_fitness.py, on its output, so the one tree carries both
cumulative fitness and the embedding. Stdlib only; laptop-runnable.
"""
from __future__ import annotations

import argparse
import json
import sys

# (embedding field, auspice node_attrs key, coloring title)
FIELDS = [
    ("pc1", "PC1", "Preference PC1"),
    ("pc2", "PC2", "Preference PC2"),
    ("umap1", "UMAP1", "Preference UMAP1"),
    ("umap2", "UMAP2", "Preference UMAP2"),
    ("n_pos", "n_positive", "Accessible beneficial mutations (n, γ>0)"),
    ("n_pos_strong", "n_positive_strong", "Accessible beneficial mutations (n, γ>1)"),
    ("n_pos_add", "n_positive_additive", "Accessible beneficial, additive baseline (n, γ>0)"),
    ("shift_rms", "shift_rms", "Background shift at unchanged sites (RMS Δγ)"),
    ("n_reshaped", "n_reshaped", "Reshaped unchanged sites (n, max |Δγ|>1)"),
]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auspice", required=True, help="tree to annotate (e.g. the fitness-annotated JSON)")
    ap.add_argument("--embedding", required=True, nargs="+",
                    help="context seams with a per-node 'nodes' map (preference_embedding.json, effect_shifts.json)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    with open(args.auspice) as fh:
        tree = json.load(fh)
    emb: dict[str, dict] = {}
    for path in args.embedding:
        with open(path) as fh:
            for nid, rec in json.load(fh).get("nodes", {}).items():
                emb.setdefault(nid, {}).update(rec)

    used_keys = set()
    matched = total = 0
    stack = [tree["tree"]]
    while stack:
        node = stack.pop()
        total += 1
        attrs = node.setdefault("node_attrs", {})
        nid = (attrs.get("node_id") or {}).get("value")
        rec = emb.get(nid) if nid is not None else None
        if rec is not None:
            matched += 1
            for field, key, _title in FIELDS:
                if field in rec and rec[field] is not None:
                    attrs[key] = {"value": rec[field]}
                    used_keys.add(key)
        stack.extend(node.get("children", []))

    # Make the attributes that actually appeared selectable as continuous colorings / scatter axes.
    colorings = tree.setdefault("meta", {}).setdefault("colorings", [])
    have = {c.get("key") for c in colorings}
    for _field, key, title in FIELDS:
        if key in used_keys and key not in have:
            colorings.append({"key": key, "title": title, "type": "continuous"})

    with open(args.out, "w") as fh:
        json.dump(tree, fh)
    print(f"annotated {matched}/{total} nodes from {len(emb)} embedding records; "
          f"attributes added: {sorted(used_keys)}", flush=True)
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
