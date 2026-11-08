#!/usr/bin/env python3
"""Distill the neutral-network seams into the ``manuscript/viz/neutral-network`` component's data (laptop, stdlib).

Reads one dataset's committed seams (``tree.json`` and one ``slice.<case>.json`` per case, written by
``s9/scripts/neutral_network.py`` and promoted by hand) and writes ``data/<dataset>.json`` plus the component's
``meta.json``. Four panels share one case selector (spec: notes/2026-11-08-s9-neutral-network-spec.md):

  A  tree        every sampled node in landscape space (shared-site landscape distance, classical MDS) and, for the
                 toggle, in sequence space (Procrustes-aligned), with the tree drawn through their LCA closure
  B  turnover    the share of an ancestor's allowed mutations still allowed, by residue differences (all tips and
                 held-out tips, with family-bootstrap intervals), and the selected case's lineage
  C  slice       every combination of the case clade's residues: fitness against residue differences from the clade
                 ancestor, the observed nodes and their branches; and the McCandlish layout for the walk toggle
  D  lineage     the mutations whose allowed status turns over along the case lineage (gamma per node)

    build_neutral_network_figure.py --seam s9/source-data/neutral-network --dataset actino \
        --label "Ribosomal protein S9 neutral network (Actinomycetota)" --out-dir manuscript/viz/neutral-network/data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from palette import ORDER_COLORS  # noqa: E402

ROLES = {"sampled": 0, "case": 1, "closure": 2}


def r(x, d):
    return None if x is None else round(float(x), d)


def colors(groups):
    rows = []
    for i, g in enumerate(groups):
        rows.append({"variant": g, "color": ORDER_COLORS.get(g, ORDER_COLORS["other"]),
                     "display_name": "Other orders" if g == "other" else g, "is_major": True, "order": i})
    return rows


def slice_block(sl):
    """One case's slice: per genotype fitness, residue differences from the clade ancestor and McCandlish
    coordinates; the observed genotypes and the tree's branches between them."""
    case = sl["case"]
    radices = [len(x) for x in case["residues"]]
    strides = [1] * len(radices)
    for k in range(len(radices) - 2, -1, -1):
        strides[k] = strides[k + 1] * radices[k + 1]
    n = len(sl["F"])
    hd = [sum(1 for k in range(len(radices)) if (g // strides[k]) % radices[k]) for g in range(n)]
    by_id = {o["id"]: o for o in sl["observed"]}
    obs = {}
    for o in sl["observed"]:
        e = obs.setdefault(o["genotype"], {"g": o["genotype"], "tips": 0, "nodes": 0, "names": []})
        e["nodes"] += 1
        e["tips"] += int(o["tip"])
        if o["tip"] and len(e["names"]) < 3:
            e["names"].append(o["name"].split("_", 1)[-1])
    edges = set()
    for o in sl["observed"]:
        p = by_id.get(o["parent_id"])
        if p is not None and p["genotype"] != o["genotype"]:
            edges.add((p["genotype"], o["genotype"]))
    st = sl["stats"]
    return {
        "residues": case["residues"], "columns": [c + 1 for c in case["variable_columns"]],
        "F": [r(v, 2) for v in sl["F"]], "hd": hd,
        "xy": [[r(x, 3), r(y, 3)] for x, y in sl["xy"]],
        "observed": sorted(obs.values(), key=lambda e: e["g"]),
        "edges": sorted([list(e) for e in edges]),
        "neutral": sl["neutral_component"],
        "stats": {"genotypes": st["genotypes"], "explained": r(st["loop_check"]["explained_share"], 4),
                  "additive": r(st["variance_components"]["additive"], 4),
                  "pairwise": r(st["variance_components"]["pairwise"], 4),
                  "neutral_share": r(st["neutral_network"]["share_within_barrier"], 4),
                  "neutral_components": st["neutral_network"]["components_within_barrier"],
                  "observed_percentile": r(st["observed_fitness_percentile_median"], 3),
                  "relaxation": [r(t, 3) for t in st["relaxation_times"]]},
    }


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seam", required=True, help="dir with tree.json + slice.<case>.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    seam = pathlib.Path(args.seam)
    tree = json.loads((seam / "tree.json").read_text())

    emb = tree["embedding"]
    groups = [g for g in ORDER_COLORS if any(n["group"] == g for n in emb["nodes"])]
    gidx = {g: i for i, g in enumerate(groups)}
    case_ids = list(tree["lineages"])
    slices = {cid: json.loads((seam / f"slice.{cid}.json").read_text()) for cid in case_ids}
    # cases in the selector: the default (most distinct tips) first, as nn_cases ordered them
    cases = []
    for cid in case_ids:
        c = slices[cid]["case"]
        cases.append({"id": cid, "order": c["order"], "family": c["family"], "clade": c["clade_name"],
                      "tips": c["tips"], "distinct_tips": c["distinct_tips"], "genotypes": c["n_genotypes"],
                      "label": f"{c['order']} · {c['family']}"})
    cidx = {c["id"]: i for i, c in enumerate(cases)}
    nodes = [[r(n["x"], 4), r(n["y"], 4), r(n["xs"], 4), r(n["ys"], 4), gidx.get(n["group"], -1), n["parent"],
              ROLES[n["role"]], cidx.get(n["case"], -1), int(n["tip"])] for n in emb["nodes"]]
    es = emb["stats"]

    def curve(rows):
        return [{"x": r(x["x"], 2), "median": r(x["median"], 4), "lo": r(x["lo"], 4), "hi": r(x["hi"], 4),
                 "tips": x["tips"]} for x in rows]
    turn = tree["turnover"]
    out = {
        "dataset": args.dataset, "label": args.label, "kappa": tree["_meta"]["kappa"],
        "allowed": tree["_meta"]["allowed_gamma_gt"],
        "colors": {"order": colors(groups)},
        "default_case": 0,
        "cases": cases,
        "embedding": {
            "groups": groups, "nodes": nodes,
            "fields": ["x", "y", "xs", "ys", "group", "parent", "role", "case", "tip"],
            "stats": {"landscape_share": [r(v, 3) for v in es["landscape_mds"]["share"]],
                      "sequence_share": [r(v, 3) for v in es["sequence_mds"]["share"]],
                      "spearman": r(es["spearman_sequence_landscape"], 3),
                      "spearman_full_profile": r(es["full_profile_pca"]["spearman_sequence_full_profile"], 3),
                      "order_r2_landscape": r(es["order_r2_landscape"], 3),
                      "order_r2_sequence": r(es["order_r2_sequence"], 3)},
        },
        "turnover": {"bins": turn["bins"], "all": curve(turn["share"]),
                     "held_out": curve(tree["turnover_held_out"]["share"]),
                     "half_life": r(turn["half_life"], 1), "held_out_half_life": r(tree["turnover_held_out"]["half_life"], 1),
                     "cases": {cid: sorted(pts) for cid, pts in turn["cases"].items()}},
        "lineages": {cid: {"nodes": [{"name": n["name"], "tip": n["tip"], "changes": n["changes"],
                                      "delta": n["delta"], "in_clade": n["in_clade"], "split": n["split"]}
                                     for n in lm["nodes"]],
                           "rows": lm["rows"], "cells": lm["cells"], "arrivals": lm["arrivals"],
                           "turnover_rows": lm["turnover_rows"], "always_allowed": lm["always_allowed"]}
                     for cid, lm in tree["lineages"].items()},
        "slices": {cid: slice_block(sl) for cid, sl in slices.items()},
    }
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.dataset}.json"
    path.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    meta_path = out_dir.parent / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"datasets": [], "default": args.dataset}
    meta["datasets"] = [d for d in meta["datasets"] if d["id"] != args.dataset] + [{"id": args.dataset,
                                                                                   "label": args.label}]
    meta.setdefault("default", args.dataset)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"WROTE {path} ({path.stat().st_size / 1e6:.2f} MB) + {meta_path}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
