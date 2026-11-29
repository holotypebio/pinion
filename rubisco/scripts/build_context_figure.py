#!/usr/bin/env python3
"""Distill the rbcL context-dependence seams into the paper's context figure data (manuscript/viz/context-dependence).

One figure, five panels in two rows (notes/2026-10-14-rubisco-context-dependence-spec.md):
  row 1 — the landscape across the tree, and its convergence:
    A  preference space (analysis 2, ``preference_embedding.json``): PC1 x PC2 of a clade x pathway-balanced
       node subsample, with the phylogeny connecting them (LCA closure) for the branches
    B  C3->C4 landscape convergence (``c4_convergence.json``): per family, each origin's alignment with the other
       families' landscape shift vs matched placebo branches
    C  the sites with the largest mean C4 shift (RMS Δγ per amino acid, family-balanced over origins)
  row 2 — single substitutions reshape their 3D neighbourhood (analysis 3, ``effect_shifts.json``):
    D  prespecified example substitutions: heatmap of the shift with later occurrences
    E  site-RMS shift at all unchanged sites vs 8RUC distance to the substitution, vs a permuted-j null

Reads only the committed seams plus the pinned tree (clade / pathway / parents). Clade and pathway colors come
from the shared palette (scripts/palette.py), not the tree's Auspice scales.
Writes ``<out-dir>/<dataset>.json`` and upserts the component-root ``meta.json``.

    build_context_figure.py --embedding source-data/context/preference_embedding.json \\
        --shifts source-data/context/effect_shifts.json --auspice data/auspice/rbcL.auspice.json \\
        --dataset rubisco --label "..." --out-dir manuscript/viz/context-dependence/data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from palette import CLADE_COLORS, PATHWAY_COLORS  # noqa: E402

# major clades in phylogenetic order (green algae -> seed plants); the rest pool into "other"
CLADES = ["chlorophytes", "streptophyte_algae", "liverworts", "mosses", "lycophytes", "ferns", "gymnosperms",
          "angiosperms"]
CLADE_NAMES = {"chlorophytes": "Chlorophytes", "streptophyte_algae": "Streptophyte algae",
               "liverworts": "Liverworts", "mosses": "Mosses", "lycophytes": "Lycophytes", "ferns": "Ferns",
               "gymnosperms": "Gymnosperms", "angiosperms": "Angiosperms", "other": "Other"}
PATHWAYS = ["C3", "C3-C4", "C4", "CAM"]
OTHER_COLOR = CLADE_COLORS["other"]


def r(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def walk(auspice):
    """Pre-order node table: ids, parent index, clade, pathway, is_tip."""
    ids, parent, clade, pathway, tip = [], [], [], [], []
    stack = [(auspice["tree"], -1)]
    while stack:
        node, par = stack.pop()
        a = node.get("node_attrs", {})
        i = len(ids)
        ids.append((a.get("node_id") or {}).get("value"))
        parent.append(par)
        clade.append((a.get("clade") or {}).get("value") or "unassigned")
        pathway.append((a.get("pathway") or {}).get("value") or "NA")
        kids = node.get("children") or []
        tip.append(not kids)
        for k in reversed(kids):
            stack.append((k, i))
    return ids, np.asarray(parent), clade, pathway, np.asarray(tip)


def color_rows(keys, scale, names=None, start=0):
    """manuscript/viz/lib/colors.js colorScale rows (``order`` from ``start``, so appended rows sort after)."""
    return [{"variant": k, "color": scale.get(k, OTHER_COLOR), "display_name": (names or {}).get(k, k),
             "is_major": True, "order": start + n} for n, k in enumerate(keys)]


def embedding_panel(emb, ids, parent, clade, pathway, per_cell, seed):
    """Panel A: a clade x pathway-balanced subsample of embedded nodes (``points``), and the phylogeny connecting
    them (``tree``): the sampled nodes closed under pairwise LCA (plus the root), each joined to its nearest kept
    ancestor, so branching structure is exact and only unbranched runs between kept nodes are drawn straight."""
    nodes = emb["nodes"]
    n = len(ids)
    xy = np.full((n, 2), np.nan)
    for i, nid in enumerate(ids):
        rec = nodes.get(nid)
        if rec and "pc1" in rec:
            xy[i] = rec["pc1"], rec["pc2"]
    have = np.isfinite(xy[:, 0])
    cl = np.array([c if c in CLADES else "other" for c in clade], dtype=object)
    pw = np.array(pathway, dtype=object)
    rng = np.random.default_rng(seed)
    pick = []
    for c in CLADES + ["other"]:
        for p in PATHWAYS:
            idx = np.where(have & (cl == c) & (pw == p))[0]
            if idx.size > per_cell:
                idx = rng.choice(idx, per_cell, replace=False)
            pick.extend(idx.tolist())
    rng.shuffle(pick)                                                   # no clade drawn wholesale on top
    cidx = {c: k for k, c in enumerate(CLADES + ["other"])}
    pidx = {p: k for k, p in enumerate(PATHWAYS)}
    points = [[r(xy[i, 0], 2), r(xy[i, 1], 2), cidx[cl[i]], pidx.get(pw[i], 0)] for i in pick]

    # LCA closure: for nodes sorted in pre-order, the LCAs of consecutive pairs close the set under pairwise LCA
    depth = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1

    def lca(a, b):
        while depth[a] > depth[b]:
            a = parent[a]
        while depth[b] > depth[a]:
            b = parent[b]
        while a != b:
            a, b = parent[a], parent[b]
        return a
    srt = sorted(pick)
    keep = set(srt) | {0} | {lca(a, b) for a, b in zip(srt, srt[1:])}
    keep = sorted(k for k in keep if have[k])                           # endpoints need coordinates
    kidx = {k: j for j, k in enumerate(keep)}
    tparent = []
    for k in keep:
        x = parent[k]
        while x >= 0 and x not in kidx:
            x = parent[x]
        tparent.append(kidx[x] if x >= 0 else -1)
    tree = {"nodes": [[r(xy[k, 0], 1), r(xy[k, 1], 1), cidx[cl[k]], pidx.get(pw[k], 0)] for k in keep],
            "parent": tparent}
    evr = emb["_meta"]["explained_variance_ratio"]
    return {"evr": [r(evr[0], 4), r(evr[1], 4)], "clades": CLADES + ["other"], "pathways": PATHWAYS,
            "points": points, "tree": tree,
            "n_embedded": int(have.sum()), "n_sample": len(points), "n_tree": len(keep), "per_cell": per_cell}


def origin_arrows(emb, cv, ids, parent, pathway, tip):
    """Panel B's arrows: each C3->C4 origin (c4_convergence.json, in its order) from its last non-C4 ancestor to the
    mean of its internal C4 descendants (c4_convergence.py's c4_subtree), in PC1 x PC2. The projection is linear, so
    an arrow is the origin's landscape shift, as panel C measures it, seen in this plane.

    ``sub`` holds the nodes an arrow stands for, which the figure draws for the origin pointed at: ``nodes`` as
    [pc1, pc2, pathway], the ancestor first and then the embedded internal C4 descendants, and ``parent`` joining
    each to its nearest ancestor among them (-1 for the ancestor)."""
    nodes = emb["nodes"]
    idx = {nid: i for i, nid in enumerate(ids)}
    pidx = {p: k for k, p in enumerate(PATHWAYS)}
    children = [[] for _ in ids]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)

    def pc(i):
        rec = nodes.get(ids[i]) or {}
        return (rec["pc1"], rec["pc2"]) if "pc1" in rec else None

    out = []
    for o in cv["origins"]:
        stack, desc = [idx[o["node_id"]]], []
        while stack:
            n = stack.pop()
            if pathway[n] != "C4":
                continue
            if not tip[n]:
                desc.append(n)
            stack.extend(children[n])
        anc = idx[o["parent_id"]]
        desc = [n for n in desc if pc(n)]                                   # parents come before their children
        to = [pc(n) for n in desc]
        start = pc(anc)
        if start and to:
            end = np.mean(to, axis=0)
            at = {n: j for j, n in enumerate([anc] + desc)}
            sub_parent = [-1]
            for n in desc:
                x = parent[n]
                while x not in at:                                          # over internal nodes left unembedded
                    x = parent[x]
                sub_parent.append(at[x])
            sub = {"nodes": [[r(xy[0], 2), r(xy[1], 2), pidx.get(pathway[n], 0)]
                             for n, xy in zip([anc] + desc, [start] + to)],
                   "parent": sub_parent}
            out.append({"family": o["family"], "n_c4_tips": o["n_c4_tips"], "n_desc": len(to),
                        "from": [r(start[0], 2), r(start[1], 2)], "to": [r(end[0], 2), r(end[1], 2)], "sub": sub})
    return out


def default_case(cases, label):
    """Index of the case panel C opens on (the cases themselves stay prespecified, in effect_shifts.py's order)."""
    if label is None:
        return 0
    labels = [c["label"] for c in cases]
    if label not in labels:
        sys.exit(f"build_context_figure: --default-case {label} is not one of the cases {labels}")
    return labels.index(label)


def site_rms(sites):
    """Panel C's sites in panel E's units: c4_convergence's per-site norm (over 20 AA) of the family-balanced mean
    shift, and its placebo values, as an RMS Δγ per amino acid (÷√19, as effect_shifts.py's site RMS)."""
    s = 1 / np.sqrt(19)
    return [{("rms" if k == "norm" else k): (r(v * s) if k in ("norm", "placebo", "placebo_q95") else v)
             for k, v in site.items()} for site in sites]


def build(args):
    emb = json.loads(pathlib.Path(args.embedding).read_text())
    sh = json.loads(pathlib.Path(args.shifts).read_text())
    cv = json.loads(pathlib.Path(args.convergence).read_text())
    with open(args.auspice) as fh:
        auspice = json.load(fh)
    ids, parent, clade, pathway, tip = walk(auspice)

    data = {
        "dataset": args.dataset, "label": args.label,
        "colors": {
            "clade": color_rows(CLADES, CLADE_COLORS, CLADE_NAMES)
            + color_rows(["other"], CLADE_COLORS, CLADE_NAMES, start=len(CLADES)),
            "pathway": color_rows(PATHWAYS, PATHWAY_COLORS),
        },
        "embedding": embedding_panel(emb, ids, parent, clade, pathway, args.per_cell, args.seed)
        | {"origins": origin_arrows(emb, cv, ids, parent, pathway, tip)},
        "convergence": {k: cv[k] for k in ("summary", "placebo_alignment", "families")}
        | {"sites": site_rms(cv["sites"]),
           "origins": [{k: o[k] for k in ("family", "alignment", "n_c4_tips")} for o in cv["origins"]],
           "n_sites": cv["_meta"]["n_confident_columns"]},
        "decay": sh["distance_decay"],
        "cases": sh["cases"],
        "default_case": default_case(sh["cases"], args.default_case),
        "summary": {"anchor": sh["_meta"]["anchor"], "fp16_floor": sh["_meta"]["fp16_floor"],
                    "single_aa": sh["summary"]["single_aa"]["confident"]["rms_all"],
                    "recurrent": {k: sh["recurrent"][k] for k in ("n_identities", "within_corr", "null_corr")}},
        "kappa": sh["_meta"]["kappa"],
    }
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.dataset}.json"
    out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    meta_path = out_dir.parent / "meta.json"
    meta = {"datasets": [], "default": args.dataset}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    meta["datasets"] = [d for d in meta.get("datasets", []) if d.get("id") != args.dataset]
    meta["datasets"].append({"id": args.dataset, "label": args.label})
    meta["datasets"].sort(key=lambda d: d["id"])
    meta.setdefault("default", args.dataset)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"WROTE {out} ({out.stat().st_size / 1e3:.0f} kB): {data['embedding']['n_sample']} embedding points, "
          f"{data['embedding']['n_tree']} tree nodes, {len(data['cases'])} cases; upserted {meta_path}",
          flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True, help="source-data/context/preference_embedding.json")
    ap.add_argument("--convergence", required=True, help="source-data/context/c4_convergence.json")
    ap.add_argument("--shifts", required=True, help="source-data/context/effect_shifts.json")
    ap.add_argument("--auspice", required=True, help="rbcL.auspice.json (clade / pathway / parents, color scales)")
    ap.add_argument("--dataset", default="rubisco")
    ap.add_argument("--label", default="Rubisco large subunit (rbcL) context dependence")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-cell", type=int, default=600, help="panel A cap per clade x pathway cell")
    ap.add_argument("--default-case", help="label of the case panel C opens on (default: the first)")
    ap.add_argument("--seed", type=int, default=0)
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
