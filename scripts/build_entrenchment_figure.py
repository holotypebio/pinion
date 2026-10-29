#!/usr/bin/env python3
"""Distill an entrenchment seam into the entrenchment figure data (viz/entrenchment), for either dataset.

Seams:
  rubisco  rubisco/source-data/context/entrenchment.json   (rubisco/scripts/entrenchment.py; the model on the rbcL
           tree: training and held-out clades, the context-free model as the reference)
  trellis  trellis/source-data/entrenchment.json           (trellis/scripts/entrenchment.py; the oracle and the model
           on the climb set's lattice walks: arm and phase are toggles)

Three panels:
  A  around a substitution: the median change in rate since arrival at each divergence, in ancestors that still
     carry the old residue (the substitution itself; the other alternatives) and in descendants that keep the new
     one (its reversion; onward changes). Ancestors run left of 0, descendants right.
  B  reversion share: of the next changes at the site, the share that return to the old residue by divergence,
     observed against the expectations with the current background and with the background frozen at arrival.
  C  forward vs reverse: gamma of each substitution against gamma of its reversal right after it (a fitness
     function forces the two to cancel).

Reads only the committed seam. A bin is drawn when at least --min-n substitutions reach it. Writes
``<out-dir>/<dataset>.json`` and upserts the component-root ``meta.json``.

    build_entrenchment_figure.py --entrenchment <seam> --dataset rubisco|trellis --out-dir viz/entrenchment/data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from palette import BLUE_RAMP, GRAY, ROLE  # noqa: E402

LABELS = {"rubisco": "Rubisco large subunit (rbcL) entrenchment",
          "trellis": "Lattice-protein entrenchment (trellis walks, oracle vs model)"}
ORACLE, MODEL, HELDOUT, NULL = ROLE["theory"], ROLE["primary"], ROLE["heldout"], ROLE["null"]
SOLID, DASHED, DOTTED = None, "5,3", "1.5,2.5"


def pts(k_mean, rows, min_n, sign=1, sd=None):
    """[{k, y, lo, hi, n}] for the bins with >= min_n substitutions (k negated for ancestors); y is each row's own
    statistic (``stat``: the median for rates, the mean for shares)."""
    out = []
    for j, (k, r) in enumerate(zip(k_mean, rows)):
        y = r.get(r.get("stat", "mean"))
        if k is None or y is None or r["n"] < min_n:
            continue
        p = {"k": round(sign * k, 3), "y": y, "lo": r["lo"], "hi": r["hi"], "n": r["n"]}
        if sd is not None and sd[j] is not None:
            p["sd"] = sd[j]
        out.append(p)
    return out


def seed_sd(cell, name, j):
    """sd over seeds of the per-seed statistic of quantity ``name`` (trellis: ``<name>_s<k>``) in bin j."""
    vals = []
    s = 0
    while f"{name}_s{s}" in cell:
        r = cell[f"{name}_s{s}"][j]
        v = r.get(r.get("stat", "mean"))
        if v is not None:
            vals.append(v)
        s += 1
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return round((sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5, 4)


def around_series(anc, desc, own_anc, alt_anc, own_desc, alt_desc, who, color, label, min_n, sd_names=None):
    """The substitution's own pair (ancestors: the substitution itself; descendants: its reversion) and the other
    alternatives, each through (0, 0), the moment of arrival."""
    out = []
    for kind, a_name, d_name, dash, what in (("own", own_anc, own_desc, SOLID, "the substitution, then its reversion"),
                                            ("alt", alt_anc, alt_desc, DASHED, "other alternatives")):
        sd_a = sd_d = None
        if sd_names and kind == "own":                       # the model's seed sd on its own pair
            sd_a = [seed_sd(anc, sd_names[0], j) for j in range(len(anc["k_mean"]))]
            sd_d = [seed_sd(desc, sd_names[1], j) for j in range(len(desc["k_mean"]))]
        left = pts(anc["k_mean"], anc[a_name], min_n, -1, sd_a)[::-1]
        right = pts(desc["k_mean"], desc[d_name], min_n, 1, sd_d)
        out.append({"key": f"{who}_{kind}", "label": label, "what": what, "color": color, "dash": dash,
                    "points": left + [{"k": 0.0, "y": 0.0, "lo": 0.0, "hi": 0.0, "n": None}] + right})
    return out


def share_series(cell, bins, min_n, specs):
    out = []
    for key, name, label, color, dash, mark in specs:
        p = []
        for j, (k, r) in enumerate(zip(cell["k_mean"], cell[name])):
            if k is None or r["mean"] is None or r["n"] < min_n:
                continue
            p.append({"k": round(k, 3), "bin": bins[j], "y": r["mean"], "lo": r["lo"], "hi": r["hi"], "n": r["n"]})
        out.append({"key": key, "label": label, "color": color, "dash": dash, "mark": mark, "points": p})
    return out


def build_rubisco(e, min_n):
    meta, rates, share = e["_meta"], e["rates"], e["share"]["internal"]["all"]
    around = []
    for arm, color, label in (("train", MODEL, "model, training clades"), ("heldout", HELDOUT, "model, held-out clades")):
        around += around_series(rates["ancestors"][arm], rates["descendants"][arm], "substitution", "alternatives",
                                "reversion", "onward", arm, color, label, min_n)
    sh = share_series(share, meta["event_labels"], min_n, [
        ("observed", "observed", "observed", GRAY["ink"], SOLID, "points"),
        ("current", "current", "model, current background", MODEL, SOLID, "line"),
        ("frozen", "frozen", "model, frozen at arrival", MODEL, DASHED, "line"),
        ("context_free", "context_free", "context-free model", NULL, SOLID, "line"),
        ("mutation_only", "mutation_only", "mutation only", NULL, DOTTED, "line"),
    ])
    asym = e["asymmetry"]
    view = {
        "around": {"series": around, "reference": {"label": "context-free model", "color": NULL}},
        "share": {"series": sh},
        "asym": {"edges": asym["hist"]["edges"], "counts": asym["hist"]["all"]["counts"],
                 "n_outside": asym["hist"]["all"]["n_outside"], "stats": asym["internal"]["all"],
                 "line_label": "any fitness function", "who": "model"},
        "counts": e["counts"],
    }
    return {"n_sites": meta["n_confident_columns"], "toggles": [], "views": {"": view}}


def build_trellis(e, min_n):
    meta = e["_meta"]
    views = {}
    for ph in meta["phases"]:
        for arm in ("trajectory", "ligand"):
            anc, desc = e["rates"][ph]["ancestors"][arm], e["rates"][ph]["descendants"][arm]
            around = (around_series(anc, desc, "oracle_substitution", "oracle_alternatives", "oracle_reversion",
                                    "oracle_onward", "oracle", ORACLE, "oracle", min_n)
                      + around_series(anc, desc, "model_substitution", "model_alternatives", "model_reversion",
                                      "model_onward", "model", MODEL, "model", min_n,
                                      sd_names=("model_substitution", "model_reversion")))
            sh = share_series(e["share"][ph][arm], meta["event_labels"], min_n, [
                ("observed", "observed", "observed", ORACLE, SOLID, "points"),
                ("oracle_current", "oracle_current", "oracle, current background", ORACLE, SOLID, "line"),
                ("oracle_frozen", "oracle_frozen", "oracle, frozen at arrival", ORACLE, DASHED, "line"),
                ("model_current", "model_current", "model, current background", MODEL, SOLID, "line"),
                ("model_frozen", "model_frozen", "model, frozen at arrival", MODEL, DASHED, "line"),
                ("mutation_only", "mutation_only", "mutation only", NULL, DOTTED, "line"),
            ])
            a = e["asymmetry"][ph][arm]
            views[f"{ph}|{arm}"] = {
                "around": {"series": around, "reference": {"label": "no change", "color": NULL}},
                "share": {"series": sh},
                "asym": {"edges": e["asymmetry"]["hist_edges"], "counts": a["hist"]["counts"],
                         "n_outside": a["hist"]["n_outside"], "stats": a["model"], "oracle": a["oracle"],
                         "line_label": "any fitness function", "who": "model"},
                "counts": e["counts"][ph][arm],
            }
    toggles = [
        {"key": "phase", "default": "plateau",
         "options": [{"key": "plateau", "label": f"plateau (step {meta['plateau_from']}+)"},
                     {"key": "climb", "label": f"climb (steps 1–{meta['plateau_from'] - 1})"}]},
        {"key": "arm", "default": "trajectory",
         "options": [{"key": "trajectory", "label": "held-out trajectory"},
                     {"key": "ligand", "label": "held-out ligand"}]},
    ]
    return {"n_sites": meta["n_other_sites"], "toggles": toggles, "views": views}


def build(args):
    e = json.loads(pathlib.Path(args.entrenchment).read_text())
    body = (build_rubisco if args.dataset == "rubisco" else build_trellis)(e, args.min_n)
    label = args.label or LABELS[args.dataset]
    data = {"dataset": args.dataset, "label": label, "min_n": args.min_n, "density": BLUE_RAMP, **body}
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.dataset}.json"
    out.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    meta_path = out_dir.parent / "meta.json"
    m = {"datasets": [], "default": args.dataset}
    if meta_path.exists():
        m = json.loads(meta_path.read_text())
    m["datasets"] = [d for d in m.get("datasets", []) if d.get("id") != args.dataset]
    m["datasets"].append({"id": args.dataset, "label": label})
    m["datasets"].sort(key=lambda d: d["id"])
    m.setdefault("default", args.dataset)
    meta_path.write_text(json.dumps(m, indent=2) + "\n")
    print(f"WROTE {out} ({out.stat().st_size / 1e3:.0f} kB); upserted {meta_path}", flush=True)
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrenchment", required=True, help="the dataset's committed entrenchment seam")
    ap.add_argument("--dataset", required=True, choices=sorted(LABELS))
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-n", type=int, default=20, help="substitutions a divergence bin needs to be drawn")
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
