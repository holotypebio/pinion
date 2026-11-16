#!/usr/bin/env python3
"""Distill the hillside seam into the ``manuscript/viz/hillside`` component's data (laptop, stdlib).

Reads the committed seam (``hillside.json``, written by ``s9/scripts/hillside.py`` and promoted by hand) and writes
``data/<dataset>.json`` plus the component's ``meta.json``. Two rows of three panels
(spec: notes/2026-11-08-s9-hillside-spec.md):

  A  the contour             every observed tip's altitude below its peak, in tree order (running quantiles), against
                             the drift-selection expectation
  B  the off-peak sites      the share of tips off peak at each site along the sequence
  C  sites times gap         each tip's altitude as sites off peak times their mean gap: the tips' density, GTDB
                             families, curves of equal altitude and the drift-selection expectation
  D  the available set turns  mutations closed and opened per fixation at the sites it leaves unchanged (two
     over                    histogram lines and a geometric)
  E  what a step opens and   closings and openings per unchanged site by 3D distance from the fixed site, against a
     closes elsewhere        random site
  F  couplings are contacts  the coupling map from fixations against the 8FR8 contacts

    build_hillside_figure.py --seam s9/source-data/neutral-network/hillside.json --dataset actino \\
        --label "Ribosomal protein S9: the hillside (Actinomycetota)" --out-dir manuscript/viz/hillside/data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


def r(x, d=4):
    return None if x is None else round(float(x), d)


def tri(t, d=4):
    return [r(v, d) for v in t]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seam", required=True, help="hillside.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    s = json.loads(pathlib.Path(args.seam).read_text())
    a, an, fp, cp = s["contour"], s["anatomy"], s["footprint"], s["coupling"]
    tv, sm = s["turnover"], s["summary"]
    # only what the component draws; the summary numbers stay in the seam and the README
    out = {
        "dataset": args.dataset, "label": args.label, "primary": s["primary"],
        "contour": {"tips": a["tips"], "x": a["x"], "q": a["q"], "expected": a["expected"]},
        "anatomy": {"sites": [[x["residue"], r(x["share_off"], 3), r(x["deficit_when_off"], 2)] for x in an["sites"]
                              if x["residue"] is not None]},
        "summary": {"k_median": sm["k_median"], "D_median": r(sm["D_median"], 2), "expected": sm["expected"],
                    "density": sm["density"],
                    "families": [{"family": f["family"], "order": f["order"], "tips": f["tips"], "k": r(f["k"], 2),
                                  "gap": r(f["gap"], 3), "D": r(f["D"], 2)} for f in sm["families"]]},
        "turnover": {"hist": {k: [r(v, 4) for v in h] for k, h in tv["hist"].items()},
                     "geometric": [r(v, 4) for v in tv["geometric"]], "pooled_mean": r(tv["pooled_mean"], 3),
                     "closed": tri(tv["closed"], 3), "opened": tri(tv["opened"], 3)},
        "footprint": {"classes": [{"label": c["label"], "closed": tri(c["closed"], 5), "opened": tri(c["opened"], 5),
                                   "null_closed": tri(c["null_closed"], 5), "null_opened": tri(c["null_opened"], 5)}
                                  for c in fp["classes"]]},
        "coupling": {"residues": [x["residue"] for x in cp["sites"]], "upper": cp["upper"], "lower": cp["lower"],
                     "top": [[t["i"], t["j"], t["contact"]] for t in cp["top"]]},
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
    print(f"WROTE {path} ({path.stat().st_size / 1e3:.0f} kB) + {meta_path}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
