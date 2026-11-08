#!/usr/bin/env python3
"""Distill the neutral-network seam into the ``manuscript/viz/neutral-network`` component's data (laptop, stdlib).

Reads the committed seam (``fixations.json``, written by ``s9/scripts/neutral_network.py`` and promoted by hand) and
writes ``data/<dataset>.json`` plus the component's ``meta.json``, for the primary set of fixations the seam names.
One row of three panels (spec: notes/2026-11-08-s9-neutral-network-fixations-spec.md):

  A  closings and openings per fixation   the distributions of mutations closed and opened by one fixation
  B  where effects shift                  mean shift at the k-th nearest unchanged site, by sequence and by 3D
                                          distance, against a random-site null
  C  by the fixation's effect             net mutations opened per fixation (opened - closed) in a window of width 1
                                          sliding along its own effect, centers from -3 to +3

    build_neutral_network_figure.py --seam s9/source-data/neutral-network/fixations.json --dataset actino \
        --label "Ribosomal protein S9: what one fixation does" --out-dir manuscript/viz/neutral-network/data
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
    ap.add_argument("--seam", required=True, help="fixations.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    seam = json.loads(pathlib.Path(args.seam).read_text())
    S = seam["sets"][seam["primary"]]
    a, b, c = S["a"], S["b"], S["c"]
    out = {
        "dataset": args.dataset, "label": args.label, "primary": seam["primary"],
        "allowed": seam["_meta"]["allowed_gamma_gt"],
        "a": {"fixations": a["fixations"], "hist": {k: [r(v, 4) for v in h] for k, h in a["hist"].items()},
              "geometric": [r(v, 4) for v in a["fits"]["geometric"]], "pooled_mean": r(a["fits"]["pooled_mean"], 3),
              "closed": tri(a["closed"], 3),
              "opened": tri(a["opened"], 3), "no_change": r(a["no_change"], 3), "allowed_set": r(a["allowed_set"], 1),
              "spearman": r(a["spearman"], 3)},
        "b": {"fixations": b["fixations"], "k": b["k"],
              "curves": {k: [tri(row) for row in v] for k, v in b["curves"].items()},
              "median_distance": b["median_distance"], "nearest": b["nearest"],
              "shares": {k: tri(v, 3) for k, v in b["shares"].items()}},
        "c": {"width": S["c_window"]["width"],
              "windows": [{"x": row["center"], "fixations": row["fixations"], "closed": tri(row["closed"], 3),
                           "opened": tri(row["opened"], 3), "net": tri(row["net"], 3)}
                          for row in S["c_window"]["windows"]]},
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
