#!/usr/bin/env python3
"""Write the lattice report card for one manifold ``kind: small`` checkpoint on one eval set.

Usage (in the manifold env):
    report_card.py --ckpt <checkpoint dir> --eval <draw>.npz --out <card.json> [--name <run>]
                   [--mu-head-from <checkpoint dir>] [--flat-mu] [--device cuda|cpu]

``--mu-head-from`` scores with a FIXED external μ head (contour's Exp A protocol for λ=0 trunks, whose own μ
head never trains); ``--flat-mu`` scores with uniform μ. The card schema matches contour's
``report_card_v2`` (``model, kappa, lambda, arms, oracle, recovery_gate``), so ``scripts/build_metrics_data.py``
consumes it unchanged. See ``card.py`` for the protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--mu-head-from", default=None)
    ap.add_argument("--flat-mu", action="store_true")
    ap.add_argument("--lambda", dest="lam", type=float, default=None, help="override the stamped λ")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from manifold.eval.card import load_card_model

    model = load_card_model(args.ckpt, device=args.device)
    mu_head = None
    if args.mu_head_from:
        mu_head = load_card_model(args.mu_head_from, device=args.device).mu_head
    lam = args.lam if args.lam is not None else float(model.config.lambda_subst)
    ev = dict(np.load(args.eval))
    sc = card.Scorer(model, args.device, mu_head=mu_head, flat_mu=args.flat_mu)
    name = args.name or Path(args.ckpt.rstrip("/")).name
    out = card.score(sc, ev, model_name=name, lam=lam)
    out["mu_head_from"] = args.mu_head_from
    out["eval"] = json.loads(str(ev["meta"]))["draw"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    if out.get("diverged"):                       # written (so the run is on record), and said loudly
        print(f"{name} | DIVERGED: non-finite model outputs {out['diverged']} -- the card has no metrics", flush=True)
        return

    def metric(f, a, m):                          # card.agg sets a metric to None when it has no finite values
        v = ((out["arms"][f][a] or {}).get(m) or {}).get("mean")
        return "n/a" if v is None else f"{v:.3f}"

    print(f"{name} | κ={out['kappa']:.4f} λ={lam:.3f} | " + " ".join(
        f"{f}/{a}: ig={metric(f, a, 'info_gain')} ρ={metric(f, a, 'spearman')}"
        for f in card.FAMILIES for a in ("clade", "ligand") if out["arms"][f][a]), flush=True)


if __name__ == "__main__":
    main()
