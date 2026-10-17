#!/usr/bin/env python3
"""Report-card metrics along a run: card every saved checkpoint (or every k-th) on one eval draw.

Usage (manifold env, on the GPU host):
    heldout_curve.py --runs <run dir>... --eval <draw>.npz --out <curve.jsonl> [--every 1000]
                     [--mu-head-from <checkpoint dir>] [--lambda-zero-only-mu]

For each ``<run dir>/checkpoint-<N>/`` (N a multiple of ``--every``) writes one JSONL row: run, step, κ, and
families-pooled (n_ligands-weighted) info gain / rank quantile / nonsyn Spearman per arm, then prints a compact
table of the held-out arms. ``--mu-head-from`` scores runs whose own μ head is untrained (λ = 0) with a fixed
external one, as the card protocol does. Shows whether held-out performance is still climbing late in training.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import card  # noqa: E402

ARMS = {"train": ["train_indep", "train_phylo"], "clade": ["clade"], "trajectory": ["trajectory"],
        "ligand": ["ligand"]}


def pooled(c, arms, key):
    num = den = 0.0
    for fam in card.FAMILIES:
        for a in arms:
            cell = c["arms"][fam].get(a)
            if cell and cell.get(key):
                num += cell[key]["mean"] * cell["n_ligands"]
                den += cell["n_ligands"]
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--min-step", type=int, default=0)
    ap.add_argument("--max-step", type=int, default=10**9)
    ap.add_argument("--mu-head-from", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from manifold.eval.card import load_card_model

    ev = dict(np.load(args.eval))
    ext = load_card_model(args.mu_head_from, device=args.device).mu_head if args.mu_head_from else None
    out = open(args.out, "a")
    for run in args.runs:
        ck = sorted((int(m.group(1)), p) for p in Path(run).glob("checkpoint-*")
                    if (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and (p / "model.safetensors").exists())
        for step, p in ck:
            if (step % args.every and step != ck[-1][0]) or not args.min_step <= step <= args.max_step:
                continue
            model = load_card_model(str(p), device=args.device)
            lam = float(model.config.lambda_subst)
            sc = card.Scorer(model, args.device, mu_head=ext if lam == 0 else None)
            c = card.score(sc, ev, model_name=Path(run).name, lam=lam)
            row = {"run": Path(run).name, "step": step, "kappa": c["kappa"], "lambda": lam,
                   **{f"{arm}_{k}": pooled(c, a, k) for arm, a in ARMS.items()
                      for k in card.CARD_METRICS}}
            out.write(json.dumps(row) + "\n"); out.flush()
            print(f"{row['run']:>22} {step:>6} κ={row['kappa']:.3f} | " + " | ".join(
                f"{arm} ig {row[arm + '_info_gain']:.3f} ρ {row[arm + '_spearman']:.3f}"
                for arm in ("clade", "trajectory", "ligand")), flush=True)
            del model


if __name__ == "__main__":
    main()
