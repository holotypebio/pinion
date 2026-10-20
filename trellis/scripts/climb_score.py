#!/usr/bin/env python3
"""Score a manifold ``kind: small`` checkpoint on the climb eval set, per keyframe and candidate (the climb figure).

Usage (in the manifold env):
    climb_score.py --ckpt <checkpoint dir> --card <its trained-draw card.json> --eval climb.npz --out <scores.npz>
                   [--device cpu] [--threads N]

κ is the model's own, read from its committed trained-draw card (report_card.py's one global κ, fit on the train
rung), so the model's γ = κ·ℓ is calibrated exactly as in the lattice figures; μ is the model's own μ head. Per
keyframe of ``build_climb_set.py``'s set it writes:

- ``omega_model``: the model's expected dN/dS at the keyframe, Σ_NS μ φ(γ) / Σ_NS μ over the nonsynonymous
  candidates (the manuscript's ω(x));
- ``g_cand``: the model's γ of every nonsynonymous candidate (nan elsewhere);
- ``ig_cand``: every nonsynonymous candidate's information gain were it the substitution, within the nonsynonymous
  pool (P renormalized over the nonsynonymous candidates, against the uniform pool), as the card's ``info_gain_ns``
  (nan elsewhere).

climb_summary.py averages ``g_cand`` and ``ig_cand`` over the exact next-substitution distribution.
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

NONSYN = 0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--card", required=True, help="the checkpoint's trained-draw card (its κ)")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's own)")
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from manifold.eval.card import load_card_model

    kappa = float(json.loads(Path(args.card).read_text())["kappa"])
    sc = card.Scorer(load_card_model(args.ckpt, device=args.device), args.device)
    ev = dict(np.load(args.eval))
    K, C = ev["roles"].shape
    omega = np.empty(K, np.float32)
    g_cand = np.full((K, C), np.nan, np.float32)
    ig_cand = np.full((K, C), np.nan, np.float32)
    for a in range(0, K, args.chunk):
        b = min(a + args.chunk, K)
        roles = torch.as_tensor(ev["roles"][a:b], dtype=torch.long, device=args.device)
        gam = kappa * torch.nan_to_num(sc.ell(ev["tokens"][a:b], ev["cand_p"][a:b], ev["cand_v"][a:b]), nan=0.0)
        mu = sc.mu(sc.u(ev["kf_nt"][a:b]), ev["mut_idx"][a:b], roles)
        p = card.p_from_gamma(gam, roles, mu)
        ns = roles == NONSYN
        nsf = ns.float()
        omega[a:b] = ((mu * card.torch_phi(gam) * nsf).sum(-1) / (mu * nsf).sum(-1)).cpu().numpy()
        p_ns = p * nsf
        p_ns = p_ns / p_ns.sum(-1, keepdim=True).clamp_min(card._FLOOR)
        ig = torch.log(p_ns.clamp_min(card._FLOOR)) + torch.log(nsf.sum(-1, keepdim=True))
        ns = ns.cpu().numpy()
        g_cand[a:b] = np.where(ns, gam.cpu().numpy(), np.nan)
        ig_cand[a:b] = np.where(ns, ig.cpu().numpy(), np.nan)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, omega_model=omega, g_cand=g_cand, ig_cand=ig_cand,
                        meta=np.array(json.dumps({"ckpt": args.ckpt, "kappa": kappa})))
    print(f"{Path(args.ckpt).name}: κ={kappa:.4f}, {K} keyframes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
