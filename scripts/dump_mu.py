#!/usr/bin/env python3
"""Dump the model's per-parent mutation spectrum mu (the contextual MuHead) for every unique parent ORF of a corpus.

Usage:
    dump_mu.py --corpus <substitutions.jsonl.zst> --ckpt <model.safetensors> --out <mu.json> [--bs 256]

The substitution readout weights each single-nt candidate m by mu(m) * phi(kappa*ell(m)), where mu is
``KappaReadout.mu_from_spectrum``: the MuHead's 12 raw logits u over nucleotide-change types (MUT_ORDER), centred
and exponentiated, w = exp(u - mean(u)), gathered by the candidate's change type. This writes w per parent so the
mutation-selection analyses can reuse exactly the mu the landscape (gamma) was trained against.

Output ``mu.json``: {"_meta": {"mut_order": [...], "n_parents", ...}, "mu": {"<parent_id>": [12 weights], ...}}.
Runs in the manifold env (imports manifold + torch); the MuHead is tiny, so a CPU works too, just slower.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file

from manifold.data.genetic_code import MUT_ORDER
from manifold.data.io import open_text
from manifold.eval.card import load_model

DNA = {"A": 0, "C": 1, "G": 2, "T": 3}          # manifold.data.substitution_data._DNA_MAP; pad = 4
PAD = 4


@torch.no_grad()
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--esmc-name", default="esmc_600m")
    args = ap.parse_args(argv)

    model = load_model(args.ckpt, esmc_name=args.esmc_name, mu_head="contextual")
    head = getattr(model, "mu_head", None)
    if not isinstance(head, torch.nn.Module):
        sys.exit("dump_mu: the model has no contextual mu_head")
    # load_model loads non-strictly: require every MuHead tensor to be present in the checkpoint
    have = {k for k in load_file(args.ckpt) if k.startswith("mu_head.")}
    want = {f"mu_head.{k}" for k in head.state_dict()}
    if want - have:
        sys.exit(f"dump_mu: checkpoint lacks MuHead weights {sorted(want - have)[:5]}")
    dev = next(head.parameters()).device

    orfs: dict[str, str] = {}
    with open_text(args.corpus) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                orfs.setdefault(rec["parent_id"], rec["orf_nt"])
    pids = list(orfs)
    print(f"parents={len(pids)} device={dev}", flush=True)

    out = {}
    for s in range(0, len(pids), args.bs):
        chunk = pids[s:s + args.bs]
        L = max(len(orfs[p]) for p in chunk)
        ids = torch.full((len(chunk), L), PAD, dtype=torch.long)
        mask = torch.zeros(len(chunk), L, dtype=torch.bool)
        for b, p in enumerate(chunk):
            x = torch.tensor([DNA.get(ch, PAD) for ch in orfs[p]], dtype=torch.long)
            ids[b, :x.numel()] = x
            mask[b, :x.numel()] = x != PAD
        u = head(ids.to(dev), mask.to(dev)).float()
        w = (u - u.mean(-1, keepdim=True)).exp().cpu().numpy()        # = KappaReadout.mu_from_spectrum weights
        for p, row in zip(chunk, w):
            out[p] = [round(float(v), 6) for v in row]

    W = np.array(list(out.values()))
    meta = {"mut_order": list(MUT_ORDER), "n_parents": len(out), "ckpt": args.ckpt,
            "median_weights": [round(float(v), 4) for v in np.median(W, axis=0)]}
    print("median mu by type:", dict(zip(MUT_ORDER, meta["median_weights"])), flush=True)
    with open(args.out, "w") as fh:
        json.dump({"_meta": meta, "mu": out}, fh, separators=(",", ":"))
    print(f"WROTE {args.out} ({len(out)} parents)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
