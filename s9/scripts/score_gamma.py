#!/usr/bin/env python3
"""Score every substitution in a corpus by its predicted scaled selective coefficient gamma = kappa*ell,
aggregated per branch (``child_id``), for annotating an Auspice tree.

Usage:
    score_gamma.py --corpus <substitutions.jsonl.zst> --ckpt <model.safetensors> \
        [--group s9-crossphylum] [--bs 16] [--mu-head contextual] [--z-source none] \
        [--esmc-name esmc_600m] --out <branch_fitness.json>

This is the DFE scoring path of ``manifold.eval.card.dfe`` (same model construction, same single
fixation-regime kappa, same fp32 forward, same gamma = kappa*ell) but emitting **per-record** gamma keyed by
the branch it sits on, rather than the aggregated foreground/background histograms. One corpus record is one
observed substitution on one branch (parent -> child); gamma for the *observed* candidate is summed over the
records that share a ``child_id`` to give that branch's fitness delta. Synonymous / nonsense moves have
var==ref by construction, so ell=0 -> gamma=0 and they contribute nothing to the sum (correct for an
amino-acid fitness delta).

Because ``SubstitutionDataset`` emits one item per non-blank JSONL line in file order (split=None keeps every
record), ``items`` is 1:1 and order-aligned with a raw pass over the corpus, which is how each item's
``child_id`` (dropped from ``SubstItem``) is recovered. Each unique parent ORF is forwarded once and its
candidate-gamma vector reused across all of its records.

Output ``branch_fitness.json``:
    {"<child_id>": {"branch_fitness": <sum gamma>, "n_subs": <records summed>}, ...}
plus a ``_meta`` entry (kappa, totals, and the DFE calibration sanity numbers). Runs on a CUDA GPU host in
the manifold env (imports manifold + torch); not laptop-runnable.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from manifold.data.io import open_text
from manifold.data.substitution_data import SubstitutionDataset, collate_substitutions
from manifold.eval.card import group_map, load_model
from manifold.losses.substitution import substitution_log_odds


def _child_ids(corpus: str) -> list[str]:
    """Read the per-record ``child_id`` in file order (the join key to Auspice ``node_id``)."""
    out = []
    with open_text(corpus) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line)["child_id"])
    return out


@torch.no_grad()
def score(corpus: str, ckpt: str, *, group: str, bs: int, mu_head: str, z_source: str, esmc_name: str):
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    gm = group_map(corpus, group)
    n_groups = max(1, len(gm))
    model = load_model(ckpt, esmc_name=esmc_name, n_groups=n_groups, mu_head=mu_head, z_source=z_source)

    # ONE fixation-regime kappa, selected exactly as card.dfe(): the ``*_internal`` stratum if present, else
    # the single group. For the pooled single-group S9 corpus this is the one shared kappa.
    kappa_arr = model.readout.kappa().flatten().detach().cpu().numpy()
    kgroup = next((g for g in gm if g.endswith("_internal")), None) or next(iter(gm))
    kdfe = float(kappa_arr[gm[kgroup]])
    print(f"group_map={gm} n_groups={n_groups} kappa_group={kgroup} kappa={kdfe:.4f}", flush=True)

    items = SubstitutionDataset(corpus, model.trunk, group_map=gm, split=None).items
    child_ids = _child_ids(corpus)
    if len(items) != len(child_ids):
        sys.exit(f"score_gamma: item/record count mismatch ({len(items)} items vs {len(child_ids)} records) "
                 f"- SubstitutionDataset is not 1:1 with the corpus; cannot join child_id by order.")

    # Forward each unique parent ORF once; reuse its candidate-gamma vector for all of its records.
    by_parent = {}
    for it in items:
        by_parent.setdefault(it.orf_dna, it)
    uniq = list(by_parent.values())
    print(f"records={len(items)} unique_parents={len(uniq)}", flush=True)

    gamma_by_parent: dict[str, np.ndarray] = {}
    for s in range(0, len(uniq), bs):
        chunk = uniq[s:s + bs]
        b = collate_substitutions(chunk, model.trunk.tokenizer).to(dev)
        logp = torch.log_softmax(model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
        ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id).float().cpu().numpy()
        for i, it in enumerate(chunk):
            n = len(it.pos)
            gamma_by_parent[it.orf_dna] = kdfe * ell[i, :n]

    # Aggregate observed-candidate gamma per branch (child_id).
    agg: dict[str, dict] = {}
    obs_nonsyn = []                                                # for the DFE calibration sanity check
    for it, cid in zip(items, child_ids):
        o = int(it.observed)
        g = float(gamma_by_parent[it.orf_dna][o])
        e = agg.setdefault(cid, {"branch_fitness": 0.0, "n_subs": 0})
        e["branch_fitness"] += g
        e["n_subs"] += 1
        if int(it.role[o]) == 0:
            obs_nonsyn.append(g)

    obs_nonsyn = np.asarray(obs_nonsyn)
    meta = {
        "kappa": kdfe, "kappa_group": kgroup,
        "n_records": len(items), "n_branches": len(agg),
        "n_observed_nonsyn": int(obs_nonsyn.size),
        "observed_nonsyn_median_gamma": float(np.median(obs_nonsyn)) if obs_nonsyn.size else None,
        "observed_nonsyn_frac_pos": float((obs_nonsyn > 0).mean()) if obs_nonsyn.size else None,
    }
    print("calibration:", json.dumps(meta), flush=True)
    return agg, meta


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ckpt", required=True, help="model.safetensors (or a checkpoint dir, or 'init')")
    ap.add_argument("--group", default="s9-crossphylum")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--mu-head", default="contextual")
    ap.add_argument("--z-source", default="none")
    ap.add_argument("--esmc-name", default="esmc_600m")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    agg, meta = score(args.corpus, args.ckpt, group=args.group, bs=args.bs,
                      mu_head=args.mu_head, z_source=args.z_source, esmc_name=args.esmc_name)
    out = {"_meta": meta, **agg}
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"WROTE {args.out} ({len(agg)} branches)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
