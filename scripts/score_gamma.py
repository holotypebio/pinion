#!/usr/bin/env python3
"""Score every substitution in a corpus by its predicted scaled selective coefficient gamma = kappa*ell,
aggregated per branch (``child_id``), for annotating an Auspice tree.

Usage:
    score_gamma.py --corpus <substitutions.jsonl.zst> --ckpt <model.safetensors> \
        --group <group> [--bs 16] [--mu-head contextual] [--z-source none] \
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

Optional per-substitution outputs (off by default; used by the rubisco pathway-transition analysis):
  * ``--records-out <substitution_gamma.json>``: ``{"_meta": {...}, "gamma": [...], "percentile": [...]}``, one
    entry per corpus record in file order (join by line index; ``_meta.corpus_sha256`` is the sha256 of the
    decompressed corpus). ``gamma`` is the observed candidate's gamma (0 for synonymous/nonsense records).
    ``percentile`` is that gamma's mid-rank percentile among the parent's available nonsynonymous candidates
    (null for synonymous/nonsense records), which removes background-specific shifts in the candidate DFE.
  * ``--candidates-out <candidates.npz>``: every unique parent ORF's nonsynonymous candidate gammas (float16),
    their 0-based residue index (int16) and variant amino acid (ASCII uint8), concatenated with ``offsets``;
    ``pid``/``row`` map every corpus parent_id to its row. Large (a few hundred MB); keep it out of git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np
import torch

from manifold.data.io import open_text
from manifold.data.substitution_data import SubstitutionDataset, collate_substitutions
from manifold.eval.card import group_map, load_model
from manifold.losses.substitution import substitution_log_odds


def _record_keys(corpus: str) -> tuple[list[str], list[str], str]:
    """Read the per-record ``child_id`` and ``parent_id`` in file order (``child_id`` is the join key to Auspice
    ``node_id``), plus the sha256 of the decompressed corpus lines."""
    child, parent = [], []
    h = hashlib.sha256()
    with open_text(corpus) as fh:
        for line in fh:
            h.update(line.encode())
            line = line.strip()
            if line:
                rec = json.loads(line)
                child.append(rec["child_id"])
                parent.append(rec["parent_id"])
    return child, parent, h.hexdigest()


@torch.no_grad()
def score(corpus: str, ckpt: str, *, group: str, bs: int, mu_head: str, z_source: str, esmc_name: str,
          detail: bool = False):
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    gm = group_map(corpus, group)
    n_groups = max(1, len(gm))
    model = load_model(ckpt, esmc_name=esmc_name, n_groups=n_groups, mu_head=mu_head, z_source=z_source)

    # ONE fixation-regime kappa, selected exactly as card.dfe(): the ``*_internal`` stratum if present, else
    # the single group. For a single-group corpus (pooled S9, rubisco) this is the one shared kappa.
    kappa_arr = model.readout.kappa().flatten().detach().cpu().numpy()
    kgroup = next((g for g in gm if g.endswith("_internal")), None) or next(iter(gm))
    kdfe = float(kappa_arr[gm[kgroup]])
    print(f"group_map={gm} n_groups={n_groups} kappa_group={kgroup} kappa={kdfe:.4f}", flush=True)

    ds = SubstitutionDataset(corpus, model.trunk, group_map=gm, split=None)
    items = ds.items
    child_ids, parent_ids, corpus_sha = _record_keys(corpus)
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
    rec_gamma, rec_pct = [], []                                    # per-record detail (detail=True only)
    sorted_nonsyn: dict[str, np.ndarray] = {}                      # parent ORF -> sorted nonsyn candidate gammas
    for it, cid in zip(items, child_ids):
        o = int(it.observed)
        gv = gamma_by_parent[it.orf_dna]
        g = float(gv[o])
        e = agg.setdefault(cid, {"branch_fitness": 0.0, "n_subs": 0})
        e["branch_fitness"] += g
        e["n_subs"] += 1
        nonsyn = int(it.role[o]) == 0
        if nonsyn:
            obs_nonsyn.append(g)
        if detail:
            pct = None
            if nonsyn:
                s = sorted_nonsyn.get(it.orf_dna)
                if s is None:
                    s = sorted_nonsyn[it.orf_dna] = np.sort(gv[np.asarray(it.role) == 0])
                lo, hi = np.searchsorted(s, gv[o], "left"), np.searchsorted(s, gv[o], "right")
                pct = round(float((lo + hi) / 2 / s.size), 5)              # mid-rank percentile
            rec_gamma.append(round(g, 4) if nonsyn else 0)
            rec_pct.append(pct)

    obs_nonsyn = np.asarray(obs_nonsyn)
    meta = {
        "kappa": kdfe, "kappa_group": kgroup,
        "n_records": len(items), "n_branches": len(agg),
        "n_observed_nonsyn": int(obs_nonsyn.size),
        "observed_nonsyn_median_gamma": float(np.median(obs_nonsyn)) if obs_nonsyn.size else None,
        "observed_nonsyn_frac_pos": float((obs_nonsyn > 0).mean()) if obs_nonsyn.size else None,
    }
    print("calibration:", json.dumps(meta), flush=True)
    if not detail:
        return agg, meta

    records = {"_meta": {**meta, "corpus_sha256": corpus_sha}, "gamma": rec_gamma, "percentile": rec_pct}
    # Per-parent nonsynonymous candidate gammas, one row per unique parent ORF; every parent_id maps to a row.
    aa_lut = np.zeros(max(ds.aa_to_id.values()) + 1, dtype=np.uint8)   # token id -> ASCII amino-acid letter
    for aa, tid in ds.aa_to_id.items():
        if len(aa) == 1:
            aa_lut[tid] = ord(aa)
    row_of, offsets, cg, cp, cv = {}, [0], [], [], []
    for it in uniq:
        m = np.asarray(it.role) == 0
        row_of[it.orf_dna] = len(row_of)
        cg.append(gamma_by_parent[it.orf_dna][m].astype(np.float16))
        cp.append(np.asarray(it.pos)[m].astype(np.int16))
        cv.append(aa_lut[np.asarray(it.var_id)[m]])
        offsets.append(offsets[-1] + int(m.sum()))
    pid_row = {}
    for it, pid in zip(items, parent_ids):
        pid_row.setdefault(pid, row_of[it.orf_dna])
    candidates = {
        "offsets": np.asarray(offsets, dtype=np.int64), "gamma": np.concatenate(cg),
        "pos": np.concatenate(cp), "var": np.concatenate(cv),
        "pid": np.asarray(list(pid_row), dtype="U32"), "row": np.asarray(list(pid_row.values()), dtype=np.int32),
        "kappa": np.float64(kdfe), "corpus_sha256": np.asarray(corpus_sha),
    }
    return agg, meta, records, candidates


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ckpt", required=True, help="model.safetensors (or a checkpoint dir, or 'init')")
    ap.add_argument("--group", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--mu-head", default="contextual")
    ap.add_argument("--z-source", default="none")
    ap.add_argument("--esmc-name", default="esmc_600m")
    ap.add_argument("--out", required=True)
    ap.add_argument("--records-out", help="per-record gamma + candidate percentile, corpus file order (JSON)")
    ap.add_argument("--candidates-out", help="per-parent nonsyn candidate gammas (npz); requires --records-out")
    args = ap.parse_args(argv)
    if args.candidates_out and not args.records_out:
        ap.error("--candidates-out requires --records-out")

    res = score(args.corpus, args.ckpt, group=args.group, bs=args.bs, mu_head=args.mu_head,
                z_source=args.z_source, esmc_name=args.esmc_name, detail=bool(args.records_out))
    agg, meta = res[0], res[1]
    out = {"_meta": meta, **agg}
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"WROTE {args.out} ({len(agg)} branches)", flush=True)
    if args.records_out:
        records, candidates = res[2], res[3]
        with open(args.records_out, "w") as fh:
            json.dump(records, fh, separators=(",", ":"))
        print(f"WROTE {args.records_out} ({len(records['gamma'])} records)", flush=True)
        if args.candidates_out:
            np.savez_compressed(args.candidates_out, **candidates)
            print(f"WROTE {args.candidates_out} ({candidates['offsets'].size - 1} parents, "
                  f"{candidates['gamma'].size} candidates)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
