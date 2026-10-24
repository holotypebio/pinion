#!/usr/bin/env python3
"""An ablation arm's distribution of fitness effects over the primary's candidate pool (laptop; no GPU).

eval-card's ``dfe.json`` pairs a 200,000-value sample of the gamma of every *available* change (the background)
with the gamma of every *fixed* nonsynonymous change (the foreground). For the nucleotide arms the available pool
is the primary's: the single-nucleotide nonsynonymous changes of each distinct parent sequence in the corpus, so
their bundles compare directly. The amino-acid arm's own bundle instead counts all 19·L amino-acid changes, most of
which no single nucleotide change reaches. This script re-scores that arm's background over the primary's pool:

    gamma(i: r -> v) = kappa * (logp_i(v) - logp_i(r))

for every single-nucleotide nonsynonymous change of each distinct parent ORF (dnds_calibration.node_pool's
candidate grid), from the arm's per-node dump (scripts/dump_logp.py). The foreground is the arm's own (the
same fixations, in the same order, as the primary's). Writes a dfe.json with the same keys plus ``_meta``, and
checks that the pool holds exactly the primary's ``n_background_full`` changes and that the fixations line up.

    matched_pool_dfe.py --dump data/bundle/logp.aa.npz --bundle data/ablation/aa/dfe.json \\
        --anchor source-data/fitness-effects/dfe.json --corpus data/substitutions.jsonl.zst \\
        --auspice data/auspice/rbcL.auspice.json --out data/ablation/aa/dfe.matched.json

Run on a nucleotide arm's dump (e.g. the primary's logp.npz) it reproduces that arm's own bundle: the same pool
size, and a background sample drawn from the same distribution.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dnds_calibration import node_pool  # noqa: E402
from effect_shifts import N_SITES, Tables, Tree  # noqa: E402
from preference_profiles import Dump  # noqa: E402

SAMPLE = 200_000       # background values kept, as in eval-card's dfe.json


def corpus_parents(path):
    """Every parent id in the corpus (train and test), sorted."""
    import zstandard
    pids = set()
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            if line.strip():
                pids.add(json.loads(line)["parent_id"])
    return sorted(pids)


def available_gamma(dump, tree, pids):
    """gamma of every single-nt nonsynonymous change, one pool per distinct parent ORF (as eval-card counts)."""
    tabs = Tables(dump, tree)
    w, beta = np.ones(12), np.zeros((N_SITES, 20))       # mu and the additive model are unused here
    out, seen, missing = [], set(), 0
    for pid in pids:
        d = tree.index.get(pid)
        if d is None or not tabs.has(d):
            missing += 1
            continue
        orf = tabs.orf_nt(d)
        if orf in seen:
            continue
        seen.add(orf)
        n = tabs.di[d]
        role, g, _, _ = node_pool(orf, dump.logp(n), dump.ref(n), dump.col(n), w, beta, dump.kappa)
        out.append(g[role == 0].astype(np.float32))
    if missing:
        sys.exit(f"matched_pool_dfe: {missing} corpus parents are missing from the tree or the dump")
    return np.concatenate(out), len(seen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dump", required=True, help="the arm's per-node logp dump (scripts/dump_logp.py)")
    ap.add_argument("--bundle", required=True, help="the arm's own eval-card dfe.json (its fixed-change gamma)")
    ap.add_argument("--anchor", required=True, help="the primary's committed dfe.json (pool size + fixation rows)")
    ap.add_argument("--corpus", required=True, help="the pinned substitutions corpus (.jsonl.zst)")
    ap.add_argument("--auspice", required=True, help="the pinned Auspice tree (node ids -> dump rows)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    anchor = json.loads(pathlib.Path(args.anchor).read_text())
    bundle = json.loads(pathlib.Path(args.bundle).read_text())
    for k in ("foreground_nsub", "foreground_terminal"):
        if bundle[k] != anchor[k]:
            sys.exit(f"matched_pool_dfe: the bundle's {k} does not line up with the anchor's")

    dump = Dump(args.dump)
    if not np.isclose(dump.kappa, bundle["kappa"], rtol=0, atol=1e-6):
        sys.exit(f"matched_pool_dfe: dump kappa {dump.kappa} != bundle kappa {bundle['kappa']}")
    tree = Tree(args.auspice)
    pids = corpus_parents(args.corpus)
    g, n_seq = available_gamma(dump, tree, pids)
    print(f"{len(pids):,} corpus parents, {n_seq:,} distinct parent ORFs, {g.size:,} available changes", flush=True)
    if g.size != anchor["n_background_full"]:
        sys.exit(f"matched_pool_dfe: pool holds {g.size:,} changes, the anchor's {anchor['n_background_full']:,}")

    rng = np.random.default_rng(args.seed)
    bg = g[rng.choice(g.size, SAMPLE, replace=False)]
    fg = np.asarray(bundle["foreground"])
    print(f"kappa {dump.kappa:.4f}  available median {np.median(g):.3f} (sample {np.median(bg):.3f}), "
          f"{np.mean(g > 0):.4f} > 0  fixed median {np.median(fg):.3f}, {np.mean(fg > 0):.4f} > 0", flush=True)

    out = {
        "kappa": bundle["kappa"],
        "kappa_group": bundle["kappa_group"],
        "kappa_by_group": bundle["kappa_by_group"],
        "background": [float(x) for x in bg],
        "foreground": bundle["foreground"],
        "foreground_nsub": bundle["foreground_nsub"],
        "foreground_terminal": bundle["foreground_terminal"],
        "n_background_full": int(g.size),
        "n_foreground": bundle["n_foreground"],
        "_meta": {
            "background": "the primary's pool: single-nt nonsynonymous changes of each distinct parent ORF, "
                          "re-scored by this arm's dump (rubisco/scripts/matched_pool_dfe.py)",
            "foreground": "the arm's own eval-card dfe.json",
            "n_parent_orfs": n_seq,
            "seed": args.seed,
        },
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
