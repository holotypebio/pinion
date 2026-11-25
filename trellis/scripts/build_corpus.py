#!/usr/bin/env python3
"""Build the trellis training inputs from the fetched trellis-v2 upstream mirror.

Usage:
    build_corpus.py --upstream <dir> --ligands <ligands.txt> --out-dir <dir> [--n-max 2000|all] [--n-walks N]
                    [--val-cap 32000]

For each trained ligand, builds contour's ``--corpus mixed`` substitution table (phylo branches from the
labeled Auspice tree + a seeded ``--n-max``-transition subsample of the indep train shard, contour's 2000 by
default, ``all`` for every transition; whole-clade / whole-trajectory validation; train branches sharing a keyframe
with a test branch dropped). ``--n-walks N`` first keeps each ligand's first N walks of the shard, whole; the
workflow (rule trellis_build_corpus) builds with ``--n-walks 100 --n-max all``: 100 walks of 100 steps per ligand,
10 of them held out for validation. Writes:

- ``tables/<q>.npz``                the per-ligand tables (reused by ``build_eval_sets.py`` for the in-sample arms)
- ``corpus/substitutions.jsonl.zst`` manifold's compact substitutions schema over the train + val instances:
  ``split: train`` for training rows, ``split: test`` for contour's fixed 32k validation subsample (what
  manifold's card curve scores, hence checkpoint selection), ``split: val`` for the remaining validation rows
  (excluded from both). One ``group`` → one κ. Held-out clade instances are not in the corpus at all.
- ``mlm/full.faa.zst``              contour's full MLM stream: every training keyframe, instance-weighted
- ``mlm/id<θ>.faa.zst``             the stream dereplicated per ligand at protein Hamming d = round((1-θ)·18)
- ``corpus/summary.json``           counts per ligand + N_θ per thinning level
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lattice as lt  # noqa: E402

LEVELS = {"id100": 1.00, "id94": 0.94, "id89": 0.89, "id83": 0.83, "id72": 0.72, "id67": 0.67,
          "id61": 0.61, "id56": 0.56, "id50": 0.50}
GROUP = "trellis-v2"


def save_table(t: lt.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, ligand=np.array(t.ligand), kf_dna=np.array(t.kf_dna, dtype="S54"),
                        kf_ptr=t.kf_ptr, child=np.array(t.child, dtype="S54"), m0=t.m0, is_test=t.is_test,
                        is_val=t.is_val, sister=t.sister, source=t.source.astype("U5"))


def load_table(path: Path) -> lt.Table:
    z = np.load(path)
    return lt.Table(ligand=str(z["ligand"]), kf_dna=[k.decode() for k in z["kf_dna"]], kf_ptr=z["kf_ptr"],
                    child=[c.decode() for c in z["child"]], m0=z["m0"], is_test=z["is_test"],
                    is_val=z["is_val"], sister=z["sister"], source=z["source"])


def write_zst_lines(path: Path, lines) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=10)          # single-threaded, no checksum: byte-deterministic output
    with open(path, "wb") as fh, cctx.stream_writer(fh) as w:
        for line in lines:
            w.write(line.encode())


def sub_nt(parent: str, child: str) -> str:
    i = next(k for k, (a, b) in enumerate(zip(parent, child)) if a != b)
    return f"{parent[i]}{i + 1}{child[i]}"


def n_max_arg(s: str):
    """``--n-max``: a transition cap per ligand, or ``all`` (no cap)."""
    return None if s == "all" else int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, help="local mirror of trellis-trajectories-v2/")
    ap.add_argument("--ligands", required=True, help="trained ligand keys (q<ID>), one per line")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-max", type=n_max_arg, default=2000, help="indep transitions per ligand, or all")
    ap.add_argument("--n-walks", type=int, default=None,
                    help="keep the first N walks of each ligand's train shard, whole (default: every walk)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-cap", type=int, default=32000, help="validation rows scored by the card curve")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    man = lt.load_manifest(Path(args.upstream) / "parameters.json")
    lig_order = [l.strip() for l in Path(args.ligands).read_text().split() if l.strip()]
    assert len(set(lig_order)) == len(lig_order), "duplicate ligands"

    tables = {}
    for k, key in enumerate(lig_order):
        lp = lt.by_key(man, key)
        assert lp.split == "train", f"{key} is not a train-split ligand"
        t = lt.mixed_table(args.upstream, lp, n_max=args.n_max, n_walks=args.n_walks, val_frac=args.val_frac,
                           seed=args.seed)
        save_table(t, out / "tables" / f"{key}.npz")
        tables[key] = t
        print(f"  [{k + 1}/{len(lig_order)}] {key}: {t.n} inst | train {int(t.train_mask().sum())} | "
              f"val {int(t.val_mask().sum())} | clade {int(t.is_test.sum())}", flush=True)

    names = sorted(tables)                        # contour's iteration order (train rows, val cap, MLM stream)
    # contour's fixed validation subsample: default_rng(seed), cap // n_ligands rows per ligand, in `names` order
    vrng = np.random.default_rng(args.seed)
    val_eval = {}
    for n in names:
        rows = np.flatnonzero(tables[n].val_mask())
        if args.val_cap and len(rows) > args.val_cap // len(names):
            rows = vrng.choice(rows, args.val_cap // len(names), replace=False)
        val_eval[n] = set(int(r) for r in rows)

    def corpus_lines():
        for key in lig_order:
            t = tables[key]
            tr, va = t.train_mask(), t.val_mask()
            for r in range(t.n):
                if not (tr[r] or va[r]):
                    continue
                par, ch = t.kf_dna[t.kf_ptr[r]], t.child[r]
                split = "train" if tr[r] else ("test" if r in val_eval[key] else "val")
                yield json.dumps({"orf_nt": par, "orf_aa": lt.translate(par), "sub_nt": sub_nt(par, ch),
                                  "group": GROUP, "split": split, "ligand": key, "source": str(t.source[r])},
                                 separators=(",", ":")) + "\n"

    write_zst_lines(out / "corpus" / "substitutions.jsonl.zst", corpus_lines())

    tokens, ligs = lt.full_stream(tables, names)
    aa = np.array(list(lt.AA_ORDER))

    def faa(toks, keys):
        for i, (row, key) in enumerate(zip(toks, keys)):
            yield f">{key}|{i}\n{''.join(aa[row])}\n"

    write_zst_lines(out / "mlm" / "full.faa.zst", faa(tokens, ligs))
    n_theta = {"full": int(len(tokens))}
    for label, theta in LEVELS.items():
        d = lt.identity_to_d(theta)
        toks, keys = lt.clustered_stream(tokens, ligs, d, lig_order)
        write_zst_lines(out / "mlm" / f"{label}.faa.zst", faa(toks, keys))
        n_theta[label] = int(len(toks))
        print(f"  MLM {label} (d≤{d}): {len(tokens)} -> {len(toks)}", flush=True)

    summary = {
        "ligands": lig_order, "n_max": args.n_max, "val_frac": args.val_frac, "val_cap": args.val_cap,
        "seed": args.seed,
        "totals": {"train": int(sum(t.train_mask().sum() for t in tables.values())),
                   "val": int(sum(t.val_mask().sum() for t in tables.values())),
                   "val_eval": int(sum(len(v) for v in val_eval.values())),
                   "clade_test": int(sum(t.is_test.sum() for t in tables.values()))},
        "per_ligand": {k: {"n": int(t.n), "train": int(t.train_mask().sum()), "val": int(t.val_mask().sum()),
                           "clade": int(t.is_test.sum()), "sister": int(t.sister.sum()),
                           "phylo": int((t.source == "phylo").sum()), "indep": int((t.source == "indep").sum())}
                       for k, t in tables.items()},
        "mlm_n_theta": n_theta,
    }
    if args.n_walks is not None:                  # recorded only when set
        summary["n_walks"] = args.n_walks
    (out / "corpus" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["totals"]), json.dumps(n_theta), flush=True)


if __name__ == "__main__":
    main()
