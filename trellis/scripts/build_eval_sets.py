#!/usr/bin/env python3
"""Build the lattice report-card eval sets (keyframes, candidate structure, folded Δg, exact P_true).

Usage:
    build_eval_sets.py --upstream <dir> --tables <dir> --ligands <ligands.txt> --out-dir <dir> [--cores N]
    build_eval_sets.py --upstream <dir> --draws oodval --out-dir <dir> [--cores N]

Two draws, 64 sense keyframes per (ligand, arm), seed 0 (contour ``report_card_v2 --n-keyframes 64 --seed 0``):

- ``faithful``: contour's exact draw (``--seen 32 --heldout 16``): one ``default_rng(0)`` picks 32 train-split
  and 16 ood_test ligands per family from the WHOLE manifest — so the seen arms are mostly ligands the
  trained trunk never saw. Arms read each ligand's shards / labeled tree directly, as contour does. Used
  only to validate the replication against the committed contour cards.
- ``trained``: the manuscript's draw. Seen arms use every trained ligand (50 per family); the train arms
  sample the instances the model actually trained on (in-sample), the clade / trajectory arms are the
  held-out clades / independent test walks of those landscapes; the ligand arm uses every ood_test ligand.
- ``oodval``: only a held-out-ligand arm, for every ood_val ligand (8 simple + 7 complex), built like the trained
  draw's. The scaling figure's core50 draw appends it (subset_eval.py --add), so its held-out-ligand arm is all 50
  non-training ligands (25 + 25); nothing here selects on ood_val.

Writes ``<out-dir>/<draw>.npz`` (concatenated per-keyframe arrays + a segment table per (family, arm,
ligand)) and caches each segment's fold at ``<out-dir>/folds/<q>-<arm>-n64-s0-<sha1(keyframes)[:16]>.npz``,
contour's fold-cache name, so overlapping segments fold once and G3 can compare against contour's cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lattice as lt  # noqa: E402
from build_corpus import load_table  # noqa: E402

NT_ID = {c: i for i, c in enumerate("ACGT")}


def fold_path(folds: Path, key: str, arm: str, n: int, seed: int, h: str) -> Path:
    return folds / f"{key}-{arm}-n{n}-s{seed}-{h}.npz"


def _fold_ligand(task):
    """Worker: fold every uncached segment of one ligand (one conformation DB per worker)."""
    key, segs, folds = task
    for arm, kfs, path in segs:
        if Path(path).exists():
            continue
        dg = np.stack([lt.selection_coefficients(k, key) for k in kfs])
        tmp = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, dg=dg)
        tmp.rename(path)
    return key


def segments_for(draw, man, args, tables):
    """[(family, arm, Ligand, [(parent, child)...], kappa_rung)] for one draw."""
    out = []
    if draw == "faithful":
        picks = lt.pick_faithful(man, args.seen, args.heldout, args.seed)
        for fam in lt.FAMILIES:
            for i in picks[fam]["seen"]:
                lp = man[i]
                for arm in lt.SEEN_ARMS:
                    out.append((fam, arm, lp, lt.faithful_arm_pairs(args.upstream, lp, arm, args.n, args.seed),
                                arm.startswith("train_")))
            for i in picks[fam]["ood"]:
                lp = man[i]
                out.append((fam, "ligand", lp, lt.faithful_arm_pairs(args.upstream, lp, "ligand", args.n, args.seed),
                            False))
        return out, {fam: {k: [man[i].key for i in v] for k, v in picks[fam].items()} for fam in picks}
    if draw == "oodval":
        picks = {}
        for fam in lt.FAMILIES:
            ood = [man[i] for i in lt.manifest_ids(man, split="ood_val", family=fam)]
            picks[fam] = {"seen": [], "ood": [lp.key for lp in ood]}
            for lp in ood:
                out.append((fam, "ligand", lp, lt.faithful_arm_pairs(args.upstream, lp, "ligand", args.n, args.seed),
                            False))
        return out, picks
    trained = [lt.by_key(man, k) for k in args.lig_order]
    picks = {}
    for fam in lt.FAMILIES:
        seen = [lp for lp in trained if lp.family == fam]
        ood = [man[i] for i in lt.manifest_ids(man, split="ood_test", family=fam)]
        picks[fam] = {"seen": [lp.key for lp in seen], "ood": [lp.key for lp in ood]}
        for lp in seen:
            for arm in lt.SEEN_ARMS:
                out.append((fam, arm, lp, lt.trained_arm_pairs(args.upstream, lp, tables[lp.key], arm, args.n,
                                                               args.seed), arm.startswith("train_")))
        for lp in ood:
            out.append((fam, "ligand", lp, lt.faithful_arm_pairs(args.upstream, lp, "ligand", args.n, args.seed),
                        False))
    return out, picks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--tables", help="build_corpus.py tables/ dir (trained-draw train arms)")
    ap.add_argument("--ligands", help="the trained draw's seen ligands")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--draws", default="faithful,trained")
    ap.add_argument("--n", type=int, default=64, help="keyframes per (ligand, arm)")
    ap.add_argument("--seen", type=int, default=32, help="faithful draw: seen ligands per family")
    ap.add_argument("--heldout", type=int, default=16, help="faithful draw: ood ligands per family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cores", type=int, default=8)
    args = ap.parse_args()
    need_tables = "trained" in args.draws.split(",")
    if need_tables and not (args.tables and args.ligands):
        ap.error("the trained draw needs --tables and --ligands")
    args.lig_order = [l.strip() for l in Path(args.ligands).read_text().split() if l.strip()] if args.ligands else []

    out = Path(args.out_dir)
    folds = out / "folds"
    folds.mkdir(parents=True, exist_ok=True)
    man = lt.load_manifest(Path(args.upstream) / "parameters.json")
    tables = {k: load_table(Path(args.tables) / f"{k}.npz") for k in args.lig_order} if need_tables else {}

    draws = {}
    for draw in args.draws.split(","):
        segs, picks = segments_for(draw, man, args, tables)
        draws[draw] = (segs, picks)
        print(f"{draw}: {len(segs)} segments, {sum(len(s[3]) for s in segs)} keyframes", flush=True)

    # fold every distinct (ligand, arm, keyframe set) once, parallel over ligands
    work = {}
    for segs, _ in draws.values():
        for fam, arm, lp, pairs, _ in segs:
            kfs = [p for p, _ in pairs]
            path = fold_path(folds, lp.key, arm, args.n, args.seed, lt.keyframe_hash(kfs))
            lt.register(lp)
            if not path.exists():
                work.setdefault(lp.key, {})[str(path)] = (arm, kfs, str(path))
    tasks = [(key, list(v.values()), str(folds)) for key, v in work.items()]
    print(f"folding {sum(len(t[1]) for t in tasks)} segments over {len(tasks)} ligands on {args.cores} cores",
          flush=True)
    if tasks:
        import multiprocessing as mp
        lt._mj()
        with mp.get_context("fork").Pool(min(args.cores, len(tasks))) as pool:
            for k, key in enumerate(pool.imap_unordered(_fold_ligand, tasks)):
                print(f"  folded {key} [{k + 1}/{len(tasks)}]", flush=True)

    for draw, (segs, picks) in draws.items():
        cols = {k: [] for k in ("tokens", "kf_nt", "cand_p", "cand_v", "roles", "mut_idx", "tix", "dg", "p_true")}
        seg = {k: [] for k in ("family", "arm", "ligand", "start", "stop", "hash", "kappa_rung", "q_true", "ne")}
        pos = 0
        for fam, arm, lp, pairs, rung in segs:
            kfs = [p for p, _ in pairs]
            h = lt.keyframe_hash(kfs)
            dg = np.load(fold_path(folds, lp.key, arm, args.n, args.seed, h))["dg"]
            for (kf, ch), dgi in zip(pairs, dg):
                st = lt.candidate_structure(kf)
                cp, cv = lt.cand_index(kf)
                cols["tokens"].append(lt.encode_protein(st.parent))
                cols["kf_nt"].append([NT_ID[c] for c in kf])
                cols["cand_p"].append(cp); cols["cand_v"].append(cv)
                cols["roles"].append(st.roles); cols["mut_idx"].append(st.mut_idx)
                cols["tix"].append(lt.target_index(kf, ch))
                cols["dg"].append(dgi)
                cols["p_true"].append(lt.p_true(lp, kf, dgi))
            seg["family"].append(fam); seg["arm"].append(arm); seg["ligand"].append(lp.key)
            seg["start"].append(pos); seg["stop"].append(pos + len(pairs)); pos += len(pairs)
            seg["hash"].append(h); seg["kappa_rung"].append(rung)
            seg["q_true"].append(lp.q_vector); seg["ne"].append(lp.ne)
        arr = {
            "tokens": np.array(cols["tokens"], np.uint8), "kf_nt": np.array(cols["kf_nt"], np.uint8),
            "cand_p": np.array(cols["cand_p"], np.int8), "cand_v": np.array(cols["cand_v"], np.uint8),
            "roles": np.array(cols["roles"], np.int8), "mut_idx": np.array(cols["mut_idx"], np.int8),
            "tix": np.array(cols["tix"], np.int16), "dg": np.array(cols["dg"], np.float32),
            "p_true": np.array(cols["p_true"], np.float64),
            "seg_family": np.array(seg["family"]), "seg_arm": np.array(seg["arm"]),
            "seg_ligand": np.array(seg["ligand"]), "seg_start": np.array(seg["start"], np.int64),
            "seg_stop": np.array(seg["stop"], np.int64), "seg_hash": np.array(seg["hash"]),
            "seg_kappa_rung": np.array(seg["kappa_rung"], bool), "seg_q_true": np.array(seg["q_true"]),
            "seg_ne": np.array(seg["ne"], np.int64),
            "meta": np.array(json.dumps({"draw": draw, "n": args.n, "seed": args.seed, "picks": picks})),
        }
        np.savez_compressed(out / f"{draw}.npz", **arr)
        print(f"wrote {out / f'{draw}.npz'}: {pos} keyframes, {len(segs)} segments", flush=True)


if __name__ == "__main__":
    main()
