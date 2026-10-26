#!/usr/bin/env python3
"""The climb eval set: lineages indexed by their step along the climb (the climb figure).

Usage (repo root, a python with trellis-protein + numba + zstandard):
    build_climb_set.py --upstream <dir> --out <climb.npz> [--folds <dir>] [--heldout-splits ood_test,ood_val]
                       [--per-step 8] [--only q2,q4,...] [--seed 0] [--cores 8] [--dry-run]

Every trellis-v2 lineage starts from a random sequence and takes up to 100 single-nt substitutions: an
independent walk is 101 frames, and a tree is at most 100 substitutions deep from its root. Step t is the t-th
substitution: the keyframe is the sequence after t - 1 substitutions, the target the t-th.

The arms are balanced: every held-out ligand (each ``--heldout-splits`` ligand) is matched by one training ligand
of the same family and Ne (a seeded draw without replacement from the manifest's train split), so the three arms
share one family x Ne composition, and every arm samples ``--per-step`` (k) rows per ligand and step:

- ``clade`` (matched training ligands): the tree's held-out-clade branches into a node at depth t, up to k per step.
- ``trajectory`` (matched training ligands): k whole held-out walks (every step).
- ``ligand`` (the held-out ligands): k whole walks (every step).

Each keyframe's 162 candidates are folded (Δg) and the exact v2 next-substitution distribution (the ligand's q,
the haploid fixation law at its Ne: the law the lineages were simulated under) is stored, in build_eval_sets.py's
layout, plus each keyframe's ``step``, ``unit`` (the walk index, or the tree node the branch leads to) and
``source`` (0 tree, 1 walk). climb_summary.py averages γ and information gain over that distribution. Folds are
cached in chunks under ``--folds`` (default ``<out dir>/folds-climb``; keyed by ligand, arm and the chunk's
keyframes, so one cache serves any checkout), and an interrupted build resumes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lattice as lt  # noqa: E402

NT_ID = {c: i for i, c in enumerate("ACGT")}
ARM_CODE = {"clade": 1, "trajectory": 2, "ligand": 3}    # seeds each arm's draw (fixed: the fold cache keys on it)
CHUNK = 48                                    # keyframes per fold task (a ligand's conformation DB is ~6 s)
TREE, WALK = 0, 1
MAX_STEP = 100
CORE_S_PER_KEYFRAME = 7.4                     # measured fold cost on the CPU host (the dry run's ETA)


def node_depths(g) -> np.ndarray:
    """Substitutions from the root to each node (preorder: a parent's index precedes its children's)."""
    assert (g.parent < np.arange(g.n)).all(), "genealogy is not in preorder"
    d = np.zeros(g.n, np.int32)
    for i in range(g.n):
        if g.parent[i] >= 0:
            d[i] = d[g.parent[i]] + 1
    return d


def clade_rows(root, lp) -> list:
    """The tree's held-out-clade branches as (step, parent, child, node, source), under phylo_table's masks."""
    g = lt.build_genealogy(lt.load_auspice(root, lp))
    tab = lt.phylo_table(g, lp.key)
    pairs = sorted((int(g.parent[j]), j) for j in range(g.n) if g.has_event[j])   # phylo_table's row order
    depth = node_depths(g)
    out = []
    for r, (_, c) in enumerate(pairs):
        assert tab.child[r] == g.seq_dna[c]
        if tab.is_test[r]:
            out.append((int(depth[c]), tab.kf_dna[tab.kf_ptr[r]], tab.child[r], int(c), TREE))
    return out


def walk_rows(root, lp, split: str, n_walks: int, rng) -> list:
    """Every step of ``n_walks`` seeded walks from a ligand's ``split`` shard."""
    trajs = lt.indep_trajectories(root, lp, split)
    pick = sorted(rng.choice(len(trajs), size=min(n_walks, len(trajs)), replace=False))
    return [(j + 1, trajs[ti][j], trajs[ti][j + 1], int(ti), WALK) for ti in pick for j in range(len(trajs[ti]) - 1)
            if sum(a != b for a, b in zip(trajs[ti][j], trajs[ti][j + 1])) == 1]


def per_step(rows: list, k: int, rng) -> list:
    """Up to ``k`` seeded rows at every step, in step order."""
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    out = []
    for s in sorted(by):
        rs = by[s]
        out += [rs[i] for i in sorted(rng.choice(len(rs), size=min(k, len(rs)), replace=False))]
    return out


def matched_training(man: dict, heldout: list, seed: int) -> list:
    """One training ligand per held-out ligand, same family and Ne, drawn without replacement (seeded)."""
    rng = np.random.default_rng([seed, 1])
    pool = {}
    for i in lt.manifest_ids(man, split="train"):
        pool.setdefault((man[i].family, man[i].ne), []).append(i)
    out = []
    for key in heldout:
        lp = lt.by_key(man, key)
        cands = pool.get((lp.family, lp.ne), [])
        if not cands:
            raise ValueError(f"no training ligand left to match {key} ({lp.family}, Ne {lp.ne})")
        out.append(man[cands.pop(int(rng.integers(len(cands))))].key)
    return out


def sense(rows: list) -> list:
    return [r for r in rows if "*" not in lt.translate(r[1])]


def _fold_chunk(task):
    key, kfs, path = task
    if not Path(path).exists():
        dg = np.stack([lt.selection_coefficients(k, key) for k in kfs])
        tmp = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, dg=dg)
        tmp.rename(path)
    return key


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default=None, help="fold cache dir (default: <out dir>/folds-climb)")
    ap.add_argument("--heldout-splits", default="ood_test,ood_val")
    ap.add_argument("--per-step", type=int, default=8, help="rows per ligand and step (tree arm) / walks per ligand")
    ap.add_argument("--only", default=None, help="comma-separated held-out ligand keys (a pilot subset)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="report the keyframes and folds to do; no folding")
    args = ap.parse_args()

    man = lt.load_manifest(Path(args.upstream) / "parameters.json")
    heldout = sorted((man[i].key for split in args.heldout_splits.split(",") for i in lt.manifest_ids(man, split=split)),
                     key=lambda k: int(k[1:]))
    trained = matched_training(man, heldout, args.seed)          # matched on the full held-out set, then subset
    if args.only:
        keep = set(args.only.split(","))
        trained = [t for t, h in zip(trained, heldout) if h in keep]
        heldout = [h for h in heldout if h in keep]
    out = Path(args.out)
    folds = Path(args.folds) if args.folds else out.parent / "folds-climb"
    folds.mkdir(parents=True, exist_ok=True)

    segs = []                                                   # (family, arm, Ligand, rows)
    for key in trained:
        lp = lt.by_key(man, key)
        rng = {a: np.random.default_rng([args.seed, lp.id, ARM_CODE[a]]) for a in ("clade", "trajectory")}
        segs.append((lp.family, "clade", lp, per_step(sense(clade_rows(args.upstream, lp)), args.per_step,
                                                      rng["clade"])))
        segs.append((lp.family, "trajectory", lp,
                     sense(walk_rows(args.upstream, lp, "test", args.per_step, rng["trajectory"]))))
        lt.translate.cache_clear()
    for key in heldout:
        lp = lt.by_key(man, key)
        rng = np.random.default_rng([args.seed, lp.id, ARM_CODE["ligand"]])
        segs.append((lp.family, "ligand", lp, sense(walk_rows(args.upstream, lp, "test", args.per_step, rng))))
        lt.translate.cache_clear()
    steps = [r[0] for s in segs for r in s[3]]
    assert min(steps) >= 1 and max(steps) <= MAX_STEP, f"steps outside 1..{MAX_STEP}: {min(steps)}..{max(steps)}"
    print(f"climb: {len(trained)} trained + {len(heldout)} held-out ligands, {len(segs)} segments "
          f"({len(steps)} keyframes)", flush=True)

    tasks, chunks = [], []                                      # chunks[i] = (seg index, start, path)
    for si, (_, arm, lp, rows) in enumerate(segs):
        lt.register(lp)
        for a in range(0, len(rows), CHUNK):
            kfs = [r[1] for r in rows[a:a + CHUNK]]
            path = str(folds / f"{lp.key}-{arm}-{lt.keyframe_hash(kfs)}.npz")
            chunks.append((si, a, path))
            if not Path(path).exists():
                tasks.append((lp.key, kfs, path))
    tasks.sort(key=lambda t: t[0])                              # same-ligand chunks run together (DB cache)
    n_fold = sum(len(t[1]) for t in tasks)
    print(f"folding {n_fold} keyframes in {len(tasks)} chunks on {args.cores} cores "
          f"({len(chunks) - len(tasks)}/{len(chunks)} chunks cached)", flush=True)
    if args.dry_run:
        print(f"dry run: ~{n_fold * CORE_S_PER_KEYFRAME / args.cores / 3600:.1f} h of folding at "
              f"{CORE_S_PER_KEYFRAME} core-s per keyframe; nothing folded or written", flush=True)
        return
    if tasks:
        import multiprocessing as mp
        lt._mj()
        with mp.get_context("fork").Pool(args.cores) as pool:
            for k, _ in enumerate(pool.imap_unordered(_fold_chunk, tasks)):
                if (k + 1) % 50 == 0 or k + 1 == len(tasks):
                    print(f"  folded {k + 1}/{len(tasks)} chunks", flush=True)

    cols = {k: [] for k in ("tokens", "kf_nt", "cand_p", "cand_v", "roles", "mut_idx", "tix", "dg", "p_true",
                            "step", "unit", "source")}
    seg = {k: [] for k in ("family", "arm", "ligand", "start", "stop", "q_true", "ne")}
    pos = 0
    by_seg = {}
    for si, a, path in chunks:
        by_seg.setdefault(si, []).append((a, path))
    for si, (fam, arm, lp, rows) in enumerate(segs):
        for a, path in by_seg.get(si, []):
            dg = np.load(path)["dg"]
            for (step, kf, ch, unit, src), dgi in zip(rows[a:a + CHUNK], dg):
                st = lt.candidate_structure(kf)
                cp, cv = lt.cand_index(kf)
                cols["tokens"].append(lt.encode_protein(st.parent))
                cols["kf_nt"].append([NT_ID[c] for c in kf])
                cols["cand_p"].append(cp); cols["cand_v"].append(cv)
                cols["roles"].append(st.roles); cols["mut_idx"].append(st.mut_idx)
                cols["tix"].append(lt.target_index(kf, ch))
                cols["dg"].append(dgi)
                cols["p_true"].append(lt.p_true(lp, kf, dgi))
                cols["step"].append(step); cols["unit"].append(unit); cols["source"].append(src)
        lt.translate.cache_clear()                              # unbounded: ~162 mutants per keyframe
        lt.candidate_structure.cache_clear()
        seg["family"].append(fam); seg["arm"].append(arm); seg["ligand"].append(lp.key)
        seg["start"].append(pos); seg["stop"].append(pos + len(rows)); pos += len(rows)
        seg["q_true"].append(lp.q_vector); seg["ne"].append(lp.ne)
    meta = {"draw": "climb", "per_step": args.per_step, "seed": args.seed,
            "heldout_splits": args.heldout_splits.split(","), "pairs": [[h, t] for h, t in zip(heldout, trained)]}
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        tokens=np.array(cols["tokens"], np.uint8), kf_nt=np.array(cols["kf_nt"], np.uint8),
        cand_p=np.array(cols["cand_p"], np.int8), cand_v=np.array(cols["cand_v"], np.uint8),
        roles=np.array(cols["roles"], np.int8), mut_idx=np.array(cols["mut_idx"], np.int8),
        tix=np.array(cols["tix"], np.int16), dg=np.array(cols["dg"], np.float32),
        p_true=np.array(cols["p_true"], np.float64), step=np.array(cols["step"], np.int16),
        unit=np.array(cols["unit"], np.int32), source=np.array(cols["source"], np.int8),
        seg_family=np.array(seg["family"]), seg_arm=np.array(seg["arm"]), seg_ligand=np.array(seg["ligand"]),
        seg_start=np.array(seg["start"], np.int64), seg_stop=np.array(seg["stop"], np.int64),
        seg_q_true=np.array(seg["q_true"]), seg_ne=np.array(seg["ne"], np.int64), meta=np.array(json.dumps(meta)))
    tmp.rename(out)
    print(f"wrote {out}: {pos} keyframes, {len(segs)} segments", flush=True)


if __name__ == "__main__":
    main()
