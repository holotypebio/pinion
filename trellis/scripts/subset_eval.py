#!/usr/bin/env python3
"""A derived report-card eval draw: a built draw's segments restricted to a ligand subset (scaling sweep, exp S).

Usage:
    subset_eval.py --eval trellis/data/eval/trained.npz --ligands trellis/source-data/ligands-n50.txt \
        --draw core50 --out trellis/data/eval/core50.npz [--add trellis/data/eval/oodval.npz ...]

Keeps every seen-arm segment (train_indep, train_phylo, clade, trajectory) whose ligand is listed, and every
held-out-ligand segment (the ood_test ligands, never trained). Segments are copied keyframe-for-keyframe (no
refolding; `seg_hash` is carried), re-packed contiguously, so card.score runs on the result unchanged; κ is refit
on the kept train segments. With the 50-ligand eval core, every scaling subset trains on all of them, so held-out
clade / trajectory are scored on the same 50 landscapes at every n. ``--add`` appends every segment of other
draws holding only held-out-ligand segments (oodval: the ood_val ligands), so core50's held-out-ligand arm is all
50 non-training ligands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HELD_OUT_LIGAND = "ligand"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--draw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--add", nargs="*", default=[], help="draws appended whole (held-out-ligand segments only)")
    args = ap.parse_args()

    keep_lig = {ln.strip() for ln in Path(args.ligands).read_text().splitlines() if ln.strip()}
    z = dict(np.load(args.eval, allow_pickle=False))
    meta = json.loads(str(z.pop("meta")))
    seg = {k: z.pop(k) for k in list(z) if k.startswith("seg_")}
    kf = z                                                          # per-keyframe arrays
    n_kf = int(seg["seg_stop"][-1])
    assert all(a.shape[0] == n_kf for a in kf.values()), "per-keyframe arrays disagree in length"

    arm, lig = seg["seg_arm"].astype(str), seg["seg_ligand"].astype(str)
    keep = (arm == HELD_OUT_LIGAND) | np.isin(lig, sorted(keep_lig))
    missing = keep_lig - set(lig[arm != HELD_OUT_LIGAND])
    assert not missing, f"ligands not in {args.eval}'s seen arms: {sorted(missing)[:5]}"
    idx = np.concatenate([np.arange(s, e) for s, e in zip(seg["seg_start"][keep], seg["seg_stop"][keep])])

    out = {k: v[idx] for k, v in kf.items()}
    out.update({k: v[keep] for k, v in seg.items()})
    lens = seg["seg_stop"][keep] - seg["seg_start"][keep]
    out["seg_stop"] = np.cumsum(lens).astype(seg["seg_stop"].dtype)
    out["seg_start"] = (out["seg_stop"] - lens).astype(seg["seg_start"].dtype)
    meta.update(draw=args.draw, subset_of=meta.get("draw"), ligands=Path(args.ligands).name,
                picks={f: {**p, "seen": [k for k in p["seen"] if k in keep_lig]} for f, p in meta["picks"].items()})
    for path in args.add:                                           # whole extra draws (held-out ligands only)
        x = dict(np.load(path, allow_pickle=False))
        xmeta = json.loads(str(x.pop("meta")))
        xseg = {k: x.pop(k) for k in list(x) if k.startswith("seg_")}
        assert set(xseg["seg_arm"].astype(str)) == {HELD_OUT_LIGAND}, f"{path}: not only held-out-ligand segments"
        assert (xmeta["n"], xmeta["seed"]) == (meta["n"], meta["seed"]), f"{path}: keyframes / seed differ"
        dup = set(xseg["seg_ligand"].astype(str)) & set(out["seg_ligand"].astype(str))
        assert not dup, f"{path}: ligands already in the draw: {sorted(dup)[:5]}"
        xlens = xseg["seg_stop"] - xseg["seg_start"]
        for k in kf:
            out[k] = np.concatenate([out[k], x[k]])
        lens = np.concatenate([out["seg_stop"] - out["seg_start"], xlens])
        for k in seg:
            if k not in ("seg_start", "seg_stop"):
                out[k] = np.concatenate([out[k], xseg[k]])
        out["seg_stop"] = np.cumsum(lens).astype(seg["seg_stop"].dtype)
        out["seg_start"] = (out["seg_stop"] - lens).astype(seg["seg_start"].dtype)
        for f, xp in xmeta["picks"].items():
            meta["picks"][f]["ood"] = meta["picks"][f]["ood"] + xp["ood"]
        meta.setdefault("added", []).append(xmeta["draw"])
    np.savez_compressed(args.out, meta=np.array(json.dumps(meta)), **out)

    kept_arm = out["seg_arm"].astype(str)
    idx = np.arange(int(out["seg_stop"][-1]))
    print(f"{args.out}: {len(kept_arm)} segments ({int(keep.sum())}/{len(keep)} from {Path(args.eval).name}), "
          f"{len(idx)} keyframes | "
          + ", ".join(f"{a} {int((kept_arm == a).sum())}" for a in dict.fromkeys(kept_arm)))


if __name__ == "__main__":
    main()
