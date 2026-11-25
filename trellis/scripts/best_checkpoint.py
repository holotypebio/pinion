#!/usr/bin/env python3
"""Export a run's best-validation checkpoint: the early-stopped model every sweep arm is carded at.

Usage:
    python3 trellis/scripts/best_checkpoint.py --run trellis/data/runs/<id> --out trellis/data/weights-best/<id>

Every stage early-stops: the scaling sweep's small training-ligand subsets are passed over many times and overfit,
and a one-epoch lattice run is carded at the same rule for one recipe throughout. The pick is also the base an
`init_select: best` fine-tune (the scaling sweep's) starts from. The candidates are the
saved checkpoints (checkpoint-<step>/, every 1000 steps) whose step has a validation row in card_curve.jsonl; the pick
is the highest `test_nonsyn_ig` (the training ligands' held-out rows, never the report card's eval arms), the earliest
on a tie. Copies its model.safetensors + config.json to --out and writes select.json there (the step, its validation
value, every candidate's).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the run directory (card_curve.jsonl + checkpoint-<step>/)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run, out = Path(args.run), Path(args.out)
    curve = [json.loads(ln) for ln in (run / "card_curve.jsonl").read_text().splitlines() if ln.strip()]
    cand = {int(r["step"]): float(r["test_nonsyn_ig"]) for r in curve
            if (run / f"checkpoint-{int(r['step'])}" / "model.safetensors").exists()
            and math.isfinite(r.get("test_nonsyn_ig", float("nan")))}
    if not cand:
        raise SystemExit(f"{run}: no checkpoint with a validation row")
    step = max(sorted(cand), key=lambda s: cand[s])              # sorted + max: the earliest on a tie
    out.mkdir(parents=True, exist_ok=True)
    for f in ("model.safetensors", "config.json"):
        shutil.copyfile(run / f"checkpoint-{step}" / f, out / f)
    sel = {"run": run.name, "step": step, "test_nonsyn_ig": cand[step], "final_step": int(curve[-1]["step"]),
           "candidates": {str(s): v for s, v in sorted(cand.items())}}
    (out / "select.json").write_text(json.dumps(sel, indent=1) + "\n")
    print(f"{run.name}: step {step} (validation nonsyn IG {cand[step]:.4f}; candidates "
          + ", ".join(f"{s}: {v:.3f}" for s, v in sorted(cand.items())) + ")")


if __name__ == "__main__":
    main()
