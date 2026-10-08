#!/usr/bin/env python3
"""Select the best training checkpoint from a manifold card curve.

Usage:
    select_ckpt.py <card_curve.jsonl> --out <best_ckpt.txt> [--run-dir <dir>] [--metric <key>]

Reads the per-eval rows that manifold's train-card writes to `card_curve.jsonl` and picks the
`step` with the maximum held-out metric (default `test_nonsyn_ig` — best-checkpointing on held-out
nonsynonymous info gain is load-bearing; the trunk overfits past the early plateau). Writes the
checkpoint directory name, e.g. `checkpoint-2500`, to <out>.

Card-curve eval cadence (`card_eval_steps`) and checkpoint cadence (`save_steps`) can differ, so a
curve row's step may have no saved checkpoint. Pass `--run-dir` (the run directory holding the
`checkpoint-*/` dirs) to restrict the choice to steps that actually have a checkpoint on disk.

Depends only on the standard library.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys


def load_curve(path: str) -> list[dict]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        sys.exit(f"select_ckpt: no rows in {path}")
    return rows


def checkpoint_steps(run_dir: str) -> set[int]:
    steps = set()
    if run_dir and os.path.isdir(run_dir):
        for name in os.listdir(run_dir):
            m = re.fullmatch(r"checkpoint-(\d+)", name)
            if m and os.path.isdir(os.path.join(run_dir, name)):
                steps.add(int(m.group(1)))
    return steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("card_curve")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--metric", default="test_nonsyn_ig")
    args = ap.parse_args()

    rows = [r for r in load_curve(args.card_curve) if args.metric in r and "step" in r]
    if not rows:
        sys.exit(f"select_ckpt: no rows carry metric '{args.metric}' and 'step' in {args.card_curve}")

    available = checkpoint_steps(args.run_dir) if args.run_dir else None
    if available:
        candidates = [r for r in rows if r["step"] in available]
        if not candidates:
            sys.exit(
                f"select_ckpt: none of the card-curve steps have a checkpoint in {args.run_dir} "
                f"(checkpoints at steps {sorted(available)})"
            )
    else:
        candidates = rows  # no run-dir filter: trust the curve step as-is

    best = max(candidates, key=lambda r: r[args.metric])
    ckpt = f"checkpoint-{best['step']}"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(ckpt + "\n")
    print(f"select_ckpt: {ckpt} ({args.metric}={best[args.metric]:.4f} at step {best['step']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
