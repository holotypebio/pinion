#!/usr/bin/env python3
"""Read out the scaling learning-rate pilot (sweep.yaml exp P) and pick each trunk size's learning rate.

Usage (repo root, after syncing the pilot runs' card_curve.jsonl):
    python3 trellis/scripts/lr_pilot.py [--runs trellis/data/runs] [--write]

Per size, the pilot trained an MLM base at learning rates x{1/2, 1, 2} around the width-scaled 2.83e-3*256/d (all 950
ligands, seed 0). The rule, fixed before the pilot ran: the highest final validation nonsyn information gain
(card_curve.jsonl `test_nonsyn_ig` at the last eval: the training ligands' held-out rows, never the report-card eval
arms); within 0.01 nats of the best, the rate nearest the width-scaled one (x1) wins; a run with a non-finite value is
excluded. A best at the edge of the grid takes one more rate beyond it (x1/4 or x4): that extension run joins the
decision only then (x1/4 runs were started early, while x1/2 led, to save wall time). --write sets
scaling.sizes.<size>.lr.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import yaml

TIE = 0.01
MULT = {"x0p25": 0.25, "x0p5": 0.5, "x1": 1.0, "x2": 2.0, "x4": 4.0}
GRID = ("x0p5", "x1", "x2")


def curve(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default="trellis/source-data/sweep.yaml")
    ap.add_argument("--runs", default="trellis/data/runs")
    ap.add_argument("--write", action="store_true", help="write each decided size's lr into the sweep")
    args = ap.parse_args()

    sweep = yaml.safe_load(Path(args.sweep).read_text())
    pilot = [a for a in sweep["arms"] if a["exp"] == "P"]
    chosen = {}
    for size in sweep["scaling"]["sizes"]:
        arms = sorted((a for a in pilot if a["size"] == size), key=lambda a: a["lr"])
        rows = []
        for a in arms:
            c = curve(Path(args.runs) / a["id"] / "card_curve.jsonl")
            last = c[-1] if c else {}
            v = last.get("test_nonsyn_ig")
            ok = bool(c) and all(math.isfinite(r.get("test_nonsyn_ig", float("nan"))) for r in c)
            done = last.get("step", 0) >= 5000
            rows.append({"id": a["id"], "lr": a["lr"], "step": last.get("step"), "ns": v, "ok": ok and done,
                         "all": last.get("test_all_ig"), "peak": max((r["test_nonsyn_ig"] for r in c), default=None)})
        print(f"{size}:")
        for r in rows:
            fmt = lambda x: "—" if x is None else f"{x:.4f}"  # noqa: E731
            print(f"  {r['id']:14s} lr {r['lr']:.3e}  step {r['step']}  val nonsyn IG {fmt(r['ns'])}  "
                  f"(peak {fmt(r['peak'])}, all {fmt(r['all'])}){'' if r['ok'] else '  [excluded / unfinished]'}")
        good = [r for r in rows if r["ok"]]
        grid_ids = {f"lr-{size}-{m}" for m in GRID}
        if not grid_ids <= {r["id"] for r in good}:
            print("  -> undecided (grid runs unfinished or excluded)")
            continue
        mult = lambda r: r["id"].rsplit("-", 1)[1]  # noqa: E731
        considered = [r for r in good if mult(r) in GRID]
        best = max(considered, key=lambda r: r["ns"])
        ext = {"x0p5": "x0p25", "x2": "x4"}.get(mult(best))   # best at a grid edge: one more rate beyond it
        if ext:
            beyond = [r for r in good if mult(r) == ext]
            if not beyond:
                print(f"  -> undecided: best at the edge ({best['id']}); run lr-{size}-{ext}")
                continue
            considered += beyond
            best = max(considered, key=lambda r: r["ns"])
        near = sorted(considered, key=lambda r: abs(math.log2(MULT[mult(r)])))
        pick = next(r for r in near if best["ns"] - r["ns"] <= TIE)
        chosen[size] = pick["lr"]
        at_end = ext and mult(pick) == ext
        print(f"  -> lr {pick['lr']:.4e} ({pick['id']}){'  (still at the edge after one extension)' if at_end else ''}")

    if args.write and chosen:
        text = Path(args.sweep).read_text()
        for size, lr in chosen.items():
            text, n = re.subn(rf"(\n    {re.escape(size)}:\s*\{{[^}}]*?lr: )(null|[0-9.e+-]+)", rf"\g<1>{lr!r}", text)
            assert n == 1, f"could not set lr for {size}"
        Path(args.sweep).write_text(text)
        print(f"wrote lr for {sorted(chosen)} -> {args.sweep}")


if __name__ == "__main__":
    main()
