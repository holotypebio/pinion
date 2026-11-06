#!/usr/bin/env python3
"""Distill the committed S9 recipe-sweep card curves into manuscript/viz/card-curve/data/s9-sweep.json.

Reads the sweep manifest (s9/source-data/sweep/sweep.yaml) + the per-arm card_curve.jsonl files under
curves/, and emits one render-ready JSON for the `card-curve` viz component: three lever columns
(λ@broad / λ@narrow / MLM-corpus), each a set of training-step series, with four metric rows
(train/test nonsyn info gain, train/test median DFE). Colours are embedded (press component contract).

Colour scheme (the shared palette's roles, scripts/palette.py):
  - Each λ column takes its corpus's hue: narrow MLM (the flagship arm) = the primary blue, broad MLM = purple. λ runs
    0 → 0.5 → 1 dark → base → light along that hue's ramp, so the two λ=0 arms stay told apart by corpus.
  - The MLM-corpus column is a categorical broad-vs-narrow comparison at λ=0.5, reusing each corpus's own λ=0.5
    colour, so the same run keeps one colour across columns. Yellow stays free to mean held-out.
Identity is never colour-alone: every panel carries an ordered legend.

Pure data prep so the component's render() stays pure. Run via `snakemake s9` (rule s9_card_curve_data) or:
    python scripts/build_card_curve_data.py --sweep s9/source-data/sweep --out-dir manuscript/viz/card-curve/data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import yaml

# upsert_meta writes the component-root meta.json (the correct location; cf. fitness-effects).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_fitness_effects_data import upsert_meta  # noqa: E402
from palette import BLUE, BLUE_RAMP, PURPLE, PURPLE_RAMP  # noqa: E402

RAMPS = {  # one colour per level in lever `order` (anchor included)
    "lambda": [PURPLE_RAMP[1], PURPLE, PURPLE_RAMP[6]],                 # broad MLM, λ 0 .5 1: dark, base, light
    "lambda_narrow": [BLUE_RAMP[1], BLUE, BLUE_RAMP[6]],                # narrow MLM, λ 0 .5 1: dark, base, light
    "mlm": [PURPLE, BLUE],                                               # broad vs narrow, each at λ=.5
}
# Each metric names a row of the card-curve figure: its split (`split` = train | held-out clade, the row label)
# and a measure (`ylabel`, the y-axis label); the two info-gain rows share one y-measure, the two DFE rows another.
# `label` is the full name used in hover tooltips. `zero` keeps γ=0 (its gridline is the reference) in view on the
# DFE rows.
METRICS = [
    {"key": "train_nonsyn_ig", "split": "train", "ylabel": "Nonsyn info gain (nats)",
     "label": "train nonsyn info gain (nats)", "zero": False},
    {"key": "test_nonsyn_ig", "split": "held-out clade", "ylabel": "Nonsyn info gain (nats)",
     "label": "held-out nonsyn info gain (nats)", "zero": False},
    {"key": "train_dfe_median", "split": "train", "ylabel": "Median substitution γ",
     "label": "train median substitution γ", "zero": True},
    {"key": "test_dfe_median", "split": "held-out clade", "ylabel": "Median substitution γ",
     "label": "held-out median substitution γ", "zero": True},
]


def load_curve(path: pathlib.Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r["step"])
    return rows


def build(sweep_dir: str) -> dict:
    sweep_dir = pathlib.Path(sweep_dir)
    man = yaml.safe_load((sweep_dir / "sweep.yaml").read_text())
    arms = {a["id"]: a for a in man["arms"]}
    anchor_id = man["anchor"]

    # arm id -> its loaded curve as columnar arrays (step + one array per metric). An arm still training (or
    # not yet started) has a short or absent curve: load what exists and skip the rest, so the figure can be
    # rebuilt repeatedly as the run fills in. The anchor is the one required arm (it is the reference line).
    series_cache: dict[str, dict] = {}
    missing = []
    for aid in arms:
        cpath = sweep_dir / "curves" / f"{aid}.jsonl"
        rows = load_curve(cpath) if cpath.exists() else []
        if not rows:
            series_cache[aid] = None
            missing.append(aid)
            continue
        series_cache[aid] = {
            "step": [r["step"] for r in rows],
            **{m["key"]: [r.get(m["key"]) for r in rows] for m in METRICS},
        }
    if series_cache.get(anchor_id) is None:
        raise SystemExit(f"anchor arm '{anchor_id}' has no curve at {sweep_dir}/curves/{anchor_id}.jsonl")
    if missing:
        print(f"note: {len(missing)} arm(s) not yet available, omitted from the figure: {', '.join(missing)}")

    # which arm supplies each (lever, label); also the per-label legend text
    label_to_arm: dict[tuple[str, str], str] = {}
    for a in arms.values():
        for m in a.get("member_of", []):
            label_to_arm[(m["lever"], m["label"])] = a["id"]

    levers_out = []
    for lv in man["levers"]:
        ramp = RAMPS[lv["key"]]
        if len(ramp) < len(lv["order"]):
            raise SystemExit(f"lever {lv['key']} ramp has {len(ramp)} colours for {len(lv['order'])} levels")
        series = []
        # Colour is assigned by the level's FIXED position in the lever order (anchor included) — so a series
        # keeps its colour regardless of which arms are present yet. The anchor is marked only by its stroke.
        for idx, label in enumerate(lv["order"]):
            aid = label_to_arm.get((lv["key"], label))
            if aid is None:
                raise SystemExit(f"lever {lv['key']} order has '{label}' with no arm in member_of")
            is_anchor = aid == anchor_id
            color = ramp[idx]
            c = series_cache[aid]
            if c is None:                                   # arm not yet available — keep its colour slot, skip the line
                continue
            series.append({
                "key": aid,
                "label": label,
                "color": color,
                "anchor": is_anchor,
                "step": c["step"],
                **{m["key"]: c[m["key"]] for m in METRICS},
            })
        levers_out.append({"key": lv["key"], **({"panel": lv["panel"]} if "panel" in lv else {}),
                           "label": lv["label"], "held": lv["held"], "series": series})

    steps_max = max(max(s["step"]) for lv in levers_out for s in lv["series"])
    # 9,976 train records/epoch at batch 16 for the 159,620-train pool -> steps/epoch; epochs at steps_max.
    train_recs = 159620
    steps_per_epoch = train_recs / 16
    epochs = round(steps_max / steps_per_epoch, 2)

    # The fig:s9 primary model is one sweep arm's epoch-1 checkpoint (narrow λ=0.5 @ 10k). Mark it with a dot
    # in the rows where that arm appears; snap to the nearest eval step actually in its curve (= 10,000).
    primary = None
    primary_id = man.get("primary")
    if primary_id and series_cache.get(primary_id):
        target = steps_max / epochs if epochs else steps_max
        psteps = series_cache[primary_id]["step"]
        pstep = min(psteps, key=lambda s: abs(s - target))
        primary = {"arm": primary_id, "step": pstep}

    return {
        "dataset": "s9-sweep",
        "anchor": anchor_id,
        "primary": primary,
        "x": {"key": "step", "label": "Training step", "max": steps_max, "epochs": epochs,
              "epoch_caption": f"{round(steps_max / epochs):,} steps = 1.00 epochs"},
        "metrics": METRICS,
        "levers": levers_out,
    }


def _sanity(data: dict) -> None:
    """Structural sanity-check on the anchor: catch a grossly wrong curve without over-constraining to one run.

    The anchor is the clean recipe (λ=0.5, bb-LR 1e-4, broad MLM) trained to 2 epochs. Across hardware the exact
    values drift a little (A100 vs the earlier H100 host: ~1% on IG, ~0.1 on the train DFE median over 20k
    SGD steps), so we assert only the qualitative recipe signature — strong held-out ranking and a training DFE
    that has centered/crossed zero — rather than exact numbers. While still training, just report the latest."""
    anchor_id = data["anchor"]
    steps_max = data["x"]["max"]
    for lv in data["levers"]:
        if lv["key"] != "lambda":
            continue
        s = next(x for x in lv["series"] if x["key"] == anchor_id)
        last = len(s["step"]) - 1
        step, tni, tdm = s["step"][last], s["test_nonsyn_ig"][last], s["train_dfe_median"][last]
        if step >= 20000:
            assert 1.2 < tni < 1.6, f"anchor test_nonsyn_ig {tni} outside the expected ~1.4 band"
            assert -0.3 < tdm < 0.6, f"anchor train_dfe_median {tdm} did not center near zero as expected"
            print(f"sanity OK: anchor @ step {step}  test_nonsyn_ig={tni:.4f}  train_dfe_median={tdm:+.4f}")
        else:
            print(f"anchor still training: @ step {step}/{steps_max}  "
                  f"test_nonsyn_ig={tni:.4f}  train_dfe_median={tdm:+.4f}  (full-run check deferred)")
        return


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default="s9/source-data/sweep", help="dir with sweep.yaml + curves/")
    ap.add_argument("--dataset", default="s9-sweep")
    ap.add_argument("--label", default="S9 recipe sweep — λ × MLM corpus")
    ap.add_argument("--out-dir", default="manuscript/viz/card-curve/data")
    args = ap.parse_args(argv)

    data = build(args.sweep)
    _sanity(data)

    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{args.dataset}.json").write_text(json.dumps(data, separators=(",", ":")))
    upsert_meta(outdir.parent / "meta.json", args.dataset, args.label)

    n_series = sum(len(lv["series"]) for lv in data["levers"])
    print(f"wrote {outdir}/{args.dataset}.json  levers={len(data['levers'])} series={n_series} "
          f"steps_max={data['x']['max']} epochs={data['x']['epochs']}")
    print(f"upserted {outdir.parent}/meta.json  label={args.label!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
