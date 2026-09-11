#!/usr/bin/env python
"""Distill the contour report-card pile into render-ready JSON for the viz/metrics component.

Reads ``metrics-analysis/cards/v2-mlm-*.json`` (the Experiment-A thinning pile — the canonical
per-cell report cards produced by contour's ``report_card_v2.py``), aggregates per
(family x arm x metric x thinning level) to **mean +/- sd over seeds**, and writes
``viz/metrics/data/thinning.json`` (+ ``meta.json``). This is the fitness-flux ``viz_*_data.py``
step: all name-parsing / pooling / seed-aggregation / identity mapping lives here so the figure's
``render()`` stays pure. Ports the aggregation logic of ``contour/scripts/v2/aggregate_cards.py``.

Two card-level dimensions are pooled into cleaner readouts, weighted by each cell's ``n_ligands``
(a weighted average of subgroup means is the exact grand mean over ligands, so no re-run of contour is
needed — only the per-seed pooled value, from which the seed error bars recompute):
  * arms   — ``train_indep`` + ``train_phylo`` collapse into a single ``train`` rung.
  * family — ``simple`` + ``complex`` collapse into a combined ``all`` (kept alongside the two
             separate families, so the component can offer a "combined" default and a "by family" split).

    python scripts/build_metrics_data.py
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np

# Thinning axis: least -> most thinned. Hamming d = round((1 - theta) * 18) (CHAIN_LENGTH aa).
LEVELS = [
    ("full",  None, None),
    ("id100", 100,  0),
    ("id94",  94,   1),
    ("id89",  89,   2),
    ("id83",  83,   3),
    ("id72",  72,   5),
    ("id67",  67,   6),
    ("id61",  61,   7),
    ("id56",  56,   8),
    ("id50",  50,   9),
]
LEVEL_ORDER = [k for k, _, _ in LEVELS]
LEVEL_LABEL = {k: ("raw" if pct is None else f"{pct}%") for k, pct, _ in LEVELS}
LEVEL_D = {k: d for k, _, d in LEVELS}

# Card arms/families -> pooled readout groups. Order is the display order.
ARM_GROUPS = {"train": ["train_indep", "train_phylo"], "clade": ["clade"],
              "trajectory": ["trajectory"], "ligand": ["ligand"]}
ARM_ORDER = ["train", "clade", "trajectory", "ligand"]
FAMILY_GROUPS = {"all": ["simple", "complex"], "simple": ["simple"], "complex": ["complex"]}
FAMILY_ORDER = ["all", "simple", "complex"]

METRICS = [
    {"key": "info_gain", "label": "information gain (nats)", "dir": "up", "ceiling": True},
    {"key": "rank_q", "label": "rank quantile", "dir": "down", "ceiling": False},
    {"key": "spearman", "label": "nonsynonymous Spearman", "dir": "up", "ceiling": False},
]
NAME_RE = re.compile(r"^v2-mlm-(?P<level>[a-z0-9]+)-s(?P<seed>\d+)$")


def load_cards(card_dir: str):
    """[(level, seed, card_dict)] for every v2-mlm-*.json whose model name parses."""
    out = []
    for path in sorted(glob.glob(str(pathlib.Path(card_dir) / "v2-mlm-*.json"))):
        card = json.loads(pathlib.Path(path).read_text())
        m = NAME_RE.match(card.get("model", ""))
        if m:
            out.append((m["level"], int(m["seed"]), card))
    return out


def _pool(card, fams, arms, metric_key):
    """n_ligands-weighted pool of card[arms][fams][metric].mean over the constituent cells."""
    num = den = 0.0
    for fam in fams:
        for arm in arms:
            cell = card.get("arms", {}).get(fam, {}).get(arm)
            if not cell:
                continue
            v = (cell.get(metric_key) or {}).get("mean")
            w = cell.get("n_ligands")
            if v is None or not w:
                continue
            num += float(v) * w
            den += w
    return (num / den) if den else None


def _pool_ceiling(card, fams, arms):
    """n_ligands-weighted pool of the oracle info-gain ceiling over the constituent cells."""
    num = den = 0.0
    for fam in fams:
        for arm in arms:
            o = card.get("oracle", {}).get(fam, {}).get(arm)
            cell = card.get("arms", {}).get(fam, {}).get(arm)
            if not o or not cell:
                continue
            v = (o.get("info_gain") or {}).get("mean")
            w = cell.get("n_ligands")
            if v is None or not w:
                continue
            num += float(v) * w
            den += w
    return (num / den) if den else None


def build(cards) -> dict:
    vals: dict = {}   # (fam_g, arm_g, metric, level) -> [per-seed pooled means]
    ceil: dict = {}   # (fam_g, arm_g)                -> [per-seed pooled ceilings]
    for level, _seed, card in cards:
        for fg, fams in FAMILY_GROUPS.items():
            for ag, arms in ARM_GROUPS.items():
                c = _pool_ceiling(card, fams, arms)
                if c is not None:
                    ceil.setdefault((fg, ag), []).append(c)
                for m in METRICS:
                    v = _pool(card, fams, arms, m["key"])
                    if v is not None:
                        vals.setdefault((fg, ag, m["key"], level), []).append(v)

    records = [
        {"level": level, "family": fg, "arm": ag, "metric": metric,
         "mean": float(np.mean(sm)), "sd": float(np.std(sm)), "n_seeds": len(sm)}
        for (fg, ag, metric, level), sm in vals.items()
    ]
    records.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]), ARM_ORDER.index(r["arm"]),
                                r["metric"], LEVEL_ORDER.index(r["level"])))

    ceilings = {fg: {} for fg in FAMILY_ORDER}
    for (fg, ag), cs in ceil.items():
        ceilings[fg][ag] = float(np.mean(cs))

    present = [lv for lv in LEVEL_ORDER if any(r["level"] == lv for r in records)]
    return {
        "figure": "thinning",
        "title": "Thinning recovers protein fitness (pure MLM, λ=0)",
        "subtitle": "points = mean ± sd over seeds. "
                    "x = per-ligand protein-identity clustering of the MLM stream, least→most thinned.",
        "x": {
            "kind": "ordinal",
            "label": "thinning (protein-identity threshold)",
            "order": present,
            "labels": {lv: LEVEL_LABEL[lv] for lv in present},
            "d": {lv: LEVEL_D[lv] for lv in present},
        },
        "metrics": METRICS,
        "families": FAMILY_ORDER,
        "default_family": "all",
        "arms": ARM_ORDER,
        "default_arm": "clade",
        "ceilings": ceilings,
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default="metrics-analysis/cards")
    ap.add_argument("--out-dir", default="viz/metrics/data")
    args = ap.parse_args()

    cards = load_cards(args.cards)
    if not cards:
        raise SystemExit(f"no v2-mlm-*.json cards in {args.cards}")
    data = build(cards)

    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "thinning.json").write_text(json.dumps(data, separators=(",", ":")))
    meta = {"datasets": [{"id": "thinning", "label": data["title"]}], "default": "thinning"}
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))

    seeds = sorted({s for _, s, _ in cards})
    print(f"wrote {outdir}/thinning.json | {len(data['records'])} records | {len(cards)} cards | "
          f"{len(data['x']['order'])} levels | seeds {seeds}")
    for fam in FAMILY_ORDER:                              # sanity: the headline clade nonsyn-Spearman curve
        row = []
        for lv in data["x"]["order"]:
            r = next((r for r in data["records"] if r["family"] == fam and r["arm"] == "clade"
                      and r["metric"] == "spearman" and r["level"] == lv), None)
            row.append(f"{lv.replace('id', ''):>4}={r['mean']:.3f}" if r else f"{lv}=—")
        print(f"  {fam:>7} clade ρ:  " + "  ".join(row))


if __name__ == "__main__":
    main()
