#!/usr/bin/env python
"""Distill the contour report-card pile into render-ready JSON for the viz/metrics component.

Reads the committed report cards under ``metrics-analysis/cards/`` and writes one render-ready JSON per
figure to ``viz/metrics/data/`` (+ ``meta.json``). Two figures share the metrics component:

  * ``thinning`` — Experiment A: pure-MLM (λ=0) trunks vs the MLM stream's protein-identity thinning
    threshold. Ordinal x (``v2-mlm-*``).
  * ``lambda``   — Experiment B: the co-train frontier vs the co-train proportion λ. Linear x
    (``v2-cotrainB-*`` interior + the λ=0 endpoint ``v2-mlm-full-*`` + the λ=1 ``v2-cotrainB-subst``).
    Each level is plotted at the mean ``card["lambda"]`` over its seeds — read straight from the cards
    (contour stamps λ next to κ), so no λ-map / log-grep is needed.

All name-parsing / pooling / seed-aggregation lives here so the figure's ``render()`` stays pure. Arms
``train_indep``+``train_phylo`` pool into ``train``; families ``simple``+``complex`` pool into a combined
``all`` (kept alongside the split), weighted by each cell's ``n_ligands`` (a weighted mean of subgroup
means is the exact grand mean). Ports the aggregation logic of ``contour/scripts/v2/aggregate_cards.py``.

    python scripts/build_metrics_data.py
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np

from palette import BLUE_RAMP, GRAY, ROLE

# Hue = training objective (shared palette, scripts/palette.py): MLM-only (λ=0) is the baseline grey, co-training
# the primary blue. Shade = ligand family in the "by family" view: simple lighter, complex darker.
MLM_FAMILY_COLORS = {"all": ROLE["baseline"], "simple": GRAY["gray"], "complex": GRAY["fill"]}
COTRAIN_FAMILY_COLORS = {"all": ROLE["primary"], "simple": BLUE_RAMP[6], "complex": BLUE_RAMP[1]}

# --- thinning axis (Experiment A): identity% + Hamming d = round((1-θ)·18) per level ---
THIN_LEVELS = [("full", None, None), ("id100", 100, 0), ("id94", 94, 1), ("id89", 89, 2),
               ("id83", 83, 3), ("id72", 72, 5), ("id67", 67, 6), ("id61", 61, 7),
               ("id56", 56, 8), ("id50", 50, 9)]
THIN_ORDER = [k for k, _, _ in THIN_LEVELS]
THIN_LABEL = {k: ("raw" if p is None else f"{p}%") for k, p, _ in THIN_LEVELS}
THIN_D = {k: d for k, _, d in THIN_LEVELS}

# --- lambda axis (Experiment B): level order low→high λ; x-position = mean card["lambda"] per level ---
LAMBDA_ORDER = ["full", "r0p0625", "r0p125", "r0p25", "r0p5", "r1", "r2", "subst"]

# --- pooled readout groups ---
ARM_GROUPS = {"train": ["train_indep", "train_phylo"], "clade": ["clade"],
              "trajectory": ["trajectory"], "ligand": ["ligand"]}
ARM_ORDER = ["train", "clade", "trajectory", "ligand"]
FAMILY_GROUPS = {"all": ["simple", "complex"], "simple": ["simple"], "complex": ["complex"]}
FAMILY_ORDER = ["all", "simple", "complex"]

METRICS = [
    {"key": "info_gain", "label": "Information gain (nats)", "dir": "up", "ceiling": True},
    {"key": "rank_q", "label": "Rank quantile", "dir": "down", "ceiling": False},
    {"key": "spearman", "label": "Nonsynonymous Spearman", "dir": "up", "ceiling": False},
]

THIN_RE = re.compile(r"^v2-mlm-(?P<level>[a-z0-9]+)-s(?P<seed>\d+)$")
LAMBDA_RE = re.compile(r"^v2-(?:cotrainB-(?P<lbl>[a-z0-9]+)|mlm-(?P<full>full))-s(?P<seed>\d+)$")


def parse_thinning(model: str):
    m = THIN_RE.match(model)
    return (m["level"], int(m["seed"])) if m else None


def parse_lambda(model: str):
    m = LAMBDA_RE.match(model)
    if not m:
        return None
    return ("full" if m["full"] else m["lbl"], int(m["seed"]))


COTRAINC_RE = re.compile(r"^v2-cotrainC-(?P<level>[a-z0-9]+)-s(?P<seed>\d+)$")
FULLCT_RE = re.compile(r"^v2-cotrainB-r0p25-s(?P<seed>\d+)$")   # co-train θ=full endpoint (reused from Exp B)


def parse_cotrain(model: str):
    m = COTRAINC_RE.match(model)
    if m:
        return (m["level"], int(m["seed"]))
    m = FULLCT_RE.match(model)
    if m:
        return ("full", int(m["seed"]))
    return None


def load_cards(globs, parse):
    """[(level, seed, card)] for every card whose model name parses."""
    out = []
    for g in globs:
        for path in sorted(glob.glob(g)):
            card = json.loads(pathlib.Path(path).read_text())
            p = parse(card.get("model", ""))
            if p:
                out.append((p[0], p[1], card))
    return out


def _pool(card, fams, arms, key):
    """n_ligands-weighted pool of card[arms][fams][key].mean over the constituent cells."""
    num = den = 0.0
    for fam in fams:
        for arm in arms:
            cell = card.get("arms", {}).get(fam, {}).get(arm)
            if not cell:
                continue
            v = (cell.get(key) or {}).get("mean")
            w = cell.get("n_ligands")
            if v is None or not w:
                continue
            num += float(v) * w
            den += w
    return (num / den) if den else None


def _pool_ceiling(card, fams, arms):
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


def aggregate(cards):
    """Pool + seed-aggregate. Returns (records, ceilings, lam_by_level).

    ``lam_by_level[level]`` is the mean ``card["lambda"]`` over that level's seeds (the x-position for the
    λ frontier); empty when the cards carry no λ (older cards / the thinning figure ignores it)."""
    vals: dict = {}
    ceil: dict = {}
    lam: dict = {}
    for level, _seed, card in cards:
        if card.get("lambda") is not None:
            lam.setdefault(level, []).append(float(card["lambda"]))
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
        {"level": lv, "family": fg, "arm": ag, "metric": met,
         "mean": float(np.mean(sm)), "sd": float(np.std(sm)), "n_seeds": len(sm)}
        for (fg, ag, met, lv), sm in vals.items()
    ]
    ceilings = {fg: {} for fg in FAMILY_ORDER}
    for (fg, ag), cs in ceil.items():
        ceilings[fg][ag] = float(np.mean(cs))
    lam_by_level = {lv: float(np.mean(v)) for lv, v in lam.items()}
    return records, ceilings, lam_by_level


def _common(records, ceilings):
    return {"metrics": METRICS, "families": FAMILY_ORDER, "default_family": "all",
            "arms": ARM_ORDER, "default_arm": "clade", "ceilings": ceilings, "records": records}


def build_thinning(card_dir):
    cards = load_cards([str(pathlib.Path(card_dir) / "v2-mlm-*.json")], parse_thinning)
    if not cards:
        return None
    recs, ceilings, _ = aggregate(cards)
    recs.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]), ARM_ORDER.index(r["arm"]),
                             r["metric"], THIN_ORDER.index(r["level"])))
    present = [lv for lv in THIN_ORDER if any(r["level"] == lv for r in recs)]
    return {
        "figure": "thinning",
        "title": "Thinning recovers protein fitness (pure MLM, λ=0)",
        "subtitle": "points = mean ± sd over seeds. x = per-ligand protein-identity clustering of the MLM "
                    "stream, least→most thinned.",
        "x": {"kind": "ordinal", "label": "Thinning (protein-identity threshold)", "order": present,
              "labels": {lv: THIN_LABEL[lv] for lv in present}, "d": {lv: THIN_D[lv] for lv in present}},
        "familyColors": MLM_FAMILY_COLORS,
        **_common(recs, ceilings),
    }


def build_lambda(card_dir):
    cd = pathlib.Path(card_dir)
    cards = load_cards([str(cd / "v2-cotrainB-*.json"), str(cd / "v2-mlm-full-*.json")], parse_lambda)
    if not cards:
        return None
    recs, ceilings, lam = aggregate(cards)
    recs = [r for r in recs if r["level"] in lam]                 # need a λ x-position for the level
    if not recs:
        return None
    for r in recs:
        r["x"] = round(lam[r["level"]], 4)
    recs.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]), ARM_ORDER.index(r["arm"]),
                             r["metric"], r["x"]))
    return {
        "figure": "lambda",
        "title": "Co-training with the next-substitution objective sharpens fitness prediction",
        "subtitle": "points = mean ± sd over seeds; each level at its mean resolved λ. "
                    "λ=0 pure MLM, λ=1 pure next-substitution.",
        "x": {"kind": "linear", "label": "Substitution proportion (λ)"},
        "familyColors": COTRAIN_FAMILY_COLORS,
        **_common(recs, ceilings),
    }


def build_interaction(card_dir):
    """Experiment C: MLM (λ=0) vs co-train (λ*) overlaid across the thinning axis. Colored series = model."""
    cd = pathlib.Path(card_dir)
    mlm = [(lv, s, c, "mlm") for lv, s, c in load_cards([str(cd / "v2-mlm-*.json")], parse_thinning)]
    ct = [(lv, s, c, "cotrain") for lv, s, c in
          load_cards([str(cd / "v2-cotrainC-*.json"), str(cd / "v2-cotrainB-r0p25-*.json")], parse_cotrain)]
    if not ct:
        return None
    vals: dict = {}
    ceil: dict = {}
    for lv, _s, card, model in mlm + ct:
        for fg, fams in FAMILY_GROUPS.items():
            for ag, arms in ARM_GROUPS.items():
                if model == "mlm":                       # oracle ceiling is model-independent; count once
                    c = _pool_ceiling(card, fams, arms)
                    if c is not None:
                        ceil.setdefault((fg, ag), []).append(c)
                for m in METRICS:
                    v = _pool(card, fams, arms, m["key"])
                    if v is not None:
                        vals.setdefault((fg, ag, m["key"], lv, model), []).append(v)
    recs = [
        {"level": lv, "family": fg, "arm": ag, "metric": met, "model": model,
         "mean": float(np.mean(sm)), "sd": float(np.std(sm)), "n_seeds": len(sm)}
        for (fg, ag, met, lv, model), sm in vals.items()
    ]
    recs.sort(key=lambda r: (FAMILY_ORDER.index(r["family"]), ARM_ORDER.index(r["arm"]),
                             r["metric"], THIN_ORDER.index(r["level"]), r["model"]))
    ceilings = {fg: {} for fg in FAMILY_ORDER}
    for (fg, ag), cs in ceil.items():
        ceilings[fg][ag] = float(np.mean(cs))
    present = [lv for lv in THIN_ORDER if any(r["level"] == lv for r in recs)]
    return {
        "figure": "interaction",
        "title": "Co-training dissolves the need to thin the corpus",
        "subtitle": "points = mean ± sd over seeds. MLM (λ=0) vs co-train (λ*≈0.3) across the thinning axis.",
        "x": {"kind": "ordinal", "label": "Thinning (protein-identity threshold)", "order": present,
              "labels": {lv: THIN_LABEL[lv] for lv in present}, "d": {lv: THIN_D[lv] for lv in present}},
        "series": {"field": "model", "order": ["mlm", "cotrain"],
                   "labels": {"mlm": "MLM (λ=0)", "cotrain": "co-train (λ*)"},
                   "colors": {"mlm": ROLE["baseline"], "cotrain": ROLE["primary"]}},
        **_common(recs, ceilings),
    }


def _sanity(data):
    """Print the simple-clade nonsyn-Spearman curve (a quick check vs the notes)."""
    if data["x"]["kind"] == "ordinal":
        levels = data["x"]["order"]
    else:
        xof = {r["level"]: r["x"] for r in data["records"]}
        levels = sorted(xof, key=lambda lv: xof[lv])
    ser = data.get("series", {})
    models = ser["order"] if ser.get("field") == "model" else [None]
    for model in models:
        row = []
        for lv in levels:
            r = next((r for r in data["records"] if r["family"] == "simple" and r["arm"] == "clade"
                      and r["metric"] == "spearman" and r["level"] == lv
                      and (model is None or r.get("model") == model)), None)
            row.append(f"{lv}={r['mean']:.3f}" if r else f"{lv}=—")
        tag = f" [{model}]" if model else ""
        print(f"   simple clade ρ{tag}:  " + "  ".join(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", default="metrics-analysis/cards")
    ap.add_argument("--out-dir", default="viz/metrics/data")
    args = ap.parse_args()

    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    figs = []
    for name, fn in (("thinning", build_thinning), ("lambda", build_lambda),
                     ("interaction", build_interaction)):
        data = fn(args.cards)
        if data is None:
            print(f"skip {name}: no matching cards in {args.cards}")
            continue
        (outdir / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
        figs.append({"id": name, "label": data["title"]})
        n_lv = len({r["level"] for r in data["records"]})
        print(f"wrote {outdir}/{name}.json | {len(data['records'])} records | {n_lv} levels")
        _sanity(data)
    if figs:
        (outdir / "meta.json").write_text(json.dumps({"datasets": figs, "default": "thinning"}, indent=2))
        print(f"wrote {outdir}/meta.json | datasets: {[f['id'] for f in figs]}")


if __name__ == "__main__":
    main()
