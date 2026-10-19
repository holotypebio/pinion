#!/usr/bin/env python
"""Distill the trellis lattice report cards into render-ready JSON for the viz/metrics component.

Reads the committed cards (``trellis/source-data/cards/<draw>/<arm>.json``; the scaling figure's from
``cards-best/<draw>/``) and the sweep definition
(``trellis/source-data/sweep.yaml``: arm -> experiment / thinning level / λ / seed / size / n), and writes one JSON per
figure to ``viz/metrics/data/`` plus the component's ``viz/metrics/meta.json``. Four figures share the metrics component:

  * ``thinning``    — Experiment A: the pure-MLM (λ=0) bases vs the MLM stream's protein-identity thinning. Ordinal x.
  * ``lambda``      — Experiment B: fine-tunes of the ``base_level`` MLM bases vs the substitution weight λ (λ=0 is
                      continued MLM at matched compute). Linear x at each level's ``card["lambda"]``.
  * ``interaction`` — Experiments B+C: the λ=0 vs λ* (``interaction_lambda``) fine-tunes of every level's bases,
                      across the thinning axis. The series are model × arm.
  * ``scaling``     — Experiment L (``scaling.figure_exp``; ``core50`` draw): the ``scaling.lambda`` fine-tunes of the
                      long-budget sweep (up to 15,009 steps per stage, early-stopped) at their best-validation
                      checkpoints vs the number of training ligands (log x), one line per trunk size; the evaluation
                      arm (held-out clade / trajectory / ligand) is a toggle. Both ligand families are pooled (no
                      family toggle).

Metrics: information gain and recall at 10% (fraction of observed fixations among the model's top 10% of candidates),
each over ALL fixations and over NONSYNONYMOUS fixations scored within the nonsynonymous candidate pool — the same
pair the S9 / rubisco fitness-effects panels show — plus the nonsynonymous Spearman correlation with true fitness
effects. Records carry ``subset`` ("all" | "nonsyn") for the subset metrics; the component's subset toggle picks one.
All name-parsing / pooling / seed-aggregation lives here so the figure's ``render()`` stays pure. Families
``simple``+``complex`` pool into ``all`` (kept alongside the split, which the component's family toggle picks between),
weighted by each cell's ``n_ligands``; then mean ± sd over seeds.

The three lattice figures emit only the held-out clade and held-out trajectory evaluation arms and draw the two
together: they generalize differently (shared ancestry with the training trees vs not), so each figure's ``series`` is
one line per arm (× model in ``interaction``), the arm shaded within the hue of the training objective. The scaling
figure's series are trunk sizes (one blue ramp, light = small), and its arms (adding held-out ligand) are a toggle.

    python scripts/build_metrics_data.py
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import yaml

from palette import BLUE_RAMP, GRAY, ROLE

# Hue = training objective (shared palette, scripts/palette.py): MLM-only (λ=0) is the baseline grey, co-training
# the primary blue. Shade = evaluation arm: held-out clade the base shade, held-out trajectory the lighter one.
ARM_COLORS = {"mlm": {"clade": ROLE["baseline"], "trajectory": GRAY["gray"]},
              "cotrain": {"clade": ROLE["primary"], "trajectory": BLUE_RAMP[6]}}

# The lattice figures' arms; the card's others (train_indep + train_phylo; ligand outside the scaling figure) are
# not drawn.
ARM_ORDER = ["clade", "trajectory"]
ARM_LABEL = {"clade": "held-out clade", "trajectory": "held-out trajectory", "ligand": "held-out ligand"}
FAMILY_GROUPS = {"all": ["simple", "complex"], "simple": ["simple"], "complex": ["complex"]}
FAMILY_ORDER = ["all", "simple", "complex"]
SUBSETS = ["nonsyn", "all"]
DEFAULT_SUBSET = "nonsyn"

# Figure metrics. ``card`` maps each subset to the report-card key (scripts/../trellis/scripts/card.py);
# a metric without subsets (Spearman is nonsynonymous by definition) maps the single key under None.
METRICS = [
    {"key": "info_gain", "label": "Information gain (nats)", "dir": "up", "ceiling": True,
     "card": {"all": "info_gain", "nonsyn": "info_gain_ns"}},
    {"key": "recall10", "label": "Recall at 10%", "dir": "up", "ceiling": True,
     "card": {"all": "recall10", "nonsyn": "recall10_ns"}},
    {"key": "spearman", "label": "Nonsynonymous Spearman", "dir": "up", "ceiling": False,
     "card": {None: "spearman"}},
]

# The scaling figure: two panels, three evaluation arms behind a toggle, one line per trunk size (small = light).
SCALING_METRICS = [m for m in METRICS if m["key"] in ("info_gain", "spearman")]
SCALING_ARMS = ["clade", "trajectory", "ligand"]
def size_shades(k):
    """k trunk-size shades evenly over BLUE_RAMP[6] (light, smallest) .. BLUE_RAMP[0] (dark, largest)."""
    return [BLUE_RAMP[round(6 - 6 * i / (k - 1))] if k > 1 else BLUE_RAMP[3] for i in range(k)]


def thin_axis(sweep):
    order = list(sweep["levels"])
    ident = sweep["level_identity"]
    labels = {lv: ("raw" if ident[lv] is None else f"{round(100 * ident[lv])}%") for lv in order}
    d = {lv: (None if ident[lv] is None else round((1 - ident[lv]) * 18)) for lv in order}
    return order, labels, d


def sweep_sets(card_dir, sweep):
    """The three figures' [(level, seed, card)] lists: thinning = the A bases; lambda = the B fine-tunes across λ;
    interaction = (λ=0 fine-tunes, λ* fine-tunes) across θ — the C arms plus B's base-level arms at those λ."""
    lam_star = sweep.get("interaction_lambda")
    lam_star = None if lam_star is None else float(lam_star)
    a_cards, l_cards, mlm_cards, ft_cards = [], [], [], []
    for arm in sweep["arms"]:
        if arm["exp"] not in ("A", "B", "C"):                   # scaling (S) and its lr pilot (P): own figure
            continue
        path = pathlib.Path(card_dir) / f"{arm['id']}.json"
        if not path.exists():
            continue
        card = json.loads(path.read_text())
        exp, lv, seed, lam = arm["exp"], arm["level"], int(arm["seed"]), float(arm["lambda"])
        if exp == "A":
            a_cards.append((lv, seed, card))
            continue
        if exp == "B":
            l_cards.append((f"l{lam:g}", seed, card))
        if lam == 0:
            mlm_cards.append((lv, seed, card))
        elif lam == lam_star:
            ft_cards.append((lv, seed, card))
    return {"thinning": a_cards, "lambda": l_cards, "interaction": (mlm_cards, ft_cards)}


def scaling_set(card_dir, sweep):
    """[(size, n, seed, card)] for the scaling figure: the ``scaling.figure_exp`` fine-tunes (exp L, the long-budget
    sweep; S, the 1x record, by default) at ``scaling.lambda`` (core50 cards of their best-validation checkpoints)."""
    lam = float(sweep["scaling"]["lambda"])
    shown = set(sweep["scaling"].get("figure_sizes") or sweep["scaling"]["sizes"])   # the figure's lines
    exp = sweep["scaling"].get("figure_exp", "S")
    out = []
    for arm in sweep["arms"]:
        if arm["exp"] != exp or float(arm["lambda"]) != lam or arm["size"] not in shown:
            continue
        path = pathlib.Path(card_dir) / f"{arm['id']}.json"
        if path.exists():
            out.append((arm["size"], int(arm["n"]), int(arm["seed"]), json.loads(path.read_text())))
    return out


def _pool(card, block, fams, arms, key):
    """n_ligands-weighted pool of card[block][fam][arm][key].mean over the constituent cells."""
    num = den = 0.0
    for fam in fams:
        for arm in arms:
            cell = card.get(block, {}).get(fam, {}).get(arm)
            n = (card.get("arms", {}).get(fam, {}).get(arm) or {}).get("n_ligands")
            if not cell or not n:
                continue
            v = (cell.get(key) or {}).get("mean")
            if v is None or not np.isfinite(v):
                continue
            num += float(v) * n
            den += n
    return (num / den) if den else None


def _cells(cards, model=None, arm_order=ARM_ORDER, metrics=METRICS):
    """{(family, arm, metric, subset, level, model): [per-seed pooled value]} and the oracle ceilings."""
    vals, ceil = {}, {}
    for lv, _seed, card in cards:
        for fg, fams in FAMILY_GROUPS.items():
            for ag in arm_order:
                arms = [ag]
                for m in metrics:
                    for subset, key in m["card"].items():
                        v = _pool(card, "arms", fams, arms, key)
                        if v is not None:
                            vals.setdefault((fg, ag, m["key"], subset, lv, model), []).append(v)
                        if m["ceiling"]:
                            c = _pool(card, "oracle", fams, arms, key)
                            if c is not None:
                                ceil.setdefault((m["key"], subset, fg, ag), []).append(c)
    return vals, ceil


def _records(vals):
    out = []
    for (fg, ag, met, subset, lv, model), sm in vals.items():
        r = {"level": lv, "family": fg, "arm": ag, "metric": met, "mean": float(np.mean(sm)),
             "sd": float(np.std(sm)), "n_seeds": len(sm)}
        if subset is not None:
            r["subset"] = subset
        if model is not None:
            r["model"] = model
        out.append(r)
    return out


def _ceilings(ceil):
    """{metric: {subset: {family: {arm: oracle mean}}}} (the oracle is model-independent: averaged over cards)."""
    out = {}
    for (met, subset, fg, ag), cs in ceil.items():
        out.setdefault(met, {}).setdefault(subset, {}).setdefault(fg, {})[ag] = float(np.mean(cs))
    return out


def _series(model, group=None):
    """One line per evaluation arm, colored by the training objective's arm shades; ``model`` (and the legend row
    ``group``) only when the figure's records carry one."""
    return [{"key": f"{model}-{arm}" if group else arm, "arm": arm, "label": ARM_LABEL[arm],
             "color": ARM_COLORS[model][arm]} | ({"model": model, "group": group} if group else {})
            for arm in ARM_ORDER]


def _common(records, ceilings, series, metrics=METRICS, arm_order=ARM_ORDER, families=FAMILY_ORDER):
    return {"metrics": [{k: m[k] for k in ("key", "label", "dir", "ceiling")} | {"subsets": None not in m["card"]}
                        for m in metrics],
            "subsets": SUBSETS, "default_subset": DEFAULT_SUBSET,
            "families": families, "default_family": "all",
            "arms": arm_order, "series": series, "ceilings": ceilings, "records": records}


def _sort_key(order, arm_order=ARM_ORDER):
    return lambda r: (FAMILY_ORDER.index(r["family"]), arm_order.index(r["arm"]), r["metric"],
                      r.get("subset") or "", order(r), r.get("model") or "")


def build_thinning(cards, sweep):
    if not cards:
        return None
    order, labels, d = thin_axis(sweep)
    vals, ceil = _cells(cards)
    recs = sorted(_records(vals), key=_sort_key(lambda r: order.index(r["level"])))
    present = [lv for lv in order if any(r["level"] == lv for r in recs)]
    base = sweep.get("base_level")                      # the level the fine-tunes start from: marked on the axis
    return {
        "figure": "thinning",
        "title": "Thinning the corpus for masked language modeling (λ=0)",
        "subtitle": "points = mean ± sd over seeds. x = per-ligand protein-identity clustering of the MLM stream.",
        "x": {"kind": "ordinal", "label": "Thinning (protein-identity threshold)", "order": present,
              "labels": {lv: labels[lv] for lv in present}, "d": {lv: d[lv] for lv in present}}
             | ({"marker": base} if base in present else {}),
        **_common(recs, _ceilings(ceil), _series("mlm")),
    }


def build_lambda(cards, sweep):
    if not cards:
        return None
    lam = {}
    for lv, _s, card in cards:
        lam.setdefault(lv, []).append(float(card["lambda"]))
    lam = {lv: float(np.mean(v)) for lv, v in lam.items()}
    vals, ceil = _cells(cards)
    recs = _records(vals)
    for r in recs:
        r["x"] = round(lam[r["level"]], 4)
    recs.sort(key=_sort_key(lambda r: r["x"]))
    return {
        "figure": "lambda",
        "title": "Co-training with the next-substitution objective",
        "subtitle": (f"points = mean ± sd over seeds. Fine-tunes of the {sweep.get('base_level')} MLM bases: λ=0 "
                     "continued MLM, λ=1 pure next-substitution."),
        "x": {"kind": "linear", "label": "Substitution weight (λ)"}       # λ*, carried into the interaction figure
             | ({"marker": float(sweep["interaction_lambda"])} if sweep.get("interaction_lambda") is not None else {}),
        **_common(recs, _ceilings(ceil), _series("cotrain")),
    }


def build_interaction(cards, sweep):
    mlm_cards, ct_cards = cards
    if not ct_cards:
        return None
    order, labels, d = thin_axis(sweep)
    v_mlm, c_mlm = _cells(mlm_cards, "mlm")
    v_ct, _ = _cells(ct_cards, "cotrain")
    recs = sorted(_records({**v_mlm, **v_ct}), key=_sort_key(lambda r: order.index(r["level"])))
    present = [lv for lv in order if any(r["level"] == lv for r in recs)]
    lam = float(sweep["interaction_lambda"])
    ft_label = "substitution (λ=1)" if lam == 1 else f"co-train (λ={lam:g})"
    return {
        "figure": "interaction",
        "title": "Co-training and corpus thinning",
        "subtitle": ("points = mean ± sd over seeds. Fine-tunes of each level's MLM bases: continued MLM (λ=0) vs "
                     f"{ft_label}, across the thinning axis."),
        "x": {"kind": "ordinal", "label": "Thinning (protein-identity threshold)", "order": present,
              "labels": {lv: labels[lv] for lv in present}, "d": {lv: d[lv] for lv in present}},
        **_common(recs, _ceilings(c_mlm), _series("mlm", "MLM (λ=0)") + _series("cotrain", ft_label)),
    }


def build_scaling(cards, sweep):
    if not cards:
        return None
    sc = sweep["scaling"]
    sizes = [z for z in (sc.get("figure_sizes") or sc["sizes"]) if any(c[0] == z for c in cards)]
    shades = size_shades(len(sizes))
    vals, ceil = {}, {}
    for z in sizes:
        v, c = _cells([(f"n{n}", seed, card) for zz, n, seed, card in cards if zz == z], z, SCALING_ARMS,
                      SCALING_METRICS)
        vals.update(v)
        for k, cs in c.items():
            ceil.setdefault(k, []).extend(cs)
    recs = [r for r in _records(vals) if r["family"] == "all"]   # both families pooled: no family toggle
    for r in recs:
        r["x"] = int(r["level"][1:])
    recs.sort(key=_sort_key(lambda r: r["x"], SCALING_ARMS))
    series = [{"key": z, "model": z, "label": str(sc["sizes"][z]["params"]), "group": "Parameters",
               "color": shades[i]} for i, z in enumerate(sizes)]
    exp = sc.get("figure_exp", "S")
    steps = max(int(a.get("steps") or 5003) for a in sweep["arms"] if a["exp"] == exp)
    return {
        "figure": "scaling",
        "title": "Scaling training ligands and model size",
        "subtitle": (f"points = mean ± sd over seeds. Co-train fine-tunes (λ={float(sc['lambda']):g}) of "
                     f"{sc['level']} MLM bases; each stage trains up to {steps:,} steps and keeps its "
                     "best-validation checkpoint. Held-out clade and trajectory are scored on the 50 landscapes "
                     "every n trains on, held-out ligand on 50 ligands no n trains on."),
        "x": {"kind": "log", "label": "Training ligands"},
        "default_arm": "trajectory",
        **_common(recs, _ceilings(ceil), series, SCALING_METRICS, SCALING_ARMS, families=["all"]),
    }


def _sanity(data):
    """Print the pooled held-out-clade / held-out-trajectory nonsyn Spearman curves (a quick look)."""
    levels = (data["x"]["order"] if data["x"]["kind"] == "ordinal"
              else [lv for _, lv in sorted({(r["x"], r["level"]) for r in data["records"]})])
    models = list(dict.fromkeys(s.get("model") for s in data["series"]))
    for arm in data["arms"]:
        for model in models:
            row = []
            for lv in levels:
                r = next((r for r in data["records"] if r["family"] == "all" and r["arm"] == arm
                          and r["metric"] == "spearman" and r["level"] == lv and r.get("model") == model), None)
                row.append(f"{lv}={r['mean']:.3f}" if r else f"{lv}=—")
            print(f"   {arm} ρ{' [' + model + ']' if model else ''}:  " + "  ".join(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards-root", default="trellis/source-data/cards", help="committed cards, one dir per draw")
    ap.add_argument("--best-root", default="trellis/source-data/cards-best",
                    help="committed best-validation cards (the scaling figure), one dir per draw")
    ap.add_argument("--sweep", default="trellis/source-data/sweep.yaml")
    ap.add_argument("--out-dir", default="viz/metrics/data")
    ap.add_argument("--meta", default="viz/metrics/meta.json")
    args = ap.parse_args()

    sweep = yaml.safe_load(pathlib.Path(args.sweep).read_text())
    root = pathlib.Path(args.cards_root)
    sets = sweep_sets(root / "trained", sweep)
    if "scaling" in sweep:
        sets["scaling"] = scaling_set(pathlib.Path(args.best_root) / sweep["scaling"]["best_draws"][0], sweep)
    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    figs = []
    for name, fn in (("thinning", build_thinning), ("lambda", build_lambda), ("interaction", build_interaction),
                     ("scaling", build_scaling)):
        data = fn(sets.get(name), sweep)
        if data is None:
            print(f"skip {name}: no matching cards under {args.best_root if name == 'scaling' else root}")
            continue
        (outdir / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
        figs.append({"id": name, "label": data["title"]})
        n_lv = len({r["level"] for r in data["records"]})
        print(f"wrote {outdir}/{name}.json | {len(data['records'])} records | {n_lv} levels")
        _sanity(data)
    if figs:
        pathlib.Path(args.meta).write_text(json.dumps({"datasets": figs, "default": "thinning"}, indent=2) + "\n")
        print(f"wrote {args.meta} | datasets: {[f['id'] for f in figs]}")


if __name__ == "__main__":
    main()
