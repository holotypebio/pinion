#!/usr/bin/env python
"""Distill the trellis lattice report cards into render-ready JSON for the manuscript/viz/metrics component.

Reads the committed cards (``trellis/source-data/cards/<draw>/<arm>.json``; the scaling figure's from
``cards-best/<draw>/``) and the sweep definition
(``trellis/source-data/sweep.yaml``: arm -> experiment / thinning level / λ / seed / size / n), and writes one JSON per
figure to ``manuscript/viz/metrics/data/`` plus the component's ``manuscript/viz/metrics/meta.json``. Five figures share the metrics component:

  * ``thinning``    — Experiment A: the pure-MLM (λ=0) bases vs the MLM stream's protein-identity thinning. Ordinal x.
  * ``lambda``      — Experiment B: fine-tunes of the ``base_level`` MLM bases vs the substitution weight λ (λ=0 is
                      continued MLM at matched compute). Linear x at each level's ``card["lambda"]``.
  * ``interaction`` — Experiments B+C: the λ=0 vs λ* (``interaction_lambda``) fine-tunes of every level's bases,
                      across the thinning axis. The series are model × arm.
  * ``scaling``     — Experiment L (``core50`` draw): the ``scaling.lambda`` fine-tunes of the scaling sweep
                      (up to 15,009 steps per stage, early-stopped) at their best-validation
                      checkpoints vs the number of training ligands (log x), one line per trunk size; the evaluation
                      arm (held-out clade / trajectory / ligand) is a toggle. Both ligand families are pooled (no
                      family toggle).
  * ``climb``       — the climb summary (``trellis/source-data/climb-summary.json``, rule trellis_climb_summary):
                      the ``climb.models`` along lineages, oracle vs model per step (dense linear x): the median γ
                      of the step's nonsynonymous substitutions, the mean expected dN/dS (log y) and the mean
                      Spearman of the model's γ with the truth over a keyframe's nonsynonymous candidates (model
                      only: the oracle's is 1), one arm at a time (held-out clade / trajectory / ligand). Steps
                      with fewer than ``climb.min_ligands`` contributing ligands are left out.

Metrics: information gain and top-10% recall (fraction of observed fixations among the model's top 10% of candidates),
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
    {"key": "recall10", "label": "Top-10% recall", "dir": "up", "ceiling": True,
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
        if arm["exp"] not in ("A", "B", "C"):                   # the scaling sweep (L): its own figure
            continue
        path = pathlib.Path(card_dir) / f"{arm['id']}.json"
        if not path.exists():
            continue
        card = _load_card(path)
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
    """[(size, n, seed, card)] for the scaling figure: the exp-L fine-tunes at ``scaling.lambda`` (core50 cards of
    their best-validation checkpoints)."""
    lam = float(sweep["scaling"]["lambda"])
    out = []
    for arm in sweep["arms"]:
        if arm["exp"] != "L" or float(arm["lambda"]) != lam:
            continue
        path = pathlib.Path(card_dir) / f"{arm['id']}.json"
        if path.exists():
            out.append((arm["size"], int(arm["n"]), int(arm["seed"]), _load_card(path)))
    return out


def _load_card(path):
    """A committed card; a diverged model's card (trellis/scripts/card.py) stops the build rather than plotting."""
    card = json.loads(pathlib.Path(path).read_text())
    if card.get("diverged"):
        raise SystemExit(f"{path}: the model diverged ({card['diverged']}); retrain or drop the arm")
    return card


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


# The climb figure: three panels, each at one statistic, two series. γ is the median: its φ-equivalent right tail
# (the few lineages still climbing) makes the mean the noisiest line on the plateau. dN/dS is the mean, the
# expectation the paper reports elsewhere. The Spearman panel shows when the model locks in to which mutations are
# better, free of γ's scale; it has no oracle line (the oracle's is 1). Information gain stays in the summary.
CLIMB_METRICS = [
    {"key": "gamma", "stat": "median", "label": "Median γ of nonsynonymous substitution", "dir": None,
     "ceiling": False, "subsets": False, "rule": 0},
    {"key": "omega", "stat": "mean", "label": "Expected dN/dS", "dir": None, "ceiling": False, "subsets": False,
     "scale": "log", "rule": 1},
    {"key": "spearman", "stat": "mean", "label": "Nonsynonymous Spearman", "dir": None, "ceiling": False,
     "subsets": False, "rule": 0, "oracle": False},
]
CLIMB_ARMS = ["clade", "trajectory", "ligand"]


def build_climb(summary, sweep):
    """The climb figure from the committed climb summary: per arm × step × panel (at the panel's statistic), the
    oracle (the summary's truth: one value) and the model (mean ± sd over seeds); a step joins when at least
    ``climb.min_ligands`` ligands contribute."""
    if not summary:
        return None
    min_lig = int(sweep.get("climb", {}).get("min_ligands", 1))
    recs = []
    for arm in CLIMB_ARMS:
        for row in summary["arms"].get(arm, []):
            if row["n_ligands"] < min_lig:
                continue
            for m in CLIMB_METRICS:
                cell = row.get(f"{m['key']}_{m['stat']}")
                oracle = m.get("oracle", True)
                if not cell or cell.get("model") is None or (oracle and cell.get("truth") is None):
                    continue
                base = {"level": f"s{row['step']}", "x": row["step"], "family": "all", "arm": arm,
                        "metric": m["key"]}
                if oracle:
                    recs.append(base | {"model": "oracle", "mean": cell["truth"], "sd": 0.0, "n_seeds": 1})
                recs.append(base | {"model": "model", "mean": cell["model"], "sd": cell["model_sd"] or 0.0,
                                    "n_seeds": summary["n_seeds"]})
    if not recs:
        return None
    recs.sort(key=lambda r: (CLIMB_ARMS.index(r["arm"]), r["metric"], r["model"], r["x"]))
    series = [{"key": "oracle", "model": "oracle", "label": "oracle", "color": ROLE["theory"]},
              {"key": "model", "model": "model", "label": "model", "color": ROLE["primary"]}]
    return {
        "figure": "climb",
        "title": "Climbing to a fitness peak",
        "subtitle": ("lines = median γ (over each lineage's next nonsynonymous substitution, from its exact "
                     "distribution), mean dN/dS and mean Spearman of the model's γ with the truth over each "
                     "keyframe's nonsynonymous candidates, at each step; model band = ± sd over seeds. Oracle = the "
                     "folded landscape, true mutation spectrum and fixation law; model = the λ* fine-tunes."),
        "x": {"kind": "linear", "label": "Substitutions since a random start", "dense": True, "unit": "step"},
        "default_arm": "trajectory",
        "metrics": [{k: v for k, v in m.items() if k not in ("stat", "oracle")} for m in CLIMB_METRICS],
        "families": ["all"], "default_family": "all",
        "arms": CLIMB_ARMS, "series": series, "ceilings": {}, "records": recs,
    }


def build_scaling(cards, sweep):
    if not cards:
        return None
    sc = sweep["scaling"]
    sizes = [z for z in sc["sizes"] if any(c[0] == z for c in cards)]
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
    steps = max(int(a["steps"]) for a in sweep["arms"] if a["exp"] == "L")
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
    ap.add_argument("--climb", default="trellis/source-data/climb-summary.json", help="the committed climb summary")
    ap.add_argument("--out-dir", default="manuscript/viz/metrics/data")
    ap.add_argument("--meta", default="manuscript/viz/metrics/meta.json")
    args = ap.parse_args()

    sweep = yaml.safe_load(pathlib.Path(args.sweep).read_text())
    root = pathlib.Path(args.cards_root)
    sets = sweep_sets(root / "trained", sweep)
    if "scaling" in sweep:
        sets["scaling"] = scaling_set(pathlib.Path(args.best_root) / sweep["scaling"]["best_draws"][0], sweep)
    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    figs = []
    climb = pathlib.Path(args.climb)
    sets["climb"] = json.loads(climb.read_text()) if climb.exists() else None
    for name, fn in (("thinning", build_thinning), ("lambda", build_lambda), ("interaction", build_interaction),
                     ("scaling", build_scaling), ("climb", build_climb)):
        data = fn(sets.get(name), sweep)
        if data is None:
            src = {"scaling": args.best_root, "climb": args.climb}.get(name, root)
            print(f"skip {name}: no matching cards under {src}")
            continue
        (outdir / f"{name}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
        figs.append({"id": name, "label": data["title"]})
        n_lv = len({r["level"] for r in data["records"]})
        print(f"wrote {outdir}/{name}.json | {len(data['records'])} records | {n_lv} levels")
        if name != "climb":
            _sanity(data)
    if figs:
        pathlib.Path(args.meta).write_text(json.dumps({"datasets": figs, "default": "thinning"}, indent=2) + "\n")
        print(f"wrote {args.meta} | datasets: {[f['id'] for f in figs]}")


if __name__ == "__main__":
    main()
