#!/usr/bin/env python
"""Distill a committed eval bundle into render-ready JSON for the manuscript/viz/fitness-effects component.

Reads an analysis's ``eval-card`` bundle (``dfe.json`` + ``strat.json``) and writes one minified
``<out-dir>/<dataset>.json`` plus the component-root ``meta.json`` (upserted, so multiple analyses
accumulate as datasets). All binning / aggregation lives here so the figure's ``render()`` stays pure.

Four panels (a sparer subset of manifold's experiments/plot_dfe.py), bins matched to it:
  A per-fixation info-gain   strat.rows[].ig (all) / .ig_ns (nonsyn pool)   hist on [-6,8]
  B capture curve            strat.rows[].rq / .rq_ns                       cap(q)=mean(rq<=q)
  C DFE available vs fixed   dfe.background / dfe.foreground (gamma=kappa*ell)  hist over the full γ range
  D fixation propensity      fixed/available density ratio + Kimura phi(gamma)  same γ bins
                             (empirical ratio drawn over the contiguous span bounded by bins with >= min_count)

With ``--dnds`` (an analysis's synonymous-yardstick seam, e.g. rubisco/scripts/dnds_calibration.py), D is
re-anchored on synonymous changes and panels E and F are added, per model variant (panel keys in brackets):
  D dN/dS per γ class        [gammaDnds] observed nonsyn fixations / their neutral expectation from the synonymous clock, per
                             unit γ bin (all and held-out branches, family-bootstrap CIs), against φ(γ) UNSCALED
                             (φ(0) = 1 is the synonymous rate); replaces the fixed/available propensity
  E tree tiles               [dnds] empirical dN/dS of disjoint tree tiles vs the model's ω from each node's DFE
  F fixed γ per clade        [ridges] the γ of short-branch nonsyn fixations (the panel C set) per major clade, a
                             Gaussian-smoothed density (bandwidth RIDGE_BW) with its median and the clade's
                             empirical dN/dS

The γ panels (C, D) are binned over the FULL data range (0.25-wide bins on a grid through the default view
[-15, +10], which is always covered), so nothing is dropped and the densities are normalized over every
substitution. ``xdomain`` is only the default view: a figure can widen or narrow it per use with the
component's ``xmin=``/``xmax=`` directive options (e.g. rubisco, whose fixed γ runs well past +10).

    python scripts/build_fitness_effects_data.py --bundle s9/source-data/fitness-effects --dataset s9
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from palette import CLADE_COLORS, ROLE

# Roles from the shared palette (scripts/palette.py): nonsyn / selection-aware = the primary blue, all substitutions
# = brown, available pool = light grey, Kimura = ink.
NON, ALLC, AVAIL, KIMURA = ROLE["primary"], ROLE["allSubs"], ROLE["available"], ROLE["theory"]


def phi(g):
    """Kimura fixation probability (relative): gamma/(1-e^-gamma), with the gamma->0 limit."""
    g = np.asarray(g, float)
    return np.where(np.abs(g) < 1e-6, 1.0 + g / 2.0, g / (1.0 - np.exp(-g)))


def hist_bins(x, edges):
    """Density histogram as a list of {x1, x2, y} (one per bin) for Plot.rectY."""
    y, _ = np.histogram(np.asarray(x, float), bins=edges, density=True)
    return [{"x1": float(edges[i]), "x2": float(edges[i + 1]), "y": float(y[i])} for i in range(len(y))]


GAMMA_VIEW = (-15.0, 10.0)   # default γ view (panels C, D) and the Kimura-overlay scaling window
GAMMA_BIN = 0.25


def gamma_edges(*arrays):
    """0.25-wide γ bin edges spanning all the data AND the default view, on a grid through GAMMA_VIEW[0]."""
    vals = np.concatenate([np.asarray(a, float) for a in arrays])
    vals = vals[np.isfinite(vals)]
    lo = min(GAMMA_VIEW[0], np.floor(vals.min() / GAMMA_BIN) * GAMMA_BIN)
    hi = max(GAMMA_VIEW[1], np.ceil(vals.max() / GAMMA_BIN) * GAMMA_BIN)
    return lo + GAMMA_BIN * np.arange(int(round((hi - lo) / GAMMA_BIN)) + 1)


def finite_or_none(a):
    return [None if not np.isfinite(v) else float(v) for v in a]


def _panels(dfe, strat, min_count=10, shared_gamma_edges=None):
    """Build the four figure panels from a (dfe, strat) pair — shared by the full contextual model and
    the context-free additive baseline, so both variants are binned identically. When
    ``shared_gamma_edges`` is given it is used for panels C/D instead of this pair's own range, so the
    two variants land on one γ grid (identical x-structure, for the figure's toggle transition)."""
    rows = strat["rows"]
    kappa = dfe.get("kappa")
    group = strat.get("group") or dfe.get("kappa_group")

    # --- A: per-fixation info-gain (nats) ---
    ig_all = np.array([r["ig"] for r in rows if r.get("ig") is not None], float)
    ig_ns = np.array([r["ig_ns"] for r in rows if r.get("ig_ns") is not None], float)
    ig_edges = np.linspace(-6, 8, 57)
    infogain = {
        "xlabel": "Information gain (nats)", "xdomain": [-4, 6], "zero": 0,
        "series": [
            {"key": "all", "label": "all substitutions", "color": ALLC,
             "n": int(ig_all.size), "mean": float(ig_all.mean()) if ig_all.size else None,
             "bins": hist_bins(ig_all, ig_edges)},
            {"key": "ns", "label": "nonsyn", "color": NON,
             "n": int(ig_ns.size), "mean": float(ig_ns.mean()) if ig_ns.size else None,
             "bins": hist_bins(ig_ns, ig_edges)},
        ],
    }

    # --- B: capture curve  cap(q) = fraction of observed with rank_quantile <= q ---
    rq_all = np.array([r["rq"] for r in rows if r.get("rq") is not None], float)
    rq_ns = np.array([r["rq_ns"] for r in rows if r.get("rq_ns") is not None], float)
    q = np.linspace(0, 1, 201)
    cap = lambda a: (a[:, None] <= q[None, :]).mean(axis=0) if a.size else np.zeros_like(q)
    mark = 0.1                                              # the top-10%-nominated guide (dashed vertical)
    markcap = lambda a: float((a <= mark).mean()) if a.size else None   # fraction of observed captured in the top 10%
    capture = {
        "xlabel": "Fraction of candidates nominated", "ylabel": "Fraction of observed captured", "mark": mark,
        "q": finite_or_none(q),
        "series": [
            {"key": "all", "label": "all substitutions", "color": ALLC, "n": int(rq_all.size),
             "mark_capture": markcap(rq_all), "y": finite_or_none(cap(rq_all))},
            {"key": "ns", "label": "nonsyn", "color": NON, "n": int(rq_ns.size),
             "mark_capture": markcap(rq_ns), "y": finite_or_none(cap(rq_ns))},
        ],
    }

    # --- C: DFE  available pool vs realized fixations on gamma = kappa*ell ---
    bg = np.asarray(dfe["background"], float)
    fg = np.asarray(dfe["foreground"], float)
    dfe_edges = shared_gamma_edges if shared_gamma_edges is not None else gamma_edges(bg, fg)
    dfe_panel = {
        "xlabel": "Scaled selective coefficient γ", "xdomain": list(GAMMA_VIEW), "drift": [-1, 1],
        "available": {"label": "available", "color": AVAIL,
                      "n": int(dfe.get("n_background_full", bg.size)), "median": float(np.median(bg)),
                      "bins": hist_bins(bg, dfe_edges)},
        "fixed": {"label": "fixed", "color": NON,
                  "n": int(dfe.get("n_foreground", fg.size)), "median": float(np.median(fg)),
                  "bins": hist_bins(fg, dfe_edges)},
    }

    # --- D: fixation propensity  (fixed density / available density) vs Kimura phi(gamma) ---
    gedges = dfe_edges
    gctr = 0.5 * (gedges[:-1] + gedges[1:])
    hb, _ = np.histogram(bg, bins=gedges, density=True)
    hf, _ = np.histogram(fg, bins=gedges, density=True)
    ratio = hf / np.where(hb > 0, hb, np.nan)
    ph = phi(gctr)
    # Scale phi to overlay the empirical ratio, matching means over the default view window (the bins the
    # figure always used), so the overlay doesn't depend on how far the data's tails happen to reach.
    win = (gctr >= GAMMA_VIEW[0]) & (gctr <= GAMMA_VIEW[1])
    kimura = ph / np.nanmean(ph[win]) * np.nanmean(ratio[win])
    # Gate the EMPIRICAL ratio to well-sampled bins. hf/hb is a ratio of two densities, so a bin holding only a
    # handful of substitutions (few fixed at low γ, few available at high γ) gives a wild ratio that is pure
    # small-sample noise. Keep ONE contiguous segment: find the first and last bin where BOTH the fixed and
    # available histograms clear min_count raw substitutions, draw every bin between them (so a lone sparse bin
    # in the interior doesn't punch a gap), and null out only the under-sampled low/high-γ tails. The Kimura
    # overlay (theory) is scaled to the full-range mean above and spans the whole γ axis.
    cf, _ = np.histogram(fg, bins=gedges)                   # raw counts (not density) gate the ratio
    cb, _ = np.histogram(bg, bins=gedges)
    enough = (cf >= min_count) & (cb >= min_count)
    if enough.any():
        lo = int(np.argmax(enough)); hi = len(enough) - 1 - int(np.argmax(enough[::-1]))
        span = np.zeros(enough.shape, bool); span[lo:hi + 1] = True
        ratio = np.where(span, ratio, np.nan)
    else:
        ratio = np.full(ratio.shape, np.nan)
    propensity = {
        "xlabel": "Scaled selective coefficient γ", "ylabel": "Fixed / available", "xdomain": list(GAMMA_VIEW), "drift": [-1, 1],
        "color": NON, "kimuraColor": KIMURA, "min_count": int(min_count),
        "g": finite_or_none(gctr), "ratio": finite_or_none(ratio), "kimura": finite_or_none(kimura),
    }

    return ({"infogain": infogain, "capture": capture, "dfe": dfe_panel, "propensity": propensity},
            (float(kappa) if kappa is not None else None), group)


PHI_GRID = np.round(np.arange(-15.0, 40.0001, 0.1), 3)   # the unscaled Kimura curve for the re-anchored panel D
HELDOUT = ROLE["heldout"]                                 # held-out branches (yellow rings), as in fig:evaluation


def _phi_stable(g):
    """phi(g) = g / (1 - e^-g) without overflow in the deleterious tail (the plotting phi() above overflows
    below g ~ -709; this one is exact everywhere)."""
    g = np.asarray(g, float)
    a = np.abs(g)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(g >= 0, g / -np.expm1(-a), a * np.exp(-a) / -np.expm1(-a))
    return np.where(a < 1e-6, 1.0 + g / 2.0, out)


def _dnds_panels(dn, model):
    """Panels D (``gammaDnds``: dN/dS per γ class against unscaled φ) and E (``dnds``: tree tiles) for one model
    ("full"/"additive") of a dnds.json seam. Bins and tiles keep one order across models, so the toggle can tween
    them index by index."""
    gb = dn["gamma_bins"][model]

    def series(sr):
        ok = [w is not None for w in sr["omega"]]
        return {"x": [g if k else None for g, k in zip(sr["gbar"], ok)], "y": sr["omega"],
                "lo": sr.get("lo"), "hi": sr.get("hi"), "n": int(sum(sr["O"]))}

    gamma_dnds = {
        "xlabel": "Scaled selective coefficient γ", "ylabel": "dN/dS", "xdomain": list(GAMMA_VIEW),
        "ref": 1.0, "color": NON, "heldoutColor": HELDOUT, "kimuraColor": KIMURA,
        "all": series(gb["all"]), "test": series(gb["test"]),
        "phi": {"g": PHI_GRID.tolist(), "y": [float(f"{v:.5g}") for v in _phi_stable(PHI_GRID)]},
    }
    cols = dn["tiles"]["columns"]
    ix = {c: i for i, c in enumerate(cols)}
    ez = "EZ_full" if model == "full" else "EZ_add"
    rows = dn["tiles"]["rows"]
    # Clade colors come from the shared palette by key, not from the seam, so a palette change needs no recalibration.
    color = {c["key"]: CLADE_COLORS.get(c["key"], CLADE_COLORS["other"]) for c in dn["clades"]}
    clades = [{"key": c["key"], "label": c["label"], "color": color[c["key"]]} for c in dn["clades"]]
    tiles = {
        "xlabel": "Expected dN/dS from model", "ylabel": "Empirical dN/dS",
        "x": [round(r[ix[ez]] / r[ix["E0"]], 5) for r in rows], "y": [round(r[ix["N"]] / r[ix["E0"]], 5) for r in rows],
        "s": [r[ix["S"]] for r in rows], "clade": [r[ix["clade"]] for r in rows], "clades": clades,
        "tileSyn": dn["tiles"]["K"], "rho": round(dn["stats"]["tiles"][model]["spearman"], 4),
    }
    # For the tile's tip: its dominant family, as an index into ``families`` (null where the seam fell back to the
    # clade for want of a family), and the median γ of its nonsynonymous fixations (null: it has none).
    fams = [None if r[ix["family"]] in color else r[ix["family"]] for r in rows]
    tiles["families"] = sorted({f for f in fams if f})
    at = {f: i for i, f in enumerate(tiles["families"])}
    tiles["family"] = [at.get(f) for f in fams]
    gmed = "gmed_full" if model == "full" else "gmed_add"
    if gmed in ix:
        tiles["g"] = [None if r[ix[gmed]] is None else round(r[ix[gmed]], 2) for r in rows]
    return gamma_dnds, tiles, _ridges_panel(dn, model, color)


RIDGE_BW = 0.75   # γ: Gaussian kernel bandwidth for the panel F densities


def _ridges_panel(dn, model, color):
    """Panel F (``ridges``): per major clade, in tree order, the γ of short-branch nonsyn fixations as a density on
    the seam's 0.25-wide grid, smoothed with a Gaussian kernel (sd RIDGE_BW) and normalized over the clade's every
    fixation (tails off the grid included), with its median and the clade's empirical dN/dS (all branches, as in
    the text). One grid and clade order across models, so the toggle tweens row by row."""
    cf = dn["clade_fixed"]
    w = cf["width"]
    g = cf["lo"] + w * (np.arange(cf["nbin"]) + 0.5)
    k = np.arange(-int(4 * RIDGE_BW / w), int(4 * RIDGE_BW / w) + 1) * w
    kern = np.exp(-0.5 * (k / RIDGE_BW) ** 2)
    kern /= kern.sum()
    emp = {c["key"]: c["emp"] for c in dn["clades"]}
    label = {c["key"]: c["label"] for c in dn["clades"]}
    rows = []
    for c in cf["clades"]:
        r = c[model]
        dens = np.convolve(np.asarray(r["counts"], float), kern, mode="same") / (r["n"] * w)
        rows.append({"key": c["key"], "label": label.get(c["key"], c["key"]), "color": color.get(c["key"]),
                     "n": r["n"], "median": r["median"], "dnds": emp.get(c["key"]),
                     "y": [round(float(v), 5) for v in dens]})
    return {"xlabel": "Scaled selective coefficient γ", "xdomain": list(GAMMA_VIEW),
            "g": [round(float(v), 3) for v in g], "rows": rows}


def build(bundle_dir, dataset, min_count=10, additive_dir=None, dnds_path=None):
    bundle = pathlib.Path(bundle_dir)
    dfe = json.loads((bundle / "dfe.json").read_text())
    strat = json.loads((bundle / "strat.json").read_text())

    # Optional context-free variant (the site-specific additive baseline): same panels, same binning, so
    # the figure can toggle context-dependent <-> context-free. See rubisco/scripts/context_gain.py.
    a_dfe = a_strat = shared = None
    if additive_dir:
        adir = pathlib.Path(additive_dir)
        a_dfe = json.loads((adir / "dfe.additive.json").read_text())
        a_strat = json.loads((adir / "strat.additive.json").read_text())
        # Bin the γ panels (C, D) on ONE grid spanning BOTH variants, so the full and context-free marks
        # share x-structure in every panel and the figure can morph them vertex-for-vertex on toggle.
        shared = gamma_edges(dfe["background"], dfe["foreground"], a_dfe["background"], a_dfe["foreground"])

    dn = json.loads(pathlib.Path(dnds_path).read_text()) if dnds_path else None

    def with_dnds(panels, model):
        # The synonymous-anchored D replaces the fixed/available propensity; E (tree tiles) and F (fixed γ per
        # clade) follow it.
        if dn is None:
            return panels
        d, e, f = _dnds_panels(dn, model)
        out = {k: v for k, v in panels.items() if k != "propensity"}
        out["gammaDnds"], out["dnds"], out["ridges"] = d, e, f
        return out

    panels, kappa, group = _panels(dfe, strat, min_count, shared)
    out = {"dataset": dataset, "group": group, "kappa": kappa, "panels": with_dnds(panels, "full")}
    if additive_dir:
        a_panels, a_kappa, _ = _panels(a_dfe, a_strat, min_count, shared)
        out["contextFree"] = {"kappa": a_kappa, "panels": with_dnds(a_panels, "additive")}
    return out


def upsert_meta(meta_path, dataset, label):
    """Read-modify-write the component-root meta.json so later analyses accumulate as datasets."""
    meta = {"datasets": [], "default": dataset}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            pass
    datasets = [d for d in meta.get("datasets", []) if d.get("id") != dataset]
    datasets.append({"id": dataset, "label": label})
    datasets.sort(key=lambda d: d["id"])
    meta["datasets"] = datasets
    meta.setdefault("default", dataset)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="s9/source-data/fitness-effects", help="dir holding dfe.json + strat.json")
    ap.add_argument("--dataset", default="s9", help="output id (data/<dataset>.json) and meta entry")
    ap.add_argument("--label", default=None, help="human label for the meta dataset entry")
    ap.add_argument("--out-dir", default="manuscript/viz/fitness-effects/data")
    ap.add_argument("--additive-bundle", default=None,
                    help="optional dir with strat.additive.json + dfe.additive.json (the context-free "
                         "additive baseline); adds a `contextFree` variant the figure can toggle to")
    ap.add_argument("--dnds", default=None,
                    help="optional dnds.json (the synonymous-yardstick seam): re-anchors panel D on synonymous "
                         "changes (dN/dS per γ class vs unscaled φ) and adds panels E (tree tiles) and F (fixed γ "
                         "per clade), per variant")
    ap.add_argument("--propensity-min-count", type=int, default=10,
                    help="panel D: draw the empirical fixed/available ratio only in bins with this many "
                         "raw fixed AND available substitutions (gates out the noisy low/high-γ tails)")
    args = ap.parse_args()

    outdir = pathlib.Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = build(args.bundle, args.dataset, args.propensity_min_count, args.additive_bundle, args.dnds)
    (outdir / f"{args.dataset}.json").write_text(json.dumps(data, separators=(",", ":")))
    label = args.label or data.get("group") or args.dataset
    upsert_meta(outdir.parent / "meta.json", args.dataset, label)

    ig = data["panels"]["infogain"]["series"]
    kappa_s = f"{data['kappa']:.3f}" if data.get("kappa") is not None else "n/a"
    print(f"wrote {outdir}/{args.dataset}.json  kappa={kappa_s} "
          f"full ig_all(n={ig[0]['n']},μ={ig[0]['mean']:+.2f}) ig_ns(n={ig[1]['n']},μ={ig[1]['mean']:+.2f})")
    if "contextFree" in data:
        cig = data["contextFree"]["panels"]["infogain"]["series"]
        print(f"  +contextFree ig_all(μ={cig[0]['mean']:+.2f}) ig_ns(μ={cig[1]['mean']:+.2f})"
              f"  ->  ΔI_ns={ig[1]['mean'] - cig[1]['mean']:+.2f} nats")
    if "dnds" in data["panels"]:
        ln = data["panels"]["dnds"]
        print(f"  +dnds: panel D per-γ dN/dS ({sum(v is not None for v in data['panels']['gammaDnds']['all']['y'])} bins), "
              f"panel E {len(ln['x'])} tiles (>= {ln['tileSyn']:g} syn), panel F "
              f"{len(data['panels']['ridges']['rows'])} clades")
    print(f"upserted {outdir.parent}/meta.json  label={label!r}")


if __name__ == "__main__":
    main()
