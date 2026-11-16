#!/usr/bin/env python3
"""Nearly neutral evolution of S9 as a walk along a contour of its fitness landscape (laptop, from the per-node dump).

Spec: ``notes/2026-11-08-s9-hillside-spec.md``. At node n a confident site's deficit is g_n(i) = max_v gamma_n(i, v)
>= 0, zero when the site carries its best residue. The summit (peak) is the best residue at every confident site (the
additive approximation), the altitude D_n = sum_i g_n(i) is in gamma below it, and a site is off peak when g > 0. The
drift-selection expectation is Sella and Hirsh's stationary distribution, site by site: P(v) ~ pi(v) exp(gamma(v)), with
pi the neutral residue frequencies of a codon model at S9's GC content.

  run        A the contour (the altitude of every observed tip, in tree order), B the altitude as sites off peak
             times their mean gap (tips and GTDB families; the per-site view along the sequence stays in the seam),
             C drift-selection balance site by site, D the turnover of the available set (mutations
             closed and opened per fixation at the sites it leaves unchanged, against the ~50 allowed), E closings
             and openings at other sites by 3D distance, F the coupling map from fixations against the 8FR8 contacts;
             also the fixations by their site's state (at its peak or off peak, in the seam), the caveats
             (familiarity, clades) and robustness (priors, the confident set).
  self-test  toy landscapes, the two-residue stationary expectation, APC on a planted coupling, distance classes.

    hillside.py run --dump data/bundle/logp.actino.npz --auspice data/auspice/actino.auspice.json \\
        --taxonomy data/gtdb/bac120_taxonomy_r226.tsv.gz --structure data/structure/8FR8.cif \\
        --structure-tip GCF_000015005 --out data/neutral-network/hillside.json
    hillside.py self-test
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import pathlib
import sys

import numpy as np

import neutral_network as nn                        # the tree, landscapes, structure and fixation machinery

TINY = 1e-6                                         # a site is off peak when its best alternative beats it by more
DEFICIT_BINS = ((0, 1), (1, 2), (2, 4), (4, None))  # off-peak sites by deficit (gamma)
WINDOW, STEP = 301, 25                              # A: running quantiles over 301 tips, at every 25th tip
QUANTILES = (10, 25, 50, 75, 90)
ORDER_MIN = 0.04                                    # A: label the GTDB orders holding at least 4% of tips
GAP_EDGES = (0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, np.inf)   # C: gap between a site's best and second-best residue
EFFECT_EDGES = np.arange(-6, 6.01, 0.5)             # D: the fixation's effect, tails folded into the end bins
D3_CLASSES = (5.0, 10.0)                            # E: contact < 5 A, 5-10 A, >= 10 A
D3_LABELS = ("contact (< 5 Å)", "5–10 Å", "10 Å or more")
MIN_FIX, MIN_PAIR = 3, 3                            # F: fixations at a site, and fixations behind a pair
LONG_RANGE = 6                                      # F: residues apart along the reference protein
TOP = (10, 25, 50, 100)
CONTACT_DRAW = 8.0                                  # F: lower triangle drawn to 8 A
GENUS_MIN = 30                                      # caveats: genera with at least 30 tips
TAXON_MIN = 30                                      # B: families with at least 30 tips
SUMMARY_K, SUMMARY_GAP = 40, (0.0, 5.0, 0.1)        # B: the tips' density, sites off peak by mean gap (bins)


# ---------------------------------------------------------------------------- estimators

def codon_prior(gc=None):
    """Neutral stationary residue frequencies of a codon model with independent positions at GC content gc (stops
    excluded); gc None weights each sense codon equally (codon degeneracy alone)."""
    aas = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    w = np.zeros(20)
    for k, cod in enumerate(itertools.product("TCAG", repeat=3)):
        if aas[k] != "*":
            w[nn.AA_IDX[aas[k]]] += 1.0 if gc is None else np.prod([gc / 2 if b in "GC" else (1 - gc) / 2 for b in cod])
    return w / w.sum()


def stationary(G, prior):
    """Drift-selection expectation per site (last axis: the 20 residues, gamma relative to the one carried): residue v
    with probability ~ prior(v) exp(gamma(v)). Returns the expected deficit, its variance, the probability of sitting
    off the best residue, and the gap between the best and the second-best residue."""
    g = G.max(-1, keepdims=True)
    w = prior * np.exp(G - g)
    w = w / w.sum(-1, keepdims=True)
    cost = g - G
    m = (w * cost).sum(-1)
    v = (w * cost ** 2).sum(-1) - m ** 2
    best = np.argmax(G, axis=-1)
    p_off = 1.0 - np.take_along_axis(w, best[..., None], -1)[..., 0]
    srt = np.sort(G, axis=-1)
    return m, v, p_off, srt[..., -1] - srt[..., -2]


def apc(M):
    """Average-product correction of a symmetric coupling matrix with missing pairs (NaN)."""
    r = np.nanmean(M, 1)
    return M - np.outer(r, r) / np.nanmean(M)


def distance_class(d):
    """0 contact (< 5 A), 1 for 5-10 A, 2 for 10 A or more, -1 without a distance."""
    d = np.asarray(d, dtype=float)
    return np.where(np.isnan(d), -1, np.where(d < D3_CLASSES[0], 0, np.where(d < D3_CLASSES[1], 1, 2)))


def typical(k, D):
    """Among the items with the median count, the one whose altitude is closest to the median (first on ties)."""
    idx = np.flatnonzero(k == int(np.median(k)))
    return int(idx[np.argmin(np.abs(D[idx] - np.median(D)))])


def load_ranks(tax_path, genomes):
    """GTDB ranks ({o, f, g, ...}) per tip, by accession without the version suffix."""
    want = {}
    for i, g in enumerate(genomes):
        if g:
            acc = g.split("_", 1)[1] if "_" in g else g
            want.setdefault(acc.rsplit(".", 1)[0], []).append(i)
    ranks = [None] * len(genomes)
    with gzip.open(tax_path, "rt") as fh:
        for line in fh:
            acc, tax = line.rstrip("\n").split("\t")
            for i in want.get(acc[3:].rsplit(".", 1)[0], ()):
                ranks[i] = dict(r.split("__", 1) for r in tax.split(";"))
    return ranks


def tip_gc(dump_path, tree):
    """GC content of the tips' S9 coding sequences, from the dump."""
    z = np.load(dump_path, allow_pickle=False)
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    is_tip = np.array([tree.is_leaf[index[str(x)]] for x in z["node_id"]])
    owner = np.repeat(np.arange(is_tip.size), 3 * np.diff(z["node_off"]))
    nt = z["node_nt"][is_tip[owner]]
    gc, at = np.isin(nt, (b"G", b"C")).sum(), np.isin(nt, (b"A", b"T")).sum()
    return float(gc / (gc + at))


def r(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def tri(t, d=3):
    return [r(v, d) for v in t]


# ---------------------------------------------------------------------------- the run

def per_node(L, tree, nodes, conf, priors):
    """For every eligible node: per-site deficit, off-peak flag, gap to the second-best residue and the expected
    off-peak probability (GC prior); per node the altitude, off-peak count, availability and each prior's expectation."""
    C = conf.size
    out = {"g": np.zeros((nodes.size, C), np.float32), "has": np.zeros((nodes.size, C), bool),
           "gap": np.zeros((nodes.size, C), np.float32), "p_off": np.zeros((nodes.size, C), np.float32),
           "uphill": np.zeros(nodes.size), "side_off": np.zeros(nodes.size), "side_peak": np.zeros(nodes.size),
           "ED": {p: np.zeros(nodes.size) for p in priors}, "VD": {p: np.zeros(nodes.size) for p in priors},
           "Ek": {p: np.zeros(nodes.size) for p in priors}}
    for chunk in np.array_split(np.arange(nodes.size), max(1, nodes.size // 1000)):
        G = L.G[nodes[chunk]][:, conf, :].astype(float)
        has = ~np.isnan(G[..., 0])
        G0 = np.where(has[..., None], G, 0.0)
        cur = np.arange(20)[None, None, :] == np.minimum(L.R[nodes[chunk]][:, conf], 19)[..., None]
        g = G0.max(-1)
        off = (g > TINY) & has
        side = (G0 > nn.ALLOWED) & (G0 <= 0) & ~cur & has[..., None]
        out["g"][chunk], out["has"][chunk] = np.where(has, g, 0), has
        out["uphill"][chunk] = ((G0 > 0) & has[..., None]).sum((1, 2))
        out["side_off"][chunk] = (side & off[..., None]).sum((1, 2))
        out["side_peak"][chunk] = (side & ~off[..., None]).sum((1, 2))
        for name, pi in priors.items():
            m, v, p_off, gap = stationary(G0, pi)
            out["ED"][name][chunk] = np.where(has, m, 0).sum(1)
            out["VD"][name][chunk] = np.where(has, v, 0).sum(1)
            out["Ek"][name][chunk] = np.where(has, p_off, 0).sum(1)
            if name == "gc":
                out["gap"][chunk], out["p_off"][chunk] = gap, p_off
    out["off"] = (out["g"] > TINY) & out["has"]
    out["k"] = out["off"].sum(1)
    out["D"] = out["g"].sum(1).astype(float)
    return out


def panel_contour(tips_row, X, ranks_tips):
    D = X["D"][tips_row]
    half = WINDOW // 2
    pos = np.arange(0, D.size, STEP)
    q = np.array([np.percentile(D[max(0, p - half):p + half + 1], QUANTILES) for p in pos])
    orders = {}
    for i, rk in enumerate(ranks_tips):
        orders.setdefault((rk or {}).get("o") or "?", []).append(i)
    labels = [{"order": o, "tips": len(ix), "x": int(np.median(ix)), "lo": int(np.percentile(ix, 5)),
               "hi": int(np.percentile(ix, 95))}
              for o, ix in orders.items() if o != "?" and len(ix) >= ORDER_MIN * D.size]
    return {"tips": int(D.size), "window": WINDOW, "x": pos.tolist(),
            "q": {str(k): [r(v, 2) for v in q[:, i]] for i, k in enumerate(QUANTILES)},
            "median": r(np.median(D), 2), "iqr": [r(np.percentile(D, 25), 2), r(np.percentile(D, 75), 2)],
            "orders": sorted(labels, key=lambda d: d["x"])}


def panel_anatomy(tips_row, X, conf, refnum):
    g, off, has = X["g"][tips_row], X["off"][tips_row], X["has"][tips_row]
    k, D = X["k"][tips_row], X["D"][tips_row]
    share = off.sum(0) / np.maximum(has.sum(0), 1)
    when_off = np.where(off.sum(0) > 0, np.where(off, g, 0).sum(0) / np.maximum(off.sum(0), 1), np.nan)
    t = typical(k, D)
    pooled = g[off]
    bins = []
    for lo, hi in DEFICIT_BINS:
        m = (g > lo + (TINY if lo == 0 else 0)) & (np.ones_like(g, bool) if hi is None else g <= hi) & off
        bins.append({"lo": lo, "hi": hi, "sites": r(m.sum(1).mean(), 2), "gamma": r(np.where(m, g, 0).sum(1).mean(), 2)})
    n_sites = has.sum(1)
    return {
        "sites": [{"col": int(c), "residue": refnum[c], "share_off": r(share[i], 4), "deficit_when_off": r(when_off[i], 3)}
                  for i, c in enumerate(conf)],
        "typical": {"k": int(k[t]), "D": r(D[t], 2),
                    "off": [{"col": int(conf[i]), "residue": refnum[conf[i]], "deficit": r(g[t, i], 3)}
                            for i in np.flatnonzero(off[t])]},
        "per_tip": {"sites": r(np.median(n_sites), 1), "at_peak": r(np.median(n_sites - k), 1),
                    "at_peak_mean": r((n_sites - k).mean(), 2), "off": r(np.median(k), 1), "off_mean": r(k.mean(), 2),
                    "off_iqr": [r(np.percentile(k, 25), 1), r(np.percentile(k, 75), 1)],
                    "altitude": r(np.median(D), 2), "altitude_mean": r(D.mean(), 2),
                    "deficit_per_off_site": {"mean": r(pooled.mean(), 3), "median": r(np.median(pooled), 3)},
                    "bins": bins},
        "available": {"uphill": r(np.median(X["uphill"][tips_row]), 1),
                      "sideways_at_off_peak": r(X["side_off"][tips_row].mean(), 2),
                      "sideways_at_peak": r(X["side_peak"][tips_row].mean(), 2),
                      "allowed": r(np.median(X["uphill"][tips_row] + X["side_off"][tips_row] + X["side_peak"][tips_row]), 1)},
    }


def panel_summary(tips_row, X, ranks_tips):
    """B: each tip's altitude split into how many sites are off peak (k) and their mean gap (D / k), so altitude =
    count x gap; the tips' density, and GTDB families (>= 30 tips) as means, with the gap a ratio of means so each family
    sits on the contour of its mean altitude."""
    k, D = X["k"][tips_row].astype(float), X["D"][tips_row]
    off = k > 0
    gap = np.where(off, D / np.maximum(k, 1), np.nan)
    lo, hi, step = SUMMARY_GAP
    gi = np.clip(np.floor((np.nan_to_num(gap) - lo) / step), 0,
                 round((hi - lo) / step) - 1).astype(int)
    kk = np.minimum(k, SUMMARY_K).astype(int)
    cells = {}
    for a, b in zip(kk[off], gi[off]):
        cells[(a, b)] = cells.get((a, b), 0) + 1
    order_rank = {}
    for i, rk in enumerate(ranks_tips):
        if rk and rk.get("o"):
            order_rank.setdefault(rk["o"], []).append(i)
    groups = {}
    for i, rk in enumerate(ranks_tips):
        if rk and rk.get("f"):
            groups.setdefault((rk.get("o"), rk["f"]), []).append(i)
    fams = [{"order": o, "family": f, "tips": len(ix), "k": float(k[ix].mean()), "D": float(D[ix].mean()),
             "gap": float(D[ix].mean() / k[ix].mean()), "order_x": float(np.median(order_rank[o]))}
            for (o, f), ix in groups.items() if len(ix) >= TAXON_MIN]
    from scipy.stats import spearmanr
    fk = np.array([f["k"] for f in fams]); fg = np.array([f["gap"] for f in fams])
    return {"tips": int(k.size), "k_median": float(np.median(k)), "k_mean": float(k.mean()),
            "spearman_k_gap": float(spearmanr(k[off], gap[off])[0]),
            "families_range": {"k": [float(fk.min()), float(fk.max())], "gap": [float(fg.min()), float(fg.max())],
                               "cv_k": float(fk.std() / fk.mean()), "cv_gap": float(fg.std() / fg.mean())},
            "gap_mean": float(D.mean() / k.mean()), "gap_median": float(np.nanmedian(gap)),
            "D_median": float(np.median(D)), "D_mean": float(D.mean()),
            "density": {"gap_step": step, "cells": [[a, round(lo + b * step, 2), c] for (a, b), c in sorted(cells.items())]},
            "families": sorted(fams, key=lambda d: d["D"])}


def panel_balance(tips_row, X, fam_tips, rng):
    gap, off, has, p_off = X["gap"][tips_row], X["off"][tips_row], X["has"][tips_row], X["p_off"][tips_row]
    edges = np.array(GAP_EDGES)
    bi = np.where(has, np.clip(np.digitize(gap, edges[1:-1]), 0, edges.size - 2), -1)
    rows = []
    for b in range(edges.size - 1):
        m = bi == b
        num, den = (off & m).sum(1).astype(float), m.sum(1).astype(float)
        keep = den > 0
        obs = nn.boot_ratio(num[keep], den[keep], [fam_tips[i] for i in np.flatnonzero(keep)], rng)
        rows.append({"lo": r(edges[b], 2), "hi": r(edges[b + 1], 2) if np.isfinite(edges[b + 1]) else None,
                     "gap": r(np.median(gap[m]), 3), "pairs": int(m.sum()), "observed": tri(obs, 4),
                     "expected": r(p_off[m].mean(), 4)})
    return {"bins": rows}


def panel_turnover(fx, rng):
    """D: how many of the allowed mutations at the sites a fixation leaves unchanged it closes and opens: the shares of
    fixations closing and opening k (0..8+), the geometric fit at the pooled mean, the means, and the allowed set."""
    a = nn.panel_a(fx, rng)
    size = np.array([f["size"] for f in fx])
    return {"fixations": a["fixations"], "hist": a["hist"], "geometric": a["fits"]["geometric"],
            "pooled_mean": a["fits"]["pooled_mean"], "closed": a["closed"], "opened": a["opened"],
            "no_change": a["no_change"], "allowed": {"mean": float(size.mean()), "median": float(np.median(size))}}


def panel_steps(fx_c, X, posN, conf_pos, L, tree, rng):
    """D: fixations at confident columns, by the state of their site in the parent."""
    eff = np.array([f["effect"] for f in fx_c]); two = np.array([f["two_ended"] for f in fx_c])
    fam = [f["family"] for f in fx_c]
    par = np.array([tree.parent[f["child"]] for f in fx_c])
    jj = np.array([conf_pos[f["col"]] for f in fx_c])
    gpar = X["g"][[posN[p] for p in par], jj]
    off = gpar > TINY
    to_best = np.array([np.nanargmax(L.G[p, f["col"]]) == nn.AA_IDX[f["to"]] for p, f in zip(par, fx_c)])
    f_off = np.array([X["k"][posN[p]] / X["has"][posN[p]].sum() for p in par])
    folded = np.clip(eff, EFFECT_EDGES[0] + 1e-9, EFFECT_EDGES[-1] - 1e-9)
    hist = {s: (np.histogram(folded[m], bins=EFFECT_EDGES)[0] / eff.size).tolist() for s, m in (("peak", ~off), ("off", off))}
    sub = lambda m: [fam[i] for i in np.flatnonzero(m)]
    share_off = nn.boot_mean(off.astype(float), fam, rng)
    out = {"fixations": int(eff.size), "edges": EFFECT_EDGES.tolist(), "hist": hist, "share_off": tri(share_off, 4),
           "sites_off_in_parents": r(f_off.mean(), 4),
           "rate_ratio": r((share_off[0] / f_off.mean()) / ((1 - share_off[0]) / (1 - f_off.mean())), 2)}
    for s, m in (("peak", ~off), ("off", off)):
        out[s] = {"fixations": int(m.sum()), "mean_effect": r(eff[m].mean(), 3),
                  "up": tri(nn.boot_mean((eff[m] > 0).astype(float), sub(m), rng), 4),
                  "up_two_ended": tri(nn.boot_mean((two[m] > 0).astype(float), sub(m), rng), 4)}
    out["off"]["to_best"] = tri(nn.boot_mean(to_best[off].astype(float), sub(off), rng), 4)
    return out


def panel_footprint(fx_m, L, tree, dist3, mapped, rng):
    """E: closings and openings per unchanged site, per fixation, by 3D distance from the fixed site; null from a random
    other mapped site. Fixations whose site is resolved in the structure."""
    mapped_cols = np.flatnonzero(mapped)
    n = {k: np.zeros((len(fx_m), 3)) for k in ("sites", "closed", "opened", "nsites", "nclosed", "nopened")}
    fam = [f["family"] for f in fx_m]
    for i, f in enumerate(fx_m):
        c = f["child"]; p = tree.parent[c]; j = f["col"]
        U, _, _, _, _, _, site = nn.fixation_stats(L.G[p], L.G[c], L.R[p], L.R[c], L.conf)
        assert np.array_equal(U, f["sites"])
        jr = int(rng.choice(mapped_cols[mapped_cols != j]))
        for key, cls in (("", distance_class(dist3[U, j])), ("n", distance_class(dist3[U, jr]))):
            for b in range(3):
                m = cls == b
                n[key + "sites"][i, b] = m.sum()
                n[key + "closed"][i, b] = site["closed"][m].sum()
                n[key + "opened"][i, b] = site["opened"][m].sum()
    classes = []
    for b in range(3):
        row = {"label": D3_LABELS[b], "sites_per_fixation": r(n["sites"][:, b].mean(), 2)}
        for key in ("closed", "opened"):
            row[key] = tri(nn.boot_ratio(n[key][:, b], n["sites"][:, b], fam, rng), 5)
            row["null_" + key] = tri(nn.boot_ratio(n["n" + key][:, b], n["nsites"][:, b], fam, rng), 5)
        classes.append(row)
    return {"fixations": len(fx_m), "classes": classes,
            "closed": tri(nn.boot_mean([f["closed"] for f in fx_m], fam, rng), 3),
            "opened": tri(nn.boot_mean([f["opened"] for f in fx_m], fam, rng), 3)}


def coupling_matrix(fx_c, conf_pos, C):
    """Mean site shift that fixations at j cause at i (sites with >= MIN_FIX fixations, pairs with >= MIN_PAIR),
    symmetrized, and its APC."""
    S, N = np.zeros((C, C)), np.zeros((C, C))
    nfix = np.zeros(C, int)
    for f in fx_c:
        j = conf_pos[f["col"]]
        ii = np.array([conf_pos[c] for c in f["sites"]])
        S[j, ii] += f["shift"]
        N[j, ii] += 1
        nfix[j] += 1
    M = np.where(N >= MIN_PAIR, S / np.maximum(N, 1), np.nan)
    M[nfix < MIN_FIX, :] = np.nan
    Ms = np.where(np.isnan(M), M.T, np.where(np.isnan(M.T), M, (M + M.T) / 2))
    np.fill_diagonal(Ms, np.nan)
    return Ms, apc(Ms), nfix


def precision(X, d3, sep):
    iu = np.triu_indices(X.shape[0], 1)
    x, d, s = X[iu], d3[iu], sep[iu]
    ok = np.isfinite(x) & np.isfinite(d) & (s >= LONG_RANGE)
    order = np.argsort(-x[ok])
    return {"pairs": int(ok.sum()), "base": r(np.mean(d[ok] < D3_CLASSES[0]), 4),
            "top": {str(k): r(np.mean(d[ok][order[:k]] < D3_CLASSES[0]), 3) for k in TOP}}, (iu, ok, order)


def panel_coupling(fx_c, conf, conf_pos, dist3, refnum):
    C = conf.size
    M, A, nfix = coupling_matrix(fx_c, conf_pos, C)
    d3 = dist3[np.ix_(conf, conf)]
    rn = np.array([np.nan if refnum[c] is None else refnum[c] for c in conf], float)
    sep = np.abs(rn[:, None] - rn[None, :])
    prec, (iu, ok, order) = precision(A, d3, sep)
    prec_raw, _ = precision(M, d3, sep)
    top = [{"i": int(iu[0][ok][k]), "j": int(iu[1][ok][k]), "coupling": r(A[iu][ok][k], 3),
            "distance": r(d3[iu][ok][k], 2), "contact": bool(d3[iu][ok][k] < D3_CLASSES[0])} for k in order[:25]]
    upper = [[int(i), int(j), r(A[i, j], 3)] for i, j in zip(*iu) if np.isfinite(A[i, j])]
    lower = [[int(i), int(j), r(d3[i, j], 1)] for i, j in zip(*iu) if np.isfinite(d3[i, j]) and d3[i, j] < CONTACT_DRAW]
    near = np.isfinite(M) & np.isfinite(d3)
    return {"sites": [{"col": int(c), "residue": refnum[c], "fixations": int(nfix[i])} for i, c in enumerate(conf)],
            "sites_with_fixations": int((nfix >= MIN_FIX).sum()), "pairs": int(np.isfinite(M[iu]).sum()),
            "pairs_total": int(iu[0].size), "upper": upper, "lower": lower, "top": top, "precision": prec,
            "precision_raw": prec_raw,
            "mean_shift": {"contact": r(np.nanmean(M[near & (d3 < 5)]), 3), "5-10": r(np.nanmean(M[near & (d3 >= 5) & (d3 < 10)]), 3),
                           "10+": r(np.nanmean(M[near & (d3 >= 10)]), 3)}}


def caveats(tree, L, X, nodes, posN, tips, ranks, conf):
    R = L.R
    sub = np.zeros(tree.N, int)
    for c in range(1, tree.N):
        a, b = R[c, conf], R[tree.parent[c], conf]
        sub[c] = int(((a != nn.GAP) & (b != nn.GAP) & (a != b)).sum())
    cum = np.zeros(tree.N, int)
    for c in range(1, tree.N):
        cum[c] = cum[tree.parent[c]] + sub[c]
    end = np.asarray(tree.end)
    leaf = tree.is_leaf
    csum = np.r_[0, np.cumsum(np.where(leaf, cum, 0))]
    cnt = np.r_[0, np.cumsum(leaf)]
    idx = np.arange(tree.N)
    height = (csum[end] - csum[idx]) / np.maximum(cnt[end] - cnt[idx], 1) - cum
    D = np.full(tree.N, np.nan)
    D[nodes] = X["D"]
    tip_rows = []
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, None)):
        m = np.zeros(tree.N, bool)
        m[tips] = True
        m &= (sub >= lo) & (True if hi is None else sub < hi)
        tip_rows.append({"lo": lo, "hi": hi, "tips": int(m.sum()), "altitude": r(np.nanmedian(D[m]), 2)})
    internal = L.eligible & ~leaf
    anc_rows = []
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, None)):
        m = internal & (height >= lo) & (True if hi is None else height < hi)
        anc_rows.append({"lo": lo, "hi": hi, "nodes": int(m.sum()), "altitude": r(np.nanmedian(D[m]), 2)})
    genera = {}
    for n in tips:
        rk = ranks[n]
        if rk and rk.get("g"):
            genera.setdefault((rk.get("o"), rk["g"]), []).append(n)
    g_rows = sorted(({"order": o, "genus": g, "tips": len(v), "altitude": r(np.nanmedian(D[v]), 2)}
                     for (o, g), v in genera.items() if len(v) >= GENUS_MIN), key=lambda d: d["altitude"])
    return {"tips_by_own_branch": tip_rows, "ancestors_by_height": anc_rows, "genera": len(g_rows),
            "genera_highest": g_rows[:5], "genera_lowest": g_rows[::-1][:5],
            "internal_altitude": r(np.nanmedian(D[internal]), 2)}


def run(args):
    with open(args.auspice) as fh:
        tree = nn.Tree(json.load(fh))
    L = nn.Landscapes(args.dump, tree)
    conf = np.flatnonzero(L.conf)
    conf_pos = {c: i for i, c in enumerate(conf)}
    ranks = load_ranks(args.taxonomy, [g if leaf else None for g, leaf in zip(tree.genome, tree.is_leaf)])
    fam_of_tip = {n: (ranks[n] or {}).get("f") or None for n in range(tree.N) if tree.is_leaf[n]}
    letters, Dm, chain = nn.structure_residues(args.structure)
    ref = [n for n in range(tree.N) if tree.is_leaf[n] and tree.genome[n] and args.structure_tip in tree.genome[n]]
    if not ref:
        raise ValueError(f"no tip with genome {args.structure_tip}")
    cols = nn.structure_columns(letters, tree.res[ref[0]])
    dist3 = np.full((tree.n_cols, tree.n_cols), np.nan)
    dist3[np.ix_(cols, cols)] = Dm
    mapped = np.zeros(tree.n_cols, dtype=bool)
    mapped[cols] = True
    mapped &= L.conf
    rres = tree.res[ref[0]]
    refnum = {int(c): (int((rres[:c + 1] != nn.GAP).sum()) if rres[c] != nn.GAP else None) for c in range(tree.n_cols)}
    gc = tip_gc(args.dump, tree)
    priors = {"gc": codon_prior(gc), "degeneracy": codon_prior(None), "uniform": np.full(20, 0.05)}
    print(f"landscapes: {int(L.eligible.sum())} eligible nodes, {conf.size} confident columns; tips' GC {gc:.3f}",
          file=sys.stderr, flush=True)

    nodes = np.flatnonzero(L.eligible)
    posN = {int(n): i for i, n in enumerate(nodes)}
    X = per_node(L, tree, nodes, conf, priors)
    tips = np.flatnonzero(L.eligible & tree.is_leaf)                     # preorder: tree order
    tips_row = np.array([posN[int(n)] for n in tips])
    fam_tips = [fam_of_tip.get(int(n)) or f"?{tree.name[n]}" for n in tips]
    rng = np.random.default_rng(nn.SEED)

    fx = nn.collect(tree, L, dist3, fam_of_tip)
    out = {"_meta": {"dump": str(args.dump), "auspice": str(args.auspice), "kappa": L.kappa, "seed": nn.SEED,
                     "n_boot": nn.N_BOOT, "confident_columns": int(conf.size), "tips_gc": r(gc, 4),
                     "structure": {"chain": chain, "resolved": len(letters), "mapped_columns": int(mapped.sum()),
                                   "reference_tip": tree.name[ref[0]]},
                     "summit": "the best residue at every confident site in the node's own landscape (additive)",
                     "expectation": "Sella-Hirsh, per site P(v) ~ pi(v) exp(gamma(v)); pi from a codon model at the tips' GC"}}
    out["contour"] = panel_contour(tips_row, X, [ranks[n] for n in tips])
    out["contour"]["expected"] = {"mean": r(np.median(X["ED"]["gc"][tips_row]), 2),
                                  "sd": r(np.sqrt(np.median(X["VD"]["gc"][tips_row])), 2),
                                  "off": r(np.median(X["Ek"]["gc"][tips_row]), 2)}
    out["anatomy"] = panel_anatomy(tips_row, X, conf, refnum)
    out["summary"] = panel_summary(tips_row, X, [ranks[n] for n in tips])
    out["summary"]["expected"] = {"k": out["contour"]["expected"]["off"], "D": out["contour"]["expected"]["mean"],
                                  "gap": r(out["contour"]["expected"]["mean"] / out["contour"]["expected"]["off"], 3)}
    out["balance"] = panel_balance(tips_row, X, fam_tips, rng)
    sets = {}
    for name, sel in (("all", fx), ("confident", [f for f in fx if f["confident"]])):
        fx_c = [f for f in sel if f["col"] in conf_pos]
        fx_m = [f for f in sel if mapped[f["col"]]]
        sets[name] = {"fixations": len(sel), "at_confident_columns": len(fx_c),
                      "steps": panel_steps(fx_c, X, posN, conf_pos, L, tree, rng),
                      "footprint": panel_footprint(fx_m, L, tree, dist3, mapped, rng),
                      "coupling": panel_coupling(fx_c, conf, conf_pos, dist3, refnum)}
    out["primary"] = "all"
    out["steps"], out["footprint"], out["coupling"] = (sets["all"][k] for k in ("steps", "footprint", "coupling"))
    out["steps"]["outside_confident_columns"] = sets["all"]["fixations"] - sets["all"]["at_confident_columns"]
    out["turnover"] = panel_turnover(fx, rng)                  # last, so the draws above are unchanged
    out["robustness"] = {
        "expected_altitude_by_prior": {p: r(np.median(X["ED"][p][tips_row]), 2) for p in priors},
        "expected_off_by_prior": {p: r(np.median(X["Ek"][p][tips_row]), 2) for p in priors},
        "confident": {"fixations": sets["confident"]["fixations"],
                      "share_off": sets["confident"]["steps"]["share_off"],
                      "up_from_off": sets["confident"]["steps"]["off"]["up"],
                      "footprint_contact": {k: sets["confident"]["footprint"]["classes"][0][k] for k in ("closed", "opened")},
                      "coupling_precision": sets["confident"]["coupling"]["precision"]}}
    out["caveats"] = caveats(tree, L, X, nodes, posN, tips, ranks, conf)

    a, s, e, c = out["anatomy"]["per_tip"], out["steps"], out["footprint"], out["coupling"]
    print(f"A/B {out['contour']['tips']} tips: altitude {a['altitude']} (expected {out['contour']['expected']['mean']} "
          f"± {out['contour']['expected']['sd']}); {a['at_peak']} at peak, {a['off']} off "
          f"(expected {out['contour']['expected']['off']}), {a['deficit_per_off_site']['mean']} each; available "
          f"{out['anatomy']['available']}", file=sys.stderr)
    print(f"C balance: " + ", ".join(f"{b['gap']}: {b['observed'][0]:.2f}/{b['expected']:.2f}" for b in out["balance"]["bins"]),
          file=sys.stderr)
    print(f"D {s['fixations']} fixations at confident columns ({s['outside_confident_columns']} outside): "
          f"{s['share_off'][0]:.2f} [{s['share_off'][1]:.2f},{s['share_off'][2]:.2f}] at off-peak sites "
          f"({s['sites_off_in_parents']:.3f} of sites; rate ratio {s['rate_ratio']}); up from off {s['off']['up'][0]:.2f} "
          f"(two-ended {s['off']['up_two_ended'][0]:.2f}), to best {s['off']['to_best'][0]:.2f}; up from peak "
          f"{s['peak']['up'][0]:.2f} (two-ended {s['peak']['up_two_ended'][0]:.2f})", file=sys.stderr)
    t = out["turnover"]
    print(f"D' turnover, {t['fixations']} fixations: closed {t['closed'][0]:.2f} [{t['closed'][1]:.2f},{t['closed'][2]:.2f}] "
          f"opened {t['opened'][0]:.2f} [{t['opened'][1]:.2f},{t['opened'][2]:.2f}] of {t['allowed']['mean']:.1f} allowed "
          f"(median {t['allowed']['median']:.0f}); none {t['no_change']:.2f}; geometric mean {t['pooled_mean']:.3f}", file=sys.stderr)
    print(f"E {e['fixations']} fixations: closed {e['closed'][0]:.2f} opened {e['opened'][0]:.2f} per fixation; per site " +
          "; ".join(f"{k['label']}: closed {k['closed'][0]:.4f} opened {k['opened'][0]:.4f} (null {k['null_closed'][0]:.4f}/"
                    f"{k['null_opened'][0]:.4f})" for k in e["classes"]), file=sys.stderr)
    print(f"F {c['sites_with_fixations']} sites, {c['pairs']}/{c['pairs_total']} pairs; precision {c['precision']} "
          f"(raw {c['precision_raw']['top']}); mean shift {c['mean_shift']}", file=sys.stderr)
    print(f"robustness {out['robustness']['expected_altitude_by_prior']}; confident: share off "
          f"{out['robustness']['confident']['share_off'][0]:.2f}, coupling top-25 "
          f"{out['robustness']['confident']['coupling_precision']['top']['25']}", file=sys.stderr)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(nn.clean(out), fh, separators=(",", ":"), ensure_ascii=False)
    print(f"WROTE {args.out}", file=sys.stderr)


# ---------------------------------------------------------------------------- self-test

def self_test():
    # a toy node: site 0 at its peak, site 1 off by 2, site 2 off by 1.5 (two better residues)
    G = np.full((3, 20), -5.0)
    G[:, 0] = 0.0                                          # the residue carried
    G[1, 3] = 2.0
    G[2, 4], G[2, 5] = 0.5, 1.5
    g = G.max(-1)
    assert np.allclose(g, [0, 2, 1.5]) and (g > TINY).sum() == 2 and np.isclose(g.sum(), 3.5)
    # two residues, the one carried best by c, uniform prior: E = c e^-c / (1 + e^-c)
    c = 1.7
    G2 = np.full(20, -50.0)                                # the other residues effectively impossible
    G2[0], G2[1] = 0.0, -c
    m, v, p_off, gap = stationary(G2[None], np.full(20, 0.05))
    p = np.exp(-c) / (1 + np.exp(-c))
    assert np.isclose(m[0], c * p) and np.isclose(p_off[0], p) and np.isclose(v[0], c * c * p * (1 - p)) and np.isclose(gap[0], c)
    # a prior favoring the costly residue raises its share: P ~ prior * exp(gamma)
    pri = np.full(20, 0.01); pri[1] = 0.5
    assert stationary(G2[None], pri / pri.sum())[2][0] > p
    # the codon priors sum to one; degeneracy gives Leu 6 of 61 sense codons
    assert np.isclose(codon_prior(0.7).sum(), 1) and np.isclose(codon_prior()[nn.AA_IDX["L"]], 6 / 61)
    # APC: a background with site-specific means and one planted pair, which ranks first after correction
    rng = np.random.default_rng(1)
    n = 12
    a = rng.uniform(0.5, 2.0, n)
    M = np.outer(a, a) * 0.1 + rng.normal(0, 0.002, (n, n))
    M = (M + M.T) / 2
    M[2, 9] = M[9, 2] = M[2, 9] + 0.3
    np.fill_diagonal(M, np.nan)
    A = apc(M)
    iu = np.triu_indices(n, 1)
    assert (iu[0][np.nanargmax(A[iu])], iu[1][np.nanargmax(A[iu])]) == (2, 9)
    # distance classes and the typical item
    assert distance_class([1.0, 5.0, 9.9, 10.0, np.nan]).tolist() == [0, 1, 1, 2, -1]
    assert typical(np.array([3, 5, 5, 5, 9]), np.array([1.0, 10.0, 7.0, 8.0, 20.0])) == 3
    print("hillside self-test: OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--dump", required=True)
    rp.add_argument("--auspice", required=True)
    rp.add_argument("--taxonomy", required=True)
    rp.add_argument("--structure", required=True, help="mmCIF with S9 (8FR8)")
    rp.add_argument("--structure-tip", required=True, help="accession of the tip whose protein contains it")
    rp.add_argument("--out", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
