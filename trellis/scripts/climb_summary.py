#!/usr/bin/env python3
"""Per-step summaries of the climb eval set: truth vs model, by arm (the climb figure's data).

Usage:
    climb_summary.py --eval climb.npz --scores <seed0.npz> <seed1.npz> ... --out climb-summary.json

Truth comes from the folded eval set under the v2 law: a candidate's fixation relative to a neutral change is
r = Ne·P_fix(Δg) with the haploid law (1 at Δg = 0), its **φ-equivalent γ** is the γ with φ(γ) = r
(φ(γ) = γ / (1 - e^{-γ}); equal to 2·Ne·Δg for weak selection, saturating near Ne for strong beneficial
steps, as fixation does), the true expected dN/dS is ω(x) = Σ_NS q r / Σ_NS q, and the oracle's nonsynonymous
information gain uses the exact P. The model's values come from climb_score.py (one file per seed).

Per arm and step t (the t-th substitution, pooled over ligands and families), for stat in mean / median:
- ``gamma``: the γ of the step's nonsynonymous substitutions (truth: φ-equivalent; model: κ·ℓ);
- ``omega``: ω(x) over the step's keyframes (truth; model);
- ``ig``: the information gain of the step's nonsynonymous substitutions within the nonsynonymous pool (oracle;
  model);
- ``spearman``: the rank correlation of the model's γ with the true Δg over each keyframe's nonsynonymous
  candidates (every one, as the lattice figures' fitness Spearman), then the mean or median over the step's
  keyframes. It ignores scale, so neither Ne nor a saturating γ moves it, and it measures when the model knows
  which mutations are better. The truth is 1 by definition and is recorded as null.
γ and information gain are expectations over each keyframe's exact next-substitution distribution P (the law the
lineages were simulated under) rather than over the one substitution each lineage took. A keyframe x weighs
w(x) = P(the next substitution is nonsynonymous | x), and contributes the P-weighted values of its nonsynonymous
candidates: the mean is Σ_x Σ_y P(y | x) v(y) / Σ_x w(x), and the median is the weighted median of the step's
(keyframe, nonsynonymous candidate) values, weighted by P. These are the quantities that the realized nonsynonymous
substitutions estimate, without the noise of the draw. The model's information gain is then the oracle's minus
the KL divergence of its nonsynonymous distribution from the exact one. Model rows give the mean and sd over
seeds of each seed's per-step statistic.

Each step also carries its counts (keyframes ``n``; contributing ligands and their families), the expected
2·Ne·Δg for reference, and two checks on the realized substitutions:
- the empirical synonymous-clock dN/dS: nonsynonymous fixations over their neutral expectation from the step's
  synonymous fixations, with the true q;
- ``ig_realized``: the mean information gain of the ``n_ns`` realized nonsynonymous substitutions (oracle; model,
  mean over seeds), which the expected lines should match within sampling noise.
Values are rounded to 6 significant figures; a missing cell is null.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

NONSYN, SYNONYMOUS = 0, -1
ARMS = ("clade", "trajectory", "ligand")
STATS = ("mean", "median")


def rel_fix(dg: np.ndarray, ne: np.ndarray) -> np.ndarray:
    """Ne·P_fix(Δg) under the v2 (haploid) law: fixation relative to a neutral change (1 at Δg = 0)."""
    s = np.asarray(dg, float)
    ne = np.asarray(ne, float)
    x = 2.0 * ne * s
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = ne * (-np.expm1(-2.0 * s)) / (-np.expm1(-x))
    r = np.where(x > 500, ne * (-np.expm1(-2.0 * s)), r)
    r = np.where(x < -500, 0.0, r)
    r = np.where(s == 0, 1.0, r)
    return np.where(np.isneginf(s), 0.0, r)


def log_phi(g: np.ndarray) -> np.ndarray:
    g = np.asarray(g, float)
    out = g / 2.0                                              # |γ| small: log φ ≈ γ/2
    pos, neg = g > 1e-8, g < -1e-8
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(pos, np.log(np.where(pos, g, 1.0)) - np.log(-np.expm1(-np.where(pos, g, 1.0))), out)
        gn = np.where(neg, g, -1.0)
        out = np.where(neg, np.log(-gn) + gn - np.log(-np.expm1(gn)), out)
    return out


def phi_inv(r: np.ndarray, iters: int = 80) -> np.ndarray:
    """The γ with φ(γ) = r (φ is increasing; r = 0 -> -inf)."""
    with np.errstate(divide="ignore"):
        lr = np.log(np.asarray(r, float))
    lo, hi = np.full(lr.shape, -800.0), np.full(lr.shape, 800.0)
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        up = log_phi(mid) < lr
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(np.isfinite(lr), (lo + hi) / 2.0, -np.inf)


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    """The weighted (lower) median: the smallest v whose cumulative weight reaches half the total."""
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def _r(v):
    """6 significant figures (stable diffs across machines); non-finite -> None."""
    v = float(v)
    return float(f"{v:.6g}") if np.isfinite(v) else None


def truth(ev: dict) -> dict:
    """Per keyframe: ω, the weight w = P(next substitution nonsynonymous) and the realized substitution; per
    candidate: P on the nonsynonymous pool (``p``, 0 elsewhere; ``on`` where > 0) and the oracle's φ-equivalent γ,
    information gain and 2·Ne·Δg there."""
    K = len(ev["tix"])
    seg_of = np.empty(K, np.int64)
    for s in range(len(ev["seg_arm"])):
        seg_of[int(ev["seg_start"][s]):int(ev["seg_stop"][s])] = s
    ne = ev["seg_ne"][seg_of].astype(float)[:, None]
    q = np.take_along_axis(ev["seg_q_true"][seg_of], ev["mut_idx"].astype(np.int64), axis=1)
    roles = ev["roles"]
    ns, syn = roles == NONSYN, roles == SYNONYMOUS
    r = rel_fix(ev["dg"], ne)
    rows = np.arange(K)
    tix = ev["tix"].astype(np.int64)
    p = np.where(ns, ev["p_true"], 0.0)
    w = p.sum(1)
    on = p > 0
    log_pool = np.log(ns.sum(1))
    g = np.zeros(p.shape)
    g[on] = phi_inv(r[on])
    ig = np.zeros(p.shape)
    with np.errstate(divide="ignore"):
        ig[on] = (np.log(p / np.maximum(w, 1e-300)[:, None]) + log_pool[:, None])[on]
    hit = ns[rows, tix]
    p_hit = p[rows, tix] / np.maximum(w, 1e-300)
    return {
        "arm": ev["seg_arm"][seg_of], "ligand": ev["seg_ligand"][seg_of], "family": ev["seg_family"][seg_of],
        "step": ev["step"].astype(int), "tix": tix, "hit": hit, "p": p, "w": w, "on": on,
        "g_true": g, "ig_ns_oracle": ig, "g_raw": np.where(on, 2.0 * ne * np.where(on, ev["dg"], 0.0), 0.0),
        "ig_hit": np.where(hit, np.log(np.maximum(p_hit, 1e-30)) + log_pool, np.nan),
        "omega_true": (q * r * ns).sum(1) / (q * ns).sum(1),
        "opp": (q * ns).sum(1) / np.maximum((q * syn).sum(1), 1e-300),   # neutral nonsyn:syn fixation ratio
        "is_syn": syn[rows, tix],
    }


def row_ranks(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per row, the 1-based ranks of ``x`` over the entries in ``mask``, ties averaged; NaN outside ``mask``."""
    v = np.where(mask, x, np.inf)                              # masked entries sort last and are dropped below
    o = np.argsort(v, axis=1, kind="stable")
    s = np.take_along_axis(v, o, 1)
    m = s.shape[1]
    idx = np.broadcast_to(np.arange(m), s.shape)
    first = np.ones(s.shape, bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    last = np.ones(s.shape, bool)
    last[:, :-1] = first[:, 1:]
    start = np.maximum.accumulate(np.where(first, idx, 0), axis=1)
    end = np.minimum.accumulate(np.where(last, idx, m - 1)[:, ::-1], axis=1)[:, ::-1]
    r = np.empty(s.shape)
    np.put_along_axis(r, o, (start + end) / 2.0 + 1.0, 1)
    return np.where(mask, r, np.nan)


def row_spearman(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per row, the Spearman correlation of ``a`` and ``b`` over the entries in ``mask`` (average ranks for ties);
    NaN for a row with fewer than 3 entries or no spread."""
    ra, rb = row_ranks(a, mask), row_ranks(b, mask)
    with warnings.catch_warnings():                            # an all-NaN row is NaN, as returned below
        warnings.simplefilter("ignore", RuntimeWarning)
        ra, rb = ra - np.nanmean(ra, 1, keepdims=True), rb - np.nanmean(rb, 1, keepdims=True)
    num = np.nansum(ra * rb, 1)
    den = np.sqrt(np.nansum(ra * ra, 1) * np.nansum(rb * rb, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = num / den
    return np.where((mask.sum(1) >= 3) & (den > 0), rho, np.nan)


def expected(p: np.ndarray, v: np.ndarray, on: np.ndarray, stat: str) -> float:
    """The statistic of the next nonsynonymous substitution over keyframes (rows of ``p``, ``v``), weighted by P."""
    if stat == "mean":
        return float((p * np.where(on, v, 0.0)).sum() / p.sum())
    return wmedian(v[on], p[on])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ev = dict(np.load(args.eval))
    t = truth(ev)
    seeds = [dict(np.load(p)) for p in args.scores]
    dg = ev["dg"].astype(float)
    ns = (ev["roles"] == NONSYN) & np.isfinite(dg)
    rho = [row_spearman(dg, s["g_cand"].astype(float), ns & np.isfinite(s["g_cand"])) for s in seeds]
    panels = {"gamma": ("g_true", "g_cand", True), "omega": ("omega_true", "omega_model", False),
              "ig": ("ig_ns_oracle", "ig_cand", True)}
    out = {"meta": json.loads(str(ev["meta"])), "n_seeds": len(seeds), "arms": {}}
    family_of = dict(zip(ev["seg_ligand"].tolist(), ev["seg_family"].tolist()))
    for arm in ARMS:
        m_arm = t["arm"] == arm
        if not m_arm.any():
            continue
        rows = []
        for step in sorted(set(t["step"][m_arm])):
            k = np.flatnonzero(m_arm & (t["step"] == step))
            h = k[t["hit"][k]]                                 # the realized nonsynonymous substitutions
            p, on = t["p"][k], t["on"][k]
            ligs = set(t["ligand"][k])
            syn = t["is_syn"][k]
            row = {"step": int(step), "n": len(k), "n_ns": len(h), "n_ligands": len(ligs),
                   "n_simple": sum(family_of[lg] == "simple" for lg in ligs),
                   "g_raw_mean": _r(expected(p, t["g_raw"][k], on, "mean")),
                   "dnds_empirical": _r(len(h) / t["opp"][k][syn].sum()) if syn.any() else None,
                   "ig_realized": ({"truth": _r(np.mean(t["ig_hit"][h])),
                                    "model": _r(np.mean([np.mean(s["ig_cand"][h, t["tix"][h]]) for s in seeds]))}
                                   if len(h) else None)}
            for panel, (tk, mk, ns_only) in panels.items():
                for stat in STATS:
                    if ns_only:
                        tv = expected(p, t[tk][k], on, stat)
                        per_seed = [expected(p, s[mk][k], on, stat) for s in seeds]
                    else:
                        f = np.mean if stat == "mean" else np.median
                        tv = f(t[tk][k])
                        per_seed = [float(f(s[mk][k])) for s in seeds]
                    row[f"{panel}_{stat}"] = {"truth": _r(tv), "model": _r(np.mean(per_seed)),
                                              "model_sd": _r(np.std(per_seed))}
            for stat in STATS:
                f = np.nanmean if stat == "mean" else np.nanmedian
                per_seed = [float(f(r[k])) for r in rho]
                row[f"spearman_{stat}"] = {"truth": None, "model": _r(np.mean(per_seed)),
                                           "model_sd": _r(np.std(per_seed))}
            rows.append(row)
        out["arms"][arm] = rows
    Path(args.out).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(f"wrote {args.out}: " + ", ".join(f"{a} {len(r)} steps" for a, r in out["arms"].items()))


if __name__ == "__main__":
    main()
