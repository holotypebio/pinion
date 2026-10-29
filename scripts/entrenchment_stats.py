"""Aggregation shared by the entrenchment analyses (rubisco/scripts/entrenchment.py, trellis/scripts/entrenchment.py).

Every focal substitution counts once per divergence bin: its nodes (or frames) in a bin are averaged first, then a
bin's value is the mean or the median over substitutions. Intervals resample clusters (rubisco: families; trellis:
ligands) with replacement, 95% percentile.
"""
from __future__ import annotations

import math

import numpy as np


def _f(x, nd=6):
    """Round for compact JSON; pass through None/non-finite as None."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def bin_labels(edges):
    out = []
    for lo, hi in zip(edges, tuple(edges[1:]) + (None,)):
        out.append(f"{lo}+" if hi is None else (str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}"))
    return out


def logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis))


def _boot_medians(v, gi, G, draws, chunk=100):
    """The lower weighted median of each bootstrap draw: values weighted by their cluster's draw count."""
    order = np.argsort(v, kind="stable")
    vs, gs = v[order], gi[order]
    B = draws.shape[0]
    out = np.empty(B)
    for a in range(0, B, chunk):
        d = draws[a:a + chunk]
        b = d.shape[0]
        cnt = np.bincount((np.arange(b)[:, None] * G + d).ravel(), minlength=b * G).reshape(b, G).astype(float)
        cw = np.cumsum(cnt[:, gs], axis=1)
        half = 0.5 * cw[:, -1]
        j = (cw < half[:, None]).sum(1)
        out[a:a + b] = vs[np.minimum(j, vs.size - 1)]
    return out


def cluster_boot(values, groups, B, seed, stat="mean"):
    """``stat`` (mean or median) of per-substitution values with a percentile 95% CI from resampling clusters with
    replacement (B = 0: no interval). The mean is the estimator of context_gain.bootstrap_delta, vectorised over
    cluster sums; the median takes each draw's weighted (lower) median."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups, dtype=object)
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    if not v.size:
        return {"stat": stat, "mean": None, "median": None, "lo": None, "hi": None, "n": 0, "n_groups": 0}
    uniq, gi = np.unique(g.astype(str), return_inverse=True)
    G = uniq.size
    lo = hi = None
    if B:
        draws = np.random.default_rng(seed).integers(0, G, (B, G))
        if stat == "mean":
            S = np.bincount(gi, weights=v, minlength=G)
            C = np.bincount(gi, minlength=G).astype(float)
            cnt = np.bincount((np.arange(B)[:, None] * G + draws).ravel(), minlength=B * G).reshape(B, G).astype(float)
            boots = (cnt @ S) / (cnt @ C)
        elif stat == "median":
            boots = _boot_medians(v, gi, G, draws)
        else:
            raise ValueError(stat)
        lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"stat": stat, "mean": _f(v.mean(), 4), "median": _f(np.median(v), 4), "lo": _f(lo, 4),
            "hi": _f(hi, 4), "n": int(v.size), "n_groups": int(G)}


class Binned:
    """Per-substitution bin means over one or more quantities (NaN-aware per quantity), pooled across
    substitutions with each substitution weighted 1 per bin and summarized by ``stat`` (mean or median)."""

    def __init__(self, edges, names, stat="mean"):
        self.edges, self.names, self.stat = np.asarray(edges), tuple(names), stat
        self.rows = []                                         # (bin, k_mean, values (m,), arm, group)

    def add(self, k, V, arm, group):
        k = np.asarray(k)
        V = np.asarray(V, dtype=float).reshape(len(k), len(self.names))
        bi = np.searchsorted(self.edges, k, side="right") - 1
        for j in np.unique(bi[bi >= 0]):
            s = bi == j
            with np.errstate(invalid="ignore"):
                vals = np.array([np.nanmean(V[s, q]) if np.isfinite(V[s, q]).any() else np.nan
                                 for q in range(V.shape[1])])
            self.rows.append((int(j), float(np.mean(k[s])), vals, arm, group))

    def summary(self, B, seed, arms, boot=None):
        """{arm: {k_mean: [...], name: [cluster_boot per bin]}}; arm "all" pools every arm. ``boot`` names the
        quantities that get intervals (default: all)."""
        out = {}
        for arm in arms:
            rows = [r for r in self.rows if arm == "all" or r[3] == arm]
            per = {name: [] for name in self.names}
            kmean = []
            for j in range(len(self.edges)):
                rj = [r for r in rows if r[0] == j]
                kmean.append(_f(np.mean([r[1] for r in rj]), 3) if rj else None)
                for q, name in enumerate(self.names):
                    b = B if boot is None or name in boot else 0
                    per[name].append(cluster_boot([r[2][q] for r in rj], [r[4] for r in rj], b,
                                                  seed + 7 * j + q, self.stat))
            out[arm] = {"k_mean": kmean, **per}
        return out
