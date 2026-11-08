#!/usr/bin/env python3
"""The S9 neutral network on the actino tree (spec §1–6; laptop, from the GPU dumps).

Spec: ``notes/2026-11-08-s9-neutral-network-spec.md``. At node n carrying residue r at alignment column i,
``gamma_n(i, v) = kappa * (logp_n(v | i) - logp_n(r | i))`` for every alternative v (reachable by one nucleotide
change or not), and a mutation is *allowed* when gamma > -1, the drift barrier. Columns are the confident ones,
occupied in at least 99% of scored nodes.

  tree   §1a  Single-residue branches: forward gamma_p(j, v) against reverse gamma_c(j, r), split into the
              fitness-difference half (fwd - rev)/2 and the both-ways bias (fwd + rev)/2, which a landscape has at 0.
         §2   Ridge height H(n): the two-ended branch estimate 1/2 sum_j [gamma_p(j, c_j) - gamma_c(j, p_j)] summed
              from the root (exact when a branch's changes interact at most pairwise; cancels the both-ways bias),
              against the parent-only sum sum_j gamma_p(j, c_j) that the branch-fitness seam accumulates.
         §3   Turnover: for a sampled tip d and every ancestor a on its root path, the share of a's allowed
              mutations at their shared sites still allowed in d, against their residue differences. Without
              epistasis the share is exactly 1. Medians across tips, 95% intervals from a GTDB-family bootstrap.
         §4   Landscape space and sequence space: classical MDS of the shared-site landscape distance (RMS gamma
              difference over the 19 alternatives at sites where two nodes carry the same residue) and of the
              residue-difference distance, over a clade-balanced node sample plus the cases and their LCA closure;
              the sequence layout is Procrustes-aligned to the landscape layout.
         §6   Lineage matrices: per case, the mutations whose allowed status turns over along the root-to-tip path.
  slice  §1b and §5 for one case: one fitness per genotype fitted to both directions of every slice edge (the share
         of the antisymmetric halves it explains), additive / pairwise / higher-order shares of that fitness, and
         the McCandlish (2011) layout of the weak-mutation walk on the slice (uniform mutation, Kimura fixation),
         for the fitted fitness and for its additive part.
  self-test  planted landscapes: additive, pairwise, three-way, a both-ways bias, two peaks.

    neutral_network.py tree --dump data/bundle/logp.actino.npz --auspice data/auspice/actino.auspice.json \
        --taxonomy data/gtdb/bac120_taxonomy_r226.tsv.gz --cases data/neutral-network/cases.json \
        --out data/neutral-network/tree.json
    neutral_network.py slice --case mycobacteriales --cases data/neutral-network/cases.json \
        --slice-dump data/neutral-network/logp.slice.mycobacteriales.npz --dump data/bundle/logp.actino.npz \
        --tree-json data/neutral-network/tree.json --out data/neutral-network/slice.mycobacteriales.json
    neutral_network.py self-test
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.csgraph  # noqa: F401  (sp.csgraph)
import scipy.sparse.linalg as spla
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from nn_cases import AA, AA_IDX, GAP, MAIN_ORDERS, Tree, clade_orders, load_orders  # noqa: E402

ALLOWED = -1.0                                  # the drift barrier: allowed means gamma > -1
CONF_OCC = 0.99                                 # confident columns: occupied in >= 99% of scored nodes
BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 10 ** 9))
BIN_LABELS = ["1", "2", "3–4", "5–8", "9–16", "17–32", "33+"]
DIST_BINS = BINS[:-1] + ((33, 64), (65, 10 ** 9))
DIST_LABELS = BIN_LABELS[:-1] + ["33–64", "65+"]
TURNOVER_PER_GROUP = 200                        # sampled tips per main order (and "other")
EMBED_PER_GROUP = 400                           # sampled nodes per main order (and "other")
N_BOOT = 1000
SEED = 0
LINEAGE_ROWS = 120
CONF_TIP, CONF_SUPPORT = 0.8, 0.8               # confident single-residue branch (as Rubisco effect shifts)
MIN_COVERAGE = 0.95                             # sampled nodes carry residues at >= 95% of confident columns


# ---------------------------------------------------------------------------- landscapes

class Landscapes:
    """Every node's gamma in alignment space, rows in the Tree's preorder: ``G[n, c, v]`` is gamma_n(c, v) relative to
    the residue node n carries at column c (0 for that residue), NaN where n has no residue at c or is unscored."""

    def __init__(self, dump_path, tree):
        z = np.load(dump_path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.kappa = float(self.meta["kappa"])
        aa_logp, aa_off, aa_ref = z["aa_logp"], z["aa_off"], z["aa_ref"]
        node_id, node_aa, node_col, node_off = z["node_id"], z["node_aa"], z["node_col"], z["node_off"]
        index = {nid: i for i, nid in enumerate(tree.node_id)}
        logp = np.full((tree.N, tree.n_cols, 20), np.nan, dtype=np.float32)
        self.scored = np.zeros(tree.N, dtype=bool)
        ref_code = np.array([AA_IDX[a] for a in aa_ref.tolist()], dtype=np.uint8)
        for d in range(len(node_id)):
            n = index[str(node_id[d])]
            u = int(node_aa[d])
            cols = node_col[node_off[d]:node_off[d + 1]].astype(np.int64)
            if not np.array_equal(tree.res[n, cols], ref_code[aa_off[u]:aa_off[u + 1]]):
                raise ValueError(f"dump residues disagree with the tree walk at node {node_id[d]}")
            logp[n, cols] = aa_logp[aa_off[u]:aa_off[u + 1]]
            self.scored[n] = True
        R = tree.res.astype(np.int64)
        cur = np.take_along_axis(logp, np.minimum(R, 19)[..., None], axis=2)
        self.G = self.kappa * (logp - cur)
        self.G[tree.res == GAP] = np.nan
        self.R = R
        occ = (tree.res[self.scored] != GAP).mean(0)
        self.conf = occ >= CONF_OCC
        # truncated sequences (and the short reconstructed root) can share few or no sites with others
        self.coverage = (tree.res[:, self.conf] != GAP).mean(1)
        self.eligible = self.scored & (self.coverage >= MIN_COVERAGE)


def scored_parent(tree, scored):
    """Nearest scored ancestor of each node (-1 for the root): a branch through an unscored node is merged."""
    ep = np.full(tree.N, -1)
    for n in range(1, tree.N):
        p = tree.parent[n]
        while p >= 0 and not scored[p]:
            p = tree.parent[p]
        ep[n] = p
    return ep


class TipRows:
    """Tips in preorder; a node's tips are the contiguous rows [lo(n), hi(n))."""

    def __init__(self, tree):
        self.idx = np.flatnonzero(tree.is_leaf)
        self.end = tree.end

    def rows(self, n):
        return int(np.searchsorted(self.idx, n)), int(np.searchsorted(self.idx, self.end[n]))


# ---------------------------------------------------------------------------- estimators (pure, self-tested)

def branch_delta(Gp, Gc, Rp, Rc):
    """Two-ended and parent-only fitness change over one branch, from the endpoint landscapes (C, 20) and residues.
    Columns with a residue at both ends that differ are the branch's changes; a gap change is an indel, dropped."""
    both = (Rp != GAP) & (Rc != GAP)
    S = np.flatnonzero(both & (Rp != Rc))
    fwd = Gp[S, Rc[S]]                      # gamma_p(j, c_j): each change in the parent's background
    rev = Gc[S, Rp[S]]                      # gamma_c(j, p_j): undoing it in the child's background
    indel = bool(((Rp == GAP) != (Rc == GAP)).any())
    return 0.5 * float(fwd.sum() - rev.sum()), float(fwd.sum()), int(S.size), indel


def retained(Ga, Gd, Ra, Rd, conf):
    """Residue differences x (confident columns) and the share of a's allowed mutations at shared sites still allowed
    in d; also the alternatives' gammas at shared sites (for the threshold-free rank correlation)."""
    both = conf & (Ra != GAP) & (Rd != GAP)
    x = int((both & (Ra != Rd)).sum())
    shared = np.flatnonzero(both & (Ra == Rd))
    ga, gd = Ga[shared], Gd[shared]
    alt = np.ones(ga.shape, dtype=bool)
    alt[np.arange(shared.size), Ra[shared]] = False
    allowed = (ga > ALLOWED) & alt
    share = float((gd[allowed] > ALLOWED).mean()) if allowed.any() else math.nan
    return x, share, int(allowed.sum()), ga[alt], gd[alt]


def rank_corr(a, b):
    if a.size < 3:
        return math.nan
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fit_potential(g, h, d, n, anchor=0):
    """Least-squares fitness F (F[anchor] = 0) for the edge flows d on edges g -> h: min sum (F_h - F_g - d)^2.
    Returns F and the share of sum d^2 it explains (1 for a pure gradient flow)."""
    e = len(d)
    B = sp.csr_matrix((np.r_[-np.ones(e), np.ones(e)], (np.r_[np.arange(e), np.arange(e)], np.r_[g, h])),
                      shape=(e, n))
    keep = np.r_[0:anchor, anchor + 1:n]
    Bk = B[:, keep]
    F = np.zeros(n)
    # conjugate gradient on the (anchored) graph Laplacian: slice graphs are near-hypercubes, where a direct sparse
    # factorization fills in badly, while the Laplacian is well conditioned
    sol, info = spla.cg((Bk.T @ Bk).tocsr(), Bk.T @ d, rtol=1e-12, maxiter=20000)
    if info != 0:
        raise RuntimeError(f"fit_potential: conjugate gradient did not converge ({info})")
    F[keep] = sol
    res = B @ F - d
    return F, 1.0 - float(res @ res) / float(d @ d)


def variance_components(digits, radices, F):
    """Shares of F's variance over a complete combinatorial slice that are additive (site effects), pairwise and
    higher order, by nested least squares (orthogonal on the complete product space, uniform weights)."""
    n, k = digits.shape
    one = [np.stack([(digits[:, s] == a) for a in range(1, radices[s])], 1).astype(float) for s in range(k)]
    X1 = np.hstack([np.ones((n, 1))] + one)
    pairs = [(one[s][:, :, None] * one[t][:, None, :]).reshape(n, -1) for s in range(k) for t in range(s + 1, k)]
    X2 = np.hstack([X1] + pairs)
    tss = float(((F - F.mean()) ** 2).sum())
    fits = []
    for X in (X1, X2):
        beta, *_ = np.linalg.lstsq(X, F, rcond=None)
        fits.append(X @ beta)
    r1 = 1 - float(((F - fits[0]) ** 2).sum()) / tss
    r2 = 1 - float(((F - fits[1]) ** 2).sum()) / tss
    return {"additive": r1, "pairwise": r2 - r1, "higher": 1 - r2}, fits[0]


def phi(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-8
    out[nz] = x[nz] / -np.expm1(-x[nz])
    return out


def mccandlish(g, h, F, n, k=2):
    """McCandlish (2011) coordinates of the weak-mutation walk on a graph: uniform mutation along each edge, Kimura
    fixation phi(F_h - F_g). The walk is reversible with stationary pi ∝ exp(F) (phi(x)/phi(-x) = e^x), so the
    symmetrized rate matrix diag(sqrt pi) Q diag(1/sqrt pi) has off-diagonals (Δ/2)/sinh(Δ/2). The k slowest right
    eigenvectors r_j, each scaled by 1/sqrt(-λ_j), are the coordinates (squared distances ~ expected travel time).
    Returns coords (n, k), the k eigenvalues and their relaxation times -1/λ."""
    dF = F[h] - F[g]
    half = dF / 2.0
    s_off = np.ones_like(half)
    nz = np.abs(half) > 1e-8
    s_off[nz] = half[nz] / np.sinh(half[nz])
    q_gh, q_hg = phi(dF), phi(-dF)                       # rates g -> h and h -> g
    out_rate = np.bincount(g, weights=q_gh, minlength=n) + np.bincount(h, weights=q_hg, minlength=n)
    S = sp.coo_matrix((np.r_[s_off, s_off, -out_rate], (np.r_[g, h, np.arange(n)], np.r_[h, g, np.arange(n)])),
                      shape=(n, n)).tocsr()
    # Lanczos for the algebraically largest eigenvalues (0, then the slowest decays); no shift-invert, whose sparse
    # factorization fills in badly on near-hypercube graphs
    vals, vecs = spla.eigsh(S, k=k + 1, which="LA", ncv=max(40, 4 * (k + 1)), tol=1e-10, maxiter=100000)
    order = np.argsort(-vals)                            # 0 (stationary) first, then the slowest
    vals, vecs = vals[order], vecs[:, order]
    logpi = F - F.max()
    sq = np.exp(0.5 * (logpi - np.log(np.exp(logpi).sum())))
    coords = np.zeros((n, k))
    for j in range(k):
        lam = vals[j + 1]
        r = vecs[:, j + 1] / sq
        r = _refine_low_pi(r, sq, g, h, q_gh, q_hg, out_rate, lam)
        coords[:, j] = r / math.sqrt(-lam)
        far = int(np.argmax(np.abs(coords[:, j])))
        if coords[far, j] < 0:                           # deterministic sign
            coords[:, j] *= -1
    return coords, vals[1:k + 1], -1.0 / vals[1:k + 1]


def _refine_low_pi(r, sq, g, h, q_gh, q_hg, out_rate, lam, floor=1e-7, sweeps=200):
    """Where sqrt(pi) is tiny, u / sqrt(pi) loses precision; recompute those entries from the eigen-equation
    r_g = sum_h Q_gh r_h / (lambda + q_g), Jacobi sweeps with the well-determined entries held fixed."""
    low = sq < floor * sq.max()
    if not low.any():
        return r
    r = r.copy()
    r[low] = 0.0
    n = len(r)
    Q = sp.csr_matrix((np.r_[q_gh, q_hg], (np.r_[g, h], np.r_[h, g])), shape=(n, n))
    denom = lam + out_rate
    for _ in range(sweeps):
        new = (Q @ r) / denom
        delta = np.abs(new[low] - r[low]).max()
        r[low] = new[low]
        if delta < 1e-10 * (np.abs(r).max() + 1e-300):
            break
    return r


# ---------------------------------------------------------------------------- tree analyses

def group_of(order):
    return order if order in MAIN_ORDERS else ("other" if order else None)


def gamma_check(tree, L, ep):
    """§1a on single-residue branches (one residue change at a confident column, no gap change)."""
    G, R, conf = L.G, L.R, L.conf
    tr = TipRows(tree)
    RT = R[tr.idx]
    rows = []
    for c in range(1, tree.N):
        p = ep[c]
        if p < 0 or not L.scored[c]:
            continue
        if ((R[p] == GAP) != (R[c] == GAP)).any():
            continue
        changed = np.flatnonzero(R[p] != R[c])
        if changed.size != 1 or not conf[changed[0]]:
            continue
        j = int(changed[0])
        r, v = int(R[p, j]), int(R[c, j])
        fwd, rev = float(G[p, j, v]), float(G[c, j, r])
        lo_c, hi_c = tr.rows(c)
        lo_p, hi_p = tr.rows(p)
        desc = RT[lo_c:hi_c, j]
        desc = desc[desc != GAP]
        sis = np.r_[RT[lo_p:lo_c, j], RT[hi_c:hi_p, j]]
        sis = sis[sis != GAP]
        f_desc = float((desc == v).mean()) if desc.size else math.nan
        f_sis = float((sis == r).mean()) if sis.size else math.nan
        sup = tree.support[c]
        confident = bool(f_desc >= CONF_TIP and f_sis >= CONF_TIP and (np.isnan(sup) or sup >= CONF_SUPPORT))
        rows.append((fwd, rev, confident, tree.split[c] == "test"))
    arr = np.array([(f, r) for f, r, *_ in rows])
    conf_mask = np.array([x[2] for x in rows])
    test_mask = np.array([x[3] for x in rows])

    def summ(mask):
        f, r = arr[mask, 0], arr[mask, 1]
        return {"n": int(mask.sum()), "both_positive": float(((f > 0) & (r > 0)).mean()),
                "both_negative": float(((f < 0) & (r < 0)).mean()),
                "median_forward": float(np.median(f)), "median_reverse": float(np.median(r)),
                "median_bias": float(np.median((f + r) / 2)), "median_abs_delta": float(np.median(np.abs(f - r) / 2)),
                "corr_forward_minus_reverse": float(np.corrcoef(f, -r)[0, 1]),
                "spearman_forward_minus_reverse": float(spearmanr(f, -r)[0])}
    allm = np.ones(len(rows), dtype=bool)
    return {"all": summ(allm), "confident": summ(conf_mask), "held_out": summ(test_mask)}


def ridge_height(tree, L, ep):
    """§2: per-branch two-ended and parent-only changes, summed from the root (H and H_parent)."""
    N = tree.N
    two = np.zeros(N)
    par = np.zeros(N)
    nch = np.zeros(N, dtype=int)
    indel = np.zeros(N, dtype=bool)
    for c in range(1, N):
        p = ep[c]
        if p < 0 or not L.scored[c]:
            continue
        two[c], par[c], nch[c], indel[c] = branch_delta(L.G[p], L.G[c], L.R[p], L.R[c])
    H, Hp, depth = np.zeros(N), np.zeros(N), np.zeros(N, dtype=int)
    for n in range(1, N):                                  # preorder: the parent is already done
        p = tree.parent[n]
        H[n], Hp[n], depth[n] = H[p] + two[n], Hp[p] + par[n], depth[p] + nch[n]
    tips = np.flatnonzero(tree.is_leaf & L.scored)
    classes = {"1": nch == 1, "2–5": (nch >= 2) & (nch <= 5), "6+": nch >= 6}
    by_class = {}
    for k, m in classes.items():
        m = m & L.scored
        by_class[k] = {"branches": int(m.sum()), "mean_two_ended": float(two[m].mean()),
                       "median_two_ended": float(np.median(two[m])), "mean_parent_only": float(par[m].mean()),
                       "median_parent_only": float(np.median(par[m]))}
    ntips = np.array([int(tree.is_leaf[n:tree.end[n]].sum()) for n in range(N)])
    contrib = two * ntips
    top = np.argsort(-np.abs(contrib))[:12]
    q = lambda x: [float(v) for v in np.percentile(x, [5, 50, 95])]  # noqa: E731
    test = np.array([tree.split[t] == "test" for t in tips])
    summary = {
        "tips": int(tips.size),
        "H_tip_p5_50_95": q(H[tips]), "H_parent_only_tip_p5_50_95": q(Hp[tips]),
        "spearman_H_depth": float(spearmanr(H[tips], depth[tips])[0]),
        "spearman_H_parent_only_depth": float(spearmanr(Hp[tips], depth[tips])[0]),
        "depth_tip_p5_50_95": q(depth[tips]),
        "H_held_out_tip_p5_50_95": q(H[tips[test]]) if test.any() else None,
        "branches_with_indel": int(indel.sum()),
        "by_class": by_class,
        "mean_two_ended_per_branch": float(two[1:][L.scored[1:]].mean()),
        "tip_weighted_mean_two_ended_per_branch": float(contrib[1:].sum() / ntips[1:].sum()),
        "top_contributing_branches": [{"node": tree.name[n], "tips": int(ntips[n]), "changes": int(nch[n]),
                                       "two_ended": float(two[n]), "parent_only": float(par[n]),
                                       "H": float(H[n])} for n in top],
    }
    return {"H": H, "Hp": Hp, "two": two, "par": par, "nch": nch, "depth": depth}, summary


def sample_tips(tree, L, tip_group, rng, per_group, split=None):
    out = []
    for grp in MAIN_ORDERS + ["other"]:
        cand = [t for t in range(tree.N) if tree.is_leaf[t] and L.eligible[t] and tip_group[t] == grp
                and (split is None or tree.split[t] == split)]
        if len(cand) > per_group:
            cand = sorted(rng.choice(cand, size=per_group, replace=False).tolist())
        out += cand
    return out


def turnover(tree, L, tips, tip_family, rng):
    """§3 over sampled tips: per tip, the median share in each bin over its ancestors; medians across tips with a
    family bootstrap; the same for the rank correlation of gammas at shared sites; the half-life."""
    per_tip = {b: [] for b in range(len(BINS))}
    per_tip_rc = {b: [] for b in range(len(BINS))}
    xs = {b: [] for b in range(len(BINS))}
    for d in tips:
        vals = collections.defaultdict(list)
        rcs = collections.defaultdict(list)
        for a in tree.path(d)[:-1]:
            if not L.eligible[a]:
                continue
            x, share, _n, ga, gd = retained(L.G[a], L.G[d], L.R[a], L.R[d], L.conf)
            b = bin_of(x)
            if b is None or math.isnan(share):
                continue
            vals[b].append(share)
            rcs[b].append(rank_corr(ga, gd))
            xs[b].append(x)
        for b in vals:
            per_tip[b].append((tip_family[d] or f"?{tree.name[d]}", float(np.median(vals[b]))))
            per_tip_rc[b].append((tip_family[d] or f"?{tree.name[d]}", float(np.median(rcs[b]))))
    curve = boot_curve(per_tip, rng)
    curve_rc = boot_curve(per_tip_rc, rng)
    for b, row in enumerate(curve):
        row["x"] = float(np.median(xs[b])) if xs[b] else None
    return {"bins": BIN_LABELS, "share": curve, "rank_corr": curve_rc, "half_life": half_life(curve),
            "n_tips": len(tips)}


def bin_of(x, bins=BINS):
    for b, (lo, hi) in enumerate(bins):
        if lo <= x <= hi:
            return b
    return None


def boot_curve(per_bin, rng):
    out = []
    for b in range(len(BINS)):
        rows = per_bin[b]
        if not rows:
            out.append({"median": None, "lo": None, "hi": None, "tips": 0, "families": 0})
            continue
        fam = collections.defaultdict(list)
        for f, v in rows:
            fam[f].append(v)
        groups = [np.array(v) for v in fam.values()]
        med = float(np.median([v for _, v in rows]))
        boots = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(groups), size=len(groups))
            boots.append(np.median(np.concatenate([groups[i] for i in pick])))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"median": med, "lo": float(lo), "hi": float(hi), "tips": len(rows), "families": len(groups)})
    return out


def half_life(curve):
    pts = [(row["x"], row["median"]) for row in curve if row["median"] is not None and row.get("x")]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= 0.5 > y1:
            t = (y0 - 0.5) / (y0 - y1)
            return float(math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0))))
    return None


def lineage_curve(tree, L, d):
    """The case lineage's own turnover points: (x, share) for every scored ancestor of tip d."""
    pts = []
    for a in tree.path(d)[:-1]:
        if L.eligible[a]:
            x, share, *_ = retained(L.G[a], L.G[d], L.R[a], L.R[d], L.conf)
            if x > 0 and not math.isnan(share):
                pts.append([x, round(share, 4)])
    return pts


def lca(tree, depth, u, w):
    while u != w:
        if depth[u] >= depth[w]:
            u = tree.parent[u]
        else:
            w = tree.parent[w]
    return u


def embedding_nodes(tree, L, node_group, cases, rng):
    """The sampled nodes (per group), the case clades and lineages, and their LCA closure."""
    sampled = []
    for grp in MAIN_ORDERS + ["other"]:
        cand = [n for n in range(tree.N) if L.eligible[n] and node_group[n] == grp]
        if len(cand) > EMBED_PER_GROUP:
            cand = sorted(rng.choice(cand, size=EMBED_PER_GROUP, replace=False).tolist())
        sampled += cand
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    extra = set()
    for case in cases:
        k = index[case["clade_id"]]
        extra |= {n for n in range(k, tree.end[k]) if L.eligible[n]}
        extra |= {index[nid] for nid in case["lineage"]["node_ids"] if L.eligible[index[nid]]}
    base = sorted(set(sampled) | extra)
    ndepth = np.zeros(tree.N, dtype=int)
    for n in range(1, tree.N):
        ndepth[n] = ndepth[tree.parent[n]] + 1
    closure = set(base)
    for u, w in zip(base, base[1:]):
        a = lca(tree, ndepth, u, w)
        while a >= 0 and not L.eligible[a]:
            a = tree.parent[a]
        if a >= 0:
            closure.add(a)
    nodes = sorted(closure)
    return nodes, set(sampled), extra


def landscape_distance(L, nodes):
    """Pairwise shared-site landscape distance: RMS over the 19 alternatives at confident columns where both nodes
    carry the same residue (gamma relative to that residue in each node's own background)."""
    n = len(nodes)
    D2 = np.zeros((n, n))
    cnt = np.zeros((n, n))
    nodes = np.asarray(nodes)
    for c in np.flatnonzero(L.conf):
        r = L.R[nodes, c]
        g = L.G[nodes, c, :].astype(np.float64)
        for a in np.unique(r[r != GAP]):
            idx = np.flatnonzero(r == a)
            ga = g[idx]
            sq = (ga ** 2).sum(1)
            block = sq[:, None] + sq[None, :] - 2.0 * (ga @ ga.T)
            ix = np.ix_(idx, idx)
            D2[ix] += block
            cnt[ix] += 1
    if (cnt == 0).any():
        raise ValueError("node pair with no shared confident site")
    return np.sqrt(np.maximum(D2, 0) / (19.0 * cnt)), cnt


def sequence_distance(L, nodes):
    """Residue differences and their proportion over confident columns where both nodes carry a residue."""
    R = L.R[np.asarray(nodes)][:, L.conf]
    present = (R != GAP).astype(np.float32)
    onehot = np.zeros((len(nodes), R.shape[1] * 20), dtype=np.float32)
    rows, cols = np.nonzero(R != GAP)
    onehot[rows, cols * 20 + R[rows, cols]] = 1
    same = onehot @ onehot.T
    compared = present @ present.T
    diff = compared - same
    return diff / compared, diff


def cmds(D, k=2):
    n = len(D)
    D2 = D ** 2
    B = -0.5 * (D2 - D2.mean(0)[None, :] - D2.mean(1)[:, None] + D2.mean())
    allvals = np.linalg.eigvalsh(B)
    vals, vecs = scipy.linalg.eigh(B, subset_by_index=[n - k, n - 1])
    vals, vecs = vals[::-1], vecs[:, ::-1]
    pos = allvals[allvals > 0].sum()
    neg = -allvals[allvals < 0].sum()
    return vecs * np.sqrt(np.maximum(vals, 0)), {"share": [float(v / pos) for v in vals],
                                                  "negative_mass": float(neg / (pos + neg))}


def procrustes_onto(X, Y):
    """X rotated/reflected, scaled and shifted onto Y (least squares); and the residual share of Y's spread."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, s, Vt = np.linalg.svd(Xc.T @ Yc)
    Rm = U @ Vt
    scale = s.sum() / (Xc ** 2).sum()
    Z = scale * Xc @ Rm + my
    return Z, float(((Z - Y) ** 2).sum() / ((Y - my) ** 2).sum())


def group_r2(coords, labels):
    lab = np.asarray(labels)
    tot = ((coords - coords.mean(0)) ** 2).sum()
    within = sum(((coords[lab == g] - coords[lab == g].mean(0)) ** 2).sum() for g in np.unique(lab))
    return float(1 - within / tot)


def embedding(tree, L, node_group, cases, rng, H):
    nodes, sampled, extra = embedding_nodes(tree, L, node_group, cases, rng)
    print(f"  embedding: {len(nodes)} nodes ({len(sampled)} sampled, {len(extra)} case nodes, rest LCA closure)",
          file=sys.stderr, flush=True)
    DL, _cnt = landscape_distance(L, nodes)
    DS, diff = sequence_distance(L, nodes)
    YL, statL = cmds(DL)
    YS0, statS = cmds(DS)
    YS, resid = procrustes_onto(YS0, YL)
    pos = {n: i for i, n in enumerate(nodes)}
    samp = np.array([pos[n] for n in sorted(sampled)])
    iu = np.triu_indices(len(samp), 1)
    dl = DL[np.ix_(samp, samp)][iu]
    ds = DS[np.ix_(samp, samp)][iu]
    dd = diff[np.ix_(samp, samp)][iu]
    labels = [node_group[nodes[i]] for i in samp]
    # Rubisco-style comparison: PCA of the full within-site-centered profiles (self-site flips included)
    prof = L.G[np.asarray(nodes)][:, L.conf, :].astype(np.float64)
    prof = prof - np.nanmean(prof, axis=2, keepdims=True)
    prof = prof.reshape(len(nodes), -1)
    colmean = np.nanmean(prof, axis=0)
    prof = np.where(np.isnan(prof), colmean[None, :], prof)
    prof -= prof.mean(0)
    U, s, Vt = np.linalg.svd(prof[samp], full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    pcs = prof[samp] @ Vt[:2].T
    ps = prof[samp]
    sq = (ps ** 2).sum(1)
    dfull = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (ps @ ps.T), 0))[iu]
    fontana = []
    for b, (lo, hi) in enumerate(DIST_BINS):
        m = (dd >= lo) & (dd <= hi)
        fontana.append({"bin": DIST_LABELS[b], "pairs": int(m.sum()),
                        "median_landscape_distance": float(np.median(dl[m])) if m.any() else None})
    stats = {
        "nodes": len(nodes), "sampled": int(len(samp)), "case_nodes": len(extra),
        "landscape_mds": statL, "sequence_mds": statS, "procrustes_residual": resid,
        "spearman_sequence_landscape": float(spearmanr(ds, dl)[0]),
        "order_r2_landscape": group_r2(YL[samp], labels), "order_r2_sequence": group_r2(YS[samp], labels),
        "landscape_by_residue_differences": fontana,
        "full_profile_pca": {"share": [float(v) for v in var[:2]], "order_r2": group_r2(pcs, labels),
                             "spearman_sequence_full_profile": float(spearmanr(ds, dfull)[0])},
    }
    in_set = set(nodes)
    drawn_parent = []
    for n in nodes:
        p = tree.parent[n]
        while p >= 0 and p not in in_set:
            p = tree.parent[p]
        drawn_parent.append(pos[p] if p >= 0 else -1)
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    case_of = {}
    for case in cases:
        k = index[case["clade_id"]]
        for n in range(k, tree.end[k]):
            case_of.setdefault(n, case["id"])
    rows = []
    for i, n in enumerate(nodes):
        rows.append({"id": tree.node_id[n], "name": tree.name[n], "tip": bool(tree.is_leaf[n]),
                     "group": node_group[n], "parent": drawn_parent[i],
                     "x": round(float(YL[i, 0]), 4), "y": round(float(YL[i, 1]), 4),
                     "xs": round(float(YS[i, 0]), 4), "ys": round(float(YS[i, 1]), 4),
                     "role": "sampled" if n in sampled else ("case" if n in extra else "closure"),
                     "case": case_of.get(n), "split": tree.split[n], "H": round(float(H[n]), 3)})
    return {"nodes": rows, "stats": stats}


def lineage_matrix(tree, L, case, H, depth, two):
    """§6: along the case lineage, the mutations (confident column, target residue) whose allowed status turns
    over, capped by swing; cells are gamma relative to the node's current residue."""
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    path = [index[nid] for nid in case["lineage"]["node_ids"]]
    path = [n for n in path if L.eligible[n]]                # as sampled elsewhere: the short root is left out
    cols = np.flatnonzero(L.conf)
    G = L.G[np.asarray(path)][:, cols, :]                  # (P, Cc, 20)
    R = L.R[np.asarray(path)][:, cols]                     # (P, Cc)
    cur = np.zeros(G.shape, dtype=bool)
    pr, pc = np.nonzero(R != GAP)
    cur[pr, pc, R[pr, pc]] = True
    valid = ~np.isnan(G) & ~cur
    allowed = valid & (G > ALLOWED)
    never = valid & ~(G > ALLOWED)
    any_allowed, any_never = allowed.any(0), never.any(0)
    turn = any_allowed & any_never
    always = any_allowed & ~any_never
    Gm = np.where(valid, G, np.nan)
    swing = np.nanmax(Gm, 0) - np.nanmin(Gm, 0)
    ii, vv = np.nonzero(turn)
    order = np.argsort(-swing[ii, vv], kind="stable")[:LINEAGE_ROWS]
    ii, vv = ii[order], vv[order]
    first = np.array([int(np.argmax(allowed[:, i, v])) for i, v in zip(ii, vv)])
    last = np.array([len(path) - 1 - int(np.argmax(allowed[::-1, i, v])) for i, v in zip(ii, vv)])
    srt = np.lexsort((vv, ii, last, first))                # first allowed, then last allowed: a staircase
    ii, vv, first = ii[srt], vv[srt], first[srt]
    cells, arrivals = [], []
    for r_, (i, v) in enumerate(zip(ii, vv)):
        row = []
        for t in range(len(path)):
            if np.isnan(G[t, i, v]):
                row.append(None)
            elif cur[t, i, v]:
                row.append("cur")
            else:
                row.append(round(float(G[t, i, v]), 2))
            if t > 0 and cur[t, i, v] and not cur[t - 1, i, v]:
                arrivals.append([r_, t])
        cells.append(row)
    k = index[case["clade_id"]]
    steps = [0] + [int(((R[t] != R[t - 1]) & (R[t] != GAP) & (R[t - 1] != GAP)).sum()) for t in range(1, len(path))]
    return {
        "case": case["id"],
        "nodes": [{"id": tree.node_id[n], "name": tree.name[n], "tip": bool(tree.is_leaf[n]),
                   "split": tree.split[n], "changes": steps[t], "H": round(float(H[n]), 3),
                   "delta": round(branch_delta(L.G[path[t - 1]], L.G[n], L.R[path[t - 1]], L.R[n])[0], 3)
                   if t > 0 else None,
                   "depth": int(depth[n]), "in_clade": bool(k <= n < tree.end[k])} for t, n in enumerate(path)],
        "rows": [{"col": int(cols[i]) + 1, "to": AA[v], "swing": round(float(swing[i, v]), 2)} for i, v in zip(ii, vv)],
        "cells": cells, "arrivals": arrivals,
        "turnover_rows": int(turn.sum()), "always_allowed": int(always.sum()), "shown_rows": int(len(ii)),
    }


def run_tree(args):
    with open(args.auspice) as fh:
        tree = Tree(json.load(fh))
    L = Landscapes(args.dump, tree)
    print(f"landscapes: {int(L.scored.sum())}/{tree.N} nodes scored, kappa={L.kappa:.6f}, "
          f"{int(L.conf.sum())} confident columns", file=sys.stderr, flush=True)
    with open(args.cases) as fh:
        cases = json.load(fh)["cases"]
    tip_order, tip_family = load_orders(args.taxonomy, [g if l else None for g, l in zip(tree.genome, tree.is_leaf)])
    node_group = [group_of(o) for o in clade_orders(tree, tip_order)]
    tip_group = [group_of(o) if tree.is_leaf[n] else None for n, o in enumerate(tip_order)]
    ep = scored_parent(tree, L.scored)
    rng = np.random.default_rng(SEED)

    print("§1a gamma check", file=sys.stderr, flush=True)
    check = gamma_check(tree, L, ep)
    print(json.dumps(check, indent=1), file=sys.stderr, flush=True)
    print("§2 ridge height", file=sys.stderr, flush=True)
    rh, ridge = ridge_height(tree, L, ep)
    print(json.dumps(ridge, indent=1), file=sys.stderr, flush=True)
    print("§3 turnover", file=sys.stderr, flush=True)
    tips = sample_tips(tree, L, tip_group, rng, TURNOVER_PER_GROUP)
    turn = turnover(tree, L, tips, tip_family, rng)
    test_tips = sample_tips(tree, L, tip_group, rng, TURNOVER_PER_GROUP, split="test")
    turn_test = turnover(tree, L, test_tips, tip_family, rng)
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    for case in cases:
        turn.setdefault("cases", {})[case["id"]] = lineage_curve(tree, L, index[case["lineage"]["tip_id"]])
    print(json.dumps({"share": turn["share"], "half_life": turn["half_life"],
                      "held_out": turn_test["share"], "held_out_half_life": turn_test["half_life"]}, indent=1),
          file=sys.stderr, flush=True)
    print("§4 embedding", file=sys.stderr, flush=True)
    emb = embedding(tree, L, node_group, cases, rng, rh["H"])
    print(json.dumps(emb["stats"], indent=1), file=sys.stderr, flush=True)
    print("§6 lineages", file=sys.stderr, flush=True)
    lineages = {case["id"]: lineage_matrix(tree, L, case, rh["H"], rh["depth"], rh["two"]) for case in cases}
    for cid, lm in lineages.items():
        print(f"  {cid}: {len(lm['nodes'])} nodes, {lm['turnover_rows']} turnover rows "
              f"({lm['shown_rows']} shown), {lm['always_allowed']} always allowed", file=sys.stderr)

    scored_ids = [n for n in range(tree.N) if L.scored[n]]
    out = {
        "_meta": {"dump": str(args.dump), "auspice": str(args.auspice), "kappa": L.kappa,
                  "ckpt_sha16": L.meta.get("ckpt_sha16"), "allowed_gamma_gt": ALLOWED,
                  "confident_columns": [int(c) + 1 for c in np.flatnonzero(L.conf)], "seed": SEED,
                  "turnover_per_group": TURNOVER_PER_GROUP, "embed_per_group": EMBED_PER_GROUP, "n_boot": N_BOOT,
                  "scored_nodes": int(L.scored.sum()), "nodes": tree.N, "min_coverage": MIN_COVERAGE,
                  "eligible_nodes": int(L.eligible.sum())},
        "gamma_check": check,
        "ridge": ridge,
        "turnover": turn,
        "turnover_held_out": turn_test,
        "embedding": emb,
        "lineages": lineages,
        "node_ridge": {"id": [tree.node_id[n] for n in scored_ids],
                       "H": [round(float(rh["H"][n]), 3) for n in scored_ids],
                       "H_parent_only": [round(float(rh["Hp"][n]), 3) for n in scored_ids],
                       "branch_two_ended": [round(float(rh["two"][n]), 3) for n in scored_ids],
                       "branch_changes": [int(rh["nch"][n]) for n in scored_ids]},
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(clean(out), fh, separators=(",", ":"))
    print(f"WROTE {args.out}", file=sys.stderr)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------------------- slice analyses

class Slice:
    """One case's slice: genotypes in mixed-radix order over its variable columns, with each genotype's log-probs
    at those columns (from the --orfs dump)."""

    def __init__(self, case, dump_path):
        self.case = case
        self.radices = [len(r) for r in case["residues"]]
        self.res = [[AA_IDX[a] for a in r] for r in case["residues"]]
        self.k = case["ancestor_kidx"]
        self.n = int(np.prod(self.radices))
        z = np.load(dump_path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.kappa = float(self.meta["kappa"])
        ids = [str(x) for x in z["orf_id"]]
        uid = z["orf_aa"]
        off = z["aa_off"]
        aa_logp = z["aa_logp"]
        pos = {g: i for i, g in enumerate(ids)}
        self.LV = np.zeros((self.n, len(self.k), 20), dtype=np.float32)   # log-probs at the variable columns
        for g in range(self.n):
            u = int(uid[pos[f"{case['id']}:{g}"]])
            self.LV[g] = aa_logp[off[u] + np.asarray(self.k)]
        self.anc_logp = aa_logp[off[int(uid[pos[f"{case['id']}:0"]])]:off[int(uid[pos[f"{case['id']}:0"]]) + 1]]
        strides = np.cumprod([1] + self.radices[::-1])[:-1][::-1]
        self.strides = strides
        g = np.arange(self.n)
        self.digits = np.stack([(g // strides[s]) % self.radices[s] for s in range(len(self.radices))], 1)

    def edges(self):
        """Every undirected single-site edge g -> h (digit a < b at site s): gamma both ways."""
        G, H, S, A, B = [], [], [], [], []
        for s, rad in enumerate(self.radices):
            for a in range(rad):
                for b in range(a + 1, rad):
                    g = np.flatnonzero(self.digits[:, s] == a)
                    G.append(g)
                    H.append(g + (b - a) * self.strides[s])
                    S.append(np.full(g.size, s))
                    A.append(np.full(g.size, a))
                    B.append(np.full(g.size, b))
        g, h, s, a, b = (np.concatenate(x) for x in (G, H, S, A, B))
        ra = np.array([self.res[si][ai] for si, ai in zip(s, a)])
        rb = np.array([self.res[si][bi] for si, bi in zip(s, b)])
        fwd = self.kappa * (self.LV[g, s, rb] - self.LV[g, s, ra])     # gamma_g(g -> h)
        rev = self.kappa * (self.LV[h, s, ra] - self.LV[h, s, rb])     # gamma_h(h -> g)
        return g, h, s, a, b, fwd.astype(float), rev.astype(float)


def single_nt_adjacent(c1, c2):
    return any(sum(x != y for x, y in zip(u, v)) == 1 for u in c1 for v in c2)


def run_slice(args):
    with open(args.cases) as fh:
        cases = {c["id"]: c for c in json.load(fh)["cases"]}
    case = cases[args.case]
    sl = Slice(case, args.slice_dump)
    g, h, s, a, b, fwd, rev = sl.edges()
    d = 0.5 * (fwd - rev)
    bias = 0.5 * (fwd + rev)
    F, explained = fit_potential(g, h, d, sl.n, anchor=0)
    shares, Fadd = variance_components(sl.digits, sl.radices, F)
    Fadd = Fadd - Fadd[0]
    coords, lam, tau = mccandlish(g, h, F, sl.n)
    coords_add, lam_add, tau_add = mccandlish(g, h, Fadd, sl.n)
    nt_ok = np.array([single_nt_adjacent(case["codons"][si][case["residues"][si][ai]],
                                         case["codons"][si][case["residues"][si][bi]])
                      for si, ai, bi in sorted(set(zip(s.tolist(), a.tolist(), b.tolist())))])
    pair_edges = collections.Counter(zip(s.tolist(), a.tolist(), b.tolist()))
    keys = sorted(pair_edges)
    nt_share = float(sum(pair_edges[k] * ok for k, ok in zip(keys, nt_ok)) / len(g))

    # consistency with the tree: the ancestor's forward pass, and the ridge height of the clade's nodes
    with open(args.tree_json) as fh:
        tj = json.load(fh)
    ridge = dict(zip(tj["node_ridge"]["id"], tj["node_ridge"]["H"]))
    z = np.load(args.dump, allow_pickle=False)
    nid = [str(x) for x in z["node_id"]]
    di = nid.index(case["clade_id"])
    u = int(z["node_aa"][di])
    tree_logp = z["aa_logp"][z["aa_off"][u]:z["aa_off"][u + 1]].astype(np.float32)
    anc_diff = float(np.abs(tree_logp - sl.anc_logp.astype(np.float32)).max())
    H0 = ridge[case["clade_id"]]
    obs = [nd for nd in case["nodes"] if nd["node_id"] in ridge]
    obs_plain = [nd for nd in obs if not nd["indel"]]
    Fobs = np.array([F[nd["genotype"]] for nd in obs_plain])
    Hobs = np.array([ridge[nd["node_id"]] - H0 for nd in obs_plain])
    obs_g = sorted({nd["genotype"] for nd in obs})
    pct = [float((F <= F[gi]).mean()) for gi in obs_g]
    neutral = F > ALLOWED                                  # within the drift barrier of the clade ancestor (F = 0)
    keep = neutral[g] & neutral[h]
    A = sp.coo_matrix((np.ones(int(keep.sum())), (g[keep], h[keep])), shape=(sl.n, sl.n))
    ncomp, comp = sp.csgraph.connected_components(A, directed=False)
    main = comp == comp[0]
    main &= neutral
    obs_all = sorted({nd["genotype"] for nd in case["nodes"]})

    stats = {
        "case": case["id"], "genotypes": sl.n, "edges": int(len(g)), "variable_columns": len(sl.radices),
        "loop_check": {"explained_share": explained, "median_bias": float(np.median(bias)),
                       "both_positive": float(((fwd > 0) & (rev > 0)).mean()),
                       "median_abs_delta": float(np.median(np.abs(d)))},
        "variance_components": shares,
        "fitness_p5_50_95": [float(v) for v in np.percentile(F, [5, 50, 95])],
        "observed_fitness_percentile_median": float(np.median(pct)),
        "observed_fitness_percentile_min": float(np.min(pct)),
        "relaxation_times": [float(t) for t in tau], "relaxation_times_additive": [float(t) for t in tau_add],
        "eigenvalues": [float(v) for v in lam],
        "single_nt_edge_share": nt_share,
        "neutral_network": {"share_within_barrier": float(neutral.mean()),
                            "ancestor_component_share": float(main.mean()),
                            "components_within_barrier": int(len(np.unique(comp[neutral]))),
                            "observed_in_ancestor_component": float(np.mean([main[x] for x in obs_all]))},
        "ancestor_logp_max_abs_diff_vs_tree_dump": anc_diff,
        "ridge_vs_slice_fitness": {"nodes": int(len(obs_plain)),
                                   "pearson": float(np.corrcoef(Fobs, Hobs)[0, 1]) if len(obs_plain) > 2 else None,
                                   "median_abs_diff": float(np.median(np.abs(Fobs - Hobs))) if len(obs_plain) else None},
    }
    print(json.dumps(stats, indent=1), file=sys.stderr, flush=True)
    out = {
        "_meta": {"slice_dump": str(args.slice_dump), "kappa": sl.kappa, "ckpt_sha16": sl.meta.get("ckpt_sha16"),
                  "layout": "McCandlish 2011: uniform mutation along each edge, Kimura fixation of the fitted fitness"},
        "case": {k: case[k] for k in ("id", "order", "family", "clade_id", "clade_name", "tips", "distinct_tips",
                                       "variable_columns", "residues", "n_genotypes", "observed_genotypes")},
        "stats": stats,
        "F": [round(float(v), 3) for v in F],
        "F_add": [round(float(v), 3) for v in Fadd],
        "neutral_component": "".join("1" if x else "0" for x in main),
        "xy": [[round(float(x), 4), round(float(y), 4)] for x, y in coords],
        "xy_add": [[round(float(x), 4), round(float(y), 4)] for x, y in coords_add],
        "observed": [{"id": nd["node_id"], "name": nd["name"], "tip": nd["tip"], "genotype": nd["genotype"],
                      "parent_id": nd["parent_id"], "indel": nd["indel"], "split": nd["split"],
                      "H": round(ridge[nd["node_id"]] - H0, 3) if nd["node_id"] in ridge else None}
                     for nd in case["nodes"]],
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(clean(out), fh, separators=(",", ":"))
    print(f"WROTE {args.out}", file=sys.stderr)


# ---------------------------------------------------------------------------- self-test

def self_test():
    rng = np.random.default_rng(1)
    C = 12
    h1 = rng.normal(0, 2, (C, 20))
    J = rng.normal(0, 1, (C, C, 20, 20))
    J = (J + J.transpose(1, 0, 3, 2)) / 2
    for i in range(C):
        J[i, i] = 0
    K3 = rng.normal(0, 1, (20, 20, 20))

    def F_of(x, pair=True, three=False):
        f = h1[np.arange(C), x].sum()
        if pair:
            f += 0.5 * sum(J[i, j, x[i], x[j]] for i in range(C) for j in range(C))
        if three:
            f += K3[x[0], x[1], x[2]]
        return f

    def land(x, **kw):
        base = F_of(x, **kw)
        G = np.zeros((C, 20))
        for i in range(C):
            for v in range(20):
                y = x.copy()
                y[i] = v
                G[i, v] = F_of(y, **kw) - base
        return G

    p = rng.integers(0, 20, C)
    c = p.copy()
    c[[0, 1, 2]] = (p[[0, 1, 2]] + 1 + rng.integers(0, 19, 3)) % 20
    for kw, exact in (({"pair": False}, True), ({"pair": True}, True), ({"pair": True, "three": True}, False)):
        Gp, Gc = land(p, **kw), land(c, **kw)
        two, par, nch, _ = branch_delta(Gp, Gc, p, c)
        truth = F_of(c, **kw) - F_of(p, **kw)
        assert nch == 3
        if exact:
            assert abs(two - truth) < 1e-9, (kw, two, truth)
        else:
            assert abs(two - truth) > 1e-6, "a three-way term should break the two-ended estimate"
        if kw.get("pair") and exact:
            inter = sum(J[i, j, c[i], c[j]] - J[i, j, c[i], p[j]] - J[i, j, p[i], c[j]] + J[i, j, p[i], p[j]]
                        for i in range(3) for j in range(i + 1, 3))
            assert abs((truth - par) - inter) < 1e-9, "the parent-only sum misses exactly the interactions"
    # a both-ways bias (every alternative raised by the same constant) cancels in the two-ended estimate
    Gp, Gc = land(p) + 3.0, land(c) + 3.0
    Gp[np.arange(C), p] = 0
    Gc[np.arange(C), c] = 0
    two, *_ = branch_delta(Gp, Gc, p, c)
    assert abs(two - (F_of(c) - F_of(p))) < 1e-9
    # turnover: additive landscapes never turn over; pairwise ones do
    conf = np.ones(C, dtype=bool)
    _, share, *_ = retained(land(p, pair=False), land(c, pair=False), p, c, conf)
    assert share == 1.0
    _, share, *_ = retained(land(p), land(c), p, c, conf)
    assert share < 1.0
    # potential fit: exact for a gradient flow on a small cube, explained share 1; a loop flow is not explained
    radices = [2, 3, 2, 2]
    n = int(np.prod(radices))
    strides = np.cumprod([1] + radices[::-1])[:-1][::-1]
    digits = np.stack([(np.arange(n) // strides[s]) % radices[s] for s in range(len(radices))], 1)
    Ftrue = rng.normal(0, 3, n)
    Ftrue -= Ftrue[0]
    gg, hh = [], []
    for s, rad in enumerate(radices):
        for a in range(rad):
            for b in range(a + 1, rad):
                g = np.flatnonzero(digits[:, s] == a)
                gg.append(g)
                hh.append(g + (b - a) * strides[s])
    gg, hh = np.concatenate(gg), np.concatenate(hh)
    F, expl = fit_potential(gg, hh, Ftrue[hh] - Ftrue[gg], n)
    assert np.allclose(F, Ftrue) and abs(expl - 1) < 1e-9
    _, expl_noise = fit_potential(gg, hh, rng.normal(0, 1, len(gg)), n)
    assert expl_noise < 0.9
    # variance components: an additive fitness is all additive
    add = [[0, 1.5], [0, -2, 1], [0, 0.7], [0, -1]]
    Fa = np.array([sum(add[s][digits[i, s]] for s in range(4)) for i in range(n)], dtype=float)
    sh, _ = variance_components(digits, radices, Fa)
    assert abs(sh["additive"] - 1) < 1e-9
    # McCandlish: two peaks joined only through a valley separate on the first coordinate
    L8 = 8
    n8 = 2 ** L8
    bits = (np.arange(n8)[:, None] >> np.arange(L8)) & 1
    ones = bits.sum(1)
    F8 = np.where(ones <= 2, 0.0, np.where(ones >= 6, 0.0, -6.0))
    g8, h8 = [], []
    for i in range(L8):
        g = np.flatnonzero(bits[:, i] == 0)
        g8.append(g)
        h8.append(g + (1 << i))
    g8, h8 = np.concatenate(g8), np.concatenate(h8)
    xy, lam, tau = mccandlish(g8, h8, F8, n8)
    low, high = xy[ones <= 2, 0], xy[ones >= 6, 0]
    assert (np.sign(low) != 0).all() and (np.sign(low) == np.sign(low[0])).all()
    assert (np.sign(high) == -np.sign(low[0])).all(), "the two peaks should sit on opposite sides"
    assert tau[0] > tau[1] and tau[0] > 1, tau
    print("neutral_network self-test: OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tree")
    t.add_argument("--dump", required=True)
    t.add_argument("--auspice", required=True)
    t.add_argument("--taxonomy", required=True)
    t.add_argument("--cases", required=True)
    t.add_argument("--out", required=True)
    s = sub.add_parser("slice")
    s.add_argument("--case", required=True)
    s.add_argument("--cases", required=True)
    s.add_argument("--slice-dump", required=True)
    s.add_argument("--dump", required=True)
    s.add_argument("--tree-json", required=True)
    s.add_argument("--out", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "tree":
        run_tree(args)
    elif args.cmd == "slice":
        run_slice(args)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
