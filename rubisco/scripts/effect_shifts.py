#!/usr/bin/env python3
"""Which rbcL substitutions reshape *other* sites' effects, and do those reshapings predict later evolution?

Spec analysis 3 (notes/2026-10-14-rubisco-context-dependence-spec.md). Everything runs on a laptop CPU from
the GPU dump ``logp.npz`` (``scripts/dump_logp.py``: every tree node's per-site 20-AA log-probs under the
frozen model) plus the tree, the capped corpus and the frozen model's DNA-only MuHead (for mu). With
``gamma_n(i:r->v) = kappa*(logp_n[i,v] - logp_n[i,r])`` at node n:

  A  **Branch effect shifts.** For every branch p->c, over the confident columns whose residue did not
     change (U), the shift ``Delta_{i,v} = gamma_c(i:r->v) - gamma_p(i:r->v)`` (exactly 0 under an additive
     model): RMS and the number of reshaped sites (max_v |Delta| > 1) on every branch (endpoint comparison),
     and for single-amino-acid branches (one change j) accessible-candidate RMS, sign flips beyond the drift
     band, rank change, the share of the shift at sequence-local / 3D-contact sites (8RUC), the top partner
     sites, and reconstruction-confidence flags. Distance decay against a permuted-j null; recurrent
     substitution identities with within-identity shift correlation against tree-distance-matched pairs.
  B  **Frozen vs updated backgrounds.** For the 4,657 held-out nonsynonymous events of analysis 1, rescore
     each on its parent d's own candidate pool with the preferences of an ancestor a_k (k AA substitutions
     up) frozen at the unchanged columns (the *hybrid*; changed columns keep d's own scores, because a
     wildtype-marginal score at a changed site is dominated by the visible focal residue) and report the
     paired information loss ``DeltaI_bg(k)``. Controls: a nested event set, a test-split-ancestor
     companion, a temperature recalibration fit on train events, rank-invariant metrics, the spec-literal
     all-frozen contrast, and strata by event-site proximity to the a->d changes.
  C  **Later evolution.** For single-AA branches p->c, score every later amino-acid change in c's subtree
     on c's accessible pool under c's (updated) vs p's (frozen) preferences: ``DeltaI_j``.
  D  **Cases.** Prespecified heatmap cases (never selected on outcomes) with later occurrences in the
     subtree and in the sister lineage.

Writes ``effect_shifts.json`` (summaries, curves, cases, and per-node shift for the Auspice annotation) and
``effect_shifts.branches.tsv`` (the single-AA branch table). ``self-test`` checks the estimators on a toy
landscape: a planted coupling is found only where planted, and an additive landscape gives exactly zero.

    effect_shifts.py run --dump data/bundle/logp.rbcL.npz --auspice data/auspice/rbcL.auspice.json \\
        --corpus data/substitutions.jsonl.zst --weights data/weights/rubisco.safetensors \\
        --strat source-data/fitness-effects/strat.json --structure data/structure/8ruc_min_dist.npz \\
        --out-dir data/context
    effect_shifts.py self-test
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from preference_profiles import AA, AA_IDX, Dump, confident_columns  # noqa: E402
from context_gain import _f, bootstrap_delta, compute_mu, load_mu_head, log_phi, rank_quantile, torch_device  # noqa: E402
from candidates import CODON_TABLE, MUT_ORDER, enumerate_nt_candidates  # noqa: E402  (scripts/vendor)

N_SITES = 492
DRIFT = 1.0                                   # |gamma| drift band: sign flips and "reshaped" sites
LOCAL = 3                                     # |i - j| <= LOCAL alignment columns = sequence-local
CONTACT = 5.0                                 # min heavy-atom distance < 5 A (8RUC L8S8) = 3D contact
DIST_EDGES = tuple(float(x) for x in range(0, 42, 2)) + (math.inf,)  # uniform 2 A; the last bin holds the
                                                                    # sites at the 40 A distance cap
LAGS = (1, 2, 4, 8, 16, 32, 64)               # ancestor = nearest with >= k AA substitutions on the path
HORIZONS = ((0, 3), (4, 15), (16, math.inf))  # AA substitutions between c and a later occurrence's branch
SCALES = tuple(round(0.4 + 0.1 * i, 2) for i in range(17))   # frozen-gamma temperature grid, 0.4 .. 2.0
CONF_TIP, CONF_SUPPORT = 0.8, 0.8             # tip concordance at j (child derived, sister ancestral); support
CASE_MIN_TIPS, N_CASES, CASE_ROWS = 10, 5, 12
# C4-convergent literature states (spinach numbering = alignment column through 468), as (0-based col, residue)
C4_STATES = {(100, "I"), (142, "A"), (280, "S"), (308, "I"), (327, "S")}


# ---------------------------------------------------------------------------------------------- tree

class Tree:
    """The Auspice tree as pre-order (Euler) arrays: node i's subtree is the index range [i, end[i]], and its
    tips are the tip rows [tip0[i], tip0[end[i] + 1]). ``muts[i]`` are the amino-acid changes on the branch
    into i as (0-based column, from, to); ``depth[i]`` counts AA substitutions from the root; ``pconf[i]`` is the
    reconstruction confidence of node i's pathway state."""

    def __init__(self, auspice_path):
        with open(auspice_path) as fh:
            t = json.load(fh)
        ids, parent, muts, split, support, clade, pathway, family, order, pconf, is_tip = ([] for _ in range(11))
        stack = [(t["tree"], -1)]
        while stack:
            node, par = stack.pop()
            a = node.get("node_attrs", {})
            i = len(ids)
            ids.append((a.get("node_id") or {}).get("value"))
            parent.append(par)
            mm = []
            for m in node.get("branch_attrs", {}).get("mutations", {}).get("rbcL", []):
                mm.append((int(m[1:-1]) - 1, m[0], m[-1]))
            muts.append(mm)
            split.append((a.get("train_test") or {}).get("value"))
            conf = (a.get("confidence") or {}).get("value")
            support.append(float(conf) if isinstance(conf, (int, float)) else math.nan)
            clade.append((a.get("clade") or {}).get("value") or "NA")
            pw = a.get("pathway") or {}
            pathway.append(pw.get("value") or "NA")
            pconf.append(float((pw.get("confidence") or {}).get(pw.get("value"), 0.0)))
            family.append((a.get("family") or {}).get("value"))
            order.append((a.get("order") or {}).get("value"))
            kids = node.get("children") or []
            is_tip.append(not kids)
            for k in reversed(kids):
                stack.append((k, i))
        n = len(ids)
        self.n = n
        self.ids = ids
        self.index = {nid: i for i, nid in enumerate(ids) if nid is not None}
        self.parent = np.asarray(parent, dtype=np.int64)
        self.muts = muts
        self.naa = np.array([len(m) for m in muts], dtype=np.int64)
        self.split = split
        self.support = np.asarray(support)
        self.clade, self.pathway, self.family, self.order = clade, pathway, family, order
        self.pconf = np.asarray(pconf)
        self.is_tip = np.asarray(is_tip)
        # pre-order => a node's subtree is contiguous; end[i] = last index in it
        end = np.arange(n)
        for i in range(n - 1, 0, -1):
            p = self.parent[i]
            end[p] = max(end[p], end[i])
        self.end = end
        self.depth = np.zeros(n, dtype=np.int64)
        for i in range(1, n):
            self.depth[i] = self.depth[self.parent[i]] + self.naa[i]
        self.tip0 = np.concatenate([[0], np.cumsum(self.is_tip)]).astype(np.int64)  # tip rows before node i
        self.children = [[] for _ in range(n)]
        for i in range(1, n):
            self.children[self.parent[i]].append(i)
        # tip family codes, for the majority-family group of an internal node
        fams = sorted({f for f, tip in zip(family, is_tip) if tip and f})
        self._fam_names = fams
        fcode = {f: k for k, f in enumerate(fams)}
        self._tip_fam = np.array([fcode.get(f, -1) for f, tip in zip(family, is_tip) if tip], dtype=np.int64)
        self._group = {}

    def tip_rows(self, i):
        return self.tip0[i], self.tip0[self.end[i] + 1]

    def n_tips(self, i):
        lo, hi = self.tip_rows(i)
        return int(hi - lo)

    def group(self, i):
        """Bootstrap cluster of node i: a tip's family; an internal node's majority descendant-tip family;
        falling back to the clade label. (Analysis 1 used the child's family else its clade, which lumps every
        internal node of a clade into one cluster; the majority family keeps clusters at the family scale.)"""
        g = self._group.get(i)
        if g is None:
            if self.is_tip[i]:
                g = self.family[i] or self.clade[i]
            else:
                lo, hi = self.tip_rows(i)
                codes = self._tip_fam[lo:hi]
                codes = codes[codes >= 0]
                g = self._fam_names[int(np.bincount(codes).argmax())] if codes.size else self.clade[i]
            self._group[i] = g
        return g

    def ancestors_by_lag(self, i, lags):
        """{k: (ancestor index, realized path AA count)} for the nearest ancestor with >= k AA substitutions
        between it and node i, for each k; plus "root"."""
        out = {}
        cum, x, li = 0, i, 0
        while self.parent[x] >= 0:
            cum += self.naa[x]
            x = int(self.parent[x])
            while li < len(lags) and cum >= lags[li]:
                out[lags[li]] = (x, cum)
                li += 1
        out["root"] = (x, cum)
        return out

    def lca_dist(self, a, b):
        """AA-substitution path length between nodes a and b (through their LCA)."""
        x = a
        while not (x <= b <= self.end[x]):
            x = int(self.parent[x])
        return int(self.depth[a] + self.depth[b] - 2 * self.depth[x])


# ---------------------------------------------------------------------------------------------- node tables

_NT = np.full(256, -1, dtype=np.int64)
for _k, _b in enumerate("ACGT"):
    _NT[ord(_b)] = _k


def _codon_neighbors():
    """(64, 9) tables over codon index 16a+4b+c (ACGT): each codon's nonsynonymous, non-stop single-nt
    neighbors as (alt AA index, MUT_ORDER index), padded with -1. The accessible-candidate set, matching
    enumerate_nt_candidates role == 0."""
    mt_idx = {m: k for k, m in enumerate(MUT_ORDER)}
    nb_aa = np.full((64, 9), -1, dtype=np.int64)
    nb_mt = np.full((64, 9), -1, dtype=np.int64)
    for c in range(64):
        codon = "".join("ACGT"[(c >> s) & 3] for s in (4, 2, 0))
        ref = CODON_TABLE[codon]
        k = 0
        for p in range(3):
            for alt in "ACGT":
                if alt == codon[p]:
                    continue
                aa = CODON_TABLE[codon[:p] + alt + codon[p + 1:]]
                if aa == "*" or aa == ref:
                    continue
                nb_aa[c, k] = AA_IDX[aa]
                nb_mt[c, k] = mt_idx[codon[p] + alt]
                k += 1
    return nb_aa, nb_mt


NB_AA, NB_MT = _codon_neighbors()


class Tables:
    """Column-indexed per-node views of the dump: ``T`` (492, 20) float32 log-probs (NaN at gaps), ``R`` (492,)
    reference AA index (-1 gap / non-canonical), ``K`` (492,) codon index (-1 gap / ambiguous)."""

    def __init__(self, dump: Dump, tree: Tree):
        self.dump = dump
        didx = {str(nid): n for n, nid in enumerate(dump.node_id)}
        self.di = np.array([didx.get(nid, -1) if nid is not None else -1 for nid in tree.ids], dtype=np.int64)
        self.kappa = dump.kappa

    def has(self, i):
        return self.di[i] >= 0

    def T(self, i):
        n = self.di[i]
        T = np.full((N_SITES, 20), np.nan, dtype=np.float32)
        T[self.dump.col(n)] = self.dump.logp(n)
        return T

    def R(self, i):
        n = self.di[i]
        R = np.full(N_SITES, -1, dtype=np.int64)
        R[self.dump.col(n)] = [AA_IDX.get(r, -1) for r in self.dump.ref(n)]
        return R

    def K(self, i):
        n = self.di[i]
        nt = np.frombuffer(self.dump.nt(n).encode("ascii"), dtype=np.uint8)
        b = _NT[nt].reshape(-1, 3)
        code = np.where((b >= 0).all(1), 16 * b[:, 0] + 4 * b[:, 1] + b[:, 2], -1)
        K = np.full(N_SITES, -1, dtype=np.int64)
        K[self.dump.col(n)] = code
        return K

    def orf_nt(self, i):
        return self.dump.nt(self.di[i])


# ---------------------------------------------------------------------------------------------- estimators

def shift_matrix(P, RP, C, RC, conf, kappa):
    """Unchanged confident columns U (residue identical and non-gap in parent and child) and, at the fixed
    reference r = r_p(i) = r_c(i), the parent / child scaled effects gP, gC (|U|, 20) and the shift
    D = gC - gP. D[:, r] == 0 by construction; an additive landscape gives D == 0 everywhere."""
    U = np.where(conf & (RP >= 0) & (RP == RC))[0]
    ref = RP[U]
    gP = kappa * (P[U] - P[U, ref][:, None])
    gC = kappa * (C[U] - C[U, ref][:, None])
    return U, gC - gP, gP, gC


def site_stats(D):
    """Per-site RMS shift over the 19 non-reference targets, and per-site max |shift|."""
    D = D.astype(np.float64)
    return np.sqrt((D * D).sum(1) / 19.0), np.abs(D).max(1) if D.size else np.zeros(0)


def accessible(U, KC, KP):
    """Accessible nonsynonymous candidates at the unchanged columns whose codon is also identical in parent and
    child: (row into U, alt AA index, MUT_ORDER index), one per single-nt neighbor (enumerate role == 0)."""
    rows = np.where((KC[U] >= 0) & (KC[U] == KP[U]))[0]
    aa = NB_AA[KC[U[rows]]]
    mt = NB_MT[KC[U[rows]]]
    rr = np.broadcast_to(rows[:, None], aa.shape)
    m = aa >= 0
    return rr[m], aa[m], mt[m]


def pool_logp(logmu, gamma):
    """log P(m) = log mu + log phi(gamma) normalized over the pool (last axis) — the readout's next-event law."""
    lw = logmu + log_phi(gamma)
    mx = lw.max(-1, keepdims=True)
    return lw - (mx + np.log(np.exp(lw - mx).sum(-1, keepdims=True)))


def frozen_gammas(Td, Rd, Ta, Ra, col, var, kappa):
    """For the descendant d's pool (columns ``col``, alternatives ``var``, reference = d's own residue):
    the updated gamma (d's scores), the hybrid mask ``same`` (columns where ancestor a carries d's residue, so
    a's scores can be frozen in), a's scores relative to d's residue (NaN where a has a gap), and the
    spec-literal all-frozen gamma (a's scores wherever a has the column, d's at a's gaps)."""
    ref = Rd[col]
    g_upd = kappa * (Td[col, var] - Td[col, ref])
    have = Ra[col] >= 0
    g_a = kappa * (Ta[col, var] - Ta[col, ref])
    same = have & (Ra[col] == ref)
    return g_upd, same, g_a, np.where(have, g_a, g_upd)


def spearman(x, y):
    """Spearman rank correlation (average ranks for ties)."""
    from scipy.stats import rankdata
    if len(x) < 3:
        return math.nan
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx.std(), ry.std()
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 else math.nan


def quantiles(x, qs=(5, 25, 50, 75, 95)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if not x.size:
        return None
    return {"n": int(x.size), "mean": _f(x.mean(), 4), **{f"q{q}": _f(np.percentile(x, q), 4) for q in qs}}


def boot_mean(diffs, groups, B, seed):
    """Mean with a group-resampled (clade bootstrap) percentile 95% CI."""
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_groups": 0}
    groups = np.asarray(groups, dtype=object)
    lo, hi = bootstrap_delta(diffs, groups, B, seed)
    return {"mean": _f(diffs.mean()), "lo": _f(lo), "hi": _f(hi), "n": int(diffs.size),
            "n_groups": int(len(set(groups.tolist())))}


# ---------------------------------------------------------------------------------------------- stage A

def tip_residues(tree, tabs):
    """(n_tips, 492) int8 residue matrix of the tips in pre-order (the rows tree.tip_rows index)."""
    out = np.full((int(tree.is_tip.sum()), N_SITES), -1, dtype=np.int8)
    r = 0
    for i in range(tree.n):
        if tree.is_tip[i]:
            if tabs.has(i):
                out[r] = tabs.R(i)
            r += 1
    return out


def concordance(tipres, rows, col, aa):
    """Fraction of the tips in ``rows`` (list of (lo, hi)) carrying residue ``aa`` at ``col`` (gaps ignored)."""
    x = np.concatenate([tipres[lo:hi, col] for lo, hi in rows]) if rows else np.zeros(0, np.int8)
    x = x[x >= 0]
    return float((x == aa).mean()) if x.size else math.nan


def stage_a(tree, tabs, conf, dist, tipres, keep_ident):
    """Shift on every branch (-> Auspice ``nodes``) and the single-AA branch table. Also returns, for the
    nulls, per confident single-AA branch (j, U, site RMS), and the stored shift vectors of the recurrent
    identities in ``keep_ident`` {(col, from, to): set of child indices}."""
    kappa = tabs.kappa
    conf_cols = np.where(conf)[0]
    col2blk = np.full(N_SITES, -1, dtype=np.int64)
    col2blk[conf_cols] = np.arange(conf_cols.size)
    nodes, rows, decay_items, store = {}, [], [], {}
    for p in range(tree.n):
        kids = tree.children[p]
        if not kids or not tabs.has(p):
            continue
        P, RP = tabs.T(p), tabs.R(p)
        KP = None
        for c in kids:
            if not tabs.has(c):
                continue
            C, RC = tabs.T(c), tabs.R(c)
            U, D, gP, gC = shift_matrix(P, RP, C, RC, conf, kappa)
            srms, smax = site_stats(D)
            changed = np.where((RP != RC) & (RP >= 0) & (RC >= 0))[0]
            rms_all = float(np.sqrt((srms ** 2).mean())) if U.size else math.nan
            n_resh = int((smax > DRIFT).sum())
            nodes[tree.ids[c]] = {"shift_rms": _f(rms_all, 4), "n_reshaped": n_resh, "n_aa": int(changed.size)}
            if changed.size != 1:
                continue
            j = int(changed[0])
            r_j, s_j = int(RP[j]), int(RC[j])
            if KP is None:
                KP = tabs.K(p)
            KC = tabs.K(c)
            ri, va, _mt = accessible(U, KC, KP)
            gp, gc = gP[ri, va], gC[ri, va]
            d_acc = gc - gp
            top = max(1, int(math.ceil(0.1 * gp.size)))
            tp, tc = set(np.argsort(-gp)[:top].tolist()), set(np.argsort(-gc)[:top].tolist())
            w = srms ** 2
            sep = np.abs(U - j)
            dj = dist[j, U]
            local = sep <= LOCAL
            contact = (dj < CONTACT) & ~local
            wsum = w.sum()
            top5 = np.argsort(-smax)[:5]
            partners = []
            for t in top5:
                v = int(np.argmax(np.abs(D[t])))
                partners.append(f"{U[t] + 1}{AA[RP[U[t]]]}>{AA[v]}:{D[t, v]:+.2f}:"
                                + ("NA" if not np.isfinite(dj[t]) else f"{dj[t]:.1f}"))
            lo_p, hi_p = tree.tip_rows(p)
            lo_c, hi_c = tree.tip_rows(c)
            f_desc = concordance(tipres, [(lo_c, hi_c)], j, s_j)
            f_sis = concordance(tipres, [(lo_p, lo_c), (hi_c, hi_p)], j, r_j)
            sup = tree.support[c]
            confident = (f_desc >= CONF_TIP and f_sis >= CONF_TIP and (np.isnan(sup) or sup >= CONF_SUPPORT))
            row = {
                "child_id": tree.ids[c], "parent_id": tree.ids[p], "col": j + 1, "from": AA[r_j], "to": AA[s_j],
                "split": tree.split[c], "internal": not bool(tree.is_tip[c]), "support": _f(sup, 3),
                "f_desc": _f(f_desc, 3), "f_sis": _f(f_sis, 3), "confident": bool(confident),
                "n_tips": tree.n_tips(c), "group": tree.group(c), "clade": tree.clade[c],
                "pathway": tree.pathway[c],
                "n_syn": int(((KP != KC) & (KP >= 0) & (KC >= 0) & (RP == RC)).sum()),
                "n_U": int(U.size), "rms_all": _f(rms_all, 4),
                "rms_acc": _f(np.sqrt((d_acc ** 2).mean()) if d_acc.size else math.nan, 4),
                "n_reshaped": n_resh,
                "n_sign_flip": int(((np.abs(gp) > DRIFT) & (np.abs(gc) > DRIFT)
                                    & (np.sign(gp) != np.sign(gc))).sum()),
                "spearman": _f(spearman(gp, gc), 4), "top10_turnover": _f(1 - len(tp & tc) / top, 4),
                "frac_local": _f(w[local].sum() / wsum if wsum > 0 else math.nan, 4),
                "frac_contact": _f(w[contact].sum() / wsum if wsum > 0 and np.isfinite(dist[j, j]) else math.nan, 4),
                "partners": ";".join(partners), "c4_state": (j, AA[s_j]) in C4_STATES,
                "_p": p, "_c": c, "_j": j,
            }
            rows.append(row)
            if confident and np.isfinite(dist[j, j]):
                decay_items.append((j, U, srms.astype(np.float32)))
            key = (j, AA[r_j], AA[s_j])
            if c in keep_ident.get(key, ()):
                vec = np.full((conf_cols.size, 20), np.nan, dtype=np.float16)
                vec[col2blk[U]] = D
                store.setdefault(key, []).append((c, vec))
    return nodes, rows, decay_items, store


def distance_decay(decay_items, dist, seed):
    """Mean site-RMS shift by 3D distance to j, over all unchanged sites (``*_all``) and split by sequence
    separation (<= LOCAL vs >), over confident single-AA branches; the null measures the same shifts' distances
    to a permuted j (another branch's changed site), keeping each site's intrinsic lability. Also the mean
    per-branch share of the shift (sum of squares) at sequence-local sites, at non-local 3D contacts, and at any
    3D contact (< CONTACT, whatever the sequence separation), observed vs permuted-j."""
    nb = len(DIST_EDGES) - 1
    acc = {k: np.zeros((nb, 2, 2)) for k in ("obs", "null")}            # [bin, local?, (sum, n)]
    frac = {k: [] for k in ("obs", "null")}                              # per branch: (local, contact, any) share
    perm = np.random.default_rng(seed).permutation(len(decay_items))
    for (kind, jsrc) in (("obs", None), ("null", perm)):
        for t, (j, U, srms) in enumerate(decay_items):
            jj = j if jsrc is None else decay_items[jsrc[t]][0]
            d = dist[jj, U]
            ok = np.isfinite(d)
            b = np.clip(np.searchsorted(DIST_EDGES, d[ok], side="right") - 1, 0, nb - 1)
            loc = (np.abs(U[ok] - jj) <= LOCAL).astype(np.int64)
            np.add.at(acc[kind], (b, loc, 0), srms[ok])
            np.add.at(acc[kind], (b, loc, 1), 1)
            w = srms.astype(np.float64) ** 2
            if w.sum() > 0:
                local = np.abs(U - jj) <= LOCAL
                near = np.nan_to_num(d, nan=np.inf) < CONTACT
                frac[kind].append((w[local].sum() / w.sum(), w[near & ~local].sum() / w.sum(),
                                   w[near].sum() / w.sum()))
    shares = {}
    for kind, v in frac.items():
        v = np.asarray(v)
        shares[kind] = {"local": _f(v[:, 0].mean(), 4) if v.size else None,
                        "contact": _f(v[:, 1].mean(), 4) if v.size else None,
                        "contact_any": _f(v[:, 2].mean(), 4) if v.size else None}
    out = []
    for b in range(nb):
        row = {"lo": DIST_EDGES[b], "hi": None if not math.isfinite(DIST_EDGES[b + 1]) else DIST_EDGES[b + 1]}
        for kind in ("obs", "null"):
            for li, lab in ((1, "local"), (0, "distal"), (slice(None), "all")):
                s, n = acc[kind][b, li].reshape(-1, 2).sum(0)
                row[f"{kind}_{lab}"] = _f(s / n, 4) if n else None
                row[f"n_{kind}_{lab}"] = int(n)
        out.append(row)
    return {"n_branches": len(decay_items), "bins": out, "shares": shares}


def _corr(a, b):
    """Pearson correlation of two shift vectors over entries scored in both (and not both exactly 0, which
    are the shared-reference cells)."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b) & ((a != 0) | (b != 0))
    if m.sum() < 20:
        return math.nan
    a, b = a[m], b[m]
    sa, sb = a.std(), b.std()
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else math.nan


def recurrence(store, rows, tree, conf_cols, seed, boot, max_pairs=20):
    """Recurrent substitution identities: is the shift a substitution causes consistent across independent
    occurrences? Within-identity pair correlation of shift vectors vs a null of different-identity pairs matched
    on tree distance (AA-substitution path length through the LCA, within a factor of ~1.4)."""
    rng = np.random.default_rng(seed)
    by_id = {}
    for r in rows:
        by_id.setdefault((r["col"] - 1, r["from"], r["to"]), []).append(r)
    pool = [(key, c, vec) for key, mem in store.items() for c, vec in mem]
    per_id, diffs, groups = [], [], []
    for key, mem in store.items():
        if len(mem) < 3:
            continue
        pairs = [(a, b) for a in range(len(mem)) for b in range(a + 1, len(mem))]
        if len(pairs) > max_pairs:
            pairs = [pairs[k] for k in rng.choice(len(pairs), max_pairs, replace=False)]
        w_corr, n_corr = [], []
        for a, b in pairs:
            ca, va = mem[a]
            cb, vb = mem[b]
            d12 = tree.lca_dist(ca, cb)
            rw = _corr(va, vb)
            if not np.isfinite(rw):
                continue
            for _ in range(60):                                       # a distance-matched different identity
                k2, c3, v3 = pool[rng.integers(len(pool))]
                if k2 == key:
                    continue
                d13 = tree.lca_dist(ca, c3)
                if abs(math.log2((1 + d13) / (1 + d12))) <= 0.5:
                    rn = _corr(va, v3)
                    if np.isfinite(rn):
                        w_corr.append(rw)
                        n_corr.append(rn)
                    break
        if not w_corr:
            continue
        vecs = np.stack([v.astype(np.float32) for _, v in mem])          # (m, sites, 20); NaN = site not in U
        scored = ~np.isnan(vecs[:, :, 0])
        a = np.nan_to_num(vecs)
        srms = np.where(scored, np.sqrt((a ** 2).sum(2) / 19.0), np.nan)
        resh = np.where(scored, (np.abs(a).max(2) > DRIFT).astype(float), np.nan)
        n_sc = np.maximum(scored.sum(0), 1)
        mean_site = np.where(scored.any(0), np.nansum(srms, 0) / n_sc, np.nan)
        resh = np.nansum(resh, 0) / n_sc
        top = np.argsort(-np.nan_to_num(mean_site, nan=-1))[:5]
        occ = by_id.get(key, [])
        per_id.append({
            "col": key[0] + 1, "from": key[1], "to": key[2], "n_occ": len(occ), "n_scored": len(mem),
            "mean_rms_all": _f(np.mean([o["rms_all"] for o in occ if o["rms_all"] is not None]), 4),
            "within_corr": _f(np.mean(w_corr), 4), "null_corr": _f(np.mean(n_corr), 4), "n_pairs": len(w_corr),
            "partners": [{"col": int(conf_cols[t]) + 1, "mean_site_rms": _f(mean_site[t], 4),
                          "frac_reshaped": _f(resh[t], 3)} for t in top],
            "c4_state": (key[0], key[2]) in C4_STATES,
        })
        diffs.append(np.mean(w_corr) - np.mean(n_corr))
        groups.append(f"{key}")
    diffs = np.asarray(diffs)
    ci = bootstrap_delta(diffs, np.asarray(groups, dtype=object), boot, seed) if diffs.size else (None, None)
    per_id.sort(key=lambda d: -(d["mean_rms_all"] or 0))
    keep = per_id[:40] + [d for d in per_id[40:] if d["c4_state"]]
    return {
        "n_identities": len(per_id),
        "within_corr": _f(np.mean([d["within_corr"] for d in per_id]), 4) if per_id else None,
        "null_corr": _f(np.mean([d["null_corr"] for d in per_id]), 4) if per_id else None,
        "within_minus_null": {"mean": _f(diffs.mean(), 4) if diffs.size else None,
                              "lo": _f(ci[0], 4), "hi": _f(ci[1], 4)},
        "identities": keep,
    }


# ---------------------------------------------------------------------------------------------- stage B

def read_corpus(path):
    """Corpus records in file order as (parent_id, child_id, sub_nt, split, orf_nt); orf_nt is kept only for
    test records (the dump-vs-corpus parent ORF check), to keep memory small."""
    import zstandard
    out = []
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                out.append((r["parent_id"], r["child_id"], r["sub_nt"], r["split"],
                            r["orf_nt"] if r["split"] == "test" else None))
    return out


def event_pool(tabs, d, sub_nt):
    """Parent d's nonsynonymous candidate pool — the readout's nonsyn pool, as in analysis 1: alignment columns,
    alt AA indices, MUT_ORDER indices, and the observed candidate's position. None unless the observed
    single-nt move is nonsynonymous."""
    cand_pos, cand_alt, mu_type, role, keymap = enumerate_nt_candidates(tabs.orf_nt(d))
    ci = keymap.get((int(sub_nt[1:-1]) - 1, sub_nt[-1]))
    if ci is None or role[ci] != 0:
        return None
    ns = np.flatnonzero(np.asarray(role) == 0)
    cols = tabs.dump.col(tabs.di[d])[np.asarray(cand_pos)[ns]]
    var = np.array([AA_IDX[cand_alt[k]] for k in ns], dtype=np.int64)
    return cols, var, np.asarray(mu_type)[ns], int(np.searchsorted(ns, ci))


def score_events(tree, tabs, events, mu, dist):
    """Per event (dict with d, pid): the updated log P(obs), info gain and rank quantile; and per lag (LAGS +
    root) the hybrid log P(obs) over the temperature grid SCALES, the all-frozen log P(obs), the hybrid rank
    quantile, the ancestor, path length, Hamming distance, the ancestor's split, and the event site's proximity
    class to the ancestor->descendant changes (changed / local / contact / distal)."""
    kappa = tabs.kappa
    S = np.asarray(SCALES)[:, None]
    i1 = SCALES.index(1.0)
    cache = {}

    def tab(i):
        t = cache.get(i)
        if t is None:
            if len(cache) > 4096:
                cache.clear()
            t = cache[i] = (tabs.T(i), tabs.R(i))
        return t

    out = []
    for ev in events:
        pool = event_pool(tabs, ev["d"], ev["sub"])
        if pool is None:
            out.append(None)
            continue
        cols, var, mt, obs = pool
        logmu = np.log(mu[ev["pid"]][mt])
        Td, Rd = tab(ev["d"])
        if (Rd[cols] < 0).any():
            sys.exit(f"effect_shifts: non-canonical reference residue in parent {ev['pid']}'s pool")
        g_upd = kappa * (Td[cols, var] - Td[cols, Rd[cols]])
        lp = pool_logp(logmu, g_upd)
        rec = {"lp_upd": float(lp[obs]), "ig_upd": float(lp[obs] + math.log(lp.size)),
               "rq_upd": rank_quantile(np.exp(lp), obs), "lags": {}}
        ie = int(cols[obs])
        for key, (a, path) in tree.ancestors_by_lag(ev["d"], LAGS).items():
            if not tabs.has(a):
                continue
            Ta, Ra = tab(a)
            _, same, g_a, g_all = frozen_gammas(Td, Rd, Ta, Ra, cols, var, kappa)
            G = np.where(same[None, :], S * np.nan_to_num(g_a)[None, :], g_upd[None, :])
            lpg = pool_logp(logmu[None, :], G)
            changed = np.flatnonzero((Ra != Rd) & (Ra >= 0) & (Rd >= 0))
            if ie in set(changed.tolist()):
                prox = "changed"
            elif changed.size and np.abs(changed - ie).min() <= LOCAL:
                prox = "local"
            elif changed.size and np.nanmin(np.append(dist[ie, changed], np.inf)) < CONTACT:
                prox = "contact"
            else:
                prox = "distal"
            rec["lags"][key] = {
                "a": int(a), "path": int(path), "hamming": int(changed.size), "a_split": tree.split[a],
                "lpg": lpg[:, obs].astype(np.float64), "lp_all": float(pool_logp(logmu, g_all)[obs]),
                "rq_h": rank_quantile(np.exp(lpg[i1]), obs), "prox": prox,
            }
        out.append(rec)
    return out


def lag_curve(events, recs, train_recs, boot, seed):
    """DeltaI_bg(k) = mean[log P_upd - log P_hybrid,k] per lag, on the nested event set (events with an
    ancestor >= 64 AA substitutions up, so every lag scores the same events), with the recalibrated hybrid
    (temperature s_k fit on train events), the all-frozen contrast, rank-invariant companions, the
    test-split-ancestor companion (all events whose a_k lies in a held-out clade), and strata."""
    keys = list(LAGS) + ["root"]
    S = np.asarray(SCALES)
    i1 = SCALES.index(1.0)
    scale = {}
    for k in keys:
        L = np.array([r["lags"][k]["lpg"] for r in train_recs if r is not None and k in r["lags"]])
        scale[k] = float(S[int(np.argmax(L.mean(0)))]) if len(L) else 1.0
    nested = [t for t, r in enumerate(recs) if r is not None and LAGS[-1] in r["lags"]]
    cap = lambda rq: float((np.asarray(rq) <= 0.1).mean())               # noqa: E731
    rows = []
    for k in keys:
        si = SCALES.index(scale[k])
        idx = [t for t in nested if k in recs[t]["lags"]]
        L = [recs[t]["lags"][k] for t in idx]
        lpu = np.array([recs[t]["lp_upd"] for t in idx])
        grp = [events[t]["group"] for t in idx]
        dh = lpu - np.array([x["lpg"][i1] for x in L])
        rq_u = np.array([recs[t]["rq_upd"] for t in idx])
        rq_h = np.array([x["rq_h"] for x in L])
        row = {
            "k": str(k), "n": len(idx), "n_ancestors": len({x["a"] for x in L}),
            "path_mean": _f(np.mean([x["path"] for x in L]), 2),
            "hamming_mean": _f(np.mean([x["hamming"] for x in L]), 2),
            "frac_ancestor_test": _f(np.mean([x["a_split"] == "test" for x in L]), 3),
            "hybrid": boot_mean(dh, grp, boot, seed),
            "scale": scale[k],
            "recalibrated": boot_mean(lpu - np.array([x["lpg"][si] for x in L]), grp, boot, seed),
            "all_frozen": boot_mean(lpu - np.array([x["lp_all"] for x in L]), grp, boot, seed),
            "d_capture10": _f(cap(rq_u) - cap(rq_h), 4),
            "d_rank_quantile": _f(np.mean(rq_h - rq_u), 5),
        }
        idx2 = [t for t, r in enumerate(recs) if r is not None and k in r["lags"]
                and r["lags"][k]["a_split"] == "test"]
        d2 = [recs[t]["lp_upd"] - recs[t]["lags"][k]["lpg"][i1] for t in idx2]
        row["test_ancestor"] = {**boot_mean(d2, [events[t]["group"] for t in idx2], boot, seed),
                                "path_mean": _f(np.mean([recs[t]["lags"][k]["path"] for t in idx2]), 2)
                                if idx2 else None}
        strata = {}
        for name, lab in (("proximity", lambda t, x: x["prox"]), ("ancestor_split", lambda t, x: x["a_split"]),
                          ("pathway", lambda t, x: events[t]["pathway"])):
            labs = np.array([lab(t, x) for t, x in zip(idx, L)], dtype=object)
            strata[name] = {str(v): {"n": int((labs == v).sum()), "mean": _f(dh[labs == v].mean())}
                            for v in sorted(set(labs.tolist())) if (labs == v).sum() >= 20}
        row["strata"] = strata
        rows.append(row)
    return {"n_events": sum(r is not None for r in recs), "n_nested": len(nested), "scales": SCALES,
            "n_train_events": sum(r is not None for r in train_recs), "rows": rows}


# ---------------------------------------------------------------------------------------------- stage C / D

def flat_changes(tree):
    """Every AA change on the tree, in pre-order of the branch's child node: (node, column, from, to) arrays,
    from/to as AA indices (-1 if non-canonical). Changes below node i are the contiguous slice whose node lies
    in (i, end[i]]."""
    node, col, frm, to = [], [], [], []
    for i, mm in enumerate(tree.muts):
        for c, f, t in mm:
            node.append(i)
            col.append(c)
            frm.append(AA_IDX.get(f, -1))
            to.append(AA_IDX.get(t, -1))
    return (np.asarray(node, dtype=np.int64), np.asarray(col, dtype=np.int64),
            np.asarray(frm, dtype=np.int64), np.asarray(to, dtype=np.int64))


def _below(F, tree, i):
    """Slice of the flat changes on branches strictly below node i."""
    return slice(int(np.searchsorted(F[0], i + 1, "left")), int(np.searchsorted(F[0], tree.end[i], "right")))


def branch_pool(tabs, p, c, conf):
    """Recompute a single-AA branch's shift and its accessible pool: (U, D, gP, gC, RC, ri, va, mt)."""
    P, RP, C, RC = tabs.T(p), tabs.R(p), tabs.T(c), tabs.R(c)
    U, D, gP, gC = shift_matrix(P, RP, C, RC, conf, tabs.kappa)
    ri, va, mt = accessible(U, tabs.K(c), tabs.K(p))
    return U, D, gP, gC, RC, ri, va, mt


def later_evolution(tree, tabs, rows, conf, mu_c, boot, seed):
    """DeltaI_j: every later AA change (col, r_c -> v) in c's subtree at an unchanged column, scored on c's
    accessible pool under c's (updated) vs p's (frozen) preferences. Probabilities are summed over the
    nucleotide routes to the same amino acid (the tree records amino-acid changes). Fills n_later /
    dI_later into ``rows``."""
    F = flat_changes(tree)
    acc = {"test": [], "train": []}
    for r in rows:
        r["n_later"], r["n_later_all"], r["dI_later"] = None, None, None
        if not (r["internal"] and r["confident"]) or r["child_id"] not in mu_c:
            continue
        p, c = r["_p"], r["_c"]
        U, _D, gP, gC, RC, ri, va, mt = branch_pool(tabs, p, c, conf)
        if not ri.size:
            continue
        logmu = np.log(mu_c[r["child_id"]][mt])
        pu = np.zeros((N_SITES, 20))
        pf = np.zeros((N_SITES, 20))
        np.add.at(pu, (U[ri], va), np.exp(pool_logp(logmu, gC[ri, va])))
        np.add.at(pf, (U[ri], va), np.exp(pool_logp(logmu, gP[ri, va])))
        sl = _below(F, tree, c)
        node, col, frm, to = (x[sl] for x in F)
        hit = (to >= 0) & (frm == RC[col])
        hit &= pu[col, np.maximum(to, 0)] > 0
        d = np.log(pu[col[hit], to[hit]]) - np.log(pf[col[hit], to[hit]])
        hz = tree.depth[tree.parent[node[hit]]] - tree.depth[c]
        r["n_later"], r["n_later_all"] = int(hit.sum()), int(node.size)
        r["dI_later"] = _f(d.mean(), 5) if d.size else None
        split = "test" if r["split"] == "test" else "train"
        acc[split].append((d, hz, r["group"], r))
    out = {}
    for split, items in acc.items():
        if not items:
            continue
        d = np.concatenate([x[0] for x in items])
        hz = np.concatenate([x[1] for x in items])
        grp = np.concatenate([[x[2]] * len(x[0]) for x in items]) if d.size else np.zeros(0, dtype=object)
        br = [x[3] for x in items if x[3]["n_later"]]
        res = {"overall": boot_mean(d, grp, boot, seed), "n_branches": len(items),
               "n_branches_with_later": len(br),
               "retained_frac": _f(sum(x[3]["n_later"] for x in items)
                                   / max(1, sum(x[3]["n_later_all"] for x in items)), 4),
               "per_branch": quantiles([x["dI_later"] for x in br]),
               "spearman_rms": _f(spearman(np.array([x["rms_all"] for x in br]),
                                           np.array([x["dI_later"] for x in br])), 4)}
        res["by_horizon"] = []
        for lo, hi in HORIZONS:
            m = (hz >= lo) & (hz <= hi)
            res["by_horizon"].append({"h_lo": lo, "h_hi": None if not math.isfinite(hi) else hi,
                                      **boot_mean(d[m], grp[m], boot, seed)})
        out[split] = res
    return out


def cases(tree, tabs, rows, conf, dist, tipres, recur):
    """Prespecified heatmap cases (selection never looks at outcomes): among confident, held-out, internal
    single-AA branches with >= CASE_MIN_TIPS descendant tips, the N_CASES largest rms_all from distinct
    families, plus the median-rms_all branch as a typical case. Per case, the CASE_ROWS most-reshaped
    unchanged sites x 20 AA: shift, parent / child gamma, accessibility, 3D distance to j, the child-subtree
    tip concordance, and later occurrences of each (col, r -> v) in the child's subtree vs the sister lineage."""
    F = flat_changes(tree)
    elig = [r for r in rows if r["confident"] and r["internal"] and r["split"] == "test"
            and r["n_tips"] >= CASE_MIN_TIPS and r["rms_all"] is not None]
    allc = np.array([r["rms_all"] for r in rows if r["confident"] and r["rms_all"] is not None])
    elig.sort(key=lambda r: -r["rms_all"])
    picks, seen = [], set()
    for r in elig:
        if r["group"] not in seen:
            picks.append((r, "top"))
            seen.add(r["group"])
        if len(picks) == N_CASES:
            break
    if elig:
        med = float(np.median([r["rms_all"] for r in elig]))
        typical = min((r for r in elig if all(r is not q for q, _ in picks)),
                      key=lambda r: abs(r["rms_all"] - med), default=None)
        if typical is not None:
            picks.append((typical, "typical"))
    rec = {(d["col"], d["from"], d["to"]): d for d in recur.get("identities", [])}
    out = []
    for r, kind in picks:
        p, c, j = r["_p"], r["_c"], r["_j"]
        U, D, gP, gC, RC, ri, va, _mt = branch_pool(tabs, p, c, conf)
        _srms, smax = site_stats(D)
        order = np.argsort(-smax)[:CASE_ROWS]
        accm = np.zeros((U.size, 20), dtype=bool)
        accm[ri, va] = True
        sub = np.zeros((N_SITES, 20), dtype=np.int64)
        sis = np.zeros((N_SITES, 20), dtype=np.int64)
        for counts, sls in ((sub, [_below(F, tree, c)]),
                            (sis, [slice(_below(F, tree, p).start, int(np.searchsorted(F[0], c, "left"))),
                                   slice(_below(F, tree, c).stop, _below(F, tree, p).stop)])):
            for sl in sls:
                node, col, frm, to = (x[sl] for x in F)
                ok = (to >= 0) & (frm == RC[col])
                np.add.at(counts, (col[ok], to[ok]), 1)
        lo_c, hi_c = tree.tip_rows(c)
        crow = []
        for t in order:
            i = int(U[t])
            crow.append({
                "col": i + 1, "ref": AA[RC[i]], "dist": _f(dist[j, i], 2),
                "tip_conc": _f(concordance(tipres, [(lo_c, hi_c)], i, int(RC[i])), 3),
                "delta": [_f(x, 3) for x in D[t]], "g_parent": [_f(x, 3) for x in gP[t]],
                "g_child": [_f(x, 3) for x in gC[t]], "accessible": accm[t].tolist(),
                "later_sub": sub[i].tolist(), "later_sis": sis[i].tolist(),
            })
        rr = rec.get((r["col"], r["from"], r["to"]))
        out.append({
            "child_id": r["child_id"], "kind": kind, "label": f"{r['from']}{r['col']}{r['to']}",
            "col": r["col"], "from": r["from"], "to": r["to"], "clade": r["clade"], "pathway": r["pathway"],
            "group": r["group"], "n_tips": r["n_tips"], "support": r["support"], "f_desc": r["f_desc"],
            "f_sis": r["f_sis"], "rms_all": r["rms_all"], "n_reshaped": r["n_reshaped"],
            "rms_pct": _f((allc < r["rms_all"]).mean() * 100, 1) if allc.size else None,
            "n_later": r.get("n_later"), "dI_later": r.get("dI_later"),
            "recurrence": None if rr is None else {"n_occ": rr["n_occ"], "within_corr": rr["within_corr"],
                                                   "null_corr": rr["null_corr"]},
            "rows": crow,
        })
    return out


# ---------------------------------------------------------------------------------------------- run

_TSV_FIELDS = ["child_id", "parent_id", "col", "from", "to", "split", "internal", "confident", "support",
               "f_desc", "f_sis", "n_tips", "group", "clade", "pathway", "n_syn", "n_U", "rms_all", "rms_acc",
               "n_reshaped", "n_sign_flip", "spearman", "top10_turnover", "frac_local", "frac_contact",
               "c4_state", "n_later", "n_later_all", "dI_later", "partners"]


def summarize_a(nodes, rows):
    """Distribution summaries of the branch shifts: every branch by its number of AA changes (endpoint
    comparison), and single-AA branches by confidence and split."""
    by_n = {}
    for rec in nodes.values():
        n = rec["n_aa"]
        b = str(n) if n <= 3 else ("4-7" if n <= 7 else "8+")
        by_n.setdefault(b, []).append(rec["shift_rms"])
    fields = ("rms_all", "rms_acc", "n_reshaped", "n_sign_flip", "spearman", "top10_turnover",
              "frac_local", "frac_contact")

    def stats(rs):
        return {"n": len(rs), **{f: quantiles([r[f] for r in rs]) for f in fields}}
    conf = [r for r in rows if r["confident"]]
    return {
        "n_branches": len(nodes),
        "shift_rms_by_n_aa": {b: quantiles(v) for b, v in sorted(by_n.items())},
        "single_aa": {"all": stats(rows), "confident": stats(conf),
                      "confident_internal_test": stats([r for r in conf if r["internal"] and r["split"] == "test"]),
                      "confident_internal_train": stats([r for r in conf if r["internal"] and r["split"] != "test"])},
    }


def run(args):
    dump = Dump(args.dump)
    tree = Tree(args.auspice)
    tabs = Tables(dump, tree)
    print(f"dump: nodes={dump.N} kappa={dump.kappa:.6f}; tree: nodes={tree.n} "
          f"(scored {int((tabs.di >= 0).sum())})", flush=True)
    keep_cols, _present = confident_columns(dump, args.conf_frac)
    conf = np.zeros(N_SITES, dtype=bool)
    conf[keep_cols] = True
    z = np.load(args.structure, allow_pickle=False)
    dist = z["dist"].astype(np.float64)
    smeta = json.loads(str(z["meta"]))
    print(f"confident columns: {conf.sum()}; structure: {smeta['pdb']} resolved {smeta['n_resolved_columns']} "
          f"(identity vs spinach {smeta['identity_vs_spinach']})", flush=True)
    tipres = tip_residues(tree, tabs)
    rng = np.random.default_rng(args.seed)

    # --- A: branch shifts (+ the recurrent identities' shift vectors, capped per identity) ---
    ids = {}
    for i in range(1, tree.n):
        if tree.naa[i] == 1:
            ids.setdefault(tree.muts[i][0], []).append(i)
    keep_ident = {}
    for key, mem in ids.items():
        if len(mem) >= 3:
            if len(mem) > args.max_ident:
                mem = rng.choice(mem, args.max_ident, replace=False).tolist()
            keep_ident[key] = set(mem)
    print(f"A: branch shifts ({len(keep_ident)} recurrent identities with >= 3 single-AA branches) ...", flush=True)
    nodes, rows, decay_items, store = stage_a(tree, tabs, conf, dist, tipres, keep_ident)
    n_conf = sum(r["confident"] for r in rows)
    print(f"   branches={len(nodes)} single-AA={len(rows)} confident={n_conf}", flush=True)
    decay = distance_decay(decay_items, dist, args.seed)
    recur = recurrence(store, rows, tree, keep_cols, args.seed, args.boot)
    del store
    print(f"   distance decay over {decay['n_branches']} branches; shares obs {decay['shares']['obs']} "
          f"null {decay['shares']['null']}", flush=True)
    print(f"   recurrence: {recur['n_identities']} identities, within corr {recur['within_corr']} vs "
          f"distance-matched null {recur['null_corr']}", flush=True)

    # --- B: events (analysis 1's held-out nonsyn events, in strat.json order) + a train recalibration sample ---
    records = read_corpus(args.corpus)
    srows = json.loads(pathlib.Path(args.strat).read_text())["rows"]
    test = [rec for rec in records if rec[3] == "test"]
    if len(test) != len(srows):
        sys.exit(f"effect_shifts: strat rows ({len(srows)}) != corpus test records ({len(test)})")
    events, mismatch = [], 0
    for (pid, cid, sub, _split, orf), row in zip(test, srows):
        if row.get("ig_ns") is None:
            continue
        d, ci = tree.index[pid], tree.index[cid]
        mismatch += tabs.orf_nt(d) != orf
        events.append({"d": d, "pid": pid, "sub": sub, "group": tree.group(ci), "pathway": tree.pathway[ci],
                       "ig_ns": row["ig_ns"]})
    if mismatch:
        sys.exit(f"effect_shifts: {mismatch} test parents' dump ORF != corpus orf_nt")
    train = [rec for rec in records if rec[3] == "train"]
    train_events = []
    for t in rng.permutation(len(train)):
        pid, _cid, sub, _s, _o = train[t]
        d = tree.index[pid]
        if event_pool(tabs, d, sub) is not None:
            train_events.append({"d": d, "pid": pid, "sub": sub})
        if len(train_events) == args.n_recal:
            break
    del records

    # mu: the frozen model's DNA-only MuHead (MPS on the laptop, else CPU) on every parent / child ORF the stages score
    head, kappa_w = load_mu_head(args.weights)
    if abs(kappa_w - dump.kappa) > 1e-4:
        sys.exit(f"effect_shifts: weights kappa {kappa_w} != dump kappa {dump.kappa}")
    orfs = {ev["pid"]: tabs.orf_nt(ev["d"]) for ev in events + train_events}
    orfs.update({r["child_id"]: tabs.orf_nt(r["_c"]) for r in rows if r["internal"] and r["confident"]})
    print(f"B/C: contextual mu for {len(orfs)} ORFs (MuHead, {torch_device().type}) ...", flush=True)
    mu = compute_mu(head, orfs)

    print(f"B: scoring {len(events)} test events x {len(LAGS) + 1} ancestors "
          f"(+ {len(train_events)} train events for the temperature fit) ...", flush=True)
    recs = score_events(tree, tabs, events, mu, dist)
    err = np.array([r["ig_upd"] - ev["ig_ns"] for r, ev in zip(recs, events) if r is not None])
    anchor = float(np.mean([r["ig_upd"] for r in recs if r is not None]))
    print(f"   anchor: updated nonsyn IG {anchor:+.4f} over {err.size} events; vs strat.json "
          f"mean err={err.mean():+.2e} mean|err|={np.abs(err).mean():.2e} max|err|={np.abs(err).max():.3f}", flush=True)
    # The mean must reproduce (it is the +2.40 anchor); per event the fp16 dump leaves ~1e-2 nats of noise.
    if err.size != len(events) or abs(err.mean()) > 1e-3 or np.abs(err).max() > 0.25:
        sys.exit("effect_shifts: the dump does not reproduce the committed strat.json ig_ns")
    train_recs = score_events(tree, tabs, train_events, mu, dist)
    lag = lag_curve(events, recs, train_recs, args.boot, args.seed)
    for row in lag["rows"]:
        h, rc, ta = row["hybrid"], row["recalibrated"], row["test_ancestor"]
        print(f"   k={row['k']:>4} path={row['path_mean']:6.1f} n={row['n']} anc={row['n_ancestors']:5d}  "
              f"dI_bg={h['mean']:+.4f} [{h['lo']:+.4f},{h['hi']:+.4f}]  recal(s={row['scale']})={rc['mean']:+.4f}  "
              f"all-frozen={row['all_frozen']['mean']:+.4f}  test-anc n={ta['n']} {ta['mean']}", flush=True)

    # --- C / D ---
    print("C: later evolution under updated vs frozen preferences ...", flush=True)
    later = later_evolution(tree, tabs, rows, conf, mu, args.boot, args.seed)
    for split, res in later.items():
        o = res["overall"]
        print(f"   {split}: dI_j={o['mean']} [{o['lo']},{o['hi']}] over {o['n']} later changes on "
              f"{res['n_branches_with_later']}/{res['n_branches']} branches; spearman(rms, dI)={res['spearman_rms']}",
              flush=True)
    case_list = cases(tree, tabs, rows, conf, dist, tipres, recur)
    print(f"D: {len(case_list)} cases: {[c['label'] for c in case_list]}", flush=True)

    # --- emit ---
    sample = dump.aa_logp[:: max(1, dump.aa_logp.shape[0] // 200000)].astype(np.float16)
    floor = dump.kappa * math.sqrt(2 * float(np.mean(np.spacing(sample).astype(np.float64) ** 2)) / 12)
    out = {
        "_meta": {
            "kappa": dump.kappa, "n_confident_columns": int(conf.sum()), "drift": DRIFT, "local": LOCAL,
            "contact_A": CONTACT, "dist_edges": [e if math.isfinite(e) else None for e in DIST_EDGES],
            "lags": list(LAGS), "horizons": [[lo, hi if math.isfinite(hi) else None] for lo, hi in HORIZONS],
            "confident_branch": {"tip_concordance": CONF_TIP, "support": CONF_SUPPORT},
            "fp16_floor": _f(floor, 5), "seed": args.seed, "boot": args.boot, "n_recal": args.n_recal,
            "groups": "bootstrap clusters: a tip's family; an internal node's majority descendant-tip family",
            "anchor": {"nonsyn_ig": _f(anchor, 4), "n": int(err.size), "mean_err": _f(err.mean(), 6),
                       "mean_abs_err": _f(np.abs(err).mean(), 6),
                       "max_abs_err": _f(np.abs(err).max(), 4)},
            "structure": smeta, "dump": dump.meta,
        },
        "summary": summarize_a(nodes, rows),
        "distance_decay": decay, "recurrent": recur, "lag_curve": lag, "later_evolution": later,
        "cases": case_list, "nodes": nodes,
    }
    od = pathlib.Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "effect_shifts.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    with open(od / "effect_shifts.branches.tsv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=_TSV_FIELDS, delimiter="\t", extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in _TSV_FIELDS})
    print(f"WROTE {od / 'effect_shifts.json'} and {od / 'effect_shifts.branches.tsv'} ({len(rows)} rows)", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- self-test

def self_test(_args):
    """Estimator checks on a toy landscape (no dump needed)."""
    rng = np.random.default_rng(0)
    kappa = 0.9
    conf = np.zeros(N_SITES, dtype=bool)
    conf[:6] = True
    beta = rng.normal(0, 2, (6, 20))

    def table(seq, coupling=0.0, u=None):
        """Wildtype-marginal-style table: site i's row is beta_i (+ coupling*u at site 3 when site 1 is 'W')."""
        T = np.full((N_SITES, 20), np.nan, dtype=np.float32)
        R = np.full(N_SITES, -1, dtype=np.int64)
        for i, a in enumerate(seq):
            row = beta[i].copy()
            if i == 3 and seq[1] == "W" and u is not None:
                row = row + coupling * u
            T[i] = row - np.log(np.exp(row).sum())
            R[i] = AA_IDX[a]
        return T, R

    par, chi = "ACDEFG", "AWDEFG"                                         # one change: site 1, C -> W
    u = rng.normal(0, 3, 20)

    # 1. additive landscape: every shift is exactly 0, and the hybrid freeze changes nothing
    P, RP = table(par)
    C, RC = table(chi)
    U, D, gP, gC = shift_matrix(P, RP, C, RC, conf, kappa)
    assert 1 not in set(U.tolist()), "the changed site must be excluded from U"
    assert np.all(D == 0), "additive landscape must give zero shift"
    cols = np.repeat(np.arange(6), 19)
    var = np.array([v for i in range(6) for v in range(20) if v != RC[i]])
    logmu = rng.normal(0, 0.3, cols.size)
    g_upd, same, g_a, g_all = frozen_gammas(C, RC, P, RP, cols, var, kappa)
    g_h = np.where(same, g_a, g_upd)
    assert np.array_equal(pool_logp(logmu, g_upd), pool_logp(logmu, g_h)), "additive: hybrid must equal updated"

    # 2. planted coupling: the shift appears at site 3 only and equals kappa*(u_v - u_r)
    C2, RC2 = table(chi, coupling=1.0, u=u)
    U, D, gP, gC = shift_matrix(P, RP, C2, RC2, conf, kappa)
    srms, smax = site_stats(D)
    row3 = int(np.where(U == 3)[0][0])
    assert np.allclose(D[row3], kappa * (u - u[RP[3]]), atol=1e-4), "planted shift not recovered at site 3"
    assert np.all(srms[np.arange(U.size) != row3] < 1e-5), "shift leaked to unplanted sites"
    flips = int(((np.abs(gP[row3]) > DRIFT) & (np.abs(gC[row3]) > DRIFT) & (np.sign(gP[row3]) != np.sign(gC[row3]))).sum())

    # 3. later evolution: outcomes drawn from the updated law score better under it than under the frozen one
    g_upd2, same2, g_a2, _ = frozen_gammas(C2, RC2, P, RP, cols, var, kappa)
    lp_u = pool_logp(logmu, g_upd2)
    lp_f = pool_logp(logmu, np.where(same2, g_a2, g_upd2))
    draws = rng.choice(lp_u.size, 4000, p=np.exp(lp_u))
    gain = float((lp_u[draws] - lp_f[draws]).mean())
    assert gain > 0, f"updated preferences should predict their own draws better (gain {gain})"

    # 4. accessible candidates: AAA (Lys) has 7 nonsyn non-stop neighbors, two of them to Asn
    aaa = 0
    nb = NB_AA[aaa][NB_AA[aaa] >= 0]
    assert nb.size == 7 and int((nb == AA_IDX["N"]).sum()) == 2, f"AAA neighbors wrong: {nb}"

    # 5. tree helpers on a toy Auspice tree: root -> A (2 AA) -> {A1 (1 AA, tip), A2 (tip)}; root -> B (tip)
    import tempfile
    toy = {"tree": {"node_attrs": {"node_id": {"value": "r"}}, "children": [
        {"node_attrs": {"node_id": {"value": "A"}}, "branch_attrs": {"mutations": {"rbcL": ["A2C", "D5E"]}},
         "children": [
             {"node_attrs": {"node_id": {"value": "A1"}, "family": {"value": "F1"}},
              "branch_attrs": {"mutations": {"rbcL": ["G9S"]}}},
             {"node_attrs": {"node_id": {"value": "A2"}, "family": {"value": "F1"}}}]},
        {"node_attrs": {"node_id": {"value": "B"}, "family": {"value": "F2"}}}]}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(toy, fh)
    t = Tree(fh.name)
    pathlib.Path(fh.name).unlink()
    a1, a, r = t.index["A1"], t.index["A"], t.index["r"]
    anc = t.ancestors_by_lag(a1, (1, 2, 4))
    assert anc[1] == (a, 1) and anc[2] == (r, 3) and 4 not in anc and anc["root"] == (r, 3), anc
    assert t.end[a] == t.index["A2"] and t.n_tips(a) == 2 and t.group(a) == "F1", "subtree/group wrong"
    F = flat_changes(t)
    assert F[0][_below(F, t, r)].tolist() == [a, a, a1], "changes below root wrong"
    print(f"self-test PASS  additive shift == 0 and hybrid == updated exactly; planted shift recovered at site 3 "
          f"only ({flips} sign flips); later-evolution gain {gain:+.3f} > 0; codon neighbors and tree helpers ok")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="stages A-D -> effect_shifts.json + effect_shifts.branches.tsv")
    r.add_argument("--dump", required=True, help="logp.npz from scripts/dump_logp.py")
    r.add_argument("--auspice", required=True, help="rbcL.auspice.json")
    r.add_argument("--corpus", required=True, help="substitutions.jsonl.zst (analysis 1's capped corpus)")
    r.add_argument("--weights", required=True, help="model.safetensors (the MuHead for mu)")
    r.add_argument("--strat", required=True, help="source-data/fitness-effects/strat.json (the anchor)")
    r.add_argument("--structure", required=True, help="8ruc_min_dist.npz (structure_distances.py)")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--conf-frac", type=float, default=0.99, help="confident column: non-gap in >= this frac of nodes")
    r.add_argument("--max-ident", type=int, default=30, help="shift vectors kept per recurrent identity")
    r.add_argument("--n-recal", type=int, default=5000, help="train events for the temperature recalibration")
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)
    t = sub.add_parser("self-test")
    t.set_defaults(func=self_test)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
