#!/usr/bin/env python3
"""Adaptation vs relaxed constraint in rbcL after C4 (and CAM) origins: mutation-selection tests on the model's
own landscape.

The model behind gamma is a mutation-selection model. Training is a softmax over every single-nt candidate m of a
parent, with logit log mu(m) + log phi(gamma(m)), where phi(g) = g / (1 - exp(-g)). Synonymous candidates
(gamma = 0) anchor the neutral rate. This script asks whether C4 lineages depart from that landscape, and how,
against matched C3 placebos:

  1. shape   Conditional on each branch's nonsynonymous count: p(c) ~ mu_c * g(gamma_c) over the nonsynonymous
             candidates, with g = (1 - eps) * phi(k * gamma) + eps. Fitted separately for (i) active-site residues
             and (ii) the rest. k < 1 flattens the Kimura curve (weaker purifying selection); eps is a flat floor.
  2. rate    The nonsyn/syn split of each branch under the reference landscape gives A, an omega*-like ratio of
             observed to expected nonsynonymous fixations. Reported by window and by synonymous time since origin.
  3. sites   Convergent states (S) are taken out of 1-2 and modelled gamma-free: gains and losses per unit neutral
             opportunity, where opportunity is the sum over branches of n_syn * mu(moves) / sum mu(syn).
             1 = neutral. Adaptation predicts omega_gain > 1 and omega_loss < 1; relaxed constraint predicts both
             near 1.

Also computed:
- a single-state MK-style split of losses (terminal vs internal);
- an alpha decomposition (S vs non-S);
- a hitchhiking check;
- a heterotroph positive control for relaxation;
- per-family estimates and C3 reference spreads;
- a power simulation.

Inference is C4 (or CAM, heterotroph) minus matched placebo, with a hierarchical bootstrap (families -> origins).
There are no likelihood-ratio tests (clade structure).

Usage:
    selection_shift.py run --auspice <auspice.json> --corpus <scoring.jsonl.zst> --gamma <substitution_gamma.json>
        --candidates <candidates.npz> --mu <mu.json> --out <selection.json>
    selection_shift.py self-test

numpy + scipy + zstandard. It reads the GPU candidate dump (gitignored), so run it where the dump is, not as a
laptop Snakemake target.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import pathlib
import sys
import time

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pathway_transition as pt  # noqa: E402

MUT_ORDER = ("AC", "AG", "AT", "CA", "CG", "CT", "GA", "GC", "GT", "TA", "TC", "TG")   # manifold genetic_code
_B, _AAS = "TCAG", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODE = {a + b + c: _AAS[i] for i, (a, b, c) in enumerate((a, b, c) for a in _B for b in _B for c in _B)}
MAX_SUBS = 10          # the training cap: the parent landscape is held fixed along a short branch
END_MASK = 5           # codons masked at each ORF end on terminal branches (partial / low-quality sequence ends)
GAP = ord("-")

# Site class (i), the active-site region, in alignment columns (= spinach numbering through 468):
# - residues with any atom within 10 A of CABP in spinach Rubisco 8RUC. This uses the L8S8 assembly built from
#   the BIOMT records, so the partner subunit's N-terminal domain (60, 65, 66, 123, ...) is included.
# - loop 6 (328-338) and the C-terminal tail (>= 463).
ACTIVE_SITE_10A = (
    20, 56, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 118, 119, 121, 122, 123, 124, 125, 126, 127, 128, 171,
    172, 173, 174, 175, 176, 177, 178, 185, 200, 201, 202, 203, 204, 205, 206, 239, 241, 266, 268, 269, 270, 292,
    293, 294, 295, 296, 297, 298, 299, 302, 303, 311, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337,
    342, 345, 376, 377, 378, 379, 380, 381, 382, 383, 386, 394, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408,
    420, 462, 467)
LOOP6, CTAIL_FROM = range(328, 339), 463
# Heterotrophic lineages (positive control for relaxation): genus, or (genus, epithet) where the genus is mixed.
HETEROTROPHS = (("Cuscuta", None), ("Aphyllon", None), ("Orobanche", None), ("Lathraea", None),
                ("Corallorhiza", None), ("Neottia", "nidus-avis"), ("Aneura", "mirabilis"))
# The fine gamma grid for the normalizers: 0.2-wide over [-20, 30], where phi changes fast, and 1-wide in the tails.
EDGES = np.unique(np.concatenate([np.arange(-40.0, -20.0, 1.0), np.arange(-20.0, 30.0, 0.2),
                                  np.arange(30.0, 61.0, 1.0)]).round(6))
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
NB = CENTERS.size
DISPLAY = np.array([-np.inf, -10, -7, -5, -3, -2, -1, 0, 1, 2, 4, 7, 12, np.inf])   # O/E display bins
DISPLAY_OF_FINE = np.searchsorted(DISPLAY, CENTERS, side="right") - 1


def class_i_mask(max_col=2000):
    m = np.zeros(max_col + 1, dtype=bool)
    m[list(ACTIVE_SITE_10A)] = True
    m[list(LOOP6)] = True
    m[CTAIL_FROM:] = True
    return m


def fine_bin(g):
    return np.clip(np.searchsorted(EDGES, g, side="right") - 1, 0, NB - 1)


# ---------------------------------------------------------------- the readout ---------------------------------

def logphi(x):
    """log phi(x) = log(x / (1 - e^-x)), stable at 0 and in both tails."""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    pos, neg = x > 1e-8, x < -1e-8
    out[pos] = np.log(x[pos]) - np.log(-np.expm1(-x[pos]))
    y = -x[neg]                                                 # x < 0: phi = y / (e^y - 1), y > 0
    out[neg] = np.log(y) - (y + np.log(-np.expm1(-y)))
    return out


def logg(gamma, k, eps):
    """log g(gamma) with g = (1 - eps) * phi(k * gamma) + eps."""
    lp = logphi(k * np.asarray(gamma, dtype=float))
    if eps <= 0:
        return lp
    return np.logaddexp(math.log1p(-eps) + lp, math.log(eps))


# ---------------------------------------------------------------- candidates ----------------------------------

def _neighbour_table():
    """For each ACGT codon: its 9 single-nt neighbours in manifold's grid order (codon position, then alt base in
    ACGT order), as (codon position, alt aa byte, mutation type index, role). Role: 1 nonsyn, 0 syn, -1 nonsense."""
    tab = {}
    for cod, ref in CODE.items():
        rows = []
        for p in range(3):
            for a in "ACGT":
                if a == cod[p]:
                    continue
                aa = CODE[cod[:p] + a + cod[p + 1:]]
                role = -1 if aa == "*" else (0 if aa == ref else 1)
                rows.append((p, ord(aa), MUT_ORDER.index(cod[p] + a), role))
        tab[cod] = np.array(rows, dtype=np.int16)
    return tab


NEIGHBOURS = _neighbour_table()


def enumerate_candidates(orf):
    """Every single-nt candidate of an ORF in manifold's enumerate_nt_candidates order. Codons with a non-ACGT
    base give none. Returns residue, codon position, alt aa byte, mutation type and role arrays, plus base[r] =
    the index of residue r's first candidate (-1 if it has none)."""
    L = len(orf) // 3
    blocks, res, base = [], [], np.full(L, -1, dtype=np.int64)
    n = 0
    for r in range(L):
        t = NEIGHBOURS.get(orf[3 * r:3 * r + 3])
        if t is None:
            continue
        base[r] = n
        blocks.append(t)
        res.append(r)
        n += 9
    T = np.concatenate(blocks) if blocks else np.zeros((0, 4), dtype=np.int16)
    return {"res": np.repeat(np.asarray(res, dtype=np.int64), 9), "cpos": T[:, 0], "alt": T[:, 1].astype(np.uint8),
            "mut": T[:, 2], "role": T[:, 3], "base": base}


def aligned_sequences(tree, nodes):
    """Gapped aa sequence (uint8, alignment coordinates) of each requested node, built top-down once."""
    need = {int(i) for i in nodes}
    keep = np.zeros(tree.n, dtype=bool)
    for i in need:
        while i >= 0 and not keep[i]:
            keep[i] = True
            i = int(tree.parent[i])
    root = np.frombuffer(tree.root_aa.encode(), dtype=np.uint8).copy()
    seq, out = {}, {}
    for i in range(tree.n):                                    # preorder: parents first
        if not keep[i]:
            continue
        p = int(tree.parent[i])
        s = root.copy() if p < 0 else seq[p].copy()
        for a, c, b in tree.muts[i]:
            s[c - 1] = ord(b)
        seq[i] = s
        if i in need:
            out[i] = s
    return out


def read_orfs(corpus_path):
    import zstandard
    orfs = {}
    with open(corpus_path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh)):
            if line.strip():
                r = json.loads(line)
                orfs.setdefault(r["parent_id"], r["orf_nt"])
    return orfs


# ---------------------------------------------------------------- the branch table ----------------------------

class Branches:
    """One pass over the parents of every branch with a substitution. Branches with more than MAX_SUBS are flagged
    `long`: the shape fit uses short branches only (the parent landscape held fixed), while the rate and the
    convergent-state tests also use the long ones, where early post-origin change concentrates.

    Each parent's candidates are enumerated and asserted against the GPU dump, then given their gamma (dump), mu
    (MuHead dump) and alignment column. Per parent it stores the mu-weighted nonsynonymous gamma histogram on the
    fine grid by site class, and the mu-weighted synonymous total. S columns are excluded from both.

    Per branch (a "slot") it stores:
    - the observed non-S synonymous and nonsynonymous changes;
    - exact corrections for its masked codons: codons hit twice on the branch, and end codons on terminal branches;
    - the S-state opportunities and events for part 3.
    """

    def __init__(self, tree, corpus, cand_path, mu_path, orfs, s_cols, panel):
        t0 = time.time()
        self.tree, self.panel = tree, list(panel)
        cls_i = class_i_mask()
        s_mask = np.zeros(cls_i.size, dtype=bool)
        s_mask[list(s_cols)] = True
        recs = np.argsort(corpus.child, kind="stable")
        child = corpus.child[recs]
        cut = np.nonzero(np.diff(child))[0] + 1
        groups = np.split(recs, cut)
        self.node = np.array([int(corpus.child[g[0]]) for g in groups], dtype=np.int64)
        S = len(groups)
        parent_node = tree.parent[self.node]
        self.terminal = tree.is_tip[self.node]
        self.long = np.array([corpus.nbs[g[0]] > MAX_SUBS for g in groups])
        self.slot_of = {int(v): j for j, v in enumerate(self.node)}
        uparents, self.pi = np.unique(parent_node, return_inverse=True)
        self.parents = uparents
        P = len(uparents)
        d = np.load(cand_path)
        off, G, POS, VAR = d["offsets"], d["gamma"], d["pos"], d["var"]
        row_of = dict(zip(d["pid"].tolist(), d["row"].tolist()))
        muj = json.load(open(mu_path))
        assert tuple(muj["_meta"]["mut_order"]) == MUT_ORDER, "mu.json mutation order differs from MUT_ORDER"
        mu_of = muj["mu"]
        aln = aligned_sequences(tree, uparents)
        states = tree.state_at(sorted({c for c, _ in self.panel}))

        self.Hn = np.zeros((P, 2, NB), dtype=np.float32)        # parent: sum mu over non-S nonsyn by class x bin
        self.Ssyn_p = np.zeros(P)                               # parent: sum mu over non-S syn
        self.n_ns = np.zeros(S, dtype=np.int64)
        self.n_syn = np.zeros(S, dtype=np.int64)
        self.corr_syn = np.zeros(S)
        obs, corr = [], []                                      # rows (slot, gamma, mu, class)
        K = len(self.panel)
        self.Mg = np.zeros((S, K), dtype=np.float32)            # gain opportunity: sum mu(moves -> state)
        self.Ml = np.zeros((S, K), dtype=np.float32)            # loss opportunity: sum mu(nonsyn moves away)
        self.ev = np.zeros((S, K), dtype=np.int8)               # 1 gain, -1 loss, 2 event excluded (masked codon)
        self.skipped = collections.Counter()
        slots_of_parent = collections.defaultdict(list)
        for j in range(S):
            slots_of_parent[int(self.pi[j])].append(j)
        for q, pnode in enumerate(uparents):
            pid = tree.node_id[pnode]
            row = row_of.get(pid)
            orf = orfs.get(pid)
            if row is None or orf is None or pid not in mu_of:
                self.skipped["parent missing from dump/corpus/mu"] += 1
                continue
            E = enumerate_candidates(orf)
            role = E["role"]
            ns = role == 1
            a, b = int(off[row]), int(off[row + 1])
            if b - a != ns.sum() or not (np.array_equal(POS[a:b], E["res"][ns]) and np.array_equal(VAR[a:b], E["alt"][ns])):
                raise SystemExit(f"candidate enumeration does not match the dump for parent {pid}")
            gam = np.zeros(role.size)
            gam[ns] = G[a:b].astype(np.float64)
            mu = np.asarray(mu_of[pid])[E["mut"]]
            s = aln[int(pnode)]
            cols = np.nonzero(s != GAP)[0] + 1
            L = E["base"].size
            if cols.size not in (L, L - 1):                         # L - 1: the ORF keeps its stop codon
                self.skipped["residue/column length mismatch"] += 1
                continue
            col_of_res = np.zeros(L, dtype=np.int64)
            col_of_res[:cols.size] = cols
            res_of_col = {int(c): r for r, c in enumerate(cols)}
            col = col_of_res[E["res"]]
            cls = cls_i[col].astype(np.int64)
            inS = s_mask[col]
            use_ns = ns & ~inS & (col > 0)
            use_syn = (role == 0) & ~inS & (col > 0)
            fb = fine_bin(gam)
            self.Hn[q] = np.bincount(cls[use_ns] * NB + fb[use_ns], weights=mu[use_ns],
                                     minlength=2 * NB).reshape(2, NB)
            self.Ssyn_p[q] = mu[use_syn].sum()
            for j in slots_of_parent[q]:
                g = groups[j]
                subs = [corpus.sub_nt[r] for r in g]
                ntpos = np.array([int(x[1:-1]) - 1 for x in subs])
                rres = ntpos // 3
                cnt = collections.Counter(rres.tolist())
                masked = {r for r, k in cnt.items() if k > 1}
                if self.terminal[j]:
                    masked |= set(range(END_MASK)) | set(range(L - END_MASK, L))
                if masked:
                    mc = np.isin(E["res"], list(masked))
                    m_ns = use_ns & mc
                    corr.extend(zip([j] * int(m_ns.sum()), gam[m_ns], mu[m_ns], cls[m_ns]))
                    self.corr_syn[j] = mu[use_syn & mc].sum()
                for r, x, rr, cp in zip(g, subs, rres, ntpos % 3):
                    if rr in masked or E["base"][rr] < 0:
                        continue
                    ref, alt = x[0], x[-1]
                    idx = E["base"][rr] + 3 * cp + [c for c in "ACGT" if c != ref].index(alt)
                    if bool(corpus.nonsyn[r]) != (role[idx] == 1) or col_of_res[rr] != corpus.col[r]:
                        raise SystemExit(f"record {r} does not match its candidate (parent {pid})")
                    if inS[idx] or role[idx] < 0:
                        continue
                    if role[idx] == 1:
                        obs.append((j, gam[idx], mu[idx], cls[idx]))
                        self.n_ns[j] += 1
                    else:
                        self.n_syn[j] += 1
                c_node = int(self.node[j])
                for k, (c, aa) in enumerate(self.panel):
                    r_ = res_of_col.get(c)
                    pa, ca = chr(s[c - 1]), states[c][c_node]
                    changed = (pa == aa) != (ca == aa)
                    if r_ is None or r_ in masked or E["base"][r_] < 0:
                        self.ev[j, k] = 2 if changed else 0
                        continue
                    lo = E["base"][r_]
                    blk = slice(lo, lo + 9)
                    if pa != aa:
                        hit = (E["alt"][blk] == ord(aa)) & (role[blk] == 1)
                        self.Mg[j, k] = mu[blk][hit].sum()
                        if ca == aa:
                            self.ev[j, k] = 1 if self.Mg[j, k] > 0 else 2
                    else:
                        self.Ml[j, k] = mu[blk][role[blk] == 1].sum()
                        if ca != aa:
                            self.ev[j, k] = -1
        o = np.array(obs, dtype=float).reshape(-1, 4)
        self.obs_slot, self.obs_gamma, self.obs_mu = o[:, 0].astype(np.int64), o[:, 1], o[:, 2]
        self.obs_cls = o[:, 3].astype(np.int64)
        c_ = np.array(corr, dtype=float).reshape(-1, 4)
        self.corr_slot, self.corr_gamma, self.corr_mu = c_[:, 0].astype(np.int64), c_[:, 1], c_[:, 2]
        self.corr_cls = c_[:, 3].astype(np.int64)
        self.Ssyn = self.Ssyn_p[self.pi] - self.corr_syn         # per slot: sum mu over usable syn candidates
        self.valid = self.Ssyn > 0
        print(f"branches: {S} slots ({int(self.long.sum())} with > {MAX_SUBS} subs), {P} parents, {int(self.n_ns.sum())} nonsyn / "
              f"{int(self.n_syn.sum())} syn usable non-S changes, {len(corr)} masked nonsyn candidates; "
              f"skipped {dict(self.skipped)}; {time.time() - t0:.0f}s", flush=True)

    def slots(self, nodes, branches="all"):
        """Slot indices of the given tree nodes (branches into them) that are in the table; branches="short" keeps
        only those with <= MAX_SUBS substitutions."""
        s = np.array([self.slot_of[int(v)] for v in nodes if int(v) in self.slot_of], dtype=np.int64)
        return s[~self.long[s]] if branches == "short" and s.size else s


# ---------------------------------------------------------------- fitting ---------------------------------------

def _unpack(theta, tied):
    """theta -> (k, eps) per class (0 = rest, 1 = active site) and r, the active-site class's rate relative to the
    rest. Untied theta = [log k0, log eps0, log k1, log eps1, log r]; tied = [log k, log eps, log r]."""
    th = np.exp(np.asarray(theta, dtype=float))
    if tied:
        return th[[0, 0]], th[[1, 1]], th[2]
    return th[[0, 2]], th[[1, 3]], th[4]


LOGK_BOUNDS, LOGE_BOUNDS, LOGR_BOUNDS = (math.log(0.05), math.log(5.0)), (-16.0, math.log(0.5)), (-4.0, 4.0)


class FitSet:
    """Slots of several units (origins, or each origin's placebo pool), ready for fast likelihoods. U holds each
    unit's weight on each slot; a bootstrap draw with unit multiplicities m uses slot weights m @ U."""

    def __init__(self, B, unit_slots):
        """unit_slots: per unit, (slot array, weight array)."""
        allslots = np.concatenate([s for s, _ in unit_slots]) if unit_slots else np.zeros(0, dtype=np.int64)
        allslots = allslots[B.valid[allslots]] if allslots.size else allslots
        self.slots = np.unique(allslots)
        loc = {int(s): i for i, s in enumerate(self.slots)}
        n = self.slots.size
        self.U = np.zeros((len(unit_slots), n))
        for u, (s, w) in enumerate(unit_slots):
            for s_, w_ in zip(np.asarray(s).tolist(), np.broadcast_to(w, np.shape(s)).tolist()):
                if s_ in loc:
                    self.U[u, loc[s_]] += w_
        self.n = n
        up, self.pinv = np.unique(B.pi[self.slots], return_inverse=True)
        self.H = B.Hn[up].reshape(len(up), 2 * NB).astype(np.float64)
        self.n_ns, self.n_syn = B.n_ns[self.slots].astype(float), B.n_syn[self.slots].astype(float)
        self.Ssyn = B.Ssyn[self.slots]
        om = np.isin(B.obs_slot, self.slots)
        self.o_loc = np.searchsorted(self.slots, B.obs_slot[om])
        self.o_gamma, self.o_cls = B.obs_gamma[om], B.obs_cls[om]
        cm = np.isin(B.corr_slot, self.slots)
        self.c_loc = np.searchsorted(self.slots, B.corr_slot[cm])
        self.c_gamma, self.c_mu, self.c_cls = B.corr_gamma[cm], B.corr_mu[cm], B.corr_cls[cm]

    def weights(self, m=None):
        return self.U.sum(0) if m is None else np.asarray(m, dtype=float) @ self.U

    # ---- normalizers
    def Z(self, k, eps, r=1.0):
        """Per slot: sum over usable nonsyn candidates of mu * g(gamma), by class -> (n, 2); class 1 scaled by r."""
        Wf = np.stack([np.exp(logg(CENTERS, k[c], eps[c])) for c in (0, 1)])            # (2, NB)
        Zp = (self.H.reshape(-1, 2, NB) * Wf[None]).sum(-1)                                # (P, 2)
        Z = Zp[self.pinv]
        if self.c_loc.size:
            for c in (0, 1):
                m = self.c_cls == c
                Z[:, c] -= np.bincount(self.c_loc[m], weights=self.c_mu[m] * np.exp(logg(self.c_gamma[m], k[c], eps[c])),
                                       minlength=self.n)
        Z[:, 1] *= r
        return np.maximum(Z, 1e-300)

    def obs_logg(self, k, eps, r=1.0):
        out = np.empty(self.o_gamma.size)
        for c in (0, 1):
            m = self.o_cls == c
            out[m] = logg(self.o_gamma[m], k[c], eps[c]) + (math.log(r) if c else 0.0)
        return out

    # ---- part 1: shape, conditional on each branch's nonsyn count
    def shape_nll(self, theta, w, tied=False):
        k, eps, r = _unpack(theta, tied)
        Z = self.Z(k, eps, r).sum(1)
        return -(np.sum(w[self.o_loc] * self.obs_logg(k, eps, r)) - np.sum(w * self.n_ns * np.log(Z)))

    def fit_shape(self, w=None, tied=False, x0=None):
        w = self.weights() if w is None else w
        if not np.sum(w * self.n_ns) > 0:
            return None
        bnds = [LOGK_BOUNDS, LOGE_BOUNDS] * (1 if tied else 2) + [LOGR_BOUNDS]
        x0 = np.array([0.0, -8.0] * (1 if tied else 2) + [0.0]) if x0 is None else np.asarray(x0)
        res = optimize.minimize(self.shape_nll, x0, args=(w, tied), method="L-BFGS-B", bounds=bnds)
        k, eps, r = _unpack(res.x, tied)
        return {"k_rest": float(k[0]), "eps_rest": float(eps[0]), "k_site": float(k[1]), "eps_site": float(eps[1]),
                "r_site": float(r), "theta": res.x.tolist(), "nll": float(res.fun), "converged": bool(res.success)}

    # ---- part 2: rate, the nonsyn/syn split under a fixed shape
    def fit_A(self, Zref, w=None):
        w = self.weights() if w is None else w
        n = self.n_ns + self.n_syn
        if not np.sum(w * self.n_ns) > 0 or not np.sum(w * self.n_syn) > 0:
            return None

        def nll(la):
            AZ = math.exp(la) * Zref
            return -np.sum(w * (self.n_ns * np.log(AZ) - n * np.log(AZ + self.Ssyn)))
        r = optimize.minimize_scalar(nll, bounds=(-6, 6), method="bounded", options={"xatol": 1e-6})
        return float(math.exp(r.x))

    # ---- the Kimura comparison: observed / expected nonsyn fixations per gamma bin
    def oe(self, ref, fit=None, w=None):
        """Per class (rest, site, all) and display bin: observed nonsyn fixations, expected under the reference
        shape and (optionally) under a fitted shape, each conditional on the branch's nonsyn count."""
        w = self.weights() if w is None else w
        nd = DISPLAY.size - 1
        O = np.zeros((2, nd))
        np.add.at(O, (self.o_cls, np.searchsorted(DISPLAY, self.o_gamma, side="right") - 1), w[self.o_loc])
        out = {"O": O}
        for name, shp in (("E_ref", ref), ("E_fit", fit)):
            if shp is None:
                continue
            k, eps, r = shape_arrays(shp)
            Wf = np.stack([np.exp(logg(CENTERS, k[c], eps[c])) for c in (0, 1)])
            Wf[1] *= r
            D = np.zeros((self.H.shape[0], 2, nd))
            Hg = self.H.reshape(-1, 2, NB) * Wf[None]
            for b in range(nd):
                D[:, :, b] = Hg[:, :, DISPLAY_OF_FINE == b].sum(-1)
            Ds = D[self.pinv]
            if self.c_loc.size:
                cb = np.searchsorted(DISPLAY, self.c_gamma, side="right") - 1
                cg = self.c_mu * np.exp(np.where(self.c_cls == 1, logg(self.c_gamma, k[1], eps[1]) + math.log(r),
                                                 logg(self.c_gamma, k[0], eps[0])))
                np.add.at(Ds, (self.c_loc, self.c_cls, cb), -cg)
            Z = np.maximum(Ds.sum((1, 2)), 1e-300)
            out[name] = ((w * self.n_ns / Z)[:, None, None] * np.maximum(Ds, 0)).sum(0)
        return out

    # ---- power simulation
    def simulate(self, rng, k, eps, r, A):
        """A copy with each slot's usable changes redrawn (total kept) under shape (k, eps, r) and rate A; nonsyn
        gammas at fine-bin centres. Corrections are dropped from the copy, so sim and fit use one model."""
        Wf = np.stack([np.exp(logg(CENTERS, k[c], eps[c])) for c in (0, 1)])
        Wf[1] *= r
        Hg = self.H.reshape(-1, 2, NB) * Wf[None]
        Zp = Hg.sum((1, 2))
        n = (self.n_ns + self.n_syn).astype(np.int64)
        AZ = A * Zp[self.pinv]
        n_ns = rng.binomial(n, AZ / (AZ + self.Ssyn))
        sim = object.__new__(FitSet)
        sim.__dict__.update(self.__dict__)
        sim.n_ns, sim.n_syn = n_ns.astype(float), (n - n_ns).astype(float)
        loc, gam, cls = [], [], []
        flat = Hg.reshape(Hg.shape[0], -1)
        for j in np.nonzero(n_ns)[0]:
            p = flat[self.pinv[j]]
            cells = rng.choice(p.size, size=n_ns[j], p=p / p.sum())
            loc.append(np.full(cells.size, j))
            cls.append(cells // NB)
            gam.append(CENTERS[cells % NB])
        sim.o_loc = np.concatenate(loc) if loc else np.zeros(0, dtype=np.int64)
        sim.o_gamma = np.concatenate(gam) if gam else np.zeros(0)
        sim.o_cls = np.concatenate(cls) if cls else np.zeros(0, dtype=np.int64)
        sim.c_loc = np.zeros(0, dtype=np.int64)
        sim.c_gamma = sim.c_mu = np.zeros(0)
        sim.c_cls = np.zeros(0, dtype=np.int64)
        return sim


def shape_arrays(shp):
    return np.array([shp["k_rest"], shp["k_site"]]), np.array([shp["eps_rest"], shp["eps_site"]]), shp["r_site"]


def Zref_of(fs, ref):
    """Per slot nonsyn normalizer under the reference shape (for A)."""
    k, eps, r = shape_arrays(ref)
    return fs.Z(k, eps, r).sum(1)


# ---------------------------------------------------------------- windows ---------------------------------------

TIME_BINS = (("T0", 0, 0), ("T1-3", 1, 3), ("T4-9", 4, 9), ("T10+", 10, 10 ** 9))   # syn changes below the pivot


def unit_windows(an, u, state):
    """Branch windows of one unit (origin, placebo node or heterotroph clade):
    - pre: the 5 branches above the transition branch;
    - x0: the transition branch;
    - post: depth 1..5 of in-state internal descent;
    - subtree: every in-state internal descendant, with its synonymous time T (syn changes on the path between the
      pivot node and the branch);
    - terminal: the in-state terminal branches."""
    t, c = an.tree, an.corpus
    sub, T, term = [], [], []
    stack = [(k, 0) for k in t.kids[u.node] if t.pw[k] == state]
    while stack:
        v, tt = stack.pop()
        if t.is_tip[v]:
            term.append(v)
            continue
        sub.append(v)
        T.append(tt)
        stack.extend((k, tt + int(c.syn_by_node[v])) for k in t.kids[v] if t.pw[k] == state)
    w = {"pre": list(u.pre_nodes[:5]), "x0": [u.node], "post": sorted({v for pa in u.paths for v in pa[:5]}),
         "subtree": sub, "terminal": term, "lineage": [u.node] + sub}
    T = np.asarray(T)
    for name, lo, hi in TIME_BINS:
        w[name] = [v for v, tt in zip(sub, T) if lo <= tt <= hi]
    w["clade"] = [u.node] + sub + term                         # heterotroph control: every branch of the clade
    return w


class Target:
    """An analysis target (C4, CAM or the heterotroph control): its origins, family groups, matched placebo pools
    and every unit's windows, as slot arrays of the branch table."""

    def __init__(self, name, an, ounits, state, family_bg=None):
        self.name, self.an, self.state = name, an, state
        self.groups = list(an.groups)
        self.wins = [unit_windows(an, u, state) for u in ounits]
        self.pwins = [[unit_windows(an, an.pool_units[q], "C3") for q in nn] for nn in an.pools]
        self.family_bg = family_bg or {}                         # family -> C3 background nodes (internal)

    def unit_slots(self, B, window, placebo=False, branches="all", control="placebo"):
        """Per origin: (slots, weights). Each control is composition-matched: the origin's control carries the same
        total branch weight as its own window, spread evenly over the control's branches.
        - control="placebo": the matched placebo pool's windows;
        - control="family": the C3 internal branches of the origin's family, which also covers big origins whose
          size matched no C3 node in their family."""
        out = []
        for i, w in enumerate(self.wins):
            s = B.slots(w[window], branches)
            if not placebo:
                out.append((s, np.ones(s.size)))
                continue
            if control == "family":
                cat = B.slots(self.family_bg.get(self.groups[i], []), branches)
                tot = cat.size
            else:
                ps = [B.slots(pw[window], branches) for pw in self.pwins[i]]
                tot = sum(x.size for x in ps)
                cat = np.concatenate(ps) if ps else np.zeros(0, dtype=np.int64)
            if not s.size or not tot:
                out.append((np.zeros(0, dtype=np.int64), np.zeros(0)))
                continue
            out.append((cat, np.full(cat.size, s.size / tot)))
        return out

    def fitsets(self, B, window, branches="short", control="placebo"):
        return (FitSet(B, self.unit_slots(B, window, branches=branches)),
                FitSet(B, self.unit_slots(B, window, placebo=True, branches=branches, control=control)))


def heterotroph_target(tree, corpus, n_placebo, seed):
    """Maximal clades whose tips are all heterotrophic, as pseudo-origins with matched photosynthetic placebos:
    pure-C3 pool nodes with no heterotroph tip below them."""
    het_tip = np.zeros(tree.n, dtype=bool)
    for i in np.nonzero(tree.is_tip)[0]:
        o = (tree.org[i] or "").split()
        het_tip[i] = bool(o) and any(o[0] == g and (sp is None or (len(o) > 1 and o[1] == sp)) for g, sp in HETEROTROPHS)
    n_het = het_tip.astype(np.int64)
    for i in range(tree.n - 1, 0, -1):
        n_het[tree.parent[i]] += n_het[i]
    all_het = n_het == tree.ntip
    clades = [i for i in range(1, tree.n) if all_het[i] and not all_het[tree.parent[i]] and tree.pw[i] == "C3"]
    an = pt.Analysis.__new__(pt.Analysis)
    an.tree, an.corpus, an.target = tree, corpus, "C3"
    an.sources, an.colors = ("C3",), None
    an.rng, an.n_placebo, an.k_nn = np.random.default_rng(seed), n_placebo, 20
    an.all_origins = an.origins = clades
    an._pure_c3()
    an.pool = np.array([q for q in an.pool if n_het[q] == 0])
    an._family_of_pool = np.array([tree.family[q] for q in an.pool], dtype=object)
    an._order_of_pool = np.array([tree.order[q] for q in an.pool], dtype=object)
    an._clade_of_pool = np.array([tree.clade[q] for q in an.pool], dtype=object)
    an._pool_X = np.array([an.features(q, tree.ntip[q]) for q in an.pool])
    sd = an._pool_X.std(axis=0)
    an._pool_sd = np.where(sd > 0, sd, 1.0)
    an.groups = [an.origin_family(o) for o in clades]
    ounits, _, _ = an.run(True, corpus.gamma, "gamma")
    return an, ounits, int(het_tip.sum())


# ---------------------------------------------------------------- contrasts (parts 1-2) ---------------------------

SHAPE_KEYS = ("k_rest", "k_site", "eps_rest", "eps_site", "r_site")
LOG_KEYS = {"k_rest", "k_site", "r_site", "A"}               # compared as log ratios; eps as differences


def _delta(a, b, key):
    if a is None or b is None:
        return np.nan
    return math.log(a / b) if key in LOG_KEYS else a - b


def fit_pair(fs_r, fs_p, ref, m=None, shape=True, x0=None):
    """Shape and A for the real and placebo sets under unit multiplicities m (None = point estimate)."""
    out = {}
    for lab, fs in (("real", fs_r), ("placebo", fs_p)):
        w = fs.weights(m)
        d = {}
        if shape:
            f = fs.fit_shape(w, x0=None if x0 is None else x0[lab])
            if f is not None:
                d.update({k: f[k] for k in SHAPE_KEYS})
                d["theta"] = f["theta"]
        d["A"] = fs.fit_A(fs.Zref, w) if fs.n else None
        out[lab] = d
    return out


def contrast_fit(fs_r, fs_p, groups, ref, B, seed, shape=True):
    """Real vs placebo per parameter: point values, delta (log ratio for k, r, A; difference for eps), and a
    hierarchical-bootstrap CI and p (families -> origins; each draw refits both sets with the same multiplicities)."""
    for fs in (fs_r, fs_p):
        fs.Zref = Zref_of(fs, ref)
    pt_ = fit_pair(fs_r, fs_p, ref, shape=shape)
    keys = (SHAPE_KEYS if shape else ()) + ("A",)
    x0 = {lab: pt_[lab].get("theta") for lab in ("real", "placebo")} if shape else None
    draws = pt.hier_boot(groups, np.random.default_rng(seed), B)
    boot = {k: [] for k in keys}
    nu = len(groups)
    for idx in draws:
        m = np.bincount(np.asarray(idx), minlength=nu)
        f = fit_pair(fs_r, fs_p, ref, m=m, shape=shape, x0=x0)
        for k in keys:
            boot[k].append(_delta(f["real"].get(k), f["placebo"].get(k), k))
    out = {"n_slots": [int(fs_r.n), int(fs_p.n)],
           "n_nonsyn": [pt._f(fs_r.weights() @ fs_r.n_ns, 1), pt._f(fs_p.weights() @ fs_p.n_ns, 1)],
           "n_syn": [pt._f(fs_r.weights() @ fs_r.n_syn, 1), pt._f(fs_p.weights() @ fs_p.n_syn, 1)]}
    for k in keys:
        bs = np.asarray(boot[k], dtype=float)
        bs = bs[np.isfinite(bs)]
        r_, p_ = pt_["real"].get(k), pt_["placebo"].get(k)
        out[k] = {"real": pt._f(r_, 5), "placebo": pt._f(p_, 5), "delta": pt._f(_delta(r_, p_, k), 4),
                  "ci": [pt._f(np.quantile(bs, 0.025), 4), pt._f(np.quantile(bs, 0.975), 4)] if bs.size else None,
                  "p": pt._f(pt.p_boot(bs))}
    out["_shape"] = pt_                                        # point fits (for O/E curves); dropped from JSON
    return out


def oe_block(fs_r, fs_p, ref, fits):
    """The Kimura comparison: observed / expected nonsyn fixations per gamma bin under the reference shape, for the
    real and placebo sets, plus each set's fitted-curve expectation."""
    out = {"edges": [None if not np.isfinite(x) else float(x) for x in DISPLAY]}
    for lab, fs in (("real", fs_r), ("placebo", fs_p)):
        f = fits[lab]
        fit = {k: f[k] for k in SHAPE_KEYS} if "k_rest" in f else None
        o = fs.oe(ref, fit)
        out[lab] = {k: np.round(v, 3).tolist() for k, v in o.items()}
    return out


# ---------------------------------------------------------------- part 3: convergent states -------------------

class SiteRates:
    """Gains and losses of panel states per unit, against neutral opportunity. With tau = n_syn / sum mu(syn) per
    branch (a synonymous clock in units of mu), gain opportunity = tau * mu(moves -> state) on branches whose parent
    lacks the state, and loss opportunity = tau * mu(nonsyn moves away) on branches whose parent carries it."""

    def __init__(self, B, unit_slots):
        tau = np.where(B.valid, B.n_syn / np.where(B.valid, B.Ssyn, 1.0), 0.0)
        K = len(B.panel)
        self.UG, self.UL, self.UEg, self.UEl = (np.zeros((len(unit_slots), K)) for _ in range(4))
        for u, (s, w) in enumerate(unit_slots):
            if not s.size:
                continue
            w = np.asarray(w, dtype=float)[:, None]
            self.UG[u] = (w * (B.ev[s] == 1)).sum(0)
            self.UL[u] = (w * (B.ev[s] == -1)).sum(0)
            self.UEg[u] = (w * tau[s, None] * B.Mg[s]).sum(0)
            self.UEl[u] = (w * tau[s, None] * B.Ml[s]).sum(0)

    def pooled(self, M, m=None):
        """Pooled (gains, gain opportunity, losses, loss opportunity) over units (multiplicities m) and each unit's
        state set M (units x states, 0/1)."""
        mm = np.ones(M.shape[0]) if m is None else np.asarray(m, dtype=float)
        return tuple(float(mm @ (M * X).sum(1)) for X in (self.UG, self.UEg, self.UL, self.UEl))


def _ratio(a, b):
    return a / b if b > 0 else np.nan


def standardized(sr_r, sr_p, M, m=None):
    """State-standardized comparison (Mantel-Haenszel style): observed target events against the target's own
    opportunity times each state's placebo omega, over states the placebo has opportunity for. The pooled ratio
    compares different state mixes (placebos rarely carry the convergent states, so their loss opportunity is
    dominated by other states); this one does not. Returns (O_gain, E_gain, O_loss, E_loss)."""
    mm = np.ones(M.shape[0]) if m is None else np.asarray(m, dtype=float)
    W = mm[:, None] * M
    out = []
    for G, Eo, Gp, Ep in ((sr_r.UG, sr_r.UEg, sr_p.UG, sr_p.UEg), (sr_r.UL, sr_r.UEl, sr_p.UL, sr_p.UEl)):
        gp, ep = (W * Gp).sum(0), (W * Ep).sum(0)
        ok = ep > 0
        wp = np.where(ok, gp / np.where(ok, ep, 1.0), 0.0)
        out += [float((W * G).sum(0)[ok].sum()), float(((W * Eo).sum(0) * wp)[ok].sum())]
    return tuple(out)


def site_contrast(sr_r, sr_p, M, groups, B_, seed):
    """omega_gain and omega_loss for real vs placebo under per-origin state sets M, with hierarchical-bootstrap CIs
    on the log ratio (real / placebo), pooled and state-standardized."""
    g, eg, l_, el = sr_r.pooled(M)
    gp, egp, lp, elp = sr_p.pooled(M)
    out = {"real": {"gains": pt._f(g, 2), "gain_opp": pt._f(eg, 3), "losses": pt._f(l_, 2), "loss_opp": pt._f(el, 3),
                    "omega_gain": pt._f(_ratio(g, eg)), "omega_loss": pt._f(_ratio(l_, el))},
           "placebo": {"gains": pt._f(gp, 2), "gain_opp": pt._f(egp, 3), "losses": pt._f(lp, 2),
                       "loss_opp": pt._f(elp, 3), "omega_gain": pt._f(_ratio(gp, egp)),
                       "omega_loss": pt._f(_ratio(lp, elp))}}
    draws = pt.hier_boot(groups, np.random.default_rng(seed), B_)
    bs = {"gain": [], "loss": [], "std_gain": [], "std_loss": []}
    lg = lambda o, e: math.log(o / e) if o > 0 and e > 0 else np.nan
    for idx in draws:
        m = np.bincount(np.asarray(idx), minlength=len(groups))
        a, ea, b, eb = sr_r.pooled(M, m)
        ap, eap, bp, ebp = sr_p.pooled(M, m)
        for key, num, den in (("gain", (a, ea), (ap, eap)), ("loss", (b, eb), (bp, ebp))):
            r1, r2 = _ratio(*num), _ratio(*den)
            bs[key].append(math.log(r1 / r2) if r1 > 0 and r2 > 0 else np.nan)
        og, eg_, ol, el_ = standardized(sr_r, sr_p, M, m)
        bs["std_gain"].append(lg(og, eg_))
        bs["std_loss"].append(lg(ol, el_))
    og, eg_, ol, el_ = standardized(sr_r, sr_p, M)
    for key, o, e in (("std_gain", og, eg_), ("std_loss", ol, el_)):
        v = np.asarray(bs[key], dtype=float)
        v = v[np.isfinite(v)]
        out[key] = {"O": pt._f(o, 2), "E": pt._f(e, 2), "ratio": pt._f(_ratio(o, e)), "log_ratio": pt._f(lg(o, e)),
                    "ci": [pt._f(np.quantile(v, 0.025)), pt._f(np.quantile(v, 0.975))] if v.size else None,
                    "p": pt._f(pt.p_boot(v))}
    for key in ("gain", "loss"):
        v = np.asarray(bs[key], dtype=float)
        v = v[np.isfinite(v)]
        r1, r2 = out["real"][f"omega_{key}"], out["placebo"][f"omega_{key}"]
        out[f"log_ratio_{key}"] = {"delta": pt._f(math.log(r1 / r2)) if r1 and r2 else None,
                                   "ci": [pt._f(np.quantile(v, 0.025)), pt._f(np.quantile(v, 0.975))] if v.size else None,
                                   "p": pt._f(pt.p_boot(v))}
    return out


def mk_split(sr_int, sr_term, M):
    """Single-state MK-style split: losses vs neutral loss opportunity on internal vs terminal branches. A favoured
    state predicts losses concentrated on terminal branches (transient, later purged). Conditional on the total,
    terminal losses ~ Binomial(L, E_term / (E_term + E_int)) under equal omega_loss."""
    _, _, Li, Ei = sr_int.pooled(M)
    _, _, Lt, Et = sr_term.pooled(M)
    Gi, Egi = sr_int.pooled(M)[:2]
    Gt, Egt = sr_term.pooled(M)[:2]
    n = int(round(Li + Lt))
    p = stats.binomtest(int(round(Lt)), n, Et / (Et + Ei)).pvalue if n and Et + Ei > 0 else None
    return {"losses_internal": pt._f(Li, 2), "loss_opp_internal": pt._f(Ei, 3), "losses_terminal": pt._f(Lt, 2),
            "loss_opp_terminal": pt._f(Et, 3), "omega_loss_internal": pt._f(_ratio(Li, Ei)),
            "omega_loss_terminal": pt._f(_ratio(Lt, Et)), "p_terminal_excess": pt._f(p),
            "gains_internal": pt._f(Gi, 2), "omega_gain_internal": pt._f(_ratio(Gi, Egi)),
            "gains_terminal": pt._f(Gt, 2), "omega_gain_terminal": pt._f(_ratio(Gt, Egt))}


def lofo_sets(an, mats, min_origins=3, alpha=0.05):
    """Leave-one-family-out convergent sets: for each origin, the states convergent among origins of other
    families (same placebo-rank test as pathway_transition.convergence)."""
    cand, Om, Pm = mats["cand"], mats["Om"], mats["Pm"]
    groups = np.array(an.groups, dtype=object)
    out = {}
    for f in sorted(set(an.groups)):
        keep = groups != f
        r_ = Om[keep].sum(0)
        p_ = (1 + (Pm[:, keep].sum(1) >= r_[None, :]).sum(0)) / (Pm.shape[0] + 1)
        out[f] = {cand[j] for j in range(len(cand)) if r_[j] >= min_origins and p_[j] < alpha}
    return [out[f] for f in an.groups]


def membership(panel, sets):
    idx = {s: k for k, s in enumerate(panel)}
    M = np.zeros((len(sets), len(panel)))
    for u, S in enumerate(sets):
        for s in S:
            if s in idx:
                M[u, idx[s]] = 1.0
    return M


# ---------------------------------------------------------------- checks ----------------------------------------

def left_tail(fs, ref, w):
    """Per slot: observed nonsyn fixations with gamma < 0, and their expectation under the reference shape
    conditional on the branch's nonsyn count."""
    k, eps, r = shape_arrays(ref)
    Wf = np.stack([np.exp(logg(CENTERS, k[c], eps[c])) for c in (0, 1)])
    Wf[1] *= r
    Hg = fs.H.reshape(-1, 2, NB) * Wf[None]
    neg = CENTERS < 0
    Zl, Z = Hg[:, :, neg].sum((1, 2))[fs.pinv], Hg.sum((1, 2))[fs.pinv]
    if fs.c_loc.size:
        cg = fs.c_mu * np.exp(np.where(fs.c_cls == 1, logg(fs.c_gamma, k[1], eps[1]) + math.log(r),
                                       logg(fs.c_gamma, k[0], eps[0])))
        Z = Z - np.bincount(fs.c_loc, weights=cg, minlength=fs.n)
        Zl = Zl - np.bincount(fs.c_loc, weights=cg * (fs.c_gamma < 0), minlength=fs.n)
    O = np.bincount(fs.o_loc, weights=(fs.o_gamma < 0).astype(float), minlength=fs.n)
    return w * O, w * fs.n_ns * Zl / np.maximum(Z, 1e-300)


def hitchhiking(B, fs, ref, state_idx):
    """Left-tail (gamma < 0) excess on branches that carry a convergent-state gain vs branches that do not. With no
    recombination in the plastid, adaptive gains can carry linked deleterious changes to fixation."""
    O, E = left_tail(fs, ref, fs.weights())
    carry = (B.ev[fs.slots][:, state_idx] == 1).any(1) if len(state_idx) else np.zeros(fs.n, dtype=bool)
    Oc, Ec, On, En = O[carry].sum(), E[carry].sum(), O[~carry].sum(), E[~carry].sum()
    n = int(round(Oc + On))
    p = stats.binomtest(int(round(Oc)), n, Ec / (Ec + En)).pvalue if n and Ec + En > 0 else None
    return {"n_carrier_branches": int(carry.sum()), "n_other_branches": int((~carry).sum()),
            "carrier": {"O": pt._f(Oc, 2), "E": pt._f(Ec, 2), "OE": pt._f(_ratio(Oc, Ec))},
            "other": {"O": pt._f(On, 2), "E": pt._f(En, 2), "OE": pt._f(_ratio(On, En))}, "p": pt._f(p)}


def alpha_split(fs_r, A_p, ref, sr_r, sr_p, M):
    """MK-style alpha = 1 - E/O for nonsyn fixations on the target lineages, split by candidate set. Non-S: E is
    the expectation given each branch's synonymous count at the placebo rate A. S: E is the gain opportunity times
    the placebo omega_gain."""
    w = fs_r.weights()
    Zr = Zref_of(fs_r, ref)
    O_ns = float(w @ fs_r.n_ns)
    E_ns = float(np.sum(w * fs_r.n_syn * A_p * Zr / fs_r.Ssyn)) if A_p else np.nan
    g, eg, _, _ = sr_r.pooled(M)
    gp, egp, _, _ = sr_p.pooled(M)
    E_s = eg * _ratio(gp, egp)

    def blk(O, E):
        return {"O": pt._f(O, 2), "E": pt._f(E, 2), "alpha": pt._f(1 - E / O) if O > 0 and np.isfinite(E) else None}
    return {"non_S": blk(O_ns, E_ns), "S": blk(g, E_s), "total": blk(O_ns + g, E_ns + E_s)}


# ---------------------------------------------------------------- power -----------------------------------------

def power(fs_r, fits_p, ref, time_sets, sr_r, sr_p, M, R, seed):
    """Simulate the real post-window branches (their total usable changes kept) under the placebo fit and under
    planted departures, then refit. Detection = the fraction of replicates beyond the null's 95% range in the
    planted direction. S sites: Poisson gains/losses on the real per-origin opportunities."""
    rng = np.random.default_rng(seed)
    k0, e0, r0 = shape_arrays(fits_p)
    A0 = fits_p["A"]
    scen = {"null": (k0, e0, r0, A0),
            "slope k x0.6": (k0 * 0.6, e0, r0, A0),
            "floor eps=0.005": (k0, np.maximum(e0, 0.005), r0, A0),
            "active-site k x0.6": (k0 * np.array([1.0, 0.6]), e0, r0, A0),
            "rate A x1.5": (k0, e0, r0, A0 * 1.5)}
    keys = SHAPE_KEYS + ("A",)
    res = {}
    for name, (k, e, r, A) in scen.items():
        rows = []
        for _ in range(R):
            sim = fs_r.simulate(rng, k, e, r, A)
            f = sim.fit_shape(x0=fits_p.get("theta"))
            f["A"] = sim.fit_A(Zref_of(sim, ref))
            rows.append([f[k_] for k_ in keys])
        res[name] = np.array(rows)
    null = res["null"]
    lo, hi = np.quantile(null, 0.025, axis=0), np.quantile(null, 0.975, axis=0)
    out = {"R": R, "params": list(keys), "scenarios": {}}
    for name, X in res.items():
        out["scenarios"][name] = {
            "median": [pt._f(v, 5) for v in np.median(X, 0)],
            "q025": [pt._f(v, 5) for v in np.quantile(X, 0.025, 0)],
            "q975": [pt._f(v, 5) for v in np.quantile(X, 0.975, 0)],
            "below_null": [pt._f(v, 3) for v in (X < lo).mean(0)],
            "above_null": [pt._f(v, 3) for v in (X > hi).mean(0)]}
    # time bins: the null spread of log A per bin (what effect each bin could detect)
    tb = {}
    for name, fs in time_sets.items():
        if not fs.n or not fs.n_ns.sum():
            continue
        la = []
        for _ in range(R):
            sim = fs.simulate(rng, k0, e0, r0, A0)
            a = sim.fit_A(Zref_of(sim, ref))
            if a:
                la.append(math.log(a / A0))
        tb[name] = {"sd_log_A": pt._f(np.std(la)), "n_slots": int(fs.n)}
    out["time_bins_null"] = tb
    # convergent states: null = placebo omegas; adaptation (gain 5, loss 0.2); relaxation (1, 1)
    gp, egp, lp, elp = sr_p.pooled(M)
    UEg, UEl = (M * sr_r.UEg).sum(1), (M * sr_r.UEl).sum(1)
    sc = {"null": (_ratio(gp, egp), _ratio(lp, elp)), "adaptation (5, 0.2)": (5.0, 0.2), "relaxation (1, 1)": (1.0, 1.0)}
    est = {}
    for name, (og, ol) in sc.items():
        G = rng.poisson(og * UEg[None, :], size=(R, UEg.size)).sum(1)
        L = rng.poisson(ol * UEl[None, :], size=(R, UEl.size)).sum(1)
        est[name] = np.stack([G / UEg.sum(), L / UEl.sum()], 1)
    nlo, nhi = np.quantile(est["null"], 0.025, 0), np.quantile(est["null"], 0.975, 0)
    s_out = {"gain_opportunity": pt._f(UEg.sum(), 3), "loss_opportunity": pt._f(UEl.sum(), 3)}
    for name, X in est.items():
        adapt = (X[:, 0] > nhi[0]) & (X[:, 1] < nlo[1])
        relax = (X[:, 0] > nhi[0]) & ~(X[:, 1] < nlo[1])
        s_out[name] = {"omega": [pt._f(v) for v in sc[name]], "median": [pt._f(v) for v in np.median(X, 0)],
                       "called_adaptation": pt._f(adapt.mean(), 3), "called_relaxation_or_other": pt._f(relax.mean(), 3)}
    out["sites"] = s_out
    return out


# ---------------------------------------------------------------- driver ----------------------------------------

def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items() if k not in ("_shape", "theta")}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    return x


def background_mask(B, tree, exclude):
    """Slots inside C3 angiosperm lineages (node and parent C3), minus excluded subtrees."""
    t = tree
    return np.array([t.clade[v] == "angiosperms" and t.pw[v] == "C3" and t.pw[t.parent[v]] == "C3"
                     for v in B.node]) & ~exclude[B.node]


def family_spread(B, tree, slots, ref, min_nonsyn=300):
    """Shape and A per C3 family (internal background branches), the reference spread for C4 - placebo deltas."""
    fam = np.array([tree.family[v] for v in B.node[slots]], dtype=object)
    rows = []
    for f, n in collections.Counter(fam.tolist()).most_common():
        if f is None:
            continue
        s = slots[fam == f]
        if B.n_ns[s].sum() < min_nonsyn:
            continue
        fs = FitSet(B, [(s, np.ones(s.size))])
        fit = fs.fit_shape()
        rows.append({"family": f, "n_slots": int(s.size), "n_nonsyn": int(B.n_ns[s].sum()),
                     **{k: pt._f(fit[k], 5) for k in SHAPE_KEYS}, "A": pt._f(fs.fit_A(Zref_of(fs, ref)), 4)})
    q = {}
    for k in SHAPE_KEYS + ("A",):
        v = np.array([r[k] for r in rows if r[k] is not None], dtype=float)
        if v.size:
            q[k] = [pt._f(x, 5) for x in np.quantile(v, (0.1, 0.5, 0.9))]
    return {"families": rows, "q10_q50_q90": q}


def target_block(T, B, ref, sr_bg, sets, args, power_on=False):
    """Parts 1-3 and the checks for one target, against its matched placebos and its family's C3 branches.
    - windows: short branches, shape + A.
    - windows_all: every branch, A only (the parent's landscape stands in along long branches).
    - family: the same two against the C3 internal branches of each origin's family."""
    t0 = time.time()
    out = {"n_origins": len(T.groups), "families": dict(collections.Counter(T.groups)), "windows": {},
           "windows_all": {}, "family": {}, "family_all": {}, "oe": {}}
    fits, fits_all = {}, {}
    for w in ("pre", "x0", "post", "lineage", "terminal", "clade"):
        for key, branches, shape, store in (("windows", "short", True, fits), ("windows_all", "all", False, fits_all)):
            fs_r, fs_p = T.fitsets(B, w, branches)
            if not fs_r.n or not fs_p.n:
                continue
            c = contrast_fit(fs_r, fs_p, T.groups, ref, args.boot, seed=11, shape=shape)
            store[w] = (fs_r, fs_p, c["_shape"])
            out[key][w] = c
            if shape and w in ("pre", "x0", "post", "lineage", "clade"):
                out["oe"][w] = oe_block(fs_r, fs_p, ref, c["_shape"])
        if T.family_bg and w in ("post", "lineage"):             # family_bg is internal branches only
            for key, branches, shape in (("family", "short", True), ("family_all", "all", False)):
                fs_r, fs_p = T.fitsets(B, w, branches, control="family")
                if fs_r.n and fs_p.n:
                    out[key][w] = contrast_fit(fs_r, fs_p, T.groups, ref, args.boot, seed=16, shape=shape)
    time_sets = {}
    out["time"], out["time_short"] = {}, {}
    for name, _, _ in TIME_BINS:
        for key, branches in (("time", "all"), ("time_short", "short")):
            fs_r, fs_p = T.fitsets(B, name, branches)
            if fs_r.n and fs_p.n:
                out[key][name] = contrast_fit(fs_r, fs_p, T.groups, ref, args.boot, seed=12, shape=False)
                if branches == "all":
                    time_sets[name] = fs_r
    # per family (post window, point estimates)
    fam_rows = []
    for f in sorted(set(T.groups)):
        idx = [i for i, g in enumerate(T.groups) if g == f]
        us_r = T.unit_slots(B, "post", branches="short")
        us_p = T.unit_slots(B, "post", placebo=True, branches="short")
        fr, fp = FitSet(B, [us_r[i] for i in idx]), FitSet(B, [us_p[i] for i in idx])
        if not fr.n or not fp.n:
            continue
        for fs in (fr, fp):
            fs.Zref = Zref_of(fs, ref)
        p_ = fit_pair(fr, fp, ref)
        fam_rows.append({"family": f, "n_origins": len(idx), "n_nonsyn": pt._f(fr.weights() @ fr.n_ns, 1),
                         **{f"{k}_{lab}": pt._f(p_[lab].get(k), 5) for k in SHAPE_KEYS + ("A",)
                            for lab in ("real", "placebo")}})
    out["per_family"] = fam_rows
    # part 3
    sr_r, sr_p = SiteRates(B, T.unit_slots(B, "lineage")), SiteRates(B, T.unit_slots(B, "lineage", placebo=True))
    sr_rt = SiteRates(B, T.unit_slots(B, "terminal"))
    sr_pt = SiteRates(B, T.unit_slots(B, "terminal", placebo=True))
    out["sites"] = {}
    for name, S in sets.items():
        M = membership(B.panel, S)
        if not M.any():
            continue
        out["sites"][name] = {"states_per_origin": pt._f(M.sum(1).mean(), 2),
                              **site_contrast(sr_r, sr_p, M, T.groups, args.boot, seed=13),
                              "mk": {"real": mk_split(sr_r, sr_rt, M), "placebo": mk_split(sr_p, sr_pt, M)}}
    # per state: each origin counts a state only when it is in that origin's first set (leave-one-out)
    first = next(iter(sets.values()))
    Mloo = membership(B.panel, first)
    per = []
    for k, (col, aa) in enumerate(B.panel):
        m = Mloo[:, k]
        g, eg, l_, el = (float(m @ X[:, k]) for X in (sr_r.UG, sr_r.UEg, sr_r.UL, sr_r.UEl))
        ga, ega, la, ela = (float(X[:, k].sum()) for X in (sr_r.UG, sr_r.UEg, sr_r.UL, sr_r.UEl))
        gp, egp, lp, elp = (float(m @ X[:, k]) for X in (sr_p.UG, sr_p.UEg, sr_p.UL, sr_p.UEl))
        gb, egb, lb, elb = (float(X[0, k]) for X in (sr_bg.UG, sr_bg.UEg, sr_bg.UL, sr_bg.UEl))
        per.append({"state": f"{aa}{col}", "n_origins_in_set": int(m.sum()),
                    "real": [pt._f(g, 2), pt._f(_ratio(g, eg)), pt._f(l_, 2), pt._f(_ratio(l_, el))],
                    "real_all_origins": [pt._f(ga, 2), pt._f(_ratio(ga, ega)), pt._f(la, 2), pt._f(_ratio(la, ela))],
                    "placebo": [pt._f(gp, 2), pt._f(_ratio(gp, egp)), pt._f(lp, 2), pt._f(_ratio(lp, elp))],
                    "background": [pt._f(gb, 1), pt._f(_ratio(gb, egb)), pt._f(lb, 1), pt._f(_ratio(lb, elb))]})
    out["per_state"] = {"columns": ["gains", "omega_gain", "losses", "omega_loss"], "rows": per}
    if "lineage" in fits_all:                                   # every branch, like the site rates
        fs_r, fs_p, shp = fits_all["lineage"]
        out["alpha"] = alpha_split(fs_r, shp["placebo"].get("A"), ref, sr_r, sr_p, Mloo)
    if "lineage" in fits:                                       # needs observed gammas: short branches
        union = sorted({k for k in range(len(B.panel)) if Mloo[:, k].any()})
        out["hitchhiking"] = hitchhiking(B, fits["lineage"][0], ref, union)
    # placebo self-test: each origin's nearest placebo node as a pseudo-origin against the rest of its pool
    if power_on and "post" in fits:
        pseudo = []
        for i in range(len(T.groups)):
            pw = T.pwins[i]
            s0 = B.slots(pw[0]["post"], "short") if pw else np.zeros(0, dtype=np.int64)
            rest = [B.slots(x["post"], "short") for x in pw[1:]]
            tot = sum(x.size for x in rest)
            cat = np.concatenate(rest) if rest else np.zeros(0, dtype=np.int64)
            pseudo.append(((s0, np.ones(s0.size)), (cat, np.full(cat.size, s0.size / tot if tot else 0.0))))
        fr, fp = FitSet(B, [a for a, _ in pseudo]), FitSet(B, [b for _, b in pseudo])
        out["placebo_self_test"] = contrast_fit(fr, fp, T.groups, ref, max(50, args.boot // 2), seed=14)
        fs_r, fs_p, shp = fits["post"]
        p_fit = dict(shp["placebo"])
        out["power"] = power(fs_r, p_fit, ref, time_sets, sr_r, sr_p, Mloo, args.sims, seed=15)
    print(f"  {T.name}: {len(T.groups)} origins, {time.time() - t0:.0f}s", flush=True)
    return out


def run(args):
    t0 = time.time()
    tree = pt.Tree(json.load(open(args.auspice)))
    corpus = pt.Corpus(args.corpus, args.gamma, tree)
    G = corpus.gamma
    targets = {}
    for name in ("C4", "CAM"):
        an = pt.Analysis(tree, corpus, name, n_placebo=args.n_placebo, seed=args.seed)
        ounits, _, _ = an.run(False, G, "gamma")
        states, loo, _, mats = pt.convergence(an, matrices=True)
        targets[name] = (an, ounits, [(s["col"], s["aa"]) for s in states if s["convergent"]], loo,
                         lofo_sets(an, mats))
    an_h, ounits_h, n_het_tips = heterotroph_target(tree, corpus, args.n_placebo, args.seed)
    c4_conv = targets["C4"][2]
    lit = list(pt.LITERATURE)
    panel = list(dict.fromkeys(c4_conv + lit + [s for n in targets for S in targets[n][3] + targets[n][4] for s in S]
                               + targets["CAM"][2]))
    s_cols = {c for c, _ in panel}
    print(f"panel: {len(panel)} states in {len(s_cols)} columns (excluded from parts 1-2); "
          f"heterotroph clades {len(an_h.origins)} ({n_het_tips} tips); {time.time() - t0:.0f}s", flush=True)
    B = Branches(tree, corpus, args.candidates, args.mu, read_orfs(args.corpus), s_cols, panel)

    het_inside = np.zeros(tree.n, dtype=bool)
    for o in an_h.origins:
        het_inside[o:tree.end[o]] = True
    bg = background_mask(B, tree, het_inside)
    bg_int = np.nonzero(bg & ~B.terminal & ~B.long)[0]             # reference fits: short branches
    bg_term = np.nonzero(bg & B.terminal & ~B.long)[0]
    bg_int_all = np.nonzero(bg & ~B.terminal)[0]                     # site rates: every branch
    family_bg = collections.defaultdict(list)
    for j in np.nonzero(bg & ~B.terminal)[0]:
        family_bg[tree.family[B.node[j]]].append(int(B.node[j]))
    fs_bg = FitSet(B, [(bg_int, np.ones(bg_int.size))])
    ref = fs_bg.fit_shape()
    ref["A"] = fs_bg.fit_A(Zref_of(fs_bg, ref))
    fs_bt = FitSet(B, [(bg_term, np.ones(bg_term.size))])
    ref_t = fs_bt.fit_shape()
    ref_t["A"] = fs_bt.fit_A(Zref_of(fs_bt, ref))
    tied = {lab: fs.fit_shape(tied=True) for lab, fs in (("internal", fs_bg), ("terminal", fs_bt))}
    sr_bg = SiteRates(B, [(bg_int_all, np.ones(bg_int_all.size))])
    reference = {"internal": {**{k: ref[k] for k in SHAPE_KEYS + ("A",)}, "n_slots": int(bg_int.size),
                              "n_nonsyn": int(B.n_ns[bg_int].sum()), "n_syn": int(B.n_syn[bg_int].sum()),
                              "tied": {k: tied["internal"][k] for k in ("k_rest", "eps_rest", "r_site")}},
                 "terminal": {**{k: ref_t[k] for k in SHAPE_KEYS + ("A",)}, "n_slots": int(bg_term.size),
                              "n_nonsyn": int(B.n_ns[bg_term].sum()), "n_syn": int(B.n_syn[bg_term].sum()),
                              "tied": {k: tied["terminal"][k] for k in ("k_rest", "eps_rest", "r_site")}},
                 "oe_internal": {k: np.round(v, 3).tolist() for k, v in fs_bg.oe(ref, ref).items()},
                 "oe_terminal": {k: np.round(v, 3).tolist() for k, v in fs_bt.oe(ref, ref_t).items()},
                 "family_spread": family_spread(B, tree, bg_int, ref)}
    print(f"reference (C3 internal): " + ", ".join(f"{k}={ref[k]:.4g}" for k in SHAPE_KEYS + ("A",)) +
          f"; terminal: " + ", ".join(f"{k}={ref_t[k]:.4g}" for k in SHAPE_KEYS + ("A",)), flush=True)

    blocks = {}
    nonsource = {"Poaceae", "Amaranthaceae"}
    for name in ("C4", "CAM"):
        an, ounits, conv, loo, lofo = targets[name]
        T = Target(name, an, ounits, name, family_bg)
        sets = {"loo": loo, "lofo": lofo,
                "literature_nonsource": [lit if g not in nonsource else [] for g in T.groups],
                "literature_all": [lit] * len(T.groups)}
        if name != "C4":
            sets = {"C4_convergent": [c4_conv] * len(T.groups), **sets}
        blocks[name] = target_block(T, B, ref, sr_bg, sets, args, power_on=(name == "C4"))
        blocks[name]["convergent"] = [f"{aa}{c}" for c, aa in conv]
    Th = Target("heterotroph", an_h, ounits_h, "C3", family_bg)
    blocks["heterotroph"] = target_block(Th, B, ref, sr_bg, {"C4_convergent": [c4_conv] * len(Th.groups),
                                                            "literature_all": [lit] * len(Th.groups)}, args)
    blocks["heterotroph"]["clades"] = [{"node": tree.name[o], "family": g, "n_tips": int(tree.ntip[o]),
                                        "genus": (tree.org[o] or "").split(" ")[0] if tree.is_tip[o] else None}
                                       for o, g in zip(an_h.origins, an_h.groups)]

    out = {"_meta": {"kappa": corpus.meta.get("kappa"), "corpus_sha256": corpus.meta.get("corpus_sha256"),
                     "max_subs": MAX_SUBS, "end_mask": END_MASK, "boot": args.boot, "sims": args.sims,
                     "n_placebo": args.n_placebo, "panel": [f"{aa}{c}" for c, aa in panel],
                     "class_i_columns": int(class_i_mask()[1:].sum()),
                     "display_edges": [None if not np.isfinite(x) else float(x) for x in DISPLAY],
                     "skipped": dict(B.skipped), "n_slots": int(B.node.size)},
           "reference": reference, "targets": blocks}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(_clean(out), separators=(",", ":"), allow_nan=False))
    print(f"wrote {args.out} ({time.time() - t0:.0f}s)", flush=True)
    report(_clean(out))


def report(d):
    for name, b in d["targets"].items():
        print(f"\n== {name}: {b['n_origins']} units ==")
        for w, c in b["windows"].items():
            cells = "  ".join(f"{k}={c[k]['real']}/{c[k]['placebo']} (d={c[k]['delta']} {c[k]['ci']} p={c[k]['p']})"
                              for k in ("k_rest", "k_site", "eps_rest", "r_site", "A") if k in c)
            print(f"  {w:<9} n={c['n_nonsyn']}  {cells}")
        for key in ("windows_all", "family", "family_all"):
            for w, c in b.get(key, {}).items():
                cells = "  ".join(f"{k}={c[k]['real']}/{c[k]['placebo']} (d={c[k]['delta']} {c[k]['ci']} p={c[k]['p']})"
                                  for k in ("k_rest", "A") if k in c)
                print(f"  {key}:{w:<9} n={c['n_nonsyn']} syn={c['n_syn']}  {cells}")
        for key in ("time", "time_short"):
            for w, c in b.get(key, {}).items():
                print(f"  {key} {w:<5} A={c['A']['real']}/{c['A']['placebo']} (d={c['A']['delta']} {c['A']['ci']} "
                      f"p={c['A']['p']}) n_nonsyn={c['n_nonsyn']} syn={c['n_syn']}")
        for s, c in b.get("sites", {}).items():
            print(f"  sites[{s}] {c['states_per_origin']}/origin: gain {c['real']['gains']} omega {c['real']['omega_gain']} "
                  f"vs {c['placebo']['omega_gain']} (log {c['log_ratio_gain']}); loss {c['real']['losses']} omega "
                  f"{c['real']['omega_loss']} vs {c['placebo']['omega_loss']} (log {c['log_ratio_loss']})")
            print(f"      standardized: gain {c['std_gain']}  loss {c['std_loss']}")
            print(f"      MK real {c['mk']['real']}")
        if "alpha" in b:
            print(f"  alpha {b['alpha']}")
            print(f"  hitchhiking {b['hitchhiking']}")


# ---------------------------------------------------------------- self-test ------------------------------------

def self_test():
    """Readout, enumeration and fit-recovery checks on toy inputs."""
    x = np.array([-30.0, -2.0, -1e-9, 0.0, 1e-9, 0.5, 3.0, 40.0])
    direct = np.array([v / -math.expm1(-v) if v else 1.0 for v in x])
    assert np.allclose(np.exp(logphi(x)), direct, rtol=1e-9), (np.exp(logphi(x)), direct)
    assert np.allclose(np.exp(logg(x, 1.0, 0.01)), 0.99 * direct + 0.01)
    E = enumerate_candidates("ATGNNNTGG")
    assert E["res"].tolist() == [0] * 9 + [2] * 9 and E["base"].tolist() == [0, -1, 9]
    assert sorted(set(E["role"][:9].tolist())) == [1] and (E["role"][9:] == -1).sum() == 2   # TGG -> TAG, TGA
    assert E["mut"][0] == MUT_ORDER.index("AC")
    rng = np.random.default_rng(0)
    nP, n = 300, 3000
    fs = object.__new__(FitSet)
    H = np.zeros((nP, 2, NB))
    for q in range(nP):                                          # mostly deleterious candidate gammas
        g = rng.normal(-6, 4, 3000)
        c = (rng.random(g.size) < 0.2).astype(int)
        np.add.at(H[q], (c, fine_bin(g)), rng.lognormal(0, 0.5, g.size))
    fs.H, fs.pinv, fs.n = H.reshape(nP, -1), rng.integers(nP, size=n), n
    fs.Ssyn = np.full(n, 900.0)
    fs.n_ns, fs.n_syn = np.zeros(n), np.full(n, 6.0)
    fs.U = np.ones((1, n))
    fs.c_loc, fs.c_gamma, fs.c_mu, fs.c_cls = np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    fs.o_loc, fs.o_gamma, fs.o_cls = np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
    truth = (np.array([1.3, 0.8]), np.array([1e-3, 4e-3]), 0.7, 1.0)
    sim = fs.simulate(rng, *truth)
    f = sim.fit_shape()
    k, e, r = shape_arrays(f)
    assert abs(math.log(k[0] / 1.3)) < 0.15 and abs(math.log(k[1] / 0.8)) < 0.3, f
    assert abs(math.log(r / 0.7)) < 0.3, f
    ref = {"k_rest": 1.3, "k_site": 0.8, "eps_rest": 1e-3, "eps_site": 4e-3, "r_site": 0.7}
    a = sim.fit_A(Zref_of(sim, ref))
    assert abs(math.log(a)) < 0.1, a
    print(f"self-test ok (recovered k={k.round(3)}, eps={e.round(5)}, r={r:.3f}, A={a:.3f})")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--auspice", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--gamma", required=True, help="per-record gamma seam (substitution_gamma.json)")
    r.add_argument("--candidates", required=True, help="score_gamma.py --candidates-out npz")
    r.add_argument("--mu", required=True, help="scripts/dump_mu.py output")
    r.add_argument("--out", required=True)
    r.add_argument("--boot", type=int, default=200)
    r.add_argument("--sims", type=int, default=50)
    r.add_argument("--n-placebo", type=int, default=500)
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        self_test()
    else:
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
