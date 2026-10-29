#!/usr/bin/env python3
"""What happens to a lattice-protein substitution after it fixes: entrenchment, contingency and reversion, with the
fold oracle as ground truth (the rbcL design of rubisco/scripts/entrenchment.py on the climb set's walks).

Under epistasis a residue's standing changes as the rest of the protein evolves. Entrenchment (Pollock et al.
2012; Shah, McCandlish & Plotkin 2015) says reverting a substitution grows more deleterious as the background
adapts to it; contingency says the substitution itself needed the background it arrived on. Here every quantity
is computed twice: by the oracle (the folded fitness g of each protein, the v2 law) and by the model (the
``climb.models``), on the 800 walks of the climb eval set (``build_climb_set.py``: 8 walks per ligand, 50
matched training ligands' held-out walks = arm *trajectory*, 50 held-out ligands' walks = arm *ligand*; frames
F_0..F_99 are the keyframes of steps 1..100, each with its 162 one-nucleotide neighbours folded).

Selection at frame x, site i, resident r -> v: the oracle's ``log phi(gamma) = log Ne*P_fix(g(x[i<-v]) - g(x))``
(the phi-equivalent gamma of climb_summary.py); the model's ``gamma = kappa*(logp_x[i,v] - logp_x[i,r])`` (the
card's wildtype-marginal readout, at the amino-acid level). Mutation weights: the oracle's are the ligand's q by
mutation type, the model's its mu head at x.

A focal substitution is a nonsynonymous step t <= 99 (P = F_{t-1} -> C = F_t) at site i, a -> b; its phase is
*climb* (t < plateau_from) or *plateau*. Divergence k is the number of the other 17 sites at which a frame differs
from C (descendants, events) or from P (ancestors). Each substitution counts once per divergence bin (its frames in
the bin are averaged first); rates are the median over substitutions (a few reversions turn effectively lethal, so
means follow the tail), shares the mean; intervals resample ligands. Model values are the mean of the seeds'.

  1  **Rates around the substitution** (log fold change from arrival, selection only). Descendants D = the later
     frames up to the next amino-acid change at i (all carry b): reversion
     ``log phi(gamma_D(b->a)) - log phi(gamma_C(b->a))`` and onward ``log sum_v mu_C phi(gamma_D(b->v)) - (same at
     C)`` over the routes v != a one nucleotide from C's codon (mu held at arrival). Ancestors A = the earlier
     frames before P that still carry a: the substitution ``log phi(gamma_A(a->b)) - log phi(gamma_P(a->b))`` and
     the other alternatives (the onward form from P's codon, excluding b). ``specific`` = own pair - alternatives.
  2  **Reversion share of the next change.** The next amino-acid change at i (step u, X = F_{u-1}): observed is
     ``new == a``; expected is a's share of X's one-nucleotide nonsynonymous moves at i, ``mu_X * phi(gamma)``,
     with gamma from X (current) or from C (frozen at arrival), for the oracle (current = the exact law) and the
     model, and mutation only. A walk is one lineage, so each substitution has at most one event; current - frozen
     on the same events is the change along the lineage (``*_gap``).
  3  **Forward vs reverse.** On every nonsynonymous step: gamma_P(a->b) against gamma_C(b->a). The oracle's dg is
     exactly antisymmetric; the model has no such constraint.

Subcommands (heavy imports are lazy, so each runs in its own env):

    entrenchment.py folds --eval climb.npz --upstream <mirror> --out folds.npz [--cache <dir>] [--cores 8]   # prep env
    entrenchment.py score --eval climb.npz --ckpt <weights dir> --card <card.json> --out scores/<run>.npz     # manifold env
    entrenchment.py run --eval climb.npz --folds folds.npz --scores <s0.npz> ... --climb-scores <s0.npz> ... --out summary.json
    entrenchment.py self-test

``folds`` folds every distinct walk protein and every protein the analysis reads that is not a one-nucleotide
neighbour of its frame (found by running the analysis walk itself), plus a seeded sample of neighbours as a check
on the climb set's dg. ``score`` writes each walk frame's full log-softmax (18 x 20) and mu-head u (12).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from climb_summary import log_phi, rel_fix  # noqa: E402
from entrenchment_stats import Binned, _f, bin_labels, logsumexp  # noqa: E402

L, NC = 18, 162
NONSENSE, SYNONYMOUS, NONSYN = -2, -1, 0
WALK_ARMS = ("trajectory", "ligand")
ARMS = WALK_ARMS + ("all",)
PHASES = ("plateau", "climb")
EDGES = (1, 2, 3, 5, 9)                     # divergence bins along lineages: 1, 2, 3-4, 5-8, 9+
EV_EDGES = (0,) + EDGES                     # event bins add 0: the next change at i before any other change
HIST_EDGES = tuple(round(-12.0 + 0.25 * j, 2) for j in range(81))   # forward / reverse model gamma, -12..8
N_CHECK = 2000                              # neighbour proteins re-folded as a check on the climb set's dg


SEED = re.compile(r"_s\d+$")                # per-seed quantities (point estimates only, no intervals)


def phi_inv_log(lr, iters=80):
    """The gamma with log phi(gamma) = lr (climb_summary.phi_inv from the log side, so very deleterious steps stay
    finite instead of underflowing to -inf)."""
    lr = np.asarray(lr, dtype=float)
    lo, hi = np.full(lr.shape, -5000.0), np.full(lr.shape, 5000.0)
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        up = log_phi(mid) < lr
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(np.isfinite(lr), (lo + hi) / 2.0, -np.inf)


def log_rel_fix(dg, ne):
    """log(Ne * P_fix(dg)) under the v2 (haploid) law, stable in both tails (log of climb_summary.rel_fix)."""
    s = np.asarray(dg, dtype=float)
    ne = float(ne)
    x = 2.0 * ne * s
    out = np.zeros_like(s)
    pos, neg = s > 0, s < 0
    sp, xp = s[pos], x[pos]
    out[pos] = np.log(ne) + np.log(-np.expm1(-2.0 * sp)) - np.log(-np.expm1(-xp))
    sn, xn = s[neg], x[neg]                  # (e^{-2s} - 1) / (e^{-x} - 1), both > 0
    out[neg] = np.log(ne) + (-2.0 * sn + np.log(-np.expm1(2.0 * sn))) - (-xn + np.log(-np.expm1(xn)))
    out[np.isneginf(s)] = -np.inf
    return out


# ---------------------------------------------------------------------------------------------- the walks

class Walks:
    """The climb set's walks as (walk, frame) arrays; frame f = the keyframe of step f + 1 (F_f)."""

    def __init__(self, ev):
        arm, lig, ne, q, rows = [], [], [], [], []
        for s in range(len(ev["seg_arm"])):
            if str(ev["seg_arm"][s]) not in WALK_ARMS:
                continue
            a, b = int(ev["seg_start"][s]), int(ev["seg_stop"][s])
            unit, step = ev["unit"][a:b], ev["step"][a:b]
            for u in np.unique(unit):
                r = a + np.flatnonzero(unit == u)
                r = r[np.argsort(step[r - a], kind="stable")]
                if not (ev["step"][r] == np.arange(1, 101)).all() or not (ev["source"][r] == 1).all():
                    raise ValueError(f"segment {s} unit {u}: not a whole walk")
                arm.append(str(ev["seg_arm"][s])); lig.append(str(ev["seg_ligand"][s]))
                ne.append(int(ev["seg_ne"][s])); q.append(np.asarray(ev["seg_q_true"][s], float)); rows.append(r)
        self.arm, self.ligand = np.array(arm, dtype=object), np.array(lig, dtype=object)
        self.ne, self.q, self.rows = np.array(ne), np.array(q), np.array(rows)
        self.n, self.nf = self.rows.shape
        R = self.rows.ravel()

        def take(key, dt=None):
            x = ev[key][R]
            return (x.astype(dt) if dt else x).reshape((self.n, self.nf) + x.shape[1:])
        self.tok = take("tokens", np.int16)
        self.cp, self.cv, self.roles, self.mut = take("cand_p"), take("cand_v", np.int16), take("roles"), take("mut_idx")
        self.tix = take("tix", np.int64)
        self.dg = take("dg")
        self.ptrue = take("p_true")

    def block(self, w, f, i):
        """Frame f's one-nucleotide nonsynonymous routes at site i: (candidate columns, target residues, mutation types)."""
        c = np.arange(9 * i, 9 * i + 9)
        c = c[self.roles[w, f, c] == NONSYN]
        return c, self.cv[w, f, c].astype(np.int64), self.mut[w, f, c].astype(np.int64)

    def protein_bytes(self, w, f, i=None, v=None):
        p = self.tok[w, f].astype(np.uint8)
        if i is not None:
            p = p.copy()
            p[i] = v
        return p.tobytes()


# ---------------------------------------------------------------------------------------------- oracle g

class Oracle:
    """dg of x[i <- v] at walk frames: the climb set's dg when v is a one-nucleotide neighbour of the frame's codon,
    else g(x[i <- v]) - g(x) from the extra folds (``extra``: {ligand: {protein bytes: g}}). ``collect`` records
    the misses (and returns 0) instead: the fold list of ``folds``."""

    def __init__(self, walks: Walks, extra=None, collect=False):
        self.W, self.extra, self.collect = walks, extra or {}, collect
        self.missing = {}

    def delta(self, w, fs, i, v):
        W = self.W
        fs = np.atleast_1d(np.asarray(fs, dtype=np.int64))
        out = np.zeros(fs.size)
        same = W.tok[w, fs, i] == v
        cols = np.arange(9 * i, 9 * i + 9)
        hit = (W.cv[w][fs[:, None], cols[None, :]] == v) & (W.roles[w][fs[:, None], cols[None, :]] == NONSYN)
        has = hit.any(1)
        j = cols[hit.argmax(1)]
        out[has] = W.dg[w, fs[has], j[has]]
        lig = W.ligand[w]
        for n in np.flatnonzero(~has & ~same):
            key = W.protein_bytes(w, int(fs[n]), i, v)
            if self.collect:
                self.missing.setdefault(lig, set()).add(key)
            else:
                ex = self.extra[lig]
                out[n] = ex[key] - ex[W.protein_bytes(w, int(fs[n]))]
        return out


class FnOracle:
    """The self-test's oracle: dg from a fitness function of the protein (no folds)."""

    def __init__(self, walks: Walks, gfun):
        self.W, self.gfun = walks, gfun

    def delta(self, w, fs, i, v):
        out = []
        for f in np.atleast_1d(fs):
            p = self.W.tok[w, int(f)].copy()
            g0 = self.gfun(p)
            p[i] = v
            out.append(self.gfun(p) - g0)
        return np.asarray(out, dtype=float)


# ---------------------------------------------------------------------------------------------- the analysis

def names(prefix_pairs, n_seeds):
    out = []
    for nm in prefix_pairs:
        out += [f"oracle_{nm}", f"model_{nm}"]
    for nm in prefix_pairs[:2]:
        out += [f"model_{nm}_s{s}" for s in range(n_seeds)]
    return tuple(out)


SHARE_BASE = ("observed", "oracle_current", "oracle_frozen", "model_current", "model_frozen", "mutation_only",
              "oracle_gap", "model_gap")


def share_names(n_seeds):
    return SHARE_BASE + tuple(f"model_{q}_s{s}" for q in ("current", "frozen") for s in range(n_seeds))


def _mgam(m, w, fs, i, frm, to):
    """The model's gamma(frm -> to) at site i of frames fs (to: scalar or array)."""
    LP = m["LP"][w][np.atleast_1d(fs), i]
    return m["kappa"] * (LP[:, to] - LP[:, [frm]] if np.ndim(to) else LP[:, to] - LP[:, frm])


def _oracle_rate(O, w, fs, i, vs, logq, ne):
    """log sum_routes q * Ne*P_fix(dg(x[i<-v])) per frame (routes vs with log weights logq)."""
    uv = np.unique(vs)
    d = {v: log_rel_fix(O.delta(w, fs, i, v), ne) for v in uv}
    return logsumexp(np.stack([logq[r] + d[v] for r, v in enumerate(vs)], 1), axis=1)


def _model_rate(m, w, fs, i, frm, vs, logmu):
    g = _mgam(m, w, fs, i, frm, vs)                    # (n, routes)
    return logsumexp(logmu[None, :] + log_phi(g), axis=1)


def _share(logw, isrev):
    return float(np.exp(logsumexp(logw[isrev]) - logsumexp(logw))) if isrev.any() else 0.0


def analyze(W: Walks, O, models, plateau_from):
    """Sections 1-3 over every focal substitution of every walk. ``models``: per seed {LP (n,100,18,20),
    U (n,100,12), kappa}. Returns {phase: Binned} for descendants and ancestors, the event table and the forward /
    reverse table."""
    S = len(models)
    dn, an = names(("reversion", "onward", "specific"), S), names(("substitution", "alternatives", "specific"), S)
    desc = {ph: Binned(EDGES, dn, stat="median") for ph in PHASES}
    anc = {ph: Binned(EDGES, an, stat="median") for ph in PHASES}
    shn = share_names(S)
    ev = {k: [] for k in ("phase", "arm", "group", "k", "step") + shn}
    asym = {k: [] for k in ("phase", "arm", "group", "ne", "oracle_dg_fwd", "oracle_dg_rev", "model_fwd", "model_rev")}
    n_focal = {ph: {a: 0 for a in WALK_ARMS} for ph in PHASES}
    other = ~np.eye(L, dtype=bool)
    for w in range(W.n):
        arm, grp, ne = W.arm[w], W.ligand[w], float(W.ne[w])
        logq = np.log(W.q[w])
        tixw = W.tix[w]
        site_of = W.cp[w, np.arange(W.nf), tixw]
        nonsyn_step = W.roles[w, np.arange(W.nf), tixw] == NONSYN          # step f + 1 is nonsynonymous
        mu = [np.exp(m["U"][w] - m["U"][w].mean(-1, keepdims=True)) for m in models]   # (100, 12) per seed
        for t in range(1, W.nf):                                             # step t: P = F_{t-1} -> C = F_t
            P, C = t - 1, t
            if not nonsyn_step[P]:
                continue
            j0 = int(tixw[P])
            i = int(W.cp[w, P, j0])
            a, b = int(W.tok[w, P, i]), int(W.cv[w, P, j0])
            ph = "plateau" if t >= plateau_from else "climb"
            n_focal[ph][arm] += 1
            # 3. forward / reverse
            d_fwd = float(W.dg[w, P, j0])
            d_rev = float(O.delta(w, [C], i, a)[0])
            asym["phase"].append(ph); asym["arm"].append(arm); asym["group"].append(grp)
            asym["oracle_dg_fwd"].append(d_fwd); asym["oracle_dg_rev"].append(d_rev)
            asym["ne"].append(ne)
            asym["model_fwd"].append([float(_mgam(m, w, [P], i, a, b)[0]) for m in models])
            asym["model_rev"].append([float(_mgam(m, w, [C], i, b, a)[0]) for m in models])
            # the next amino-acid change at i: step u = X + 1
            later = np.arange(C, W.nf)
            hit = later[nonsyn_step[later] & (site_of[later] == i)]
            X = int(hit[0]) if hit.size else None
            D = np.arange(C + 1, (X if X is not None else W.nf - 1) + 1)
            c_cols, c_v, c_mut = W.block(w, C, i)
            onw = c_v != a
            # 1a. descendants
            if D.size:
                k = (W.tok[w, D][:, other[i]] != W.tok[w, C][other[i]]).sum(1)
                rev_o = log_rel_fix(O.delta(w, D, i, a), ne) - log_rel_fix(np.array([d_rev]), ne)[0]
                if onw.any():
                    onw_o = (_oracle_rate(O, w, D, i, c_v[onw], logq[c_mut[onw]], ne)
                             - _oracle_rate(O, w, [C], i, c_v[onw], logq[c_mut[onw]], ne)[0])
                else:
                    onw_o = np.full(D.size, np.nan)
                cols = [rev_o, onw_o, rev_o - onw_o]
                rev_m, onw_m = [], []
                for s, m in enumerate(models):
                    rev_m.append(log_phi(_mgam(m, w, D, i, b, a)) - log_phi(_mgam(m, w, [C], i, b, a))[0])
                    if onw.any():
                        lm = np.log(mu[s][C, c_mut[onw]])
                        onw_m.append(_model_rate(m, w, D, i, b, c_v[onw], lm) - _model_rate(m, w, [C], i, b, c_v[onw], lm)[0])
                    else:
                        onw_m.append(np.full(D.size, np.nan))
                V = _pack(cols, rev_m, onw_m, D.size)
                desc[ph].add(k, V, arm, grp)
            # 1b. ancestors (before P, still carrying a)
            A = []
            f = P - 1
            while f >= 0 and W.tok[w, f, i] == a:
                A.append(f)
                f -= 1
            if A:
                A = np.array(A)
                k = (W.tok[w, A][:, other[i]] != W.tok[w, P][other[i]]).sum(1)
                p_cols, p_v, p_mut = W.block(w, P, i)
                alt = p_v != b
                sub_o = log_rel_fix(O.delta(w, A, i, b), ne) - log_rel_fix(np.array([d_fwd]), ne)[0]
                if alt.any():
                    alt_o = (_oracle_rate(O, w, A, i, p_v[alt], logq[p_mut[alt]], ne)
                             - _oracle_rate(O, w, [P], i, p_v[alt], logq[p_mut[alt]], ne)[0])
                else:
                    alt_o = np.full(A.size, np.nan)
                sub_m, alt_m = [], []
                for s, m in enumerate(models):
                    sub_m.append(log_phi(_mgam(m, w, A, i, a, b)) - log_phi(_mgam(m, w, [P], i, a, b))[0])
                    if alt.any():
                        lm = np.log(mu[s][P, p_mut[alt]])
                        alt_m.append(_model_rate(m, w, A, i, a, p_v[alt], lm) - _model_rate(m, w, [P], i, a, p_v[alt], lm)[0])
                    else:
                        alt_m.append(np.full(A.size, np.nan))
                anc[ph].add(k, _pack([sub_o, alt_o, sub_o - alt_o], sub_m, alt_m, A.size), arm, grp)
            # 2. the event
            if X is not None:
                x_cols, x_v, x_mut = W.block(w, X, i)
                new = int(W.cv[w, X, tixw[X]])
                isrev = x_v == a
                pt = W.ptrue[w, X, x_cols]
                lq = logq[x_mut]
                o_cur = float(pt[isrev].sum() / pt.sum()) if isrev.any() else 0.0
                o_frz = _share(lq + np.stack([log_rel_fix(O.delta(w, [C], i, v), ne)[0] for v in x_v]), isrev)
                m_cur, m_frz = [], []
                for s, m in enumerate(models):
                    lm = np.log(mu[s][X, x_mut])
                    m_cur.append(_share(lm + log_phi(_mgam(m, w, [X], i, b, x_v)[0]), isrev))
                    m_frz.append(_share(lm + log_phi(_mgam(m, w, [C], i, b, x_v)[0]), isrev))
                mc = float(np.mean(m_cur)) if S else np.nan
                mf = float(np.mean(m_frz)) if S else np.nan
                vals = {"observed": float(new == a), "oracle_current": o_cur, "oracle_frozen": o_frz,
                        "model_current": mc, "model_frozen": mf, "mutation_only": _share(lq, isrev),
                        "oracle_gap": o_cur - o_frz, "model_gap": mc - mf}
                for s in range(S):
                    vals[f"model_current_s{s}"] = m_cur[s]
                    vals[f"model_frozen_s{s}"] = m_frz[s]
                ev["phase"].append(ph); ev["arm"].append(arm); ev["group"].append(grp); ev["step"].append(X + 1)
                ev["k"].append(int((W.tok[w, X][other[i]] != W.tok[w, C][other[i]]).sum()))
                for q in shn:
                    ev[q].append(vals[q])
    ev = {k: np.asarray(v, dtype=object if k in ("phase", "arm", "group") else float) for k, v in ev.items()}
    asym = {k: np.asarray(v, dtype=object if k in ("phase", "arm", "group") else float) for k, v in asym.items()}
    for side in ("fwd", "rev"):                                  # the oracle's phi-equivalent gamma
        lr = np.empty(asym["ne"].size)
        for ne in np.unique(asym["ne"]):
            m = asym["ne"] == ne
            lr[m] = log_rel_fix(asym[f"oracle_dg_{side}"][m], ne)
        asym[f"oracle_{side}"] = phi_inv_log(lr)
    return desc, anc, ev, asym, n_focal


def _pack(oracle_cols, own_m, alt_m, n):
    """Rows for Binned: oracle (own, alt, specific) and model (seed mean of own, alt, specific) interleaved as
    ``names`` orders them, then each seed's own and alt."""
    S = len(own_m)
    if S:
        own, alt = np.mean(own_m, 0), np.mean(alt_m, 0)
        model_cols = [own, alt, own - alt]
    else:
        model_cols = [np.full(n, np.nan)] * 3
    cols = []
    for o, m in zip(oracle_cols, model_cols):
        cols += [o, m]
    cols += list(own_m) + list(alt_m)
    return np.column_stack(cols)


def asym_stats(f, r):
    f, r = np.asarray(f, float), np.asarray(r, float)
    ok = np.isfinite(f) & np.isfinite(r)
    f, r = f[ok], r[ok]
    if not f.size:
        return {"n": 0}
    return {"n": int(f.size), "forward_median": _f(np.median(f), 3), "reverse_median": _f(np.median(r), 3),
            "sum_median": _f(np.median(f + r), 3), "frac_forward_pos": _f(np.mean(f > 0), 4),
            "frac_reverse_pos": _f(np.mean(r > 0), 4), "frac_both_pos": _f(np.mean((f > 0) & (r > 0)), 4),
            "corr_forward_neg_reverse": _f(np.corrcoef(f, -r)[0, 1], 4) if f.size > 2 else None}


def asym_summary(asym, S):
    edges = np.asarray(HIST_EDGES)
    out = {"hist_edges": list(HIST_EDGES)}
    mf = np.asarray(asym["model_fwd"], float).reshape(-1, S) if S else None
    mr = np.asarray(asym["model_rev"], float).reshape(-1, S) if S else None
    for ph in PHASES:
        out[ph] = {}
        for arm in ARMS:
            m = (asym["phase"] == ph) & ((asym["arm"] == arm) if arm != "all" else True)
            cell = {"oracle": asym_stats(asym["oracle_fwd"][m], asym["oracle_rev"][m]),
                    "oracle_dg_sum_max_abs": _f(np.max(np.abs(asym["oracle_dg_fwd"][m] + asym["oracle_dg_rev"][m]))
                                                if m.any() else None, 9)}
            if S:
                f, r = mf[m].mean(1), mr[m].mean(1)
                cell["model"] = asym_stats(f, r)
                cell["model_seeds"] = [asym_stats(mf[m, s], mr[m, s]) for s in range(S)]
                H, _, _ = np.histogram2d(f, r, bins=[edges, edges])
                cell["hist"] = {"counts": H.astype(int).tolist(), "n_outside": int(m.sum()) - int(H.sum())}
            out[ph][arm] = cell
    return out


def share_summary(ev, S, B, seed):
    out = {}
    for j, ph in enumerate(PHASES):
        bn = Binned(EV_EDGES, share_names(S), stat="mean")
        m = ev["phase"] == ph
        for n in np.flatnonzero(m):
            bn.add([int(ev["k"][n])], np.array([[ev[q][n] for q in share_names(S)]]), ev["arm"][n], ev["group"][n])
        out[ph] = bn.summary(B, seed + 101 * j, ARMS, boot=SHARE_BASE)
    return out


# ---------------------------------------------------------------------------------------------- folds

def _fold_task(task):
    key, prots, path = task
    if not pathlib.Path(path).exists():
        import lattice as lt
        lt._trellis()
        from trellis.fitness import compute_fitness_batch
        res = compute_fitness_batch(prots, lt._ligand(key), lt._mj(), lt.TEMPERATURE, db=lt._db(key))
        g = np.array([r.fitness for r in res], dtype=np.float64)
        lt._db.cache_clear()                                     # one ligand per task: ~250 MB conformation DB
        tmp = pathlib.Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, g=g)
        tmp.rename(path)
    return key


def folds(args):
    import lattice as lt
    t0 = time.time()
    ev = dict(np.load(args.eval))
    W = Walks(ev)
    O = Oracle(W, collect=True)
    analyze(W, O, [], args.plateau_from)
    need = {}                                                    # ligand -> {protein bytes: kind}
    for w in range(W.n):                                         # every walk frame's own protein (kind 0)
        d = need.setdefault(W.ligand[w], {})
        for f in range(W.nf):
            d.setdefault(W.protein_bytes(w, f), 0)
    n_frames = sum(len(d) for d in need.values())
    for lig, keys in O.missing.items():                          # the analysis's non-neighbour mutants (kind 1)
        d = need.setdefault(lig, {})
        for k in keys:
            d.setdefault(k, 1)
    n_missing = sum(len(v) for v in O.missing.values())
    rng = np.random.default_rng(args.seed)                       # neighbours as a check on the climb dg (kind 2)
    checks = []
    for _ in range(N_CHECK):
        w, f = int(rng.integers(W.n)), int(rng.integers(W.nf))
        c = np.flatnonzero(W.roles[w, f] == NONSYN)
        j = int(c[rng.integers(c.size)])
        key = W.protein_bytes(w, f, int(W.cp[w, f, j]), int(W.cv[w, f, j]))
        need[W.ligand[w]].setdefault(key, 2)
        checks.append((w, f, j))
    total = sum(len(d) for d in need.values())
    print(f"folds: {W.n} walks; {n_frames} distinct frame proteins, {n_missing} non-neighbour mutants the analysis "
          f"reads, {N_CHECK} neighbour checks -> {total} proteins over {len(need)} ligands", flush=True)
    man = lt.load_manifest(pathlib.Path(args.upstream) / "parameters.json")
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tasks, order = [], []
    for lig in sorted(need, key=lambda k: int(k[1:])):
        lt.register(lt.by_key(man, lig))
        keys = sorted(need[lig])
        prots = ["".join(lt.AA_ORDER[x] for x in np.frombuffer(k, dtype=np.uint8)) for k in keys]
        path = cache / f"{lig}-{hashlib.sha1(''.join(prots).encode()).hexdigest()[:16]}.npz"
        order.append((lig, keys, path))
        if not path.exists():
            tasks.append((lig, prots, str(path)))
    print(f"folding {sum(len(t[1]) for t in tasks)} proteins in {len(tasks)} ligand tasks on {args.cores} cores "
          f"({len(order) - len(tasks)}/{len(order)} cached)", flush=True)
    if args.dry_run:
        return 0
    if tasks:
        import multiprocessing as mp
        lt._mj()
        with mp.get_context("fork").Pool(args.cores) as pool:
            for n, _ in enumerate(pool.imap_unordered(_fold_task, tasks)):
                if (n + 1) % 10 == 0 or n + 1 == len(tasks):
                    print(f"  folded {n + 1}/{len(tasks)} ligands ({time.time() - t0:.0f}s)", flush=True)
    L_, P_, G_, K_ = [], [], [], []
    for lig, keys, path in order:
        g = np.load(path)["g"]
        assert g.size == len(keys)
        L_ += [lig] * len(keys)
        P_.append(np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(-1, L))
        G_.append(g)
        K_ += [need[lig][k] for k in keys]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, ligand=np.array(L_), protein=np.concatenate(P_), g=np.concatenate(G_),
                        kind=np.array(K_, np.int8), check=np.array(checks, np.int64),
                        meta=np.array(json.dumps({"eval": args.eval, "seed": args.seed, "n_check": N_CHECK,
                                                  "plateau_from": args.plateau_from})))
    tmp.rename(out)
    print(f"wrote {out}: {len(L_)} proteins; {time.time() - t0:.0f}s", flush=True)
    return 0


def load_extra(path):
    z = np.load(path)
    extra = {}
    for lig, p, g in zip(z["ligand"], z["protein"], z["g"]):
        extra.setdefault(str(lig), {})[p.tobytes()] = float(g)
    return extra, z


# ---------------------------------------------------------------------------------------------- score

def score(args):
    import torch
    from manifold.eval.card import load_card_model
    import card

    if args.threads:
        torch.set_num_threads(args.threads)
    t0 = time.time()
    ev = dict(np.load(args.eval))
    W = Walks(ev)
    rows = W.rows.ravel()
    kappa = float(json.loads(pathlib.Path(args.card).read_text())["kappa"])
    sc = card.Scorer(load_card_model(args.ckpt, device=args.device), args.device)
    K = rows.size
    LP = np.empty((K, L, 20), np.float32)
    U = np.empty((K, 12), np.float32)
    with torch.no_grad():
        for a in range(0, K, args.chunk):
            r = rows[a:a + args.chunk]
            tok = torch.as_tensor(ev["tokens"][r], dtype=torch.long, device=args.device)
            LP[a:a + r.size] = torch.log_softmax(sc.model.trunk(tok, None, None).float(), dim=-1).cpu().numpy()
            U[a:a + r.size] = sc.u(ev["kf_nt"][r]).cpu().numpy()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rows=rows, logp=LP, u=U,
                        meta=np.array(json.dumps({"ckpt": args.ckpt, "card": args.card, "kappa": kappa})))
    print(f"{pathlib.Path(args.ckpt).name}: kappa={kappa:.4f}, {K} walk frames -> {out} ({time.time() - t0:.0f}s)",
          flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- run

def anchors(W: Walks, ev, models, climb_scores, extra, fz):
    """Hard checks: the model's gamma and nonsyn information gain at every walk candidate equal the climb scores'
    (the same trunk, kappa and mu head); the oracle's chain g(F_f) + dg = g(F_{f+1}); the re-folded neighbours equal
    g(frame) + dg; the climb set's p_true is the v2 law on its dg."""
    out = {}
    rows = W.rows.ravel()
    cp, cv = ev["cand_p"][rows].astype(np.int64), ev["cand_v"][rows].astype(np.int64)
    roles, mut = ev["roles"][rows], ev["mut_idx"][rows].astype(np.int64)
    tok = ev["tokens"][rows].astype(np.int64)
    ns = roles == NONSYN
    p = np.maximum(cp, 0)
    for s, (m, cs) in enumerate(zip(models, climb_scores)):
        LP = m["LP"].reshape(-1, L, 20)
        lpv = np.take_along_axis(LP.reshape(len(rows), -1), p * 20 + cv, 1)
        lpr = np.take_along_axis(LP.reshape(len(rows), -1), p * 20 + np.take_along_axis(tok, p, 1), 1)
        gam = m["kappa"] * (lpv - lpr)
        dgam = np.abs(np.where(ns, gam - cs["g_cand"][rows], 0.0)).max()
        U = m["U"].reshape(-1, 12)
        mu = np.exp(U - U.mean(-1, keepdims=True))[np.arange(len(rows))[:, None], mut]
        w = np.where(roles == NONSENSE, 0.0, mu * np.exp(log_phi(np.where(ns, gam, 0.0))))
        wn = np.where(ns, w, 0.0)
        with np.errstate(divide="ignore"):
            ig = np.log(wn / wn.sum(1, keepdims=True)) + np.log(ns.sum(1, keepdims=True))
        dig = np.abs(np.where(ns, ig - cs["ig_cand"][rows], 0.0)).max()
        out[f"seed{s}"] = {"gamma_max_abs": _f(dgam, 7), "ig_max_abs": _f(dig, 7),
                           "kappa_climb": _f(json.loads(str(cs["meta"]))["kappa"], 9), "kappa": _f(m["kappa"], 9)}
        if dgam > 1e-3 or dig > 1e-3 or abs(json.loads(str(cs["meta"]))["kappa"] - m["kappa"]) > 1e-9:
            sys.exit(f"entrenchment: seed {s} disagrees with its climb scores: {out[f'seed{s}']}")
    # the oracle chain along every walk, and the neighbour checks
    gk = np.array([[extra[W.ligand[w]][W.protein_bytes(w, f)] for f in range(W.nf)] for w in range(W.n)])
    step = W.dg[np.arange(W.n)[:, None], np.arange(W.nf - 1)[None, :], W.tix[:, :-1]].astype(float)
    syn = W.roles[np.arange(W.n)[:, None], np.arange(W.nf - 1)[None, :], W.tix[:, :-1]] == SYNONYMOUS
    chain = np.abs(gk[:, 1:] - gk[:, :-1] - np.where(syn, 0.0, step)).max()
    chk = fz["check"]
    nb = np.array([extra[W.ligand[w]][W.protein_bytes(w, f, int(W.cp[w, f, j]), int(W.cv[w, f, j]))]
                   - gk[w, f] - float(W.dg[w, f, j]) for w, f, j in chk])
    out["oracle"] = {"chain_max_abs": _f(chain, 7), "neighbour_checks": int(len(chk)),
                     "neighbour_max_abs": _f(np.abs(nb).max(), 7)}
    # p_true is the v2 law on dg (q by mutation type, haploid fixation at Ne, nonsense 0)
    rel = 0.0
    for w in range(W.n):
        r = rel_fix(W.dg[w].astype(float), np.full((W.nf, NC), float(W.ne[w])))
        pw = np.where(W.roles[w] == NONSENSE, 0.0, W.q[w][W.mut[w].astype(np.int64)] * r)
        pw = pw / pw.sum(1, keepdims=True)
        rel = max(rel, float(np.abs(pw - W.ptrue[w]).max()))
    out["oracle"]["p_true_max_abs"] = _f(rel, 9)
    if chain > 1e-4 or np.abs(nb).max() > 1e-4 or rel > 1e-6:
        sys.exit(f"entrenchment: oracle anchors failed: {out['oracle']}")
    return out


def run(args):
    t0 = time.time()
    ev = dict(np.load(args.eval))
    W = Walks(ev)
    extra, fz = load_extra(args.folds)
    models = []
    for path in args.scores:
        z = np.load(path)
        if not np.array_equal(z["rows"], W.rows.ravel()):
            sys.exit(f"entrenchment: {path} rows differ from the walks")
        models.append({"LP": z["logp"].reshape(W.n, W.nf, L, 20).astype(np.float64),
                       "U": z["u"].reshape(W.n, W.nf, 12).astype(np.float64),
                       "kappa": float(json.loads(str(z["meta"]))["kappa"]), "name": pathlib.Path(path).stem})
    climb = []
    for path in args.climb_scores:
        z = np.load(path)
        climb.append({"g_cand": z["g_cand"], "ig_cand": z["ig_cand"], "meta": z["meta"]})
    print(f"walks {W.n} ({', '.join(f'{a} {int((W.arm == a).sum())}' for a in WALK_ARMS)}); models "
          f"{[m['name'] for m in models]}; {time.time() - t0:.0f}s", flush=True)
    anc_ = anchors(W, ev, models, climb, extra, fz)
    print(f"anchors: {json.dumps(anc_)}", flush=True)
    O = Oracle(W, extra=extra)
    t1 = time.time()
    desc, anc, evt, asym, n_focal = analyze(W, O, models, args.plateau_from)
    print(f"walked {sum(sum(v.values()) for v in n_focal.values())} focal substitutions, {evt['k'].size} events; "
          f"{time.time() - t1:.0f}s", flush=True)
    S = len(models)
    boot_d = {n for n in desc[PHASES[0]].names if not SEED.search(n)}
    boot_a = {n for n in anc[PHASES[0]].names if not SEED.search(n)}
    rates = {ph: {"descendants": desc[ph].summary(args.boot, args.seed + 11 * j, ARMS, boot=boot_d),
                  "ancestors": anc[ph].summary(args.boot, args.seed + 11 * j + 5, ARMS, boot=boot_a)}
             for j, ph in enumerate(PHASES)}
    share = share_summary(evt, S, args.boot, args.seed + 1000)
    asm = asym_summary(asym, S)
    counts = {ph: {arm: {"focal": n_focal[ph][arm],
                         "events": int(((evt["phase"] == ph) & (evt["arm"] == arm)).sum())} for arm in WALK_ARMS}
              for ph in PHASES}

    lab, ev_lab = bin_labels(EDGES), bin_labels(EV_EDGES)
    for ph in PHASES:
        for side, own, alt in (("ancestors", "substitution", "alternatives"), ("descendants", "reversion", "onward")):
            for arm in ARMS:
                r = rates[ph][side][arm]
                print(f"\n[{ph}] {side} [{arm}]  median log fold change from arrival [95% CI] (n substitutions)",
                      flush=True)
                for j, lb in enumerate(lab):
                    cells = []
                    for nm in (own, alt, "specific"):
                        o, m = r[f"oracle_{nm}"][j], r[f"model_{nm}"][j]
                        cells.append(f"{nm} oracle {o['median']} [{o['lo']}, {o['hi']}] model {m['median']} "
                                     f"[{m['lo']}, {m['hi']}]")
                    print(f"  {lb:>4} ({r[f'oracle_{own}'][j]['n']:5d})  " + " | ".join(cells), flush=True)
        for arm in ARMS:
            r = share[ph][arm]
            print(f"\n[{ph}] reversion share [{arm}]", flush=True)
            print("   bin events  " + "  ".join(f"{q:>14}" for q in SHARE_BASE), flush=True)
            for j, lb in enumerate(ev_lab):
                print(f"  {lb:>4} {r['observed'][j]['n']:6d}  " + "  ".join(
                    f"{r[q][j]['mean'] if r[q][j]['mean'] is not None else float('nan'):14.3f}" for q in SHARE_BASE),
                    flush=True)
            gaps = [f"{lb}: oracle {r['oracle_gap'][j]['mean']} [{r['oracle_gap'][j]['lo']}, "
                    f"{r['oracle_gap'][j]['hi']}] model {r['model_gap'][j]['mean']} [{r['model_gap'][j]['lo']}, "
                    f"{r['model_gap'][j]['hi']}]" for j, lb in enumerate(ev_lab)]
            print("   current - frozen: " + "; ".join(gaps), flush=True)
        for arm in ARMS:
            c = asm[ph][arm]
            print(f"\n[{ph}] forward/reverse [{arm}]: oracle {c['oracle']}; dg sum max {c['oracle_dg_sum_max_abs']}; "
                  f"model {c.get('model')}; model gamma outside the histogram {c.get('hist', {}).get('n_outside')}",
                  flush=True)

    out = {
        "_meta": {"edges": list(EDGES), "labels": lab, "event_edges": list(EV_EDGES), "event_labels": ev_lab,
                  "n_other_sites": L - 1, "plateau_from": args.plateau_from, "phases": list(PHASES),
                  "arms": list(ARMS), "models": [m["name"] for m in models],
                  "kappa": [m["kappa"] for m in models], "boot": args.boot, "seed": args.seed,
                  "share_models": list(SHARE_BASE), "anchors": anc_,
                  "inputs": {"eval": args.eval, "folds": args.folds, "scores": args.scores},
                  "runtime_s": round(time.time() - t0)},
        "counts": counts,
        "rates": rates,
        "share": share,
        "asymmetry": asm,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"\nwrote {args.out}; {time.time() - t0:.0f}s total", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- self-test

def _toy_walk(steps, start, code):
    """A climb-set-like dict for one 100-step walk from ``start`` (54 nt) through ``steps`` [(nt pos, base)]."""
    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    mut_order = ("AC", "AG", "AT", "CA", "CG", "CT", "GA", "GC", "GT", "TA", "TC", "TG")

    def prot(d):
        return "".join(code[d[3 * j:3 * j + 3]] for j in range(L))
    frames = [start]
    for pos, base in steps:
        d = frames[-1]
        assert d[pos] != base
        frames.append(d[:pos] + base + d[pos + 1:])
    assert len(frames) == 101 and all("*" not in prot(d) for d in frames)
    cols = {k: [] for k in ("tokens", "kf_nt", "cand_p", "cand_v", "roles", "mut_idx", "tix")}
    for f in range(100):
        d, p0 = frames[f], prot(frames[f])
        cp, cv, ro, mi = [], [], [], []
        for pos in range(3 * L):
            for base in "ACGT":
                if base == d[pos]:
                    continue
                m = d[:pos] + base + d[pos + 1:]
                p1 = prot(m)
                mi.append(mut_order.index(d[pos] + base))
                if "*" in p1:
                    cp.append(NONSENSE); cv.append(0); ro.append(NONSENSE)
                elif p1 == p0:
                    cp.append(SYNONYMOUS); cv.append(0); ro.append(SYNONYMOUS)
                else:
                    j = pos // 3
                    cp.append(j); cv.append(aa_order.index(p1[j])); ro.append(NONSYN)
        pos, base = steps[f]
        cols["tix"].append(3 * pos + [x for x in "ACGT" if x != frames[f][pos]].index(base))
        cols["tokens"].append([aa_order.index(x) for x in p0]); cols["kf_nt"].append(["ACGT".index(x) for x in d])
        cols["cand_p"].append(cp); cols["cand_v"].append(cv); cols["roles"].append(ro); cols["mut_idx"].append(mi)
    return {k: np.array(v) for k, v in cols.items()}, [prot(d) for d in frames]


def self_test(_args):
    sys.path.insert(0, str(HERE.parents[1] / "scripts" / "vendor"))
    from candidates import CODON_TABLE

    aa_order = "ACDEFGHIKLMNPQRSTVWY"
    A_, S_, G_ = aa_order.index("A"), aa_order.index("S"), aa_order.index("G")
    start = "GCT" * L                                            # all Ala
    # step 1: site 3 A->G (an ancestor-side change); 2: site 0 A->S (focal); 3: site 1 A->G (the partner);
    # 4: site 5 synonymous; 5: site 0 S->A (the reversion event); 6..100: synonymous toggles at site 10
    steps = [(3 * 3 + 1, "G"), (0, "T"), (3 + 1, "G"), (3 * 5 + 2, "C"), (0, "G")]
    tog = 3 * 10 + 2
    for n in range(95):
        steps.append((tog, "C" if n % 2 == 0 else "T"))
    cols, prots = _toy_walk(steps, start, CODON_TABLE)
    rng = np.random.default_rng(0)
    h = rng.normal(0, 0.05, (L, 20))
    h[0, A_] = h[0, S_] = 0.0                                    # the reversion is neutral without the coupling
    ne, q = 20.0, np.ones(12)

    for coupling in (0.0, 0.3):
        def gfun(p, c=coupling):
            return float(h[np.arange(L), p].sum() + (c if (p[0] == S_ and p[1] == G_) else 0.0))
        dg = np.zeros((100, NC))
        for f in range(100):
            p0 = np.array(cols["tokens"][f])
            for j in np.flatnonzero(cols["roles"][f] == NONSYN):
                p1 = p0.copy()
                p1[cols["cand_p"][f, j]] = cols["cand_v"][f, j]
                dg[f, j] = gfun(p1) - gfun(p0)
        dg[cols["roles"] == NONSENSE] = -np.inf
        r = rel_fix(dg, np.full(dg.shape, ne))
        pt = np.where(cols["roles"] == NONSENSE, 0.0, r)
        ev = {**cols, "dg": dg.astype(np.float32), "p_true": pt / pt.sum(1, keepdims=True),
              "step": np.arange(1, 101), "unit": np.zeros(100, int), "source": np.ones(100, int),
              "seg_arm": np.array(["trajectory"]), "seg_ligand": np.array(["q0"]), "seg_start": np.array([0]),
              "seg_stop": np.array([100]), "seg_ne": np.array([int(ne)]), "seg_q_true": q[None, :]}
        W = Walks(ev)
        LP = np.zeros((1, 100, L, 20))                           # the model knows the landscape exactly
        for f in range(100):
            p = np.array(cols["tokens"][f])
            for i in range(L):
                for v in range(20):
                    p1 = p.copy()
                    p1[i] = v
                    LP[0, f, i, v] = gfun(p1)
        model = {"LP": LP, "U": np.zeros((1, 100, 12)), "kappa": 2.0 * ne}     # gamma = 2 Ne dg
        desc, anc, evt, asym, n_focal = analyze(W, FnOracle(W, gfun), [model], plateau_from=31)
        assert n_focal["climb"]["trajectory"] == 4, n_focal                 # steps 1, 2, 3, 5
        assert np.allclose(asym["oracle_dg_fwd"] + asym["oracle_dg_rev"], 0, atol=1e-6), "oracle not antisymmetric"
        focal = (evt["step"] == 5)
        assert focal.sum() == 1 and evt["observed"][focal][0] == 1.0, "the reversion event was not found"
        cur, frz = evt["oracle_current"][focal][0], evt["oracle_frozen"][focal][0]
        mcur, mfrz = evt["model_current"][focal][0], evt["model_frozen"][focal][0]
        rows = desc["climb"].rows
        rev = [r[2][0] for r in rows if np.isfinite(r[2][0])]
        mrev = [r[2][1] for r in rows if np.isfinite(r[2][1])]
        if coupling == 0.0:
            assert np.allclose(asym["model_fwd"] + asym["model_rev"], 0, atol=1e-6), "additive model not antisymmetric"
            for b in (desc, anc):
                for r in b["climb"].rows:
                    v = r[2][np.isfinite(r[2])]
                    assert np.allclose(v, 0, atol=1e-9), f"additive: nonzero rate change {r}"
            assert abs(cur - frz) < 1e-9 and abs(mcur - mfrz) < 1e-9, (cur, frz, mcur, mfrz)
        else:
            assert min(rev) < -1.0 and min(mrev) < -1.0, f"planted: reversion should fall, got {rev} / {mrev}"
            assert cur < frz - 0.01 and mcur < mfrz - 0.01, f"planted: current {cur} should be below frozen {frz}"
            # contingency: the partner (step 3, site 1 A->G) was less favored before the focal S arrived at site 0
            sub = [r[2][0] for r in anc["climb"].rows if np.isfinite(r[2][0])]
            msub = [r[2][1] for r in anc["climb"].rows if np.isfinite(r[2][1])]
            assert min(sub) < -1.0 and min(msub) < -1.0, f"planted: no contingency in ancestors {sub} / {msub}"
    lp = log_rel_fix(np.array([-3.0, -0.2, 0.0, 0.2, 3.0, -50.0]), 30.0)
    rf = np.log(rel_fix(np.array([-3.0, -0.2, 0.0, 0.2, 3.0]), np.full(5, 30.0)))
    assert np.allclose(lp[:5], rf, atol=1e-9) and np.isfinite(lp[5]) and lp[5] < -2000, (lp, rf)
    print("self-test PASS  walk parse ok; additive landscape: forward + reverse = 0, no rate change, current == "
          "frozen; planted coupling: reversion falls after the partner changes, current < frozen and the partner "
          "was disfavored before the focal arrived (oracle and model); log_rel_fix ok")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folds", help="fold the proteins the analysis reads beyond the climb set's neighbours")
    f.add_argument("--eval", required=True)
    f.add_argument("--upstream", required=True, help="the trellis-v2 mirror (its parameters.json)")
    f.add_argument("--out", required=True)
    f.add_argument("--cache", default="trellis/data/entrenchment/fold-cache")
    f.add_argument("--cores", type=int, default=8)
    f.add_argument("--plateau-from", type=int, default=31)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--dry-run", action="store_true")
    f.set_defaults(func=folds)
    s = sub.add_parser("score", help="a model's log-softmax and mu-head u at every walk frame")
    s.add_argument("--eval", required=True)
    s.add_argument("--ckpt", required=True)
    s.add_argument("--card", required=True, help="the checkpoint's trained-draw card (its kappa)")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default="cpu")
    s.add_argument("--threads", type=int, default=None)
    s.add_argument("--chunk", type=int, default=4096)
    s.set_defaults(func=score)
    r = sub.add_parser("run", help="rates around substitutions, reversion shares, asymmetry -> summary.json")
    r.add_argument("--eval", required=True)
    r.add_argument("--folds", required=True)
    r.add_argument("--scores", nargs="+", required=True)
    r.add_argument("--climb-scores", nargs="+", required=True, help="climb_score.py outputs, same models (anchors)")
    r.add_argument("--out", required=True)
    r.add_argument("--plateau-from", type=int, default=31)
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)
    t = sub.add_parser("self-test")
    t.set_defaults(func=self_test)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
