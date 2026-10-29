#!/usr/bin/env python3
"""What happens to an rbcL substitution after it fixes: entrenchment, senescence and reversion.

Under epistasis a residue's standing changes as the rest of the protein evolves. Entrenchment (Pollock et al.
2012's evolutionary Stokes shift; Shah, McCandlish & Plotkin 2015; McCandlish et al. 2016) says reverting a
substitution grows more deleterious as the background adapts to it; senescence (Stolyarova et al. 2020) says the
resident loses ground as the landscape moves on. Everything runs on a laptop from the GPU dump ``logp.rbcL.npz``
(``scripts/dump_logp.py``: every node's per-site 20-AA log-probs under the frozen model), the tree, the frozen
model's DNA-only MuHead (mu) and the context-free baseline beta (``context_gain.json``). With
``gamma_x(i:r->v) = kappa*(logp_x[i,v] - logp_x[i,r])`` at node x:

A focal substitution is a change a->b at a confident column i on an internal branch P->C (endpoint residues of
the dump, both canonical). Divergence k is the number of other confident columns at which a node differs from C
(descendants, events) or from P (ancestors), both residues non-gap. Internal nodes and branches only. Each
substitution counts once per divergence bin (its nodes or events in the bin are averaged first); rates are the
median over substitutions (a few reversions turn effectively lethal, so means follow the tail), shares the mean;
intervals resample families (each substitution's cluster is ``Tree.group(C)``, the majority descendant-tip family). Arms:
training (C in a training clade) and held-out (C in a held-out clade; its ancestors are kept inside the clade).

  1  **Rates around the substitution** (the model; log fold change from the moment of arrival, each side with
     the visible residue at i fixed). Descendants D of C reached through nodes that all keep b:
     reversion ``log phi(gamma_D(b->a)) - log phi(gamma_C(b->a))`` and onward
     ``log sum_v mu_C phi(gamma_D(b->v)) - (same at C)`` over v != a one nucleotide from C's codon (mu held at
     arrival, so selection only). Ancestors A of P that still carry a: the substitution itself
     ``log phi(gamma_A(a->b)) - log phi(gamma_P(a->b))`` and the other alternatives (the onward form from a,
     excluding b). The context-free model gives 0 by construction.
  2  **Observed reversion share.** The first change at i on each lineage below C, on an internal branch X->Y,
     to a canonical residue, by one nucleotide from X's codon: observed is ``Y[i] == a``; expected is a's share
     of X's one-nucleotide nonsynonymous moves at i, ``mu_X * phi(gamma)``, with gamma from X (the current
     background), from C (frozen at arrival; the same visible residue b), from beta (context-free) or 0
     (mutation only). Binned by k at X, and paired within substitution (events at k <= 4 vs k >= 9).
  3  **Forward/reverse asymmetry.** On internal single-amino-acid branches (C = P + b exactly):
     ``gamma_P(a->b)`` against ``gamma_C(b->a)``. A fitness function forces their sum to 0; the model has no
     such constraint.

Writes ``entrenchment.json``. ``self-test`` checks the walks and estimators on a toy tree: an additive landscape
gives exactly zero rate change, current == frozen and an antisymmetric gamma; a planted coupling (the old
residue loses favor when another site changes) shows up only after that change.

    entrenchment.py run --dump data/bundle/logp.rbcL.npz --auspice data/auspice/rbcL.auspice.json \\
        --weights data/weights/rubisco.safetensors --context-gain source-data/context/context_gain.json \\
        --out data/context/entrenchment.json
    entrenchment.py self-test
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from preference_profiles import AA, AA_IDX, Dump, confident_columns, load_beta  # noqa: E402
from context_gain import _f, compute_mu, load_mu_head, log_phi, torch_device  # noqa: E402
from effect_shifts import N_SITES, NB_AA, NB_MT, Tree, _NT  # noqa: E402
from candidates import CODON_TABLE, MUT_ORDER  # noqa: E402  (scripts/vendor)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from entrenchment_stats import Binned, bin_labels, cluster_boot, logsumexp  # noqa: E402

EDGES = (1, 2, 3, 5, 9, 17, 33)               # divergence bins along lineages: 1, 2, 3-4, 5-8, 9-16, 17-32, 33+
EV_EDGES = (0,) + EDGES                       # event bins add 0: the next change at i before any other change
EARLY, LATE = 4, 9                            # within-substitution pairing: events at k <= EARLY vs k >= LATE
ARMS = ("train", "heldout", "all")
SHARE_MODELS = ("observed", "current", "frozen", "context_free", "mutation_only")
HIST_EDGES = tuple(float(x) for x in range(-20, 51))   # forward / reverse gamma density, 1-unit bins


# ---------------------------------------------------------------------------------------------- node tables

class Columns:
    """Node x column views of the dump, keyed by tree index: residue ``R`` (AA index; -1 gap / missing / non-
    canonical), log-prob row ``RI`` into ``LP`` (-1 gap), codon ``KC`` (16a+4b+c over ACGT; -1 gap / ambiguous).
    ``conf`` are the confident columns divergence is counted over."""

    def __init__(self, R, RI, KC, LP, kappa, conf):
        self.R, self.RI, self.KC, self.LP, self.kappa = R, RI, KC, LP, float(kappa)
        self.conf = np.asarray(conf, dtype=np.int64)
        self.cmask = np.zeros(R.shape[1], dtype=bool)
        self.cmask[self.conf] = True

    @classmethod
    def from_dump(cls, dump: Dump, tree: Tree, conf):
        didx = {str(nid): n for n, nid in enumerate(dump.node_id)}
        di = np.array([didx.get(nid, -1) if nid is not None else -1 for nid in tree.ids], dtype=np.int64)
        code = np.full(128, -1, dtype=np.int8)
        for k, a in enumerate(AA):
            code[ord(a)] = k
        cp = np.frombuffer(dump.aa_ref.tobytes(), dtype=np.uint32)          # '<U1' = one UCS-4 code point each
        ref = np.where(cp < 128, code[np.minimum(cp, 127)], -1).astype(np.int8)
        nt = _NT[np.frombuffer(dump.node_nt.encode("ascii"), dtype=np.uint8)].reshape(-1, 3)
        cod = np.where((nt >= 0).all(1), 16 * nt[:, 0] + 4 * nt[:, 1] + nt[:, 2], -1).astype(np.int16)
        R = np.full((tree.n, dump.n_sites), -1, dtype=np.int8)
        RI = np.full((tree.n, dump.n_sites), -1, dtype=np.int32)
        KC = np.full((tree.n, dump.n_sites), -1, dtype=np.int16)
        for i in np.flatnonzero(di >= 0):
            n = di[i]
            u = dump.node_aa[n]
            lo, hi = dump.aa_off[u], dump.aa_off[u + 1]
            s, e = dump.node_off[n], dump.node_off[n + 1]
            cols = dump.node_col[s:e]
            R[i, cols] = ref[lo:hi]
            RI[i, cols] = np.arange(lo, hi, dtype=np.int32)
            KC[i, cols] = cod[s:e]
        obj = cls(R, RI, KC, dump.aa_logp, dump.kappa, conf)
        obj.di = di
        return obj

    def gamma(self, nodes, col, frm, to):
        rows = self.RI[nodes, col]
        return self.kappa * (self.LP[rows, to] - self.LP[rows, frm])

    def profile(self, nodes, col, frm):
        """(n, 20) gamma from resident ``frm`` to every residue at ``col``."""
        L = self.LP[self.RI[nodes, col]]
        return self.kappa * (L - L[:, [frm]])

    def diffs(self, ref, nodes):
        """Confident columns at which each node differs from node ``ref`` (both non-gap)."""
        X = self.R[nodes][:, self.conf]
        r = self.R[ref, self.conf]
        return ((X != r) & (X >= 0) & (r >= 0)).sum(1)


def routes(codon, exclude=-1):
    """One-nucleotide nonsynonymous, non-stop moves from a codon as (target AA, MUT_ORDER index), minus
    ``exclude``."""
    if codon < 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    aa, mt = NB_AA[codon], NB_MT[codon]
    ok = (aa >= 0) & (aa != exclude)
    return aa[ok], mt[ok]


def nt_changes(k1, k2):
    return sum(((int(k1) >> s) & 3) != ((int(k2) >> s) & 3) for s in (4, 2, 0))


def log_rate(prof, aa, logmu):
    """log sum over routes of mu * phi(gamma), per row of a (n, 20) gamma profile."""
    return logsumexp(logmu[None, :] + log_phi(prof[:, aa]), axis=1)


# ---------------------------------------------------------------------------------------------- tree walks

def keep_below(tree, R, c, col, b, cut=None):
    """The nodes of c's subtree reached from c through nodes that all carry b at ``col`` (c first), and the first
    breaks: nodes not carrying b whose parent is kept (the next change at the site on each lineage). ``cut``
    (a per-node bool) marks nodes of another arm; they and their subtrees are dropped, not counted as breaks
    (held-out clades are whole subtrees)."""
    nodes = np.arange(c, tree.end[c] + 1)
    other = cut[nodes] if cut is not None else np.zeros(nodes.size, dtype=bool)
    brk = nodes[(R[nodes, col] != b) | other]
    diff = np.zeros(nodes.size + 1, dtype=np.int64)
    np.add.at(diff, brk - c, 1)
    np.add.at(diff, tree.end[brk] - c + 1, -1)
    keep = np.cumsum(diff[:-1]) == 0
    first = brk[keep[tree.parent[brk] - c] & ~other[brk - c]]
    return nodes[keep], first


def ancestors_with(tree, R, p, col, a, inside=None):
    """Ancestors of p (nearest first) while they carry a at ``col`` (and, with ``inside``, a per-node bool, while
    they stay inside the arm)."""
    out = []
    x = int(tree.parent[p])
    while x >= 0 and R[x, col] == a and (inside is None or inside[x]):
        out.append(x)
        x = int(tree.parent[x])
    return np.asarray(out, dtype=np.int64)


def focal_substitutions(tree, cols, scored):
    """Every a->b at a confident column on an internal branch P->C with both endpoints scored."""
    par = tree.parent
    cs = np.flatnonzero(~tree.is_tip & scored & (par >= 0))
    cs = cs[scored[par[cs]]]
    Rp, Rc = cols.R[par[cs]], cols.R[cs]
    M = (Rp != Rc) & (Rp >= 0) & (Rc >= 0) & cols.cmask[None, :]
    ci, col = np.nonzero(M)
    c = cs[ci]
    return {"c": c, "p": par[c], "col": col, "a": Rp[ci, col].astype(np.int64), "b": Rc[ci, col].astype(np.int64)}


# ---------------------------------------------------------------------------------------------- aggregation

def by_sub(sub, mask):
    """{substitution: indices of its events} over the masked events."""
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(sub[idx], kind="stable")]
    keys, start = np.unique(sub[order], return_index=True)
    return dict(zip(keys.tolist(), np.split(order, start[1:])))


def paired_within(ev, B, seed):
    """Substitutions with events at k <= EARLY and at k >= LATE: early and late means and their difference."""
    out = {}
    for arm in ARMS:
        m = ev["arm"] == arm if arm != "all" else np.ones(ev["sub"].size, dtype=bool)
        early = {q: [] for q in SHARE_MODELS}
        late = {q: [] for q in SHARE_MODELS}
        groups = []
        for idx in by_sub(ev["sub"], m).values():
            e, l = idx[ev["k"][idx] <= EARLY], idx[ev["k"][idx] >= LATE]
            if not e.size or not l.size:
                continue
            for q in SHARE_MODELS:
                early[q].append(ev[q][e].mean())
                late[q].append(ev[q][l].mean())
            groups.append(ev["group"][idx[0]])
        out[arm] = {"n": len(groups)}
        for q in SHARE_MODELS:
            out[arm][q] = {"early": cluster_boot(early[q], groups, B, seed),
                           "late": cluster_boot(late[q], groups, B, seed),
                           "late_minus_early": cluster_boot(np.subtract(late[q], early[q]), groups, B, seed)}
    return out


# ---------------------------------------------------------------------------------------------- analyses

def walk(tree, cols, W, beta, foc, arms, groups):
    """Sections 1 and 2 over every focal substitution: binned rate changes along lineages and the event table."""
    desc = Binned(EDGES, ("reversion", "onward"), stat="median")
    anc = Binned(EDGES, ("substitution", "alternatives"), stat="median")
    ev = {key: [] for key in ("sub", "k", "terminal", *SHARE_MODELS)}
    ev_arm, ev_group = [], []
    logW = np.log(W)
    test = np.array([sp == "test" for sp in tree.split], dtype=bool)
    for s in range(foc["c"].size):
        c, p, col, a, b = (int(foc[key][s]) for key in ("c", "p", "col", "a", "b"))
        arm, group = arms[s], groups[s]
        # descendants keeping b (internal, beyond c), within the substitution's arm
        kept, first = keep_below(tree, cols.R, c, col, b, cut=~test if arm == "heldout" else test)
        D = kept[1:]
        D = D[~tree.is_tip[D]]
        prof_c = cols.profile(np.array([c]), col, b)
        if D.size:
            prof = cols.profile(D, col, b)
            rev = log_phi(prof[:, a]) - log_phi(prof_c[:, a])
            aa, mt = routes(int(cols.KC[c, col]), exclude=a)
            if aa.size and np.isfinite(logW[c]).all():
                lm = logW[c, mt]
                onw = log_rate(prof, aa, lm) - log_rate(prof_c, aa, lm)
            else:
                onw = np.full(D.size, np.nan)
            desc.add(cols.diffs(c, D), np.column_stack([rev, onw]), arm, group)
        # ancestors still carrying a
        A = ancestors_with(tree, cols.R, p, col, a, inside=test if arm == "heldout" else None)
        if A.size:
            prof_p = cols.profile(np.array([p]), col, a)
            prof = cols.profile(A, col, a)
            self_ = log_phi(prof[:, b]) - log_phi(prof_p[:, b])
            aa, mt = routes(int(cols.KC[p, col]), exclude=b)
            if aa.size and np.isfinite(logW[p]).all():
                lm = logW[p, mt]
                alt = log_rate(prof, aa, lm) - log_rate(prof_p, aa, lm)
            else:
                alt = np.full(A.size, np.nan)
            anc.add(cols.diffs(p, A), np.column_stack([self_, alt]), arm, group)
        # events: the next change at col on each lineage
        for y in first:
            new = int(cols.R[y, col])
            x = int(tree.parent[y])
            kx, ky = int(cols.KC[x, col]), int(cols.KC[y, col])
            if new < 0 or kx < 0 or ky < 0 or nt_changes(kx, ky) != 1 or not np.isfinite(logW[x]).all():
                continue
            aa, mt = routes(kx)
            if new not in aa:
                continue
            lm = logW[x, mt]
            isrev = aa == a
            prof_x = cols.profile(np.array([x]), col, b)[0]
            shares = {}
            for q, g in (("current", prof_x[aa]), ("frozen", prof_c[0, aa]),
                         ("context_free", beta[col, aa] - beta[col, b]), ("mutation_only", np.zeros(aa.size))):
                lp = lm + log_phi(g)
                shares[q] = float(np.exp(logsumexp(lp[isrev]) - logsumexp(lp))) if isrev.any() else 0.0
            ev["sub"].append(s)
            ev["k"].append(int(cols.diffs(c, np.array([x]))[0]))
            ev["terminal"].append(bool(tree.is_tip[y]))
            ev["observed"].append(float(new == a))
            for q, v in shares.items():
                ev[q].append(v)
            ev_arm.append(arm)
            ev_group.append(group)
    ev = {key: np.asarray(v) for key, v in ev.items()}
    ev["arm"] = np.asarray(ev_arm, dtype=object)
    ev["group"] = np.asarray(ev_group, dtype=object)
    return desc, anc, ev


def event_summary(ev, mask, B, seed):
    """Reversion share per event bin, each substitution weighted 1 per bin, for every model."""
    bn = Binned(EV_EDGES, SHARE_MODELS)
    for idx in by_sub(ev["sub"], mask).values():
        bn.add(ev["k"][idx], np.column_stack([ev[q][idx] for q in SHARE_MODELS]), ev["arm"][idx[0]],
               ev["group"][idx[0]])
    return bn.summary(B, seed, ARMS)


def asymmetry(tree, cols, scored):
    """Forward gamma_P(a->b) vs reverse gamma_C(b->a) on single-amino-acid branches (C = P + b exactly)."""
    par = tree.parent
    cs = np.flatnonzero(scored & (par >= 0))
    cs = cs[scored[par[cs]]]
    Rp, Rc = cols.R[par[cs]], cols.R[cs]
    M = (Rp != Rc) & (Rp >= 0) & (Rc >= 0)
    one = M.sum(1) == 1
    cs, M = cs[one], M[one]
    col = M.argmax(1)
    ok = cols.cmask[col]
    cs, col = cs[ok], col[ok]
    p = par[cs]
    a = cols.R[p, col].astype(np.int64)
    b = cols.R[cs, col].astype(np.int64)
    fwd = cols.gamma(p, col, a, b)
    rev = cols.gamma(cs, col, b, a)
    tip = tree.is_tip[cs]
    split = np.array([tree.split[c] for c in cs], dtype=object)

    def stats(m):
        f, r = fwd[m], rev[m]
        if not f.size:
            return {"n": 0}
        return {"n": int(f.size), "forward_median": _f(np.median(f), 3), "reverse_median": _f(np.median(r), 3),
                "sum_median": _f(np.median(f + r), 3), "frac_forward_pos": _f(np.mean(f > 0), 4),
                "frac_reverse_pos": _f(np.mean(r > 0), 4), "frac_both_pos": _f(np.mean((f > 0) & (r > 0)), 4),
                "corr_forward_neg_reverse": _f(np.corrcoef(f, -r)[0, 1], 4)}

    edges = np.asarray(HIST_EDGES)
    out = {"internal": {}, "terminal": stats(tip), "hist": {"edges": list(HIST_EDGES)}}
    for arm in ARMS:
        m = ~tip & ((split == "test") if arm == "heldout" else (split != "test") if arm == "train" else True)
        out["internal"][arm] = stats(m)
        H, _, _ = np.histogram2d(fwd[m], rev[m], bins=[edges, edges])
        inside = int(H.sum())
        out["hist"][arm] = {"counts": H.astype(int).tolist(), "n_outside": int(m.sum()) - inside}
    return out


# ---------------------------------------------------------------------------------------------- run

def run(args):
    t0 = time.time()
    dump = Dump(args.dump)
    tree = Tree(args.auspice)
    keep_cols, _present = confident_columns(dump, args.conf_frac)
    cols = Columns.from_dump(dump, tree, keep_cols)
    scored = cols.di >= 0
    beta, kappa_beta = load_beta(args.context_gain, N_SITES)
    if abs(kappa_beta - dump.kappa) > 1e-4:
        sys.exit(f"entrenchment: context_gain kappa {kappa_beta} != dump kappa {dump.kappa}")
    print(f"dump: nodes={dump.N} kappa={dump.kappa:.6f}; tree: nodes={tree.n} (scored {int(scored.sum())}); "
          f"confident columns {keep_cols.size}; {time.time() - t0:.0f}s", flush=True)

    foc = focal_substitutions(tree, cols, scored)
    arms = np.array(["heldout" if tree.split[c] == "test" else "train" for c in foc["c"]], dtype=object)
    groups = np.array([tree.group(int(c)) for c in foc["c"]], dtype=object)
    print(f"focal substitutions: {foc['c'].size} (train {int((arms == 'train').sum())}, held-out "
          f"{int((arms == 'heldout').sum())}) on {np.unique(foc['c']).size} internal branches", flush=True)

    # mu: the frozen model's DNA-only MuHead at every internal node (parents, children and event parents)
    head, kappa_w = load_mu_head(args.weights)
    if abs(kappa_w - dump.kappa) > 1e-4:
        sys.exit(f"entrenchment: weights kappa {kappa_w} != dump kappa {dump.kappa}")
    need = np.flatnonzero(scored & ~tree.is_tip)
    orfs = {}
    for i in need:
        orfs.setdefault(dump.nt(cols.di[i]), str(tree.ids[i]))
    dev = torch_device()
    print(f"mu: MuHead on {dev} over {len(orfs)} unique internal-node ORFs ...", flush=True)
    t1 = time.time()
    w_by_id = compute_mu(head, {nid: orf for orf, nid in orfs.items()}, bs=16, device=dev)
    W = np.full((tree.n, len(MUT_ORDER)), np.nan)
    for i in need:
        W[i] = w_by_id[orfs[dump.nt(cols.di[i])]]
    print(f"   {time.time() - t1:.0f}s", flush=True)
    mu_check = None
    if args.mu_json:
        mj = json.loads(pathlib.Path(args.mu_json).read_text())
        if tuple(mj["_meta"]["mut_order"]) != tuple(MUT_ORDER):
            sys.exit("entrenchment: mu.json mutation order differs")
        rel = [float(np.max(np.abs(W[i] / np.asarray(mj["mu"][tree.ids[i]]) - 1)))
               for i in need if tree.ids[i] in mj["mu"]]
        mu_check = {"n": len(rel), "max_rel": _f(max(rel), 6), "median_rel": _f(np.median(rel), 6)}
        print(f"mu check vs {args.mu_json}: {mu_check}", flush=True)
        if mu_check["max_rel"] > 1e-3:
            sys.exit("entrenchment: MuHead mu disagrees with mu.json")

    print("walking descendants, ancestors and next changes ...", flush=True)
    t1 = time.time()
    desc, anc, ev = walk(tree, cols, W, beta, foc, arms, groups)
    print(f"   {time.time() - t1:.0f}s; {ev['sub'].size} events ({int(ev['terminal'].sum())} on terminal branches) "
          f"from {np.unique(ev['sub']).size} substitutions", flush=True)
    rates = {"descendants": desc.summary(args.boot, args.seed, ARMS),
             "ancestors": anc.summary(args.boot, args.seed + 1, ARMS)}
    internal = ~ev["terminal"]
    share = {"internal": event_summary(ev, internal, args.boot, args.seed + 2),
             "terminal": event_summary(ev, ev["terminal"], args.boot, args.seed + 3)}
    within = paired_within({k: v[internal] for k, v in ev.items()}, args.boot, args.seed + 4)
    asym = asymmetry(tree, cols, scored)

    # --- log the headline tables ---
    lab = bin_labels(EDGES)
    for side, names in (("ancestors", ("substitution", "alternatives")), ("descendants", ("reversion", "onward"))):
        for arm in ("train", "heldout"):
            r = rates[side][arm]
            print(f"\n{side} [{arm}]  (log fold change from arrival; median [95% CI] (n substitutions))", flush=True)
            for j, lb in enumerate(lab):
                cells = [f"{nm} {r[nm][j]['median']} [{r[nm][j]['lo']}, {r[nm][j]['hi']}] ({r[nm][j]['n']})"
                         for nm in names]
                print(f"  {lb:>6}  " + "   ".join(cells), flush=True)
    ev_lab = bin_labels(EV_EDGES)
    for arm in ARMS:
        r = share["internal"][arm]
        print(f"\nreversion share, internal event branches [{arm}]  (each substitution weight 1 per bin)", flush=True)
        print("     bin   subs  " + "  ".join(f"{q:>13}" for q in SHARE_MODELS), flush=True)
        for j, lb in enumerate(ev_lab):
            print(f"  {lb:>6} {r['observed'][j]['n']:6d}  " + "  ".join(
                f"{r[q][j]['mean'] if r[q][j]['mean'] is not None else float('nan'):13.3f}" for q in SHARE_MODELS),
                flush=True)
    for arm in ARMS:
        w = within[arm]
        print(f"\nwithin substitution [{arm}] n={w['n']}: " + "; ".join(
            f"{q} {w[q]['early']['mean']} -> {w[q]['late']['mean']} (diff {w[q]['late_minus_early']['mean']} "
            f"[{w[q]['late_minus_early']['lo']}, {w[q]['late_minus_early']['hi']}])" for q in SHARE_MODELS), flush=True)
    for arm in ARMS:
        print(f"\nasymmetry, internal single-AA branches [{arm}]: {asym['internal'][arm]}", flush=True)
    print(f"asymmetry, terminal single-AA branches: {asym['terminal']}", flush=True)

    out = {
        "_meta": {"kappa": dump.kappa, "n_confident_columns": int(keep_cols.size), "conf_frac": args.conf_frac,
                  "edges": list(EDGES), "labels": lab, "event_edges": list(EV_EDGES), "event_labels": ev_lab,
                  "early": EARLY, "late": LATE, "boot": args.boot, "seed": args.seed, "mu_check": mu_check,
                  "n_mu_orfs": len(orfs), "share_models": list(SHARE_MODELS),
                  "inputs": {"dump": args.dump, "auspice": args.auspice, "weights": args.weights,
                             "context_gain": args.context_gain},
                  "runtime_s": round(time.time() - t0)},
        "counts": {"focal": int(foc["c"].size), "focal_train": int((arms == "train").sum()),
                   "focal_heldout": int((arms == "heldout").sum()), "events": int(ev["sub"].size),
                   "events_internal": int(internal.sum()), "events_terminal": int(ev["terminal"].sum()),
                   "event_substitutions": int(np.unique(ev["sub"]).size)},
        "rates": rates,
        "share": share,
        "within": within,
        "asymmetry": asym,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"\nwrote {args.out}; {time.time() - t0:.0f}s total", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- self-test

def self_test(_args):
    import tempfile

    # toy tree: r -> P -> C (site 0 A->S) -> D1 (site 1 A->G) -> D2 (site 2 A->G) -> E (site 0 S->A, internal)
    # -> E_tip; D2 -> D2_tip; C -> C_tip; r -> B (tip). One family, all training.
    def node(name, kids=(), split="train"):
        n = {"node_attrs": {"node_id": {"value": name}, "train_test": {"value": split},
                            "family": {"value": "F1"}}}
        if kids:
            n["children"] = list(kids)
        return n
    toy = {"tree": node("r", [node("P", [node("C", [node("D1", [node("D2", [node("E", [node("E_tip")]),
                                                                           node("D2_tip")])]),
                                                     node("C_tip")])]),
                              node("B")])}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(toy, fh)
    t = Tree(fh.name)
    pathlib.Path(fh.name).unlink()
    A_, S_, G_ = AA_IDX["A"], AA_IDX["S"], AA_IDX["G"]
    seqs = {"r": "AAAA", "P": "AAAA", "C": "SAAA", "D1": "SGAA", "D2": "SGGA", "E": "AGGA", "E_tip": "AGGA",
            "D2_tip": "SGGA", "C_tip": "SAAA", "B": "AAAA"}
    codon = {"A": "GCT", "S": "TCT", "G": "GGT"}                       # A<->S and A<->G are one-nt moves
    nsite = 4
    R = np.full((t.n, nsite), -1, dtype=np.int8)
    KC = np.full((t.n, nsite), -1, dtype=np.int16)
    for name, s in seqs.items():
        i = t.index[name]
        R[i] = [AA_IDX[x] for x in s]
        KC[i] = [16 * "ACGT".index(codon[x][0]) + 4 * "ACGT".index(codon[x][1]) + "ACGT".index(codon[x][2])
                 for x in s]
    for x, cdn in codon.items():
        assert CODON_TABLE[cdn] == x
    RI = (np.arange(t.n)[:, None] * nsite + np.arange(nsite)[None, :]).astype(np.int32)
    rng = np.random.default_rng(0)
    u = rng.normal(0, 2, (nsite, 20))
    u[0, A_] = u[0, S_] = 0.0                                          # reversion gamma 0 without the coupling
    kappa = 0.9
    scored = np.ones(t.n, dtype=bool)
    W = np.ones((t.n, len(MUT_ORDER)))
    beta = np.zeros((nsite, 20))

    def landscape(coupling):
        """logp at each node: site preferences u, plus (coupling) favor for A at site 0 while site 1 is A."""
        LP = np.zeros((t.n * nsite, 20), dtype=np.float32)
        for i in range(t.n):
            for s in range(nsite):
                row = u[s].copy()
                if s == 0 and R[i, 1] == A_:
                    row[A_] += coupling
                LP[i * nsite + s] = row
        return LP

    c, p, e = t.index["C"], t.index["P"], t.index["E"]
    # 1. the walks: descendants of C keeping S at site 0, the first break, ancestors of P carrying A
    kept, first = keep_below(t, R, c, 0, S_)
    want = {t.index[x] for x in ("C", "D1", "D2", "D2_tip", "C_tip")}
    assert set(kept.tolist()) == want and kept[0] == c, f"kept {kept}"
    assert first.tolist() == [e], f"first breaks {first}"
    assert ancestors_with(t, R, p, 0, A_).tolist() == [t.index["r"]], "ancestors wrong"

    for coupling in (0.0, 3.0):
        cols = Columns(R, RI, KC, landscape(coupling), kappa, np.arange(nsite))
        foc = focal_substitutions(t, cols, scored)
        s0 = int(np.flatnonzero((foc["c"] == c) & (foc["col"] == 0))[0])
        arms = np.array(["train"] * foc["c"].size, dtype=object)
        groups = np.array(["F1"] * foc["c"].size, dtype=object)
        desc, anc, ev = walk(t, cols, W, beta, foc, arms, groups)
        rows = [r for r in desc.rows if r[0] >= 0]
        sub_rows = [r for r in rows if r[4] == "F1"]
        m = ev["sub"] == s0
        assert m.sum() == 1 and ev["observed"][m][0] == 1.0, "the reversion event was not found"
        cur, frz = float(ev["current"][m][0]), float(ev["frozen"][m][0])
        fwd = cols.gamma(np.array([p]), 0, A_, S_)[0]
        rev = cols.gamma(np.array([c]), 0, S_, A_)[0]
        # the focal substitution's own descendant rows (D1 at k=1, D2 at k=2)
        D = np.array([t.index["D1"], t.index["D2"]])
        prof = cols.profile(D, 0, S_)
        prof_c = cols.profile(np.array([c]), 0, S_)
        drev = log_phi(prof[:, A_]) - log_phi(prof_c[:, A_])
        if coupling == 0.0:
            assert abs(fwd + rev) < 1e-5, f"additive: forward + reverse = {fwd + rev}"
            assert np.allclose(drev, 0, atol=1e-6), f"additive: reversion change {drev}"
            assert abs(cur - frz) < 1e-9, f"additive: current {cur} != frozen {frz}"
            assert all(abs(v) < 1e-6 for r in sub_rows for v in r[2] if np.isfinite(v)), "additive: nonzero rate change"
        else:
            assert np.all(drev < -0.5), f"planted: reversion should fall after site 1 changes, got {drev}"
            assert cur < frz - 0.01, f"planted: current share {cur} should be below frozen {frz}"
    # 2. the cluster bootstrap matches the direct mean and brackets it
    vals = rng.normal(0, 1, 300)
    grp = rng.integers(0, 30, 300).astype(str)
    cb = cluster_boot(vals, grp, 500, 0)
    assert abs(cb["mean"] - vals.mean()) < 1e-4 and cb["lo"] < cb["mean"] < cb["hi"], cb
    assert bin_labels(EDGES) == ["1", "2", "3-4", "5-8", "9-16", "17-32", "33+"], bin_labels(EDGES)
    print("self-test PASS  walks ok; additive landscape: forward + reverse = 0, no rate change, current == frozen; "
          "planted coupling: reversion falls after the partner site changes and current < frozen; cluster "
          "bootstrap ok")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="rates around substitutions, reversion shares, asymmetry -> entrenchment.json")
    r.add_argument("--dump", required=True, help="logp.npz from scripts/dump_logp.py")
    r.add_argument("--auspice", required=True, help="rbcL.auspice.json")
    r.add_argument("--weights", required=True, help="model.safetensors (the MuHead for mu)")
    r.add_argument("--context-gain", required=True, help="context_gain.json (the context-free beta)")
    r.add_argument("--mu-json", default=None, help="optional mu.json (scripts/dump_mu.py) to check the MuHead mu")
    r.add_argument("--out", required=True)
    r.add_argument("--conf-frac", type=float, default=0.99, help="confident column: non-gap in >= this frac of nodes")
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)
    t = sub.add_parser("self-test")
    t.set_defaults(func=self_test)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
