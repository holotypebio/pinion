#!/usr/bin/env python3
"""Fitness effects of rbcL substitutions around photosynthetic-pathway transitions (C3->C4, C3->CAM, C3->C3-C4).

Does Rubisco adaptation precede or follow the origin of a CO2-concentrating pathway? For every independent origin
of the target pathway on the rbcL tree (a node in the target state whose parent is in a source state), order the
nonsynonymous substitutions around it and read off their model-predicted fitness effect gamma = kappa*ell:

  x_0   the transition branch (parent -> first target node; where the switch falls along it is unknown)
  x_-k  the k-th substitution rootward from the top of the transition branch (the ancestral C3 path)
  x_+k  the k-th substitution along each path from the first target node down to each target tip (descent stays
        inside the target state, so it stops at reversions)

Within-branch order is unknown, so a branch with n substitutions spans n ranks and each of its substitutions gets
weight 1/n at every rank in that span. Each origin carries total weight 1 per rank (split equally over its tip
paths on the post side). The primary stratum is internal branches (terminal branches score ~5 gamma lower and
make up half the post side); `all` includes the terminal branches.

Baselines: matched placebo pivots (pure-C3 internal nodes matched on family -> order -> clade, tip count, node
divergence, transition-branch length and substitution count, terminal fraction) and the sister contrast (the
target subtree vs its C3 sister clade(s) under the same parent). Pre-specified statistics are three bins,
pre (x_-5..-1), x_0 and post (x_+1..+5): origin-weighted median gamma minus placebo, D = post - pre, with a
hierarchical bootstrap (families, then origins) and placebo-rank p-values.

Model-free cross-checks: nonsynonymous/synonymous ratio in branch-defined windows; convergent (site, derived aa)
states gained in independent origins beyond the placebo expectation; and a timing table giving, for every origin
and convergent/literature state, where it first appears relative to the pivot (pre / x0 / post / ancestral /
never), plus its frequency in the target tips and the C3 sister tips.

Priming (optional): with the GPU candidate dump (score_gamma.py --candidates-out), the model's gamma for each
panel state at each ancestor on the origin and placebo pre-paths. `extract-priming` writes it to the committed
seam (priming.json); `build` reads it from there.

Usage:
    pathway_transition.py build --target C4 --auspice <auspice.json> --corpus <scoring.jsonl.zst> \
        --gamma <substitution_gamma.json> [--priming <priming.json>] --dataset rubisco-c4 \
        --out-dir viz/pathway-transition/data --origins-tsv rubisco/data/transitions/c4_origins.tsv
    pathway_transition.py extract-priming --auspice ... --corpus ... --gamma ... \
        --candidates <candidates.npz> --out <priming.json>
    pathway_transition.py self-test

numpy + zstandard only (laptop-runnable).
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import pathlib
import sys

import numpy as np

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
TARGETS = {  # target state -> (source states, display colours for pre / x0 / post)
    "C4": (("C3", "C3-C4"), ("#4A7EBB", "#D9A93B", "#D2553C")),
    "CAM": (("C3",), ("#4A7EBB", "#D9A93B", "#4F9D69")),
    "C3-C4": (("C3",), ("#4A7EBB", "#B07AA1", "#D9A93B")),
}
# Literature states in spinach numbering (= alignment column here, verified up to column 468): 281S and 309I in
# C4 Amaranthaceae (Kapralov et al. 2012); 101I, 143A, 281S, 309I and 328S in C4 grasses (Christin et al. 2008;
# Piot et al. 2018; Studer et al. 2014; as collated in the "Beyond RuBisCO" preprint, maize numbering = columns).
LITERATURE = ((101, "I"), (143, "A"), (281, "S"), (309, "I"), (328, "S"))
K_DISPLAY, K_BIN = 10, 5      # display window x_-10..x_+10; pre-specified bins x_-5..-1 / x_0 / x_+1..+5
PRIMING_DEPTH = 8             # ancestors read for priming: the first target node (d=0) and 8 branches above it


# ---------------------------------------------------------------- tree + corpus -----------------------------

class Tree:
    """Flat preorder arrays over an Auspice v2 tree (parent index < child index)."""

    def __init__(self, auspice: dict):
        self.root_aa = auspice["root_sequence"]["rbcL"]
        name, nid, parent, kids, pw, pconf, div, clade, fam, order, lin, org, muts = ([] for _ in range(13))
        stack = [(auspice["tree"], -1)]
        while stack:
            n, p = stack.pop()
            i = len(name)
            a = n.get("node_attrs", {})
            name.append(n["name"])
            nid.append(a.get("node_id", {}).get("value"))
            parent.append(p)
            kids.append([])
            if p >= 0:
                kids[p].append(i)
            pa = a.get("pathway", {})
            pw.append(pa.get("value"))
            pconf.append(float(pa.get("confidence", {}).get(pa.get("value"), 0.0)))
            div.append(float(a.get("div", 0.0)))
            clade.append(a.get("clade", {}).get("value"))
            fam.append(a.get("family", {}).get("value"))
            order.append(a.get("order", {}).get("value"))
            lin.append(a.get("pathway_lineage", {}).get("value"))
            org.append(a.get("organism", {}).get("value"))
            ms = []
            for m in n.get("branch_attrs", {}).get("mutations", {}).get("rbcL", []):
                ms.append((m[0], int(m[1:-1]), m[-1]))
            muts.append(ms)
            for c in reversed(n.get("children", [])):
                stack.append((c, i))
        self.name, self.node_id, self.kids, self.pw = name, nid, kids, pw
        self.org, self.muts = org, muts
        self.parent = np.asarray(parent)
        self.pconf, self.div = np.asarray(pconf), np.asarray(div)
        self.clade = clade
        self.n = len(name)
        self.is_tip = np.array([not k for k in kids])
        self.index = {v: i for i, v in enumerate(nid) if v is not None}
        self.tip_family, self.tip_order, self.tip_lineage = fam, order, lin
        self._majority()

    def _majority(self):
        """Majority family/order of each node's tips (internal nodes carry no taxonomy) and subtree tip counts."""
        fam = [collections.Counter() for _ in range(self.n)]
        ordc = [collections.Counter() for _ in range(self.n)]
        ntip = np.zeros(self.n, dtype=np.int64)
        size = np.ones(self.n, dtype=np.int64)
        tipdiv = np.zeros(self.n)                                # sum of descendant tips' root-to-tip divergence
        for i in range(self.n - 1, -1, -1):
            if self.is_tip[i]:
                ntip[i] = 1
                tipdiv[i] = self.div[i]
                if self.tip_family[i]:
                    fam[i][self.tip_family[i]] += 1
                if self.tip_order[i]:
                    ordc[i][self.tip_order[i]] += 1
            p = self.parent[i]
            if p >= 0:
                ntip[p] += ntip[i]
                tipdiv[p] += tipdiv[i]
                size[p] += size[i]
                fam[p].update(fam[i])
                ordc[p].update(ordc[i])
        self.family = [c.most_common(1)[0][0] if c else None for c in fam]
        self.order = [c.most_common(1)[0][0] if c else None for c in ordc]
        self.ntip = ntip
        self.height = tipdiv / ntip - self.div                    # mean node-to-tip divergence (node height)
        self.end = np.arange(self.n) + size                     # preorder: subtree of i is [i, end[i])

    def nested(self, a, b):
        return a <= b < self.end[a] or b <= a < self.end[b]

    def ancestors(self, i):
        """i, parent(i), ..., root."""
        out = []
        while i >= 0:
            out.append(i)
            i = int(self.parent[i])
        return out

    def state_at(self, cols):
        """Amino-acid state of every node at each alignment column (top-down through the rbcL mutations)."""
        st = {c: [""] * self.n for c in cols}
        for i in range(self.n):
            p = self.parent[i]
            for c in cols:
                st[c][i] = self.root_aa[c - 1] if p < 0 else st[c][p]
            for a, c, b in self.muts[i]:
                if c in st:
                    st[c][i] = b
        return st

    def aligned_aa(self, i):
        """Gapped amino-acid sequence of node i (alignment coordinates)."""
        seq = list(self.root_aa)
        for j in reversed(self.ancestors(i)):
            for a, c, b in self.muts[j]:
                seq[c - 1] = b
        return "".join(seq)


class Corpus:
    """Per-record arrays of the uncapped scoring corpus + the per-record gamma seam (joined by file order)."""

    def __init__(self, corpus_path: str, gamma_path: str, tree: Tree):
        import zstandard
        child, parent, nonsyn, col, ref, alt, term, split, nbs, subnt = ([] for _ in range(10))
        with open(corpus_path, "rb") as fh:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh)):
                if not line.strip():
                    continue
                r = json.loads(line)
                child.append(tree.index[r["child_id"]])
                parent.append(tree.index.get(r["parent_id"], -1))
                ns = r["role"] == "nonsynonymous"
                nonsyn.append(ns)
                sa = r["sub_aa"]
                col.append(int(r["sub_aa_aln_pos"]))
                ref.append(sa[0])
                alt.append(sa[-1])
                term.append(bool(r["terminal"]))
                split.append(r["split"])
                nbs.append(int(r["n_branch_subs"]))
                subnt.append(r["sub_nt"])
        g = json.load(open(gamma_path))
        if len(g["gamma"]) != len(child):
            sys.exit(f"gamma seam has {len(g['gamma'])} records, corpus has {len(child)}: not the same corpus")
        self.meta = g.get("_meta", {})
        self.child, self.parent = np.asarray(child), np.asarray(parent)
        self.nonsyn, self.col = np.asarray(nonsyn), np.asarray(col)
        self.ref, self.alt = np.asarray(ref), np.asarray(alt)
        self.term, self.split, self.nbs = np.asarray(term), np.asarray(split), np.asarray(nbs)
        self.sub_nt = subnt
        self.gamma = np.array([np.nan if v is None else v for v in g["gamma"]], dtype=float)
        self.gamma[~self.nonsyn] = np.nan                     # syn/nonsense: gamma == 0 by construction, not a DFE
        pct = g.get("percentile")
        self.pct = (np.array([np.nan if v is None else v for v in pct], dtype=float) if pct is not None
                    else np.full(len(child), np.nan))
        # per-node nonsynonymous record indices and synonymous counts
        self.ns_by_node = [[] for _ in range(tree.n)]
        self.syn_by_node = np.zeros(tree.n, dtype=np.int64)
        for r, (c, ns) in enumerate(zip(child, nonsyn)):
            if ns:
                self.ns_by_node[c].append(r)
            else:
                self.syn_by_node[c] += 1
        self.ns_by_node = [np.asarray(v, dtype=np.int64) for v in self.ns_by_node]
        self.n_ns = np.array([v.size for v in self.ns_by_node])
        # tree-wide recurrence of each nonsynonymous change (site, ref, alt)
        keys = collections.Counter(zip(self.col[self.nonsyn], self.ref[self.nonsyn], self.alt[self.nonsyn]))
        self.recurrence = np.array([keys.get((c, a, b), 0) for c, a, b in zip(self.col, self.ref, self.alt)])

    def adjusted_gamma(self, tree: Tree) -> np.ndarray:
        """gamma minus the median gamma of C3 records in the same (terminal x n_branch_subs bin x divergence bin)."""
        nbs_bin = np.digitize(self.nbs, [2, 4, 8, 16])
        d = tree.div[self.child]
        c3 = np.array([tree.pw[c] == "C3" for c in self.child]) & self.nonsyn & np.isfinite(self.gamma)
        edges = np.quantile(d[c3], np.linspace(0, 1, 11)[1:-1])
        div_bin = np.digitize(d, edges)
        cell = self.term.astype(int) * 1000 + nbs_bin * 100 + div_bin
        base = {}
        for k in np.unique(cell[c3]):
            base[k] = float(np.median(self.gamma[c3 & (cell == k)]))
        b = np.array([base.get(k, np.nan) for k in cell])
        return self.gamma - b


# ---------------------------------------------------------------- units (origins, placebos, sisters) ----------

def descend_paths(tree: Tree, top: int, state: str, include_terminal: bool):
    """Tip paths below `top` through nodes in `state`: one list of nodes (each = the branch into it) per tip,
    ordered top-down, starting at top's children. Tips reached through an out-of-state node are dropped."""
    paths = []
    stack = [(c, (c,)) for c in tree.kids[top] if tree.pw[c] == state]
    while stack:
        i, path = stack.pop()
        if tree.is_tip[i]:
            paths.append(list(path) if include_terminal else list(path[:-1]))
            continue
        for c in tree.kids[i]:
            if tree.pw[c] == state:
                stack.append((c, path + (c,)))
    return paths


def smear(paths, n_ns, ns_by_node, K):
    """Rank samples along weighted paths: {k: (record idx, weight)} for k=1..K, each rank's weight summing to 1
    over the paths that reach it (equal path weights). A branch with n subs spans n ranks; each of its subs gets
    weight 1/n at every rank in the span."""
    acc = {}
    reach = np.zeros(K + 1)
    for path in paths:
        cum = 0
        for u in path:
            n = int(n_ns[u])
            if n == 0:
                continue
            lo, hi = cum + 1, min(cum + n, K)
            for k in range(lo, hi + 1):
                acc.setdefault(k, []).append((ns_by_node[u], 1.0 / n))
                reach[k] += 1
            cum += n
            if cum >= K:
                break
    out = {}
    for k, parts in acc.items():
        idx = np.concatenate([p[0] for p in parts])
        w = np.concatenate([np.full(p[0].size, p[1]) for p in parts]) / reach[k]
        out[k] = (idx, w)
    return out


class Unit:
    """One pivot (origin, placebo node or sister clade): rank samples on the pre side, x_0 and the post side."""

    def __init__(self, tree: Tree, corpus: Corpus, node: int, state: str, K: int, include_terminal: bool,
                 pre: bool = True, stop_at: set | None = None):
        self.node = node
        self.state = state
        n_ns, nsb = corpus.n_ns, corpus.ns_by_node
        self.pre_nodes = tree.ancestors(int(tree.parent[node]))[:-1] if pre else []    # parent(o) .. child of root
        if stop_at:
            trunc = []
            for u in self.pre_nodes:
                if u in stop_at:
                    break
                trunc.append(u)
            self.pre_nodes = trunc
        self.pre = smear([self.pre_nodes], n_ns, nsb, K) if pre else {}
        x0 = nsb[node]
        self.x0 = (x0, np.full(x0.size, 1.0 / x0.size)) if x0.size else None
        self.paths = descend_paths(tree, node, state, include_terminal)
        self.post = smear(self.paths, n_ns, nsb, K)
        self.paths_all = self.paths if include_terminal else descend_paths(tree, node, state, True)

    def samples(self, k):
        if k == 0:
            return self.x0
        return (self.pre if k < 0 else self.post).get(abs(k))

    def bin(self, ks, V):
        """Pooled (values, weights) over ranks ks, NaN values dropped, renormalized to total weight 1."""
        parts = [self.samples(k) for k in ks]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        idx = np.concatenate([p[0] for p in parts])
        w = np.concatenate([p[1] for p in parts])
        v = V[idx]
        ok = np.isfinite(v)
        if not ok.any():
            return None
        w = w[ok]
        return v[ok], w / w.sum()


# ---------------------------------------------------------------- statistics ---------------------------------

def wquantile(v, w, q):
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    c = np.cumsum(w)
    pos = (c - w / 2) / c[-1]
    return float(np.interp(q, pos, v))


def pooled(units_bins):
    """Origin-weighted pooled (values, weights) from per-unit (values, weights) with unit weight 1 each."""
    parts = [b for b in units_bins if b is not None]
    if not parts:
        return None
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def pooled_median(units_bins):
    p = pooled(units_bins)
    return (wquantile(p[0], p[1], 0.5), sum(b is not None for b in units_bins)) if p else (np.nan, 0)


BINS = {"pre": tuple(range(-K_BIN, 0)), "x0": (0,), "post": tuple(range(1, K_BIN + 1))}


def bin_table(units, V, ks):
    return [u.bin(ks, V) for u in units]


def hier_boot(groups, rng, B):
    """B hierarchical bootstrap draws: resample families, then origins within each sampled family."""
    fams = sorted(set(groups))
    by = collections.defaultdict(list)
    for i, f in enumerate(groups):
        by[f].append(i)
    draws = []
    for _ in range(B):
        idx = []
        for f in rng.choice(len(fams), size=len(fams), replace=True):
            members = by[fams[f]]
            idx.extend(rng.choice(members, size=len(members), replace=True).tolist())
        draws.append(idx)
    return draws


def contrast(origin_units, placebo_sets, groups, V, rng, B=1000):
    """Pre-specified three-bin statistics: real minus placebo median per bin, D = post - pre. CIs and p come from
    a hierarchical bootstrap (families -> origins), each draw paired with one placebo set. The placebo-rank p
    (p_placebo) ignores between-origin variance and is anti-conservative (it fails the placebo self-test)."""
    real_bins = {b: bin_table(origin_units, V, ks) for b, ks in BINS.items()}
    plac_bins = [{b: bin_table(ps, V, ks) for b, ks in BINS.items()} for ps in placebo_sets]
    out = {}
    real = {b: pooled_median(real_bins[b])[0] for b in BINS}
    plac = {b: np.array([pooled_median(pb[b])[0] for pb in plac_bins]) for b in BINS}
    real["D"] = real["post"] - real["pre"]
    plac["D"] = plac["post"] - plac["pre"]
    draws = hier_boot(groups, rng, B)
    boot = {b: [] for b in list(BINS) + ["D"]}
    R = len(placebo_sets)
    for j, idx in enumerate(draws):
        pb = plac_bins[j % R]
        m = {}
        for b in BINS:
            r_ = pooled_median([real_bins[b][i] for i in idx])[0]
            p_ = pooled_median([pb[b][i] for i in idx])[0]
            m[b] = (r_, p_)
            boot[b].append(r_ - p_)
        boot["D"].append((m["post"][0] - m["pre"][0]) - (m["post"][1] - m["pre"][1]))
    for b in list(BINS) + ["D"]:
        pv = plac[b][np.isfinite(plac[b])]
        ref = float(np.median(pv)) if pv.size else np.nan
        delta = real[b] - ref
        bs = np.asarray(boot[b], dtype=float)
        bs = bs[np.isfinite(bs)]
        pp = (1 + np.sum(np.abs(pv - ref) >= abs(delta))) / (pv.size + 1) if pv.size and np.isfinite(delta) else None
        out[b] = {"real": _f(real[b]), "placebo": _f(ref), "p_placebo": _f(pp),
                  "placebo_lo": _f(np.quantile(pv, 0.025)) if pv.size else None,
                  "placebo_hi": _f(np.quantile(pv, 0.975)) if pv.size else None,
                  "delta": _f(delta), "ci": [_f(np.quantile(bs, 0.025)), _f(np.quantile(bs, 0.975))] if bs.size else None,
                  "p": _f(p_boot(bs)), "n_origins": int(sum(x is not None for x in real_bins[b])) if b in real_bins else None}
    return out


def p_boot(bs):
    """Two-sided bootstrap p for a difference: twice the smaller tail mass at 0 (floored at 1/B)."""
    bs = np.asarray(bs, dtype=float)
    bs = bs[np.isfinite(bs)]
    if not bs.size:
        return None
    return float(min(1.0, max(2 * min(np.mean(bs <= 0), np.mean(bs >= 0)), 1 / bs.size)))


def _f(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def sign_test(diffs):
    d = [x for x in diffs if x != 0]
    n, k = len(d), sum(x > 0 for x in d)
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---------------------------------------------------------------- the analysis -------------------------------

class Analysis:
    def __init__(self, tree: Tree, corpus: Corpus, target: str, *, conf=0.9, min_tips=2, n_placebo=500,
                 k_nn=20, seed=0):
        self.tree, self.corpus, self.target = tree, corpus, target
        self.sources, self.colors = TARGETS[target]
        self.rng = np.random.default_rng(seed)
        self.n_placebo, self.k_nn = n_placebo, k_nn
        t = tree
        self.all_origins = [i for i in range(t.n) if t.parent[i] >= 0 and t.pw[i] == target
                            and t.pw[t.parent[i]] != target]
        self.origins = [i for i in self.all_origins if t.pw[t.parent[i]] in self.sources
                        and t.pconf[i] >= conf and t.pconf[t.parent[i]] >= conf]
        self._pure_c3()
        self.origins = [o for o in self.origins if self.n_target_tips(o) >= min_tips]
        self.groups = [self.origin_family(o) for o in self.origins]

    # ---- node features + placebo pool
    def _pure_c3(self):
        t = self.tree
        pure = np.ones(t.n, dtype=bool)
        for i in range(t.n - 1, -1, -1):
            if t.pw[i] != "C3":
                pure[i] = False
            p = t.parent[i]
            if p >= 0 and not pure[i]:
                pure[p] = False
        anc = np.zeros(t.n, dtype=bool)
        for i in range(t.n):
            p = t.parent[i]
            anc[i] = t.pw[i] == "C3" and (p < 0 or anc[p])
        self.pure_c3, self.anc_c3 = pure, anc
        n_ns = self.corpus.n_ns
        tot = n_ns.astype(float).copy()                          # nonsyn subs in the subtree incl. own branch
        term = np.where(t.is_tip, n_ns, 0).astype(float)         # ... on terminal branches
        for i in range(t.n - 1, 0, -1):
            p = t.parent[i]
            tot[p] += tot[i]
            term[p] += term[i]
        below = tot - n_ns                                       # excluding the node's own incoming branch
        self.sub_term_frac = np.where(below > 0, (term - np.where(t.is_tip, n_ns, 0)) / np.maximum(below, 1), 0.0)
        self.pool = np.array([i for i in range(t.n) if not t.is_tip[i] and pure[i] and anc[i] and t.parent[i] >= 0
                              and t.pconf[i] >= 0.9 and t.pconf[t.parent[i]] >= 0.9 and t.ntip[i] >= 2])
        self._family_of_pool = np.array([t.family[q] for q in self.pool], dtype=object)
        self._order_of_pool = np.array([t.order[q] for q in self.pool], dtype=object)
        self._clade_of_pool = np.array([t.clade[q] for q in self.pool], dtype=object)
        self._pool_X = np.array([self.features(q, t.ntip[q]) for q in self.pool]) if len(self.pool) else None
        if self._pool_X is not None:
            sd = self._pool_X.std(axis=0)
            self._pool_sd = np.where(sd > 0, sd, 1.0)

    def n_target_tips(self, o):
        return 1 if self.tree.is_tip[o] else len(descend_paths(self.tree, o, self.target, True))

    def origin_family(self, o):
        fam = collections.Counter(self.tree.tip_family[p[-1]] for p in descend_paths(self.tree, o, self.target, True))
        fam.pop(None, None)
        return fam.most_common(1)[0][0] if fam else self.tree.family[o]

    def features(self, i, n_tips):
        t, c = self.tree, self.corpus
        p = t.parent[i]
        # node height matters: shallow subtrees inflate dN/dS (slightly deleterious changes not yet purged)
        return np.array([math.log(max(n_tips, 1)), t.div[i], t.div[i] - t.div[p], math.log1p(c.n_ns[i]),
                         self.sub_term_frac[i], t.height[i]])

    def match_pool(self, o):
        """The k nearest non-nested placebo candidates to origin o (greedy: skip any candidate that is an ancestor
        or descendant of one already taken, so the pool spans independent clades): same family if it yields k
        candidates of matching size, else the same order, else the same clade, else anywhere."""
        t = self.tree
        n = len(descend_paths(t, o, self.target, True))
        pool = self.pool
        size_ok = (t.ntip[pool] >= max(2, n / 2)) & (t.ntip[pool] <= max(2 * n, 4))
        fam, order, clade = self.origin_family(o), t.order[o], t.clade[o]
        x = self.features(o, n)
        sd = self._pool_sd
        best = None
        for level, key in (("family", fam), ("order", order), ("clade", clade), ("any", None)):
            m = size_ok if key is None else size_ok & (getattr(self, f"_{level}_of_pool") == key)
            if level != "any" and key is None:
                continue
            cand = pool[m]
            if not cand.size:
                continue
            d = np.sqrt((((self._pool_X[m] - x) / sd) ** 2).sum(axis=1))
            taken = []
            for q in cand[np.argsort(d, kind="stable")]:
                if all(not t.nested(int(q), a) for a in taken):
                    taken.append(int(q))
                    if len(taken) == self.k_nn:
                        break
            if len(taken) == self.k_nn or level == "any":
                best = (np.asarray(taken), level)
                break
        return best

    # ---- run
    def run(self, include_terminal: bool, V: np.ndarray, value_name: str, stop_shared=False, pivot_shift=0,
            origins=None):
        """Origin units, placebo sets and the three-bin contrast. Groups (families) follow the unshifted origins."""
        t, c = self.tree, self.corpus
        origins = self.origins if origins is None else origins
        groups = [self.origin_family(o) for o in origins]
        if pivot_shift:
            origins = [self.shift(o, pivot_shift) for o in origins]
        stop = None
        if stop_shared:
            cnt = collections.Counter(u for o in origins for u in t.ancestors(int(t.parent[o]))[:-1])
            stop = {u for u, k in cnt.items() if k > 1}
        ounits = [Unit(t, c, o, self.target, K_DISPLAY, include_terminal, stop_at=stop) for o in origins]
        psets = self.placebo_sets(origins, include_terminal)
        return ounits, psets, contrast(ounits, psets, groups, V, self.rng)

    def shift(self, o, s):
        """Move the pivot s branches down (s>0: the largest target child) or up (s<0: the parent)."""
        t = self.tree
        for _ in range(abs(s)):
            if s < 0 and t.parent[o] > 0:
                o = int(t.parent[o])
            elif s > 0:
                kids = [k for k in t.kids[o] if t.pw[k] == self.target and not t.is_tip[k]]
                if kids:
                    o = max(kids, key=lambda k: t.ntip[k])
        return o

    def placebo_sets(self, origins, include_terminal):
        """n_placebo sets, each one matched placebo node per origin (drawn uniformly from its k nearest).
        Sets self.pools / self.match_level for these origins (also on a cache hit)."""
        t, c = self.tree, self.corpus
        cache = self.__dict__.setdefault("_psets", {})
        key = (tuple(origins), include_terminal)
        if key not in cache:
            matched = [self.match_pool(o) for o in origins]
            pools = [m[0] for m in matched]
            units = {}
            for nn in pools:
                for q in nn:
                    if q not in units:
                        units[q] = Unit(t, c, int(q), "C3", K_DISPLAY, include_terminal)
            rng = np.random.default_rng(1)                   # fixed: identical placebo draws across value scales
            sets = [[units[nn[rng.integers(len(nn))]] for nn in pools] for _ in range(self.n_placebo)]
            cache[key] = (sets, pools, [m[1] for m in matched], units)
        sets, self.pools, self.match_level, self.pool_units = cache[key]
        return sets


# ---------------------------------------------------------------- display profile ----------------------------

def profile(units, V, edges, bw=1.25):
    """Per rank x_-K..x_+K: origin-weighted quantiles, frac>0, n origins and a smoothed weighted density."""
    ranks = list(range(-K_DISPLAY, K_DISPLAY + 1))
    centers = (edges[:-1] + edges[1:]) / 2
    kern = np.exp(-0.5 * ((centers[:, None] - centers[None, :]) / bw) ** 2)
    out = {k: [] for k in ("median", "q10", "q25", "q75", "q90", "frac_pos", "n_origins", "n_subs", "density")}
    for k in ranks:
        bins = [u.bin((k,), V) for u in units]
        p = pooled(bins)
        n_or = sum(b is not None for b in bins)
        if p is None:
            for key in out:
                out[key].append(None if key not in ("n_origins", "n_subs") else 0)
            continue
        v, w = p
        for key, q in (("median", 0.5), ("q10", 0.1), ("q25", 0.25), ("q75", 0.75), ("q90", 0.9)):
            out[key].append(_f(wquantile(v, w, q), 3))
        out["frac_pos"].append(_f(float(w[v > 0].sum() / w.sum()), 3))
        out["n_origins"].append(n_or)
        out["n_subs"].append(int(sum(b[0].size for b in bins if b is not None)))
        h, _ = np.histogram(np.clip(v, edges[0], edges[-1] - 1e-9), bins=edges, weights=w)
        d = kern @ h
        d = d / (d.sum() * (edges[1] - edges[0]))
        out["density"].append([_f(x, 4) for x in d])
    out["ranks"] = ranks
    return out


def placebo_profile(psets, V):
    """Per rank: median over placebo sets of the pooled placebo median (+ 2.5/97.5% band)."""
    meds = []
    for ps in psets[:200]:
        row = []
        for k in range(-K_DISPLAY, K_DISPLAY + 1):
            m, n = pooled_median([u.bin((k,), V) for u in ps])
            row.append(m)
        meds.append(row)
    M = np.array(meds, dtype=float)
    out = {"median": [], "lo": [], "hi": []}
    for j in range(M.shape[1]):
        col = M[:, j][np.isfinite(M[:, j])]
        out["median"].append(_f(np.median(col), 3) if col.size else None)
        out["lo"].append(_f(np.quantile(col, 0.025), 3) if col.size else None)
        out["hi"].append(_f(np.quantile(col, 0.975), 3) if col.size else None)
    return out


# ---------------------------------------------------------------- sister contrast ----------------------------

def sister_contrast(an: Analysis, V, include_terminal):
    t, c = an.tree, an.corpus
    pairs = []
    for o, fam in zip(an.origins, an.groups):
        p = int(t.parent[o])
        sis = [s for s in t.kids[p] if s != o and t.pw[s] == "C3"]
        if not sis:
            continue
        ou = Unit(t, c, o, an.target, K_DISPLAY, include_terminal, pre=False)
        su = [Unit(t, c, s, "C3", K_DISPLAY, include_terminal, pre=False) for s in sis]
        row = {"origin": t.name[o], "family": fam}
        for b in ("x0", "post"):
            ks = BINS[b]
            ob = ou.bin(ks, V)
            sb = pooled([u.bin(ks, V) for u in su])
            row[b] = [_f(wquantile(*ob, 0.5), 3) if ob else None,
                      _f(wquantile(sb[0], sb[1], 0.5), 3) if sb else None]
        pairs.append(row)
    out = {"pairs": pairs}
    for b in ("x0", "post"):
        d = [r[b][0] - r[b][1] for r in pairs if r[b][0] is not None and r[b][1] is not None]
        out[b] = {"n": len(d), "median_diff": _f(np.median(d), 3) if d else None,
                  "frac_target_higher": _f(np.mean(np.array(d) > 0), 3) if d else None, "p_sign": _f(sign_test(d))}
    return out


# ---------------------------------------------------------------- nonsyn / syn ------------------------------

def omega_counts(an: Analysis, u: Unit, nb=5):
    """Branch-defined windows (not substitution-count-defined, which would bias the ratio): pre = the nb branches
    above the transition branch, x0 = the transition branch, post = the branches at depth 1..nb along the tip
    paths (path-weighted). Returns {window: (nonsyn, syn)}."""
    c = an.corpus
    pre = u.pre_nodes[:nb]
    out = {"pre": (float(c.n_ns[pre].sum()) if pre else 0.0, float(c.syn_by_node[pre].sum()) if pre else 0.0),
           "x0": (float(c.n_ns[u.node]), float(c.syn_by_node[u.node]))}
    ns = sy = 0.0
    if u.paths:
        w = 1.0 / len(u.paths)
        for path in u.paths:
            for v in path[:nb]:
                ns += w * c.n_ns[v]
                sy += w * c.syn_by_node[v]
    out["post"] = (ns, sy)
    return out


def omega(an: Analysis, ounits, B=1000):
    """Nonsyn/syn per window: the origins' pooled ratio vs the expected ratio of their matched placebo pools
    (each origin's placebo counts = the mean over its pool). CI/p from the hierarchical bootstrap of the
    log ratio difference."""
    real = [omega_counts(an, u) for u in ounits]
    plac = []
    for nn in an.pools:
        cs = [omega_counts(an, an.pool_units[q]) for q in nn]
        plac.append({w: tuple(np.mean([x[w][j] for x in cs]) for j in (0, 1)) for w in ("pre", "x0", "post")})
    draws = hier_boot(an.groups, np.random.default_rng(4), B)
    out = {}
    for w in ("pre", "x0", "post"):
        R = np.array([r[w] for r in real])
        P = np.array([q[w] for q in plac])

        def lr(idx):
            r, q = R[idx].sum(0), P[idx].sum(0)
            return math.log(r[0] / r[1]) - math.log(q[0] / q[1]) if min(r[1], q[1], r[0], q[0]) > 0 else np.nan
        allidx = np.arange(len(real))
        bs = np.array([lr(np.asarray(d)) for d in draws])
        bs = bs[np.isfinite(bs)]
        rs, ps = R.sum(0), P.sum(0)
        out[w] = {"real": _f(rs[0] / rs[1]) if rs[1] else None, "placebo": _f(ps[0] / ps[1]) if ps[1] else None,
                  "log_ratio": _f(lr(allidx)),
                  "ci": [_f(np.quantile(bs, 0.025)), _f(np.quantile(bs, 0.975))] if bs.size else None,
                  "p": _f(p_boot(bs)), "nonsyn": _f(rs[0], 1), "syn": _f(rs[1], 1)}
    return out


# ---------------------------------------------------------------- convergence + timing ----------------------

def gains_below(tree: Tree, top: int, state: str):
    """(col, derived aa) gained on the branch into `top` or anywhere in its `state` subtree (presence)."""
    g = set()
    stack = [top]
    while stack:
        i = stack.pop()
        for a, col, b in tree.muts[i]:
            if a in AA20 and b in AA20 and a != b:
                g.add((col, b))
        stack.extend(k for k in tree.kids[i] if tree.pw[k] == state)
    return g


def convergence(an: Analysis, min_origins=3, alpha=0.05, matrices=False):
    """States gained in >= min_origins independent origins beyond the placebo expectation (placebo-rank p),
    and the leave-one-origin-out convergent set used for each origin's timing row."""
    t = an.tree
    G = [gains_below(t, o, an.target) for o in an.origins]
    counts = collections.Counter(s for g in G for s in g)
    cand = sorted(s for s, k in counts.items() if k >= max(2, min_origins - 1))
    pool_g = {}
    for nn in an.pools:
        for q in nn:
            if q not in pool_g:
                pool_g[q] = gains_below(t, int(q), "C3")
    rng = np.random.default_rng(2)
    draws = np.array([[nn[rng.integers(len(nn))] for nn in an.pools] for _ in range(an.n_placebo)])
    cidx = {s: j for j, s in enumerate(cand)}
    # placebo membership per (draw, origin slot, state)
    Pm = np.zeros((an.n_placebo, len(an.origins), len(cand)), dtype=bool)
    for r in range(an.n_placebo):
        for j, q in enumerate(draws[r]):
            for s in pool_g[q]:
                if s in cidx:
                    Pm[r, j, cidx[s]] = True
    Om = np.zeros((len(an.origins), len(cand)), dtype=bool)
    for j, g in enumerate(G):
        for s in g:
            if s in cidx:
                Om[j, cidx[s]] = True
    real = Om.sum(0)
    plac = Pm.sum(1)                                           # (draws, states)
    p = (1 + (plac >= real[None, :]).sum(0)) / (an.n_placebo + 1)
    states = []
    for s, j in cidx.items():
        states.append({"col": s[0], "aa": s[1], "n_origins": int(real[j]), "placebo_mean": _f(plac[:, j].mean(), 2),
                       "p": _f(p[j]), "convergent": bool(real[j] >= min_origins and p[j] < alpha)})
    states.sort(key=lambda d: (-d["n_origins"], d["p"]))
    # leave-one-origin-out convergent sets
    loo = []
    for i in range(len(an.origins)):
        keep = np.ones(len(an.origins), dtype=bool)
        keep[i] = False
        r_ = Om[keep].sum(0)
        p_ = (1 + (Pm[:, keep].sum(1) >= r_[None, :]).sum(0)) / (an.n_placebo + 1)
        loo.append({cand[j] for j in range(len(cand)) if r_[j] >= min_origins and p_[j] < alpha})
    if matrices:                                               # for leave-one-family-out sets (selection_shift)
        return states, loo, G, {"cand": cand, "Om": Om, "Pm": Pm}
    return states, loo, G


def state_status(an: Analysis, u: Unit, col, aa, st):
    """Where (col, aa) first appears relative to unit u's pivot: pre (gained on the pre path within K_DISPLAY
    ranks), ancestral (gained deeper), x0 (on the transition branch), post (inside the subtree, in-state descent;
    rank = first rank of the gaining branch) or never."""
    t, c = an.tree, an.corpus
    o = u.node
    p = int(t.parent[o])
    if st[p] == aa:
        pre_nodes = t.ancestors(p)[:-1]
        j = 0
        while j + 1 < len(pre_nodes) and st[pre_nodes[j + 1]] == aa:
            j += 1
        rank = int(sum(c.n_ns[pre_nodes[:j]]) + 1)            # first rank the gaining branch spans
        if rank <= K_DISPLAY and j + 1 < len(pre_nodes):
            return "pre", -rank
        return "ancestral", -rank
    if st[o] == aa:
        return "x0", 0
    ranks = []
    for pa in u.paths_all:
        cum = 0
        for v in pa:
            if st[v] == aa and st[int(t.parent[v])] != aa:
                ranks.append(cum + 1)
                break
            cum += c.n_ns[v]
    return ("post", int(min(ranks))) if ranks else ("never", None)


def timing(an: Analysis, ounits, panel, loo, states_at):
    """For each origin x panel state: where it first appears, with its frequency in the target and sister tips."""
    t = an.tree
    rows = []
    for i, (o, u) in enumerate(zip(an.origins, ounits)):
        p = int(t.parent[o])
        tips = [pa[-1] for pa in u.paths_all]
        sis_tips = []
        for s_ in t.kids[p]:
            if s_ != o and t.pw[s_] == "C3":
                sis_tips += [s_] if t.is_tip[s_] else [pa[-1] for pa in descend_paths(t, s_, "C3", True)]
        row = []
        for col, aa in panel:
            st = states_at[col]
            status, where = state_status(an, u, col, aa, st)
            f_t = float(np.mean([st[x] == aa for x in tips])) if tips else None
            f_s = float(np.mean([st[x] == aa for x in sis_tips])) if sis_tips else None
            row.append({"status": status, "rank": where, "f_target": _f(f_t, 3), "f_sister": _f(f_s, 3),
                        "loo_convergent": (col, aa) in loo[i]})
        rows.append(row)
    return rows


def timing_enrichment(an: Analysis, ounits, sets, states_at, B=1000):
    """Precede vs follow, model-free: per origin, the number of states in its set (the leave-one-origin-out
    convergent set, or the literature states) first appearing in each window (pre / x0 / post), against the mean
    over its matched placebo pool (same states, C3 descent). Excess = sum(real - placebo); CI/p from the
    hierarchical bootstrap."""
    windows = ("pre", "x0", "post")
    real, plac = [], []
    for i, u in enumerate(ounits):
        S = sets[i]
        r = collections.Counter(state_status(an, u, col, aa, states_at[col])[0] for col, aa in S)
        real.append([r[w] for w in windows])
        ps = []
        for q in an.pools[i]:
            pu = an.pool_units[q]
            c_ = collections.Counter(state_status(an, pu, col, aa, states_at[col])[0] for col, aa in S)
            ps.append([c_[w] for w in windows])
        plac.append(np.mean(ps, axis=0) if ps else np.zeros(3))
    R, P = np.array(real, dtype=float), np.array(plac, dtype=float)
    draws = hier_boot(an.groups, np.random.default_rng(5), B)
    out = {"n_states_per_origin": _f(np.mean([len(x) for x in sets]), 2)}
    for j, w in enumerate(windows):
        bs = np.array([(R[d, j] - P[d, j]).sum() for d in map(np.asarray, draws)])
        out[w] = {"real": _f(R[:, j].sum(), 2), "placebo": _f(P[:, j].sum(), 2),
                  "excess": _f((R[:, j] - P[:, j]).sum(), 2),
                  "ci": [_f(np.quantile(bs, 0.025), 2), _f(np.quantile(bs, 0.975), 2)], "p": _f(p_boot(bs))}
    return out


# ---------------------------------------------------------------- priming ------------------------------------

def residue_index_map(tree: Tree, node: int):
    """Alignment column -> 0-based residue index in the node's ORF (gap columns removed)."""
    s = tree.aligned_aa(node)
    m, r = {}, 0
    for j, a in enumerate(s):
        if a != "-":
            m[j + 1] = r
            r += 1
    return m, s


def priming_nodes(an: Analysis):
    """Nodes read for priming: each origin's first target node + PRIMING_DEPTH ancestors, and the same for every
    placebo-pool node."""
    t = an.tree
    nodes = set()
    tops = list(an.origins) + [int(q) for nn in an.pools for q in nn]
    for o in tops:
        nodes.update(([o] + t.ancestors(int(t.parent[o])))[:PRIMING_DEPTH + 1])
    return sorted(nodes)


def extract_priming(an: Analysis, panel, cand_npz):
    """Model gamma of each panel state at each priming node, from the GPU candidate dump. None where the state
    is already present at that node or is not one nucleotide away; NaN-free JSON."""
    t, c = an.tree, an.corpus
    d = np.load(cand_npz)
    off, gam, pos, var = d["offsets"], d["gamma"], d["pos"], d["var"]
    row_of = dict(zip(d["pid"].tolist(), d["row"].tolist()))
    out = {}
    n_checked = 0
    for u in priming_nodes(an):
        row = row_of.get(t.node_id[u])
        if row is None:
            continue
        cmap, s = residue_index_map(t, u)
        # validate the column -> residue map against this parent's own corpus records
        recs = np.nonzero(c.parent == u)[0][:5]
        for r in recs:
            nt = int(c.sub_nt[r][1:-1]) - 1
            if cmap.get(int(c.col[r])) != nt // 3:
                raise SystemExit(f"column map mismatch at node {t.name[u]} record {r}")
            n_checked += 1
        a, b = off[row], off[row + 1]
        P, Vv, G = pos[a:b], var[a:b], gam[a:b]
        vals = []
        for col, aa in panel:
            ri = cmap.get(col)
            if ri is None or s[col - 1] == aa:
                vals.append(None)
                continue
            hit = np.nonzero((P == ri) & (Vv == ord(aa)))[0]
            vals.append(_f(float(G[hit[0]]), 3) if hit.size else None)
        out[t.node_id[u]] = vals
    print(f"priming: {len(out)} nodes, column map validated on {n_checked} records", flush=True)
    return out


def priming_summary(an: Analysis, panel, gamma_by_node, timing_rows):
    """Trajectories d = 0..PRIMING_DEPTH (0 = first target node, 1 = top of the transition branch, ...): for every
    (origin, state) the origin later gains (x0/post), the predicted gamma at each ancestor minus the median over its
    matched placebo nodes at the same depth; pooled as a median over pairs."""
    t = an.tree
    P = len(panel)
    traj = []
    for i, o in enumerate(an.origins):
        anc = ([o] + t.ancestors(int(t.parent[o])))[:PRIMING_DEPTH + 1]
        pl = [([int(q)] + t.ancestors(int(t.parent[q])))[:PRIMING_DEPTH + 1] for q in an.pools[i]]
        for j in range(P):
            if timing_rows[i][j]["status"] not in ("x0", "post"):
                continue
            real, plac = [], []
            for dpt in range(PRIMING_DEPTH + 1):
                g = gamma_by_node.get(t.node_id[anc[dpt]]) if dpt < len(anc) else None
                real.append(g[j] if g else None)
                vals = [gamma_by_node.get(t.node_id[p_[dpt]], [None] * P)[j] for p_ in pl if dpt < len(p_)]
                vals = [v for v in vals if v is not None]
                plac.append(float(np.median(vals)) if vals else None)
            traj.append({"origin": i, "state": j, "real": real, "placebo": plac})
    summ = {"depth": list(range(PRIMING_DEPTH + 1)), "median_delta": [], "n": []}
    for dpt in range(PRIMING_DEPTH + 1):
        d = [tr["real"][dpt] - tr["placebo"][dpt] for tr in traj
             if tr["real"][dpt] is not None and tr["placebo"][dpt] is not None]
        summ["median_delta"].append(_f(np.median(d), 3) if d else None)
        summ["n"].append(len(d))
    return {"trajectories": traj, "summary": summ}


# ---------------------------------------------------------------- driver --------------------------------------

def build(args):
    tree = Tree(json.load(open(args.auspice)))
    corpus = Corpus(args.corpus, args.gamma, tree)
    an = Analysis(tree, corpus, args.target, n_placebo=args.n_placebo, seed=args.seed)
    t = tree
    print(f"{args.target}: {len(an.all_origins)} origins, {len(an.origins)} pass filters; "
          f"placebo pool {len(an.pool)} pure-C3 internal nodes", flush=True)
    G = corpus.gamma
    values = {"gamma": G, "gamma_adj": corpus.adjusted_gamma(tree), "percentile": corpus.pct,
              "log_recurrence": np.where(corpus.nonsyn, np.log1p(corpus.recurrence), np.nan)}
    edges = np.arange(-30, 31, 1.0)

    # primary (internal) and all-branch runs on gamma
    ounits, psets, primary = an.run(False, G, "gamma")
    ounits_all, psets_all, allb = an.run(True, G, "gamma")
    sens = [{"name": "primary (internal branches)", **_flat(primary)},
            {"name": "all branches", **_flat(allb)}]
    for vname in ("gamma_adj", "percentile", "log_recurrence"):
        V = values[vname]
        if np.isfinite(V[corpus.nonsyn]).any():
            sens.append({"name": {"gamma_adj": "C3-adjusted γ", "percentile": "candidate percentile", "log_recurrence": "log recurrence"}[vname], **_flat(contrast(ounits, psets, an.groups, V, an.rng))})
    split_test = np.where(corpus.split == "test", G, np.nan)
    sens.append({"name": "test split only",
                 **_flat(contrast(ounits, psets, an.groups, split_test, an.rng))})
    sens.append({"name": "unique pre-path", **_flat(an.run(False, G, "gamma", stop_shared=True)[2])})
    for s in (-1, 1):
        sens.append({"name": f"pivot {'up' if s < 0 else 'down'} one branch",
                     **_flat(an.run(False, G, "gamma", pivot_shift=s)[2])})
    # all origins (no confidence / size filter, source state still required)
    an_all = [o for o in an.all_origins if t.pw[t.parent[o]] in an.sources]
    sens.append({"name": f"all {len(an_all)} origins",
                 **_flat(an.run(False, G, "gamma", origins=an_all)[2])})
    an.run(False, G, "gamma")                                    # restore pools for the primary origins
    # event-weighted: every substitution weight 1 (origins weighted by their substitution count)
    sens.append({"name": "event-weighted", **_flat(_event_weighted(ounits, psets, an, G))})
    # placebo self-test: placebo nodes as pseudo-origins against the remaining pool
    sens.append({"name": "self-test (placebo as origins)", **_flat(_self_placebo(an, G))})
    an.run(False, G, "gamma")                                    # restore pools for the primary origins

    prof = {"internal": profile(ounits, G, edges), "all": profile(ounits_all, G, edges)}
    prof["internal"]["placebo"] = placebo_profile(psets, G)
    prof["all"]["placebo"] = placebo_profile(psets_all, G)

    sister = sister_contrast(an, G, False)
    om = omega(an, ounits)
    conv_states, loo, _ = convergence(an)
    convergent = [(s["col"], s["aa"]) for s in conv_states if s["convergent"]]
    panel = list(dict.fromkeys(convergent + [s for s in LITERATURE]))
    states_at = t.state_at(sorted({c for c, _ in panel} | {c for S in loo for c, _ in S}))
    trows = timing(an, ounits, panel, loo, states_at)
    tally = collections.Counter(cell["status"] for row in trows for cell in row)
    loo_sets = [sorted(S) for S in loo]
    c4_states = []
    if args.target != "C4":
        # Do these lineages already carry the C4-type changes? The C4-convergent set (all C4 origins) as the
        # state set for this target's origins: a precede test for C2 intermediates, a specificity test for CAM.
        an4 = Analysis(tree, corpus, "C4", n_placebo=args.n_placebo, seed=args.seed)
        an4.run(False, G, "gamma")
        c4_states = [(d["col"], d["aa"]) for d in convergence(an4)[0] if d["convergent"]]
        states_at.update(t.state_at(sorted({c for c, _ in c4_states} - set(states_at))))
    enrich = {"loo_convergent": timing_enrichment(an, ounits, loo_sets, states_at),
              "literature": timing_enrichment(an, ounits, [list(LITERATURE)] * len(ounits), states_at)}
    if c4_states:
        enrich["C4_convergent"] = timing_enrichment(an, ounits, [c4_states] * len(ounits), states_at)
    # sensitivity: the same test with the pivot moved one branch up / down (ASR couples the pathway switch and
    # sequence changes onto the same branch, so x0 may absorb neighbouring gains)
    for sh in (-1, 1):
        su = an.run(False, G, "gamma", pivot_shift=sh)[0]
        enrich[f"loo_convergent, pivot {'up' if sh < 0 else 'down'}"] = timing_enrichment(an, su, loo_sets, states_at)
    an.run(False, G, "gamma")                                    # restore the primary pools
    lit_tips = []
    for j, (col, aa) in enumerate(panel):
        if (col, aa) not in LITERATURE:
            continue
        ft = [r[j]["f_target"] for r in trows if r[j]["f_target"] is not None]
        fs = [r[j]["f_sister"] for r in trows if r[j]["f_sister"] is not None]
        lit_tips.append({"state": f"{aa}{col}", "mean_f_target": _f(np.mean(ft), 3) if ft else None,
                         "mean_f_sister": _f(np.mean(fs), 3) if fs else None, "n_sister": len(fs),
                         "status": dict(collections.Counter(r[j]["status"] for r in trows))})

    priming = None
    if args.priming and pathlib.Path(args.priming).exists():
        pj = json.load(open(args.priming))
        blk = pj.get(args.target)
        if blk:
            idx = {tuple(s): j for j, s in enumerate(blk["panel"])}
            gb = {k: [v[idx[tuple(s)]] if tuple(s) in idx else None for s in panel] for k, v in blk["gamma"].items()}
            priming = priming_summary(an, panel, gb, trows)

    origins = []
    for i, o in enumerate(an.origins):
        u = ounits[i]
        p = int(t.parent[o])
        lineages = collections.Counter(t.tip_lineage[pa[-1]] for pa in u.paths_all)
        lineages.pop(None, None)
        origins.append({"node": t.name[o], "node_id": t.node_id[o], "family": an.groups[i],
                        "lineage": lineages.most_common(1)[0][0] if lineages else None,
                        "parent_state": t.pw[p], "conf": _f(t.pconf[o], 3), "parent_conf": _f(t.pconf[p], 3),
                        "n_target_tips": len(u.paths_all), "div": _f(t.div[o], 4),
                        "x0_nonsyn": int(corpus.n_ns[o]), "x0_syn": int(corpus.syn_by_node[o]),
                        "post_reach": max(u.post) if u.post else 0, "match_level": an.match_level[i]})

    def med(b):
        return _f(wquantile(*b, 0.5), 3) if b else None
    for i, u in enumerate(ounits):
        origins[i].update({"median_pre": med(u.bin(BINS["pre"], G)), "median_x0": med(u.bin(BINS["x0"], G)),
                           "median_post": med(u.bin(BINS["post"], G))})

    data = {"dataset": args.dataset, "label": args.label, "target": args.target, "sources": list(an.sources),
            "colors": dict(zip(("pre", "x0", "post"), an.colors)), "kappa": corpus.meta.get("kappa"),
            "n_origins_total": len(an.all_origins), "n_origins": len(an.origins), "k_bin": K_BIN,
            "edges": edges.tolist(), "profile": prof, "bins": primary, "bins_all": allb, "sensitivity": sens,
            "sister": sister, "omega": om,
            "convergence": {"states": conv_states[:60], "panel": [list(s) for s in panel],
                            "literature": [list(s) for s in LITERATURE]},
            "timing": {"panel": [f"{a}{c}" for c, a in panel], "rows": trows, "tally": dict(tally),
                       "enrichment": enrich, "literature_tips": lit_tips},
            "priming": priming, "selection": _selection_block(args), "origins": origins,
            "coverage": {"nonsyn_records": int(corpus.nonsyn.sum()),
                         "with_gamma": int(np.isfinite(corpus.gamma[corpus.nonsyn]).sum())}}
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.dataset}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    _upsert_meta(out.parent / "meta.json", args.dataset, args.label or args.dataset)
    if args.origins_tsv:
        pathlib.Path(args.origins_tsv).parent.mkdir(parents=True, exist_ok=True)
        cols = list(origins[0])
        with open(args.origins_tsv, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in origins:
                fh.write("\t".join("" if r[k] is None else str(r[k]) for k in cols) + "\n")
    _report(data)
    return data


def _selection_block(args):
    """The selection_shift.py results (committed seam) for the figure: the reference fits, every target's block
    (C4, CAM and the heterotroph control, for the comparison forest) and which of them is this dataset's."""
    if not getattr(args, "selection", None) or not pathlib.Path(args.selection).exists():
        return None
    sel = json.load(open(args.selection))
    return {"this": args.target if args.target in sel["targets"] else None, "meta": sel.get("_meta"),
            "reference": sel["reference"], "targets": sel["targets"]}


def _flat(res):
    return {b: {"delta": res[b]["delta"], "ci": res[b]["ci"], "p": res[b]["p"], "real": res[b]["real"],
                "placebo": res[b]["placebo"]} for b in ("pre", "x0", "post", "D")}


def _event_weighted(ounits, psets, an, V):
    """As contrast(), but each unit's bin weight is its number of substitutions (not 1)."""
    class _W:
        def __init__(self, u):
            self.u = u

        def bin(self, ks, V):
            b = self.u.bin(ks, V)
            if b is None:
                return None
            n = sum(self.u.samples(k)[0].size for k in ks if self.u.samples(k) is not None)
            return b[0], b[1] * n
    return contrast([_W(u) for u in ounits], [[_W(u) for u in ps] for ps in psets], an.groups, V, an.rng, B=300)


def _self_placebo(an, V):
    """Pseudo-origins = the nearest placebo node of each origin; placebos = the rest of that origin's pool."""
    t, c = an.tree, an.corpus
    pu = [an.pool_units[nn[0]] for nn in an.pools]
    rest = [[an.pool_units[q] for q in nn[1:]] for nn in an.pools]
    rng = np.random.default_rng(3)
    psets = [[r[rng.integers(len(r))] for r in rest] for _ in range(200)]
    return contrast(pu, psets, an.groups, V, an.rng, B=300)


def _upsert_meta(meta_path, dataset, label):
    meta = {"datasets": [], "default": dataset}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            pass
    ds = [d for d in meta.get("datasets", []) if d.get("id") != dataset]
    ds.append({"id": dataset, "label": label})
    meta["datasets"] = sorted(ds, key=lambda d: d["id"])
    meta.setdefault("default", dataset)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def _report(d):
    print(f"wrote {d['dataset']}: {d['n_origins']}/{d['n_origins_total']} origins; "
          f"gamma coverage {d['coverage']['with_gamma']}/{d['coverage']['nonsyn_records']}")
    for row in d["sensitivity"]:
        cells = "  ".join(f"{b}={row[b]['delta']:+.2f}" + (f" [{row[b]['ci'][0]:+.2f},{row[b]['ci'][1]:+.2f}]"
                                                          if row[b]['ci'] else "") + f" p={row[b]['p']}"
                          if row[b]["delta"] is not None else f"{b}=NA" for b in ("pre", "x0", "post", "D"))
        print(f"  {row['name']:<48} {cells}")
    s = d["sister"]
    print(f"  sister: x0 {s['x0']}  post {s['post']}")
    print(f"  nonsyn/syn: " + "  ".join(f"{k}={v['real']} (placebo {v['placebo']}, logratio {v['log_ratio']} "
                                         f"{v['ci']}, p={v['p']})" for k, v in d["omega"].items()))
    for name, e in d["timing"]["enrichment"].items():
        print(f"  timing excess [{name}, {e['n_states_per_origin']} states/origin]: " + "  ".join(
            f"{w}={e[w]['real']} vs {e[w]['placebo']} ({e[w]['excess']:+} {e[w]['ci']}, p={e[w]['p']})"
            for w in ("pre", "x0", "post")))
    conv = [s for s in d["convergence"]["states"] if s["convergent"]]
    print(f"  convergent states: {len(conv)}: " + ", ".join(f"{s['aa']}{s['col']}({s['n_origins']})" for s in conv[:20]))
    print(f"  timing tally: {d['timing']['tally']}")
    for r in d["timing"]["literature_tips"]:
        print(f"    {r['state']}: f_target {r['mean_f_target']}  f_sister {r['mean_f_sister']} (n={r['n_sister']})  {r['status']}")
    if d["priming"]:
        print(f"  priming median delta by depth: {d['priming']['summary']['median_delta']}")


def cmd_extract_priming(args):
    out = json.load(open(args.out)) if pathlib.Path(args.out).exists() else {}
    tree = Tree(json.load(open(args.auspice)))
    corpus = Corpus(args.corpus, args.gamma, tree)
    for target in args.targets:
        an = Analysis(tree, corpus, target, n_placebo=args.n_placebo, seed=args.seed)
        an.run(False, corpus.gamma, "gamma")
        conv_states, loo, _ = convergence(an)
        convergent = [(s["col"], s["aa"]) for s in conv_states if s["convergent"]]
        panel = list(dict.fromkeys(convergent + list(LITERATURE)))
        out[target] = {"panel": [list(s) for s in panel], "gamma": extract_priming(an, panel, args.candidates)}
    meta = {"kappa": corpus.meta.get("kappa"), "corpus_sha256": corpus.meta.get("corpus_sha256"),
            "depth": PRIMING_DEPTH}
    out["_meta"] = meta
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out}")


# ---------------------------------------------------------------- self-test ------------------------------------

def self_test():
    """Toy-tree checks: rank weights sum to 1 per origin per rank; descent stops at reversions; placebo pool is
    pure C3; the column -> residue map skips gaps."""
    def node(name, pw, muts=(), kids=(), nid=None):
        n = {"name": name, "node_attrs": {"pathway": {"value": pw, "confidence": {pw: 1.0}}, "div": 0.1,
                                          "node_id": {"value": nid or name}, "family": {"value": "F"},
                                          "order": {"value": "O"}, "clade": {"value": "angiosperms"}},
             "branch_attrs": {"mutations": {"rbcL": list(muts)}}}
        if kids:
            n["children"] = list(kids)
        return n
    tips = lambda p, pw, k: [node(f"{p}{j}", pw, ("A2C",) if j == 0 else ()) for j in range(k)]
    c4 = node("o", "C4", ("A1S",), [node("c4a", "C4", (), tips("ta", "C4", 2)),
                                     node("rev", "C3", (), tips("tr", "C3", 2)),
                                     node("c4b", "C4", (), tips("tb", "C4", 3))])
    c3 = node("s", "C3", (), [node("s1", "C3", (), tips("sa", "C3", 2)), node("s2", "C3", (), tips("sb", "C3", 2))])
    root = node("root", "C3", (), [node("p", "C3", (), [c4, c3]), node("q", "C3", (), tips("tq", "C3", 3))])
    t = Tree({"root_sequence": {"rbcL": "AA-A"}, "tree": root})
    paths = descend_paths(t, t.name.index("o"), "C4", True)
    assert len(paths) == 5, paths                                    # 2 + 3 C4 tips; the reversal clade dropped
    assert all(t.pw[u] == "C4" for pa in paths for u in pa)
    n_ns = np.array([1 if t.name[i] in ("o", "c4a", "c4b", "p") else (2 if t.name[i].startswith("t") else 0)
                     for i in range(t.n)])
    nsb = [np.arange(k) + 10 * i for i, k in enumerate(n_ns)]
    for k, (idx, w) in smear(paths, n_ns, nsb, 4).items():
        assert abs(w.sum() - 1) < 1e-12, (k, w.sum())
    m, s = residue_index_map(t, t.name.index("o"))
    assert s == "SA-A" and m == {1: 0, 2: 1, 4: 2}, (s, m)
    an = Analysis.__new__(Analysis)
    an.tree, an.corpus = t, type("C", (), {"n_ns": n_ns})()
    an._pure_c3()
    names = {t.name[i] for i in an.pool}
    assert names <= {"s", "s1", "s2", "q"} and "p" not in names and "rev" not in names, names
    print("self-test ok")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    e = sub.add_parser("extract-priming")
    for p in (b, e):
        p.add_argument("--auspice", required=True)
        p.add_argument("--corpus", required=True)
        p.add_argument("--gamma", required=True, help="per-record gamma seam (substitution_gamma.json)")
        p.add_argument("--n-placebo", type=int, default=500)
        p.add_argument("--seed", type=int, default=0)
    b.add_argument("--target", choices=sorted(TARGETS), default="C4")
    b.add_argument("--priming", help="committed priming.json (optional)")
    b.add_argument("--selection", help="committed selection.json from selection_shift.py (optional)")
    b.add_argument("--dataset", required=True)
    b.add_argument("--label")
    b.add_argument("--out-dir", default="viz/pathway-transition/data")
    b.add_argument("--origins-tsv")
    e.add_argument("--targets", nargs="+", default=["C4", "CAM", "C3-C4"])
    e.add_argument("--candidates", required=True, help="score_gamma.py --candidates-out npz")
    e.add_argument("--out", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        self_test()
    elif args.cmd == "build":
        build(args)
    else:
        cmd_extract_priming(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
