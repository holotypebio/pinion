#!/usr/bin/env python3
"""Do independent C3->C4 origins converge in their fitness landscapes?

A node's landscape is its full within-site-centered selective-effect profile over the confident columns,
``gamma~_n[i, v] = kappa * (logp_n[i, v] - mean_a logp_n[i, a])`` (475 sites x 20 AA; ``preference_profiles.py``),
read from the GPU dump ``logp.npz``. Every site counts: convergent substitutions are part of a convergent landscape.

Origins follow ``pathway_transition.py`` (branch rubisco-pathway-transition): a C4 node whose parent is C3 or C3-C4,
pathway confidence >= 0.9 at both, and >= 2 C4 tips; an origin's family is the majority family of its C4 tips. Per
origin o, the landscape shift ``Delta_o`` = the mean landscape of o's internal C4 nodes (a sample of up to ``--sub``)
minus the landscape of o's parent. Internal nodes only, so the descendants are reconstructed like the ancestor.

Metrics count only pairs of origins in different families, so one family's shared history cannot pass as
convergence:
  - **alignment**: per origin, cos(Delta_o, u_{-f}) with u_{-f} the mean over the OTHER families of their
    family-mean shift (each family one vote);
  - **pairwise**: the mean cos(Delta_o, Delta_o') over cross-family pairs;
  - **distance ratio**: the RMS node-to-node distance between two origins' descendant nodes over the distance
    between their ancestors (node vs node on both sides; < 1 = the landscapes moved closer), mean over pairs;
  - **unchanged sites**: alignment and pairwise again, each descendant restricted to the columns where it still
    carries the ancestor's residue (convergence beyond the convergent substitutions themselves);
  - **sites**: the per-site norm of the family-balanced mean shift (which sites carry the common direction).

Null: matched placebo branches (``pathway_transition.py``'s rules): pure-C3 internal nodes with C3 ancestry,
pathway confidence >= 0.9, >= 2 tips, size within [n/2, 2n] tips, matched by family -> order -> clade -> any, the
``--k-nn`` nearest (log tips, AA depth) non-nested candidates per origin; each of ``--n-placebo`` sets draws one per
origin and runs the same statistics under the origins' family labels. CIs come from a hierarchical bootstrap
(families, then origins) of the per-origin values, each draw paired with one placebo set; the axis u_{-f} stays
fixed within the bootstrap.

    c4_convergence.py run --dump data/bundle/logp.rbcL.npz --auspice data/auspice/rbcL.auspice.json \\
        --out data/context/c4_convergence.json
    c4_convergence.py self-test
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from preference_profiles import AA, Dump, confident_columns  # noqa: E402
from effect_shifts import C4_STATES, Tables, Tree  # noqa: E402

SOURCES = ("C3", "C3-C4")
CONF = 0.9
MIN_TIPS = 2


def _f(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ---------------------------------------------------------------------------------------------- landscapes

class Landscapes:
    """Per-node centered selective-effect profiles (n_keep, 20) over the confident columns, plus residues."""

    def __init__(self, dump: Dump, tabs: Tables, keep: np.ndarray):
        self.tabs, self.keep, self.kappa = tabs, keep, dump.kappa

    def get(self, i):
        T = self.tabs.T(i)[self.keep]
        return (self.kappa * (T - T.mean(1, keepdims=True))).astype(np.float64), self.tabs.R(i)[self.keep]


def unit(L: Landscapes, a: int, nodes: list[int]):
    """One origin or placebo branch: ancestor a, descendant nodes. Returns (Delta, mean, var, Delta_unchanged, PA)
    or None when the ancestor has a gap at a confident column. Descendants with gaps are skipped."""
    PA, RA = L.get(a)
    if not np.isfinite(PA).all():
        return None
    X, acc, cnt = [], np.zeros_like(PA), np.zeros(PA.shape[0])
    for n in nodes:
        P, R = L.get(n)
        if not np.isfinite(P).all():
            continue
        X.append(P)
        same = (R == RA) & (RA >= 0)
        acc[same] += P[same]
        cnt[same] += 1
    if not X:
        return None
    X = np.stack(X)
    mu = X.mean(0)
    var = float(((X - mu) ** 2).sum((1, 2)).mean())          # mean squared distance of a node to the mean
    du = np.full_like(PA, np.nan)
    ok = cnt > 0
    du[ok] = acc[ok] / cnt[ok, None] - PA[ok]
    return {"delta": mu - PA, "mean": mu, "var": var, "delta_u": du, "anc": PA, "n": len(X)}


# ---------------------------------------------------------------------------------------------- statistics

def cos(x, y):
    m = np.isfinite(x).all(-1) & np.isfinite(y).all(-1)
    a, b = x[m].ravel(), y[m].ravel()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else math.nan


def family_axes(deltas, fams):
    """{family: mean over the OTHER families of their family-mean delta} (NaN-aware: unchanged-site deltas)."""
    by = collections.defaultdict(list)
    for d, f in zip(deltas, fams):
        by[f].append(d)
    fmean = {f: np.nanmean(np.stack(v), 0) for f, v in by.items()}
    return {f: np.nanmean(np.stack([m for g, m in fmean.items() if g != f]), 0) for f in fmean}


def alignment(deltas, fams):
    ax = family_axes(deltas, fams)
    return np.array([cos(d, ax[f]) for d, f in zip(deltas, fams)])


def pairwise(deltas, fams):
    v = [cos(deltas[a], deltas[b]) for a in range(len(deltas)) for b in range(a + 1, len(deltas))
         if fams[a] != fams[b]]
    return float(np.nanmean(v)) if v else math.nan


def distance_ratio(units, fams):
    """Mean over cross-family pairs of RMS node-to-node distance (descendants) / distance (ancestors).
    E||x - y||^2 over x ~ A, y ~ B = ||mu_A - mu_B||^2 + var_A + var_B."""
    r = []
    for a in range(len(units)):
        for b in range(a + 1, len(units)):
            if fams[a] == fams[b]:
                continue
            ua, ub = units[a], units[b]
            d0 = np.linalg.norm(ua["anc"] - ub["anc"])
            if d0 > 1e-9:
                d1 = math.sqrt(float(((ua["mean"] - ub["mean"]) ** 2).sum()) + ua["var"] + ub["var"])
                r.append(d1 / d0)
    return float(np.mean(r)) if r else math.nan


def site_norms(deltas, fams):
    """Per-site norm of the family-balanced mean shift (each family one vote)."""
    by = collections.defaultdict(list)
    for d, f in zip(deltas, fams):
        by[f].append(d)
    m = np.mean(np.stack([np.mean(np.stack(v), 0) for v in by.values()]), 0)
    return np.sqrt((m ** 2).sum(1))


def hier_draws(fams, B, rng):
    """B hierarchical bootstrap draws of origin indices: resample families, then origins within each."""
    by = collections.defaultdict(list)
    for k, f in enumerate(fams):
        by[f].append(k)
    groups = list(by.values())
    out = []
    for _ in range(B):
        idx = []
        for g in rng.integers(len(groups), size=len(groups)):
            mem = groups[g]
            idx.extend(mem[j] for j in rng.integers(len(mem), size=len(mem)))
        out.append(np.asarray(idx))
    return out


def compare(obs_vals, plac_vals, draws):
    """Mean of per-origin values with a hierarchical-bootstrap CI, vs the placebo sets (mean, 95% range, rank p),
    and the paired bootstrap difference (each draw paired with one placebo set)."""
    obs_vals = np.asarray(obs_vals, dtype=float)
    P = np.asarray(plac_vals, dtype=float)                  # (sets, origins)
    obs = float(np.nanmean(obs_vals))
    pm = np.nanmean(P, 1)
    bs = np.array([np.nanmean(obs_vals[ix]) for ix in draws])
    diff = np.array([np.nanmean(obs_vals[ix]) - np.nanmean(P[r % len(P)][ix]) for r, ix in enumerate(draws)])
    return {"mean": _f(obs), "lo": _f(np.quantile(bs, 0.025)), "hi": _f(np.quantile(bs, 0.975)),
            "placebo": _f(pm.mean()), "placebo_lo": _f(np.quantile(pm, 0.025)),
            "placebo_hi": _f(np.quantile(pm, 0.975)), "p_placebo": _f((1 + np.sum(pm >= obs)) / (1 + len(pm)), 4),
            "diff": {"mean": _f(obs - pm.mean()), "lo": _f(np.quantile(diff, 0.025)),
                     "hi": _f(np.quantile(diff, 0.975)),
                     "p": _f(min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))), 4)}}


def summary_vs_null(obs, null, larger=True):
    null = np.asarray(null, dtype=float)
    p = np.mean(null >= obs) if larger else np.mean(null <= obs)
    return {"mean": _f(obs), "placebo": _f(null.mean()), "placebo_lo": _f(np.quantile(null, 0.025)),
            "placebo_hi": _f(np.quantile(null, 0.975)), "p_placebo": _f((1 + p * len(null)) / (1 + len(null)), 4)}


# ---------------------------------------------------------------------------------------------- origins + placebos

def c4_subtree(tree, o, internal_only=True):
    """Nodes in o's subtree reachable from o through C4 nodes only (internal ones by default)."""
    out, stack = [], [o]
    while stack:
        n = stack.pop()
        if tree.pathway[n] != "C4":
            continue
        if not (internal_only and tree.is_tip[n]):
            out.append(n)
        stack.extend(tree.children[n])
    return out


def c4_tips(tree, o):
    out, stack = [], [o]
    while stack:
        n = stack.pop()
        if tree.pathway[n] != "C4":
            continue
        if tree.is_tip[n]:
            out.append(n)
        stack.extend(tree.children[n])
    return out


def find_origins(tree):
    pw, pc = tree.pathway, tree.pconf
    out = []
    for i in range(1, tree.n):
        p = tree.parent[i]
        if pw[i] == "C4" and pw[p] in SOURCES and pc[i] >= CONF and pc[p] >= CONF and len(c4_tips(tree, i)) >= MIN_TIPS:
            out.append(i)
    return out


def origin_family(tree, o):
    fam = collections.Counter(tree.family[t] for t in c4_tips(tree, o))
    fam.pop(None, None)
    return fam.most_common(1)[0][0] if fam else tree.family[o]


def nested(tree, a, b):
    return (a <= b <= tree.end[a]) or (b <= a <= tree.end[b])


def placebo_pools(tree, origins, k_nn):
    """Per origin: the k_nn nearest non-nested pure-C3 candidates (family -> order -> clade -> any) and the level."""
    n = tree.n
    pure = np.ones(n, dtype=bool)
    for i in range(n - 1, -1, -1):
        if tree.pathway[i] != "C3":
            pure[i] = False
        if tree.parent[i] >= 0 and not pure[i]:
            pure[tree.parent[i]] = False
    anc = np.zeros(n, dtype=bool)
    for i in range(n):
        p = tree.parent[i]
        anc[i] = tree.pathway[i] == "C3" and (p < 0 or anc[p])
    ntip = np.array([tree.n_tips(i) for i in range(n)])
    pool = np.array([i for i in range(1, n) if not tree.is_tip[i] and pure[i] and anc[i]
                     and tree.pconf[i] >= CONF and tree.pconf[tree.parent[i]] >= CONF and ntip[i] >= MIN_TIPS])
    fam = np.array([tree.group(q) for q in pool], dtype=object)
    order = np.array([tree.order[q] for q in pool], dtype=object)
    clade = np.array([tree.clade[q] for q in pool], dtype=object)
    X = np.stack([np.log(ntip[pool]), tree.depth[pool].astype(float)], 1)
    sd = np.where(X.std(0) > 0, X.std(0), 1.0)
    out = []
    for o in origins:
        nt = len(c4_tips(tree, o))
        size_ok = (ntip[pool] >= max(2, nt / 2)) & (ntip[pool] <= max(2 * nt, 4))
        x = np.array([math.log(nt), float(tree.depth[o])])
        best = None
        for level, arr, key in (("family", fam, origin_family(tree, o)), ("order", order, tree.order[o]),
                                ("clade", clade, tree.clade[o]), ("any", None, None)):
            if level != "any" and key is None:
                continue
            m = size_ok if arr is None else size_ok & (arr == key)
            cand = pool[m]
            if not cand.size:
                continue
            d = np.sqrt((((X[m] - x) / sd) ** 2).sum(1))
            taken = []
            for q in cand[np.argsort(d, kind="stable")]:
                if all(not nested(tree, int(q), a) for a in taken):
                    taken.append(int(q))
                    if len(taken) == k_nn:
                        break
            if len(taken) == k_nn or level == "any":
                best = (taken, level)
                break
        out.append(best)
    return out


# ---------------------------------------------------------------------------------------------- run

def run(args):
    rng = np.random.default_rng(args.seed)
    dump = Dump(args.dump)
    tree = Tree(args.auspice)
    tabs = Tables(dump, tree)
    keep, _ = confident_columns(dump, args.conf_frac)
    L = Landscapes(dump, tabs, keep)

    def sample(nodes):
        nodes = [n for n in nodes if tabs.has(n)]
        if len(nodes) > args.sub:
            nodes = rng.choice(nodes, args.sub, replace=False).tolist()
        return nodes

    origins, units, fams = [], [], []
    for o in find_origins(tree):
        p = int(tree.parent[o])
        if not tabs.has(p):
            continue
        u = unit(L, p, sample(c4_subtree(tree, o)))
        if u is None:
            continue
        origins.append(o)
        units.append(u)
        fams.append(origin_family(tree, o))
    fam_n = collections.Counter(fams)
    print(f"{len(origins)} origins in {len(fam_n)} families: {fam_n.most_common()}", flush=True)

    pools = placebo_pools(tree, origins, args.k_nn)
    pcache = {}
    for taken, _lvl in pools:
        for q in taken:
            if q not in pcache:
                pcache[q] = unit(L, int(tree.parent[q]), sample([n for n in range(q, tree.end[q] + 1)
                                                                  if not tree.is_tip[n]]))
    pools = [([q for q in taken if pcache[q] is not None], lvl) for taken, lvl in pools]
    print(f"placebo pools: {len(pcache)} candidates; match levels "
          f"{collections.Counter(lvl for _t, lvl in pools).most_common()}", flush=True)

    D = [u["delta"] for u in units]
    DU = [u["delta_u"] for u in units]
    obs_align = alignment(D, fams)
    obs_align_u = alignment(DU, fams)
    obs_pair, obs_pair_u = pairwise(D, fams), pairwise(DU, fams)
    obs_ratio = distance_ratio(units, fams)
    obs_sites = site_norms(D, fams)

    prng = np.random.default_rng(args.seed + 1)
    P_align, P_align_u, P_pair, P_pair_u, P_ratio, P_sites = [], [], [], [], [], []
    for _ in range(args.n_placebo):
        pu = [pcache[taken[prng.integers(len(taken))]] for taken, _lvl in pools]
        pd = [u["delta"] for u in pu]
        pdu = [u["delta_u"] for u in pu]
        P_align.append(alignment(pd, fams))
        P_align_u.append(alignment(pdu, fams))
        P_pair.append(pairwise(pd, fams))
        P_pair_u.append(pairwise(pdu, fams))
        P_ratio.append(distance_ratio(pu, fams))
        P_sites.append(site_norms(pd, fams))
    P_align, P_align_u, P_sites = np.array(P_align), np.array(P_align_u), np.array(P_sites)
    draws = hier_draws(fams, args.boot, np.random.default_rng(args.seed + 2))

    summary = {
        "alignment": compare(obs_align, P_align, draws),
        "alignment_unchanged": compare(obs_align_u, P_align_u, draws),
        "pairwise": summary_vs_null(obs_pair, P_pair),
        "pairwise_unchanged": summary_vs_null(obs_pair_u, P_pair_u),
        "distance_ratio": summary_vs_null(obs_ratio, P_ratio, larger=False),
        "frac_positive": _f(np.mean(obs_align > 0), 4),
        "n_origins": len(origins), "n_families": len(fam_n),
    }
    a = summary["alignment"]
    print(f"alignment {a['mean']:+.3f} [{a['lo']:+.3f},{a['hi']:+.3f}] vs placebo {a['placebo']:+.3f} "
          f"[{a['placebo_lo']:+.3f},{a['placebo_hi']:+.3f}]  diff p={a['diff']['p']}; "
          f"unchanged {summary['alignment_unchanged']['mean']:+.3f} (placebo {summary['alignment_unchanged']['placebo']:+.3f})",
          flush=True)
    print(f"pairwise {summary['pairwise']}; distance ratio {summary['distance_ratio']}", flush=True)

    # per family: origin values and the matched placebo branches' alignment (pooled over sets)
    families = []
    for f, n in fam_n.most_common():
        ks = [k for k, g in enumerate(fams) if g == f]
        pv = P_align[:, ks].ravel()
        pv = pv[np.isfinite(pv)]
        families.append({"family": f, "n": n, "mean": _f(np.nanmean(obs_align[ks])),
                         "placebo": {f"q{q:02d}": _f(np.quantile(pv, q / 100)) for q in (5, 25, 50, 75, 95)}})
    allp = P_align.ravel()
    allp = allp[np.isfinite(allp)]
    placebo_all = {f"q{q:02d}": _f(np.quantile(allp, q / 100)) for q in (5, 25, 50, 75, 95)}

    # sites: the family-balanced mean shift's per-site norm, vs placebo; with the dominant ancestral -> derived change
    lit = {c for c, _r in C4_STATES}
    order = np.argsort(-obs_sites)[:args.top_sites]
    R_anc = [tabs.R(int(tree.parent[o])) for o in origins]
    R_desc = [np.stack([tabs.R(n) for n in c4_subtree(tree, o) if tabs.has(n)]) for o in origins]
    sites = []
    for t in order:
        col = int(keep[t])
        anc = collections.Counter(AA[r[col]] for r in R_anc if r[col] >= 0)
        # the most common derived residue: per origin, the set of residues its internal C4 nodes carry that differ
        # from its ancestor's; counted over origins (so "S in 25 of 36 origins")
        der = collections.Counter()
        for Ra, Rd in zip(R_anc, R_desc):
            v = Rd[:, col]
            der.update({AA[int(x)] for x in v[(v >= 0) & (v != Ra[col])]})
        top_der = der.most_common(1)[0] if der else (None, 0)
        sites.append({"col": col + 1, "norm": _f(obs_sites[t], 3), "placebo": _f(P_sites[:, t].mean(), 3),
                      "placebo_q95": _f(np.quantile(P_sites[:, t], 0.95), 3),
                      "anc": anc.most_common(1)[0][0] if anc else None, "der": top_der[0],
                      "n_origins_der": int(top_der[1]), "c4_literature": col in lit})
    print("top sites:", [(s["col"], s["anc"], s["der"], s["n_origins_der"], s["norm"]) for s in sites], flush=True)

    out = {
        "_meta": {"kappa": dump.kappa, "n_confident_columns": int(keep.size), "sub": args.sub, "k_nn": args.k_nn,
                  "n_placebo": args.n_placebo, "boot": args.boot, "seed": args.seed, "pathway_conf": CONF,
                  "min_c4_tips": MIN_TIPS, "sources": list(SOURCES),
                  "landscape": "kappa*(logp - mean_a logp) over the confident columns x 20 AA, all sites"},
        "summary": summary,
        "placebo_alignment": placebo_all,
        "families": families,
        "origins": [{"node_id": tree.ids[o], "parent_id": tree.ids[int(tree.parent[o])], "family": f,
                     "parent_state": tree.pathway[int(tree.parent[o])], "n_c4_tips": len(c4_tips(tree, o)),
                     "n_desc": u["n"], "alignment": _f(al), "alignment_unchanged": _f(alu), "match_level": lvl}
                    for o, f, u, al, alu, (_t, lvl) in zip(origins, fams, units, obs_align, obs_align_u, pools)],
        "sites": sites,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"WROTE {args.out}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- self-test

def self_test(_args):
    rng = np.random.default_rng(0)
    S, A = 40, 20
    fams = ["f1"] * 6 + ["f2"] * 6 + ["f3"] * 6
    common = rng.normal(size=(S, A))
    conv = [common + 1.5 * rng.normal(size=(S, A)) for _ in fams]
    noise = [rng.normal(size=(S, A)) for _ in fams]
    a1, a0 = alignment(conv, fams).mean(), alignment(noise, fams).mean()
    assert a1 > 0.3 and abs(a0) < 0.1, (a1, a0)
    assert pairwise(conv, fams) > 0.2 and abs(pairwise(noise, fams)) < 0.1
    # a family-specific shared direction is NOT cross-family convergence
    fam_only = {f: rng.normal(size=(S, A)) for f in set(fams)}
    a_f = alignment([fam_only[f] + 0.5 * rng.normal(size=(S, A)) for f in fams], fams).mean()
    assert abs(a_f) < 0.15, a_f
    # RMS node-to-node identity: E||x - y||^2 = ||mu_x - mu_y||^2 + var_x + var_y
    X, Y = rng.normal(size=(300, S, A)), rng.normal(1.0, size=(300, S, A))
    ux = {"anc": np.zeros((S, A)), "mean": X.mean(0), "var": float(((X - X.mean(0)) ** 2).sum((1, 2)).mean())}
    uy = {"anc": np.ones((S, A)), "mean": Y.mean(0), "var": float(((Y - Y.mean(0)) ** 2).sum((1, 2)).mean())}
    brute = math.sqrt(np.mean([((x - y) ** 2).sum() for x, y in zip(X, Y[rng.permutation(300)])]))
    r = distance_ratio([ux, uy], ["a", "b"]) * np.linalg.norm(ux["anc"] - uy["anc"])
    assert abs(r - brute) / brute < 0.05, (r, brute)
    draws = hier_draws(fams, 50, rng)
    assert all(len(d) == len(fams) for d in draws)
    print(f"self-test PASS  convergent alignment {a1:+.3f}, noise {a0:+.3f}, family-only {a_f:+.3f}; "
          f"distance identity ok; bootstrap ok")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--dump", required=True, help="logp.npz (scripts/dump_logp.py)")
    r.add_argument("--auspice", required=True, help="the pinned rbcL Auspice tree (pathway, family, order)")
    r.add_argument("--out", required=True)
    r.add_argument("--conf-frac", type=float, default=0.99, help="confident columns: present in >= this frac")
    r.add_argument("--sub", type=int, default=200, help="descendant nodes sampled per origin / placebo")
    r.add_argument("--k-nn", type=int, default=20, help="placebo candidates per origin")
    r.add_argument("--n-placebo", type=int, default=500)
    r.add_argument("--boot", type=int, default=2000)
    r.add_argument("--top-sites", type=int, default=15)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=run)
    t = sp.add_parser("self-test")
    t.set_defaults(fn=self_test)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
