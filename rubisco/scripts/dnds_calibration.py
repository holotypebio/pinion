#!/usr/bin/env python3
"""The synonymous yardstick: what each node's DFE implies for dN/dS, and whether the rbcL tree agrees.

The model's next-substitution law is a softmax over every single-nt move m off the parent x,

    P(m | x) = mu(m) phi(gamma(m)) / sum_m' mu(m') phi(gamma(m')),   phi(g) = g / (1 - e^-g),

with synonymous moves pinned at gamma = 0 (phi = 1) and nonsense moves excluded. Synonymous changes are
therefore the yardstick: a nonsynonymous move with gamma > 0 substitutes faster than a synonymous move of
equal mutation supply, one with gamma < 0 slower. The model's dN/dS at node x follows exactly from its
distribution of fitness effects (DFE), weighted by mutation supply:

    omega(x) = sum_{m in NS(x)} mu(m) phi(gamma(m)) / sum_{m in NS(x)} mu(m)

(the mu scale cancels). The empirical side uses the synonymous changes on a branch as its clock: with n_syn
synonymous changes off parent p, the neutral expectation for nonsynonymous changes in a class C is
n_syn * mu(C) / mu(syn(p)). Two comparisons, for both the frozen contextual model and the context-free
additive baseline (gamma_add = beta_i(v) - beta_i(r), context_gain.json):

  gamma classes  Per unit-wide gamma bin, observed nonsynonymous fixations O over their neutral expectation
                 E0 = sum_b n_syn,b * mu_p(bin) / mu_p(syn): the bin's dN/dS, against phi-bar, the model's own
                 mu- and clock-weighted phi over the same candidates. No rescaling: phi(0) = 1 is the
                 synonymous rate. All branches and the held-out (test) branches; 95% CIs by family bootstrap.
  tree tiles     The tree cut bottom-up into disjoint contiguous tiles, each closed once it holds >= K
                 synonymous changes. Per tile: empirical omega = N / E0 against the exact model expectation
                 sum_b n_syn,b * Z_p / mu_p(syn) / E0, with Z_p = sum_NS mu phi(gamma) (plus the focal node's
                 own omega, and the median gamma of the tile's own nonsynonymous fixations, for the figure's
                 tips). Spearman rho, within-clade rho, and per-clade pooled omegas; robustness on
                 internal-only, short-only (<= 10 subs, the training cap) and held-out-only tiles.
  clade fixed    Per major clade, the gamma of observed nonsynonymous fixations on short branches (the panel C
                 set): median, the adaptive share beyond the drift barrier (gamma > 1) and a 0.25-wide histogram
                 for the figure's ridgeline; all-branch and held-out summaries as robustness.
  clade calib.   The gamma classes within each clade: observed fixations over the model's expectation, pooled
                 below, inside and above the drift barrier (family-bootstrap CIs), so a clade whose gamma scale
                 were off would show it.

Inputs are all laptop-side: the logp dump (gamma for every node), the tree, the uncapped scoring corpus
(per-branch synonymous and nonsynonymous changes), the MuHead (mu, MPS else CPU) and the additive beta.
``self-test`` checks the codon tables against the vendored enumerator, recovers phi from simulated
substitutions, and checks that the tiles partition the branches.

    dnds_calibration.py run --dump data/bundle/logp.rbcL.npz --auspice data/auspice/rbcL.auspice.json \\
        --corpus data/auspice/rbcL.scoring.jsonl.zst --weights data/weights/rubisco.safetensors \\
        --context-gain source-data/context/context_gain.json --full-bundle source-data/fitness-effects \\
        --out data/context/dnds.json
    dnds_calibration.py self-test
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
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from preference_profiles import AA, AA_IDX, Dump, load_beta  # noqa: E402
from context_gain import AA20, _f, compute_mu, load_mu_head, log_phi, torch_device  # noqa: E402
from candidates import CODON_TABLE, MUT_ORDER, enumerate_nt_candidates  # noqa: E402  (scripts/vendor)
from effect_shifts import N_SITES, Tables, Tree, _NT, spearman  # noqa: E402
from build_context_figure import CLADE_NAMES, CLADES, OTHER_COLOR  # noqa: E402
from palette import CLADE_COLORS  # noqa: E402  (on sys.path via build_context_figure)

EDGES = np.array([-np.inf] + list(range(-15, 26)) + [np.inf])   # unit-wide gamma bins over [-15, 25] + tails
NBIN = EDGES.size - 1
MIN_O = 10                    # a bin's omega is reported only with >= this many observed fixations
SHORT = 10                    # the training cap: branches with <= SHORT substitutions
MODELS = ("full", "additive")
RIDGE_EDGES = np.linspace(-20.0, 60.0, 321)  # 0.25-wide bins for the per-clade fixed-gamma ridgeline (outside: in n only)
# The per-clade calibration's gamma regions, as unions of EDGES bins: below, inside and above the drift barrier
REGIONS = (("below", EDGES[1:] <= -1), ("drift", (EDGES[:-1] >= -1) & (EDGES[1:] <= 1)), ("above", EDGES[:-1] >= 1))


# ---------------------------------------------------------------------------------------------- candidates

def codon_tables():
    """(64, 9) tables over codon index 16a+4b+c (ACGT) of each codon's single-nt moves in
    enumerate_nt_candidates order (codon position, then alt base in ACGT order): role (0 nonsyn, -1 syn,
    -2 nonsense), alt AA index (the reference's for syn / nonsense), MUT_ORDER index; plus each codon's
    reference AA index (-1 for a stop codon)."""
    role = np.empty((64, 9), dtype=np.int64)
    alt = np.empty((64, 9), dtype=np.int64)
    mt = np.empty((64, 9), dtype=np.int64)
    ref = np.empty(64, dtype=np.int64)
    for c in range(64):
        codon = "".join("ACGT"[(c >> s) & 3] for s in (4, 2, 0))
        r = CODON_TABLE[codon]
        ref[c] = AA_IDX.get(r, -1)
        k = 0
        for p in range(3):
            for b in "ACGT":
                if b == codon[p]:
                    continue
                a = CODON_TABLE[codon[:p] + b + codon[p + 1:]]
                role[c, k] = -2 if a == "*" else (-1 if a == r else 0)
                alt[c, k] = AA_IDX[a] if role[c, k] == 0 else ref[c]
                mt[c, k] = MUT_ORDER.index(codon[p] + b)
                k += 1
    return role, alt, mt, ref


T_ROLE, T_ALT, T_MT, T_REF = codon_tables()


def codon_codes(nt):
    """Codon index (16a+4b+c over ACGT) per residue of an ORF; -1 where a codon has a non-ACGT base."""
    b = _NT[np.frombuffer(nt.encode("ascii"), dtype=np.uint8)].reshape(-1, 3)
    return np.where((b >= 0).all(1), 16 * b[:, 0] + 4 * b[:, 1] + b[:, 2], -1)


def slot(sub_nt):
    """(residue, move index 0..8 within its codon, ref base, alt base) of a 'A6T'-style substitution."""
    pos = int(sub_nt[1:-1]) - 1
    ref_b, alt_b = sub_nt[0], sub_nt[-1]
    p = pos % 3
    return pos // 3, 3 * p + [b for b in "ACGT" if b != ref_b].index(alt_b), ref_b, alt_b


def node_pool(nt, logp, ref_letters, cols, w, beta, kappa):
    """One node's (L, 9) candidate grid: role (-3 where the codon is unusable), gamma under the full and the
    additive model (0 for synonymous), and mu = w[mutation type]."""
    code = codon_codes(nt)
    ok = code >= 0
    cc = np.where(ok, code, 0)
    role = np.where(ok[:, None], T_ROLE[cc], -3)
    ref = T_REF[cc]
    dref = np.array([AA_IDX.get(r, -1) for r in ref_letters], dtype=np.int64)
    bad = ok & (dref != ref)
    if bad.any():
        raise ValueError(f"dump reference residues disagree with the ORF's codons at {int(bad.sum())} residues")
    role = np.where((ref >= 0)[:, None], role, -3)
    alt = T_ALT[cc]
    rows = np.arange(len(code))[:, None]
    refc = np.where(ref >= 0, ref, 0)[:, None]
    altc = np.where(alt >= 0, alt, 0)
    ns = role == 0
    g_full = np.where(ns, kappa * (logp[rows, altc] - logp[rows, refc]), 0.0)
    colc = np.asarray(cols)[:, None]
    g_add = np.where(ns, beta[colc, altc] - beta[colc, refc], 0.0)
    mu = np.asarray(w)[T_MT[cc]]
    return role, g_full, g_add, mu


def pool_stats(role, gamma, mu):
    """Per-node sums over the valid pool: M (sum mu, nonsyn), S (sum mu, syn), Z (sum mu*phi, nonsyn), the
    gamma > 0 parts Mpos / Zpos, and per gamma bin H (sum mu), HZ (sum mu*phi), HG (sum mu*gamma)."""
    ns = role == 0
    g, m = gamma[ns], mu[ns]
    ph = np.exp(log_phi(g))
    b = np.clip(np.searchsorted(EDGES, g, side="right") - 1, 0, NBIN - 1)
    pos = g > 0
    return {"M": float(m.sum()), "S": float(mu[role == -1].sum()), "Z": float((m * ph).sum()),
            "Mpos": float(m[pos].sum()), "Zpos": float((m * ph)[pos].sum()),
            "H": np.bincount(b, weights=m, minlength=NBIN), "HZ": np.bincount(b, weights=m * ph, minlength=NBIN),
            "HG": np.bincount(b, weights=m * g, minlength=NBIN)}


def gamma_bin(g):
    return int(np.clip(np.searchsorted(EDGES, g, side="right") - 1, 0, NBIN - 1))


# ---------------------------------------------------------------------------------------------- estimators

def boot_ratio(num, den, B, seed):
    """Cluster-bootstrap percentile 95% CI of sum(num)/sum(den), resampling the rows (clusters) of
    num/den (F, K) with replacement. Returns (lo, hi), each (K,)."""
    num, den = np.atleast_2d(num), np.atleast_2d(den)
    F = num.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(np.float64)        # (B, F) multiplicities
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # bins empty in every draw stay NaN
        R = (W @ num) / (W @ den)
        return np.nanpercentile(R, 2.5, axis=0), np.nanpercentile(R, 97.5, axis=0)


def make_tiles(parent, children, member, syn, K):
    """Cut the tree bottom-up into disjoint contiguous tiles: a node gathers its own branch (if `member`) and
    its children's still-open branches, and closes them as one tile once they hold >= K synonymous changes.
    Indices are pre-order (children after parents). The root's leftover becomes a tile only if it reaches K.
    Returns [(top node, member branch indices)]."""
    n = len(parent)
    acc, out = {}, []
    for i in range(n - 1, -1, -1):
        mem, s = ([i], float(syn[i])) if (member[i] and parent[i] >= 0) else ([], 0.0)
        for c in children[i]:
            got = acc.pop(c, None)
            if got:
                mem.extend(got[0])
                s += got[1]
        if s >= K:
            out.append((i, mem))
        elif mem:
            acc[i] = (mem, s)
    return out


def rho_block(x, y, fam, B, seed):
    """Spearman rho with a family-resampled percentile CI, and the log-scale Pearson r (rows with y > 0)."""
    x, y, fam = np.asarray(x, float), np.asarray(y, float), np.asarray(fam, dtype=object)
    out = {"n": int(x.size), "spearman": _f(spearman(x, y), 4)}
    if x.size >= 10:
        uniq = sorted(set(fam.tolist()))
        by = {g: np.flatnonzero(fam == g) for g in uniq}
        rng = np.random.default_rng(seed)
        rs = []
        for _ in range(B):
            idx = np.concatenate([by[g] for g in rng.choice(uniq, len(uniq))])
            rs.append(spearman(x[idx], y[idx]))
        out["ci95"] = [_f(np.nanpercentile(rs, 2.5), 4), _f(np.nanpercentile(rs, 97.5), 4)]
        pos = y > 0
        out["pearson_log"] = _f(np.corrcoef(np.log(x[pos]), np.log(y[pos]))[0, 1], 4)
    return out


# ---------------------------------------------------------------------------------------------- inputs

def read_scoring_corpus(path):
    """Per branch (child id): parent id, nonsyn / syn counts, terminal, split, n_branch_subs, nonsyn
    substitutions; plus each parent's corpus ORF (checked against the dump)."""
    import zstandard
    br, orf = {}, {}
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            b = br.get(r["child_id"])
            if b is None:
                b = br[r["child_id"]] = {"pid": r["parent_id"], "ns": [], "n_syn": 0, "terminal": bool(r["terminal"]),
                                         "split": r["split"], "nbs": int(r["n_branch_subs"])}
            if r["role"] == "nonsynonymous":
                b["ns"].append(r["sub_nt"])
            elif r["role"] == "synonymous":
                b["n_syn"] += 1
            else:
                sys.exit(f"dnds_calibration: unexpected role {r['role']!r}")
            orf.setdefault(r["parent_id"], r["orf_nt"])
    return br, orf


# ---------------------------------------------------------------------------------------------- run

def run(args):
    t0 = time.time()
    if AA != AA20:
        sys.exit("dnds_calibration: dump AA order differs from context_gain's")
    dump = Dump(args.dump)
    tree = Tree(args.auspice)
    tabs = Tables(dump, tree)
    beta, kappa_b = load_beta(args.context_gain, N_SITES)
    if abs(kappa_b - dump.kappa) > 1e-4:
        sys.exit(f"dnds_calibration: context_gain kappa {kappa_b} != dump kappa {dump.kappa}")
    print(f"dump: nodes={dump.N} kappa={dump.kappa:.6f}; tree: nodes={tree.n}; {time.time() - t0:.0f}s", flush=True)

    br, corpus_orf = read_scoring_corpus(args.corpus)
    print(f"corpus: {len(br)} branches, {sum(len(b['ns']) for b in br.values())} nonsyn / "
          f"{sum(b['n_syn'] for b in br.values())} syn records, {len(corpus_orf)} parents", flush=True)

    # --- parents: dump ORF == corpus ORF, then mu (MuHead) per unique ORF
    parents = sorted({tree.index[b["pid"]] for b in br.values() if b["pid"] in tree.index})
    skipped = collections.Counter()
    have = []
    for d in parents:
        if tabs.di[d] < 0:
            skipped["parent not in dump"] += 1
            continue
        if tabs.orf_nt(d) != corpus_orf[tree.ids[d]]:
            sys.exit(f"dnds_calibration: dump ORF != corpus orf_nt for parent {tree.ids[d]}")
        have.append(d)
    orfs = {}
    for d in have:
        orfs.setdefault(tabs.orf_nt(d), tree.ids[d])
    if args.weights:
        head, kappa_w = load_mu_head(args.weights)
        if abs(kappa_w - dump.kappa) > 1e-4:
            sys.exit(f"dnds_calibration: weights kappa {kappa_w} != dump kappa {dump.kappa}")
        dev = torch_device()
        print(f"mu: MuHead on {dev} over {len(orfs)} unique parent ORFs ...", flush=True)
        t1 = time.time()
        w_by_id = compute_mu(head, {pid: orf for orf, pid in orfs.items()}, bs=16, device=dev)
        w_of = {orf: w_by_id[pid] for orf, pid in orfs.items()}
        print(f"   {time.time() - t1:.0f}s", flush=True)
    else:
        w_of = None
    mu_check = None
    if args.mu_json:
        mj = json.loads(pathlib.Path(args.mu_json).read_text())
        if tuple(mj["_meta"]["mut_order"]) != tuple(MUT_ORDER):
            sys.exit("dnds_calibration: mu.json mutation order differs")
        if w_of is None:
            w_of = {}
            for d in have:
                w = mj["mu"].get(tree.ids[d])
                if w is not None:
                    w_of.setdefault(tabs.orf_nt(d), np.asarray(w, dtype=np.float64))
            print(f"mu: from {args.mu_json} ({len(w_of)} ORFs)", flush=True)
        else:
            rel = [np.max(np.abs(w_of[tabs.orf_nt(d)] / np.asarray(mj["mu"][tree.ids[d]]) - 1))
                   for d in have if tree.ids[d] in mj["mu"]]
            mu_check = {"n": len(rel), "max_rel": _f(max(rel), 6), "median_rel": _f(np.median(rel), 6)}
            print(f"mu check vs {args.mu_json}: {mu_check}", flush=True)

    # --- per-parent pool sums (both models), resolving each child branch's observed nonsyn candidates in the
    # same pass (the (L, 9) grids are too big to keep for every parent)
    kids_of = collections.defaultdict(list)
    bad = collections.Counter()
    for cid, b in br.items():
        c = tree.index.get(cid)
        d = tree.index.get(b["pid"])
        if c is None or d is None or tree.parent[c] != d:
            bad["branch not on the tree"] += 1
            continue
        kids_of[d].append((c, b))
    n = tree.n
    usable = np.zeros(n, dtype=bool)
    prow = np.full(n, -1, dtype=np.int64)
    n_ns = np.zeros(n)
    n_syn = np.zeros(n)
    terminal = np.zeros(n, dtype=bool)
    test = np.zeros(n, dtype=bool)
    short = np.zeros(n, dtype=bool)
    obs = {m: [] for m in MODELS}            # (branch, gamma) per observed nonsyn fixation
    t1 = time.time()
    row_of, stats = {}, {m: [] for m in MODELS}
    for d in have:
        orf = tabs.orf_nt(d)
        w = w_of.get(orf)
        if w is None:
            skipped["parent without mu"] += 1
            continue
        nd = tabs.di[d]
        role, g_full, g_add, mu = node_pool(orf, dump.logp(nd), dump.ref(nd), dump.col(nd), w, beta, dump.kappa)
        row_of[d] = len(row_of)
        stats["full"].append(pool_stats(role, g_full, mu))
        stats["additive"].append(pool_stats(role, g_add, mu))
        for c, b in kids_of.get(d, []):
            for s in b["ns"]:
                k, j, ref_b, _alt = slot(s)
                if orf[int(s[1:-1]) - 1] != ref_b or role[k, j] != 0:
                    sys.exit(f"dnds_calibration: record {s} on branch {tree.ids[c]} does not match its parent's candidate")
                obs["full"].append((c, float(g_full[k, j])))
                obs["additive"].append((c, float(g_add[k, j])))
            usable[c], prow[c] = True, row_of[d]
            n_ns[c], n_syn[c] = len(b["ns"]), b["n_syn"]
            terminal[c], test[c], short[c] = b["terminal"], b["split"] == "test", b["nbs"] <= SHORT
    P = {m: {k: np.array([s[k] for s in stats[m]]) for k in stats[m][0]} for m in MODELS}
    del stats
    print(f"pools: {len(row_of)} parents ({dict(skipped)}); {time.time() - t1:.0f}s", flush=True)
    obs = {m: (np.array([o[0] for o in v], dtype=np.int64), np.array([o[1] for o in v], dtype=np.float64))
           for m, v in obs.items()}
    U = np.flatnonzero(usable)
    print(f"branches: {U.size} usable ({dict(bad)}; {len(br) - U.size - sum(bad.values())} under a skipped parent), "
          f"{int(n_ns.sum())} nonsyn / {int(n_syn.sum())} syn", flush=True)

    # --- anchors: short-branch (= the capped corpus) nonsyn gamma medians reproduce the committed DFEs
    bundle = pathlib.Path(args.full_bundle)
    anchors = {}
    for m, fname in (("full", "dfe.json"), ("additive", "dfe.additive.json")):
        ref_med = float(np.median(json.loads((bundle / fname).read_text())["foreground"]))
        ob, og = obs[m]
        got = float(np.median(og[short[ob]]))
        anchors[m] = {"fixed_median": _f(got, 4), "committed": _f(ref_med, 4), "n": int(short[ob].sum())}
        print(f"anchor {m}: short-branch fixed median gamma {got:.4f} vs committed {fname} {ref_med:.4f} "
              f"(n={int(short[ob].sum())})", flush=True)
        if abs(got - ref_med) > args.anchor_tol:
            sys.exit(f"dnds_calibration: {m} anchor off by {got - ref_med:+.4f}")

    # --- per-branch clock-weighted sums: E0 (neutral nonsyn), EZ (model nonsyn), per bin and in total
    clock = np.zeros(n)
    clock[U] = n_syn[U] / P["full"]["S"][prow[U]]                                 # n_syn / mu(syn)
    fam = np.array([tree.group(i) if usable[i] else "" for i in range(n)], dtype=object)
    clade = np.array([c if c in CLADES else "other" for c in tree.clade], dtype=object)
    E0 = clock * np.where(usable, P["full"]["M"][prow], 0.0)                       # same M in both models
    EZ = {m: clock * np.where(usable, P[m]["Z"][prow], 0.0) for m in MODELS}

    out = {"global": {}, "gamma_bins": {"edges": [None if not np.isfinite(e) else float(e) for e in EDGES]},
           "subsets": {}, "stats": {}}
    for m in MODELS:
        Epos = float((clock[U] * P[m]["Mpos"][prow[U]]).sum())
        Zpos = float((clock[U] * P[m]["Zpos"][prow[U]]).sum())
        ob, og = obs[m]
        out["global"][m] = {
            "omega_emp": _f(n_ns[U].sum() / E0[U].sum(), 5), "omega_model": _f(EZ[m][U].sum() / E0[U].sum(), 5),
            "avail_pos_frac": _f(Epos / E0[U].sum(), 5),          # mu- and clock-weighted available share with gamma > 0
            "flux_pos_share": _f(Zpos / EZ[m][U].sum(), 5),       # the model's nonsyn flux carried by gamma > 0
            "fixed_pos_frac": _f((og > 0).mean(), 5),             # observed fixations with gamma > 0
        }
    out["global"]["n_nonsyn"], out["global"]["n_syn"] = int(n_ns[U].sum()), int(n_syn[U].sum())
    for name, mask in (("internal", ~terminal), ("terminal", terminal), ("short", short), ("long", ~short),
                       ("train", ~test), ("test", test)):
        sel = U[mask[U]]
        out["subsets"][name] = {"n_branches": int(sel.size), "N": int(n_ns[sel].sum()), "S": int(n_syn[sel].sum()),
                                "omega_emp": _f(n_ns[sel].sum() / E0[sel].sum(), 5),
                                **{f"omega_{m}": _f(EZ[m][sel].sum() / E0[sel].sum(), 5) for m in MODELS}}
    for k, v in out["global"].items():
        print(f"global {k}: {v}", flush=True)
    for k, v in out["subsets"].items():
        print(f"   {k:<9} {v}", flush=True)

    # --- gamma classes: O / E0 per bin vs phi-bar, all and held-out branches, family-bootstrap CIs
    fams = sorted(set(fam[U].tolist()))
    fcode = {g: i for i, g in enumerate(fams)}
    bfam = np.array([fcode.get(g, -1) for g in fam], dtype=np.int64)
    for m in MODELS:
        ob, og = obs[m]
        obin = np.clip(np.searchsorted(EDGES, og, side="right") - 1, 0, NBIN - 1)
        res = {}
        for name, mask in (("all", np.ones(n, dtype=bool)), ("test", test)):
            sel = U[mask[U]]
            keep = mask[ob]
            O_f = np.zeros((len(fams), NBIN))
            np.add.at(O_f, (bfam[ob[keep]], obin[keep]), 1.0)
            cw = clock[sel][:, None]
            E_f = np.zeros((len(fams), NBIN))
            np.add.at(E_f, bfam[sel], cw * P[m]["H"][prow[sel]])
            EZb = (cw * P[m]["HZ"][prow[sel]]).sum(0)
            EGb = (cw * P[m]["HG"][prow[sel]]).sum(0)
            O, E = O_f.sum(0), E_f.sum(0)
            lo, hi = boot_ratio(O_f, E_f, args.boot, args.seed)
            ok = (O >= MIN_O) & (E > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                res[name] = {"O": [int(x) for x in O], "E0": [_f(x, 3) for x in E],
                             "omega": [_f(o / e, 5) if k_ else None for o, e, k_ in zip(O, E, ok)],
                             "lo": [_f(x, 5) if k_ else None for x, k_ in zip(lo, ok)],
                             "hi": [_f(x, 5) if k_ else None for x, k_ in zip(hi, ok)],
                             "gbar": [_f(g / e, 4) if e > 0 else None for g, e in zip(EGb, E)],
                             "phibar": [_f(z / e, 5) if e > 0 else None for z, e in zip(EZb, E)]}
        out["gamma_bins"][m] = res
        print(f"gamma classes ({m}):  bin  O  E0  omega [lo, hi]  phi-bar  | held-out O omega", flush=True)
        a, t = res["all"], res["test"]
        for i in range(NBIN):
            if a["omega"][i] is None:
                continue
            print(f"   [{EDGES[i]:>5.0f},{EDGES[i + 1]:>4.0f}) {a['O'][i]:>6} {a['E0'][i]:>11.1f} {a['omega'][i]:>9.4f} "
                  f"[{a['lo'][i]:.4f}, {a['hi'][i]:.4f}] {a['phibar'][i]:>8.4f} | {t['O'][i]:>5} "
                  f"{t['omega'][i] if t['omega'][i] is not None else float('nan'):>8.4f}", flush=True)

    # --- tree tiles
    def tile_rows(member, K):
        rows = []
        for top, mem in make_tiles(tree.parent, tree.children, member, n_syn, K):
            mem = np.asarray(mem, dtype=np.int64)
            S = n_syn[mem].sum()
            wcl = collections.Counter()
            wfa = collections.Counter()
            for i, s in zip(mem, n_syn[mem]):
                wcl[clade[i]] += s
                wfa[fam[i]] += s
            focal = top if top in row_of else int(tree.parent[top])
            inside = np.zeros(n, dtype=bool)
            inside[mem] = True
            gmed = {}                           # median gamma over the tile's N nonsyn fixations (all its branches)
            for m in MODELS:
                ob, og = obs[m]
                g = og[inside[ob]]
                gmed[m] = float(np.median(g)) if g.size else math.nan
            rows.append({"root": tree.ids[top], "clade": wcl.most_common(1)[0][0], "family": wfa.most_common(1)[0][0],
                         "n_branches": int(mem.size), "N": int(n_ns[mem].sum()), "S": int(S),
                         "E0": float(E0[mem].sum()), "EZ_full": float(EZ["full"][mem].sum()),
                         "EZ_add": float(EZ["additive"][mem].sum()),
                         "focal_full": float(P["full"]["Z"][row_of[focal]] / P["full"]["M"][row_of[focal]])
                         if focal in row_of else math.nan,
                         "focal_add": float(P["additive"]["Z"][row_of[focal]] / P["additive"]["M"][row_of[focal]])
                         if focal in row_of else math.nan,
                         "test_frac": float(n_syn[mem][test[mem]].sum() / S) if S > 0 else 0.0,
                         "gmed_full": gmed["full"], "gmed_add": gmed["additive"]})
        return rows

    def tile_stats(rows, label, seed):
        emp = np.array([r["N"] / r["E0"] for r in rows])
        famr = np.array([r["family"] for r in rows], dtype=object)
        cl = np.array([r["clade"] for r in rows], dtype=object)
        st = {}
        for m, key, fkey in (("full", "EZ_full", "focal_full"), ("additive", "EZ_add", "focal_add")):
            mod = np.array([r[key] / r["E0"] for r in rows])
            foc = np.array([r[fkey] for r in rows])
            ok = np.isfinite(foc)
            st[m] = {**rho_block(mod, emp, famr, args.boot, seed),
                     "focal_spearman": _f(spearman(foc[ok], emp[ok]), 4),
                     "within_clade": {c: {"n": int((cl == c).sum()), "spearman": _f(spearman(mod[cl == c], emp[cl == c]), 4)}
                                      for c in CLADES + ["other"] if (cl == c).sum() >= 10}}
        print(f"tiles [{label}]: n={len(rows)} median S={np.median([r['S'] for r in rows]) if rows else 0:.0f}  "
              + "  ".join(f"{m}: rho={st[m]['spearman']} {st[m].get('ci95')} focal={st[m]['focal_spearman']}"
                          for m in MODELS), flush=True)
        return st

    K = args.tile_syn
    rows = tile_rows(usable, K)
    stats_t = tile_stats(rows, f"all, K={K}", args.seed)
    for m in MODELS:
        print(f"   within-clade ({m}): " + ", ".join(f"{c} {v['spearman']} (n={v['n']})"
                                                  for c, v in stats_t[m]["within_clade"].items()), flush=True)
    robust = {}
    for name, member, k_ in (("internal", usable & ~terminal, K), ("short", usable & short, K),
                             ("test", usable & test, args.test_tile_syn)):
        robust[name] = {"K": k_, **tile_stats(tile_rows(member, k_), f"{name}, K={k_}", args.seed)}
    cols = ["root", "clade", "family", "n_branches", "N", "S", "E0", "EZ_full", "EZ_add", "focal_full", "focal_add",
            "test_frac", "gmed_full", "gmed_add"]
    out["tiles"] = {"K": K, "columns": cols,
                    "rows": [[r[c] if isinstance(r[c], (str, int)) else _f(r[c], 5) for c in cols] for r in rows]}
    out["stats"] = {"tiles": stats_t, "robustness": robust}

    # --- per-clade pooled omegas (branch level, family-bootstrap CIs on the empirical one)
    crow = []
    for c in CLADES + ["other"]:
        sel = U[clade[U] == c]
        if not sel.size:
            continue
        fs = sorted(set(fam[sel].tolist()))
        fi = {g: i for i, g in enumerate(fs)}
        num, den = np.zeros(len(fs)), np.zeros(len(fs))
        np.add.at(num, [fi[g] for g in fam[sel]], n_ns[sel])
        np.add.at(den, [fi[g] for g in fam[sel]], E0[sel])
        lo, hi = boot_ratio(num[:, None], den[:, None], args.boot, args.seed)
        crow.append({"key": c, "label": CLADE_NAMES.get(c, c), "color": CLADE_COLORS.get(c, OTHER_COLOR),
                     "n_branches": int(sel.size), "n_families": len(fs), "N": int(n_ns[sel].sum()),
                     "S": int(n_syn[sel].sum()), "emp": _f(n_ns[sel].sum() / E0[sel].sum(), 5),
                     "lo": _f(lo[0], 5), "hi": _f(hi[0], 5),
                     **{m: _f(EZ[m][sel].sum() / E0[sel].sum(), 5) for m in MODELS}})
        ss = sel[short[sel]]                                  # short branches only: no branch-length confound
        crow[-1]["short"] = {"n_branches": int(ss.size), "emp": _f(n_ns[ss].sum() / E0[ss].sum(), 5),
                             **{m: _f(EZ[m][ss].sum() / E0[ss].sum(), 5) for m in MODELS}} if ss.size else None
        print(f"clade {c:<19} branches={sel.size:>6} emp={crow[-1]['emp']} [{crow[-1]['lo']}, {crow[-1]['hi']}] "
              f"full={crow[-1]['full']} additive={crow[-1]['additive']} | short: {crow[-1]['short']}", flush=True)
    out["clades"] = crow

    # --- per-clade fixed gamma: short-branch nonsyn fixations (the panel C set), their median, the shares beyond
    # the drift barrier (adaptive gamma > 1, deleterious gamma < -1) and a fine histogram for the figure's ridgeline;
    # all-branch and held-out summaries as robustness
    def fixed_summary(g):
        return {"n": int(g.size), "median": _f(np.median(g), 4) if g.size else None,
                "adaptive": _f((g > 1).mean(), 4) if g.size else None,
                "deleterious": _f((g < -1).mean(), 4) if g.size else None}

    cfix = []
    for c in CLADES:
        row = {"key": c}
        for m in MODELS:
            ob, og = obs[m]
            inc = clade[ob] == c
            gs = og[inc & short[ob]]
            row[m] = {**fixed_summary(gs), "counts": np.histogram(gs, RIDGE_EDGES)[0].tolist(),
                      "all": fixed_summary(og[inc]), "test": fixed_summary(og[inc & short[ob] & test[ob]])}
        cfix.append(row)
        f, a = row["full"], row["additive"]
        print(f"fixed {c:<19} n={f['n']:>6} median={f['median']:>7} adaptive={f['adaptive']} | "
              f"all: {f['all']['median']} {f['all']['adaptive']} | test n={f['test']['n']} {f['test']['median']} "
              f"{f['test']['adaptive']} | additive: {a['median']} {a['adaptive']}", flush=True)
    out["clade_fixed"] = {"lo": float(RIDGE_EDGES[0]), "width": float(RIDGE_EDGES[1] - RIDGE_EDGES[0]),
                          "nbin": int(RIDGE_EDGES.size - 1), "short": SHORT, "clades": cfix}

    # --- per-clade calibration (the gamma classes within each clade): observed fixations over the model's
    # expectation, pooled below, inside and above the drift barrier, all branches, family-bootstrap CIs. A clade
    # whose gamma scale were off would miss in one region (e.g. too few fixations above the barrier).
    ccal = []
    for c in CLADES:
        sel = U[clade[U] == c]
        row = {"key": c}
        for m in MODELS:
            ob, og = obs[m]
            obin = np.clip(np.searchsorted(EDGES, og, side="right") - 1, 0, NBIN - 1)
            keep = clade[ob] == c
            O_f = np.zeros((len(fams), NBIN))
            np.add.at(O_f, (bfam[ob[keep]], obin[keep]), 1.0)
            cw = clock[sel][:, None]
            E_f = np.zeros((len(fams), NBIN))
            np.add.at(E_f, bfam[sel], cw * P[m]["H"][prow[sel]])
            Z_f = np.zeros((len(fams), NBIN))
            np.add.at(Z_f, bfam[sel], cw * P[m]["HZ"][prow[sel]])
            here = (O_f.sum(1) > 0) | (Z_f.sum(1) > 0)              # resample only this clade's families
            O_f, E_f, Z_f = O_f[here], E_f[here], Z_f[here]
            Orr = np.stack([O_f[:, r].sum(1) for _, r in REGIONS], 1)
            Zrr = np.stack([Z_f[:, r].sum(1) for _, r in REGIONS], 1)
            lo, hi = boot_ratio(Orr, Zrr, args.boot, args.seed)
            row[m] = {name: {"O": int(Orr[:, k].sum()), "expected": _f(Zrr[:, k].sum(), 2),
                             "ratio": _f(Orr[:, k].sum() / Zrr[:, k].sum(), 4), "lo": _f(lo[k], 4), "hi": _f(hi[k], 4)}
                      for k, (name, _) in enumerate(REGIONS)}
            O, E, Z = O_f.sum(0), E_f.sum(0), Z_f.sum(0)
            ok = (O >= MIN_O) & (E > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                row[m]["bins"] = {"O": [int(x) for x in O], "E0": [_f(x, 3) for x in E],
                                  "omega": [_f(o / e, 5) if k_ else None for o, e, k_ in zip(O, E, ok)],
                                  "phibar": [_f(z / e, 5) if e > 0 else None for z, e in zip(Z, E)]}
        ccal.append(row)
        print(f"calibration {c:<19} " + "  ".join(
            f"{name} {row['full'][name]['ratio']} [{row['full'][name]['lo']}, {row['full'][name]['hi']}] "
            f"(O={row['full'][name]['O']})" for name, _ in REGIONS), flush=True)
    out["clade_calibration"] = {"regions": {"below": "gamma < -1", "drift": "-1 <= gamma < 1", "above": "gamma >= 1"},
                                "clades": ccal}

    out["_meta"] = {"kappa": dump.kappa, "tile_syn": K, "test_tile_syn": args.test_tile_syn, "min_o": MIN_O,
                    "short": SHORT, "boot": args.boot, "seed": args.seed, "n_parents": len(row_of),
                    "n_branches": int(U.size), "skipped": dict(skipped), "anchors": anchors, "mu_check": mu_check,
                    "mu_source": "MuHead" if args.weights else args.mu_json,
                    "inputs": {"dump": args.dump, "auspice": args.auspice, "corpus": args.corpus,
                               "weights": args.weights, "context_gain": args.context_gain},
                    "clade_order": CLADES + ["other"]}
    out = {"_meta": out.pop("_meta"), **out}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}; {time.time() - t0:.0f}s total", flush=True)


# ---------------------------------------------------------------------------------------------- self-test

def self_test(_args):
    rng = np.random.default_rng(1)
    # 1. the codon tables reproduce the vendored enumerator (order, role, alt, mutation type)
    for _ in range(20):
        codons = [c for c in CODON_TABLE if CODON_TABLE[c] != "*"]
        orf = "".join(rng.choice(codons, 60))
        cand_pos, cand_alt, mu_type, role, keymap = enumerate_nt_candidates(orf)
        code = codon_codes(orf)
        tr, ta, tm = T_ROLE[code].ravel(), T_ALT[code].ravel(), T_MT[code].ravel()
        er = np.array([{0: 0, -1: -1, -2: -2}[r] for r in role])
        assert np.array_equal(tr, er), "role table mismatch"
        assert np.array_equal(tm, np.asarray(mu_type)), "mutation-type table mismatch"
        ns = er == 0
        assert np.array_equal(ta[ns], [AA_IDX[a] for a in np.asarray(cand_alt)[ns]]), "alt table mismatch"
        for (pos, b), ci in keymap.items():
            k, j, _r, _a = slot(f"{orf[pos]}{pos + 1}{b}")
            assert 9 * k + j == ci, "slot() disagrees with the enumerator's keymap"
    print("codon tables match enumerate_nt_candidates")

    # 2. simulated substitutions recover phi per gamma bin and the model omega per parent group
    n_par, L = 300, 120
    codons = [c for c in CODON_TABLE if CODON_TABLE[c] != "*"]
    O = np.zeros(NBIN)
    E = np.zeros(NBIN)
    EZb = np.zeros(NBIN)
    emp, mod = [], []
    for p in range(n_par):
        orf = "".join(rng.choice(codons, L))
        code = codon_codes(orf)
        role = T_ROLE[code]
        shift = rng.normal(0, 1.5)                                         # parents differ in their DFE
        gam = np.where(role == 0, rng.normal(-4 + shift, 4, role.shape), 0.0)
        w = rng.lognormal(0, 0.5, 12)
        mu = w[T_MT[code]]
        st = pool_stats(role, gam, mu)
        t = 400.0 / st["S"]                                                 # ~400 syn changes per parent
        ns_cnt = rng.poisson(t * mu * np.exp(log_phi(gam)) * (role == 0))
        n_syn_ = rng.poisson(t * st["S"])
        b = np.clip(np.searchsorted(EDGES, gam, side="right") - 1, 0, NBIN - 1)
        O += np.bincount(b[role == 0], weights=ns_cnt[role == 0], minlength=NBIN)
        c = n_syn_ / st["S"]
        E += c * st["H"]
        EZb += c * st["HZ"]
        emp.append(ns_cnt.sum() / (c * st["M"]))
        mod.append(st["Z"] / st["M"])
    ok = O >= 200
    rel = np.abs(O[ok] / E[ok] / (EZb[ok] / E[ok]) - 1)
    assert rel.max() < 0.25, f"per-bin omega off phi-bar by {rel.max():.3f}"
    r = spearman(np.array(mod), np.array(emp))
    assert r > 0.9, f"omega recovery rho {r:.3f}"
    print(f"phi recovered per bin (max rel err {rel.max():.3f} over {int(ok.sum())} bins); omega rho {r:.3f}")

    # 3. tiles: disjoint, cover every member branch except the root's under-K leftover, each >= K
    n = 2000
    parent = np.array([-1] + [int(rng.integers(0, i)) for i in range(1, n)])
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    member = rng.random(n) < 0.8
    syn = rng.poisson(3, n).astype(float)
    K = 40
    tiles = make_tiles(parent, children, member, syn, K)
    seen = np.concatenate([np.asarray(m) for _, m in tiles])
    assert seen.size == np.unique(seen).size, "tiles overlap"
    assert all(syn[m].sum() >= K for _, m in tiles), "a tile below K"
    want = set(np.flatnonzero(member & (parent >= 0)).tolist())
    left = want - set(seen.tolist())
    assert syn[list(left)].sum() < K, "uncovered branches beyond the root leftover"
    for top, mem in tiles:                                                  # contiguous: every member under top
        for i in mem:
            x = i
            while x != top:
                x = parent[x]
                assert x >= 0, "tile member not below its top"
    print(f"tiles: {len(tiles)} disjoint tiles, leftover {len(left)} branches (< K syn)")
    print("self-test ok")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="gamma-class and tree-tile dN/dS calibration -> dnds.json")
    r.add_argument("--dump", required=True, help="logp.npz from scripts/dump_logp.py")
    r.add_argument("--auspice", required=True, help="rbcL.auspice.json")
    r.add_argument("--corpus", required=True, help="rbcL.scoring.jsonl.zst (the uncapped scoring corpus)")
    r.add_argument("--weights", default=None, help="model.safetensors (the MuHead for mu)")
    r.add_argument("--mu-json", default=None, help="optional mu.json (scripts/dump_mu.py): checked against the "
                   "MuHead when --weights is given, else used as the mu source")
    r.add_argument("--context-gain", required=True, help="context_gain.json (the additive beta)")
    r.add_argument("--full-bundle", required=True, help="dir with dfe.json + dfe.additive.json (the anchors)")
    r.add_argument("--out", required=True)
    r.add_argument("--tile-syn", type=float, default=200, help="synonymous changes per tree tile")
    r.add_argument("--test-tile-syn", type=float, default=50, help="tile size for the held-out-only robustness")
    r.add_argument("--anchor-tol", type=float, default=0.02, help="allowed fixed-median gamma drift vs the bundle")
    r.add_argument("--boot", type=int, default=500)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)
    t = sub.add_parser("self-test")
    t.set_defaults(func=self_test)
    args = ap.parse_args(argv)
    if args.cmd == "run" and not (args.weights or args.mu_json):
        ap.error("run needs --weights (MuHead) or --mu-json")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
