#!/usr/bin/env python3
"""Mutational-preference-profile embedding across the rbcL tree (spec analysis 2, laptop/CPU).

Consumes the GPU dump ``logp.npz`` (``scripts/dump_logp.py``: per-node, per-site 20-AA log-probabilities of
the frozen model) and produces, per node:

  * a PCA/UMAP embedding of the node's **mutational-preference profile** — for every confidently-aligned
    site the scaled, within-site-centered 20-AA effect  gamma~_{i,v} = kappa*(logp_i(v) - mean_a logp_i(a))
    (the reference residue drops out of the centered profile, per spec). Features are flattened over the
    confident sites x 20 AA, mean-centered across nodes (NO variance scaling, so near-invariant sites are
    not amplified). PCA is fit on a lineage-balanced subsample (loadings + explained variance retained),
    then every node is projected; UMAP runs on the retained PCs.
  * the **nucleotide-accessible positive-selection** summary — over the single-nt nonsynonymous neighbors of
    the node's codons, the count with gamma>0 and gamma>1 (|gamma|<1 is the drift band), both for the full
    contextual model (from the dump) and for the context-free additive baseline beta (from
    ``context_gain.json``) — the "variable set" (context) vs "fixed set" (additive) contrast.

Emits the committed seam ``source-data/context/preference_embedding.json`` (per-node coords + counts +
reproducibility _meta). The Auspice annotation (``scripts/annotate_auspice_embedding.py``) pushes PC1/PC2/
UMAP + the positive count onto the fitness tree. ``self-test`` plants a low-rank profile and checks recovery.

    preference_profiles.py run --dump data/bundle/logp.rbcL.npz --context-gain source-data/context/context_gain.json \
        --auspice data/auspice/rbcL.auspice.json --out source-data/context/preference_embedding.json
    preference_profiles.py self-test
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "vendor"))


# ---------------------------------------------------------------------------- dump access

class Dump:
    """Thin accessor over logp.npz. Per node n (0..N-1): residues span the node's own slice; residue k has
    log-prob row ``logp(n)[k]`` (20, over AA), alignment column ``col(n)[k]`` (0..n_sites-1), reference AA
    ``ref(n)[k]``, and codon ``nt(n)[3k:3k+3]``. logp/ref are stored per UNIQUE sequence (the trunk only
    sees the AA string); col/nt are per node (same string can sit at different columns under different gaps)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.aa_logp = z["aa_logp"].astype(np.float32)        # (sum_u Lr, 20)
        self.aa_off = z["aa_off"].astype(np.int64)            # (U+1,)
        self.aa_ref = z["aa_ref"].astype("U1")                # (sum_u Lr,)
        self.node_id = z["node_id"].astype("U20")             # (N,)
        self.node_aa = z["node_aa"].astype(np.int64)          # (N,)
        self.node_col = z["node_col"].astype(np.int64)        # (sum_N Lr,)
        self.node_off = z["node_off"].astype(np.int64)        # (N+1,)
        self.node_nt = z["node_nt"].tobytes().decode("ascii") if z["node_nt"].size else ""
        self.meta = json.loads(str(z["meta"]))
        self.kappa = float(self.meta["kappa"])
        self.n_sites = int(self.meta["n_sites"])
        self.N = len(self.node_id)
        if self.meta.get("aa_order") != AA:
            sys.exit(f"preference_profiles: dump aa_order {self.meta.get('aa_order')} != {AA}")

    def logp(self, n):
        a = self.node_aa[n]
        return self.aa_logp[self.aa_off[a]:self.aa_off[a + 1]]        # (Lr, 20)

    def ref(self, n):
        a = self.node_aa[n]
        return self.aa_ref[self.aa_off[a]:self.aa_off[a + 1]]         # (Lr,)

    def col(self, n):
        return self.node_col[self.node_off[n]:self.node_off[n + 1]]   # (Lr,)

    def nt(self, n):
        return self.node_nt[3 * self.node_off[n]:3 * self.node_off[n + 1]]


# ---------------------------------------------------------------------------- features

def centered_gamma(logp, kappa):
    """gamma~_{k,v} = kappa*(logp_{k,v} - mean_v logp_{k,v}). (Lr,20). Reference residue cancels on centering."""
    return kappa * (logp - logp.mean(axis=1, keepdims=True))


def confident_columns(dump, frac):
    """Columns present (non-gap) in >= frac of nodes. Tallied over all nodes' alignment columns."""
    present = np.zeros(dump.n_sites, dtype=np.int64)
    for n in range(dump.N):
        present[np.unique(dump.col(n))] += 1
    keep = np.where(present >= frac * dump.N)[0]
    return keep, present


def feature_row(dump, n, col2block, nblocks):
    """Flattened (nblocks*20,) centered-gamma feature for node n, with NaN where a confident column is a gap
    at this node. Returns (vec, complete) where complete = no confident column missing."""
    vec = np.full(nblocks * 20, np.nan, dtype=np.float32)
    g = centered_gamma(dump.logp(n), dump.kappa)              # (Lr,20)
    cols = dump.col(n)
    blk = col2block[cols]                                     # -1 where not confident
    sel = blk >= 0
    b = blk[sel]
    rows = g[sel]
    for j, bb in enumerate(b):                                # a handful hundred confident residues
        vec[bb * 20:bb * 20 + 20] = rows[j]
    complete = np.isfinite(vec).all()
    return vec, complete


def build_matrix(dump, node_idx, col2block, nblocks):
    """Dense feature matrix for the given node indices, plus a completeness mask."""
    X = np.empty((len(node_idx), nblocks * 20), dtype=np.float32)
    ok = np.ones(len(node_idx), dtype=bool)
    for r, n in enumerate(node_idx):
        v, c = feature_row(dump, n, col2block, nblocks)
        X[r] = v
        ok[r] = c
    return X, ok


# ---------------------------------------------------------------------------- positive-selection counts

def load_beta(context_gain_path, n_sites):
    """beta table (n_sites, 20) from context_gain.json; already within-site centered and kappa-absorbed, so
    additive gamma_add(col:r->v) = beta[col,v] - beta[col,r]. Sites absent from the JSON are all-zero."""
    d = json.loads(pathlib.Path(context_gain_path).read_text())
    beta = np.zeros((n_sites, 20), dtype=np.float64)
    for k, row in d.get("beta", {}).items():
        beta[int(k)] = row
    return beta, float(d["_meta"]["kappa"])


def positive_counts(dump, beta):
    """Per node: counts of nucleotide-accessible nonsynonymous swaps that are positively selected (gamma>0)
    and strongly so (gamma>1), for the full contextual model and the additive baseline, plus the number of
    distinct sites with any positive accessible swap (full model)."""
    from candidates import enumerate_nt_candidates  # vendored
    out = {k: np.zeros(dump.N, dtype=np.int32) for k in
           ("full_pos", "full_pos_strong", "full_pos_site", "add_pos", "add_pos_strong")}
    for n in range(dump.N):
        orf_nt = dump.nt(n)
        cand_pos, cand_alt, _mu, role, _km = enumerate_nt_candidates(orf_nt)
        logp = dump.logp(n)
        ref = dump.ref(n)
        cols = dump.col(n)
        pos_sites = set()
        for c in range(len(cand_pos)):
            if role[c] != 0:                                   # nonsyn only
                continue
            k = cand_pos[c]
            v = cand_alt[c]
            r = ref[k]
            if r not in AA_IDX or v not in AA_IDX:
                continue
            g_full = dump.kappa * (logp[k, AA_IDX[v]] - logp[k, AA_IDX[r]])
            col = cols[k]
            g_add = beta[col, AA_IDX[v]] - beta[col, AA_IDX[r]]
            if g_full > 0:
                out["full_pos"][n] += 1
                pos_sites.add(int(col))
            if g_full > 1:
                out["full_pos_strong"][n] += 1
            if g_add > 0:
                out["add_pos"][n] += 1
            if g_add > 1:
                out["add_pos_strong"][n] += 1
        out["full_pos_site"][n] = len(pos_sites)
    return out


# ---------------------------------------------------------------------------- lineage-balanced sample

def node_meta(auspice_path):
    """node_id -> {clade, pathway} from the Auspice tree (for lineage-balanced PCA sampling)."""
    with open(auspice_path) as fh:
        tree = json.load(fh)
    meta = {}
    stack = [tree["tree"]]
    while stack:
        node = stack.pop()
        a = node.get("node_attrs", {})
        nid = (a.get("node_id") or {}).get("value")
        if nid is not None:
            meta[nid] = ((a.get("clade") or {}).get("value"), (a.get("pathway") or {}).get("value"))
        stack.extend(node.get("children") or [])
    return meta


def balanced_sample(dump, meta, per_group, seed):
    """Indices of a lineage-balanced subsample: up to ``per_group`` nodes per clade (rng-shuffled)."""
    rng = np.random.default_rng(seed)
    by_clade = {}
    for n in range(dump.N):
        clade = meta.get(dump.node_id[n], (None, None))[0] or "NA"
        by_clade.setdefault(clade, []).append(n)
    picked = []
    for clade, idxs in by_clade.items():
        idxs = np.asarray(idxs)
        if len(idxs) > per_group:
            idxs = rng.choice(idxs, per_group, replace=False)
        picked.extend(idxs.tolist())
    return np.array(sorted(picked))


# ---------------------------------------------------------------------------- run

def run(args):
    dump = Dump(args.dump)
    print(f"dump: nodes={dump.N} unique={dump.meta['n_unique']} sites={dump.n_sites} kappa={dump.kappa:.6f}",
          flush=True)

    keep_cols, present = confident_columns(dump, args.conf_frac)
    nblocks = len(keep_cols)
    col2block = np.full(dump.n_sites, -1, dtype=np.int64)
    col2block[keep_cols] = np.arange(nblocks)
    print(f"confident columns (>={args.conf_frac:.0%} non-gap): {nblocks} of {dump.n_sites}", flush=True)

    meta = node_meta(args.auspice)
    beta, beta_kappa = load_beta(args.context_gain, dump.n_sites)

    # --- positive-selection counts (all nodes) ---
    print("counting accessible positively-selected swaps ...", flush=True)
    counts = positive_counts(dump, beta)

    # --- PCA: fit on a lineage-balanced, complete subsample; project all complete nodes ---
    from sklearn.decomposition import PCA
    sample = balanced_sample(dump, meta, args.per_clade, args.seed)
    Xs, oks = build_matrix(dump, sample, col2block, nblocks)
    sample = sample[oks]
    Xs = Xs[oks]
    print(f"PCA fit sample: {len(sample)} complete nodes x {nblocks * 20} features", flush=True)
    k = min(args.n_pcs, Xs.shape[0] - 1, Xs.shape[1])
    pca = PCA(n_components=k, svd_solver="randomized", random_state=args.seed)
    pca.fit(Xs)
    evr = pca.explained_variance_ratio_
    print(f"PCA k={k}  PC1-5 explained variance ratio: "
          f"{', '.join(f'{x:.3f}' for x in evr[:5])}  (cum top-{k} {evr.sum():.3f})", flush=True)

    # project every complete node, in chunks (avoid a dense all-node feature matrix)
    pcs = np.full((dump.N, k), np.nan, dtype=np.float32)
    covered = np.zeros(dump.N, dtype=bool)
    CH = 4000
    for s in range(0, dump.N, CH):
        idx = np.arange(s, min(s + CH, dump.N))
        Xc, okc = build_matrix(dump, idx, col2block, nblocks)
        if okc.any():
            pcs[idx[okc]] = pca.transform(Xc[okc]).astype(np.float32)
            covered[idx[okc]] = True
    print(f"embedding coverage: {covered.sum()}/{dump.N} nodes ({covered.mean():.1%})", flush=True)

    # --- UMAP on retained PCs (fit on the sample, transform all covered) ---
    um = np.full((dump.N, 2), np.nan, dtype=np.float32)
    if not args.no_umap:
        import umap
        reducer = umap.UMAP(n_neighbors=args.umap_neighbors, min_dist=args.umap_min_dist,
                            n_components=2, metric="euclidean", random_state=args.seed)
        reducer.fit(pcs[sample])
        um[covered] = reducer.transform(pcs[covered]).astype(np.float32)
        print("UMAP done", flush=True)

    # --- emit the committed seam ---
    nodes = {}
    for n in range(dump.N):
        rec = {"n_pos": int(counts["full_pos"][n]), "n_pos_strong": int(counts["full_pos_strong"][n]),
               "n_pos_site": int(counts["full_pos_site"][n]), "n_pos_add": int(counts["add_pos"][n]),
               "n_pos_add_strong": int(counts["add_pos_strong"][n])}
        if covered[n]:
            rec["pc1"] = round(float(pcs[n, 0]), 4)
            rec["pc2"] = round(float(pcs[n, 1]), 4)
            if not args.no_umap:
                rec["umap1"] = round(float(um[n, 0]), 4)
                rec["umap2"] = round(float(um[n, 1]), 4)
        nodes[str(dump.node_id[n])] = rec

    out = {
        "_meta": {
            "kappa": dump.kappa, "n_nodes": dump.N, "n_unique": int(dump.meta["n_unique"]),
            "n_sites": dump.n_sites, "confident_frac": args.conf_frac, "n_confident_sites": nblocks,
            "confident_columns": keep_cols.tolist(),
            "n_pcs": k, "explained_variance_ratio": [round(float(x), 5) for x in evr],
            "pca_sample_size": int(len(sample)), "per_clade_cap": args.per_clade,
            "embedding_coverage": float(covered.mean()),
            "umap": (None if args.no_umap else {"n_neighbors": args.umap_neighbors,
                                                "min_dist": args.umap_min_dist}),
            "seed": args.seed, "center": "features mean-centered, no variance scaling",
            "positive_defs": "accessible nonsyn single-nt swaps; gamma>0 (and gamma>1, beyond |gamma|=1 drift)",
            "dump_meta": dump.meta,
        },
        "nodes": nodes,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    fp = counts["full_pos"]; ap = counts["add_pos"]
    print(f"WROTE {args.out}  covered={covered.sum()}/{dump.N}  "
          f"accessible +sel/node: full median {int(np.median(fp))} (strong {int(np.median(counts['full_pos_strong']))}) "
          f"vs additive median {int(np.median(ap))}", flush=True)
    return 0


# ---------------------------------------------------------------------------- self-test

def self_test(args):
    """Plant a rank-2 per-node profile signal + noise; check PCA recovers ~2 dominant components and that
    the accessible positive-count path runs. Builds a tiny in-memory Dump-like object."""
    rng = np.random.default_rng(0)
    nsite, N = 6, 40
    kappa = 0.9
    # two latent axes drive two sites' profiles; rest are invariant + tiny noise
    lat = rng.normal(size=(N, 2))
    logp = rng.normal(scale=0.01, size=(N, nsite, 20))
    logp[:, 1] += np.outer(lat[:, 0], rng.normal(size=20))
    logp[:, 3] += np.outer(lat[:, 1], rng.normal(size=20))

    class Toy:
        pass
    toy = Toy()
    toy.N, toy.n_sites, toy.kappa = N, nsite, kappa
    toy.meta = {"n_unique": N, "aa_order": AA}
    toy._logp = logp.astype(np.float32)
    toy.node_id = np.array([f"n{i}" for i in range(N)], dtype="U20")
    toy.logp = lambda n: toy._logp[n]
    toy.col = lambda n: np.arange(nsite)
    toy.ref = lambda n: np.array(list("ACDEFG"[:nsite]))
    toy.nt = lambda n: "ATGGCAGATGAATTTGGA"[:3 * nsite]

    col2block = np.arange(nsite)
    X, ok = build_matrix(toy, np.arange(N), col2block, nsite)
    assert ok.all(), "toy rows should be complete"
    from sklearn.decomposition import PCA
    p = PCA(n_components=4, random_state=0).fit(X)
    evr = p.explained_variance_ratio_
    assert evr[:2].sum() > 0.9, f"planted rank-2 not recovered: {evr[:4]}"
    beta = np.zeros((nsite, 20))
    cnt = positive_counts(toy, beta)
    assert cnt["full_pos"].shape == (N,)
    print(f"self-test PASS  PC1-2 explained variance {evr[0]:.3f}+{evr[1]:.3f}={evr[:2].sum():.3f} "
          f"(>0.9); positive-count path ok (median full {int(np.median(cnt['full_pos']))})")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--dump", required=True, help="logp.npz from scripts/dump_logp.py")
    r.add_argument("--context-gain", required=True, help="source-data/context/context_gain.json (beta, kappa)")
    r.add_argument("--auspice", required=True, help="rbcL.auspice.json (clade/pathway for balanced sampling)")
    r.add_argument("--out", required=True, help="source-data/context/preference_embedding.json")
    r.add_argument("--conf-frac", type=float, default=0.99, help="column kept if non-gap in >= this fraction of nodes")
    r.add_argument("--per-clade", type=int, default=400, help="PCA-fit cap of nodes per clade (lineage balance)")
    r.add_argument("--n-pcs", type=int, default=50, help="PCA components retained (and UMAP input)")
    r.add_argument("--umap-neighbors", type=int, default=15)
    r.add_argument("--umap-min-dist", type=float, default=0.1)
    r.add_argument("--no-umap", action="store_true", help="skip UMAP (PCA only)")
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=run)

    t = sub.add_parser("self-test")
    t.set_defaults(func=self_test)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
