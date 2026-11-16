#!/usr/bin/env python3
"""What one fixation does to the S9 fitness landscape, on the actino tree (laptop, from the per-node dump).

Spec: ``notes/2026-11-08-s9-neutral-network-fixations-spec.md``. At node n carrying residue r at alignment column i,
``gamma_n(i, v) = kappa * (logp_n(v | i) - logp_n(r | i))`` for every alternative v, and a mutation is *allowed*
when gamma > -1, the drift barrier. Columns are the confident ones (occupied in >= 99% of scored nodes); nodes are
eligible when they carry residues at >= 95% of them.

A fixation is an eligible single-substitution branch: one column j changes r -> s, with no gap change. Its effect
is gamma_p(j, s), its fitness effect in the parent's background when it arose (the realized DFE's quantity). At the
unchanged confident sites the child is compared with the parent: Delta gamma = gamma_c(i, v) - gamma_p(i, v) for the
19 alternatives, a mutation *closed* when allowed before and not after, *opened* the reverse, and a site's shift
the RMS of its Delta gamma.

  run        A closings and openings per fixation (their distributions), B the mean shift and the mean number of
             mutations flipped (closed or opened) at the k-th nearest unchanged site ranked by sequence distance and
             by 3D distance within S9 (8FR8, M. smegmatis) against a random-site null, C closings and openings by the
             fixation's own effect (a window of width 1 sliding from -3 to +3, and unit bins out to +-3); for all
             eligible fixations and for confident ones, with GTDB-family bootstrap intervals and the rule that picks
             the primary set; plus the gamma check on single-residue branches.
  self-test  planted landscapes, distances and a toy structure mapping.

    neutral_network.py run --dump data/bundle/logp.actino.npz --auspice data/auspice/actino.auspice.json \\
        --taxonomy data/gtdb/bac120_taxonomy_r226.tsv.gz --structure data/structure/8FR8.cif \\
        --structure-tip GCF_000015005 --out data/neutral-network/fixations.json
    neutral_network.py self-test
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "vendor"))
from build_substitutions import parent_orf_and_map  # noqa: E402  (pinned vendored helper)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
GAP = 20                                        # residue code for a gap / dropped codon
ALLOWED = -1.0                                  # the drift barrier: allowed means gamma > -1
CONF_OCC = 0.99                                 # confident columns: occupied in >= 99% of scored nodes
MIN_COVERAGE = 0.95                             # eligible nodes carry residues at >= 95% of confident columns
CONF_TIP, CONF_SUPPORT = 0.8, 0.8               # confident fixation (as Rubisco effect shifts)
HIST = 8                                        # panel A histograms 0..8, the last bin 8 or more
RANKS = 30                                      # panel B: the 30 nearest unchanged sites
NEAREST = 10                                    # share of the shift at the 10 nearest sites
CONTACT, LOCAL = 5.0, 3                         # a non-local contact: < 5 A apart in 3D, > 3 residues in sequence
FAR = 10                                        # far from the fixation: > 10 residues along the protein
DG_STEP, DG_MAX = 0.025, 0.25                   # panel A, mean gamma: histogram bins of the per-fixation mean change
EFFECT_BINS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)   # panel C: the fixation's effect, unit bins out to +-3
EFFECT_LABELS = ["< −3", "−3 to −2", "−2 to −1", "−1 to 0", "0 to 1", "1 to 2", "2 to 3", "> 3"]
WINDOW, WINDOW_CENTERS = 1.0, np.round(np.arange(-3.0, 3.0001, 0.1), 1)   # panel C: a sliding window of width 1
SEQ_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10 ** 6))
D3_STEP, D3_MAX = 2.0, 40.0                     # 3D distance bins (A) for the seam's physical-unit curve
STRUCTURE_ENTITY = "30S ribosomal protein S9"
N_BOOT = 1000
SEED = 0


# ---------------------------------------------------------------------------- tree and taxonomy

class Tree:
    """The Auspice tree in preorder; node n's subtree is the contiguous range [n, end[n]). ``res`` (N, C) holds
    residue codes per alignment column (GAP where the codon is a gap, ambiguous or absent)."""

    def __init__(self, auspice):
        root_seq = (auspice.get("root_sequence") or {}).get("nuc")
        if not root_seq:
            raise ValueError("no root_sequence.nuc in auspice JSON")
        self.n_cols = len(root_seq) // 3
        buf = list(root_seq.upper())
        parent, node_id, name, is_leaf, split, genome, support, rows = ([] for _ in range(8))
        stack = [("descend", auspice["tree"], -1)]
        while stack:
            kind, *payload = stack.pop()
            if kind == "ascend":
                for site, old in reversed(payload[0]):
                    buf[site] = old
                continue
            node, par = payload
            undo = []
            if par >= 0:
                for m in node.get("branch_attrs", {}).get("mutations", {}).get("nuc", []):
                    site = int(m[1:-1]) - 1
                    undo.append((site, buf[site]))
                    buf[site] = m[-1].upper()
            me = len(parent)
            attrs = node.get("node_attrs", {})
            children = node.get("children") or []
            parent.append(par)
            node_id.append((attrs.get("node_id") or {}).get("value"))
            name.append(node.get("name", ""))
            is_leaf.append(not children)
            split.append((attrs.get("train_test") or {}).get("value"))
            genome.append((attrs.get("genome_id") or {}).get("value"))
            conf = (attrs.get("confidence") or {}).get("value")
            support.append(float(conf) if isinstance(conf, (int, float)) else math.nan)
            row = np.full(self.n_cols, GAP, dtype=np.uint8)
            orf = parent_orf_and_map("".join(buf))
            if orf is not None:
                _orf_nt, orf_aa, codon_map = orf
                for c, k in codon_map.items():
                    row[c] = AA_IDX[orf_aa[k]]
            rows.append(row)
            if children:
                stack.append(("ascend", undo))
                for child in reversed(children):
                    stack.append(("descend", child, me))
            else:
                for site, old in reversed(undo):
                    buf[site] = old
        self.N = len(parent)
        self.parent = np.asarray(parent)
        self.node_id, self.name, self.split, self.genome = node_id, name, split, genome
        self.is_leaf = np.asarray(is_leaf)
        self.support = np.asarray(support)
        self.res = np.stack(rows)
        self.end = np.arange(1, self.N + 1)
        for n in range(self.N - 1, 0, -1):
            p = self.parent[n]
            self.end[p] = max(self.end[p], self.end[n])


def load_taxonomy(tax_path, genomes):
    """GTDB family per tip, by accession without the version suffix (``GCF_000195955``)."""
    want = {}
    for i, g in enumerate(genomes):
        if g:
            acc = g.split("_", 1)[1] if "_" in g else g          # actinomycetota_GCF_054640775.1 -> GCF_054640775.1
            want.setdefault(acc.rsplit(".", 1)[0], []).append(i)
    family = [None] * len(genomes)
    with gzip.open(tax_path, "rt") as fh:
        for line in fh:
            acc, tax = line.rstrip("\n").split("\t")
            for i in want.get(acc[3:].rsplit(".", 1)[0], ()):    # RS_GCF_009898805.1 -> GCF_009898805
                family[i] = dict(r.split("__", 1) for r in tax.split(";")).get("f") or None
    return family


# ---------------------------------------------------------------------------- landscapes and structure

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
        self.coverage = (tree.res[:, self.conf] != GAP).mean(1)
        self.eligible = self.scored & (self.coverage >= MIN_COVERAGE)


def structure_residues(cif_path, entity=STRUCTURE_ENTITY):
    """One-letter sequence of the entity's resolved residues (first chain, in order) and their pairwise minimum
    heavy-atom distances (n, n), with the chain id. Polymer residues come from ``_pdbx_poly_seq_scheme``."""
    from Bio.PDB import MMCIFParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    d = MMCIF2Dict(cif_path)

    def col(key):
        v = d[key]
        return [v] if isinstance(v, str) else v

    ents = [e for e, desc in zip(col("_entity.id"), col("_entity.pdbx_description")) if desc.strip() == entity]
    if len(ents) != 1:
        raise ValueError(f"{cif_path}: expected one entity {entity!r}, found {len(ents)}")
    strands = dict(zip(col("_entity_poly.entity_id"), col("_entity_poly.pdbx_strand_id")))
    chain = strands[ents[0]].split(",")[0].strip()
    can = {e: "".join(c.split()) for e, c in zip(col("_entity_poly.entity_id"),
                                                 col("_entity_poly.pdbx_seq_one_letter_code_can"))}
    polymap = {}
    for ent, seq_id, strand, auth in zip(col("_pdbx_poly_seq_scheme.entity_id"), col("_pdbx_poly_seq_scheme.seq_id"),
                                         col("_pdbx_poly_seq_scheme.pdb_strand_id"),
                                         col("_pdbx_poly_seq_scheme.auth_seq_num")):
        if strand == chain and auth not in ("?", "."):
            polymap[int(auth)] = can[ent][int(seq_id) - 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MMCIFParser(QUIET=True).get_structure("s", cif_path)[0]
    letters, coords = [], []
    for res in model[chain]:
        if res.id[1] in polymap:
            xyz = np.array([a.coord for a in res if a.element != "H"], dtype=float)
            if xyz.size:
                letters.append(polymap[res.id[1]])
                coords.append(xyz)
    n = len(coords)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            D[a, b] = D[b, a] = float(np.sqrt(((coords[a][:, None, :] - coords[b][None, :, :]) ** 2).sum(-1)).min())
    return "".join(letters), D, chain


def structure_columns(letters, row):
    """Alignment column of each structure residue, through a tip whose protein contains the resolved sequence."""
    cols = np.flatnonzero(row != GAP)
    prot = "".join(AA[row[c]] for c in cols)
    off = prot.find(letters)
    if off < 0:
        raise ValueError("the structure's resolved sequence is not a substring of the reference tip's protein")
    return cols[off:off + len(letters)]


# ---------------------------------------------------------------------------- estimators (pure, self-tested)

def fixation_stats(Gp, Gc, Rp, Rc, conf):
    """At the unchanged confident sites of a parent/child pair: their columns, the counts closed and opened, the
    parent's allowed-set size, each site's shift (RMS of Delta gamma over the alternatives) and squared total, and per
    site the signed sum of Delta gamma and the counts closed and opened there."""
    U = np.flatnonzero(conf & (Rp != GAP) & (Rc != GAP) & (Rp == Rc))
    gp, gc = Gp[U], Gc[U]
    alt = np.ones(gp.shape, dtype=bool)
    alt[np.arange(U.size), Rp[U]] = False
    Ap, Ac = (gp > ALLOWED) & alt, (gc > ALLOWED) & alt
    d = np.where(alt, gc - gp, 0.0)
    d2 = (d ** 2).sum(1)
    site = {"dsum": d.sum(1), "n_alt": alt.sum(1), "closed": (Ap & ~Ac).sum(1), "opened": (Ac & ~Ap).sum(1)}
    return U, int((Ap & ~Ac).sum()), int((Ac & ~Ap).sum()), int(Ap.sum()), np.sqrt(d2 / alt.sum(1)), d2, site


def rank_order(dist, cols):
    """Sites ordered by distance (ties by column), NaN distances dropped."""
    ok = ~np.isnan(dist)
    idx = np.flatnonzero(ok)
    return idx[np.lexsort((cols[idx], dist[idx]))]


def branch_delta(Gp, Gc, Rp, Rc):
    """Two-ended fitness change over one branch, from the endpoint landscapes (C, 20) and residues."""
    both = (Rp != GAP) & (Rc != GAP)
    S = np.flatnonzero(both & (Rp != Rc))
    return 0.5 * float(Gp[S, Rc[S]].sum() - Gc[S, Rp[S]].sum())


# ---------------------------------------------------------------------------- analyses

def boot_ratio(num, den, groups, rng):
    """Pooled sum(num) / sum(den) and a 95% interval from resampling groups with replacement."""
    keys = sorted(set(groups))
    pos = {g: i for i, g in enumerate(keys)}
    gi = np.array([pos[g] for g in groups])
    S = np.bincount(gi, weights=num, minlength=len(keys))
    T = np.bincount(gi, weights=den, minlength=len(keys))
    m = rng.multinomial(len(keys), np.full(len(keys), 1.0 / len(keys)), size=N_BOOT)
    boots = (m @ S) / np.maximum(m @ T, 1e-300)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(S.sum() / T.sum()), float(lo), float(hi)


def boot_mean(values, groups, rng):
    return boot_ratio(np.asarray(values, dtype=float), np.ones(len(values)), groups, rng)


def collect(tree, L, dist3, fam_of_tip):
    """Every eligible fixation and its statistics."""
    nch = np.zeros(tree.N, dtype=int)
    tips = np.flatnonzero(tree.is_leaf)
    RT = L.R[tips]
    fam_names = sorted({f for f in fam_of_tip.values() if f})
    fam_codes = {f: i for i, f in enumerate(fam_names)}
    tip_fam = np.array([fam_codes.get(fam_of_tip.get(t)) if fam_of_tip.get(t) else -1 for t in tips])

    def tip_rows(n):
        return int(np.searchsorted(tips, n)), int(np.searchsorted(tips, tree.end[n]))

    out = []
    R, G = L.R, L.G
    for c in range(1, tree.N):
        p = tree.parent[c]
        if not (L.eligible[c] and L.eligible[p]) or ((R[p] == GAP) != (R[c] == GAP)).any():
            continue
        changed = np.flatnonzero((R[p] != GAP) & (R[c] != GAP) & (R[p] != R[c]))
        if changed.size != 1:
            continue
        j = int(changed[0])
        r, s = int(R[p, j]), int(R[c, j])
        U, closed, opened, size, shift, d2, site = fixation_stats(G[p], G[c], R[p], R[c], L.conf)
        lo_c, hi_c = tip_rows(c)
        lo_p, hi_p = tip_rows(p)
        desc = RT[lo_c:hi_c, j]
        desc = desc[desc != GAP]
        sis = np.r_[RT[lo_p:lo_c, j], RT[hi_c:hi_p, j]]
        sis = sis[sis != GAP]
        f_desc = float((desc == s).mean()) if desc.size else math.nan
        f_sis = float((sis == r).mean()) if sis.size else math.nan
        sup = tree.support[c]
        confident = bool(f_desc >= CONF_TIP and f_sis >= CONF_TIP and (np.isnan(sup) or sup >= CONF_SUPPORT))
        fams = tip_fam[lo_c:hi_c]
        fams = fams[fams >= 0]
        family = fam_names[int(np.bincount(fams).argmax())] if fams.size else f"?{tree.name[c]}"
        kpos = np.cumsum(R[p] != GAP) - 1                  # residue index along the parent's protein
        dseq = np.abs(kpos[U] - kpos[j])
        near, far = dseq <= LOCAL, dseq > FAR
        mid = ~near & ~far
        out.append({
            "child": c, "col": j, "from": AA[r], "to": AA[s], "closed": closed, "opened": opened, "size": size,
            "effect": float(G[p, j, s]), "reverse": float(G[c, j, r]),
            "two_ended": branch_delta(G[p], G[c], R[p], R[c]), "confident": confident,
            "held_out": tree.split[c] == "test", "family": family,
            "sites": U, "shift": shift, "d2": d2, "flips": (site["closed"] + site["opened"]).astype(float),
            "dseq": dseq.astype(float), "d3": dist3[U, j],
            # the continuous view: mean change in gamma over every alternative at the unchanged sites
            "mean_dgamma": float(site["dsum"].sum() / site["n_alt"].sum()),
            "mean_dgamma_near": float(site["dsum"][near].sum() / max(site["n_alt"][near].sum(), 1)),
            "mean_dgamma_far": float(site["dsum"][far].sum() / max(site["n_alt"][far].sum(), 1)),
            "net_by_distance": [int(site["opened"][m].sum() - site["closed"][m].sum()) for m in (near, mid, far)],
        })
    return out


def panel_a(fx, rng):
    fam = [f["family"] for f in fx]
    cl = np.array([f["closed"] for f in fx])
    op = np.array([f["opened"] for f in fx])
    hist = {k: (np.bincount(np.minimum(v, HIST), minlength=HIST + 1) / len(v)).tolist()
            for k, v in (("closed", cl), ("opened", op))}             # share of fixations closing / opening k
    mg = np.array([f["mean_dgamma"] for f in fx])
    edges = np.arange(-DG_MAX, DG_MAX + DG_STEP / 2, DG_STEP)
    counts = np.histogram(np.clip(mg, -DG_MAX + 1e-9, DG_MAX - 1e-9), bins=edges)[0]
    mean_gamma = {"mean": boot_mean(mg, fam, rng), "median": float(np.median(mg)), "sd": float(mg.std()),
                  "share_positive": float(np.mean(mg > 0)), "edges": edges.tolist(), "share": (counts / len(mg)).tolist(),
                  "tails": [float(np.mean(mg < -DG_MAX)), float(np.mean(mg > DG_MAX))],
                  "mutations_per_fixation": float(np.mean([f["shift"].size * 19 for f in fx]))}
    return {"fixations": len(fx), "hist": hist, "fits": count_fits(cl, op), "mean_gamma": mean_gamma,
            "closed": boot_mean(cl, fam, rng), "opened": boot_mean(op, fam, rng),
            "net": boot_mean(op - cl, fam, rng),
            "no_change": float(np.mean((cl == 0) & (op == 0))), "spearman": float(spearmanr(cl, op)[0]),
            "allowed_set": float(np.mean([f["size"] for f in fx]))}


def count_fits(cl, op):
    """Distributions for the number of mutations a fixation closes or opens, fitted to both counts pooled: a Poisson
    and a geometric (a negative binomial of shape 1, a Poisson whose rate varies exponentially across fixations), each
    with the pooled mean as its one parameter, and a negative binomial with its shape free. The geometric's shares for
    0..HIST-1 and HIST or more are the figure's expectation."""
    from scipy import optimize, stats
    x = np.r_[cl, op]
    m = float(x.mean())
    p = 1.0 / (1.0 + m)
    geometric = [p * (1 - p) ** k for k in range(HIST)] + [(1 - p) ** HIST]

    def nb_nll(lr):
        r = math.exp(lr)
        return -float(stats.nbinom.logpmf(x, r, r / (r + m)).sum())
    fit = optimize.minimize_scalar(nb_nll, bounds=(-5, 8), method="bounded")
    obs = np.array([np.sum(x == k) for k in range(6)] + [np.sum(x >= 6)])

    def chi2(probs):
        exp = len(x) * np.asarray(probs)
        return float(((obs - exp) ** 2 / exp).sum())
    return {"pooled_mean": m, "variance_to_mean": float(x.var(ddof=1) / m), "geometric": geometric,
            "loglik": {"poisson": float(stats.poisson.logpmf(x, m).sum()),
                       "geometric": float(stats.geom.logpmf(x + 1, p).sum()), "negative_binomial": -float(fit.fun)},
            "negative_binomial_shape": math.exp(fit.x),
            "chi2_5df": {"poisson": chi2([stats.poisson.pmf(k, m) for k in range(6)] + [stats.poisson.sf(5, m)]),
                         "geometric": chi2([p * (1 - p) ** k for k in range(6)] + [(1 - p) ** 6])}}


def panel_b(fx, mapped, rng):
    """Where a fixation's effects land, over the fixations whose site is resolved in the structure and the sites
    resolved there. At the k-th nearest unchanged site by sequence and by 3D distance: the mean shift (the continuous
    view) and the mean number of mutations flipped, closed or opened (the counts view); a null ranks sites by 3D
    distance to a random other resolved column. Also the shares at the nearest sites and at non-local contacts, of the
    summed squared shift and of the flips."""
    use = [f for f in fx if mapped[f["col"]]]
    views = {"shift": ("shift", "d2"), "flips": ("flips", "flips")}     # per-site value, and its weight in the shares
    ranks = {v: {k: np.full((len(use), RANKS), np.nan) for k in ("sequence", "structure", "null")} for v in views}
    at = {"sequence": [[] for _ in range(RANKS)], "structure": [[] for _ in range(RANKS)]}
    num = {v: {k: np.zeros(len(use)) for k in ("sequence", "structure", "null", "contact", "contact_null", "local",
                                               "local_null")} for v in views}
    den = {v: np.zeros(len(use)) for v in views}
    mapped_cols = np.flatnonzero(mapped)
    dist3 = panel_b.dist3
    for i, f in enumerate(use):
        keep = mapped[f["sites"]]
        cols, dseq, d3 = f["sites"][keep], f["dseq"][keep], f["d3"][keep]
        jr = int(rng.choice(mapped_cols[mapped_cols != f["col"]]))
        d3r = dist3[cols, jr]
        dseqr = np.abs(cols - jr).astype(float)            # null for sequence locality: column distance to jr
        for key, dd in (("sequence", dseq), ("structure", d3), ("null", d3r)):
            order = rank_order(dd, cols)
            if key != "null":
                for k, o in enumerate(order[:RANKS]):
                    at[key][k].append(float(dd[o]))
            for v, (val, wt) in views.items():
                ranks[v][key][i, :min(order.size, RANKS)] = f[val][keep][order[:RANKS]]
                num[v][key][i] = f[wt][keep][order[:NEAREST]].sum()
        for v, (_, wt) in views.items():
            w = f[wt][keep]
            den[v][i] = w.sum()
            num[v]["contact"][i] = w[(d3 < CONTACT) & (dseq > LOCAL)].sum()
            num[v]["contact_null"][i] = w[(d3r < CONTACT) & (dseqr > LOCAL)].sum()
            num[v]["local"][i] = w[dseq <= LOCAL].sum()
            num[v]["local_null"][i] = w[dseqr <= LOCAL].sum()
    fam = [f["family"] for f in use]
    out = {}
    for v in views:
        curves = {}
        for key, M in ranks[v].items():
            rows = []
            for k in range(RANKS):
                ok = ~np.isnan(M[:, k])
                rows.append(boot_mean(M[ok, k], [fam[i] for i in np.flatnonzero(ok)], rng))
            curves[key] = rows
        shares = {k: boot_ratio(x, den[v], fam, rng) for k, x in num[v].items()}
        # paired: is the 3D neighbourhood stronger than the sequence one, fixation by fixation?
        shares["structure_minus_sequence"] = boot_ratio(num[v]["structure"] - num[v]["sequence"], den[v], fam, rng)
        out[v] = {"curves": curves, "shares": shares}
    return {"fixations": len(use), "k": list(range(1, RANKS + 1)), "shift": out["shift"], "flips": out["flips"],
            "flips_per_fixation": float(den["flips"].mean()),
            "median_distance": {k: [float(np.median(v)) if v else None for v in at[k]] for k in at},
            "nearest": NEAREST, "contact_angstrom": CONTACT, "local_residues": LOCAL,
            "sites_per_fixation": float(np.mean([mapped[f["sites"]].sum() for f in use]))}


def physical_curves(fx, mapped, rng):
    """Mean site shift by sequence distance (residues) and by 3D distance (2 A bins), with random-site nulls."""
    dist3 = panel_b.dist3
    mapped_cols = np.flatnonzero(mapped)
    seq = {b: [] for b in range(len(SEQ_BINS))}
    seq_null = {b: [] for b in range(len(SEQ_BINS))}
    nb3 = int(D3_MAX / D3_STEP)
    d3b = {b: [] for b in range(nb3 + 1)}
    d3b_null = {b: [] for b in range(nb3 + 1)}
    for f in fx:
        jr = int(rng.choice(mapped_cols[mapped_cols != f["col"]]))
        for s, ds in zip(f["shift"], f["dseq"]):
            for b, (lo, hi) in enumerate(SEQ_BINS):
                if lo <= ds <= hi:
                    seq[b].append(s)
        for s, c in zip(f["shift"], f["sites"]):
            dr = abs(int(c) - jr)
            for b, (lo, hi) in enumerate(SEQ_BINS):
                if lo <= dr <= hi:
                    seq_null[b].append(s)
        if mapped[f["col"]]:
            keep = mapped[f["sites"]]
            for s, d in zip(f["shift"][keep], f["d3"][keep]):
                d3b[min(int(d // D3_STEP), nb3)].append(s)
            for s, c in zip(f["shift"][keep], f["sites"][keep]):
                d3b_null[min(int(dist3[c, jr] // D3_STEP), nb3)].append(s)

    def summ(dd):
        return [{"mean": float(np.mean(v)) if v else None, "n": len(v)} for _, v in sorted(dd.items())]
    return {"sequence_bins": [f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 10 ** 6 else f"{lo}+") for lo, hi in SEQ_BINS],
            "sequence": summ(seq), "sequence_null": summ(seq_null),
            "structure_bins": [f"{D3_STEP * b:.0f}–{D3_STEP * (b + 1):.0f}" for b in range(nb3)] + [f"{D3_MAX:.0f}+"],
            "structure": summ(d3b), "structure_null": summ(d3b_null)}


def panel_c(fx, rng, key="effect"):
    edges = (-math.inf, *EFFECT_BINS, math.inf)
    rows = []
    for b in range(len(edges) - 1):
        sel = [f for f in fx if edges[b] <= f[key] < edges[b + 1]]
        fam = [f["family"] for f in sel]
        cl = [f["closed"] for f in sel]
        op = [f["opened"] for f in sel]
        nd = np.array([f["net_by_distance"] for f in sel], dtype=float)
        rows.append({"bin": EFFECT_LABELS[b], "fixations": len(sel),
                     "median_effect": float(np.median([f[key] for f in sel])) if sel else None,
                     "mean_dgamma": boot_mean([f["mean_dgamma"] for f in sel], fam, rng),
                     "mean_dgamma_near": float(np.mean([f["mean_dgamma_near"] for f in sel])),
                     "mean_dgamma_far": float(np.mean([f["mean_dgamma_far"] for f in sel])),
                     "net_near_mid_far": nd.mean(0).tolist(),
                     "closed": boot_mean(cl, fam, rng),
                     "opened": boot_mean(op, fam, rng),
                     "net": boot_mean(np.array(op) - np.array(cl), fam, rng)})
    eff = np.array([f[key] for f in fx])
    net = np.array([f["opened"] - f["closed"] for f in fx])
    mg = np.array([f["mean_dgamma"] for f in fx])
    return {"by": key, "bins": rows, "spearman_effect_net": float(spearmanr(eff, net)[0]),
            "spearman_effect_mean_dgamma": float(spearmanr(eff, mg)[0]),
            "spearman_effect_mean_dgamma_far": float(spearmanr(eff, [f["mean_dgamma_far"] for f in fx])[0])}


def panel_c_window(fx, rng, key="effect"):
    """Mean closed, opened and net (opened - closed) per fixation in a window of width WINDOW sliding along the
    fixation's effect, centers from -3 to +3 in steps of 0.1, with family-bootstrap intervals (the net's paired)."""
    eff = np.array([f[key] for f in fx])
    rows = []
    for c in WINDOW_CENTERS:
        idx = np.flatnonzero((eff >= c - WINDOW / 2) & (eff < c + WINDOW / 2))
        fam = [fx[i]["family"] for i in idx]
        rows.append({"center": float(c), "fixations": int(idx.size),
                     "closed": boot_mean([fx[i]["closed"] for i in idx], fam, rng),
                     "opened": boot_mean([fx[i]["opened"] for i in idx], fam, rng),
                     "net": boot_mean([fx[i]["opened"] - fx[i]["closed"] for i in idx], fam, rng),
                     "mean_dgamma": boot_mean([fx[i]["mean_dgamma"] for i in idx], fam, rng)})
    return {"by": key, "width": WINDOW, "windows": rows}


def overlaps(a, b):
    """Whether estimate a = (mean, lo, hi) lies in b's interval or the two intervals overlap."""
    return (b[1] <= a[0] <= b[2]) or not (a[2] < b[1] or b[2] < a[1])


def choose_primary(res):
    """All eligible fixations are primary unless the confident set's findings fall outside them."""
    A, C = res["all"], res["confident"]
    checks = [overlaps(C["a"][k], A["a"][k]) for k in ("closed", "opened", "net")]
    checks += [overlaps(c["net"], a["net"]) for a, c in zip(A["c"]["bins"], C["c"]["bins"])]
    checks += [overlaps(C["b"][v]["shares"][k], A["b"][v]["shares"][k]) for v in ("shift", "flips")
               for k in ("sequence", "structure", "contact")]
    return ("all" if all(checks) else "confident"), int(sum(checks)), len(checks)


def gamma_check(fx):
    f = np.array([x["effect"] for x in fx])
    r = np.array([x["reverse"] for x in fx])
    return {"fixations": len(fx), "both_positive": float(((f > 0) & (r > 0)).mean()),
            "median_bias": float(np.median((f + r) / 2)), "spearman_forward_minus_reverse": float(spearmanr(f, -r)[0])}


def run(args):
    with open(args.auspice) as fh:
        tree = Tree(json.load(fh))
    L = Landscapes(args.dump, tree)
    print(f"landscapes: {int(L.scored.sum())}/{tree.N} scored, {int(L.eligible.sum())} eligible, kappa={L.kappa:.6f}, "
          f"{int(L.conf.sum())} confident columns", file=sys.stderr, flush=True)
    family = load_taxonomy(args.taxonomy, [g if leaf else None for g, leaf in zip(tree.genome, tree.is_leaf)])
    fam_of_tip = {n: family[n] for n in range(tree.N) if tree.is_leaf[n]}

    letters, D, chain = structure_residues(args.structure)
    ref = [n for n in range(tree.N) if tree.is_leaf[n] and tree.genome[n] and args.structure_tip in tree.genome[n]]
    if not ref:
        raise ValueError(f"no tip with genome {args.structure_tip}")
    cols = structure_columns(letters, tree.res[ref[0]])
    dist3 = np.full((tree.n_cols, tree.n_cols), np.nan)
    dist3[np.ix_(cols, cols)] = D
    mapped = np.zeros(tree.n_cols, dtype=bool)
    mapped[cols] = True
    mapped &= L.conf
    panel_b.dist3 = dist3
    print(f"structure: {len(letters)} resolved residues of chain {chain}, {int(mapped.sum())} confident columns "
          f"mapped through {tree.name[ref[0]]}", file=sys.stderr, flush=True)

    fx = collect(tree, L, dist3, fam_of_tip)
    rng = np.random.default_rng(SEED)
    res = {}
    for name, sel in (("all", fx), ("confident", [f for f in fx if f["confident"]])):
        res[name] = {"fixations": len(sel), "a": panel_a(sel, rng), "b": panel_b(sel, mapped, rng),
                     "c": panel_c(sel, rng), "c_window": panel_c_window(sel, rng),
                     "c_two_ended": panel_c(sel, rng, key="two_ended"),
                     "distance": physical_curves(sel, mapped, rng),
                     "held_out": panel_a([f for f in sel if f["held_out"]], rng)}
        a, b, c = res[name]["a"], res[name]["b"], res[name]["c"]
        print(f"[{name}] {len(sel)} fixations: closed {a['closed'][0]:.2f} [{a['closed'][1]:.2f},{a['closed'][2]:.2f}] "
              f"opened {a['opened'][0]:.2f} [{a['opened'][1]:.2f},{a['opened'][2]:.2f}] net {a['net'][0]:+.2f}; "
              f"no change {a['no_change']:.2f}; spearman {a['spearman']:.2f}", file=sys.stderr)
        fit = a["fits"]
        print(f"  A fits (pooled mean {fit['pooled_mean']:.3f}, variance/mean {fit['variance_to_mean']:.2f}): chi2 "
              f"Poisson {fit['chi2_5df']['poisson']:.0f}, geometric {fit['chi2_5df']['geometric']:.1f} (5 df); "
              f"negative binomial shape {fit['negative_binomial_shape']:.2f}", file=sys.stderr)
        sh = b["shift"]["shares"]
        print(f"  B ({b['fixations']} fixations, {b['sites_per_fixation']:.0f} sites each): share at the {NEAREST} "
              f"nearest — sequence {sh['sequence'][0]:.3f} [{sh['sequence'][1]:.3f},{sh['sequence'][2]:.3f}], structure "
              f"{sh['structure'][0]:.3f} [{sh['structure'][1]:.3f},{sh['structure'][2]:.3f}], null {sh['null'][0]:.3f}; "
              f"non-local contacts {sh['contact'][0]:.3f} (null {sh['contact_null'][0]:.3f}); local "
              f"{sh['local'][0]:.3f} (null {sh['local_null'][0]:.3f}); structure minus sequence "
              f"{sh['structure_minus_sequence'][0]:+.3f} [{sh['structure_minus_sequence'][1]:+.3f},"
              f"{sh['structure_minus_sequence'][2]:+.3f}]", file=sys.stderr)
        fl, fsh = b["flips"]["curves"], b["flips"]["shares"]
        print(f"  B flips ({b['flips_per_fixation']:.2f} per fixation at mapped sites): at the nearest site 3D "
              f"{fl['structure'][0][0]:.3f}, sequence {fl['sequence'][0][0]:.3f}, null {fl['null'][0][0]:.3f}; share "
              f"at the {NEAREST} nearest — sequence {fsh['sequence'][0]:.3f} [{fsh['sequence'][1]:.3f},"
              f"{fsh['sequence'][2]:.3f}], structure {fsh['structure'][0]:.3f} [{fsh['structure'][1]:.3f},"
              f"{fsh['structure'][2]:.3f}], null {fsh['null'][0]:.3f}; non-local contacts {fsh['contact'][0]:.3f} "
              f"(null {fsh['contact_null'][0]:.3f}); local {fsh['local'][0]:.3f} (null {fsh['local_null'][0]:.3f}); "
              f"structure minus sequence {fsh['structure_minus_sequence'][0]:+.3f} "
              f"[{fsh['structure_minus_sequence'][1]:+.3f},{fsh['structure_minus_sequence'][2]:+.3f}]", file=sys.stderr)
        mgs = a["mean_gamma"]
        print(f"  A mean gamma: mean {mgs['mean'][0]:+.4f} [{mgs['mean'][1]:+.4f},{mgs['mean'][2]:+.4f}] sd {mgs['sd']:.3f}, "
              f"{mgs['share_positive']:.2f} of fixations raise it; spearman with effect {c['spearman_effect_mean_dgamma']:+.2f} "
              f"(far sites {c['spearman_effect_mean_dgamma_far']:+.2f})", file=sys.stderr)
        win = res[name]["c_window"]["windows"]
        print(f"  C window (width {WINDOW:g}, centers -3..3): {min(w['fixations'] for w in win)}-"
              f"{max(w['fixations'] for w in win)} fixations per window; net {win[0]['net'][0]:+.2f} "
              f"[{win[0]['net'][1]:+.2f},{win[0]['net'][2]:+.2f}] at -3, {win[len(win) // 2]['net'][0]:+.2f} at 0, "
              f"{win[-1]['net'][0]:+.2f} [{win[-1]['net'][1]:+.2f},{win[-1]['net'][2]:+.2f}] at +3", file=sys.stderr)
        for row in c["bins"]:
            nnm = row["net_near_mid_far"]
            print(f"  C {row['bin']:>12s}: n={row['fixations']:4d} closed {row['closed'][0]:.2f} opened "
                  f"{row['opened'][0]:.2f} net {row['net'][0]:+.2f} [{row['net'][1]:+.2f},{row['net'][2]:+.2f}] "
                  f"(near {nnm[0]:+.2f} mid {nnm[1]:+.2f} far {nnm[2]:+.2f}); mean gamma "
                  f"{row['mean_dgamma'][0]:+.3f} [{row['mean_dgamma'][1]:+.3f},{row['mean_dgamma'][2]:+.3f}]", file=sys.stderr)
    primary, passed, total = choose_primary(res)
    print(f"primary set: {primary} ({passed}/{total} confident findings within or overlapping the all-eligible "
          f"intervals)", file=sys.stderr)

    out = {
        "_meta": {"dump": str(args.dump), "auspice": str(args.auspice), "kappa": L.kappa,
                  "ckpt_sha16": L.meta.get("ckpt_sha16"), "allowed_gamma_gt": ALLOWED,
                  "confident_columns": int(L.conf.sum()), "min_coverage": MIN_COVERAGE, "seed": SEED,
                  "n_boot": N_BOOT, "structure": {"cif": str(args.structure), "chain": chain,
                                                  "resolved": len(letters), "mapped_columns": int(mapped.sum()),
                                                  "reference_tip": tree.name[ref[0]]},
                  "primary_rule": "all eligible fixations unless a confident-set finding (A means, C nets, B shares) "
                                  "falls outside the all-eligible interval with no overlap"},
        "primary": primary, "primary_checks": [passed, total],
        "gamma_check": gamma_check(fx),
        "sets": res,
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
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------------------- self-test

def self_test():
    rng = np.random.default_rng(1)
    C = 10
    h = rng.normal(-3, 2, (C, 20))

    def land(x, J=None):
        """gamma of every single mutant of x under F = sum_i h_i(x_i) + J * [x_0 = 5][x_1 = v] (a planted coupling)."""
        def F(y):
            f = h[np.arange(C), y].sum()
            if J is not None:
                f += J[y[1]] * (y[0] == 5)
            return f
        base = F(x)
        G = np.zeros((C, 20))
        for i in range(C):
            for v in range(20):
                y = x.copy()
                y[i] = v
                G[i, v] = F(y) - base
        return G

    p = rng.integers(0, 20, C)
    p[0] = 3
    c = p.copy()
    c[0] = 5                                               # the fixation: column 0, 3 -> 5
    conf = np.ones(C, dtype=bool)
    # an additive landscape: nothing at the unchanged sites shifts, closes or opens
    U, closed, opened, size, shift, d2, site = fixation_stats(land(p), land(c), p, c, conf)
    assert list(U) == list(range(1, C)) and closed == opened == 0 and np.allclose(shift, 0)
    assert np.allclose(site["dsum"], 0)
    # a planted coupling between columns 0 and 1: only column 1 shifts, and the planted mutations open / close
    J = np.zeros(20)
    J[7], J[8] = 4.0, -4.0                                 # with 5 at column 0, 7 at column 1 gains, 8 loses
    if p[1] in (7, 8):
        p[1] = c[1] = 2
    h[1, 7] = h[1, p[1]] - 2.5                             # 7: not allowed before (-2.5), allowed after (+1.5)
    h[1, 8] = h[1, p[1]] + 0.5                             # 8: allowed before (+0.5), not after (-3.5)
    U, closed, opened, size, shift, d2, site = fixation_stats(land(p, J), land(c, J), p, c, conf)
    assert closed == 1 and opened == 1, (closed, opened)
    assert shift[0] > 0 and np.allclose(shift[1:], 0)
    # the planted coupling moves 7 up by 4 and 8 down by 4: column 1's signed sum is 0, and its counts are 1 and 1
    assert abs(site["dsum"][0]) < 1e-9 and site["closed"][0] == 1 and site["opened"][0] == 1
    # ranking: the nearest site by distance comes first, ties broken by column; NaN distances dropped
    assert list(rank_order(np.array([3.0, 1.0, np.nan, 1.0]), np.array([4, 9, 2, 1]))) == [3, 1, 0]
    # the structure mapping round-trips through a tip containing the resolved sequence, and fails otherwise
    row = np.array([GAP, AA_IDX["M"], AA_IDX["K"], GAP, AA_IDX["V"], AA_IDX["L"], AA_IDX["S"]])
    assert list(structure_columns("KVL", row)) == [2, 4, 5]
    try:
        structure_columns("KLV", row)
        raise AssertionError("an absent sequence should fail")
    except ValueError:
        pass
    # panel B on toy fixations whose flips and shift sit at column 30, far along the chain but nearest in 3D
    D = np.abs(np.arange(40)[:, None] - np.arange(40)[None, :]) + 1.0
    np.fill_diagonal(D, 0.0)
    D[0, 30] = D[30, 0] = 1.0
    panel_b.dist3 = D
    sites = np.arange(1, 40)
    at30 = (sites == 30).astype(float)
    toy = [{"col": 0, "family": fam, "sites": sites, "shift": at30, "d2": 19 * at30, "flips": 2 * at30,
            "dseq": sites.astype(float), "d3": D[sites, 0]} for fam in "ab"]
    b = panel_b(toy, np.ones(40, dtype=bool), rng)
    assert b["flips"]["curves"]["structure"][0][0] == 2 and b["flips"]["curves"]["sequence"][0][0] == 0
    for view in (b["shift"], b["flips"]):
        assert view["shares"]["structure"][0] == 1 and view["shares"]["sequence"][0] == 0
        assert view["shares"]["contact"][0] == 1 and view["shares"]["local"][0] == 0
    # bootstrap of a pooled ratio
    m, lo, hi = boot_ratio(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]), ["a", "b", "c"], rng)
    assert abs(m - 2.0) < 1e-12 and lo <= m <= hi
    print("neutral_network self-test: OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dump", required=True)
    r.add_argument("--auspice", required=True)
    r.add_argument("--taxonomy", required=True)
    r.add_argument("--structure", required=True, help="mmCIF with S9 (8FR8)")
    r.add_argument("--structure-tip", required=True, help="accession of the tip whose protein contains it")
    r.add_argument("--out", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
