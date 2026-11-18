#!/usr/bin/env python3
"""Nearly neutral evolution of S9 as a walk along a contour of its fitness landscape (laptop, from the per-node dump).

Spec: ``notes/2026-11-08-s9-hillside-spec.md``. At node n carrying residue r at alignment column i,
gamma_n(i, v) = kappa * (logp_n(v | i) - logp_n(r | i)) for every alternative v, and a mutation is *allowed* when
gamma > -1, the drift barrier. Sites are the confident columns (occupied in >= 99% of scored nodes); nodes are eligible
when they carry residues at >= 95% of them.

A site's deficit is g_n(i) = max_v gamma_n(i, v) >= 0, zero when the site carries its best residue. The peak is the
best residue at every confident site (the additive approximation), the altitude D_n = sum_i g_n(i) is in gamma below
it, and a site is off peak when g > 0. The drift-selection expectation is Sella and Hirsh's stationary distribution,
site by site: P(v) ~ pi(v) exp(gamma(v)), with pi the neutral residue frequencies of a codon model at S9's GC content.

A fixation is an eligible single-substitution branch: one column j changes r -> s, with no gap change. Its effect is
gamma_p(j, s), in the parent's background. At the confident sites it leaves unchanged a mutation is *closed* when
allowed in the parent and not in the child, *opened* the reverse, and a site's shift is the RMS of its change in gamma
over the alternatives.

  run        the seam: A the contour (every observed tip's altitude, in tree order), B the off-peak sites along the
             sequence, C altitude as sites off peak times their mean gap (tips and GTDB families), D the mutations a
             fixation closes and opens at the sites it leaves unchanged, E the same by 3D distance from the fixed site
             (8FR8), F the coupling map from fixations against the 8FR8 contacts; not drawn: drift-selection balance
             site by site, the fixations by their site's state, robustness, caveats, and why tips sit where they do
             (drift_selection: genotype count against fitness weight, for the README plot)
  plot       the README plot of drift_selection, from the seam (matplotlib)
  self-test  toy landscapes, the stationary expectation, the altitude convolution, fixation statistics, APC, the
             structure mapping and distance classes

    hillside.py run --dump data/bundle/logp.actino.npz --auspice data/auspice/actino.auspice.json \\
        --taxonomy data/gtdb/bac120_taxonomy_r226.tsv.gz --structure data/structure/8FR8.cif \\
        --structure-tip GCF_000015005 --out data/hillside/hillside.json
    hillside.py plot --seam source-data/hillside/hillside.json --out figures/hillside-drift-selection.png
    hillside.py self-test
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import pathlib
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "vendor"))
from build_substitutions import parent_orf_and_map  # noqa: E402  (pinned vendored helper)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
GAP = 20                                            # residue code for a gap / dropped codon
ALLOWED = -1.0                                      # the drift barrier: allowed means gamma > -1
CONF_OCC = 0.99                                     # confident columns: occupied in >= 99% of scored nodes
MIN_COVERAGE = 0.95                                 # eligible nodes carry residues at >= 95% of confident columns
CONF_TIP, CONF_SUPPORT = 0.8, 0.8                   # confident fixation (as Rubisco effect shifts)
STRUCTURE_ENTITY = "30S ribosomal protein S9"
N_BOOT = 1000
SEED = 0

TINY = 1e-6                                         # a site is off peak when its best alternative beats it by more
DEFICIT_BINS = ((0, 1), (1, 2), (2, 4), (4, None))  # off-peak sites by deficit (gamma)
WINDOW, STEP = 301, 25                              # A: running quantiles over 301 tips, at every 25th tip
QUANTILES = (10, 25, 50, 75, 90)
TAXON_MIN = 30                                      # C: families with at least 30 tips
SUMMARY_K, SUMMARY_GAP = 40, (0.0, 5.0, 0.1)        # C: the tips' density, sites off peak by mean gap (bins)
HIST = 8                                            # D: histograms 0..8, the last bin 8 or more
D3_CLASSES = (5.0, 10.0)                            # E: contact < 5 A, 5-10 A, >= 10 A
D3_LABELS = ("contact (< 5 Å)", "5–10 Å", "10 Å or more")
MIN_FIX, MIN_PAIR = 3, 3                            # F: fixations at a site, and fixations behind a pair
LONG_RANGE = 6                                      # F: residues apart along the reference protein
TOP = (10, 25, 50, 100)
CONTACT_DRAW = 8.0                                  # F: lower triangle drawn to 8 A
GAP_EDGES = (0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, np.inf)   # balance: gap between a site's best and second-best
GENUS_MIN = 30                                      # caveats: genera with at least 30 tips
GRID, GRID_TOP = 0.02, 200.0                        # drift_selection: the worked tip's altitude grid (gamma)
ALT_BINS = 80                                       # drift_selection: 1-gamma bins from 0 to 80
DRAWS = 5                                           # drift_selection: stationary draws per tip


# ---------------------------------------------------------------------------- tree, taxonomy, landscapes, structure

class Tree:
    """The Auspice tree in preorder; node n's subtree is the contiguous range [n, end[n]). ``res`` (N, C) holds
    residue codes per alignment column (GAP where the codon is a gap, ambiguous or absent)."""

    def __init__(self, auspice):
        root_seq = (auspice.get("root_sequence") or {}).get("nuc")
        if not root_seq:
            raise ValueError("no root_sequence.nuc in auspice JSON")
        self.n_cols = len(root_seq) // 3
        buf = list(root_seq.upper())
        parent, node_id, name, is_leaf, genome, support, rows = ([] for _ in range(7))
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
        self.node_id, self.name, self.genome = node_id, name, genome
        self.is_leaf = np.asarray(is_leaf)
        self.support = np.asarray(support)
        self.res = np.stack(rows)
        self.end = np.arange(1, self.N + 1)
        for n in range(self.N - 1, 0, -1):
            p = self.parent[n]
            self.end[p] = max(self.end[p], self.end[n])


def load_ranks(tax_path, genomes):
    """GTDB ranks ({o, f, g, ...}) per tip, by accession without the version suffix."""
    want = {}
    for i, g in enumerate(genomes):
        if g:
            acc = g.split("_", 1)[1] if "_" in g else g          # actinomycetota_GCF_054640775.1 -> GCF_054640775.1
            want.setdefault(acc.rsplit(".", 1)[0], []).append(i)
    ranks = [None] * len(genomes)
    with gzip.open(tax_path, "rt") as fh:
        for line in fh:
            acc, tax = line.rstrip("\n").split("\t")
            for i in want.get(acc[3:].rsplit(".", 1)[0], ()):    # RS_GCF_009898805.1 -> GCF_009898805
                ranks[i] = dict(r.split("__", 1) for r in tax.split(";"))
    return ranks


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


def tip_gc(dump_path, tree):
    """GC content of the tips' S9 coding sequences, from the dump."""
    z = np.load(dump_path, allow_pickle=False)
    index = {nid: i for i, nid in enumerate(tree.node_id)}
    is_tip = np.array([tree.is_leaf[index[str(x)]] for x in z["node_id"]])
    owner = np.repeat(np.arange(is_tip.size), 3 * np.diff(z["node_off"]))
    nt = z["node_nt"][is_tip[owner]]
    gc, at = np.isin(nt, (b"G", b"C")).sum(), np.isin(nt, (b"A", b"T")).sum()
    return float(gc / (gc + at))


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

def codon_prior(gc=None):
    """Neutral stationary residue frequencies of a codon model with independent positions at GC content gc (stops
    excluded); gc None weights each sense codon equally (codon degeneracy alone)."""
    aas = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    w = np.zeros(20)
    for k, cod in enumerate(itertools.product("TCAG", repeat=3)):
        if aas[k] != "*":
            w[AA_IDX[aas[k]]] += 1.0 if gc is None else np.prod([gc / 2 if b in "GC" else (1 - gc) / 2 for b in cod])
    return w / w.sum()


def site_weights(G, prior):
    """Drift-selection weights per site (last axis: the 20 residues, gamma relative to the one carried): residue v
    with probability ~ prior(v) exp(gamma(v)); and each residue's cost below the site's best."""
    g = G.max(-1, keepdims=True)
    w = prior * np.exp(G - g)
    return w / w.sum(-1, keepdims=True), g - G


def stationary(G, prior):
    """The drift-selection expectation per site: the expected deficit, its variance, the probability of sitting off
    the best residue, and the gap between the best and the second-best residue."""
    w, cost = site_weights(G, prior)
    m = (w * cost).sum(-1)
    v = (w * cost ** 2).sum(-1) - m ** 2
    best = np.argmax(G, axis=-1)
    p_off = 1.0 - np.take_along_axis(w, best[..., None], -1)[..., 0]
    srt = np.sort(G, axis=-1)
    return m, v, p_off, srt[..., -1] - srt[..., -2]


def altitude_distribution(w, cost, step=GRID, top=GRID_TOP):
    """Exact drift-selection distribution of altitude for independent sites, on a grid of width step from 0 to top:
    the per-site distributions of cost (rounded to the grid) convolved."""
    n = int(round(top / step)) + 1
    P = np.zeros(n)
    P[0] = 1.0
    for ws, cs in zip(w, cost):
        new = np.zeros(n)
        for wv, cv in zip(ws, cs):
            s = int(round(cv / step))
            if s < n:
                new[s:] += wv * P[:n - s]
        P = new
    return P


def fixation_stats(Gp, Gc, Rp, Rc, conf):
    """At the unchanged confident sites of a parent/child pair: their columns, the mutations closed and opened at each,
    the parent's allowed-set size, and each site's shift (RMS of Delta gamma over the alternatives)."""
    U = np.flatnonzero(conf & (Rp != GAP) & (Rc != GAP) & (Rp == Rc))
    gp, gc = Gp[U], Gc[U]
    alt = np.ones(gp.shape, dtype=bool)
    alt[np.arange(U.size), Rp[U]] = False
    Ap, Ac = (gp > ALLOWED) & alt, (gc > ALLOWED) & alt
    d = np.where(alt, gc - gp, 0.0)
    return U, (Ap & ~Ac).sum(1), (Ac & ~Ap).sum(1), int(Ap.sum()), np.sqrt((d ** 2).sum(1) / alt.sum(1))


def branch_delta(Gp, Gc, Rp, Rc):
    """Two-ended fitness change over one branch, from the endpoint landscapes (C, 20) and residues."""
    both = (Rp != GAP) & (Rc != GAP)
    S = np.flatnonzero(both & (Rp != Rc))
    return 0.5 * float(Gp[S, Rc[S]].sum() - Gc[S, Rp[S]].sum())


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


def apc(M):
    """Average-product correction of a symmetric coupling matrix with missing pairs (NaN)."""
    r = np.nanmean(M, 1)
    return M - np.outer(r, r) / np.nanmean(M)


def distance_class(d):
    """0 contact (< 5 A), 1 for 5-10 A, 2 for 10 A or more, -1 without a distance."""
    d = np.asarray(d, dtype=float)
    return np.where(np.isnan(d), -1, np.where(d < D3_CLASSES[0], 0, np.where(d < D3_CLASSES[1], 1, 2)))


def r(x, d=3):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def tri(t, d=3):
    return [r(v, d) for v in t]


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


# ---------------------------------------------------------------------------- per node and per fixation

def per_node(L, nodes, conf, priors):
    """For every eligible node: per-site deficit, off-peak flag, gap to the second-best residue and the expected
    off-peak probability (GC prior); per node the altitude, off-peak count, availability and each prior's expectation."""
    C = conf.size
    out = {"g": np.zeros((nodes.size, C), np.float32), "has": np.zeros((nodes.size, C), bool),
           "gap": np.zeros((nodes.size, C), np.float32), "p_off": np.zeros((nodes.size, C), np.float32),
           "uphill": np.zeros(nodes.size), "side_off": np.zeros(nodes.size), "side_peak": np.zeros(nodes.size),
           "ED": {p: np.zeros(nodes.size) for p in priors}, "VD": {p: np.zeros(nodes.size) for p in priors},
           "Ek": {p: np.zeros(nodes.size) for p in priors}}
    for chunk in np.array_split(np.arange(nodes.size), max(1, nodes.size // 1000)):
        G = L.G[nodes[chunk]][:, conf, :].astype(float)
        has = ~np.isnan(G[..., 0])
        G0 = np.where(has[..., None], G, 0.0)
        cur = np.arange(20)[None, None, :] == np.minimum(L.R[nodes[chunk]][:, conf], 19)[..., None]
        g = G0.max(-1)
        off = (g > TINY) & has
        side = (G0 > ALLOWED) & (G0 <= 0) & ~cur & has[..., None]
        out["g"][chunk], out["has"][chunk] = np.where(has, g, 0), has
        out["uphill"][chunk] = ((G0 > 0) & has[..., None]).sum((1, 2))
        out["side_off"][chunk] = (side & off[..., None]).sum((1, 2))
        out["side_peak"][chunk] = (side & ~off[..., None]).sum((1, 2))
        for name, pi in priors.items():
            m, v, p_off, gap = stationary(G0, pi)
            out["ED"][name][chunk] = np.where(has, m, 0).sum(1)
            out["VD"][name][chunk] = np.where(has, v, 0).sum(1)
            out["Ek"][name][chunk] = np.where(has, p_off, 0).sum(1)
            if name == "gc":
                out["gap"][chunk], out["p_off"][chunk] = gap, p_off
    out["off"] = (out["g"] > TINY) & out["has"]
    out["k"] = out["off"].sum(1)
    out["D"] = out["g"].sum(1).astype(float)
    return out


def collect(tree, L, fam_of_tip):
    """Every eligible fixation: its site and effect (parent's view and two-ended), whether it is confident, its
    majority family of descendants, and what it closes and opens at the sites it leaves unchanged."""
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
        r_, s = int(R[p, j]), int(R[c, j])
        U, closed_at, opened_at, size, shift = fixation_stats(G[p], G[c], R[p], R[c], L.conf)
        lo_c, hi_c = tip_rows(c)
        lo_p, hi_p = tip_rows(p)
        desc = RT[lo_c:hi_c, j]
        desc = desc[desc != GAP]
        sis = np.r_[RT[lo_p:lo_c, j], RT[hi_c:hi_p, j]]
        sis = sis[sis != GAP]
        f_desc = float((desc == s).mean()) if desc.size else math.nan
        f_sis = float((sis == r_).mean()) if sis.size else math.nan
        sup = tree.support[c]
        confident = bool(f_desc >= CONF_TIP and f_sis >= CONF_TIP and (np.isnan(sup) or sup >= CONF_SUPPORT))
        fams = tip_fam[lo_c:hi_c]
        fams = fams[fams >= 0]
        family = fam_names[int(np.bincount(fams).argmax())] if fams.size else f"?{tree.name[c]}"
        out.append({"child": c, "col": j, "to": AA[s], "effect": float(G[p, j, s]),
                    "two_ended": branch_delta(G[p], G[c], R[p], R[c]), "confident": confident, "family": family,
                    "sites": U, "closed_at": closed_at, "opened_at": opened_at, "shift": shift,
                    "closed": int(closed_at.sum()), "opened": int(opened_at.sum()), "size": size})
    return out


# ---------------------------------------------------------------------------- the panels

def panel_contour(tips_row, X):
    """A: running quantiles of every observed tip's altitude, in tree order."""
    D = X["D"][tips_row]
    half = WINDOW // 2
    pos = np.arange(0, D.size, STEP)
    q = np.array([np.percentile(D[max(0, p - half):p + half + 1], QUANTILES) for p in pos])
    return {"tips": int(D.size), "window": WINDOW, "x": pos.tolist(),
            "q": {str(k): [r(v, 2) for v in q[:, i]] for i, k in enumerate(QUANTILES)},
            "median": r(np.median(D), 2), "iqr": [r(np.percentile(D, 25), 2), r(np.percentile(D, 75), 2)]}


def panel_anatomy(tips_row, X, conf, refnum):
    """B: the share of tips off peak at each site and the mean deficit when off; per tip, sites at and off peak, the
    deficit bins and where the allowed mutations sit."""
    g, off, has = X["g"][tips_row], X["off"][tips_row], X["has"][tips_row]
    k, D = X["k"][tips_row], X["D"][tips_row]
    share = off.sum(0) / np.maximum(has.sum(0), 1)
    when_off = np.where(off.sum(0) > 0, np.where(off, g, 0).sum(0) / np.maximum(off.sum(0), 1), np.nan)
    pooled = g[off]
    bins = []
    for lo, hi in DEFICIT_BINS:
        m = (g > lo + (TINY if lo == 0 else 0)) & (np.ones_like(g, bool) if hi is None else g <= hi) & off
        bins.append({"lo": lo, "hi": hi, "sites": r(m.sum(1).mean(), 2), "gamma": r(np.where(m, g, 0).sum(1).mean(), 2)})
    n_sites = has.sum(1)
    return {
        "sites": [{"col": int(c), "residue": refnum[c], "share_off": r(share[i], 4), "deficit_when_off": r(when_off[i], 3)}
                  for i, c in enumerate(conf)],
        "per_tip": {"sites": r(np.median(n_sites), 1), "at_peak": r(np.median(n_sites - k), 1),
                    "at_peak_mean": r((n_sites - k).mean(), 2), "off": r(np.median(k), 1), "off_mean": r(k.mean(), 2),
                    "off_iqr": [r(np.percentile(k, 25), 1), r(np.percentile(k, 75), 1)],
                    "altitude": r(np.median(D), 2), "altitude_mean": r(D.mean(), 2),
                    "deficit_per_off_site": {"mean": r(pooled.mean(), 3), "median": r(np.median(pooled), 3)},
                    "bins": bins},
        "available": {"uphill": r(np.median(X["uphill"][tips_row]), 1),
                      "sideways_at_off_peak": r(X["side_off"][tips_row].mean(), 2),
                      "sideways_at_peak": r(X["side_peak"][tips_row].mean(), 2),
                      "allowed": r(np.median(X["uphill"][tips_row] + X["side_off"][tips_row] + X["side_peak"][tips_row]), 1)},
    }


def panel_summary(tips_row, X, ranks_tips):
    """C: each tip's altitude split into how many sites are off peak (k) and their mean gap (D / k), so altitude =
    count x gap; the tips' density, and GTDB families (>= 30 tips) as means, with the gap a ratio of means so each family
    sits on the contour of its mean altitude."""
    k, D = X["k"][tips_row].astype(float), X["D"][tips_row]
    off = k > 0
    gap = np.where(off, D / np.maximum(k, 1), np.nan)
    lo, hi, step = SUMMARY_GAP
    gi = np.clip(np.floor((np.nan_to_num(gap) - lo) / step), 0,
                 round((hi - lo) / step) - 1).astype(int)
    kk = np.minimum(k, SUMMARY_K).astype(int)
    cells = {}
    for a, b in zip(kk[off], gi[off]):
        cells[(a, b)] = cells.get((a, b), 0) + 1
    groups = {}
    for i, rk in enumerate(ranks_tips):
        if rk and rk.get("f"):
            groups.setdefault((rk.get("o"), rk["f"]), []).append(i)
    fams = [{"order": o, "family": f, "tips": len(ix), "k": float(k[ix].mean()), "D": float(D[ix].mean()),
             "gap": float(D[ix].mean() / k[ix].mean())}
            for (o, f), ix in groups.items() if len(ix) >= TAXON_MIN]
    fk = np.array([f["k"] for f in fams]); fg = np.array([f["gap"] for f in fams])
    return {"tips": int(k.size), "k_median": float(np.median(k)), "k_mean": float(k.mean()),
            "spearman_k_gap": float(spearmanr(k[off], gap[off])[0]),
            "families_range": {"k": [float(fk.min()), float(fk.max())], "gap": [float(fg.min()), float(fg.max())],
                               "cv_k": float(fk.std() / fk.mean()), "cv_gap": float(fg.std() / fg.mean())},
            "gap_mean": float(D.mean() / k.mean()), "gap_median": float(np.nanmedian(gap)),
            "D_median": float(np.median(D)), "D_mean": float(D.mean()),
            "density": {"gap_step": step, "cells": [[a, round(lo + b * step, 2), c] for (a, b), c in sorted(cells.items())]},
            "families": sorted(fams, key=lambda d: d["D"])}


def panel_balance(tips_row, X, fam_tips, rng):
    """Not drawn: the share of tips with a site off its best against the gap between its best and second-best
    residue, observed (family bootstrap) and expected."""
    gap, off, has, p_off = X["gap"][tips_row], X["off"][tips_row], X["has"][tips_row], X["p_off"][tips_row]
    edges = np.array(GAP_EDGES)
    bi = np.where(has, np.clip(np.digitize(gap, edges[1:-1]), 0, edges.size - 2), -1)
    rows = []
    for b in range(edges.size - 1):
        m = bi == b
        num, den = (off & m).sum(1).astype(float), m.sum(1).astype(float)
        keep = den > 0
        obs = boot_ratio(num[keep], den[keep], [fam_tips[i] for i in np.flatnonzero(keep)], rng)
        rows.append({"lo": r(edges[b], 2), "hi": r(edges[b + 1], 2) if np.isfinite(edges[b + 1]) else None,
                     "gap": r(np.median(gap[m]), 3), "pairs": int(m.sum()), "observed": tri(obs, 4),
                     "expected": r(p_off[m].mean(), 4)})
    return {"bins": rows}


def panel_steps(fx_c, X, posN, conf_pos, L, tree, rng):
    """Not drawn: fixations at confident columns by the state of their site in the parent (at its peak or off peak),
    the per-site rate, and the share of steps that go up from each state."""
    eff = np.array([f["effect"] for f in fx_c]); two = np.array([f["two_ended"] for f in fx_c])
    fam = [f["family"] for f in fx_c]
    par = np.array([tree.parent[f["child"]] for f in fx_c])
    jj = np.array([conf_pos[f["col"]] for f in fx_c])
    gpar = X["g"][[posN[p] for p in par], jj]
    off = gpar > TINY
    to_best = np.array([np.nanargmax(L.G[p, f["col"]]) == AA_IDX[f["to"]] for p, f in zip(par, fx_c)])
    f_off = np.array([X["k"][posN[p]] / X["has"][posN[p]].sum() for p in par])
    sub = lambda m: [fam[i] for i in np.flatnonzero(m)]
    share_off = boot_mean(off.astype(float), fam, rng)
    out = {"fixations": int(eff.size), "share_off": tri(share_off, 4), "sites_off_in_parents": r(f_off.mean(), 4),
           "rate_ratio": r((share_off[0] / f_off.mean()) / ((1 - share_off[0]) / (1 - f_off.mean())), 2)}
    for s, m in (("peak", ~off), ("off", off)):
        out[s] = {"fixations": int(m.sum()), "mean_effect": r(eff[m].mean(), 3),
                  "up": tri(boot_mean((eff[m] > 0).astype(float), sub(m), rng), 4),
                  "up_two_ended": tri(boot_mean((two[m] > 0).astype(float), sub(m), rng), 4)}
    out["off"]["to_best"] = tri(boot_mean(to_best[off].astype(float), sub(off), rng), 4)
    return out


def panel_footprint(fx_m, dist3, mapped, rng):
    """E: closings and openings per unchanged site, per fixation, by 3D distance from the fixed site; null from a random
    other mapped site. Fixations whose site is resolved in the structure."""
    mapped_cols = np.flatnonzero(mapped)
    n = {k: np.zeros((len(fx_m), 3)) for k in ("sites", "closed", "opened", "nsites", "nclosed", "nopened")}
    fam = [f["family"] for f in fx_m]
    for i, f in enumerate(fx_m):
        U, j = f["sites"], f["col"]
        jr = int(rng.choice(mapped_cols[mapped_cols != j]))
        for key, cls in (("", distance_class(dist3[U, j])), ("n", distance_class(dist3[U, jr]))):
            for b in range(3):
                m = cls == b
                n[key + "sites"][i, b] = m.sum()
                n[key + "closed"][i, b] = f["closed_at"][m].sum()
                n[key + "opened"][i, b] = f["opened_at"][m].sum()
    classes = []
    for b in range(3):
        row = {"label": D3_LABELS[b], "sites_per_fixation": r(n["sites"][:, b].mean(), 2)}
        for key in ("closed", "opened"):
            row[key] = tri(boot_ratio(n[key][:, b], n["sites"][:, b], fam, rng), 5)
            row["null_" + key] = tri(boot_ratio(n["n" + key][:, b], n["nsites"][:, b], fam, rng), 5)
        classes.append(row)
    return {"fixations": len(fx_m), "classes": classes,
            "closed": tri(boot_mean([f["closed"] for f in fx_m], fam, rng), 3),
            "opened": tri(boot_mean([f["opened"] for f in fx_m], fam, rng), 3)}


def coupling_matrix(fx_c, conf_pos, C):
    """Mean site shift that fixations at j cause at i (sites with >= MIN_FIX fixations, pairs with >= MIN_PAIR),
    symmetrized, and its APC."""
    S, N = np.zeros((C, C)), np.zeros((C, C))
    nfix = np.zeros(C, int)
    for f in fx_c:
        j = conf_pos[f["col"]]
        ii = np.array([conf_pos[c] for c in f["sites"]])
        S[j, ii] += f["shift"]
        N[j, ii] += 1
        nfix[j] += 1
    M = np.where(N >= MIN_PAIR, S / np.maximum(N, 1), np.nan)
    M[nfix < MIN_FIX, :] = np.nan
    Ms = np.where(np.isnan(M), M.T, np.where(np.isnan(M.T), M, (M + M.T) / 2))
    np.fill_diagonal(Ms, np.nan)
    return Ms, apc(Ms), nfix


def panel_coupling(fx_c, conf, conf_pos, dist3, refnum):
    """F: the coupling map (upper), the 8FR8 distances under 8 A (lower), the top 25 long-range couplings, and the
    precision of the top 10, 25, 50 and 100 against the base rate of contacts."""
    C = conf.size
    M, A, nfix = coupling_matrix(fx_c, conf_pos, C)
    d3 = dist3[np.ix_(conf, conf)]
    rn = np.array([np.nan if refnum[c] is None else refnum[c] for c in conf], float)
    sep = np.abs(rn[:, None] - rn[None, :])
    iu = np.triu_indices(C, 1)
    x, d, s = A[iu], d3[iu], sep[iu]
    ok = np.isfinite(x) & np.isfinite(d) & (s >= LONG_RANGE)
    order = np.argsort(-x[ok])
    prec = {"pairs": int(ok.sum()), "base": r(np.mean(d[ok] < D3_CLASSES[0]), 4),
            "top": {str(k): r(np.mean(d[ok][order[:k]] < D3_CLASSES[0]), 3) for k in TOP}}
    top = [{"i": int(iu[0][ok][k]), "j": int(iu[1][ok][k]), "coupling": r(x[ok][k], 3),
            "distance": r(d[ok][k], 2), "contact": bool(d[ok][k] < D3_CLASSES[0])} for k in order[:25]]
    upper = [[int(i), int(j), r(A[i, j], 3)] for i, j in zip(*iu) if np.isfinite(A[i, j])]
    lower = [[int(i), int(j), r(d3[i, j], 1)] for i, j in zip(*iu) if np.isfinite(d3[i, j]) and d3[i, j] < CONTACT_DRAW]
    near = np.isfinite(M) & np.isfinite(d3)
    return {"sites": [{"col": int(c), "residue": refnum[c], "fixations": int(nfix[i])} for i, c in enumerate(conf)],
            "sites_with_fixations": int((nfix >= MIN_FIX).sum()), "pairs": int(np.isfinite(M[iu]).sum()),
            "pairs_total": int(iu[0].size), "upper": upper, "lower": lower, "top": top, "precision": prec,
            "mean_shift": {"contact": r(np.nanmean(M[near & (d3 < 5)]), 3), "5-10": r(np.nanmean(M[near & (d3 >= 5) & (d3 < 10)]), 3),
                           "10+": r(np.nanmean(M[near & (d3 >= 10)]), 3)}}


def panel_turnover(fx, rng):
    """D: how many of the allowed mutations at the sites a fixation leaves unchanged it closes and opens: the shares of
    fixations closing and opening k (0..8+), the geometric at the pooled mean (with its fit against a Poisson), the
    means, and the allowed set."""
    from scipy import stats
    fam = [f["family"] for f in fx]
    cl = np.array([f["closed"] for f in fx])
    op = np.array([f["opened"] for f in fx])
    size = np.array([f["size"] for f in fx])
    x = np.r_[cl, op]
    m = float(x.mean())
    p = 1.0 / (1.0 + m)
    obs = np.array([np.sum(x == k) for k in range(6)] + [np.sum(x >= 6)])

    def chi2(probs):
        exp = len(x) * np.asarray(probs)
        return float(((obs - exp) ** 2 / exp).sum())
    return {"fixations": len(fx),
            "hist": {k: (np.bincount(np.minimum(v, HIST), minlength=HIST + 1) / len(v)).tolist()
                     for k, v in (("closed", cl), ("opened", op))},
            "geometric": [p * (1 - p) ** k for k in range(HIST)] + [(1 - p) ** HIST], "pooled_mean": m,
            "variance_to_mean": float(x.var(ddof=1) / m),
            "chi2_5df": {"poisson": chi2([stats.poisson.pmf(k, m) for k in range(6)] + [stats.poisson.sf(5, m)]),
                         "geometric": chi2([p * (1 - p) ** k for k in range(6)] + [(1 - p) ** 6])},
            "closed": boot_mean(cl, fam, rng), "opened": boot_mean(op, fam, rng),
            "no_change": float(np.mean((cl == 0) & (op == 0))),
            "allowed": {"mean": float(size.mean()), "median": float(np.median(size))}}


def caveats(tree, L, X, nodes, tips, ranks, conf):
    """Not drawn: altitude by the length of a tip's own branch and by an ancestor's height above its tips, and the
    genera with the lowest and highest altitude."""
    R = L.R
    sub = np.zeros(tree.N, int)
    for c in range(1, tree.N):
        a, b = R[c, conf], R[tree.parent[c], conf]
        sub[c] = int(((a != GAP) & (b != GAP) & (a != b)).sum())
    cum = np.zeros(tree.N, int)
    for c in range(1, tree.N):
        cum[c] = cum[tree.parent[c]] + sub[c]
    end = np.asarray(tree.end)
    leaf = tree.is_leaf
    csum = np.r_[0, np.cumsum(np.where(leaf, cum, 0))]
    cnt = np.r_[0, np.cumsum(leaf)]
    idx = np.arange(tree.N)
    height = (csum[end] - csum[idx]) / np.maximum(cnt[end] - cnt[idx], 1) - cum
    D = np.full(tree.N, np.nan)
    D[nodes] = X["D"]
    tip_rows = []
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, None)):
        m = np.zeros(tree.N, bool)
        m[tips] = True
        m &= (sub >= lo) & (True if hi is None else sub < hi)
        tip_rows.append({"lo": lo, "hi": hi, "tips": int(m.sum()), "altitude": r(np.nanmedian(D[m]), 2)})
    internal = L.eligible & ~leaf
    anc_rows = []
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, None)):
        m = internal & (height >= lo) & (True if hi is None else height < hi)
        anc_rows.append({"lo": lo, "hi": hi, "nodes": int(m.sum()), "altitude": r(np.nanmedian(D[m]), 2)})
    genera = {}
    for n in tips:
        rk = ranks[n]
        if rk and rk.get("g"):
            genera.setdefault((rk.get("o"), rk["g"]), []).append(n)
    g_rows = sorted(({"order": o, "genus": g, "tips": len(v), "altitude": r(np.nanmedian(D[v]), 2)}
                     for (o, g), v in genera.items() if len(v) >= GENUS_MIN), key=lambda d: d["altitude"])
    return {"tips_by_own_branch": tip_rows, "ancestors_by_height": anc_rows, "genera": len(g_rows),
            "genera_highest": g_rows[:5], "genera_lowest": g_rows[::-1][:5],
            "internal_altitude": r(np.nanmedian(D[internal]), 2)}


def drift_selection(L, tree, tips, tips_row, X, conf, prior, rng):
    """Not drawn (the README plot): why tips sit about 25 gamma below a peak that is itself the single most probable
    genotype. Under drift-selection balance the altitude D has probability ~ (number of genotypes at D) x e^-D: the
    count rises with D and each genotype's weight falls. For the tip whose own expected altitude is the median, the
    exact distribution of altitude; per 1-gamma bin, its share, the log genotype count and log weight (relative to the
    peak's bin) and the count's slope. For every tip, the probability of sitting at its own peak, the entropy of its
    stationary distribution, and DRAWS stationary draws each, against the observed altitudes."""
    ED, Ek = X["ED"]["gc"][tips_row], X["Ek"]["gc"][tips_row]
    D_obs, k_obs = X["D"][tips_row], X["k"][tips_row]
    log_peak, H, draws_D, draws_k = [], [], [], []
    for chunk in np.array_split(np.arange(tips.size), max(1, tips.size // 1000)):
        G = L.G[tips[chunk]][:, conf, :].astype(float)
        has = ~np.isnan(G[..., 0])
        G0 = np.where(has[..., None], G, 0.0)
        w, cost = site_weights(G0, prior)
        cost = np.where(has[..., None], cost, 0.0)
        pb = np.take_along_axis(w, np.argmax(G0, -1)[..., None], -1)[..., 0]
        log_peak.append(np.where(has, np.log(pb), 0).sum(1))
        H.append(np.where(has, -(w * np.log(np.clip(w, 1e-300, None))).sum(-1), 0).sum(1))
        cum = w.cumsum(-1)
        dD, dk = [], []
        for _ in range(DRAWS):
            pick = (rng.random(cum.shape[:2] + (1,)) > cum).sum(-1).clip(0, 19)
            c = np.take_along_axis(cost, pick[..., None], -1)[..., 0]
            dD.append(c.sum(1))
            dk.append((c > TINY).sum(1))
        draws_D.append(np.stack(dD, 1))
        draws_k.append(np.stack(dk, 1))
    log_peak, H = np.concatenate(log_peak), np.concatenate(H)
    draws_D, draws_k = np.concatenate(draws_D), np.concatenate(draws_k)

    # the worked tip: its own expected altitude is the median
    t = int(np.argmin(np.abs(ED - np.median(ED))))
    G = L.G[tips[t]][conf].astype(float)
    G = G[~np.isnan(G[:, 0])]
    w, cost = site_weights(G, prior)
    P = altitude_distribution(w, cost)
    grid = np.arange(P.size) * GRID
    edges = np.arange(0, ALT_BINS + 1, 1.0)
    mids = edges[:-1] + 0.5
    bi = np.digitize(grid, edges) - 1
    ok = (bi >= 0) & (bi < ALT_BINS)
    share = np.bincount(bi[ok], P[ok], ALT_BINS)
    # prior-weighted genotypes per bin ~ P(D) e^D, relative to the peak's bin (shifted by half the range against overflow)
    log_count = np.log(np.bincount(bi[ok], P[ok] * np.exp(grid[ok] - ALT_BINS / 2), ALT_BINS)) + ALT_BINS / 2
    log_count -= log_count[0]
    log_weight = -(mids - mids[0])
    slope = np.gradient(log_count, mids)
    mode = int(np.argmax(share))
    curvature = float(np.gradient(slope, mids)[mode])
    mean = float((P * grid).sum())
    hist = lambda v: (np.histogram(v, edges)[0] / v.size).tolist()
    return {
        "worked_tip": {"tip": tree.name[tips[t]], "expected": r(ED[t], 2), "expected_off": r(Ek[t], 2),
                       "observed": r(D_obs[t], 2), "off": int(k_obs[t]), "log_p_peak": r(log_peak[t], 2),
                       "entropy": r(H[t], 2), "mean": r(mean, 2), "sd": r(np.sqrt((P * grid ** 2).sum() - mean ** 2), 2),
                       "mode": float(mids[mode]), "curvature": r(curvature, 4),
                       "sd_from_curvature": r(1 / np.sqrt(-curvature), 2),
                       "slope": {"0.5": r(slope[0], 3), "10.5": r(slope[10], 3), "mode": r(slope[mode], 3),
                                 "40.5": r(slope[40], 3)},
                       "log10_genotypes_at_mode": r(log_count[mode] / math.log(10), 2),
                       "log10_weight_at_mode": r(log_weight[mode] / math.log(10), 2)},
        "bins": {"mids": mids.tolist(), "share": [r(v, 6) for v in share], "log_genotypes": [r(v, 4) for v in log_count],
                 "log_weight": log_weight.tolist(), "slope": [r(v, 4) for v in slope]},
        "tips": {"tips": int(tips.size), "log_p_peak_median": r(np.median(log_peak), 2),
                 "expected_at_peak": r(np.exp(log_peak).sum(), 3), "observed_at_peak": int((k_obs == 0).sum()),
                 "min_off": int(k_obs.min()), "entropy_median": r(np.median(H), 2), "draws_per_tip": DRAWS,
                 "hist_expected": [r(v, 5) for v in hist(draws_D.ravel())],
                 "hist_observed": [r(v, 5) for v in hist(D_obs)],
                 "below": {str(c): [r(np.mean(draws_D < c), 4), r(np.mean(D_obs < c), 4)] for c in (6, 10)},
                 "above": {"50": [r(np.mean(draws_D > 50), 4), r(np.mean(D_obs > 50), 4)]},
                 "spearman": {"altitude": r(spearmanr(ED, D_obs)[0], 3),
                              "altitude_draws": r(np.median([spearmanr(ED, draws_D[:, i])[0] for i in range(DRAWS)]), 3),
                              "off": r(spearmanr(Ek, k_obs)[0], 3),
                              "off_draws": r(np.median([spearmanr(Ek, draws_k[:, i])[0] for i in range(DRAWS)]), 3)}},
    }


# ---------------------------------------------------------------------------- run

def run(args):
    with open(args.auspice) as fh:
        tree = Tree(json.load(fh))
    L = Landscapes(args.dump, tree)
    conf = np.flatnonzero(L.conf)
    conf_pos = {c: i for i, c in enumerate(conf)}
    ranks = load_ranks(args.taxonomy, [g if leaf else None for g, leaf in zip(tree.genome, tree.is_leaf)])
    fam_of_tip = {n: (ranks[n] or {}).get("f") or None for n in range(tree.N) if tree.is_leaf[n]}
    letters, Dm, chain = structure_residues(args.structure)
    ref = [n for n in range(tree.N) if tree.is_leaf[n] and tree.genome[n] and args.structure_tip in tree.genome[n]]
    if not ref:
        raise ValueError(f"no tip with genome {args.structure_tip}")
    cols = structure_columns(letters, tree.res[ref[0]])
    dist3 = np.full((tree.n_cols, tree.n_cols), np.nan)
    dist3[np.ix_(cols, cols)] = Dm
    mapped = np.zeros(tree.n_cols, dtype=bool)
    mapped[cols] = True
    mapped &= L.conf
    rres = tree.res[ref[0]]
    refnum = {int(c): (int((rres[:c + 1] != GAP).sum()) if rres[c] != GAP else None) for c in range(tree.n_cols)}
    gc = tip_gc(args.dump, tree)
    priors = {"gc": codon_prior(gc), "degeneracy": codon_prior(None), "uniform": np.full(20, 0.05)}
    print(f"landscapes: {int(L.eligible.sum())} eligible nodes, {conf.size} confident columns; tips' GC {gc:.3f}; "
          f"structure: {len(letters)} residues of chain {chain}, {int(mapped.sum())} confident columns mapped through "
          f"{tree.name[ref[0]]}", file=sys.stderr, flush=True)

    nodes = np.flatnonzero(L.eligible)
    posN = {int(n): i for i, n in enumerate(nodes)}
    X = per_node(L, nodes, conf, priors)
    tips = np.flatnonzero(L.eligible & tree.is_leaf)                     # preorder: tree order
    tips_row = np.array([posN[int(n)] for n in tips])
    fam_tips = [fam_of_tip.get(int(n)) or f"?{tree.name[n]}" for n in tips]
    rng = np.random.default_rng(SEED)

    fx = collect(tree, L, fam_of_tip)
    out = {"_meta": {"dump": str(args.dump), "auspice": str(args.auspice), "kappa": L.kappa, "seed": SEED,
                     "n_boot": N_BOOT, "confident_columns": int(conf.size), "tips_gc": r(gc, 4),
                     "structure": {"chain": chain, "resolved": len(letters), "mapped_columns": int(mapped.sum()),
                                   "reference_tip": tree.name[ref[0]]},
                     "summit": "the best residue at every confident site in the node's own landscape (additive)",
                     "expectation": "Sella-Hirsh, per site P(v) ~ pi(v) exp(gamma(v)); pi from a codon model at the tips' GC"}}
    out["contour"] = panel_contour(tips_row, X)
    out["contour"]["expected"] = {"mean": r(np.median(X["ED"]["gc"][tips_row]), 2),
                                  "sd": r(np.sqrt(np.median(X["VD"]["gc"][tips_row])), 2),
                                  "off": r(np.median(X["Ek"]["gc"][tips_row]), 2)}
    out["anatomy"] = panel_anatomy(tips_row, X, conf, refnum)
    out["summary"] = panel_summary(tips_row, X, [ranks[n] for n in tips])
    out["summary"]["expected"] = {"k": out["contour"]["expected"]["off"], "D": out["contour"]["expected"]["mean"],
                                  "gap": r(out["contour"]["expected"]["mean"] / out["contour"]["expected"]["off"], 3)}
    # one generator for the bootstraps, in this order: balance, each fixation set's steps and footprint, turnover
    out["balance"] = panel_balance(tips_row, X, fam_tips, rng)
    sets = {}
    for name, sel in (("all", fx), ("confident", [f for f in fx if f["confident"]])):
        fx_c = [f for f in sel if f["col"] in conf_pos]
        fx_m = [f for f in sel if mapped[f["col"]]]
        sets[name] = {"fixations": len(sel), "at_confident_columns": len(fx_c),
                      "steps": panel_steps(fx_c, X, posN, conf_pos, L, tree, rng),
                      "footprint": panel_footprint(fx_m, dist3, mapped, rng),
                      "coupling": panel_coupling(fx_c, conf, conf_pos, dist3, refnum)}
    out["primary"] = "all"
    out["steps"], out["footprint"], out["coupling"] = (sets["all"][k] for k in ("steps", "footprint", "coupling"))
    out["steps"]["outside_confident_columns"] = sets["all"]["fixations"] - sets["all"]["at_confident_columns"]
    out["turnover"] = panel_turnover(fx, rng)
    out["robustness"] = {
        "expected_altitude_by_prior": {p: r(np.median(X["ED"][p][tips_row]), 2) for p in priors},
        "expected_off_by_prior": {p: r(np.median(X["Ek"][p][tips_row]), 2) for p in priors},
        "confident": {"fixations": sets["confident"]["fixations"],
                      "share_off": sets["confident"]["steps"]["share_off"],
                      "up_from_off": sets["confident"]["steps"]["off"]["up"],
                      "footprint_contact": {k: sets["confident"]["footprint"]["classes"][0][k] for k in ("closed", "opened")},
                      "coupling_precision": sets["confident"]["coupling"]["precision"]}}
    out["caveats"] = caveats(tree, L, X, nodes, tips, ranks, conf)
    out["drift_selection"] = drift_selection(L, tree, tips, tips_row, X, conf, priors["gc"],
                                             np.random.default_rng(SEED + 1))

    a, s, e, c = out["anatomy"]["per_tip"], out["steps"], out["footprint"], out["coupling"]
    print(f"A/B {out['contour']['tips']} tips: altitude {a['altitude']} (expected {out['contour']['expected']['mean']} "
          f"± {out['contour']['expected']['sd']}); {a['at_peak']} at peak, {a['off']} off "
          f"(expected {out['contour']['expected']['off']}), {a['deficit_per_off_site']['mean']} each; available "
          f"{out['anatomy']['available']}", file=sys.stderr)
    t = out["turnover"]
    print(f"D {t['fixations']} fixations: closed {t['closed'][0]:.2f} [{t['closed'][1]:.2f},{t['closed'][2]:.2f}] "
          f"opened {t['opened'][0]:.2f} [{t['opened'][1]:.2f},{t['opened'][2]:.2f}] of {t['allowed']['mean']:.1f} allowed "
          f"(median {t['allowed']['median']:.0f}); none {t['no_change']:.2f}; geometric mean {t['pooled_mean']:.3f} "
          f"(chi2 {t['chi2_5df']['geometric']:.1f} vs Poisson {t['chi2_5df']['poisson']:.0f})", file=sys.stderr)
    print(f"E {e['fixations']} fixations: closed {e['closed'][0]:.2f} opened {e['opened'][0]:.2f} per fixation; per site " +
          "; ".join(f"{k['label']}: closed {k['closed'][0]:.4f} opened {k['opened'][0]:.4f} (null {k['null_closed'][0]:.4f}/"
                    f"{k['null_opened'][0]:.4f})" for k in e["classes"]), file=sys.stderr)
    print(f"F {c['sites_with_fixations']} sites, {c['pairs']}/{c['pairs_total']} pairs; precision {c['precision']}; "
          f"mean shift {c['mean_shift']}", file=sys.stderr)
    print(f"balance: " + ", ".join(f"{b['gap']}: {b['observed'][0]:.2f}/{b['expected']:.2f}" for b in out["balance"]["bins"]),
          file=sys.stderr)
    print(f"steps: {s['fixations']} fixations at confident columns ({s['outside_confident_columns']} outside): "
          f"{s['share_off'][0]:.2f} [{s['share_off'][1]:.2f},{s['share_off'][2]:.2f}] at off-peak sites "
          f"({s['sites_off_in_parents']:.3f} of sites; rate ratio {s['rate_ratio']}); up from off {s['off']['up'][0]:.2f} "
          f"(two-ended {s['off']['up_two_ended'][0]:.2f}), to best {s['off']['to_best'][0]:.2f}; up from peak "
          f"{s['peak']['up'][0]:.2f} (two-ended {s['peak']['up_two_ended'][0]:.2f})", file=sys.stderr)
    print(f"robustness {out['robustness']['expected_altitude_by_prior']}; confident: share off "
          f"{out['robustness']['confident']['share_off'][0]:.2f}, coupling top-25 "
          f"{out['robustness']['confident']['coupling_precision']['top']['25']}", file=sys.stderr)
    w, ts = out["drift_selection"]["worked_tip"], out["drift_selection"]["tips"]
    print(f"drift-selection, worked tip {w['tip']}: mean {w['mean']} sd {w['sd']}, mode {w['mode']}; slope {w['slope']}; "
          f"sd from curvature {w['sd_from_curvature']}; log P(peak) {w['log_p_peak']}, entropy {w['entropy']}; "
          f"all tips: {ts['expected_at_peak']} expected at their peak, {ts['observed_at_peak']} observed (min off "
          f"{ts['min_off']}); below 6 / 10, above 50: {ts['below']} {ts['above']}; spearman {ts['spearman']}",
          file=sys.stderr)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(clean(out), fh, separators=(",", ":"), ensure_ascii=False)
    print(f"WROTE {args.out}", file=sys.stderr)


# ---------------------------------------------------------------------------- plot (README)

def plot(args):
    """Three panels sharing the altitude axis: the genotype count and each genotype's fitness weight (log10, relative
    to the peak), their slopes per gamma, and the resulting distribution of altitude on a linear scale (the worked
    tip, every tip's own landscape, and the observed tips)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(ROOT / "scripts"))
    import palette as pal

    ds = json.loads(pathlib.Path(args.seam).read_text())["drift_selection"]
    b, w, ts = ds["bins"], ds["worked_tip"], ds["tips"]
    mids = np.array(b["mids"])
    count, weight = np.array(b["log_genotypes"]), np.array(b["log_weight"])
    slope, mode = np.array(b["slope"]), w["mode"]
    ln10 = math.log(10)
    XMAX = 75

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(6.2, 9.0), sharex=True, gridspec_kw={"height_ratios": [1.1, 0.8, 1]})
    a1.plot(mids, count / ln10, color=pal.GREEN, lw=2, label="genotypes at this altitude (how many)")
    a1.plot(mids, weight / ln10, color=pal.PURPLE, lw=2, label="fitness weight of each, $e^{-D}$ (how probable)")
    a1.axhline(0, color=pal.GRAY["line"], lw=1, zorder=0)
    a1.set_ylabel("log$_{10}$, relative to the peak")
    a1.legend(frameon=False, fontsize=9, loc="lower left")
    shown = mids <= XMAX
    a1.set_ylim(weight[shown].min() / ln10 - 3, count[shown].max() / ln10 + 3)
    # per gamma of altitude, genotypes multiply by e^slope while each one's weight falls by e^-1
    a2.plot(mids[1:], slope[1:], color=pal.GREEN, lw=2, label="genotypes multiply, per γ (slope of green, ln)")
    a2.axhline(1, color=pal.PURPLE, lw=2, label="each genotype's weight falls, per γ (always 1)")
    a2.fill_between(mids[1:], slope[1:], 1, where=slope[1:] > 1, color=pal.GREEN, alpha=0.12, lw=0)
    a2.fill_between(mids[1:], slope[1:], 1, where=slope[1:] < 1, color=pal.PURPLE, alpha=0.12, lw=0)
    a2.text(5.5, 2.5, "above 1: more genotypes\ngained than weight lost\n(drift wins)", fontsize=8.5,
            color=pal.stroke_of(pal.GREEN), va="center")
    a2.text(31, 0.45, "below 1: more weight lost than\ngenotypes gained (selection wins)", fontsize=8.5,
            color=pal.PURPLE, va="center")
    a2.set_ylabel("rate per γ (natural log)")
    a2.set_ylim(0.15, slope[1:].max() + 0.2)
    a2.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, 0.66))
    a3.bar(mids, ts["hist_observed"], width=1.0, color=pal.BLUE, alpha=0.35, label="observed tips")
    a3.plot(mids, ts["hist_expected"], color=pal.GRAY["muted"], lw=1.8, ls=(0, (4, 3)),
            label="drift–selection, every tip's own landscape")
    a3.plot(mids, b["share"], color=pal.BLUE, lw=2.2, label="drift–selection, one tip's landscape\n(green × purple)")
    a3.set_ylabel("share of tips per γ (linear scale)")
    a3.set_xlabel("γ below the peak (altitude D)")
    a3.legend(frameon=False, fontsize=9, loc="upper right")
    a3.set_xlim(0, XMAX)
    for ax in (a1, a2, a3):
        ax.axvline(mode, color=pal.GRAY["gray"], lw=1, ls=(0, (4, 3)), zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"WROTE {args.out}", file=sys.stderr)


# ---------------------------------------------------------------------------- self-test

def self_test():
    rng = np.random.default_rng(1)
    # a toy node: site 0 at its peak, site 1 off by 2, site 2 off by 1.5 (two better residues)
    G = np.full((3, 20), -5.0)
    G[:, 0] = 0.0                                          # the residue carried
    G[1, 3] = 2.0
    G[2, 4], G[2, 5] = 0.5, 1.5
    g = G.max(-1)
    assert np.allclose(g, [0, 2, 1.5]) and (g > TINY).sum() == 2 and np.isclose(g.sum(), 3.5)
    # two residues, the one carried best by c, uniform prior: E = c e^-c / (1 + e^-c)
    c = 1.7
    G2 = np.full(20, -50.0)                                # the other residues effectively impossible
    G2[0], G2[1] = 0.0, -c
    m, v, p_off, gap = stationary(G2[None], np.full(20, 0.05))
    p = np.exp(-c) / (1 + np.exp(-c))
    assert np.isclose(m[0], c * p) and np.isclose(p_off[0], p) and np.isclose(v[0], c * c * p * (1 - p)) and np.isclose(gap[0], c)
    # a prior favoring the costly residue raises its share: P ~ prior * exp(gamma)
    pri = np.full(20, 0.01); pri[1] = 0.5
    assert stationary(G2[None], pri / pri.sum())[2][0] > p
    # the codon priors sum to one; degeneracy gives Leu 6 of 61 sense codons
    assert np.isclose(codon_prior(0.7).sum(), 1) and np.isclose(codon_prior()[AA_IDX["L"]], 6 / 61)
    # the altitude convolution matches enumeration over two sites with costs on the grid
    G3 = -np.round(rng.uniform(0, 3, (2, 20)) / 0.25) * 0.25
    w3, cost3 = site_weights(G3, codon_prior(0.6))
    assert np.allclose(w3.sum(-1), 1)
    P = altitude_distribution(w3, cost3, step=0.25, top=20.0)
    brute = np.zeros_like(P)
    for a in range(20):
        for b in range(20):
            brute[int(round((cost3[0, a] + cost3[1, b]) / 0.25))] += w3[0, a] * w3[1, b]
    assert np.allclose(P, brute) and np.isclose(P.sum(), 1)

    # fixation statistics on a landscape F = sum_i h_i(x_i) + J * [x_0 = 5][x_1 = v] (a planted coupling)
    C = 10
    h = rng.normal(-3, 2, (C, 20))

    def land(x, J=None):
        def F(y):
            f = h[np.arange(C), y].sum()
            if J is not None:
                f += J[y[1]] * (y[0] == 5)
            return f
        base = F(x)
        out = np.zeros((C, 20))
        for i in range(C):
            for v_ in range(20):
                y = x.copy()
                y[i] = v_
                out[i, v_] = F(y) - base
        return out

    par = rng.integers(0, 20, C)
    par[0] = 3
    chi = par.copy()
    chi[0] = 5                                             # the fixation: column 0, 3 -> 5
    conf = np.ones(C, dtype=bool)
    # additive: nothing at the unchanged sites shifts, closes or opens
    U, closed_at, opened_at, size, shift = fixation_stats(land(par), land(chi), par, chi, conf)
    assert list(U) == list(range(1, C)) and closed_at.sum() == opened_at.sum() == 0 and np.allclose(shift, 0)
    # the planted coupling: only column 1 shifts, and the planted mutations close and open there
    J = np.zeros(20)
    J[7], J[8] = 4.0, -4.0                                 # with 5 at column 0, 7 at column 1 gains, 8 loses
    if par[1] in (7, 8):
        par[1] = chi[1] = 2
    h[1, 7] = h[1, par[1]] - 2.5                           # 7: not allowed before (-2.5), allowed after (+1.5)
    h[1, 8] = h[1, par[1]] + 0.5                           # 8: allowed before (+0.5), not after (-3.5)
    U, closed_at, opened_at, size, shift = fixation_stats(land(par, J), land(chi, J), par, chi, conf)
    assert closed_at.sum() == 1 and opened_at.sum() == 1 and closed_at[0] == 1 and opened_at[0] == 1
    assert shift[0] > 0 and np.allclose(shift[1:], 0)

    # APC: a background with site-specific means and one planted pair, which ranks first after correction
    n = 12
    a = rng.uniform(0.5, 2.0, n)
    M = np.outer(a, a) * 0.1 + rng.normal(0, 0.002, (n, n))
    M = (M + M.T) / 2
    M[2, 9] = M[9, 2] = M[2, 9] + 0.3
    np.fill_diagonal(M, np.nan)
    A = apc(M)
    iu = np.triu_indices(n, 1)
    assert (iu[0][np.nanargmax(A[iu])], iu[1][np.nanargmax(A[iu])]) == (2, 9)
    # the structure mapping round-trips through a tip containing the resolved sequence, and fails otherwise
    row = np.array([GAP, AA_IDX["M"], AA_IDX["K"], GAP, AA_IDX["V"], AA_IDX["L"], AA_IDX["S"]])
    assert list(structure_columns("KVL", row)) == [2, 4, 5]
    try:
        structure_columns("KLV", row)
        raise AssertionError("an absent sequence should fail")
    except ValueError:
        pass
    # distance classes, and the bootstrap of a pooled ratio
    assert distance_class([1.0, 5.0, 9.9, 10.0, np.nan]).tolist() == [0, 1, 1, 2, -1]
    m, lo, hi = boot_ratio(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]), ["a", "b", "c"], rng)
    assert abs(m - 2.0) < 1e-12 and lo <= m <= hi
    print("hillside self-test: OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--dump", required=True)
    rp.add_argument("--auspice", required=True)
    rp.add_argument("--taxonomy", required=True)
    rp.add_argument("--structure", required=True, help="mmCIF with S9 (8FR8)")
    rp.add_argument("--structure-tip", required=True, help="accession of the tip whose protein contains it")
    rp.add_argument("--out", required=True)
    pp = sub.add_parser("plot")
    pp.add_argument("--seam", required=True, help="hillside.json")
    pp.add_argument("--out", required=True, help="PNG")
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "plot":
        plot(args)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
