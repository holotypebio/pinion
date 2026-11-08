#!/usr/bin/env python3
"""Choose the neutral-network cases on the actino S9 tree (spec §5–6; laptop, sequences only, no model).

Spec: ``notes/2026-11-08-s9-neutral-network-spec.md``. A case is one clade plus one lineage, both picked by rule
from the tree's sequences, so no model output (and no outcome) enters the choice:

  * **Slice.** A clade's variable sites V are the alignment columns where its ancestor carries a residue and its
    nodes (tips and reconstructed ancestors) carry at least two residues. Its slice is every combination of the
    residues observed at V on the ancestor's background, prod_i n_i genotypes. Columns where the ancestor carries
    a gap stay a gap, so every slice genotype has the ancestor's length. A clade node is placed in the slice by its
    residues at V; one whose gap pattern differs elsewhere (an indel or a truncated end) is flagged ``indel``, and
    one with a gap at a V column cannot be placed and is counted, not drawn.
  * **Rule.** Among clades whose slice holds at most ``--cap`` genotypes (2^15), the one with the most distinct
    tip sequences. Applied within each main GTDB order (a clade's order is the majority order of its tips), giving
    one case per order; the overall winner is the default.
  * **Lineage.** The root-to-tip path to the clade tip whose path carries the most amino-acid substitutions
    (residue changes summed over branches, gaps not counted), ties broken by tip name.

Writes ``cases.json`` (the case table, each case's slice definition, its observed nodes and lineage) and one
``slice.<case>.tsv`` per case (id, protein sequence) for the GPU forward (``scripts/dump_logp.py --orfs``).
Order labels come from GTDB r226, matched by genome accession ignoring the version suffix.

    nn_cases.py run --auspice data/auspice/actino.auspice.json --taxonomy data/gtdb/bac120_taxonomy_r226.tsv.gz \
        --out-dir data/neutral-network
    nn_cases.py self-test
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "vendor"))
from build_substitutions import parent_orf_and_map  # noqa: E402  (pinned vendored helper)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
GAP = 20                                    # residue code for a gap / dropped codon
MAIN_ORDERS = ["Actinomycetales", "Mycobacteriales", "Streptomycetales", "Propionibacteriales",
               "Streptosporangiales", "Coriobacteriales"]


# ---------------------------------------------------------------------------- tree

class Tree:
    """The tree in preorder. Node n's subtree is the contiguous range [n, end[n]). ``res`` (N, C) holds residue
    codes per alignment column (GAP where the codon is a gap, ambiguous or absent); ``codon`` (N, C) the codon
    string per column ('' if none); ``kidx`` (N, C) the residue's index in the node's ORF (-1 if none)."""

    def __init__(self, auspice):
        root_seq = (auspice.get("root_sequence") or {}).get("nuc")
        if not root_seq:
            raise ValueError("no root_sequence.nuc in auspice JSON")
        self.n_cols = len(root_seq) // 3
        buf = list(root_seq.upper())
        self.parent, self.node_id, self.name, self.is_leaf, self.split = [], [], [], [], []
        self.support = []                                           # branch support (node_attrs.confidence)
        self.genome, self.orf_aa, rows, codons, kidx = [], [], [], [], []
        stack = [("descend", auspice["tree"], -1)]
        while stack:
            kind, *payload = stack.pop()
            if kind == "ascend":
                for site, old in reversed(payload[0]):
                    buf[site] = old
                continue
            node, parent = payload
            undo = []
            if parent >= 0:
                for m in node.get("branch_attrs", {}).get("mutations", {}).get("nuc", []):
                    site = int(m[1:-1]) - 1
                    undo.append((site, buf[site]))
                    buf[site] = m[-1].upper()
            me = len(self.parent)
            attrs = node.get("node_attrs", {})
            children = node.get("children") or []
            self.parent.append(parent)
            self.node_id.append((attrs.get("node_id") or {}).get("value"))
            self.name.append(node.get("name", ""))
            self.is_leaf.append(not children)
            self.split.append((attrs.get("train_test") or {}).get("value"))
            self.genome.append((attrs.get("genome_id") or {}).get("value"))
            conf = (attrs.get("confidence") or {}).get("value")
            self.support.append(float(conf) if isinstance(conf, (int, float)) else math.nan)
            row = np.full(self.n_cols, GAP, dtype=np.uint8)
            crow = [""] * self.n_cols
            krow = np.full(self.n_cols, -1, dtype=np.int16)
            orf = parent_orf_and_map("".join(buf))
            if orf is not None:
                orf_nt, orf_aa, codon_map = orf
                for c, k in codon_map.items():
                    row[c] = AA_IDX[orf_aa[k]]
                    crow[c] = orf_nt[3 * k:3 * k + 3]
                    krow[c] = k
                self.orf_aa.append(orf_aa)
            else:
                self.orf_aa.append(None)
            rows.append(row)
            codons.append(crow)
            kidx.append(krow)
            if children:
                stack.append(("ascend", undo))
                for child in reversed(children):
                    stack.append(("descend", child, me))
            else:
                for site, old in reversed(undo):
                    buf[site] = old
        self.N = len(self.parent)
        self.parent = np.asarray(self.parent)
        self.is_leaf = np.asarray(self.is_leaf)
        self.support = np.asarray(self.support)
        self.res = np.stack(rows)
        self.codon = codons
        self.kidx = np.stack(kidx)
        self.end = np.arange(1, self.N + 1)                       # preorder subtree ends
        for n in range(self.N - 1, 0, -1):
            p = self.parent[n]
            self.end[p] = max(self.end[p], self.end[n])
        self.children = [[] for _ in range(self.N)]
        for n in range(1, self.N):
            self.children[self.parent[n]].append(n)

    def path(self, n):
        out = []
        while n >= 0:
            out.append(n)
            n = self.parent[n]
        return out[::-1]


def branch_aa_changes(tree):
    """Residue changes on each node's incoming branch (columns where parent and child both carry a residue)."""
    ch = np.zeros(tree.N, dtype=np.int32)
    p = tree.parent[1:]
    a, b = tree.res[1:], tree.res[p]
    ch[1:] = ((a != b) & (a != GAP) & (b != GAP)).sum(1)
    return ch


# ---------------------------------------------------------------------------- taxonomy

def load_orders(tax_path, genomes):
    """GTDB order and family per tip, by accession without the version suffix (``GCF_000195955``)."""
    want = {}
    for i, g in enumerate(genomes):
        if g:
            acc = g.split("_", 1)[1] if "_" in g else g          # actinomycetota_GCF_054640775.1 -> GCF_054640775.1
            want.setdefault(acc.rsplit(".", 1)[0], []).append(i)
    order = [None] * len(genomes)
    family = [None] * len(genomes)
    with gzip.open(tax_path, "rt") as fh:
        for line in fh:
            acc, tax = line.rstrip("\n").split("\t")
            key = acc[3:].rsplit(".", 1)[0]                        # RS_GCF_009898805.1 -> GCF_009898805
            for i in want.get(key, ()):
                ranks = dict(r.split("__", 1) for r in tax.split(";"))
                order[i], family[i] = ranks.get("o") or None, ranks.get("f") or None
    return order, family


def clade_orders(tree, tip_order):
    """Majority order of each node's matched tips (None if none matched)."""
    out = [None] * tree.N
    for n in range(tree.N):
        c = collections.Counter(tip_order[t] for t in range(n, tree.end[n]) if tree.is_leaf[t] and tip_order[t])
        out[n] = c.most_common(1)[0][0] if c else None
    return out


# ---------------------------------------------------------------------------- slices

def subtree_masks(tree):
    """(N, C) bitmask of residue codes seen in each node's subtree (bit GAP for gaps)."""
    m = (np.uint32(1) << tree.res.astype(np.uint32))
    for n in range(tree.N - 1, 0, -1):
        m[tree.parent[n]] |= m[n]
    return m


def popcount20(x):
    x = x & np.uint32((1 << GAP) - 1)
    return np.array([bin(int(v)).count("1") for v in x.ravel()]).reshape(x.shape)


def slice_def(tree, masks, k):
    """Variable columns V (sorted) and the residue codes observed at each, ancestor's residue first."""
    has = tree.res[k] != GAP
    counts = popcount20(masks[k])
    V = np.flatnonzero(has & (counts >= 2))
    residues = []
    for c in V:
        codes = [a for a in range(GAP) if masks[k, c] >> a & 1]
        anc = int(tree.res[k, c])
        residues.append([anc] + [a for a in codes if a != anc])
    return V, residues


def slice_log2(tree, masks, k):
    has = tree.res[k] != GAP
    counts = popcount20(masks[k])
    sel = has & (counts >= 2)
    return float(np.log2(counts[sel]).sum()), int(sel.sum())


def genotype_index(V, residues, row):
    """Mixed-radix index of a node's residues at V (None if a residue lies outside the slice)."""
    idx = 0
    for c, rs in zip(V, residues):
        a = int(row[c])
        if a not in rs:
            return None
        idx = idx * len(rs) + rs.index(a)
    return idx


def enumerate_slice(anc_orf, anc_kidx, V, residues):
    """Every slice genotype's protein sequence, in mixed-radix order (the ancestor is index 0)."""
    base = list(anc_orf)
    ks = [int(anc_kidx[c]) for c in V]
    for combo in itertools.product(*residues):
        s = base[:]
        for k, a in zip(ks, combo):
            s[k] = AA[a]
        yield "".join(s)


def choose_cases(tree, masks, orders, cap_log2):
    """Per main order, the clade with the most distinct tip sequences among clades whose slice fits the cap."""
    n_changes = branch_aa_changes(tree)
    best = {}
    for k in range(tree.N):
        if tree.is_leaf[k] or tree.orf_aa[k] is None:
            continue
        lg, nv = slice_log2(tree, masks, k)
        if nv == 0 or lg > cap_log2 + 1e-9:
            continue
        o = orders[k]
        if o not in MAIN_ORDERS:
            continue
        tips = [t for t in range(k, tree.end[k]) if tree.is_leaf[t]]
        distinct = len({tree.res[t].tobytes() for t in tips})
        key = (distinct, lg, tree.name[k])
        if o not in best or key > best[o][0]:
            best[o] = (key, k)
    cases = []
    for o in MAIN_ORDERS:
        if o in best:
            (distinct, lg, _), k = best[o]
            cases.append((o, k, distinct, lg))
    # lineage per case: the clade tip whose root path carries the most residue changes (ties by tip name)
    out = []
    for o, k, distinct, lg in cases:
        tips = [t for t in range(k, tree.end[k]) if tree.is_leaf[t]]
        score = {t: int(n_changes[tree.path(t)[1:]].sum()) for t in tips}
        tip = sorted(tips, key=lambda t: (-score[t], tree.name[t]))[0]
        out.append({"order": o, "clade": k, "distinct_tips": distinct, "slice_log2": lg, "lineage_tip": tip,
                    "lineage_changes": score[tip]})
    return out


def codon_sets(tree, k, V, residues):
    """Codons observed in the clade for each (column, residue), for the single-nucleotide edge check."""
    sets = []
    for c, rs in zip(V, residues):
        per = {AA[a]: set() for a in rs}
        for n in range(k, tree.end[k]):
            a = int(tree.res[n, c])
            if a != GAP and AA[a] in per and tree.codon[n][c]:
                per[AA[a]].add(tree.codon[n][c])
        sets.append({a: sorted(s) for a, s in per.items()})
    return sets


def case_record(tree, masks, case, tip_order, tip_family, cid):
    k = case["clade"]
    V, residues = slice_def(tree, masks, k)
    size = int(np.prod([len(r) for r in residues]))
    anc_gaps = tree.res[k] == GAP
    nodes, off = [], {"gap_at_variable_column": 0, "unscoreable": 0}
    for n in range(k, tree.end[k]):
        if tree.orf_aa[n] is None:
            off["unscoreable"] += 1
            continue
        if (tree.res[n, V] == GAP).any():                       # no genotype at V: cannot be placed
            off["gap_at_variable_column"] += 1
            continue
        g = genotype_index(V, residues, tree.res[n])
        assert g is not None, "a clade node outside its own slice"
        nodes.append({"node_id": tree.node_id[n], "name": tree.name[n], "tip": bool(tree.is_leaf[n]),
                      "parent_id": tree.node_id[tree.parent[n]] if n != k else None,
                      "genotype": g, "split": tree.split[n],
                      # placed by its residues at V; its gap pattern elsewhere differs from the slice background
                      "indel": not np.array_equal(tree.res[n] == GAP, anc_gaps)})
    observed = {nd["genotype"] for nd in nodes}
    lineage = tree.path(case["lineage_tip"])
    tips = [t for t in range(k, tree.end[k]) if tree.is_leaf[t]]
    fams = collections.Counter(tip_family[t] for t in tips if tip_family[t])
    return {
        "id": cid, "order": case["order"], "family": fams.most_common(1)[0][0] if fams else None,
        "clade_id": tree.node_id[k], "clade_name": tree.name[k],
        "tips": len(tips), "distinct_tips": case["distinct_tips"],
        "variable_columns": [int(c) for c in V],
        "residues": ["".join(AA[a] for a in rs) for rs in residues],
        "n_genotypes": size, "observed_genotypes": len(observed), "coverage": len(observed) / size,
        "nodes": nodes, "off_slice": off,
        "codons": codon_sets(tree, k, V, residues),
        "ancestor_orf_aa": tree.orf_aa[k],
        "ancestor_kidx": [int(tree.kidx[k, c]) for c in V],
        "lineage": {"tip_id": tree.node_id[case["lineage_tip"]], "tip_name": tree.name[case["lineage_tip"]],
                    "aa_changes": case["lineage_changes"],
                    "node_ids": [tree.node_id[n] for n in lineage],
                    "clade_start": lineage.index(k)},
    }


# ---------------------------------------------------------------------------- run

def run(args):
    with open(args.auspice) as fh:
        tree = Tree(json.load(fh))
    print(f"nodes={tree.N} tips={int(tree.is_leaf.sum())} columns={tree.n_cols} "
          f"unscoreable={sum(o is None for o in tree.orf_aa)}", file=sys.stderr)
    tip_order, tip_family = load_orders(args.taxonomy, [g if l else None for g, l in zip(tree.genome, tree.is_leaf)])
    matched = sum(1 for t in range(tree.N) if tree.is_leaf[t] and tip_order[t])
    print(f"GTDB order matched for {matched}/{int(tree.is_leaf.sum())} tips", file=sys.stderr)
    orders = clade_orders(tree, tip_order)
    masks = subtree_masks(tree)
    cases = choose_cases(tree, masks, orders, math.log2(args.cap))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, case in enumerate(sorted(cases, key=lambda c: (-c["distinct_tips"], c["order"]))):
        cid = case["order"].lower()
        rec = case_record(tree, masks, case, tip_order, tip_family, cid)
        rec["default"] = i == 0
        records.append(rec)
        with open(out_dir / f"slice.{cid}.tsv", "w") as fh:
            V, residues = slice_def(tree, masks, case["clade"])
            for g, seq in enumerate(enumerate_slice(tree.orf_aa[case["clade"]], tree.kidx[case["clade"]],
                                                     V, residues)):
                fh.write(f"{cid}:{g}\t{seq}\n")
        print(f"  {cid:20s} clade={rec['clade_name']} family={rec['family']} tips={rec['tips']} "
              f"distinct={rec['distinct_tips']} |V|={len(rec['variable_columns'])} genotypes={rec['n_genotypes']} "
              f"observed={rec['observed_genotypes']} off={rec['off_slice']} lineage_changes="
              f"{rec['lineage']['aa_changes']}{'  (default)' if rec['default'] else ''}", file=sys.stderr)
    meta = {"auspice": str(args.auspice), "taxonomy": str(args.taxonomy), "cap": args.cap,
            "main_orders": MAIN_ORDERS, "n_nodes": tree.N, "n_columns": tree.n_cols, "gtdb_matched_tips": matched,
            "rule": "per main GTDB order, the clade with the most distinct tip sequences among clades whose slice "
                    "(combinations of observed residues at the ancestor's variable columns) has at most cap "
                    "genotypes; lineage = root path to the clade tip with the most residue changes on its path"}
    with open(out_dir / "cases.json", "w") as fh:
        json.dump({"_meta": meta, "cases": records}, fh, indent=1)
    print(f"WROTE {out_dir / 'cases.json'} ({len(records)} cases)", file=sys.stderr)


# ---------------------------------------------------------------------------- self-test

def self_test():
    """A toy tree: the slice, its enumeration and genotype indices round-trip; the cap and the rule behave."""
    root = "ATGGCTAAA" + "GGT" + "TAA"                         # M A K G *
    tree = {"name": "root", "node_attrs": {"node_id": {"value": "r"}}, "children": [
        {"name": "x", "node_attrs": {"node_id": {"value": "x"}}, "branch_attrs": {"mutations": {"nuc": ["G4T"]}},
         "children": [                                         # A -> S at residue 2
             {"name": "t1", "node_attrs": {"node_id": {"value": "t1"}, "genome_id": {"value": "a_GCF_1.1"}},
              "branch_attrs": {"mutations": {"nuc": ["A8G"]}}},  # K -> R
             {"name": "t2", "node_attrs": {"node_id": {"value": "t2"}, "genome_id": {"value": "a_GCF_2.1"}}}]},
        {"name": "t3", "node_attrs": {"node_id": {"value": "t3"}, "genome_id": {"value": "a_GCF_3.1"}}}]}
    t = Tree({"root_sequence": {"nuc": root}, "tree": tree})
    assert t.orf_aa[0] == "MAKG" and t.orf_aa[1] == "MSKG" and t.orf_aa[2] == "MSRG", t.orf_aa
    masks = subtree_masks(t)
    V, residues = slice_def(t, masks, 0)
    assert list(V) == [1, 2] and residues == [[AA_IDX["A"], AA_IDX["S"]], [AA_IDX["K"], AA_IDX["R"]]], residues
    seqs = list(enumerate_slice(t.orf_aa[0], t.kidx[0], V, residues))
    assert seqs == ["MAKG", "MARG", "MSKG", "MSRG"], seqs
    for n in range(t.N):
        g = genotype_index(V, residues, t.res[n])
        assert seqs[g] == t.orf_aa[n]
    assert branch_aa_changes(t).tolist() == [0, 1, 1, 0, 0]
    orders = ["Mycobacteriales"] * t.N
    cases = choose_cases(t, masks, orders, cap_log2=2)          # 4 genotypes fit: the root clade wins
    assert len(cases) == 1 and cases[0]["clade"] == 0 and cases[0]["lineage_tip"] == 2, cases
    cases = choose_cases(t, masks, orders, cap_log2=1)          # only clade x (2 genotypes) fits
    assert cases[0]["clade"] == 1, cases
    print("nn_cases self-test: OK")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--auspice", required=True)
    r.add_argument("--taxonomy", required=True, help="GTDB bac120_taxonomy_r226.tsv.gz")
    r.add_argument("--cap", type=int, default=2 ** 15, help="largest slice, in genotypes")
    r.add_argument("--out-dir", required=True)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
