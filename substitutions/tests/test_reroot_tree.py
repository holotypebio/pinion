"""Tests for reroot_tree: root-edge choice (explicit tips, GTDB split) and the tree surgery."""

import copy
import json
import sys

import pytest

import reroot_tree as R


def node(name, div=None, children=None, nuc=None, aa=None, conf=None):
    n = {"name": name, "node_attrs": {}}
    if div is not None:
        n["node_attrs"]["div"] = div
    if conf is not None:
        n["node_attrs"]["confidence"] = {"value": conf}
    muts = {}
    if nuc:
        muts["nuc"] = nuc
    if aa:
        muts["G"] = aa
    n["branch_attrs"] = {"mutations": muts} if muts else {}
    if children is not None:
        n["children"] = children
    return n


def doc(tree, nuc="AAACCC", aa="KP"):
    return {"meta": {}, "root_sequence": {"nuc": nuc, "G": aa}, "tree": tree}


def unrooted():
    """Trifurcating root R (an unrooted tree), nuc AAACCC with one 2-codon CDS 'G' (KP)."""
    return doc(node("R", div=0.0, children=[
        node("X", div=0.1, nuc=["A1G"], aa=["K1E"], conf=0.9, children=[
            node("Y", div=0.3, nuc=["C4T"], aa=["P2S"], conf=0.8, children=[
                node("t1", div=0.4, nuc=["A2T"], aa=["E1V"]),
                node("t2", div=0.35),
            ]),
            node("t3", div=0.2, nuc=["A3G"]),
        ]),
        node("t4", div=0.05, nuc=["C6A"]),
        node("t5", div=0.5, nuc=["C5G"], aa=["P2R"]),
    ]))


def index(tree):
    out, stack = {}, [tree]
    while stack:
        n = stack.pop()
        out[n["name"]] = n
        stack.extend(n.get("children", []))
    return out


def kids(n):
    return [c["name"] for c in n.get("children", [])]


def muts(n, key="nuc"):
    return n.get("branch_attrs", {}).get("mutations", {}).get(key, [])


def div(n):
    return n["node_attrs"]["div"]


# --- surgery --------------------------------------------------------------------------

def test_reroot_on_deep_edge_inherit_parent():
    d = unrooted()
    d["tree"]["node_attrs"]["phylum"] = {"value": "P"}
    before = R.node_digests(d)
    stats = R.reroot(d, "t1", "parent")
    t, ix = d["tree"], index(d["tree"])

    assert t["name"] == R.NEW_ROOT and kids(t) == ["t1", "Y"]
    assert t["node_attrs"] == {"phylum": {"value": "P"}, "div": 0}
    assert d["root_sequence"] == {"nuc": "GAATCC", "G": "ES"}      # Y's sequence
    # Root edge: t1 keeps its mutations, Y's branch is empty and zero-length.
    assert muts(ix["t1"]) == ["A2T"] and muts(ix["t1"], "G") == ["E1V"]
    assert muts(ix["Y"]) == [] and div(ix["Y"]) == 0
    assert div(ix["t1"]) == pytest.approx(0.1)
    # Path edges reversed with inverted mutations: Y -> X -> R.
    assert kids(ix["Y"]) == ["t2", "X"] and kids(ix["X"]) == ["t3", "R"] and kids(ix["R"]) == ["t4", "t5"]
    assert muts(ix["X"]) == ["T4C"] and muts(ix["X"], "G") == ["S2P"]
    assert muts(ix["R"]) == ["G1A"] and muts(ix["R"], "G") == ["E1K"]
    # Branch lengths preserved, div recomputed from the new root.
    assert div(ix["X"]) == pytest.approx(0.2)
    assert div(ix["R"]) == pytest.approx(0.3)
    assert div(ix["t3"]) == pytest.approx(0.3)
    assert div(ix["t4"]) == pytest.approx(0.35)
    assert div(ix["t5"]) == pytest.approx(0.8)
    assert div(ix["t2"]) == pytest.approx(0.05)
    # Branch support moves with its bipartition.
    assert ix["X"]["node_attrs"]["confidence"] == {"value": 0.8}
    assert ix["R"]["node_attrs"]["confidence"] == {"value": 0.9}
    assert "confidence" not in ix["Y"]["node_attrs"]                # t1 (a tip) had none
    # Every pre-existing node reconstructs to the same sequence.
    after = R.node_digests(d)
    assert all(after[name] == digest for name, digest in before.items())
    assert stats == {"root_edge": "t1", "inherits": "parent", "flipped_edges": 2,
                     "flipped_nuc_mutations": 2, "root_edge_nuc_mutations": 1,
                     "old_root_collapsed": False}


def test_reroot_inherit_child_puts_root_edge_mutations_on_parent_side():
    d = unrooted()
    R.reroot(d, "t1", "child")
    ix = index(d["tree"])
    assert d["root_sequence"] == {"nuc": "GTATCC", "G": "VS"}      # t1's sequence
    assert muts(ix["t1"]) == [] and div(ix["t1"]) == 0
    assert muts(ix["Y"]) == ["T2A"] and muts(ix["Y"], "G") == ["V1E"]
    assert div(ix["Y"]) == pytest.approx(0.1)
    assert div(ix["X"]) == pytest.approx(0.3)


def test_reroot_on_edge_at_old_root_flips_nothing():
    d = unrooted()
    before = R.node_digests(d)
    stats = R.reroot(d, "t4", "parent")
    ix = index(d["tree"])
    assert kids(d["tree"]) == ["t4", "R"] and kids(ix["R"]) == ["X", "t5"]
    assert d["root_sequence"]["nuc"] == "AAACCC"
    assert muts(ix["t4"]) == ["C6A"] and div(ix["R"]) == 0
    assert stats["flipped_edges"] == 0
    after = R.node_digests(d)
    assert all(after[name] == digest for name, digest in before.items())


def test_bifurcating_old_root_is_spliced_out_and_back_mutation_cancels():
    d = doc(node("R", div=0.0, children=[
        node("A", div=0.1, nuc=["A1G"], conf=0.7, children=[
            node("a1", div=0.2, nuc=["A2T"]), node("a2", div=0.15)]),
        node("B", div=0.3, nuc=["A1G", "C4T"], conf=0.7, children=[
            node("b1", div=0.4), node("b2", div=0.35)]),
    ]))
    before = R.node_digests(d)
    stats = R.reroot(d, "a1", "parent")
    ix = index(d["tree"])
    assert stats["old_root_collapsed"] is True and "R" not in ix
    assert kids(d["tree"]) == ["a1", "A"] and kids(ix["A"]) == ["a2", "B"]
    # G1A (A->R) then A1G (R->B) cancels; only C4T survives on the composed edge.
    assert muts(ix["B"]) == ["C4T"]
    assert div(ix["B"]) == pytest.approx(0.4)                     # 0.1 + 0.3
    assert ix["B"]["node_attrs"]["confidence"] == {"value": 0.7}
    after = R.node_digests(d)
    assert all(after[name] == digest for name, digest in before.items() if name != "R")


def test_ref_mismatched_token_is_normalized_on_flip():
    d = unrooted()
    index(d["tree"])["X"]["branch_attrs"]["mutations"]["nuc"] = ["T1G"]   # ref disagrees with root A
    before = R.node_digests(d)
    R.reroot(d, "t1", "parent")
    ix = index(d["tree"])
    assert muts(ix["R"]) == ["G1A"]                                # rebuilt from sequences, not swapped
    after = R.node_digests(d)
    assert all(after[name] == digest for name, digest in before.items())


def test_unnamed_root_is_named_and_needs_root_sequence():
    d = unrooted()
    del d["tree"]["name"]
    R.reroot(d, "t1", "parent")
    assert R.OLD_ROOT_NAME in index(d["tree"])
    d = unrooted()
    del d["root_sequence"]
    with pytest.raises(ValueError):
        R.reroot(d, "t1", "parent")


def test_tree_without_div_is_rerooted_without_div():
    d = unrooted()
    for n in index(d["tree"]).values():
        del n["node_attrs"]["div"]
    R.reroot(d, "t1", "parent")
    assert all("div" not in n["node_attrs"] for n in index(d["tree"]).values())


# --- root edge choice ----------------------------------------------------------------

def split_tree():
    return node("R", children=[
        node("A", children=[node("a1"), node("a2"), node("z")]),
        node("B", children=[node("b1"), node("b2")]),
        node("C", children=[node("c1"), node("c2")]),
    ])


def test_best_split_edge_tolerates_a_misplaced_tip():
    # z is labelled crown but sits in the basal clade A.
    child, misplaced, below = R.best_split_edge(split_tree(), {"a1", "a2"}, {"z", "b1", "b2", "c1", "c2"})
    assert (child, misplaced, below) == ("A", 1, "basal")


def test_best_split_edge_basal_side_above_the_child():
    # Basal = everything outside clade B -> the edge above B, with the crown below it.
    child, misplaced, below = R.best_split_edge(split_tree(), {"a1", "a2", "z", "c1", "c2"}, {"b1", "b2"})
    assert (child, misplaced, below) == ("B", 0, "crown")


def test_best_split_edge_ties_go_to_the_tightest_basal_side():
    # u is unlabelled, so the edges above A (a1, a2, u) and A2 (a1, a2) both misplace nothing.
    tree = node("R", children=[
        node("A", children=[node("A2", children=[node("a1"), node("a2")]), node("u")]),
        node("b1"), node("b2"),
    ])
    assert R.best_split_edge(tree, {"a1", "a2"}, {"b1", "b2"}) == ("A2", 0, "basal")


# --- GTDB --------------------------------------------------------------------------------

GTDB_NEWICK = (
    "(((RS_GCF_000000001.1:0.1,RS_GCF_000000002.1:0.1)'90:c__C1':0.1,"
    "(RS_GCF_000000003.1:0.1,(RS_GCF_000000004.1:0.1,RS_GCF_000000005.1:0.1)'80:c__C3':0.1)'95':0.1)"
    "'100:p__P1':0.2,RS_GCF_000000009.1:0.3);"
)
GTDB_TAXONOMY = {
    "GCF_000000001": "d__Bacteria;p__P1;c__C1;s__sp1",
    "GCF_000000002": "d__Bacteria;p__P1;c__C1;s__sp2",
    "GCF_000000003": "d__Bacteria;p__P1;c__C2;s__sp3",
    "GCF_000000004": "d__Bacteria;p__P1;c__C3;s__sp4",
    "GCF_000000005": "d__Bacteria;p__P1;c__C3;s__sp5",
    "GCF_000000009": "d__Bacteria;p__Other;c__O;s__sp9",
    "GCA_000000011": "d__Bacteria;p__P1;c__C3;s__sp4",          # non-representative, GenBank only
}
GENE_TIPS = {
    "p1_GCF_000000001.2",    # version differs from GTDB's
    "p1_GCF_000000003.1",
    "p1_GCF_000000004.1",
    "p1_GCF_000000011.1",    # only its GenBank twin is in GTDB -> species sp4
    "p1_GCF_000000005.1",
    "p1_GCF_000000009.1",    # foreign: its representative is outside p__P1
    "p1_GCF_000000099.1",    # unmapped
}


def test_read_newick_quoted_labels_and_lengths():
    parent, children, label = R.read_newick("(A:0.1,'B c':0.2)'99:p__X':0.0;")
    assert label[0] == "99:p__X"
    assert [label[k] for k in children[0]] == ["A", "B c"]
    assert parent[children[0][1]] == 0


def test_load_gtdb_taxonomy_strips_prefix_and_version(tmp_path):
    path = tmp_path / "tax.tsv"
    path.write_text("RS_GCF_000000001.1\td__Bacteria;s__sp1\nGB_GCA_000000011.2\td__Bacteria;s__sp4\n")
    assert R.load_gtdb_taxonomy(str(path)) == {"GCF_000000001": "d__Bacteria;s__sp1",
                                              "GCA_000000011": "d__Bacteria;s__sp4"}


def test_gtdb_split_first_level():
    basal, crown, info = R.gtdb_basal_split(GTDB_NEWICK, GTDB_TAXONOMY, "p__P1", GENE_TIPS, 1)
    assert basal == {"p1_GCF_000000001.2"}
    assert crown == {"p1_GCF_000000003.1", "p1_GCF_000000004.1", "p1_GCF_000000011.1",
                     "p1_GCF_000000005.1"}
    assert info == {"levels": 1, "crown_label": "95", "unmapped_tips": 1, "foreign_tips": 1}


def test_gtdb_split_walks_down_until_enough_basal_tips():
    basal, crown, info = R.gtdb_basal_split(GTDB_NEWICK, GTDB_TAXONOMY, "p__P1", GENE_TIPS, 2)
    assert basal == {"p1_GCF_000000001.2", "p1_GCF_000000003.1"}
    assert crown == {"p1_GCF_000000004.1", "p1_GCF_000000011.1", "p1_GCF_000000005.1"}
    assert info["levels"] == 2 and info["crown_label"] == "80:c__C3"


def test_gtdb_split_errors_when_never_enough_basal_tips():
    with pytest.raises(ValueError):
        R.gtdb_basal_split(GTDB_NEWICK, GTDB_TAXONOMY, "p__P1", GENE_TIPS, 5)
    with pytest.raises(ValueError):
        R.gtdb_basal_split(GTDB_NEWICK, GTDB_TAXONOMY, "p__Missing", GENE_TIPS, 1)


# --- CLI ---------------------------------------------------------------------------------

def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["reroot_tree.py", *argv])
    R.main()


def test_main_passthrough_is_byte_identical(tmp_path, monkeypatch):
    inp, out, stats = tmp_path / "in.json", tmp_path / "out.json", tmp_path / "stats.json"
    inp.write_text(json.dumps(unrooted(), indent=1))
    run_main(monkeypatch, "--input", str(inp), "--output", str(out), "--stats", str(stats))
    assert out.read_bytes() == inp.read_bytes()
    assert json.loads(stats.read_text()) == {"method": None}


def test_main_tips_method(tmp_path, monkeypatch):
    inp, out, stats = tmp_path / "in.json", tmp_path / "out.json", tmp_path / "stats.json"
    inp.write_text(json.dumps(unrooted()))
    run_main(monkeypatch, "--input", str(inp), "--output", str(out), "--stats", str(stats),
             "--method", "tips", "--basal-tips", "t1", "t2", "nope")
    result, s = json.loads(out.read_text()), json.loads(stats.read_text())
    assert result["tree"]["name"] == R.NEW_ROOT and kids(result["tree"]) == ["Y", "X"]
    # Basal clade Y is below the edge, so the root takes X's (crown-side) sequence.
    assert result["root_sequence"]["nuc"] == "GAACCC"
    assert s["basal_tips"] == 2 and s["misplaced_tips"] == 0 and s["missing_basal_tips"] == ["nope"]
    assert s["root_edge"] == "Y" and s["inherits"] == "parent" and s["flipped_edges"] == 1


def test_main_gtdb_method(tmp_path, monkeypatch):
    tree = node("ROOT", div=0.0, children=[
        node("p1_GCF_000000001.2", div=0.3, nuc=["A1G"]),
        node("p1_GCF_000000003.1", div=0.2, nuc=["A2G"]),
        node("I", div=0.1, nuc=["C4T"], children=[
            node("p1_GCF_000000004.1", div=0.2),
            node("p1_GCF_000000005.1", div=0.2, nuc=["C5A"]),
        ]),
    ])
    inp, out, stats = tmp_path / "in.json", tmp_path / "out.json", tmp_path / "stats.json"
    newick, tax = tmp_path / "gtdb.tree", tmp_path / "tax.tsv"
    inp.write_text(json.dumps(doc(tree)))
    newick.write_text(GTDB_NEWICK)
    tax.write_text("".join(f"RS_{k}.1\t{v}\n" for k, v in GTDB_TAXONOMY.items()))
    run_main(monkeypatch, "--input", str(inp), "--output", str(out), "--stats", str(stats),
             "--method", "gtdb", "--gtdb-tree", str(newick), "--gtdb-taxonomy", str(tax),
             "--gtdb-release", "rTEST", "--taxon", "p__P1", "--min-basal-tips", "2")
    result, s = json.loads(out.read_text()), json.loads(stats.read_text())
    # Basal {1, 3}, crown {4, 5}: the edge above I separates them; the root takes I's sequence.
    assert s["root_edge"] == "I" and s["misplaced_tips"] == 0 and s["inherits"] == "child"
    assert result["root_sequence"]["nuc"] == "AAATCC"
    assert s["taxon"] == "p__P1" and s["gtdb_release"] == "rTEST" and s["levels"] == 2
