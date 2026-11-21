"""Tests for prune_tree: outlier pruning, tip dereplication, and substitution-saturation cut."""

import json
import sys

import pytest

import prune_tree as P


def node(name, div=None, children=None, muts=None):
    n = {"name": name}
    if div is not None:
        n["node_attrs"] = {"div": div}
    if muts is not None:
        n["branch_attrs"] = {"mutations": {"nuc": muts}}
    if children is not None:
        n["children"] = children
    return n


def run_prune(tree, max_div=None, max_subtree=None, max_sub_frac=None, gene_len=None, max_per_parent=0):
    sizes = P._subtree_sizes(tree)
    stats = {"dropped_edges": 0, "dropped_tips": 0, "dropped_perparent_tips": 0,
             "dropped_subfrac_edges": 0, "dropped_subfrac_tips": 0}
    result = P._prune(tree, max_div, max_subtree, max_sub_frac, gene_len, max_per_parent, sizes, stats)
    return result, stats


def kids(n):
    return [c["name"] for c in n.get("children", [])]


# --- tip dereplication --------------------------------------------------------

def test_cap_thins_tips_keeps_all_internal():
    # Two internal children (each has a child) + four tip children; cap=2.
    tree = node("R", children=[
        node("int1", children=[node("int1a")]),
        node("int2", children=[node("int2a")]),
        node("t3"), node("t1"), node("t4"), node("t2"),
    ])
    result, stats = run_prune(tree, max_per_parent=2)
    # Internal children always kept; tips capped to 2, chosen deterministically by name (t1, t2);
    # original child order preserved among survivors.
    assert kids(result) == ["int1", "int2", "t1", "t2"]
    assert stats["dropped_perparent_tips"] == 2
    assert stats["dropped_edges"] == 0


def test_cap_preserves_large_internal_polytomy():
    # Six internal children + three tips; a cap of 1 must not touch the internal polytomy.
    children = [node(f"int{i}", children=[node(f"int{i}a")]) for i in range(6)]
    children += [node("t1"), node("t2"), node("t3")]
    result, stats = run_prune(node("R", children=children), max_per_parent=1)
    names = kids(result)
    assert [n for n in names if n.startswith("int")] == [f"int{i}" for i in range(6)]
    assert [n for n in names if n.startswith("t")] == ["t1"]
    assert stats["dropped_perparent_tips"] == 2


def test_cap_recurses_to_every_parent():
    tree = node("R", children=[
        node("A", children=[node("a1"), node("a2"), node("a3")]),
    ])
    result, stats = run_prune(tree, max_per_parent=2)
    assert kids(result["children"][0]) == ["a1", "a2"]
    assert stats["dropped_perparent_tips"] == 1


def test_no_cap_keeps_all_tips():
    result, stats = run_prune(node("R", children=[node("t1"), node("t2"), node("t3")]))
    assert kids(result) == ["t1", "t2", "t3"]
    assert stats["dropped_perparent_tips"] == 0


# --- outlier pruning (unchanged) + interaction --------------------------------

def test_outlier_prune_cuts_long_branch():
    tree = node("R", div=0.0, children=[node("A", div=0.5), node("B", div=3.0)])
    result, stats = run_prune(tree, max_div=1.0)
    assert kids(result) == ["A"]
    assert stats["dropped_edges"] == 1 and stats["dropped_tips"] == 1


def test_outlier_and_cap_combine():
    tree = node("R", div=0.0, children=[
        node("A", div=0.5), node("B", div=0.6), node("C", div=0.7),
        node("far", div=5.0),  # long branch -> outlier cut before the tip cap
    ])
    result, stats = run_prune(tree, max_div=1.0, max_per_parent=2)
    assert kids(result) == ["A", "B"]
    assert stats["dropped_edges"] == 1
    assert stats["dropped_perparent_tips"] == 1


# --- substitution-saturation cut ----------------------------------------------

def test_subfrac_cuts_over_mutated_tip():
    # gene_len=10, threshold 0.3: 4 subs (0.4) cut, 2 subs (0.2) kept.
    tree = node("R", children=[
        node("ok", muts=["A1T", "C2G"]),
        node("bad", muts=["A1T", "C2G", "G3T", "T4A"]),
    ])
    result, stats = run_prune(tree, max_sub_frac=0.3, gene_len=10)
    assert kids(result) == ["ok"]
    assert stats["dropped_subfrac_edges"] == 1 and stats["dropped_subfrac_tips"] == 1


def test_subfrac_excludes_indels():
    # 2 point subs + 3 indels; only the 2 subs count -> 0.2 <= 0.25 -> kept.
    tree = node("R", children=[node("x", muts=["A1T", "C2G", "A3-", "-4A", "T5-"])])
    result, stats = run_prune(tree, max_sub_frac=0.25, gene_len=10)
    assert kids(result) == ["x"]
    assert stats["dropped_subfrac_tips"] == 0


def test_subfrac_respects_size_guard():
    # A saturated INTERNAL branch subtending 5 tips: kept when guard < 5, cut when no guard.
    def big_tree():
        return node("R", children=[
            node("big", muts=["A1T", "C2G", "G3T", "T4A"], children=[node(f"d{i}") for i in range(5)]),
            node("t"),
        ])
    kept, s1 = run_prune(big_tree(), max_sub_frac=0.3, gene_len=10, max_subtree=3)
    assert "big" in kids(kept) and s1["dropped_subfrac_edges"] == 0
    cut, s2 = run_prune(big_tree(), max_sub_frac=0.3, gene_len=10)  # no size guard
    assert "big" not in kids(cut) and s2["dropped_subfrac_tips"] == 5


def test_subfrac_and_divergence_attributed_separately():
    tree = node("R", div=0.0, children=[
        node("A", div=0.5, muts=["A1T"]),                               # kept
        node("longbad", div=5.0, muts=["A1T"]),                         # divergence cut
        node("satbad", div=0.6, muts=["A1T", "C2G", "G3T", "T4A"]),     # substitution cut
    ])
    result, stats = run_prune(tree, max_div=1.0, max_sub_frac=0.3, gene_len=10)
    assert kids(result) == ["A"]
    assert stats["dropped_edges"] == 1          # longbad, attributed to divergence
    assert stats["dropped_subfrac_edges"] == 1  # satbad, attributed to substitution fraction


# --- main(): passthrough guard + cap-only path --------------------------------

def test_main_passthrough_when_no_flags(tmp_path, monkeypatch):
    doc = {"meta": {}, "tree": node("R", children=[node("t1"), node("t2"), node("t3")])}
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["prune_tree.py", "--input", str(inp), "--output", str(out)])
    P.main()
    assert json.loads(out.read_text()) == doc  # unchanged


def test_main_runs_cap_without_divergence(tmp_path, monkeypatch):
    doc = {"meta": {}, "tree": node("R", children=[node("t3"), node("t1"), node("t2")])}
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv",
                        ["prune_tree.py", "--input", str(inp), "--output", str(out), "--max-per-parent", "2"])
    P.main()
    result = json.loads(out.read_text())
    assert [c["name"] for c in result["tree"]["children"]] == ["t1", "t2"]


def test_main_subfrac_reads_root_sequence(tmp_path, monkeypatch):
    # ungapped root length = 10; 'bad' (4 subs = 0.4) cut, 'ok' (1 sub) kept.
    doc = {"meta": {}, "root_sequence": {"nuc": "ACGTACGTAC"},
           "tree": node("R", children=[node("ok", muts=["A1T"]),
                                       node("bad", muts=["A1T", "C2G", "G3T", "T4A"])])}
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["prune_tree.py", "--input", str(inp), "--output", str(out),
                                      "--max-branch-substitution-fraction", "0.3"])
    P.main()
    result = json.loads(out.read_text())
    assert [c["name"] for c in result["tree"]["children"]] == ["ok"]


def test_main_subfrac_errors_without_root_sequence(tmp_path, monkeypatch):
    doc = {"meta": {}, "tree": node("R", children=[node("x", muts=["A1T"])])}
    inp, out = tmp_path / "in.json", tmp_path / "out.json"
    inp.write_text(json.dumps(doc))
    monkeypatch.setattr(sys, "argv", ["prune_tree.py", "--input", str(inp), "--output", str(out),
                                      "--max-branch-substitution-fraction", "0.3"])
    with pytest.raises(ValueError):
        P.main()
