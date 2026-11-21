"""Tests for build_substitutions: ORF reconstruction, observed-substitution records, drops."""

import hashlib
import json
import sys

import zstandard as zstd

import build_substitutions as B
from provenance import node_id


def node(name, split=None, muts=None, children=None, date=None):
    n = {"name": name}
    attrs = {}
    if split is not None:
        attrs["train_test"] = {"value": split}
    if date is not None:
        attrs["num_date"] = {"value": date}
    if attrs:
        n["node_attrs"] = attrs
    if muts is not None:
        n["branch_attrs"] = {"mutations": {"nuc": muts}}
    if children is not None:
        n["children"] = children
    return n


def run(root_nuc, tree, analysis="x", **kw):
    return B.build_substitutions({"root_sequence": {"nuc": root_nuc}, "tree": tree}, analysis, **kw)


# --- parent_orf_and_map -------------------------------------------------------

def test_orf_drops_gap_codons_and_terminal_stop():
    # codon2 "-AA" has a gap (dropped); codon4 "TAA" terminal stop (stripped)
    orf_nt, orf_aa, codon_map = B.parent_orf_and_map("ATG-AACCCTAA")
    assert orf_nt == "ATGCCC" and orf_aa == "MP"
    assert codon_map == {0: 0, 2: 1}       # window codon 0->res 0, window codon 2->res 1


def test_orf_internal_stop_is_unscoreable():
    assert B.parent_orf_and_map("ATGTAACCC") is None     # internal stop at codon 2


# --- records ------------------------------------------------------------------

def test_two_subs_one_codon_are_separate_single_nt_moves():
    tree = node("R", children=[
        node("A", split="train", muts=["C7A", "C8G"]),   # CCC: C7A->ACC=T, C8G->CGC=R, each off parent
    ])
    recs, stats = run("ATGAAACCC", tree)
    assert [(r["sub_nt"], r["sub_aa"], r["role"]) for r in recs] == [
        ("C7A", "P3T", "nonsynonymous"), ("C8G", "P3R", "nonsynonymous")]
    assert all(r["n_branch_subs"] == 2 and r["terminal"] for r in recs)
    assert recs[0]["parent_id"] == node_id("x", "R") and recs[0]["child_id"] == node_id("x", "A")


def test_synonymous_role_and_sub_aa():
    # CCC -> CCA is still P (synonymous); alt == ref in sub_aa
    recs, _ = run("ATGAAACCC", node("R", children=[node("A", split="train", muts=["C9A"])]))
    assert [(r["sub_nt"], r["sub_aa"], r["role"]) for r in recs] == [("C9A", "P3P", "synonymous")]


def test_observed_nonsense_dropped():
    recs, stats = run("ATGAAACCC", node("R", children=[node("A", split="train", muts=["A4T"])]))  # AAA->TAA stop
    assert recs == [] and stats["drop_nonsense_obs"] == 1 and stats["no_sub"] == 1


def test_indel_and_ambiguous_dropped():
    recs, stats = run("ATGAAACCC", node("R", children=[node("A", split="train", muts=["C7-", "A5N"])]))
    assert recs == [] and stats["drop_indel"] == 2


def test_ref_mismatch_dropped():
    # token says G7A but parent has C at orf nt 7 -> inconsistent, dropped
    recs, stats = run("ATGAAACCC", node("R", children=[node("A", split="train", muts=["G7A"])]))
    assert recs == [] and stats["drop_ref_mismatch"] == 1


def test_sub_aa_aln_pos_differs_from_residue_with_gap():
    # Parent P1 has a deletion in codon 2, so its ORF drops that codon:
    # a substitution in window codon 3 sits at residue 2 but alignment column 3.
    tree = node("R", children=[
        node("P1", split="train", muts=["A4-"], children=[         # ATGAAACCC -> ATG-AACCC
            node("A", split="test", muts=["C7A"]),                 # CCC->ACC = P->T
        ]),
    ])
    recs, stats = run("ATGAAACCC", tree)
    rec = next(r for r in recs if r["child_id"] == node_id("x", "A"))
    assert rec["orf_nt"] == "ATGCCC" and rec["orf_aa"] == "MP"
    assert rec["sub_aa"] == "P2T"           # residue 2 in the ungapped ORF
    assert rec["sub_aa_aln_pos"] == 3       # alignment column 3 (codon 2 is a gap in this parent)
    assert rec["split"] == "test"


def test_parent_gap_codon_unmapped():
    # Substitution falls in the parent's gap codon -> unmapped
    tree = node("R", children=[
        node("P1", split="train", muts=["A4-"], children=[
            node("A", split="train", muts=["A5G"]),   # pos 5 is inside the "-AA" gap codon of P1
        ]),
    ])
    recs, stats = run("ATGAAACCC", tree)
    a = [r for r in recs if r["child_id"] == node_id("x", "A")]
    assert a == [] and stats["drop_unmapped"] == 1


def test_max_subs_drops_whole_branch():
    tree = node("R", children=[node("A", split="train", muts=["C7A", "C8G"])])
    recs, stats = run("ATGAAACCC", tree, max_subs=1)
    assert recs == [] and stats["drop_maxsubs"] == 1


def test_split_routing_and_group_default():
    tree = node("R", children=[
        node("A", split="train", muts=["C7A"]),
        node("B", split="test", muts=["C8G"]),
    ])
    recs, stats = run("ATGAAACCC", tree, analysis="group-x")
    by = {r["split"]: r for r in recs}
    assert stats["train"] == 1 and stats["test"] == 1
    assert by["train"]["group"] == "group-x" and by["test"]["group"] == "group-x"


def test_group_override_and_child_date():
    tree = node("R", children=[node("A", split="train", muts=["C7A"], date=2021.5)])
    recs, _ = run("ATGAAACCC", tree, group="pool")
    assert recs[0]["group"] == "pool" and recs[0]["child_date"] == 2021.5


def test_unscoreable_parent_skips_its_branches():
    # R's child P has an internal stop, so P is unscoreable -> P's own child branch is skipped
    tree = node("R", children=[
        node("P", split="train", muts=["A5A"], children=[         # P seq == R (no real change), but...
            node("A", split="train", muts=["C7A"]),
        ]),
    ])
    # Make P unscoreable: give R->P a stop-creating change kept in ORF? Simpler: root already fine,
    # construct P with an internal stop via its branch.
    tree = node("R", children=[
        node("P", split="train", muts=["A4T", "A5A"], children=[  # AAA->TAA (stop) internal
            node("A", split="train", muts=["C7A"]),
        ]),
    ])
    recs, stats = run("ATGAAACCC", tree)
    # R->P branch: observed A4T is nonsense off R (dropped); A5A is ref==alt? "A5A" ref A alt A -> not a change but parses; it maps, codon AAA pos2 alt A -> AAA = K, syn. So R->P yields a synonymous record.
    assert stats["parent_unscoreable"] == 1          # P is unscoreable as a PARENT (internal stop) -> A skipped
    assert not any(r["child_id"] == node_id("x", "A") for r in recs)


def test_trim_window():
    # Full root TT + ATGAAACCC + TT; window = positions 3..11 (the ORF)
    root = "TT" + "ATGAAACCC" + "TT"
    tree = node("R", children=[
        node("A", split="train", muts=["C9A", "T2G", "T13A"]),    # pos9 in window (C7A-equiv); pos2,13 outside
    ])
    recs, stats = run(root, tree, trim_begin=3, trim_end=11)
    assert [(r["sub_nt"], r["sub_aa"]) for r in recs] == [("C7A", "P3T")]   # window-relative coords
    assert stats["drop_out_of_window"] == 2


def test_window_length_not_multiple_of_three_raises():
    try:
        run("ATGAAAC", node("R", children=[]), trim_begin=1, trim_end=7)
    except ValueError as e:
        assert "multiple of 3" in str(e)
    else:
        assert False, "expected ValueError"


# --- CLI: compressed output -------------------------------------------------

def _tree_json(tmp_path):
    tree = {"root_sequence": {"nuc": "ATGAAACCC"},
            "tree": node("R", children=[
                node("A", split="train", muts=["C7A"]),
                node("B", split="test", muts=["C8G"])])}
    p = tmp_path / "auspice.json"
    p.write_text(json.dumps(tree))
    return p


def _run_main(monkeypatch, auspice, out, **kw):
    argv = ["build_substitutions.py", "--auspice", str(auspice), "--analysis", "x", "--output", str(out)]
    for k, v in kw.items():
        argv += [f"--{k.replace('_','-')}", str(v)]
    monkeypatch.setattr(sys, "argv", argv)
    B.main()


def _read_zst(path):
    with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as z:
        return [json.loads(line) for line in z.read().decode().splitlines()]


def test_cli_writes_zstd_roundtrip(tmp_path, monkeypatch):
    auspice = _tree_json(tmp_path)
    out = tmp_path / "substitutions.jsonl.zst"
    _run_main(monkeypatch, auspice, out, level=10)
    # It is a real zstd frame (magic number), not plain text.
    assert out.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    recs = _read_zst(out)
    assert [(r["sub_nt"], r["sub_aa"], r["role"], r["split"]) for r in recs] == [
        ("C7A", "P3T", "nonsynonymous", "train"), ("C8G", "P3R", "nonsynonymous", "test")]


def test_cli_output_is_deterministic(tmp_path, monkeypatch):
    auspice = _tree_json(tmp_path)
    a, b = tmp_path / "a.zst", tmp_path / "b.zst"
    _run_main(monkeypatch, auspice, a, level=10)
    _run_main(monkeypatch, auspice, b, level=10)
    assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()
