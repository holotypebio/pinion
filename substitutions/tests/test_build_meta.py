"""Tests for build_meta: per-analysis meta.json counts, fingerprints and settings."""

import hashlib
import json
import sys

import build_meta

ROOT = "ACGTAC"


def _node(name, label, muts=(), children=()):
    n = {"name": name, "node_attrs": {"div": 0, "train_test": {"value": label}}}
    if muts:
        n["branch_attrs"] = {"mutations": {"nuc": list(muts)}}
    if children:
        n["children"] = list(children)
    return n


def _fixture(tmp_path):
    # Labeled (pruned) tree: R -> A (A1G) -> {A1 (C2T), A2 (G1C: ref G matches A's state)}, R -> B (A1T)
    labeled = {
        "version": "v2",
        "meta": {"genome_annotations": {"nuc": {"start": 1, "end": 6}, "CDS1": {"start": 1, "end": 6}}},
        "tree": _node("R", "train", children=[
            _node("A", "train", ["A1G"], children=[
                _node("A1", "test", ["C2T"]),
                _node("A2", "train", ["G1C", "T4A"]),   # T4A: parent has T -> consistent
            ]),
            _node("B", "test", ["C1T"]),                # ref C, but R has A at 1 -> 1 mismatch
        ]),
        "root_sequence": {"nuc": ROOT, "CDS1": "TY"},
    }
    tree = {"meta": {"updated": "2026-09-09"}, "tree": {"name": "R", "children": []}}   # the input tree
    paths = {}
    for key, obj in [("labeled", labeled), ("tree", tree)]:
        paths[key] = tmp_path / f"{key}.json"
        paths[key].write_text(json.dumps(obj))
    return paths


def test_tree_stats_and_fingerprints(tmp_path):
    paths = _fixture(tmp_path)
    settings = {"split": {"seed": 42}, "max_subs": 10}
    meta = build_meta.build_meta("x", str(paths["labeled"]), str(paths["tree"]), "local",
                                 "s3://bucket/x/tree.json", settings, built_at="2026-01-01T00:00:00Z")
    assert meta["schema"] == "substitutions-meta/2"
    assert meta["settings"] == settings
    assert meta["source"]["tree_updated"] == "2026-09-09"
    assert meta["source"]["sha256"] == hashlib.sha256(paths["tree"].read_bytes()).hexdigest()
    assert meta["outputs"]["auspice.json"]["bytes"] == paths["labeled"].stat().st_size
    assert "reroot" not in meta
    t = meta["tree"]
    assert not any(k.startswith("unpruned") for k in t)
    assert (t["nodes"], t["tips"]) == (5, 3)
    assert (t["train_nodes"], t["test_nodes"], t["train_tips"], t["test_tips"]) == (3, 2, 1, 2)
    assert t["branches_with_nuc_mutations"] == 4 and t["nuc_mutations"] == 5
    assert t["nuc_ref_mismatches"] == 1
    assert t["root_sequence"] == {"nuc": 6, "CDS1": 2}
    assert t["genome_annotations"] == ["CDS1", "nuc"]
    assert set(meta["build"]) == {"git_commit", "dirty", "built_at"}


def test_cli_writes_meta(tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    out = tmp_path / "meta.json"
    monkeypatch.setattr(sys, "argv", [
        "build_meta.py", "--analysis", "x", "--auspice", str(paths["labeled"]),
        "--source", str(paths["tree"]),
        "--source-type", "local", "--source-url", "data/x.json",
        "--settings", json.dumps({"cds": None}), "--output", str(out)])
    build_meta.main()
    meta = json.loads(out.read_text())
    assert meta["analysis"] == "x" and meta["source"]["type"] == "local"
    assert meta["settings"] == {"cds": None}
