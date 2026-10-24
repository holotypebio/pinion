"""Regression tests for row identity, run provenance, and the published comparison.

The small join fixtures use a real compressed corpus and deliberately noncontiguous
test record IDs; these tests need no checkpoint, torch, or antiGen installation.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
import zstandard as zstd


ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmark" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


JOIN = load_script("build_scores")
TABLE = load_script("build_table")


@pytest.fixture
def inputs(tmp_path):
    records = [
        {"split": "train", "role": "nonsynonymous", "orf_nt": "ATG"},
        {"split": "test", "role": "synonymous", "orf_nt": "GCT"},
        {"split": "test", "role": "nonsynonymous", "orf_nt": "ATG"},
        {"split": "test", "role": "nonsynonymous", "orf_nt": "ATGATG"},
        {"split": "test", "role": "nonsynonymous", "orf_nt": "ATGATG"},
    ]
    corpus_bytes = ("\n".join(json.dumps(row) for row in records) + "\n").encode()
    corpus_path = tmp_path / "corpus.jsonl.zst"
    corpus_path.write_bytes(zstd.ZstdCompressor().compress(corpus_bytes))
    corpus_pin = {"path": str(corpus_path), "records": len(records),
                  "decompressed_sha256": hashlib.sha256(corpus_bytes).hexdigest()}
    manifest = {
        "antigen_ref": "a" * 40,
        "torch": "2.7",
        "corpus": corpus_pin,
        "frames": {"alpha": {"width": 1}, "beta": {"width": 2}},
        "bootstrap": {"unit": "heldout_clade", "seed": 0, "reps": 100},
        "anchor": {"rows": 3, "clades": 2, "primary": {"ig_aa": 2, "recall_aa": 2 / 3},
                   "code_only": {"ig_aa": 0.5}},
        "primary": {"sha256": "b" * 64, "config_sha256": "c" * 64, "manifold_ref": "d" * 40},
        "arms": [{"id": "antigen", "label": "antiGen", "model_type": "transformer",
                  "flags": {"epochs": 64, "report_epochs": [32, 64], "seed": 42}}],
    }
    index = {"rows": [
        {"rec": 1, "clade": "clade-B", "frame": "alpha", "grid": 19},
        {"rec": 2, "clade": "clade-A", "frame": "beta", "grid": 38},
        {"rec": 3, "clade": "clade-A", "frame": "beta", "grid": 38},
    ]}
    primary = {
        "_meta": {"generated_by": "benchmark/scripts/score_primary.py",
                  "checkpoint_sha256": manifest["primary"]["sha256"],
                  "config_sha256": manifest["primary"]["config_sha256"],
                  "manifold_ref": manifest["primary"]["manifold_ref"], "corpus": corpus_pin},
        "rec": [1, 2, 3], "clade": ["clade-B", "clade-A", "clade-A"], "grid": [19, 38, 38],
        "ig_aa_code": [0.5, 0.5, 0.5],
        "primary": {"label": "Primary", "ig_aa": [1, 2, 3], "rq_aa": [0.05, 0.15, 0.1]},
    }
    blocks = {
        "alpha": {"rec": [1], "grid": [19], "p_obs": [0.2], "n_above": [0], "n_eq": [1]},
        # Reverse the order inside beta: the join must use rec, never array position.
        "beta": {"rec": [3, 2], "grid": [38, 38], "p_obs": [0.4, 0.1],
                 "n_above": [5, 0], "n_eq": [1, 1]},
    }
    runs = {}
    for frame, block in blocks.items():
        selected = {"epoch": 63, **copy.deepcopy(block)}
        published = {"epoch": 31, **copy.deepcopy(block)}
        published["p_obs"] = [p / 2 for p in block["p_obs"]]
        runs[frame] = {
            "arm": "antigen", "frame": frame, "width": manifest["frames"][frame]["width"],
            "antigen_ref": manifest["antigen_ref"], "params": 100, "device": "cpu", "seed": 42,
            "epochs": 64, "minutes": 1,
            "budgets": {"32": published, "64": selected}, "selected": copy.deepcopy(selected),
            "final": {"epoch": 64, **copy.deepcopy(block)},
        }
    args = SimpleNamespace(manifest=tmp_path / "benchmark.yaml", primary=tmp_path / "primary.json",
                           index=tmp_path / "index.json", corpus=corpus_path, runs=tmp_path / "runs",
                           out=tmp_path / "scores.json")

    def write():
        args.manifest.write_text(yaml.safe_dump(manifest))
        args.index.write_text(json.dumps(index))
        primary["_meta"]["index_sha256"] = hashlib.sha256(args.index.read_bytes()).hexdigest()
        args.primary.write_text(json.dumps(primary))
        for frame, blob in runs.items():
            path = args.runs / "antigen" / frame / "rows.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(blob))

    write()
    return SimpleNamespace(args=args, manifest=manifest, primary=primary, index=index, runs=runs, write=write)


def test_join_pairs_by_record_and_preserves_primary_provenance(inputs):
    JOIN.run(inputs.args)
    scores = json.loads(inputs.args.out.read_text())
    assert scores["rec"] == [1, 2, 3]
    assert scores["clades"] == ["clade-A", "clade-B"]
    assert scores["clade"] == [1, 0, 0]
    assert scores["primary"] == inputs.primary["primary"]
    assert scores["_meta"]["primary_source"] == inputs.primary["_meta"]
    assert scores["arms"]["antigen"]["p_obs"] == [0.2, 0.1, 0.4]
    assert scores["arms"]["antigen_e32"]["p_obs"] == [0.1, 0.05, 0.2]
    assert scores["arms"]["antigen"]["headline"] is True
    assert scores["arms"]["antigen_e32"]["headline"] is False
    assert "one_phylum" not in scores


def test_join_accepts_legacy_phylum_and_selected_only_runs(inputs):
    # Original S9 runs predate shared frame names and separate reporting budgets.
    inputs.manifest["arms"][0]["flags"].pop("report_epochs")
    for blob in inputs.runs.values():
        blob["phylum"] = blob.pop("frame")
        blob.pop("budgets")
    inputs.write()
    JOIN.run(inputs.args)
    scores = json.loads(inputs.args.out.read_text())
    assert set(scores["arms"]) == {"antigen"}
    assert scores["arms"]["antigen"]["p_obs"] == [0.2, 0.1, 0.4]
    assert scores["arms"]["antigen"]["budget"] == 64
    assert scores["_meta"]["epochs"]["antigen"]["alpha"]["selected"] == 63
    assert scores["_meta"]["primary_source"] == inputs.primary["_meta"]


@pytest.mark.parametrize("field", ["checkpoint_sha256", "config_sha256", "manifold_ref", "index_sha256"])
def test_rejects_primary_provenance_from_another_run(inputs, field):
    primary = json.loads(inputs.args.primary.read_text())
    primary["_meta"][field] = "wrong"
    inputs.args.primary.write_text(json.dumps(primary))
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)
    assert not inputs.args.out.exists()


@pytest.mark.parametrize("location", ["primary", "index", "antigen"])
def test_rejects_duplicate_record_ids(inputs, location):
    if location == "primary":
        inputs.primary["rec"][1] = 1
    elif location == "index":
        inputs.index["rows"][1]["rec"] = 1
    else:
        inputs.runs["beta"]["budgets"]["64"]["rec"] = [3, 3]
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


@pytest.mark.parametrize("mismatch", ["clade", "grid", "missing_record", "frame_assignment"])
def test_rejects_mismatched_scoring_rows(inputs, mismatch):
    if mismatch == "clade":
        inputs.primary["clade"][0] = "clade-A"
    elif mismatch == "grid":
        inputs.primary["grid"][0] = 38
    elif mismatch == "missing_record":
        inputs.runs["beta"]["budgets"]["64"]["rec"][0] = 4
    else:
        # The complete set and 19L pools still agree; only frame ownership is wrong.
        alpha = inputs.runs["alpha"]["budgets"]["64"]
        beta = inputs.runs["beta"]["budgets"]["64"]
        alpha["rec"][0], alpha["grid"][0] = 2, 38
        beta["rec"][1], beta["grid"][1] = 1, 19
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


def test_rejects_smoke_run_as_full_epoch_budget(inputs):
    # A complete-looking 2-epoch run has all rows but must never stand in for 64 epochs.
    for blob in inputs.runs.values():
        smoke = {**copy.deepcopy(blob["selected"]), "epoch": 2}
        blob.update(epochs=2, selected=smoke, final=smoke, budgets={"2": smoke})
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


def test_rejects_checkpoint_selected_after_reported_budget(inputs):
    inputs.runs["alpha"]["budgets"]["32"]["epoch"] = 33
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


@pytest.mark.parametrize("field,value", [("arm", "other"), ("frame", "other"), ("width", 99), ("seed", 7)])
def test_rejects_antigen_run_with_wrong_identity(inputs, field, value):
    inputs.runs["alpha"][field] = value
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


@pytest.mark.parametrize("field,values", [
    ("p_obs", []), ("p_obs", [float("nan")]), ("p_obs", [-0.1]), ("p_obs", [1.1]),
    ("n_above", [-1]), ("n_above", [0.5]), ("n_above", [19]), ("n_eq", [0]),
])
def test_rejects_malformed_raw_probabilities_and_ranks(inputs, field, values):
    inputs.runs["alpha"]["budgets"]["64"][field] = values
    inputs.write()
    with pytest.raises((SystemExit, ValueError)):
        JOIN.run(inputs.args)


EXPECTED = {
    "s9": {
        "primary": ((2.7177, 2.5486, 2.8773), (0.9352, 0.9078, 0.9573)),
        "antigen": ((2.2145, 2.0441, 2.3762), (0.8656, 0.8293, 0.8962)),
        "antigen_delta": ((-0.5032, -0.5660, -0.4382), (-0.0696, -0.0868, -0.0526)),
    },
    "rubisco": {
        "primary": ((3.5903, 3.4064, 3.7580), (0.9229, 0.9061, 0.9384)),
        "antigen": ((3.3783, 3.1736, 3.5625), (0.9117, 0.8876, 0.9323)),
        "antigen_e32": ((3.2771, 3.0723, 3.4613), (0.9090, 0.8832, 0.9303)),
        "antigen_delta": ((-0.2120, -0.2603, -0.1690), (-0.0112, -0.0209, -0.0031)),
    },
}


@pytest.mark.parametrize("analysis", ["s9", "rubisco"])
def test_committed_tables_preserve_metrics_and_clade_paired_intervals(tmp_path, analysis):
    scores_path = ROOT / "benchmark" / "source-data" / analysis / "scores.json"
    out = tmp_path / "table.json"
    TABLE.run(SimpleNamespace(scores=scores_path, out=out))
    table = json.loads(out.read_text())
    for name, metrics in EXPECTED[analysis].items():
        if name == "primary":
            block = table["reference"]["primary"]
        elif name == "antigen_delta":
            block = table["arms"]["antigen"]["delta_vs_primary"]
        else:
            block = table["arms"][name]
        for metric, expected in zip(("ig_aa", "recall_aa"), metrics):
            assert tuple(block[metric][k] for k in ("value", "lo", "hi")) == expected
    assert table["reference"]["uniform"]["recall_aa"]["value"] == 0.1
    assert "one_phylum" not in table["reference"]
    assert "symmetric" not in table
    scores = json.loads(scores_path.read_text())
    assert table["_meta"]["primary_source"] == scores["_meta"]["primary_source"]


def test_table_rejects_derived_metrics_inconsistent_with_raw_scores(inputs):
    JOIN.run(inputs.args)
    scores = json.loads(inputs.args.out.read_text())
    scores["arms"]["antigen"]["ig_aa"][0] += 0.1
    inputs.args.out.write_text(json.dumps(scores))
    with pytest.raises(SystemExit, match="disagree"):
        TABLE.run(SimpleNamespace(scores=inputs.args.out, out=inputs.args.out.with_name("table.json")))
