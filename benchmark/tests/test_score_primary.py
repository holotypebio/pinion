"""Small regression checks for the checkpoint/corpus/index seam, without a GPU."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_primary.py"
spec = importlib.util.spec_from_file_location("score_primary", SCRIPT)
primary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(primary)


@pytest.fixture
def fixture():
    # F->L has several nucleotide paths; M->V has exactly one. Include a synonymous
    # record first so that confusing nonsyn-row offsets with test-rec IDs is caught.
    base = {"orf_nt": "ATGTTT", "orf_aa": "MF", "split": "test", "parent_id": "p"}
    test = [base | {"role": "synonymous", "sub_nt": "T6C", "sub_aa": "F2F", "sub_aa_aln_pos": 2},
            base | {"role": "nonsynonymous", "sub_nt": "T4C", "sub_aa": "F2L", "sub_aa_aln_pos": 2},
            base | {"role": "nonsynonymous", "sub_nt": "A1G", "sub_aa": "M1V", "sub_aa_aln_pos": 1}]
    index = {"parents": {"p": {"wt": "MF", "frame": "test", "cols": [0, 1]}},
             "rows": [{"rec": 1, "parent_id": "p", "frame": "test", "k": 1, "alt": "L",
                       "grid": 38, "clade": "c"},
                      {"rec": 2, "parent_id": "p", "frame": "test", "k": 0, "alt": "V",
                       "grid": 38, "clade": "c"}]}
    manifest = {"frames": {"test": {}}, "corpus": {"nonsyn": {"test": 2}},
                "primary": {"label": "Test primary"},
                "anchor": {"rows": 2, "clades": 1, "primary": {}, "code_only": {}}}
    recs, geom = primary.validate_index(test, index, manifest)
    # A uniform nucleotide-nonsyn distribution projects to codon-path counts,
    # not a uniform amino-acid distribution. Build the grid independently by keys.
    positions, alts, _, roles, _ = primary.enumerate_nt_candidates("ATGTTT")
    counts = {}
    for k, a, role in zip(positions, alts, roles):
        if role == 0:
            counts[k, a] = counts.get((k, a), 0) + 1
    n_ns = sum(counts.values())
    probabilities = np.array(list(counts.values()) + [0] * (38 - len(counts))) / n_ns
    rows = [{"rec": 0, "role": -1, "split": "test"}]
    for rec in recs:
        g19, count, paths, k, a = geom[rec]
        p_obs = counts[k, a] / n_ns
        rq = (sum(probabilities > p_obs) + (sum(probabilities == p_obs) + 1) / 2) / g19
        gain = math.log(g19 * p_obs)
        rows.append({"rec": rec, "role": 0, "split": "test", "ig_ns": 0.,
                     "rq_ns": (count + 1) / (2 * count), "ig_aa": gain, "rq_aa": rq,
                     "ig_aa_code": gain})
    bundle = {"alphabet": "nt", "rows": rows, "kappa": 1., "group_map": {"test": 0},
              "kappa_by_group": {"test": 1.}}
    manifest["anchor"]["primary"] = {"ig_aa": np.mean([r["ig_aa"] for r in rows[1:]]),
                                        "recall_aa": np.mean([r["rq_aa"] <= .1 for r in rows[1:]])}
    manifest["anchor"]["code_only"] = {"ig_aa": manifest["anchor"]["primary"]["ig_aa"]}
    return test, index, manifest, recs, geom, bundle


def test_projection_and_test_rec_identity(fixture):
    test, index, manifest, recs, geom, bundle = fixture
    out = primary.pack_scores(bundle, test, index, manifest, recs, geom, {})
    assert out["rec"] == [1, 2]
    assert out["grid"] == [38, 38]
    assert geom[1][2] > 1 and geom[2][2] == 1
    assert out["primary"]["ig_aa"] == out["ig_aa_code"]
    assert out["primary"]["ig_aa"][0] > out["primary"]["ig_aa"][1]


@pytest.mark.parametrize("change", ["duplicate", "parent", "grid", "alternate", "coordinate"])
def test_index_rejects_wrong_pairing(fixture, change):
    test, index, manifest, *_ = fixture
    index = deepcopy(index)
    if change == "duplicate":
        index["rows"][1] = deepcopy(index["rows"][0])
    elif change == "parent":
        index["rows"][0]["parent_id"] = "other"
    elif change == "grid":
        index["rows"][0]["grid"] = 40
    elif change == "alternate":
        index["rows"][0]["alt"] = "A"
    else:
        index["parents"]["p"]["cols"][1] = 10
    with pytest.raises(ValueError):
        primary.validate_index(test, index, manifest)


@pytest.mark.parametrize("field", ["ig_aa", "ig_aa_code", "rec", "role"])
def test_scores_reject_projection_or_record_drift(fixture, field):
    test, index, manifest, recs, geom, bundle = fixture
    bundle = deepcopy(bundle)
    bundle["rows"][2][field] -= 1
    with pytest.raises(ValueError):
        primary.pack_scores(bundle, test, index, manifest, recs, geom, {})


def test_manifold_pin_covers_dirty_and_untracked_source(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Test")
    package = tmp_path / "src" / "manifold"
    package.mkdir(parents=True)
    source = package / "__init__.py"
    source.write_text("PINNED = True\n")
    git("add", "src")
    git("commit", "-qm", "test fixture")
    ref = git("rev-parse", "HEAD")
    assert primary.check_manifold_source(package, ref)["manifold_ref"] == ref
    source.write_text("PINNED = False\n")
    with pytest.raises(ValueError, match="differs from pinned"):
        primary.check_manifold_source(package, ref)
    source.write_text("PINNED = True\n")
    (package / "new.py").write_text("CHANGED = True\n")
    with pytest.raises(ValueError, match="differs from pinned"):
        primary.check_manifold_source(package, ref)
