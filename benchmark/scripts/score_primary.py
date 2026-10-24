#!/usr/bin/env python3
"""Score a pinned primary checkpoint directly on the benchmark's held-out fixations.

Run from the repository root, using the pinned manifold environment::

    python benchmark/scripts/score_primary.py \
        --manifest benchmark/source-data/s9/benchmark.yaml \
        --corpus s9/data/substitutions.jsonl.zst \
        --index benchmark/data/s9/examples/rows.json \
        --out benchmark/data/s9/primary/scores.json

The manifest's ``primary`` supplies config, checkpoint, their SHA256 pins, and
``manifold_ref``. CLI config/checkpoint paths may relocate those identical bytes.
Only the held-out stratification card is evaluated: no training, DFE, or historical
ablation results are involved. Keep all test records and the original batching in
the forward pass, then retain nonsynonymous rows for the benchmark. Manifold sums
their nucleotide probabilities onto the 19L amino-acid grid and renormalizes there.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "vendor"))
from candidates import enumerate_nt_candidates, translate  # noqa: E402

ROLE_CODE = {"nonsynonymous": 0, "synonymous": -1, "nonsense": -2}
ANCHOR_TOL = 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_file(path: Path, expected: str, name: str) -> str:
    got = sha256(path)
    if got != expected:
        raise ValueError(f"{name} {path}: sha256 {got} != pin {expected}")
    return got


def read_corpus(path: Path, pin: dict) -> list[dict]:
    """Check decompressed bytes and record count; retain test records in their order."""
    import zstandard as zstd

    h, n, rows = hashlib.sha256(), 0, []
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8", newline=""):
            h.update(line.encode("utf-8"))
            n += line.count("\n")
            if line.strip():
                row = json.loads(line)
                if row.get("split") == "test":
                    rows.append(row)
    if n != pin["records"] or h.hexdigest() != pin["decompressed_sha256"]:
        raise ValueError(f"corpus {path}: {n} records / {h.hexdigest()} != "
                         f"pin {pin['records']} / {pin['decompressed_sha256']}")
    return rows


def geometry(record: dict) -> tuple[int, int, int, int, str]:
    """19L, nonsyn candidate count, observed codon-path count, site and alternate AA."""
    nt, aa = record["orf_nt"], record["orf_aa"]
    if len(nt) != 3 * len(aa) or translate(nt) != aa:
        raise ValueError("corpus ORF nucleotide and amino-acid sequences disagree")
    pos, alt, _mu, role, keymap = enumerate_nt_candidates(nt)
    sub = record["sub_nt"]
    site = int(sub[1:-1]) - 1
    if not 0 <= site < len(nt) or nt[site] != sub[0]:
        raise ValueError(f"observed substitution {sub} disagrees with parent ORF")
    observed = keymap[(site, sub[-1])]
    if role[observed] != 0:
        raise ValueError(f"observed substitution {sub} is not nonsynonymous")
    k, a = pos[observed], alt[observed]
    n_ns = sum(r == 0 for r in role)
    paths = sum(r == 0 and p == k and b == a for p, b, r in zip(pos, alt, role))
    if record["sub_aa"] != f"{aa[k]}{k + 1}{a}":
        raise ValueError(f"observed amino-acid substitution {record['sub_aa']} disagrees with {sub}")
    return 19 * len(aa), n_ns, paths, k, a


def validate_index(test: list[dict], index: dict, manifest: dict) -> tuple[list[int], dict]:
    """Require exactly the nonsyn test rows, their identities and the same 19L pools."""
    recs = [i for i, r in enumerate(test) if r["role"] == "nonsynonymous"]
    rows = index["rows"]
    if [r["rec"] for r in rows] != recs:
        raise ValueError("examples index must contain every nonsynonymous test rec exactly once, in corpus order")
    if len(recs) != manifest["anchor"]["rows"]:
        raise ValueError(f"{len(recs)} nonsynonymous rows != anchor {manifest['anchor']['rows']}")
    expected_nonsyn = manifest["corpus"].get("nonsyn", {}).get("test", len(recs))
    if len(recs) != expected_nonsyn:
        raise ValueError("corpus nonsynonymous test count differs from its pin")
    geometries = {}
    for row in rows:
        rec = row["rec"]
        record = test[rec]
        g = geometry(record)
        geometries[rec] = g
        if (row["parent_id"], row["k"], row["alt"], row["grid"]) != (
                record["parent_id"], g[3], g[4], g[0]):
            raise ValueError(f"rec={rec}: examples index disagrees with corpus identity, observed AA or pool")
        parent = index["parents"][row["parent_id"]]
        if parent["wt"] != record["orf_aa"] or parent["frame"] != row["frame"]:
            raise ValueError(f"rec={rec}: examples parent/frame disagrees with corpus")
        if parent["cols"][row["k"]] != int(record["sub_aa_aln_pos"]) - 1:
            raise ValueError(f"rec={rec}: examples alignment coordinate disagrees with corpus")
        if row["frame"] not in manifest["frames"] or not row["clade"]:
            raise ValueError(f"rec={rec}: missing clade or unknown frame")
    if len({r["clade"] for r in rows}) != manifest["anchor"]["clades"]:
        raise ValueError("examples index held-out clade count differs from the manifest anchor")
    return recs, geometries


def check_manifold_source(package_dir: Path, expected_ref: str) -> dict:
    """Require the imported source tree to match the pinned Git revision, including local edits."""
    git_dir = package_dir
    def git(*args):
        return subprocess.check_output(["git", "-C", str(git_dir), *args], text=True).strip()

    root = Path(git("rev-parse", "--show-toplevel"))
    git_dir = root
    rel = package_dir.relative_to(root).as_posix()
    pin = git("rev-parse", "--verify", f"{expected_ref}^{{commit}}")
    changed = git("diff", "--name-only", pin, "--", rel)
    extra = git("ls-files", "--others", "--exclude-standard", "--", rel)
    if changed or extra:
        raise ValueError(f"imported manifold source differs from pinned {expected_ref}: "
                         f"{changed or extra}")
    if not git("ls-tree", pin, "--", rel):
        raise ValueError(f"imported manifold package {package_dir} is not tracked at {expected_ref}")
    return {"manifold_ref": pin, "manifold_head": git("rev-parse", "HEAD")}


def pack_scores(bundle: dict, test: list[dict], index: dict, manifest: dict,
                recs: list[int], geometries: dict, provenance: dict) -> dict:
    """Validate scored rows and projection identities before writing the compact paired seam."""
    rows = bundle["rows"]
    if bundle.get("alphabet") != "nt" or [r["rec"] for r in rows] != list(range(len(test))):
        raise ValueError("primary scorer did not return every nucleotide test record in corpus order")
    for i, (row, record) in enumerate(zip(rows, test)):
        if row["role"] != ROLE_CODE[record["role"]] or row.get("split") != "test":
            raise ValueError(f"rec={i}: primary role/split disagrees with the corpus")
    code, columns = [], {k: [] for k in ("ig_aa", "rq_aa", "ig_ns", "rq_ns")}
    for rec in recs:
        row = rows[rec]
        g19, n_ns, paths, _k, _a = geometries[rec]
        want_code = math.log(g19 / n_ns * paths)
        if not math.isfinite(float(row["ig_aa_code"])) or abs(row["ig_aa_code"] - want_code) > 1e-6:
            raise ValueError(f"rec={rec}: genetic-code reference disagrees with candidate geometry")
        for key in columns:
            value = float(row[key])
            if not math.isfinite(value) or (key.startswith("rq_") and not 0 < value <= 1):
                raise ValueError(f"rec={rec}: invalid {key}={value}")
            columns[key].append(round(value, 6))
        lo = row["ig_ns"] + math.log(g19 / n_ns)
        if row["ig_aa"] < lo - 1e-6 or (paths == 1 and abs(row["ig_aa"] - lo) > 1e-6):
            raise ValueError(f"rec={rec}: amino-acid projection violates codon-path algebra")
        code.append(round(want_code, 6))
    measured = {"ig_aa": float(np.mean(columns["ig_aa"])),
                "recall_aa": float(np.mean(np.asarray(columns["rq_aa"]) <= 0.1))}
    for key, expected in manifest["anchor"]["primary"].items():
        if abs(measured[key] - expected) > ANCHOR_TOL:
            raise ValueError(f"primary anchor {key}: {measured[key]:.6f} != {expected} (tol {ANCHOR_TOL})")
    if abs(float(np.mean(code)) - manifest["anchor"]["code_only"]["ig_aa"]) > ANCHOR_TOL:
        raise ValueError("genetic-code information gain differs from the manifest anchor")
    kappa = float(bundle["kappa"])
    if not math.isfinite(kappa):
        raise ValueError("primary returned a non-finite kappa")
    return {
        "_meta": {"generated_by": "benchmark/scripts/score_primary.py", "corpus": manifest["corpus"],
                  "n_rows": len(recs), "n_test_rows": len(test), "n_clades": manifest["anchor"]["clades"],
                  "recall_quantile": 0.1, "group_map": bundle["group_map"],
                  "kappa_by_group": bundle["kappa_by_group"], **provenance},
        "rec": recs,
        "clade": [r["clade"] for r in index["rows"]],
        "grid": [geometries[r][0] for r in recs],
        "ig_aa_code": code,
        "primary": {"label": manifest["primary"].get("label", "Primary"), "kappa": round(kappa, 6),
                    **columns},
    }


def run(args) -> None:
    manifest = yaml.safe_load(Path(args.manifest).read_text())
    pin = manifest["primary"]
    config = Path(args.config or pin["config"]).resolve()
    checkpoint = Path(args.checkpoint or pin["checkpoint"]).resolve()
    config_sha = check_file(config, pin["config_sha256"], "config")
    checkpoint_sha = check_file(checkpoint, pin["sha256"], "checkpoint")
    corpus = Path(args.corpus).resolve()
    test = read_corpus(corpus, manifest["corpus"])
    index_path = Path(args.index)
    index_bytes = index_path.read_bytes()
    index = json.loads(index_bytes)
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    recs, geometries = validate_index(test, index, manifest)
    print(f"pins OK: {len(test):,} test records; {len(recs):,} nonsynonymous fixations", flush=True)

    # Manifold's card functions choose CUDA when available. Hide it before imports for an explicit CPU run.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import manifold

    provenance = check_manifold_source(Path(manifold.__file__).resolve().parent, pin["manifold_ref"])
    import torch
    from manifold.eval import card
    from manifold.train_native.config_card import CardRunConfig
    from manifold.utils import load_config

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested, but CUDA is unavailable")
    cfg = load_config(str(config), [], schema=CardRunConfig)
    if cfg.data.alphabet != "nt":
        raise ValueError("the primary checkpoint must be evaluated with nucleotide candidates")
    gm = card.group_map(str(corpus), cfg.data.group)
    model = card.load_model(str(checkpoint), esmc_name=cfg.model.esmc_name, n_groups=max(1, len(gm)),
                            mu_head=cfg.model.mu_head, z_source=cfg.model.z_source,
                            fixation=cfg.model.fixation, alphabet=cfg.data.alphabet)
    print(f"scoring {checkpoint.name} on {'cuda' if torch.cuda.is_available() else 'cpu'} "
          f"with batch size {args.batch_size}", flush=True)
    bundle = card.strat_card(model, str(corpus), gm, group=cfg.data.group, bs=args.batch_size,
                             split="test", alphabet="nt")
    provenance.update(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                      config=str(config), config_sha256=config_sha, index_sha256=index_sha,
                      batch_size=args.batch_size, torch=str(torch.__version__),
                      device="cuda" if torch.cuda.is_available() else "cpu")
    out = pack_scores(bundle, test, index, manifest, recs, geometries, provenance)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".tmp")
    temporary.write_text(json.dumps(out, allow_nan=False) + "\n")
    temporary.replace(dest)
    print(f"wrote {dest}: primary ig_aa {np.mean(out['primary']['ig_aa']):.4f}, "
          f"recall_aa {np.mean(np.asarray(out['primary']['rq_aa']) <= 0.1):.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--index", required=True, help="benchmark examples/rows.json")
    ap.add_argument("--config", help="override the location of the identical pinned config")
    ap.add_argument("--checkpoint", help="override the location of the identical pinned checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", choices=("cuda", "cpu"), help="default: CUDA when available, otherwise CPU")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    try:
        run(args)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
