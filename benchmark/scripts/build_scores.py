#!/usr/bin/env python3
"""Join independent checkpoint scores and the arms' runs on identical held-out AA-space rows.

Inputs are the pinned corpus, the examples index, primary scores produced by score_primary.py,
and one raw rows.json per arm/frame (antiGen's, and the laptop's context-free baseline from
score_context_free.py). No ablation score file is read. The output is staged in
benchmark/data/<analysis>/scores.json and can be promoted after review. ``--add-arm`` instead adds
one arm to committed scores, on their rows, without the primary's scores or antiGen's runs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import pathlib

import numpy as np
import yaml


RECALL_Q = 0.1                       # "top-10% recall" = antiGen's hit@10 (build_ablation_table.py)
ANCHOR_TOL = 1e-4                    # the manifest's anchors are the committed table's 4-decimal values
ARM_COLUMNS = ("what the arm produced: the observed cell's probability over the 19L pool, and how many cells "
               "score above it / tie with it")


def _f(x, nd=6):
    """Round for compact JSON; pass through None/non-finite as None."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def ig_aa(p_obs, grid) -> np.ndarray:
    """log P(observed) - log(1/19L), in nats above uniform on the amino-acid grid."""
    return np.log(np.maximum(np.asarray(p_obs, dtype=float), 1e-30) * np.asarray(grid, dtype=float))


def rq_aa(n_above, n_eq, grid) -> np.ndarray:
    """Midrank of the observed cell over the 19L pool, divided by 19L (manifold.eval.metrics)."""
    above = np.asarray(n_above, dtype=float)
    eq = np.asarray(n_eq, dtype=float)
    return (above + (eq + 1.0) / 2.0) / np.asarray(grid, dtype=float)


def corpus_grids(path: str, pin: dict) -> dict:
    """rec -> 19L for every held-out nonsynonymous record, from the pinned corpus, sha-checked."""
    import zstandard as zstd

    with open(path, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8").read()
    n, sha = text.count("\n"), hashlib.sha256(text.encode()).hexdigest()
    if n != pin["records"] or sha != pin["decompressed_sha256"]:
        raise SystemExit(f"corpus {path}: {n} records sha {sha[:16]}… != pin "
                         f"{pin['records']} / {pin['decompressed_sha256'][:16]}…")
    out, rec = {}, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["split"] != "test":
            continue
        if r["role"] == "nonsynonymous":
            out[rec] = 19 * (len(r["orf_nt"]) // 3)
        rec += 1
    return out


def validate_block(block: dict, expected_recs: set, index: dict, name: str) -> None:
    """Reject incomplete, misassigned or invalid raw predictions before pooling frames."""
    cols = ("rec", "p_obs", "n_above", "n_eq", "grid")
    if any(len(block[key]) != len(expected_recs) for key in cols):
        raise SystemExit(f"{name}: prediction column lengths differ from frame row count")
    if len(set(block["rec"])) != len(block["rec"]) or set(block["rec"]) != expected_recs:
        raise SystemExit(f"{name}: prediction rows differ from their frame")
    for rec, p, above, ties, grid in zip(*(block[key] for key in cols)):
        if grid != index[rec]["grid"]:
            raise SystemExit(f"{name}: rec={rec} pool differs from index")
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise SystemExit(f"{name}: rec={rec} invalid probability")
        if (not isinstance(above, int) or not isinstance(ties, int)
                or above < 0 or ties < 1 or above + ties > grid):
            raise SystemExit(f"{name}: rec={rec} invalid rank counts")


def load_arm(arm: dict, man: dict, runs: pathlib.Path, recs: list, by_rec: dict, grid: list,
             index_sha: str) -> tuple[dict, dict]:
    """One manifest arm's raw per-frame runs, validated and pooled onto the rows: {scores-arm id: block} and
    {scores-arm id: per-frame epochs}. One scores-arm per epoch budget. A run that declares `report_epochs` saves
    a per-row block for each budget, each holding the best epoch at or below it, so one training pass yields
    antiGen's published 32 and any longer budget together. The manifest's own `epochs` is the headline budget
    and keeps the bare arm id; the others get an `_e<budget>` suffix."""
    frames = sorted(man["frames"])
    arms, epochs = {}, {}
    aid = arm["id"]
    blobs, ep = {}, {}
    for fr in frames:
        path = runs / aid / fr / "rows.json"
        if not path.exists():
            raise SystemExit(f"missing {path} — run benchmark/scripts/run_benchmark.sh <analysis>")
        blob = json.loads(path.read_text())
        if arm["model_type"] == "context_free":
            # fitted on the laptop from the primary's own pins: its mutation head, corpus and row index
            if (blob.get("model_type") != "context_free"
                    or blob.get("checkpoint_sha256") != man["primary"]["sha256"]
                    or blob.get("corpus_sha256") != man["corpus"]["decompressed_sha256"]
                    or blob.get("index_sha256") != index_sha):
                raise SystemExit(f"{path}: context-free run's checkpoint, corpus or index differs from the manifest")
            expected_epochs, expected_budgets = 0, {"0"}
            if blob["arm"] != aid or blob["frame"] != fr or blob["width"] != man["frames"][fr]["width"]:
                raise SystemExit(f"{path}: arm/frame/width differs from manifest")
        else:
            if blob["antigen_ref"] != man["antigen_ref"]:
                raise SystemExit(f"{path}: antigen_ref {blob['antigen_ref'][:7]} != manifest "
                                 f"{man['antigen_ref'][:7]}")
            flags = arm.get("flags") or {}
            if "index_sha256" in blob and blob["index_sha256"] != index_sha:
                raise SystemExit(f"{path}: antiGen index hash differs from primary")
            if "flags" in blob and blob["flags"] != flags:
                raise SystemExit(f"{path}: antiGen training flags differ from manifest")
            expected_epochs = 0 if arm.get("train") is False else int(flags["epochs"])
            expected_budgets = {str(b) for b in flags.get("report_epochs", [])} | {str(expected_epochs)}
            if (blob["arm"] != aid or blob.get("frame", blob.get("phylum")) != fr
                    or blob["width"] != man["frames"][fr]["width"]
                    or blob["seed"] != int(flags.get("seed", 42))):
                raise SystemExit(f"{path}: arm/frame/width/seed differs from manifest")
        if blob["epochs"] != expected_epochs or blob["final"]["epoch"] != expected_epochs:
            raise SystemExit(f"{path}: epoch budget differs from manifest (possibly smoke output)")
        # `budgets` was added with report_epochs; older runs carry only the headline `selected` block.
        if "budgets" not in blob:
            blob["budgets"] = {str(blob["epochs"]): blob["selected"]}
        if set(blob["budgets"]) != expected_budgets:
            raise SystemExit(f"{path}: report budgets differ from manifest")
        frame_recs = {r for r in recs if by_rec[r]["frame"] == fr}
        for budget, block in list(blob["budgets"].items()) + [(str(expected_epochs), blob["final"])]:
            if not 0 <= block["epoch"] <= int(budget):
                raise SystemExit(f"{path}: selected epoch exceeds budget")
            validate_block(block, frame_recs, by_rec, str(path))
        blobs[fr] = blob
        fin = blob["final"]
        ep[fr] = {"final": fin["epoch"], "epochs": blob["epochs"], "params": blob["params"],
                  "minutes": blob["minutes"], "device": blob["device"], "torch": blob.get("torch"),
                  "selected": {b: blk["epoch"] for b, blk in blob["budgets"].items()},
                  "final_ig_aa": _f(float(np.mean(ig_aa(fin["p_obs"], fin["grid"])))),
                  "final_recall_aa": _f(float(np.mean(
                      rq_aa(fin["n_above"], fin["n_eq"], fin["grid"]) <= RECALL_Q)))}
    budget_sets = {tuple(sorted(b["budgets"], key=int)) for b in blobs.values()}
    if len(budget_sets) != 1:
        raise SystemExit(f"arm {aid}: frames disagree on epoch budgets {budget_sets}")
    budgets = list(budget_sets.pop())
    headline = str(blobs[frames[0]]["epochs"])
    if headline not in budgets:
        raise SystemExit(f"arm {aid}: headline budget {headline} not among {budgets}")

    for b in budgets:
        sid = aid if b == headline else f"{aid}_e{b}"
        label = arm["label"] if b == headline else f"antiGen transformer ({b}-epoch budget)"
        pool: dict[int, dict] = {}
        for fr in frames:
            blk = blobs[fr]["budgets"][b]
            for i, rec in enumerate(blk["rec"]):
                if rec in pool:
                    raise SystemExit(f"arm {sid}: rec={rec} scored by more than one frame")
                pool[rec] = {"p_obs": blk["p_obs"][i], "n_above": blk["n_above"][i],
                             "n_eq": blk["n_eq"][i], "grid": blk["grid"][i]}
        missing = [r for r in recs if r not in pool]
        if missing:
            raise SystemExit(f"arm {sid}: {len(missing)} rows unscored, e.g. {missing[:3]}")
        if len(pool) != len(recs):
            raise SystemExit(f"arm {sid}: scored {len(pool)} rows != {len(recs)}")
        for rec, g in zip(recs, grid):
            if pool[rec]["grid"] != g:
                raise SystemExit(f"arm {sid} rec={rec}: pool {pool[rec]['grid']} != {g}")
        p_obs = [pool[r]["p_obs"] for r in recs]
        n_above = [pool[r]["n_above"] for r in recs]
        n_eq = [pool[r]["n_eq"] for r in recs]
        ig = ig_aa(p_obs, grid)
        rq = rq_aa(n_above, n_eq, grid)
        arms[sid] = {"label": label, "model_type": arm["model_type"], "budget": int(b),
                     "headline": b == headline,
                     "p_obs": [float(f"{v:.9g}") for v in p_obs],
                     "n_above": [int(v) for v in n_above], "n_eq": [int(v) for v in n_eq],
                     "ig_aa": [_f(v) for v in ig], "rq_aa": [_f(v) for v in rq]}
        epochs[sid] = {fr: dict(ep[fr], selected=ep[fr]["selected"][b]) for fr in frames}
        print(f"  {sid:14s} ig_aa {ig.mean():7.4f}  recall_aa "
              f"{float((rq <= RECALL_Q).mean()):.4f}  "
              f"({', '.join(f'{fr}:e' + str(ep[fr]['selected'][b]) for fr in frames)})", flush=True)

    return arms, epochs


def run(args) -> None:
    man = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    scored = json.loads(pathlib.Path(args.primary).read_text())
    index = json.loads(pathlib.Path(args.index).read_text())

    # The independently scored checkpoint supplies the row spine and primary columns.
    recs = scored["rec"]
    clade_ids = scored["clade"]
    primary = scored["primary"]
    if recs != sorted(set(recs)):
        raise SystemExit("primary: record IDs must be unique and in corpus order")
    if not (len(recs) == len(clade_ids) == len(scored["grid"]) == len(scored["ig_aa_code"])
            == len(primary["ig_aa"]) == len(primary["rq_aa"])):
        raise SystemExit("primary: row count disagrees with amino-acid columns")
    if len(recs) != man["anchor"]["rows"]:
        raise SystemExit(f"primary has {len(recs)} nonsyn rows != anchor {man['anchor']['rows']}")
    source = scored["_meta"]
    for key in ("config_sha256", "manifold_ref"):
        if source.get(key) != man["primary"][key]:
            raise SystemExit(f"primary {key} differs from manifest")
    if source.get("index_sha256") != hashlib.sha256(pathlib.Path(args.index).read_bytes()).hexdigest():
        raise SystemExit("primary index hash differs from examples index")
    if source["checkpoint_sha256"] != man["primary"]["sha256"]:
        raise SystemExit("primary checkpoint hash differs from manifest")
    if source["corpus"]["decompressed_sha256"] != man["corpus"]["decompressed_sha256"]:
        raise SystemExit("primary corpus hash differs from manifest")
    for key in ("ig_aa", "rq_aa"):
        if not np.isfinite(primary[key]).all():
            raise SystemExit(f"primary {key}: nonfinite value")
    if any(not 0 < q <= 1 for q in primary["rq_aa"]):
        raise SystemExit("primary rq_aa outside (0, 1]")
    if not np.isfinite(scored["ig_aa_code"]).all():
        raise SystemExit("genetic code: nonfinite value")

    got_primary = {"ig_aa": float(np.mean(primary["ig_aa"])),
                   "recall_aa": float(np.mean(np.asarray(primary["rq_aa"]) <= RECALL_Q))}
    for key, want in man["anchor"]["primary"].items():
        if abs(got_primary[key] - want) > ANCHOR_TOL:
            raise SystemExit(f"anchor: primary {key} {got_primary[key]:.6f} != manifest {want} "
                             f"(tol {ANCHOR_TOL})")
    got_code = float(np.mean(scored["ig_aa_code"]))
    if abs(got_code - man["anchor"]["code_only"]["ig_aa"]) > ANCHOR_TOL:
        raise SystemExit(f"anchor: code_only ig_aa {got_code:.6f} != manifest "
                         f"{man['anchor']['code_only']['ig_aa']}")
    print(f"anchor OK: primary ig_aa {got_primary['ig_aa']:.4f} recall_aa {got_primary['recall_aa']:.4f}, "
          f"genetic code {got_code:.4f} ({len(recs):,} rows)", flush=True)

    # --- the examples index must describe exactly those rows, with the same clades ---
    by_rec = {r["rec"]: r for r in index["rows"]}
    if len(by_rec) != len(index["rows"]):
        raise SystemExit("examples index contains duplicate record IDs")
    if sorted(by_rec) != sorted(recs):
        raise SystemExit("examples index rows differ from the checkpoint scorer's nonsynonymous rows")
    for rec, cid in zip(recs, clade_ids):
        if by_rec[rec]["clade"] != cid:
            raise SystemExit(f"rec={rec}: clade {by_rec[rec]['clade']} != primary {cid}")
    grid = [by_rec[r]["grid"] for r in recs]
    frame = [by_rec[r]["frame"] for r in recs]
    if grid != scored["grid"]:
        raise SystemExit("primary grid differs from examples index")

    # --- the pool identity: 19L recomputed independently from the pinned corpus ---
    want_grid = corpus_grids(args.corpus, man["corpus"])
    if set(want_grid) != set(recs):
        raise SystemExit("primary rows differ from corpus nonsynonymous records")
    bad = [r for r in recs if want_grid.get(r) != by_rec[r]["grid"]]
    if bad:
        r = bad[0]
        raise SystemExit(f"pool mismatch on {len(bad)} rows, e.g. rec={r}: scored over "
                         f"{by_rec[r]['grid']} cells, corpus says {want_grid.get(r)}")
    print(f"pool OK: every row's candidate count is the corpus's 19L "
          f"({min(grid):,}–{max(grid):,} cells)", flush=True)

    # --- the arms ---
    arms, epochs = {}, {}
    for arm in man["arms"]:
        a, e = load_arm(arm, man, pathlib.Path(args.runs), recs, by_rec, grid, source["index_sha256"])
        arms.update(a)
        epochs.update(e)
    frames = sorted(man["frames"])

    # --- reindex the clades the nonsyn pool actually has, so the bootstrap draws only those ---
    uniq = sorted(set(clade_ids))
    cmap = {c: i for i, c in enumerate(uniq)}
    if len(uniq) != man["anchor"]["clades"]:
        raise SystemExit(f"{len(uniq)} held-out clades != anchor {man['anchor']['clades']}")

    out = {
        "_meta": {
            "generated_by": "benchmark/scripts/build_scores.py",
            "primary_source": source,
            "antigen_ref": man["antigen_ref"], "antigen_torch_requirement": man["torch"],
            "corpus": man["corpus"], "bootstrap": man["bootstrap"], "anchor": man["anchor"],
            "n_rows": len(recs), "n_clades": len(uniq), "recall_quantile": RECALL_Q,
            "frames": {f: man["frames"][f] | {"n_rows": sum(1 for x in frame if x == f)}
                       for f in frames},
            "epochs": epochs,
            "columns": {
                "rec": "index of the record within the held-out split (the held-out corpus join key)",
                "clade": "index into `clades` — the held-out clade the record's branch falls in",
                "frame": "which frame's antiGen model scored the row (one model per alignment)",
                "grid": "19L, the amino-acid candidate pool size of the row's parent protein",
                "arms.*.p_obs/n_above/n_eq": ARM_COLUMNS,
                "arms.*.ig_aa": "log(p_obs * 19L), nats above uniform on the grid (derived)",
                "arms.*.rq_aa": "(n_above + (n_eq+1)/2) / 19L, the midrank quantile (derived)",
                "primary.ig_aa/rq_aa": "our primary model independently evaluated from its pinned checkpoint",
                "code_only.ig_aa": "amino-acid-space info gain of the genetic code alone, no model",
            },
        },
        "clades": uniq,
        "rec": recs,
        "clade": [cmap[c] for c in clade_ids],
        "frame": frame,
        "grid": grid,
        "primary": {"label": primary["label"], "ig_aa": primary["ig_aa"], "rq_aa": primary["rq_aa"]},
        "code_only": {"ig_aa": scored["ig_aa_code"]},
        "arms": arms,
    }
    dest = pathlib.Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {dest}", flush=True)
    print(f"  {len(recs):,} rows, {len(uniq)} clades, {len(arms)} arms "
          f"+ primary and the genetic-code column", flush=True)


def add_arm(args) -> None:
    """Join one more manifest arm onto committed scores, on their rows, leaving every other column untouched.

    For an arm scored after the full join (the laptop's context-free baseline): it needs that arm's raw runs and
    the examples index the committed scores were joined on, not the primary's scores or antiGen's runs."""
    man = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    scores = json.loads(pathlib.Path(args.scores).read_text())
    index_bytes = pathlib.Path(args.index).read_bytes()
    index = json.loads(index_bytes)
    meta, source = scores["_meta"], scores["_meta"]["primary_source"]
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    if index_sha != source["index_sha256"]:
        raise SystemExit("examples index differs from the one the committed scores were joined on")
    if (meta["corpus"]["decompressed_sha256"] != man["corpus"]["decompressed_sha256"]
            or source["checkpoint_sha256"] != man["primary"]["sha256"]):
        raise SystemExit("committed scores' corpus or primary checkpoint differs from the manifest")
    recs, grid = scores["rec"], scores["grid"]
    by_rec = {r["rec"]: r for r in index["rows"]}
    if (sorted(by_rec) != sorted(recs) or [by_rec[r]["grid"] for r in recs] != grid
            or [by_rec[r]["frame"] for r in recs] != scores["frame"]
            or [by_rec[r]["clade"] for r in recs] != [scores["clades"][c] for c in scores["clade"]]):
        raise SystemExit("examples index rows differ from the committed scores' rows, pools, frames or clades")
    arm = next((a for a in man["arms"] if a["id"] == args.add_arm), None)
    if arm is None:
        raise SystemExit(f"no arm {args.add_arm!r} in {args.manifest}")
    new_arms, new_epochs = load_arm(arm, man, pathlib.Path(args.runs), recs, by_rec, grid, index_sha)
    scores["arms"].update(new_arms)
    meta["epochs"].update(new_epochs)
    meta["columns"]["arms.*.p_obs/n_above/n_eq"] = ARM_COLUMNS
    dest = pathlib.Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        json.dump(scores, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {dest}: added {', '.join(new_arms)} on {len(recs):,} rows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="benchmark/source-data/<analysis>/benchmark.yaml")
    ap.add_argument("--runs", required=True, help="benchmark/data/<analysis>/runs (<arm>/<frame>/rows.json)")
    ap.add_argument("--index", required=True,
                    help="benchmark/data/<analysis>/examples/rows.json from build_examples")
    ap.add_argument("--primary", help="independent checkpoint scores from score_primary.py (full join)")
    ap.add_argument("--corpus", help="the pinned pooled corpus, .jsonl.zst (full join)")
    ap.add_argument("--add-arm", help="instead of the full join, add this manifest arm to --scores")
    ap.add_argument("--scores", help="committed scores.json that --add-arm extends")
    ap.add_argument("--out", required=True,
                    help="benchmark/data/<analysis>/scores.json (promote by hand)")
    args = ap.parse_args()
    if args.add_arm:
        if not args.scores:
            ap.error("--add-arm needs --scores")
        add_arm(args)
    else:
        if not (args.primary and args.corpus):
            ap.error("the full join needs --primary and --corpus")
        run(args)


if __name__ == "__main__":
    main()
