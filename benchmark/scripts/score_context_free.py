#!/usr/bin/env python3
"""Score the context-free mutation-selection baseline on the benchmark's held-out amino-acid rows (laptop).

The baseline is the classical mutation-selection model, with no epistasis: each alignment column i has one
amino-acid fitness profile beta_i(v), shared across the whole tree, and a change r -> v there has
gamma = beta_i(v) - beta_i(r) whatever the rest of the sequence is. A parent's single-nucleotide candidates are
weighted mu(m) * phi(gamma(m)), with mu the primary checkpoint's DNA-only mutation head and phi Kimura's fixation
law, exactly as in the primary. It is the context-free model of the rubisco context-dependence analysis, and this
reuses that analysis's code (rubisco/scripts/context_gain.py): the tree walk, the mutation head, the fit and the
validation carve.

One coordinate frame (alignment) at a time, as antiGen is run:
  * a manifest arm with ``beta`` loads committed profiles (rubisco: context_gain.json, the paper's baseline) and
    checks its held-out nucleotide-space numbers against that file's;
  * an arm with ``fit`` fits the frame's profiles here the same way: context_gain.fit_beta on the frame's training
    substitutions, the L2 penalty chosen on whole held-out families (GTDB families for S9, from the pinned
    taxonomy, a node's family being the majority family of its descendant tips), then refit on all training data.

Scoring follows manifold's stratification card: probabilities over the nonsynonymous candidates are summed onto
the parent's 19L grid of single amino-acid changes and renormalized; cells no candidate reaches stay at zero. The
row keeps the observed cell's probability and how many cells score above it or tie with it (itself included), the
raw form build_scores.py joins, so ig_aa = log(p_obs * 19L) and rq_aa is the midrank quantile. Candidates at a
residue with no alignment column have no profile and are left out, as in context_gain.

Writes <out-dir>/rows.json in the raw-run format build_scores.py joins, and a one-line curve.jsonl.

    score_context_free.py run --manifest benchmark/source-data/s9/benchmark.yaml --frame actino \\
        --index benchmark/data/s9/examples/rows.json --out-dir benchmark/data/s9/runs/context_free/actino
    score_context_free.py self-test
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rubisco" / "scripts"))
import context_gain as cg  # noqa: E402  (also puts scripts/vendor on the path)
from candidates import enumerate_nt_candidates  # noqa: E402

ARM = "context_free"
RECALL_Q = 0.1
ANCHOR_TOL = 1e-4


# ---------------------------------------------------------------------------- inputs

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_corpus(path, pin: dict) -> list[dict]:
    """Every record, checked against the manifest's pin (decompressed sha256 and record count)."""
    import zstandard as zstd

    with open(path, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8").read()
    n, sha = text.count("\n"), hashlib.sha256(text.encode()).hexdigest()
    if n != pin["records"] or sha != pin["decompressed_sha256"]:
        raise SystemExit(f"corpus {path}: {n} records / {sha[:16]} != pin {pin['records']} / "
                         f"{pin['decompressed_sha256'][:16]}")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def tip_families(auspice: dict, tax_path) -> dict:
    """node_id -> the majority GTDB family of the node's descendant tips (None when no tip has one)."""
    order, leaf_fam, stack = [], [], [auspice["tree"]]
    while stack:                                                     # preorder: a subtree's tips are contiguous
        node = stack.pop()
        attrs = node.get("node_attrs", {})
        kids = node.get("children") or []
        order.append((cg._attr(attrs, "node_id"), len(leaf_fam), node))
        if not kids:
            leaf_fam.append(cg._attr(attrs, "genome_id"))
        stack.extend(reversed(kids))
    want = {}
    for i, g in enumerate(leaf_fam):
        if g:
            acc = g.split("_", 1)[1] if "_" in g else g              # actinomycetota_GCF_000015005.1
            want.setdefault(acc.rsplit(".", 1)[0], []).append(i)
    fam = [None] * len(leaf_fam)
    with gzip.open(tax_path, "rt") as fh:
        for line in fh:
            acc, tax = line.rstrip("\n").split("\t")
            for i in want.get(acc[3:].rsplit(".", 1)[0], ()):        # RS_GCF_000015005.1
                fam[i] = dict(r.split("__", 1) for r in tax.split(";")).get("f") or None
    names = sorted({f for f in fam if f})
    code = np.array([names.index(f) if f else -1 for f in fam])
    sizes = _subtree_leaves(auspice["tree"])                         # a node's tips: [its offset, + its size)
    out = {}
    for (nid, start, node) in order:
        stop = start + sizes[id(node)]
        c = code[start:stop]
        c = c[c >= 0]
        out[nid] = names[int(np.bincount(c).argmax())] if c.size else None
    return out


def _subtree_leaves(root) -> dict:
    """id(node) -> number of descendant tips, iteratively."""
    sizes, stack = {}, [(root, False)]
    while stack:
        node, done = stack.pop()
        kids = node.get("children") or []
        if done:
            sizes[id(node)] = sum(sizes[id(k)] for k in kids) if kids else 1
        else:
            stack.append((node, True))
            stack.extend((k, False) for k in kids)
    return sizes


# ---------------------------------------------------------------------------- the model and its scores

def nonsyn_pool(orf_nt: str, orf_aa: str, k2c: np.ndarray, w: np.ndarray, beta: np.ndarray):
    """The parent's nonsynonymous candidates that have a column: their residue, alternate amino acid, and log
    weight log mu + log phi(gamma); plus the nucleotide keymap and each full-enumeration index's pool slot."""
    pos, alt, mu_type, role, keymap = enumerate_nt_candidates(orf_nt)
    pos, mu_type, role = np.asarray(pos), np.asarray(mu_type), np.asarray(role)
    col = np.where(pos < len(k2c), np.asarray(k2c)[np.minimum(pos, len(k2c) - 1)], -1)
    keep = (role == 0) & (col >= 0)
    slot = np.full(len(pos), -1, dtype=np.int64)
    slot[keep] = np.arange(int(keep.sum()))
    k, c = pos[keep], col[keep]
    ref = np.array([cg.AA_IDX[orf_aa[i]] for i in k], dtype=np.int64)
    var = np.array([cg.AA_IDX[a] for a, m in zip(alt, keep) if m], dtype=np.int64)
    lw = np.log(np.clip(np.asarray(w)[mu_type[keep]], 1e-30, None)) + cg.log_phi(beta[c, var] - beta[c, ref])
    return k, ref, var, lw, keymap, slot, int((role == 0).sum())


def score_row(record: dict, k2c: np.ndarray, w: np.ndarray, beta: np.ndarray) -> dict:
    """One held-out fixation: nucleotide-space nonsyn info gain and rank (context_gain's pool), and the
    amino-acid-space observed probability, cells above and ties on the 19L grid (manifold's projection)."""
    orf_nt, orf_aa = record["orf_nt"], record["orf_aa"]
    k, ref, var, lw, keymap, slot, n_ns_all = nonsyn_pool(orf_nt, orf_aa, k2c, w, beta)
    sub = record["sub_nt"]
    t = int(slot[keymap[(int(sub[1:-1]) - 1, sub[-1])]])
    if t < 0:
        raise SystemExit(f"observed {sub} is not a nonsynonymous candidate with a column (parent {record['parent_id']})")
    p = np.exp(lw - lw.max())
    p /= p.sum()
    L = len(orf_aa)
    cell = 19 * k + var - (var > ref)
    p_aa = np.zeros(19 * L)
    np.add.at(p_aa, cell, p)
    p_aa /= p_aa.sum()
    po = p_aa[cell[t]]
    return {"p_obs": float(po), "n_above": int((p_aa > po).sum()), "n_eq": int((p_aa == po).sum()),
            "grid": 19 * L, "ig_ns": cg.info_gain(p, t), "rq_ns": cg.rank_quantile(p, t),
            "excluded": n_ns_all - len(k)}


def load_beta(path, width: int) -> tuple[np.ndarray, dict]:
    """Committed centered profiles (context_gain.json: {"beta": {column: [20]}}) as a width x 20 array."""
    blob = json.loads(pathlib.Path(path).read_text())
    if blob["_meta"]["n_sites"] != width:
        raise SystemExit(f"{path}: profiles cover {blob['_meta']['n_sites']} columns, frame has {width}")
    beta = np.zeros((width, cg.N_AA))
    for s, row in blob["beta"].items():
        beta[int(s)] = row
    return beta, blob


def canonical_parents(records: list[dict], res2col: dict) -> dict:
    """parent_id -> representative parent_id, collapsing parents that share an ORF and column map.

    The context-free pool is a function of the parent ORF alone: its candidates come from ``orf_nt``, mu from
    the DNA-only head reading ``orf_nt``, and gamma from beta indexed by the residue's column. Two parents with
    the same ``orf_nt`` and the same column map therefore have byte-identical pools, mu and logZ, so collapsing
    them onto one representative leaves fit_beta's event-mean NLL unchanged while it stores one pool instead of
    many. Densely sampled trees repeat sequences heavily -- spike's 133,622 parents are 13,821 distinct ORFs --
    which is the difference between a 32 GB pool and a 3.3 GB one, and between 133,622 mutation-head passes and
    13,821. Parents whose column maps disagree on one ORF keep their own pools.
    """
    canon, seen = {}, {}
    for r in records:
        pid = r["parent_id"]
        if pid in canon:
            continue
        k2c = res2col.get(pid)
        key = (r["orf_nt"], None if k2c is None else k2c.tobytes())
        canon[pid] = seen.setdefault(key, pid)
    return canon


def apply_canonical(records: list[dict], res2col: dict, canon: dict) -> tuple[list[dict], dict]:
    """The records with each parent_id rewritten to its representative, and res2col restricted to those."""
    out = []
    for r in records:
        c = canon[r["parent_id"]]
        out.append(r if c == r["parent_id"] else {**r, "parent_id": c})
    reps = {c for c in canon.values()}
    return out, {p: k for p, k in res2col.items() if p in reps}


def fit_frame(records: list[dict], res2col: dict, child_meta: dict, mu: dict, width: int, spec: dict):
    """context_gain's fit on one frame: lambda by validation NLL on whole held-out families, then all train.
    On one CPU thread: multithreaded float32 sums vary run to run, and so would the fitted profiles.

    A spec with ``lam`` fixes the penalty instead, skipping the carve and the grid: a tree whose nodes carry no
    family or clade label has no unit to hold out whole, so ``carve_validation`` would hold out nothing and every
    grid point would be scored on an empty validation set.
    """
    import torch
    import zstandard as zstd

    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory() as tmp:                      # Pools reads a corpus file
        path = pathlib.Path(tmp) / "frame.jsonl.zst"
        path.write_bytes(zstd.ZstdCompressor().compress(
            ("\n".join(json.dumps(r) for r in records) + "\n").encode()))
        pools = cg.Pools(str(path), res2col, child_meta, mu)
    pools.n_sites = width

    if "lam" in spec:                                               # fixed penalty: no carve, no grid
        best = float(spec["lam"])
        train = pools.ev_split == "train"
        print(f"  {len(pools.ev_parent):,} events, {len(pools.parent_ids):,} parents, "
              f"{len(pools.site):,} candidates; fixed lambda {best:g}, no validation carve", flush=True)
        beta = cg.fit_beta(pools, train, best, steps=int(spec["steps"]))
        print(f"  fit on {int(train.sum()):,} training events", flush=True)
        return beta, {"lambda": best, "lambda_source": "fixed", "n_train_events": int(train.sum()),
                      "n_fit_events": int(train.sum()), "n_parents": len(pools.parent_ids)}

    fit_mask, val_mask, held = cg.carve_validation(pools, float(spec["val_frac"]), int(spec["seed"]))
    print(f"  {len(pools.ev_parent):,} events, {len(pools.parent_ids):,} parents, {len(pools.site):,} candidates; "
          f"validation {int(val_mask.sum()):,} events in {len(held)} families, fit {int(fit_mask.sum()):,}", flush=True)
    val = {}
    for lam in spec["lam_grid"]:
        bc = cg.fit_beta(pools, fit_mask, float(lam), steps=int(spec["steps"]))
        val[str(lam)] = cg.eval_nll(pools, bc, val_mask)
        print(f"  lambda {lam:<8g} validation NLL {val[str(lam)]:.5f}", flush=True)
    best = min(spec["lam_grid"], key=lambda lam: val[str(lam)])
    train = pools.ev_split == "train"
    beta = cg.fit_beta(pools, train, float(best), steps=int(spec["steps"]))
    print(f"  chosen lambda {best}; refit on {int(train.sum()):,} training events", flush=True)
    return beta, {"lambda": best, "lambda_grid": spec["lam_grid"], "validation_nll": val,
                  "validation_families": len(held), "n_fit_events": int(fit_mask.sum()),
                  "n_validation_events": int(val_mask.sum()), "n_train_events": int(train.sum())}


# ---------------------------------------------------------------------------- run

def run(args) -> None:
    t0 = time.time()
    man = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    arm = next((a for a in man["arms"] if a["id"] == ARM), None)
    if arm is None or arm.get("model_type") != ARM:
        raise SystemExit(f"{args.manifest}: no {ARM} arm")
    if args.frame not in man["frames"]:
        raise SystemExit(f"unknown frame {args.frame}")
    width = int(man["frames"][args.frame]["width"])
    checkpoint = args.checkpoint or man["primary"]["checkpoint"]
    ck_sha = sha256_file(checkpoint)
    if ck_sha != man["primary"]["sha256"]:
        raise SystemExit(f"checkpoint {checkpoint}: sha256 {ck_sha[:16]} != pin {man['primary']['sha256'][:16]}")
    records = read_corpus(args.corpus or man["corpus"]["path"], man["corpus"])
    test = [r for r in records if r["split"] == "test"]
    index_bytes = pathlib.Path(args.index).read_bytes()
    index = json.loads(index_bytes)
    rows = [r for r in index["rows"] if r["frame"] == args.frame]
    print(f"pins OK; frame {args.frame} ({width} columns): {len(rows):,} held-out rows", flush=True)

    auspice = json.loads(pathlib.Path(man["frames"][args.frame]["tree"]).read_text())
    res2col, child_meta = cg.walk_tree(auspice)
    for r in rows:                                                   # the index's column map is the tree walk's
        cols = index["parents"][r["parent_id"]]["cols"]
        if r["parent_id"] not in res2col or list(res2col[r["parent_id"]]) != cols:
            raise SystemExit(f"rec={r['rec']}: tree-walk columns differ from the examples index")
    frame_records = [r for r in records if r["parent_id"] in res2col]

    taxonomy = arm.get("taxonomy")
    if taxonomy:
        tax_sha = sha256_file(taxonomy["path"])
        if tax_sha != taxonomy["sha256"]:
            raise SystemExit(f"taxonomy {taxonomy['path']}: sha256 {tax_sha[:16]} != pin")
        fam = tip_families(auspice, taxonomy["path"])
        for nid, meta in child_meta.items():
            meta["family"] = meta.get("family") or fam.get(nid)
    auspice = None                                                   # last use: free the parsed tree before the fit

    head, kappa = cg.load_mu_head(checkpoint)
    mu_records = frame_records if "fit" in arm else [test[r["rec"]] for r in rows]
    canon = canonical_parents(mu_records, res2col) if arm.get("dedup_parents") else None
    if canon is None:
        want = {r["parent_id"]: r["orf_nt"] for r in mu_records}
    else:
        want = {}
        for r in mu_records:
            want.setdefault(canon[r["parent_id"]], r["orf_nt"])
        print(f"dedup_parents: {len(canon):,} parents share {len(want):,} distinct ORFs", flush=True)
    print(f"mutation head on {cg.torch_device().type}: {len(want):,} parents", flush=True)
    mu = cg.compute_mu(head, want)

    if "beta" in arm:
        beta, committed = load_beta(arm["beta"], width)
        fit = {"source": arm["beta"], "lambda": committed["_meta"]["lambda"]}
    else:
        fit_records, fit_res2col = ((frame_records, res2col) if canon is None else
                                    apply_canonical(frame_records, res2col, canon))
        beta, fit = fit_frame(fit_records, fit_res2col, child_meta, mu, width, arm["fit"])
        fit["source"] = "fit"
        if canon is not None:
            fit["dedup_parents"] = {"parents": len(canon), "distinct_orfs": len(want)}

    def mu_for(pid):                                                 # mu is keyed by the representative ORF
        return mu[pid if canon is None else canon.get(pid, pid)]

    scored = [score_row(test[r["rec"]], res2col[r["parent_id"]], mu_for(r["parent_id"]), beta) for r in rows]
    for r, s in zip(rows, scored):
        if s["grid"] != r["grid"]:
            raise SystemExit(f"rec={r['rec']}: 19L {s['grid']} != index {r['grid']}")
    block = {"epoch": 0, "rec": [r["rec"] for r in rows], "p_obs": [float(f"{s['p_obs']:.9g}") for s in scored],
             "n_above": [s["n_above"] for s in scored], "n_eq": [s["n_eq"] for s in scored],
             "grid": [s["grid"] for s in scored]}
    ig_aa = np.log(np.maximum(block["p_obs"], 1e-30) * np.asarray(block["grid"], float))
    rq_aa = (np.asarray(block["n_above"]) + (np.asarray(block["n_eq"]) + 1) / 2) / np.asarray(block["grid"])
    dna = {"nonsyn_ig": float(np.mean([s["ig_ns"] for s in scored])),
           "capture_at_10pct": float(np.mean([s["rq_ns"] <= RECALL_Q for s in scored]))}
    excluded = int(sum(s["excluded"] for s in scored))
    print(f"{args.frame}: amino-acid space ig {ig_aa.mean():.4f}, recall {np.mean(rq_aa <= RECALL_Q):.4f}; "
          f"nucleotide space nonsyn ig {dna['nonsyn_ig']:.4f}, capture {dna['capture_at_10pct']:.4f}; "
          f"{excluded} nonsynonymous candidates without a column left out", flush=True)
    if "beta" in arm:                                                # the committed analysis's own numbers
        want_dna = committed["table"]["additive"]
        for key in ("nonsyn_ig", "capture_at_10pct"):
            if abs(dna[key] - want_dna[key]) > ANCHOR_TOL:
                raise SystemExit(f"anchor: {key} {dna[key]:.6f} != {arm['beta']} {want_dna[key]}")
        print(f"anchor OK: matches {arm['beta']} ({want_dna['nonsyn_ig']}, {want_dna['capture_at_10pct']})",
              flush=True)

    import torch
    minutes = (time.time() - t0) / 60
    blob = {"arm": ARM, "model_type": ARM, "frame": args.frame, "width": width, "epochs": 0,
            "seed": int(arm.get("fit", {}).get("seed", 0)), "params": int(width * cg.N_AA),
            "minutes": round(minutes, 2), "device": cg.torch_device().type, "torch": str(torch.__version__),
            "checkpoint_sha256": ck_sha, "corpus_sha256": man["corpus"]["decompressed_sha256"],
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(), "kappa": kappa, "fit": fit,
            "nucleotide_space": dna, "excluded_candidates": excluded,
            "final": block, "budgets": {"0": block}}
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(blob, allow_nan=False) + "\n")
    (out / "curve.jsonl").write_text(json.dumps({"epoch": 0, "train_loss": None, "ig_aa": float(ig_aa.mean()),
                                                 "recall_aa": float(np.mean(rq_aa <= RECALL_Q)),
                                                 "n": len(rows)}) + "\n")
    print(f"wrote {out}/rows.json ({minutes:.1f} min)", flush=True)


# ---------------------------------------------------------------------------- self-test

def self_test() -> int:
    from candidates import translate
    rng = np.random.default_rng(0)
    orf = "ATGGCTAAAGGT"                                             # M A K G
    aa = translate(orf)
    k2c = np.arange(len(aa), dtype=np.int32)
    beta = rng.normal(0, 1, (len(aa), cg.N_AA))
    w = rng.uniform(0.5, 2.0, 12)
    pos, alt, mu_type, role, keymap = enumerate_nt_candidates(orf)
    # observe a nonsynonymous change at residue 2 (K), written as its nucleotide substitution
    c = next(i for i in range(len(pos)) if role[i] == 0 and pos[i] == 2)
    site, base = next(key for key, i in keymap.items() if i == c)
    rec = {"orf_nt": orf, "orf_aa": aa, "sub_nt": f"{orf[site]}{site + 1}{base}", "parent_id": "p"}
    s = score_row(rec, k2c, w, beta)
    # brute force: weights over nonsyn candidates, summed per amino-acid cell
    lw = {}
    for i in range(len(pos)):
        if role[i] != 0:
            continue
        r, v = cg.AA_IDX[aa[pos[i]]], cg.AA_IDX[alt[i]]
        cell = 19 * pos[i] + v - (v > r)
        lw.setdefault(cell, 0.0)
        lw[cell] += w[mu_type[i]] * math.exp(float(cg.log_phi(np.array(beta[pos[i], v] - beta[pos[i], r]))))
    tot = sum(lw.values())
    r, v = cg.AA_IDX[aa[pos[c]]], cg.AA_IDX[alt[c]]
    p_obs = lw[19 * pos[c] + v - (v > r)] / tot
    assert abs(s["p_obs"] - p_obs) < 1e-12, (s["p_obs"], p_obs)
    grid = np.zeros(19 * len(aa))
    for cell, x in lw.items():
        grid[cell] = x / tot
    assert s["n_above"] == int((grid > p_obs).sum()) and s["n_eq"] == int((grid == p_obs).sum()) >= 1
    rq = (s["n_above"] + (s["n_eq"] + 1) / 2) / s["grid"]
    assert abs(rq - cg.rank_quantile(grid, 19 * pos[c] + v - (v > r))) < 1e-12
    assert s["grid"] == 19 * len(aa) and s["excluded"] == 0
    # a residue without a column drops its candidates, and the observed change must keep one
    k2c_gap = k2c.copy(); k2c_gap[0] = -1
    assert score_row(rec, k2c_gap, w, beta)["excluded"] > 0
    # family majority over a toy tree's tips (genome ids resolved through a toy taxonomy)
    tree = {"tree": {"node_attrs": {"node_id": {"value": "root"}}, "children": [
        {"node_attrs": {"node_id": {"value": "a"}}, "children": [
            {"node_attrs": {"node_id": {"value": "t1"}, "genome_id": {"value": "x_GCF_1.1"}}},
            {"node_attrs": {"node_id": {"value": "t2"}, "genome_id": {"value": "x_GCF_2.1"}}}]},
        {"node_attrs": {"node_id": {"value": "t3"}, "genome_id": {"value": "x_GCF_3.1"}}}]}}
    with tempfile.TemporaryDirectory() as tmp:
        tax = pathlib.Path(tmp) / "tax.tsv.gz"
        with gzip.open(tax, "wt") as fh:
            fh.write("RS_GCF_1.1\td__B;f__Alpha\nRS_GCF_2.1\td__B;f__Alpha\nRS_GCF_3.1\td__B;f__Beta\n")
        fam = tip_families(tree, tax)
    assert fam == {"root": "Alpha", "a": "Alpha", "t1": "Alpha", "t2": "Alpha", "t3": "Beta"}, fam
    print("score_context_free self-test: OK")
    return 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--manifest", required=True)
    rp.add_argument("--frame", required=True)
    rp.add_argument("--index", required=True, help="benchmark/data/<analysis>/examples/rows.json")
    rp.add_argument("--out-dir", required=True, help="benchmark/data/<analysis>/runs/context_free/<frame>")
    rp.add_argument("--corpus", help="override the manifest's corpus path (same pinned bytes)")
    rp.add_argument("--checkpoint", help="override the manifest's primary checkpoint path (same pinned bytes)")
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
