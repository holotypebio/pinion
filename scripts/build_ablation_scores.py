#!/usr/bin/env python3
"""Join a model ablation's per-fixation scores into one compact file: <analysis>/data/ablation/scores.json.

Shared by the S9 and rubisco ablations. Each arm's eval bundle (``<analysis>/data/ablation/<id>/strat.json``,
produced on the GPU host by scripts/run_ablation.sh and rsynced back) carries one row per held-out record, in
test-split corpus order and stamped with ``rec``, its index within that split. This script joins those rows to
the corpus records they came from and to the **held-out clade** each record's branch falls in, then writes the
columns the table build needs — the arms side by side on identical rows, so every Δ is paired.

It is the laptop half of the seam: no GPU, no manifold, no model. Its output is promoted by hand to
``<analysis>/source-data/ablation/scores.json``, and the committed ablation.json is built from THAT by
scripts/build_ablation_table.py.

Checks it refuses to write without:
  * the corpus is the pinned one (decompressed sha256 + record count, from the manifest);
  * every arm's rows join to the corpus rows by ``rec``, with the same role (nonsyn / syn / nonsense);
  * the re-scored primary reproduces the committed bundle's headline numbers (the anchor check, against the
    committed strat.json);
  * ``ig_aa_code`` is identical across the nucleotide arms, and equals the model-free
    log(19L) - log(C_ns) + log(paths) it claims to be;
  * the amino-acid-space row algebra: ig_aa >= ig_ns + log(19L/C_ns), with equality exactly when the
    observed amino-acid change is reachable by one nucleotide path.

Usage (from the repo root, via rule s9_ablation_scores or rubisco_ablation_scores):
    python scripts/build_ablation_scores.py --manifest s9/source-data/ablation/ablation.yaml \
        --bundles s9/data/ablation --corpus s9/data/substitutions.jsonl.zst \
        --trees s9/data/auspice/{actino,bacillota,bacter,cyano,pseudo}.auspice.json \
        --anchor s9/source-data/fitness-effects/strat.json --out s9/data/ablation/scores.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import pathlib
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "vendor"))
from candidates import enumerate_nt_candidates                       # noqa: E402  3L single-nt moves + role

AA = "ACDEFGHIKLMNPQRSTVWY"
ROLE_CODE = {"nonsynonymous": 0, "synonymous": -1, "nonsense": -2}
ANCHOR_TOL = 2e-3                   # how far the re-scored primary may land from the committed bundle


def _f(x, nd=6):
    """Round for compact JSON; pass through None/non-finite as None (rubisco/scripts/context_gain.py)."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _attr(node_attrs: dict, key: str):
    v = node_attrs.get(key)
    return v.get("value") if isinstance(v, dict) else v


# ----------------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------------

def read_corpus(path: str, pin: dict) -> list[dict]:
    """The test-split records in corpus order (= the order strat rows come out in), sha-checked."""
    import zstandard as zstd

    with open(path, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8").read()
    n, sha = text.count("\n"), hashlib.sha256(text.encode()).hexdigest()
    if n != pin["records"] or sha != pin["decompressed_sha256"]:
        raise SystemExit(f"corpus {path}: {n} records sha {sha[:16]}… != pin "
                         f"{pin['records']} / {pin['decompressed_sha256'][:16]}…")
    out = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    return [r for r in out if r.get("split") == "test"]


def heldout_clades(tree_paths: list[str]) -> dict:
    """node_id -> held-out clade id, over the pinned trees (S9: one per phylum; rubisco: the rbcL tree).

    A held-out clade is a maximal connected block of test nodes: its root is a test node whose parent is
    NOT test, and it holds that root plus every test node below it. Fixations inside one clade share
    ancestry (and often a parent sequence), so the clade — not the fixation — is the resampling unit.
    """
    clade_of: dict[str, str] = {}
    for path in tree_paths:
        if not pathlib.Path(path).exists():
            raise SystemExit(f"missing tree {path} — fetch it first")
        tree = json.loads(pathlib.Path(path).read_text())
        stack = [(tree["tree"], None)]
        while stack:
            node, parent_clade = stack.pop()
            na = node.get("node_attrs", {})
            nid, split = _attr(na, "node_id"), _attr(na, "train_test")
            clade = None
            if split == "test" and nid is not None:
                clade = parent_clade or nid              # a test node with no test parent starts a clade
                clade_of[nid] = clade
            for child in node.get("children") or []:
                stack.append((child, clade))
    return clade_of


def anchor_numbers(rows: list[dict]) -> dict:
    """The three held-out headline numbers of a set of strat rows: nonsynonymous info gain (nonsyn-only
    pool), top-10% recall in that pool, and all-substitution info gain."""
    ns = [r for r in rows if int(r["role"]) == 0]
    return {"ig_ns": float(np.mean([r["ig_ns"] for r in ns])),
            "recall_ns": float(np.mean([r["rq_ns"] <= 0.1 for r in ns])),
            "ig": float(np.mean([r["ig"] for r in rows]))}


def read_rows(bundle: pathlib.Path) -> tuple[list[dict], float, str]:
    """One arm's strat rows + its kappa + the alphabet it was scored in."""
    strat = json.loads((bundle / "strat.json").read_text())
    return strat["rows"], float(strat["kappa"]), str(strat.get("alphabet", "nt"))


# ----------------------------------------------------------------------------------------------------
# the model-free amino-acid-space reference
# ----------------------------------------------------------------------------------------------------

def aa_space_geometry(rec: dict) -> tuple[int, int, int]:
    """(19L, C_ns, paths): the amino-acid grid size, the nonsyn candidate count, and how many single-nt
    paths reach the OBSERVED amino-acid change. Pure genetic code — no model."""
    cand_pos, cand_alt, _mu, role, keymap = enumerate_nt_candidates(rec["orf_nt"])
    role = np.asarray(role)
    nt = int(rec["sub_nt"][1:-1]) - 1
    obs = keymap[(nt, rec["sub_nt"][-1])]
    k, alt = int(cand_pos[obs]), cand_alt[obs]
    ns = role == 0
    paths = sum(1 for c in np.flatnonzero(ns) if int(cand_pos[c]) == k and cand_alt[c] == alt)
    return 19 * (len(rec["orf_nt"]) // 3), int(ns.sum()), paths


# ----------------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------------

def run(args) -> None:
    man = yaml.safe_load(open(args.manifest))
    print(f"corpus {args.corpus}", flush=True)
    test = read_corpus(args.corpus, man["corpus"])
    print(f"  {len(test)} held-out records", flush=True)
    # the committed primary bundle's held-out numbers: the anchor the re-scored primary has to land on
    anchor = anchor_numbers(json.loads(pathlib.Path(args.anchor).read_text())["rows"])

    clade_of = heldout_clades(args.trees)
    clades = [clade_of.get(r["child_id"]) for r in test]
    missing = [r["child_id"] for r, c in zip(test, clades) if c is None]
    if missing:
        raise SystemExit(f"{len(missing)} held-out records' branches are not test nodes in the trees "
                         f"(first: {missing[0]}) — wrong trees or a corpus/tree mismatch")
    role = np.array([ROLE_CODE[r["role"]] for r in test])
    ns = role == 0
    n_clades = len(set(clades))
    n_clades_ns = len({c for c, k in zip(clades, ns) if k})
    print(f"  {int(ns.sum())} nonsynonymous; {len({r['child_id'] for r in test})} branches in "
          f"{n_clades} held-out clades ({n_clades_ns} with a nonsynonymous fixation)", flush=True)

    # the model-free geometry of each nonsynonymous row (19L, C_ns, paths to the observed AA change)
    print("enumerating candidates (genetic code only) ...", flush=True)
    geom = {i: aa_space_geometry(test[i]) for i in np.flatnonzero(ns)}
    code_ref = {i: math.log(g19 / cns * paths) for i, (g19, cns, paths) in geom.items()}

    ns_idx = np.flatnonzero(ns).tolist()
    out_arms, code_col = {}, None
    for arm in man["arms"]:
        aid = arm["id"]
        bundle = pathlib.Path(args.bundles) / aid
        if not (bundle / "strat.json").exists():
            raise SystemExit(f"missing {bundle}/strat.json — run the dispatcher, or rsync it back")
        rows, kappa, alphabet = read_rows(bundle)
        want = ns_idx if alphabet == "aa" else list(range(len(test)))
        got = [int(r["rec"]) for r in rows]
        if got != want:
            raise SystemExit(f"[{aid}] rows do not line up with the corpus: {len(got)} rows "
                             f"(expected {len(want)}), first mismatch at "
                             f"{next((j for j, (a, b) in enumerate(zip(got, want)) if a != b), 'n/a')}")
        for r in rows:                                  # the role each row was scored under must be the corpus's
            if int(r["role"]) != int(role[int(r["rec"])]):
                raise SystemExit(f"[{aid}] rec {r['rec']}: row role {r['role']} != corpus {role[int(r['rec'])]}")

        by_rec = {int(r["rec"]): r for r in rows}
        col = {"label": arm["label"], "alphabet": alphabet, "kappa": _f(kappa), "ig_aa": [], "rq_aa": []}
        if alphabet != "aa":                            # the nucleotide-space columns the aa arm cannot have
            col["ig"] = [_f(by_rec[i]["ig"]) for i in range(len(test))]
            col["ig_ns"], col["rq_ns"] = [], []
        for i in ns_idx:
            r = by_rec[i]
            col["ig_aa"].append(_f(r["ig_aa"]))
            col["rq_aa"].append(_f(r["rq_aa"]))
            if alphabet != "aa":
                col["ig_ns"].append(_f(r["ig_ns"]))
                col["rq_ns"].append(_f(r["rq_ns"]))

        # In amino-acid space the arm's own candidate set IS the 19*L grid, so the projection is the
        # identity: ig_aa must equal ig_ns (to float32 rounding — P comes off the GPU in float32 and the
        # two normalizations promote differently, ~1e-7) and rq_aa must equal rq_ns exactly. This is the
        # only independent check the amino-acid arm's columns get, and it catches a grid-ordering bug.
        if alphabet == "aa":
            bad = [i for i in ns_idx if abs(by_rec[i]["ig_aa"] - by_rec[i]["ig_ns"]) > 1e-6
                   or by_rec[i]["rq_aa"] != by_rec[i]["rq_ns"]
                   or abs(by_rec[i]["ig_aa_code"]) > 1e-12]
            if bad:
                r = by_rec[bad[0]]
                raise SystemExit(f"[{aid}] amino-acid arm: the 19*L projection is not the identity on "
                                 f"{len(bad)} rows (first rec {bad[0]}: ig_ns {r['ig_ns']} vs ig_aa "
                                 f"{r['ig_aa']}, rq {r['rq_ns']} vs {r['rq_aa']}, code {r['ig_aa_code']})")

        # ig_aa_code is the genetic code alone: identical across the nucleotide arms, and checkable
        if alphabet != "aa":
            code = [float(by_rec[i]["ig_aa_code"]) for i in ns_idx]
            bad = [i for i, v in zip(ns_idx, code) if abs(v - code_ref[i]) > 1e-6]
            if bad:
                raise SystemExit(f"[{aid}] ig_aa_code disagrees with the genetic code on {len(bad)} rows "
                                 f"(first rec {bad[0]}: {by_rec[bad[0]]['ig_aa_code']} vs {code_ref[bad[0]]})")
            if code_col is None:
                code_col = code
            elif np.abs(np.array(code) - np.array(code_col)).max() > 1e-9:
                raise SystemExit(f"[{aid}] ig_aa_code differs from the other arms — it must not depend on a model")
            # row algebra: merging codon paths can only help, and by exactly nothing when there is one path
            for i in ns_idx:
                g19, cns, paths = geom[i]
                lo = by_rec[i]["ig_ns"] + math.log(g19 / cns)
                got_aa = by_rec[i]["ig_aa"]
                if got_aa < lo - 1e-6:
                    raise SystemExit(f"[{aid}] rec {i}: ig_aa {got_aa} < ig_ns + log(19L/C_ns) {lo}")
                if paths == 1 and abs(got_aa - lo) > 1e-6:
                    raise SystemExit(f"[{aid}] rec {i}: one codon path, so ig_aa should equal {lo}, got {got_aa}")
        out_arms[aid] = col

        # the anchor: the re-scored primary must reproduce the committed bundle
        if aid == "primary":
            got_anchor = anchor_numbers(rows)
            off = {k: abs(got_anchor[k] - anchor[k]) for k in anchor}
            print("  anchor: " + "  ".join(f"{k}={got_anchor[k]:.4f} (committed {anchor[k]:.4f}, Δ{off[k]:+.2e})"
                                           for k in anchor), flush=True)
            if max(off.values()) > ANCHOR_TOL:
                raise SystemExit(f"primary does not reproduce the committed bundle: {off} > {ANCHOR_TOL}")
        print(f"  [{aid}] {len(rows)} rows, kappa {kappa:.3f}, alphabet {alphabet}", flush=True)

    out = {
        "_meta": {
            "manifold_ref": man["manifold_ref"], "base_config": man["base_config"],
            "corpus": man["corpus"], "weights": man["weights"], "bootstrap": man["bootstrap"],
            "n_rows": len(test), "n_nonsyn": int(ns.sum()),
            "n_clades": n_clades, "n_clades_nonsyn": n_clades_ns,
            "columns": {
                "rec": "index of the record within the held-out split (the join key)",
                "ns": "1 where the observed substitution is nonsynonymous",
                "clade": "index into `clades` — the held-out clade the record's branch falls in",
                "ig": "info gain over the full candidate pool, nats (all rows; nucleotide arms only)",
                "ig_ns/rq_ns": "info gain and rank quantile in the nonsynonymous-only pool (nonsyn rows)",
                "ig_aa/rq_aa": "the same, projected onto the 19*L amino-acid grid (nonsyn rows)",
                "ig_aa_code": "amino-acid-space info gain of the genetic code alone, no model (nonsyn rows)",
            },
        },
        "clades": sorted(set(clades)),
        "rec": list(range(len(test))),
        "ns": [int(b) for b in ns],
        "clade": None,          # filled below (index into `clades`)
        "ig_aa_code": [_f(v) for v in code_col],
        "arms": out_arms,
    }
    cidx = {c: j for j, c in enumerate(out["clades"])}
    out["clade"] = [cidx[c] for c in clades]

    dest = pathlib.Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dest, "w"), allow_nan=False)
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)

    curves = dest.parent / "curves"                     # the training curves travel with the scores
    curves.mkdir(parents=True, exist_ok=True)
    for arm in man["arms"]:
        src = pathlib.Path(args.bundles) / arm["id"] / "card_curve.jsonl"
        if src.exists():
            shutil.copy(src, curves / f"{arm['id']}.jsonl")
    print(f"copied {len(list(curves.glob('*.jsonl')))} card curve(s) to {curves}", flush=True)


def run_add_arm(args) -> None:
    """Add ONE already-scored arm to an existing committed scores.json, without the other arms' bundles.

    Used when the ablation gains a new arm (e.g. `lambda1`) and ONLY that arm is re-run on the GPU host — the
    prior arms' per-fixation scores already live in the committed scores.json (the weights are not kept, so
    the full build cannot be re-run without retraining everything). The new arm is validated against that
    file instead of the corpus: its rows must line up with the held-out split by `rec`, carry the same roles
    as the committed `ns`, and reproduce the model-free `ig_aa_code` column exactly — which is what ties it to
    the same corpus and genetic code as the other arms, so no corpus or trees are needed here. The output is
    written in place (``--out`` is the existing scores.json) with the arm inserted in the manifest's order.
    """
    aid = args.add_arm
    man = yaml.safe_load(open(args.manifest))
    order = [a["id"] for a in man["arms"]]
    if aid not in order:
        raise SystemExit(f"--add-arm {aid}: not an arm in {args.manifest} (arms: {order})")
    arm = next(a for a in man["arms"] if a["id"] == aid)

    scores = json.load(open(args.out))
    arms = scores["arms"]
    n_rows = int(scores["_meta"]["n_rows"])
    ns = scores["ns"]
    ns_idx = [i for i, b in enumerate(ns) if b]
    code_ref = scores["ig_aa_code"]
    if len(ns_idx) != len(code_ref):
        raise SystemExit(f"{args.out} inconsistent: {len(ns_idx)} ns rows != {len(code_ref)} ig_aa_code")

    bundle = pathlib.Path(args.bundles) / aid
    if not (bundle / "strat.json").exists():
        raise SystemExit(f"missing {bundle}/strat.json — run the dispatcher with ARMS_ONLY={aid}, or rsync it back")
    rows, kappa, alphabet = read_rows(bundle)

    want = ns_idx if alphabet == "aa" else list(range(n_rows))
    got = [int(r["rec"]) for r in rows]
    if got != want:
        j = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), "n/a")
        raise SystemExit(f"[{aid}] rows do not line up with the held-out split: {len(got)} rows "
                         f"(expected {len(want)}), first mismatch at {j}")
    by_rec = {int(r["rec"]): r for r in rows}

    for i in (ns_idx if alphabet == "aa" else range(n_rows)):     # role must match the committed split
        if (int(by_rec[i]["role"]) == 0) != bool(ns[i]):
            raise SystemExit(f"[{aid}] rec {i}: row role {by_rec[i]['role']} disagrees with committed ns={ns[i]}")

    if alphabet != "aa":                                          # ig_aa_code ties it to the same corpus/code
        bad = [j for j, i in enumerate(ns_idx) if abs(float(by_rec[i]["ig_aa_code"]) - code_ref[j]) > 1e-6]
        if bad:
            j = bad[0]; i = ns_idx[j]
            raise SystemExit(f"[{aid}] ig_aa_code disagrees with the committed column on {len(bad)} rows "
                             f"(first rec {i}: {by_rec[i]['ig_aa_code']} vs {code_ref[j]}) — wrong corpus?")

    col = {"label": arm["label"], "alphabet": alphabet, "kappa": _f(kappa), "ig_aa": [], "rq_aa": []}
    if alphabet != "aa":
        col["ig"] = [_f(by_rec[i]["ig"]) for i in range(n_rows)]
        col["ig_ns"], col["rq_ns"] = [], []
    for i in ns_idx:
        r = by_rec[i]
        col["ig_aa"].append(_f(r["ig_aa"]))
        col["rq_aa"].append(_f(r["rq_aa"]))
        if alphabet != "aa":
            col["ig_ns"].append(_f(r["ig_ns"]))
            col["rq_ns"].append(_f(r["rq_ns"]))
            if r["ig_aa"] < r["ig_ns"] - 1e-6:                    # the 19L projection can only raise info gain
                raise SystemExit(f"[{aid}] rec {i}: ig_aa {r['ig_aa']} < ig_ns {r['ig_ns']}")

    arms[aid] = col
    scores["arms"] = {k: arms[k] for k in order if k in arms}     # keep the manifest's arm order
    json.dump(scores, open(args.out, "w"), allow_nan=False)
    print(f"added arm [{aid}] (alphabet {alphabet}, kappa {kappa:.3f}) to {args.out}; "
          f"arms now: {list(scores['arms'])}", flush=True)

    src = bundle / "card_curve.jsonl"                             # its training curve travels with the scores
    if src.exists():
        curves = pathlib.Path(args.out).parent / "curves"
        curves.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, curves / f"{aid}.jsonl")
        print(f"copied {src} -> {curves / (aid + '.jsonl')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="<analysis>/source-data/ablation/ablation.yaml")
    ap.add_argument("--bundles", required=True, help="dir with one <arm-id>/strat.json per arm")
    ap.add_argument("--corpus", help="the pinned substitutions corpus the arms were scored on (full build)")
    ap.add_argument("--trees", nargs="+", help="the pinned Auspice tree(s) the corpus came from (full build)")
    ap.add_argument("--anchor", help="the committed primary bundle's strat.json (full build)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--add-arm", dest="add_arm", default=None,
                    help="incremental mode: add ONLY this one already-scored arm to an existing --out "
                         "scores.json (no --corpus/--trees/--anchor; validated against that file)")
    args = ap.parse_args()
    if args.add_arm:
        run_add_arm(args)
        return
    missing = [f"--{n}" for n in ("corpus", "trees", "anchor") if getattr(args, n) is None]
    if missing:
        ap.error("full build needs " + ", ".join(missing))
    run(args)


if __name__ == "__main__":
    main()
