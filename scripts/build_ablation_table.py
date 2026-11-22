#!/usr/bin/env python3
"""Build a committed model-ablation table: <analysis>/source-data/ablation/ablation.json.

Shared by the S9 and rubisco ablations. Reads the promoted per-fixation scores
(``<analysis>/source-data/ablation/scores.json``) and reduces them to the table the manuscript section
reports: each arm's held-out metrics, its paired difference from the primary model with a 95% interval, and
the genetic-code-alone reference for the amino-acid-space columns. The ``replicate: true`` arms (the primary
recipe re-trained at other seeds) give the retraining noise floor, reported beside those intervals; without
them the table says there is none.

Every number is a mean over the same held-out fixations for every arm (the scores file guarantees the rows
line up), so a difference is paired. The interval comes from resampling **held-out clades**, not fixations:
fixations in one clade share ancestry and a parent sequence, so treating them as independent would make
every interval look tighter than it is. Resampling clades and pooling their rows is exactly
rubisco/scripts/context_gain.py:bootstrap_delta, computed here from per-clade sums (identical result,
without rebuilding the index arrays 2,000 times).

The arms whose manifest entry carries a ``lambda`` key (the co-train mix λ, with the primary at its 0.5) are
also collected, sorted by λ, into a ``lambda_profile`` block: the same rows, read as one series.

Laptop-only: numpy + the committed scores file and manifest. Usage (via rule s9_ablation_table or
rubisco_ablation_table):
    python scripts/build_ablation_table.py --scores s9/source-data/ablation/scores.json \
        --manifest s9/source-data/ablation/ablation.yaml --out s9/source-data/ablation/ablation.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import yaml

RECALL_Q = 0.1                      # "top-10% recall": the observed change is in the model's top 10%

# The five reported metrics: label, which pool it is computed over, and how to turn a row into a number.
METRICS = {
    "ig": {"pool": "all", "col": "ig", "kind": "mean",
           "label": "Information gain, all substitutions (nats)"},
    "ig_ns": {"pool": "nonsyn", "col": "ig_ns", "kind": "mean",
              "label": "Information gain, amino-acid-changing substitutions (nats)"},
    "recall_ns": {"pool": "nonsyn", "col": "rq_ns", "kind": "recall",
                  "label": "Top-10% recall, amino-acid-changing substitutions"},
    "ig_aa": {"pool": "nonsyn", "col": "ig_aa", "kind": "mean",
              "label": "Information gain in amino-acid space (nats)"},
    "recall_aa": {"pool": "nonsyn", "col": "rq_aa", "kind": "recall",
                  "label": "Top-10% recall in amino-acid space"},
}


def _f(x, nd=4):
    """Round for compact JSON; None/non-finite -> None."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _rows(col: list | None, kind: str) -> np.ndarray | None:
    """One metric's per-row values: the column itself, or the 0/1 top-q indicator for a recall."""
    if col is None or any(v is None for v in col):
        return None
    v = np.asarray(col, dtype=float)
    return (v <= RECALL_Q).astype(float) if kind == "recall" else v


class Bootstrap:
    """95% percentile interval for the clade-resampled mean of per-row values.

    Resampling a clade takes all of its rows, so the resampled mean is sum(picked clade sums) /
    sum(picked clade counts) — the same statistic as concatenating the picked clades' row indices, which is
    what rubisco's bootstrap_delta does. One fixed set of clade draws (seed from the manifest) is shared by
    every arm and metric, so the arms' intervals are comparable.
    """

    def __init__(self, clade: np.ndarray, reps: int, seed: int) -> None:
        self.clade = clade
        self.n_clades = int(clade.max()) + 1 if len(clade) else 0
        rng = np.random.default_rng(seed)
        self.pick = rng.integers(0, self.n_clades, size=(reps, self.n_clades))

    def interval(self, values: np.ndarray) -> tuple[float, float]:
        sums = np.bincount(self.clade, weights=values, minlength=self.n_clades)
        cnts = np.bincount(self.clade, minlength=self.n_clades).astype(float)
        means = sums[self.pick].sum(1) / cnts[self.pick].sum(1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def lambda_profile(manifest: dict, out_arms: list[dict]) -> list[dict]:
    """The co-train-mix series: every manifest arm with a `lambda` key, as its table row, sorted by λ.

    An arm that sets loss.lambda_subst must set it to its `lambda`. An arm not yet in scores.json is left out
    (and reported), so the table still builds before every arm has run."""
    rows = {a["id"]: a for a in out_arms}
    profile = []
    for arm in manifest["arms"]:
        if "lambda" not in arm:
            continue
        lam = float(arm["lambda"])
        set_lam = (arm.get("overrides") or {}).get("loss.lambda_subst")
        if set_lam is not None and float(set_lam) != lam:
            raise SystemExit(f"[{arm['id']}] lambda: {lam} but overrides set loss.lambda_subst={set_lam}")
        if arm["id"] not in rows:
            print(f"lambda profile: {arm['id']} (λ={lam:g}) not in scores.json yet, left out", flush=True)
            continue
        row = rows[arm["id"]]
        entry = {"lambda": lam, "id": arm["id"], "values": row["values"], "delta": row["delta"]}
        if lam == 0:
            entry["note"] = ("no substitution gradient, so κ stays at 1 and μ ≡ 1: an uncalibrated readout of "
                             "the MLM-fine-tuned trunk")
        profile.append(entry)
    return sorted(profile, key=lambda e: e["lambda"])


def noise_floor(manifest: dict, out_arms: list[dict]) -> dict:
    """The retraining noise floor: the primary and its same-recipe re-runs (`replicate: true` arms), per metric.

    Each metric gets the runs' values with their sample sd and range. Until a replicate is in scores.json the
    block says no floor was measured, so a null never reads as 'inside the retraining floor'."""
    rows = {a["id"]: a for a in out_arms}
    reps = [a["id"] for a in manifest["arms"] if a.get("replicate") and a["id"] in rows]
    if not reps:
        return {"measured": False,
                "note": "No same-recipe re-run was trained, so there is no retraining noise floor. Every "
                        "interval here comes from resampling held-out clades: it covers sampling over the "
                        "held-out set, NOT run-to-run variability from data order, the MLM masks or "
                        "initialization. Read a null as 'indistinguishable given sampling', not as 'inside "
                        "the retraining floor'."}
    runs = ["primary"] + reps
    metrics = {}
    for m in METRICS:
        vals = [rows[r]["values"][m] for r in runs]
        if any(v is None for v in vals):
            continue
        v = np.asarray(vals, dtype=float)
        metrics[m] = {"values": dict(zip(runs, vals)), "sd": _f(v.std(ddof=1)), "range": _f(v.max() - v.min())}
    return {"measured": True, "runs": runs, "metrics": metrics,
            "note": "The primary recipe re-trained unchanged except for train.seed, scored on the same held-out "
                    "rows. The sd and range across these runs are run-to-run variability (data order, the MLM "
                    "masks, the fresh heads' init), which the clade-resampled intervals do not cover: read "
                    "another arm's Δ against both."}


def run(args) -> None:
    scores = json.loads(pathlib.Path(args.scores).read_text())
    meta, arms = scores["_meta"], scores["arms"]
    boot = meta["bootstrap"]
    if boot["unit"] != "heldout_clade":
        raise SystemExit(f"unexpected bootstrap unit {boot['unit']!r}")

    ns = np.asarray(scores["ns"], dtype=bool)
    clade_all = np.asarray(scores["clade"], dtype=np.int64)
    clade_ns = clade_all[ns]
    # reindex each pool's clades to 0..n-1 so a resample draws only clades the pool actually has
    pools = {}
    for name, clade in (("all", clade_all), ("nonsyn", clade_ns)):
        uniq, idx = np.unique(clade, return_inverse=True)
        pools[name] = {"clade": idx, "n_clades": len(uniq), "n_rows": len(idx),
                       "boot": Bootstrap(idx, int(boot["reps"]), int(boot["seed"]))}
        print(f"pool {name}: {len(idx)} rows in {len(uniq)} held-out clades", flush=True)

    if "primary" not in arms:
        raise SystemExit("scores.json has no `primary` arm to compare against")

    def metric_rows(arm: dict, m: str) -> np.ndarray | None:
        spec = METRICS[m]
        return _rows(arm.get(spec["col"]), spec["kind"])

    prim = {m: metric_rows(arms["primary"], m) for m in METRICS}

    out_arms = []
    for aid, arm in arms.items():
        row = {"id": aid, "label": arm["label"], "alphabet": arm.get("alphabet", "nt"),
               "kappa": _f(arm.get("kappa")), "values": {}, "interval": {}, "delta": {}}
        for m, spec in METRICS.items():
            v = metric_rows(arm, m)
            if v is None:                                  # this arm does not have this metric at all
                row["values"][m] = row["interval"][m] = row["delta"][m] = None
                continue
            pool = pools[spec["pool"]]
            row["values"][m] = _f(v.mean())
            lo, hi = pool["boot"].interval(v)              # the arm's own value, same clade draws
            row["interval"][m] = {"lo": _f(lo), "hi": _f(hi)}
            p = prim[m]
            if aid == "primary" or p is None:
                row["delta"][m] = None
                continue
            d = v - p                                      # paired on the same fixations
            lo, hi = pool["boot"].interval(d)
            row["delta"][m] = {"d": _f(d.mean()), "lo": _f(lo), "hi": _f(hi)}
        out_arms.append(row)

    code =_rows(scores.get("ig_aa_code"), "mean")
    code_lo, code_hi = pools["nonsyn"]["boot"].interval(code)

    manifest = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    profile = lambda_profile(manifest, out_arms)
    floor = noise_floor(manifest, out_arms)

    out = {
        "_meta": {
            "manifold_ref": meta["manifold_ref"], "base_config": meta["base_config"],
            "corpus": meta["corpus"], "weights": meta["weights"], "bootstrap": boot,
            "n_rows": meta["n_rows"], "n_nonsyn": meta["n_nonsyn"],
            "n_clades": meta["n_clades"], "n_clades_nonsyn": meta["n_clades_nonsyn"],
            "recall_quantile": RECALL_Q,
            "generated_by": "scripts/build_ablation_table.py from source-data/ablation/scores.json",
            "note": "Each arm changes ONE lever against the primary recipe. Values are means over the "
                    "held-out fixations, with `interval` their own 95% interval; `delta` is the paired "
                    "difference from the primary with a 95% interval. Both intervals resample held-out "
                    "clades, with one shared set of draws. The amino-acid-space columns (ig_aa, "
                    "recall_aa) are the only ones the amino-acids-only arm shares with the others.",
        },
        "metrics": {m: {"label": spec["label"], "pool": spec["pool"],
                        "higher_is_better": True} for m, spec in METRICS.items()},
        "arms": out_arms,
        # The co-train-mix arms as one series (λ = 0 … 1, the primary at 0.5); each entry repeats its arm row.
        "lambda_profile": profile,
        # Stated in the table itself, so a null never reads as "inside the retraining floor" unless it is.
        "noise_floor": floor,
        "code_only": {"ig_aa": _f(code.mean()), "lo": _f(code_lo), "hi": _f(code_hi),
                      "median": _f(float(np.median(code))),
                      "note": "amino-acid-space information gain of the genetic code alone (a flat "
                              "distribution over the reachable codon changes, no model): the part of every "
                              "arm's ig_aa that is reachability rather than prediction"},
    }

    dest = pathlib.Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {dest}", flush=True)
    for a in out_arms:
        d = a["delta"].get("ig_ns") or a["delta"].get("ig_aa")
        shown = f"Δ {d['d']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d else "(reference)"
        print(f"  {a['id']:<11} {a['label']:<42} {shown}", flush=True)
    if floor["measured"]:
        f = floor["metrics"]["ig_ns"]
        print(f"  noise floor ({', '.join(floor['runs'])}): ig_ns sd {f['sd']:.3f}, range {f['range']:.3f}",
              flush=True)
    else:
        print("  no retraining noise floor (no same-recipe re-run); intervals are sampling only", flush=True)
    print("lambda profile (held-out nonsyn info gain, Δ vs the primary at λ=0.5):", flush=True)
    for e in profile:
        d = e["delta"].get("ig_ns")
        shown = f"Δ {d['d']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d else "(reference)"
        print(f"  λ={e['lambda']:<5g} {e['id']:<11} {e['values']['ig_ns']:.4f}  {shown}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", required=True, help="<analysis>/source-data/ablation/scores.json")
    ap.add_argument("--manifest", required=True,
                    help="<analysis>/source-data/ablation/ablation.yaml (for the `lambda` keys)")
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
