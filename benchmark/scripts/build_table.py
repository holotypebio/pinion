#!/usr/bin/env python3
"""Build the committed antiGen benchmark table: benchmark/source-data/<analysis>/benchmark.json.

Shared by the S9 and rubisco antiGen benchmarks.

Reads the promoted per-fixation scores (``benchmark/source-data/s9/scores.json``) and reduces them to the two
statistics the comparison is about — amino-acid-space information gain in nats, and top-10% recall, which is
antiGen's own hit@10 — for each antiGen arm, for our primary model on the identical fixations, and for the
two model-free references: the uniform null on the 19L grid, and the genetic code alone.

Every number is a mean over the same held-out nonsynonymous fixations, so each Δ against the primary is
paired. Intervals resample **held-out clades**, not fixations, with the manifest's unit/reps/seed — the same
draws the ablation table uses, so the two tables' intervals are comparable. Fixations in one clade share
ancestry and often a parent sequence, so treating them as independent would make every interval look
tighter than it is.

No same-recipe re-run is trained, so the table also says there is no retraining noise floor.

Laptop-only: numpy + the committed scores file. Usage (via rule benchmark_tables):
    python benchmark/scripts/build_table.py --scores benchmark/source-data/s9/scores.json \
        --out benchmark/source-data/s9/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

RECALL_Q = 0.1                      # "top-10% recall": the observed change is in the model's top 10%
DERIVED_TOL = 1e-5                  # the stored ig_aa / rq_aa are rounded; this is well inside that

METRICS = {
    "ig_aa": {"col": "ig_aa", "kind": "mean",
              "label": "Information gain in amino-acid space (nats)"},
    "recall_aa": {"col": "rq_aa", "kind": "recall",
                  "label": "Top-10% recall in amino-acid space (antiGen's hit@10)"},
}


def _f(x, nd=4):
    """Round for compact JSON; None/non-finite -> None."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _rows(col: list, kind: str) -> np.ndarray:
    """One metric's per-row values: the column itself, or the 0/1 top-q indicator for a recall."""
    v = np.asarray(col, dtype=float)
    return (v <= RECALL_Q).astype(float) if kind == "recall" else v


class Bootstrap:
    """95% percentile interval for the clade-resampled mean of per-row values.

    Resampling a clade takes all of its rows, so the resampled mean is sum(picked clade sums) /
    sum(picked clade counts). One fixed set of clade draws (seed from the manifest) is shared by every arm
    and metric, so the arms' intervals and their paired differences are comparable. Identical to
    scripts/build_ablation_table.py:Bootstrap, on the same 435 clades.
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


def run(args) -> None:
    scores = json.loads(pathlib.Path(args.scores).read_text())
    meta = scores["_meta"]
    boot_spec = meta["bootstrap"]
    if boot_spec["unit"] != "heldout_clade":
        raise SystemExit(f"unexpected bootstrap unit {boot_spec['unit']!r}")

    clade = np.asarray(scores["clade"], dtype=np.int64)
    uniq, idx = np.unique(clade, return_inverse=True)
    boot = Bootstrap(idx, int(boot_spec["reps"]), int(boot_spec["seed"]))
    grid = np.asarray(scores["grid"], dtype=float)
    n = len(grid)
    print(f"pool: {n:,} held-out nonsynonymous fixations in {len(uniq)} held-out clades, "
          f"{grid.min():,.0f}–{grid.max():,.0f} candidate cells per row", flush=True)

    # the stored ig_aa / rq_aa must be what the raw p_obs / n_above / n_eq say they are
    for aid, arm in scores["arms"].items():
        want_ig = np.log(np.maximum(np.asarray(arm["p_obs"], dtype=float), 1e-30) * grid)
        want_rq = (np.asarray(arm["n_above"], dtype=float)
                   + (np.asarray(arm["n_eq"], dtype=float) + 1.0) / 2.0) / grid
        if (np.abs(want_ig - np.asarray(arm["ig_aa"], dtype=float)).max() > DERIVED_TOL
                or np.abs(want_rq - np.asarray(arm["rq_aa"], dtype=float)).max() > DERIVED_TOL):
            raise SystemExit(f"arm {aid}: ig_aa / rq_aa disagree with p_obs / n_above / n_eq")

    def summarize(source: dict, bs: Bootstrap | None = None, m: np.ndarray | None = None) -> dict:
        """Both metrics of one column, as mean + clade-resampled interval, optionally on a row subset."""
        bs = bs or boot
        out = {}
        for name, spec in METRICS.items():
            vals = _rows(source[spec["col"]], spec["kind"])
            if m is not None:
                vals = vals[m]
            lo, hi = bs.interval(vals)
            out[name] = {"value": _f(float(vals.mean())), "lo": _f(lo), "hi": _f(hi)}
        return out

    def paired(a: dict, b: dict, bs: Bootstrap | None = None, m: np.ndarray | None = None) -> dict:
        """a - b per row, then the same reduction: the Δ is paired on identical fixations."""
        bs = bs or boot
        out = {}
        for name, spec in METRICS.items():
            d = _rows(a[spec["col"]], spec["kind"]) - _rows(b[spec["col"]], spec["kind"])
            if m is not None:
                d = d[m]
            lo, hi = bs.interval(d)
            out[name] = {"value": _f(float(d.mean())), "lo": _f(lo), "hi": _f(hi)}
        return out

    primary = summarize(scores["primary"])
    prim_rows = {k: _rows(scores["primary"][s["col"]], s["kind"]) for k, s in METRICS.items()}

    arms = {}
    for aid, arm in scores["arms"].items():
        block = {"label": arm["label"], "model_type": arm["model_type"],
                 "epoch_budget": arm.get("budget"), "headline": arm.get("headline", True),
                 **summarize(arm)}
        block["delta_vs_primary"] = paired(arm, scores["primary"])
        ep = meta["epochs"][aid]
        block["epochs"] = {f: {"selected": v["selected"], "of": v["epochs"],
                               "final_ig_aa": v["final_ig_aa"],
                               "final_recall_aa": v["final_recall_aa"]} for f, v in ep.items()}
        block["params_per_model"] = {f: v["params"] for f, v in ep.items()}
        # Budget arms share one training run, so the cost is only reported on the headline arm.
        block["minutes"] = _f(sum(v["minutes"] for v in ep.values()), 2) if block["headline"] else None
        arms[aid] = block

    # the model-free references: uniform on the grid is 0 nats and 10% recall by construction
    code_vals = _rows(scores["code_only"]["ig_aa"], "mean")
    code_lo, code_hi = boot.interval(code_vals)
    reference = {
        "uniform": {"label": "Uniform null on the 19L grid", "ig_aa": {"value": 0.0},
                    "recall_aa": {"value": RECALL_Q},
                    "note": "zero nats; 10% expected recall under random tie-breaking (analytic reference)"},
        "code_only": {"label": "Genetic code alone (no model)",
                      "ig_aa": {"value": _f(float(code_vals.mean())), "lo": _f(code_lo),
                                "hi": _f(code_hi), "median": _f(float(np.median(code_vals)))},
                      "note": "a uniform distribution over nonsynonymous nucleotide candidates, collapsed "
                              "onto amino-acid cells; multiple nucleotide paths accumulate probability. "
                              "antiGen receives amino acids only"},
        "primary": {"label": scores["primary"]["label"], **primary,
                    "note": "one fine-tuned ESM-C 600M primary for this dataset, scored on these same "
                            "fixations; provenance is recorded in _meta.primary_source"},
    }

    by_frame = {}
    fr = np.asarray(scores["frame"])
    for p in sorted(set(scores["frame"])):
        m = fr == p
        entry = {"n_rows": int(m.sum()), "width": meta["frames"][p]["width"]}
        for name, spec in METRICS.items():
            entry.setdefault("primary", {})[name] = _f(float(prim_rows[name][m].mean()))
        for aid, arm in scores["arms"].items():
            entry[aid] = {name: _f(float(_rows(arm[spec["col"]], spec["kind"])[m].mean()))
                          for name, spec in METRICS.items()}
        by_frame[p] = entry

    out = {
        "_meta": {
            "generated_by": "benchmark/scripts/build_table.py",
            "primary_source": meta.get("primary_source", {"kind": "legacy_ablation"}),
            "antigen_ref": meta["antigen_ref"],
            "antigen_torch_requirement": meta.get("antigen_torch_requirement", meta.get("torch")),
            "n_rows": n, "n_clades": len(uniq), "recall_quantile": RECALL_Q,
            "bootstrap": boot_spec,
            "pool": "the 19L single amino-acid changes of the parent protein, wild type excluded — the "
                    "primary sums nucleotide paths into these cells; antiGen logits are gathered through "
                    "the ORF-to-alignment map and its distribution is conditioned on this pool",
            "comparison": "one antiGen model per coordinate frame — its positional encoding is a fixed "
                          "(1, seq_len, d_model) parameter, so its frame is one alignment. antiGen is "
                          "amino-acid only, so only the corpus's nonsynonymous training records carry "
                          "signal for it, it has no genetic code, and it is trained from scratch at "
                          "~0.5M parameters against a fine-tuned ESM-C 600M. See the analysis README",
            "epoch_rule": "within each epoch budget the reported checkpoint is the epoch with maximum "
                          "held-out amino-acid-space info gain. Primary checkpoints were selected using "
                          "nonsynonymous nucleotide-space info gain. Final antiGen epoch numbers show the "
                          "effect of selection. antiGen's own published budget is 32 epochs "
                          "(examples/slurm/train_transformer.sh); an `_e<N>` arm is that budget's result",
        },
        "metrics": {k: {"label": v["label"]} for k, v in METRICS.items()},
        "reference": reference,
        "arms": arms,
        "by_frame": by_frame,
        "noise_floor": {
            "measured": False,
            "note": "No same-recipe re-run (seed 1, 2, …) was trained, so the intervals cover sampling "
                    "over the held-out clades but not run-to-run variability from data order and "
                    "initialization or checkpoint selection on the evaluated held-out rows. A null here reads 'indistinguishable given sampling', not 'inside "
                    "the retraining floor'. Repeated training seeds were not evaluated.",
        },
    }
    dest = pathlib.Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {dest}", flush=True)
    print(f"  uniform null        ig_aa 0.0000   recall_aa {RECALL_Q:.4f}", flush=True)
    print(f"  genetic code alone  ig_aa {reference['code_only']['ig_aa']['value']}", flush=True)
    for aid, arm in arms.items():
        print(f"  {aid:18s} ig_aa {arm['ig_aa']['value']} "
              f"[{arm['ig_aa']['lo']}, {arm['ig_aa']['hi']}]   "
              f"recall_aa {arm['recall_aa']['value']} "
              f"[{arm['recall_aa']['lo']}, {arm['recall_aa']['hi']}]", flush=True)
    print(f"  {'primary (ours)':18s} ig_aa {primary['ig_aa']['value']} "
          f"[{primary['ig_aa']['lo']}, {primary['ig_aa']['hi']}]   "
          f"recall_aa {primary['recall_aa']['value']} "
          f"[{primary['recall_aa']['lo']}, {primary['recall_aa']['hi']}]", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", required=True, help="benchmark/source-data/s9/scores.json")
    ap.add_argument("--out", required=True, help="benchmark/source-data/s9/benchmark.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
