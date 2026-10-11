# S9: ribosomal protein S9 substitution analysis

Co-train an ESM-C substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
(bac120 / PF00380.20), **pooled across five phyla** (actino + bacillota + bacter + cyano + pseudo)
under a single shared kappa with contextual mu, against a narrow S9-specific MLM rehearsal corpus, then score it
with a held-out report card. This directory is the reproducible driver; the heavy co-train + scoring
runs with [`manifold`](https://github.com/pegasus-research/manifold) on a CUDA GPU host.

## Layout

```
configs/
  s9_crossphylum.yaml     # vendored manifold recipe, clean arm (paths adjusted to this layout)
  s9_frozen.yaml          # vendored frozen-trunk baseline arm (defaults: [s9_crossphylum.yaml])
scripts/
  verify_pin.py           # sha256-verify (or --record) an asset vs corpus.pin.yaml / model.pin.yaml
  relabel_group.py        # relabel records to one shared group (pool -> single shared kappa)
  select_ckpt.py          # pick the best checkpoint by held-out test_nonsyn_ig
  score_gamma.py          # score every substitution (gamma=kappa*ell), sum per branch (GPU; manifold)
  annotate_auspice_fitness.py  # join per-branch gamma onto the Auspice tree as node fitness (laptop)
  build_narrow_mlm_corpus.py  # build the narrow MLM-corpus stream (all train nodes) from the auspice trees (laptop)
  run_sweep.sh            # sequential, resumable GPU dispatcher for the recipe sweep (reads sweep.yaml)
  pull_sweep_curves.sh    # pull per-arm card curves from the training host into the committed seam (laptop)
  vendor/                 # verbatim build_substitutions.py (+genetic_code, provenance) pinned to the
                          #   data-prep commit; rebuilds the uncapped scoring corpus (see vendor/VENDORED.md)
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum S3 corpora + rehearsal: sha256 + data-prep commit (the pin)
  model.pin.yaml          # trained weights on S3, keyed by run_name: sha256 (the model pin)
  bundle/                 # committed eval seam: strat.json, dfe.json, card_curve.jsonl
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl (see below)
data/                     # GITIGNORED: fetched corpora, pooled corpus, training runs, downloaded weights
```

The **reproducibility seam** is `source-data/fitness-effects/`. The GPU stage can't live in a laptop DAG, so
it runs out-of-band on a GPU host and only the small eval bundle is committed. Everything the
manuscript needs is downstream of that bundle.

Note: the compact `substitutions` schema carries no per-candidate alignment columns, so manifold's
`eval-card` skips the per-site forecast — the bundle is `{strat, dfe, card_curve}`, with no
`site.json`. That absence is expected.

## Reproduce

### Laptop (no GPU) — validate the seam / refresh the pinned inputs

```
pip install -r ../requirements.txt           # snakemake, pyyaml, numpy; aws CLI on PATH
snakemake --cores 1 s9                       # asserts source-data/fitness-effects/ is present (no GPU)

# Fetch + sha256-verify the 5 pinned per-phylum corpora and pool them into one single-group corpus
# (needs AWS credentials until the bucket is public; set aws_no_sign_request: true in ../config.yaml).
# The pool target pulls the 5 per-phylum fetches automatically:
snakemake s9/data/substitutions.jsonl.zst s9/data/atlas-500k.faa.zst
```

### CUDA GPU host — (re)produce the eval bundle

manifold is a GPU-host tool (torch is pinned to CUDA 12.8; there is no Apple-Silicon path). Install it
(pin the version in `../config.yaml`, `manifold.ref`), then build the bundle via `s9_eval_card`. The
top-level **`retrain` flag** (`../config.yaml`, default `true`) chooses how the model weights are obtained:

```
# Python 3.11 for the esmc extra; + httpx (esm imports it; not in the lock):
pip install "manifold[esmc] @ git+https://github.com/pegasus-research/manifold.git@<ref>" \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install httpx

# retrain=true (default): train from scratch, upload the weights to S3, then score.
snakemake --cores 1 s9_eval_card

# retrain=false: reuse the saved weights (download from S3, sha-verified) and score — no training.
snakemake --cores 1 s9_eval_card --config retrain=false
```

The chain:
- `s9_train_card` (retrain=true only) → `data/runs/<run>/{checkpoint-*, card_curve.jsonl}` (10,000 steps = 1 epoch,
  contextual mu, ESM-C 600M; `WANDB_MODE=offline`). The committed recipe is the 80GB H100 batch-16 recipe;
  on a 40GB GPU (e.g. an A100) override with `train.batch_size=8 optim.grad_accum=2` (same effective batch
  16) and set `PYTORCH_ALLOC_CONF=expandable_segments:True`. Checkpoints are multi-GB, gitignored.
- `s9_select_ckpt` (retrain=true only) → `best_ckpt.txt` (max held-out `test_nonsyn_ig` among saved steps).
- `s9_model_weights` → `data/weights/<run>.safetensors`. retrain=true copies the selected checkpoint's
  **model.safetensors only** (~2.3 GB — no optimizer/scheduler state, vs the ~6.5 GB full checkpoint),
  records its sha256 in `model.pin.yaml`, and uploads it (+ `card_curve.jsonl`) to
  `s3://pegasus-model-weights/next-step-prediction/<run_name>/`. retrain=false downloads + sha-verifies it.
- `s9_eval_card` → scores the weights into gitignored `data/bundle/{strat,dfe,card_curve}` (fp32; `--bs 16`
  on a 40GB GPU).

Three reproducibility tiers: a **laptop** reproduces the figure from the committed `source-data/fitness-effects/`;
**retrain=false** regenerates the bundle from the saved weights (GPU, no training); **retrain=true** trains
from scratch. On retrain, commit the refreshed `model.pin.yaml` alongside the bundle.

Promote the fresh bundle to the committed seam (the seam has no producing rule, so laptop builds
never try to regenerate it):

```
cp s9/data/bundle/{strat.json,dfe.json,card_curve.jsonl} s9/source-data/fitness-effects/
git add s9/source-data/fitness-effects s9/source-data/corpus.pin.yaml && git commit
```

## Auspice fitness annotation

With the trained model in hand, every observed substitution can be scored by its predicted scaled selective
coefficient **γ = κ·ℓ**, and those scores carried back onto the phylogeny for inspection in
[auspice.us](https://auspice.us). Four rules annotate the actino Auspice tree with two per-node attributes:
**`branch_fitness`** (Σ γ over the node's incoming-branch substitutions — the parent→node fitness delta) and
**`cumulative_fitness`** (the running root→node sum).

Since the trees are now tip-dereplicated upstream (`prune_tree`, `max_per_parent=4`), the `auspice.json` and
the training `substitutions.jsonl.zst` share one pruned tree. But the training corpus still drops branches with
more than `max_subs` (=10) substitutions, so to score **every** branch we rebuild an **uncapped** per-branch
corpus from the fetched tree with the vendored `build_substitutions.py` (`s9/scripts/vendor/`, pinned to the
data-prep commit) and score that — not the training corpus.

```
# Fetch + sha-pin the actino tree, then rebuild the uncapped scoring corpus (laptop; needs AWS creds + the
# biopython/zstandard deps in requirements.txt):
snakemake --cores 1 s9/data/auspice/actino.scoring.jsonl.zst

# Score every branch into the branch-fitness seam (GPU host; trained weights x uncapped corpus):
snakemake --cores 1 s9_score_gamma --config retrain=false       # or retrain=true to train first

# Promote the seam (no producing rule, like the eval bundle) and commit it:
cp s9/data/bundle/branch_fitness.json s9/source-data/fitness-effects/
git add s9/source-data/fitness-effects/branch_fitness.json && git commit

# Annotate the tree from the committed seam (laptop, no GPU) -> drag the output into auspice.us:
snakemake --cores 1 s9_auspice_fitness                          # -> s9/data/auspice/actino.fitness.auspice.json
```

The chain:
- `s9_scoring_corpus` (laptop) runs the vendored builder with `--max-subs` lifted → every branch's
  substitutions, tagged with the shared group, keyed by `child_id` (= the Auspice `node_id` hash).
- `s9_score_gamma` (GPU) scores that corpus with the exact DFE scoring path of `manifold.eval.card.dfe`
  (one shared κ, fp32 forward, γ = κ·ℓ), summing the *observed* substitution's γ per branch into
  `branch_fitness.json` = `{child_id: {branch_fitness, n_subs}}`. It prints a calibration line (median γ,
  fraction γ>0) that should track the eval `dfe.json` foreground.
- `s9_annotate_auspice` (laptop, stdlib only) walks the tree and writes `branch_fitness`/`cumulative_fitness`
  on **every non-root node** (`--coverage all`: branches absent from the corpus — no-substitution or
  unscoreable — get 0), so `cumulative_fitness` is a complete root→node sum. Adds two continuous
  `meta.colorings`; leaves the big annotated tree in gitignored `data/`.

The same `branch_fitness.json` seam can annotate the other phyla's trees unchanged (`child_id` hashes are
phylum-namespaced). Note: the uncapped scoring corpus and the committed (capped) training corpus are different
artifacts — training/eval use the capped `source-data/fitness-effects`, annotation uses the uncapped rebuild.

The frozen-trunk baseline is the same flow with `configs/s9_frozen.yaml` (run name `s9_frozen`);
`manifold eval-card --ckpt init` gives the untrained ESM-C baseline. Once manifold ships on PyPI the
install shortens to `pip install manifold[esmc]`.

## Recipe sweep (λ × MLM-corpus)

A paneled companion to the main figure: does the near-centered **training** DFE of the flagship one-epoch run
survive moving each recipe lever, and does the held-out DFE ever follow? `source-data/sweep/` holds the sweep.

```
source-data/sweep/
  sweep.yaml            # single source of truth: arms + overrides + corpus/MLM-corpus provenance
  curves/<arm>.jsonl    # the committed per-arm card_curve.jsonl seam (promoted by hand; no producing rule)
```

Two levers, each a row; the clean recipe (λ=0.5, backbone LR 1e-4, broad MLM) is the shared **anchor**
(re-trained on Lambda as `s9_sw_anchor`, so every series shares one hardware/software stack) and appears in
both rows. Backbone LR was swept earlier but dropped: it barely moved the hill-climb, so it is not shown.

| lever | levels |
|---|---|
| co-train mix λ | 0, **0.5**, 1 |
| MLM corpus | **broad** (atlas-500k), narrow (all train nodes: internal ∪ leaves) |

All arms train 20,000 steps (= 2.00 epochs) on the **pooled 5-phylum corpus** and score an identical card-eval
subsample (train IG via `rng(0)`, train DFE via `rng(1)`, neither seeded by `train.seed`), so arms are directly
comparable. The narrow (S9-analysis-specific) MLM stream is tree-sourced from the five phyla's pinned
`auspice.json` (`s9_narrow_mlm_corpus` fetches + pins the trees, walks every train node, and verifies the build
against the sha256 recorded in `sweep.yaml`, so it can't silently diverge from the corpus the sweep trained on):

```bash
# narrow = all train nodes (reconstructed internal ancestors ∪ observed leaves), deduplicated across phyla
snakemake --cores 1 s9/data/mlm/narrow.faa.zst
```

Train the arms on a CUDA host. The sweep needs the **DFE-capable manifold** — ref `65c6db7` (branch
`card-curve-dfe`, one commit past `main`), the only tree that logs `{train,test}_dfe_*` on the card curve and
accepts `train.card_eval_dfe_train_limit`. The dispatcher is the usual driver (sequential, resumable — it skips
arms whose curve is already complete):

```bash
# ~4.5 h per arm for the 5 non-anchor arms, one at a time (set MANIFOLD_SRC/MANIFOLD_BIN if your layout differs):
nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &
# DRY_RUN=1 prints the per-arm commands; SMOKE=1 runs a 20-step preflight.
# Snakemake equivalent for one arm:  snakemake --cores 1 s9/data/runs/s9_sw_lam0/card_curve.jsonl
```

Promote each finished curve to the committed seam (like the eval bundle), then rebuild the figure data (laptop):

```bash
for a in lam0 lam1 mlmnarrow; do
  cp s9/data/runs/s9_sw_$a/card_curve.jsonl s9/source-data/sweep/curves/$a.jsonl
done
snakemake --cores 1 s9        # -> viz/card-curve/data/s9-sweep.json (rule s9_card_curve_data)
```

The `card-curve` viz component (`viz/card-curve/`) renders the 2×4 grid (rows = the λ and MLM-corpus levers;
columns = train/held-out nonsyn info gain, train/held-out median DFE). The anchor takes its ramp colour with a
heavier stroke in both rows; λ uses an ordinal blue ramp, the MLM-corpus lever is categorical.
`s9_card_curve_data`'s build asserts the anchor's final-step held-out IG and centered train DFE land in the
expected bands (guards against a grossly wrong curve).

> **λ=0 is a degenerate arm.** With no substitution-loss gradient the readout never trains, so κ stays pinned at
> its 1.0 init and μ is untrained — the panel shows raw ESM-C ℓ scored at κ=1, a real endpoint but not a fit model.

> **Pin note.** `corpus.pin.yaml` pins all five phyla, and `model.pin.yaml`'s `s9_crossphylum` entry names the
> primary **one-epoch narrow** weights (`b0325c4…`) that produced the committed bundle and the Figure 9 panel,
> uploaded to `s3://pegasus-model-weights/next-step-prediction/s9_crossphylum/`. `configs/s9_crossphylum.yaml` encodes this
> same recipe (narrow MLM, λ=0.5, 10,000 steps = 1 epoch), so `retrain=false` reproduces the bundle from those
> exact weights and `retrain=true` retrains the same recipe and re-pins.
