# S9: ribosomal protein S9 substitution analysis

Co-train an ESM-C substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
(bac120 / PF00380.20), **pooled across five phyla** (actino + bacillota + bacter + cyano + pseudo)
under a single shared kappa with contextual mu, against a narrow S9-specific MLM rehearsal corpus, then score it
with a held-out report card. This directory is the reproducible driver; the heavy co-train + scoring
runs with [`manifold`](https://github.com/pegasus-research/manifold) on a CUDA GPU host.

## Layout

```
configs/
  s9_crossphylum.yaml     # vendored manifold recipe (narrow MLM, λ=0.5, 1 epoch) — the primary recipe
scripts/
  relabel_group.py        # relabel records to one shared group (pool -> single shared kappa)
  run_sweep.sh            # sequential, resumable GPU dispatcher for the recipe sweep (reads sweep.yaml)
  pull_sweep_curves.sh    # pull per-arm card curves from the training host into the committed seam (laptop)
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum S3 corpora + rehearsal: sha256 + data-prep commit (the pin)
  model.pin.yaml          # trained weights on S3, keyed by run_name: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl (see below)
data/                     # GITIGNORED: fetched corpora, pooled corpus, training runs, downloaded weights
```

The **reproducibility seam** is `source-data/fitness-effects/`. The GPU stage can't live in a laptop DAG, so
it runs out-of-band on a GPU host and only the small eval bundle is committed. Everything the
manuscript needs is downstream of that bundle.

The analysis-agnostic helpers (`verify_pin.py`, `select_ckpt.py`, `score_gamma.py`,
`annotate_auspice_fitness.py`, `build_narrow_mlm_corpus.py` and the vendored `build_substitutions.py` under
`vendor/`) live in the top-level [`scripts/`](../scripts/), shared with the other analyses.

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
corpus from the fetched tree with the vendored `build_substitutions.py` (`scripts/vendor/`, pinned to the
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

`manifold eval-card --ckpt init` gives an untrained ESM-C baseline. Once manifold ships on PyPI the
install shortens to `pip install manifold[esmc]`.

## Recipe sweep (λ × MLM-corpus)

A paneled companion to the main fitness-effects figure: does the one-epoch narrow recipe's held-out-IG optimum and balanced training
DFE hold up, or shift, as the co-train levers move? `source-data/sweep/` holds the sweep.

```
source-data/sweep/
  sweep.yaml            # single source of truth: arms + overrides + levers + corpus/MLM provenance
  curves/<arm>.jsonl    # the committed per-arm card_curve.jsonl seam (promoted by hand; no producing rule)
```

Two co-train levers, shown as three figure rows:

| row | lever | arms |
|---|---|---|
| 1 | co-train mix λ, **broad** MLM | λ=0, λ=0.5 (anchor), λ=1 |
| 2 | co-train mix λ, **narrow** MLM | λ=0, λ=0.5 (= the primary), λ=1 |
| 3 | MLM corpus at λ=0.5 | broad vs. narrow |

Six arms (the broad and narrow λ=0.5 arms are each shared between their λ-row and row 3). Every arm trains
**20,000 steps (= 2.00 epochs)** on the pooled 5-phylum corpus — twice the primary's one epoch, so the figure
shows the full trajectory past the epoch-1 optimum (the dot) and the subsequent over-fitting. All arms score an
identical card-eval subsample (train IG via `rng(0)`, train DFE via `rng(1)`, neither seeded by `train.seed`),
so arms are directly comparable. The narrow MLM stream is tree-sourced from the five phyla's pinned
`auspice.json` (`s9_narrow_mlm_corpus`, sha-verified against `sweep.yaml` so it can't diverge from the corpus
the sweep trained on):

```bash
snakemake --cores 1 s9/data/mlm/narrow.faa.zst     # narrow = all train nodes (internal ancestors ∪ leaves)
snakemake --cores 1 s9/data/atlas-500k.faa.zst     # broad atlas rehearsal (for the broad-MLM arms)
```

Train the arms on a CUDA host with the **DFE-capable manifold** — ref `65c6db7` (branch `card-curve-dfe`), the
only tree that logs `{train,test}_dfe_*` on the card curve and accepts `train.card_eval_dfe_train_limit`.
`run_sweep.sh` is the driver (sequential or N-GPU lanes, resumable — it skips arms whose curve is already
complete, and guards the pooled-corpus sha):

```bash
# ~4.5 h per arm, one at a time (set MANIFOLD_SRC/MANIFOLD_BIN/PY if your layout differs):
nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &
# GPUS=8 runs one arm per GPU; DRY_RUN=1 prints the per-arm commands; SMOKE=1 runs a 20-step preflight.
```

Promote each finished curve to the committed seam (like the eval bundle), then rebuild the figure data (laptop):

```bash
for a in anchor lam0 lam1 mlmnarrow nlam0 nlam1; do
  cp s9/data/runs/s9_sw_$a/card_curve.jsonl s9/source-data/sweep/curves/$a.jsonl
done
snakemake --cores 1 s9        # -> viz/card-curve/data/s9-sweep.json (rule s9_card_curve_data)
```

The `card-curve` viz component (`viz/card-curve/`) renders the 3×4 grid (A–L): rows are the three lever views
above, columns are train/held-out nonsyn info gain and train/held-out median substitution γ. The broad-λ row
runs dark → base → light purple for λ = 0 → 0.5 → 1, the narrow-λ row dark → base → light blue, and row 3
pairs broad (purple) vs. narrow (blue), following the shared figure palette (`scripts/palette.py`); a dashed guide
marks one epoch (10k steps) and a filled dot marks the primary checkpoint (narrow λ=0.5 at one epoch).
`s9_card_curve_data`'s build asserts the anchor's final-step held-out IG and training DFE land in the expected bands
(guards against a grossly wrong curve). Each lever's `panel` name in `sweep.yaml` (broad, narrow, compare) names its
row for the component's `panels` option, which shows a subset or builds the grid over talk steps (e.g. in zoetrope,
`panels="broad,broad+narrow,all"`).

> **λ=0 is a degenerate arm.** With no substitution-loss gradient the readout never trains, so κ stays pinned at
> its 1.0 init and μ is untrained — the panel shows raw ESM-C ℓ scored at κ=1, a real endpoint but not a fit model.

> **Pin note.** `corpus.pin.yaml` pins all five phyla, and `model.pin.yaml`'s `s9_crossphylum` entry names the
> primary **one-epoch narrow** weights (`b0325c4…`) that produced the committed bundle and the Figure 9 panel,
> uploaded to `s3://pegasus-model-weights/next-step-prediction/s9_crossphylum/`. `configs/s9_crossphylum.yaml` encodes this
> same recipe (narrow MLM, λ=0.5, 10,000 steps = 1 epoch), so `retrain=false` reproduces the bundle from those
> exact weights and `retrain=true` retrains the same recipe and re-pins.

## Model ablation (one lever at a time)

What does each modeling choice actually buy? `source-data/ablation/` holds a one-lever ablation of the
primary recipe: every arm changes exactly **one** thing against the committed model and is scored on the same
held-out fixations, so the table reads as a decomposition of the headline numbers.

```
source-data/ablation/
  ablation.yaml         # single source of truth: arms + overrides + corpus/weights provenance + bootstrap spec
  scores.json           # the committed per-fixation seam: every arm's scores on identical rows (promoted by hand)
  curves/<arm>.jsonl    # the trained arms' card curves (promoted by hand, like the sweep's)
  ablation.json         # the table itself — BUILT from scores.json by `snakemake s9` (rule s9_ablation_table)
```

| arm | what changes | trained |
|---|---|---|
| `primary` | nothing — the committed recipe, re-scored as the anchor | no (pinned weights) |
| `zeroshot` | no fine-tuning at all: raw ESM-C, κ=1, every mutation equally likely | no |
| `frozen` | the ESM-C trunk is frozen; only the readout learns | yes |
| `mu_uniform` | no mutation-spectrum head: every mutation equally likely | yes |
| `loglinear` | selection enters as exp(κℓ) instead of the Kimura fixation probability | yes |
| `aa` | amino acids only: no codons, no synonymous change, 19·L candidates | yes, 2,000 steps |

**There is no retraining noise floor.** No same-recipe re-run (the primary recipe at `train.seed=1` and `=2`)
is trained, so every interval here comes from resampling held-out clades. That covers sampling over the
held-out set but *not* run-to-run variability from data order, the MLM masks and initialization, so a null
result reads "indistinguishable given sampling" rather than "inside the retraining floor". The plumbing is in
place (`train.seed` reaches data order and the MLM masks at the manifold ref below), so adding the floor later
is two arms and ~3 h on one H100.

The amino-acid arm is scored on a different candidate set from the others, so only the **amino-acid-space**
columns compare it with them: each nucleotide arm's probabilities are summed onto the same 19·L grid of
single amino-acid changes. `ablation.json` also carries `code_only`, the information gain of the genetic code
alone on that grid (a flat distribution over the reachable codon changes, no model) — the part of every arm's
amino-acid-space number that is reachability rather than prediction.

Train and score the arms on a CUDA host with manifold ref `40cf93a` (branch `s9-ablation`, off the
DFE-capable `card-curve-dfe`), which adds the three flags the arms set. `scripts/run_ablation.sh` is the
driver, shared with the rubisco ablation like the two laptop builds. It is resumable at both steps (it skips
an arm whose curve already reaches that arm's own step count, and one whose `strat.json` exists), and it
guards the pooled-corpus sha and the primary weights' sha before starting:

```bash
# Pre-flight first: 20 steps per training arm, plus the unmodified base recipe end to end (its step-0 held-out
# nonsynonymous information gain must land on the committed card curve's 0.4417), plus an eval of the two arms
# whose scoring path is new. Nothing it writes collides with the real run.
SMOKE=1 bash scripts/run_ablation.sh s9 2>&1 | tee logs/s9/ablation_smoke.out

# The real run: 4 trainings + 6 evals. A full fine-tuning arm peaks at ~31 GB (measured, including the MLM
# co-train forward at its 1024-token cap) and trains at ~0.1-0.15 s/step on an H100, so an arm is ~40-60 min
# and one lane finishes in ~5-6 h. LANES=2 fits two arms on an 80 GB card and mainly overlaps the serial
# overhead — the dataset builds, the 21 card evals per arm and the eval-card passes. Measured end to end:
# ~2.5 h for the six arms, with a full 10,000-step arm taking 57-77 min depending on lane contention.
# DRY_RUN=1 prints the per-arm commands.
LANES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh s9 > logs/s9/ablation.out 2>&1 < /dev/null &
```

Then pull the bundles back and build the table (laptop, no GPU):

```bash
rsync -av <host>:~/nsp-ablation/s9/data/ablation/ s9/data/ablation/      # one <arm>/strat.json per arm
snakemake --cores 1 s9_ablation_scores                                   # join -> s9/data/ablation/scores.json
cp s9/data/ablation/scores.json s9/source-data/ablation/scores.json      # promote (as for the sweep curves)
cp s9/data/ablation/curves/*.jsonl s9/source-data/ablation/curves/
snakemake --cores 1 s9                                                   # -> source-data/ablation/ablation.json
```

The join is where the checks live: it refuses to write unless every arm's rows line up with the corpus
records by `rec` (with matching roles), the re-scored primary reproduces the committed bundle's held-out
numbers (information gain 1.5279, top-10% recall 0.7338, all-substitution 1.2578), and the amino-acid-space
columns satisfy their algebra against the genetic code computed independently from the corpus. The table
build then reduces that file: means over identical rows, paired differences from the primary, and a 95%
interval from resampling **held-out clades** — not individual fixations, which share ancestry within a clade.
A clade is a maximal connected block of held-out nodes (its root is a held-out node whose parent is not held
out). The five trees hold 778 of them, but the corpus's 13,975 held-out records sit on 3,626 branches
falling in 640 clades, 435 of which contain an amino-acid-changing fixation; the resampling draws the clades
that carry rows, so it is over 640 and 435 units respectively.

> **Weights are not published for the ablation arms.** As with the sweep, the per-fixation scores are the
> seam: `scores.json` plus the card curves, not four 2.3 GB checkpoints.
