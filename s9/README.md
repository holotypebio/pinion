# S9: ribosomal protein S9 substitution analysis

Co-train an ESM-C substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
(bac120 / PF00380.20), **pooled across five phyla** (actino + bacillota + bacter + cyano + pseudo)
under a single shared kappa with contextual mu, against a narrow S9-specific MLM rehearsal corpus, then score it
with a held-out report card. This directory is the reproducible driver; the heavy co-train + scoring
runs with [`manifold`](https://github.com/holotypebio/manifold) on a CUDA GPU host.

## Layout

```
configs/
  s9_crossphylum.yaml     # vendored manifold recipe (narrow MLM, λ=0.5, 1 epoch) — the primary recipe
scripts/
  relabel_group.py        # relabel records to one shared group (pool -> single shared kappa)
  run_sweep.sh            # sequential, resumable GPU dispatcher for the recipe sweep (reads sweep.yaml)
  pull_sweep_curves.sh    # stage all six complete card curves from the host under data/ (laptop)
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum corpora + trees + broad rehearsal: sha256 + data-prep commit
  model.pin.yaml          # trained weights on S3, keyed by run_name: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl
  ablation/               # ablation.yaml + scores.json + curves/; ablation.json is built from scores.json
data/                     # GITIGNORED: fetched/prepared inputs, runs, weights, eval bundles, staged curves
```

The **reproducibility seams** are the eval bundle, sweep curves and ablation scores under `source-data/`.
They have no producing rule: results land in gitignored `data/`, then are promoted by hand. The laptop builds
the figure data and ablation table from those committed seams. GPU rules exist only under `--config gpu=true`,
so a laptop build cannot schedule training or scoring. Fresh weights are exported on the host, then pinned and
published from the laptop.

The analysis-agnostic helpers (`verify_pin.py`, `select_ckpt.py`, `score_gamma.py`,
`annotate_auspice_fitness.py`, `build_narrow_mlm_corpus.py` and the vendored `build_substitutions.py` under
`vendor/`) live in the top-level [`scripts/`](../scripts/), shared with the other analyses.

Note: the compact `substitutions` schema carries no per-candidate alignment columns, so manifold's
`eval-card` skips the per-site forecast — the bundle is `{strat, dfe, card_curve}`, with no
`site.json`. That absence is expected.

## Reproduce

There are three tiers:

- **Figure data from the committed seams.** After step 1, run `snakemake --cores 1 s9`. It builds the two
  figure datasets and ablation table from the checkout; it needs neither a GPU nor an S3 download.
- **Re-score the pinned weights (`retrain=false`).** Steps 1–5 and 8 regenerate the primary eval bundle and
  actino branch fitness without training. Steps 6–7 independently regenerate the sweep and ablation seams.
- **Retrain from scratch (`retrain=true`, the default).** Steps 1–5 and 8 train and score the primary recipe;
  include steps 6–7 to regenerate every S9 seam. The sweep and ablation dispatchers train their own arms
  regardless of the primary workflow's `retrain` setting.

Run commands from the repo root: the laptop checkout, or `~/next-step-prediction` on the host. Blocks say which
machine runs them. Snakemake targets go **before** `--config`, since everything after it is parsed as config.

The laptop needs Python 3.12, Git, rsync, SSH, the `zstd` executable, and AWS CLI v2. Use an AWS profile signed
in through IAM Identity Center (`aws sso login`) with read access to `s3://pegasus-training-data` and
`s3://pegasus-model-weights`; publishing additionally needs write access to the model bucket. The examples use
profile `holotype`; substitute your configured profile. No access keys are stored in this repo.

The host recipe below uses one **80 GB CUDA GPU**, batch 16, with manifold at the pinned ref. The host needs
neither AWS credentials nor GitHub access once the code and all inputs have been staged. It needs network
access for its Python dependencies and the ungated ESM-C 600M download from Hugging Face on first use. The
primary and sweep use `~/manifold` at `65c6db7`; the ablation uses `~/manifold-ablation` at `40cf93a`.

In each laptop shell used below, activate the environment and set the host:

```bash
source .venv/bin/activate                  # after the initial setup in step 1
export AWS_PROFILE=holotype
HOST="ubuntu@<ip>"                         # replace <ip> with the GPU host address
```

### 1. Laptop setup (once)

```bash
# macOS prerequisites (Python 3.12, AWS CLI v2 and the zstd command):
brew install python@3.12 awscli zstd
git clone git@github.com:holotypebio/next-step-prediction.git && cd next-step-prediction
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone git@github.com:holotypebio/manifold.git ../manifold
export AWS_PROFILE=holotype
aws sso login --profile "$AWS_PROFILE"
aws sts get-caller-identity
HOST="ubuntu@<ip>"                         # replace <ip> with the GPU host address
```

For an existing checkout, use it and its sibling manifold clone instead of cloning again. Re-activate the venv
in later shells and renew the AWS sign-in when it expires. `manifold` is installed only on the GPU host.

### 2. Fetch and build the inputs (laptop)

```bash
# Target all five raw corpora and trees explicitly, even if the pool/narrow outputs already exist.
# The scoring corpus covers every actino branch, including branches over the training corpus's cap.
snakemake --cores 1 s9/data/{actino,bacillota,bacter,cyano,pseudo}.jsonl.zst \
    s9/data/auspice/{actino,bacillota,bacter,cyano,pseudo}.auspice.json \
    s9/data/substitutions.jsonl.zst s9/data/mlm/narrow.faa.zst \
    s9/data/auspice/actino.scoring.jsonl.zst s9/data/auspice/actino.scoring.stats.json

# retrain=false only: download and sha-verify the pinned weights, and fetch their card curve.
snakemake --cores 1 s9/data/weights/s9_crossphylum.safetensors \
    s9/data/runs/s9_crossphylum/card_curve.jsonl
```

The five phyla are `actino`, `bacillota`, `bacter`, `cyano` and `pseudo`. Each raw corpus and tree is checked
against `source-data/corpus.pin.yaml`. The pooled corpus has 173,595 records (159,620 train, 13,975 test), all
relabeled to `s9_crossphylum` for one shared κ. Narrow MLM contains 42,028 unique amino-acid sequences from all
train nodes in those five trees, including reconstructed ancestors and zero-change leaves; its SHA is checked
against `sweep.yaml`.
The broad atlas rehearsal is needed only for the sweep and is fetched in step 6.

Finish preparation after changing prep scripts, then ship both their inputs and outputs in step 3. Copying only
the pooled corpus or omitting the scoring `.stats.json` sidecar can make Snakemake schedule preparation and
S3 fetches again on the host.

### 3. Set up and stage the GPU host (once per host)

Export manifold at the exact ref in `config.yaml`, including its `uv.lock`. Ship the tracked repo files and the
full preparation chain. `rsync -a` preserves the laptop's mtimes, so prepared outputs remain newer than their
inputs on the host. Repeat this transfer after refreshing code or inputs.

```bash
# laptop
REF=$(python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['manifold']['ref'])")
git -C ../manifold fetch --tags origin
git -C ../manifold archive --format=tar "$REF" | ssh "$HOST" 'mkdir -p ~/manifold && tar -x -C ~/manifold'
{
  git ls-files
  for phylum in actino bacillota bacter cyano pseudo; do
    printf '%s\n' "s9/data/$phylum.jsonl.zst" "s9/data/auspice/$phylum.auspice.json"
  done
  printf '%s\n' s9/data/substitutions.jsonl.zst s9/data/mlm/narrow.faa.zst \
    s9/data/auspice/actino.scoring.jsonl.zst s9/data/auspice/actino.scoring.stats.json
} | rsync -a --files-from=- . "$HOST:next-step-prediction/"

# retrain=false only: ship the verified weights and their card curve.
rsync -aR s9/data/weights/s9_crossphylum.safetensors s9/data/runs/s9_crossphylum/card_curve.jsonl \
    "$HOST:next-step-prediction/"
```

On the host, install manifold's locked environment with Python 3.11, which its `esmc` extra requires. The pinned
lock includes `httpx` only for Python ≥ 3.12, although `esm` imports it, so install it explicitly. Keep Snakemake
in a separate Python 3.12 environment.

```bash
# host
curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/manifold && ~/.local/bin/uv sync --extra esmc --python 3.11 && ~/.local/bin/uv pip install httpx && cd
~/.local/bin/uv venv ~/snakemake-venv --python 3.12
~/.local/bin/uv pip install --python ~/snakemake-venv/bin/python snakemake==9.27.0 pyyaml
```

### 4. Train and score the primary (host)

The job lists below assume a fresh primary run and bundle directory, apart from the weights and curve staged
for `retrain=false`. Existing outputs can satisfy targets: `retrain=true` selects the training path but does
not force a new training run. Before an independent retrain on a reused host, preserve the previous primary
run, exported weights and bundle together elsewhere. Reuse those paths only when continuing the same run.

```bash
# host
cd ~/next-step-prediction && mkdir -p logs/s9
export PATH=~/manifold/.venv/bin:$PATH CUDA_VISIBLE_DEVICES=0
~/snakemake-venv/bin/snakemake -n --cores 1 s9_gpu --config gpu=true
setsid nohup ~/snakemake-venv/bin/snakemake --cores 1 s9_gpu --config gpu=true \
    > logs/s9/gpu.out 2>&1 < /dev/null &
tail -f logs/s9/gpu.out
```

For `retrain=false`, use `--config gpu=true retrain=false` in **both** Snakemake lines. The dry run should list
only `s9_eval_card`, `s9_score_gamma` and the aggregate target. For `retrain=true`, it additionally lists
`s9_train_card`, `s9_select_ckpt` and `s9_model_weights`. Neither mode should schedule fetch, pool, narrow-MLM,
scoring-corpus preparation or publication jobs. If it does, finish preparation on the laptop and repeat the
step-3 transfer before launching. The fetch rules still exist; complete staging is what keeps the host from
needing AWS.

`CUDA_VISIBLE_DEVICES=0` keeps the primary on one card on a multi-GPU host; otherwise HF Trainer can use
DataParallel and change the effective batch. `s9_gpu` runs this chain:

- `s9_train_card` (retrain=true): 10,000 steps, approximately one epoch, with narrow MLM and `WANDB_MODE=offline`.
- `s9_select_ckpt`: choose the saved step with highest held-out `test_nonsyn_ig`; this recipe saves step 10,000.
- `s9_model_weights`: export only the selected `model.safetensors` (~2.3 GB, without optimizer state), locally.
- `s9_eval_card`: write `s9/data/bundle/{strat.json,dfe.json,card_curve.jsonl}`.
- `s9_score_gamma`: write `s9/data/bundle/branch_fitness.json` from the uncapped **actino** scoring corpus.

Wait for successful completion before pulling results. The combined log is `logs/s9/gpu.out`; individual rule
logs are `logs/s9/<rule>.txt`. A retrain preserves the recipe, not the exact learned weights or reported values.
Pinned-weight evaluation can also shift slightly across hardware; the sweep provenance records roughly
0.1–0.4% changes in information gain between H100 and A100 runs while step-0 DFE medians matched exactly.

### 5. Pull back, publish and promote (laptop)

```bash
# laptop
mkdir -p s9/data/bundle
rsync -a "$HOST:next-step-prediction/s9/data/bundle/" s9/data/bundle/

# retrain=true only: pull the new weights and curve, then record their pin and publish from the laptop.
mkdir -p s9/data/weights s9/data/runs/s9_crossphylum
rsync -a "$HOST:next-step-prediction/s9/data/weights/s9_crossphylum.safetensors" s9/data/weights/
rsync -a "$HOST:next-step-prediction/s9/data/runs/s9_crossphylum/card_curve.jsonl" s9/data/runs/s9_crossphylum/
snakemake --cores 1 s9_publish_weights

# Both paths: promote the primary eval bundle and actino branch-fitness seam.
cp s9/data/bundle/{strat.json,dfe.json,card_curve.jsonl,branch_fitness.json} s9/source-data/fitness-effects/
```

`s9_publish_weights` records the new SHA in `source-data/model.pin.yaml`, uploads the weights and card curve to
the model bucket, then writes `s9/data/weights/s9_crossphylum.s3.txt` as its receipt. Fetching the card curve has
its own rule, so a missing curve alone does not re-download existing weights. Review and commit the new model
pin with the promoted primary seams at step 8.

### 6. Recipe sweep (host, then laptop; optional)

This rebuilds all six 20,000-step curves using the primary's `~/manifold` environment at `65c6db7`. It needs the
broad atlas stream as well as the staged narrow stream. The committed sweep ran on an 8×A100-80GB host; the
default below runs arms sequentially on one 80 GB GPU. `GPUS=N` uses N lanes, one arm per GPU.

```bash
# laptop
snakemake --cores 1 s9/data/atlas-500k.faa.zst
rsync -aR s9/data/atlas-500k.faa.zst "$HOST:next-step-prediction/"
```

```bash
# host
cd ~/next-step-prediction && mkdir -p logs/s9
DRY_RUN=1 bash s9/scripts/run_sweep.sh
SMOKE=1 bash s9/scripts/run_sweep.sh 2>&1 | tee logs/s9/sweep_smoke.out
GPUS=1 setsid nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 < /dev/null &
tail -f logs/s9/sweep.out                  # ends "=== sweep finished: all 6 arms complete ==="
```

The dispatcher reads `base_config`, arms and overrides from `sweep.yaml`, checks the pooled corpus, and skips
already-complete arms. Smoke runs use separate `_smoke` directories and 20 steps per arm. `MANIFOLD_SRC`,
`MANIFOLD_BIN` and `PY` all default to the corresponding paths under `~/manifold`; override them together if
using a different installation. Do not run the sweep concurrently with the primary or ablation on the same GPU.
Resume with unchanged inputs, manifold ref and manifest; completed curves are skipped based on their step
count. Preserve old sweep run directories separately before starting an experiment with changed settings.

After all six arms finish, stage and validate the curves locally, then promote explicitly:

```bash
# laptop
HOST="$HOST" bash s9/scripts/pull_sweep_curves.sh && \
    cp s9/data/sweep/curves/{anchor,lam0,lam1,mlmnarrow,nlam0,nlam1}.jsonl s9/source-data/sweep/curves/
```

The pull helper defaults to remote `~/next-step-prediction` (`REMOTE` overrides it). It requires a complete,
valid curve for every arm before replacing the staged set under `s9/data/sweep/curves/`. Missing or partial
remote runs fail without modifying the committed curves. The `cp` is the promotion step; `&&` prevents a
failed pull from promoting an older staged set.

### 7. Model ablation (host, then laptop; optional)

The six-arm ablation uses a separate manifold export at `source-data/ablation/ablation.yaml`'s `manifold_ref`
(`40cf93a`), which implements its additional model switches. It reuses the step-2 inputs and primary weights.
The dispatcher checks the corpus and primary-weight hashes before starting.

After a retrain, first update **only** `weights.sha256` in `s9/source-data/ablation/ablation.yaml` to the new
`s9_crossphylum` SHA in `s9/source-data/model.pin.yaml`. The base recipe's smoke comparison and the laptop join
must use the primary bundle promoted in step 5, so ship that bundle and the current pins together. On a reused
host, keep prior ablation outputs in a separate directory before evaluating a changed primary; the dispatcher
skips existing bundles and does not detect a changed anchor from their presence alone.

```bash
# laptop
ABL=$(python -c "import yaml; print(yaml.safe_load(open('s9/source-data/ablation/ablation.yaml'))['manifold_ref'])")
git -C ../manifold archive --format=tar "$ABL" | ssh "$HOST" 'mkdir -p ~/manifold-ablation && tar -x -C ~/manifold-ablation'
rsync -aR s9/source-data/model.pin.yaml s9/source-data/ablation/ablation.yaml \
    s9/source-data/fitness-effects/strat.json s9/source-data/fitness-effects/dfe.json \
    s9/source-data/fitness-effects/card_curve.jsonl s9/source-data/fitness-effects/branch_fitness.json \
    "$HOST:next-step-prediction/"
```

```bash
# host
cd ~/manifold-ablation && ~/.local/bin/uv sync --extra esmc --python 3.11 && ~/.local/bin/uv pip install httpx
cd ~/next-step-prediction

# Separate smoke runs: 20 steps for each training arm plus the unmodified base recipe,
# followed by evaluation of the aa and mu_uniform arms' new scoring paths.
SMOKE=1 bash scripts/run_ablation.sh s9 2>&1 | tee logs/s9/ablation_smoke.out

# Compare the base smoke's step-0 held-out nonsynonymous IG with the promoted primary curve.
~/manifold-ablation/.venv/bin/python - <<'PYEOF'
import json
for label, path in [
    ("primary", "s9/source-data/fitness-effects/card_curve.jsonl"),
    ("smoke", "s9/data/runs/s9_crossphylum_smoke/card_curve.jsonl"),
]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    row = next(row for row in rows if row["step"] == 0)
    print(label, row["test_nonsyn_ig"])
PYEOF

```

Inspect the smoke comparison before launching the full run: the committed primary's step-0 value is 0.441710,
and the original S9 smoke reproduced it exactly. The dispatcher prints completion but does not perform this
numerical comparison itself. Investigate a discrepancy before continuing, accounting for the hardware
variation noted in step 4. `DRY_RUN=1 bash scripts/run_ablation.sh s9` prints the per-arm commands.

```bash
# host: four trainings + six evals; two arms fit on one 80 GB H100 (~31 GB peak per fine-tuning arm).
LANES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh s9 > logs/s9/ablation.out 2>&1 < /dev/null &
tail -f logs/s9/ablation.out              # ends "=== ablation finished: all 6 arms trained and scored ==="
```

The measured six-arm run took **2 h 31 min on one H100 80 GB with `LANES=2`**. The 10,000-step training arms
took 57–77 min with lane contention; the 2,000-step amino-acid arm took 36 min, and evals took 4–7 min. These
are the recorded ablation timings in [the S9 lab notebook](../notes/2026-10-20-s9-ablation.md), not timings
for a fresh run of this runbook.

```bash
# laptop: all five pinned trees from step 2 are needed by this join, as well as the pooled corpus.
rsync -a "$HOST:next-step-prediction/s9/data/ablation/" s9/data/ablation/
snakemake --cores 1 s9_ablation_scores
cp s9/data/ablation/scores.json s9/source-data/ablation/
cp s9/data/ablation/curves/*.jsonl s9/source-data/ablation/curves/
```

### 8. Build the figure data and annotated tree, then commit (laptop)

```bash
# laptop
snakemake --cores 1 s9
snakemake --cores 1 s9_auspice_fitness
git status --short s9/source-data viz/fitness-effects viz/card-curve
```

`snakemake s9` builds `viz/fitness-effects/data/s9.json`, `viz/card-curve/data/s9-sweep.json` (with its metadata),
and `s9/source-data/ablation/ablation.json` from the committed seams. `s9_auspice_fitness` builds
`s9/data/auspice/actino.fitness.auspice.json` for [auspice.us](https://auspice.us); this large tree stays gitignored.
Review and commit the promoted seams with the rebuilt figure data, plus `model.pin.yaml` and the updated
`ablation.yaml` after a retrain. Primary-only runs retain the previously committed sweep and ablation seams.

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

Reproduce step 2 prepares the scoring corpus, step 4 scores it, step 5 promotes the branch-fitness seam, and
step 8 builds the annotated tree on the laptop.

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

The current scoring corpus and `branch_fitness.json` cover **actino only**. The other four trees contribute to
training and narrow MLM but cannot be annotated from this seam: their branch IDs are phylum-namespaced and
need their own uncapped scoring corpora and GPU scoring passes. Training and eval use the capped pooled corpus;
actino annotation uses the separate uncapped rebuild.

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
the sweep trained on). Reproduce step 6 fetches the broad stream, runs the sweep and stages all six complete
curves before explicit promotion. The dispatcher is resumable, skipping completed arms, and uses the same
DFE-capable manifold ref as the primary (`65c6db7`, tag `s9-primary-65c6db7`). The committed sweep's provenance
and hardware-rounding comparison are recorded in `sweep.yaml`.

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
requires two more trained arms.

The amino-acid arm is scored on a different candidate set from the others, so only the **amino-acid-space**
columns compare it with them: each nucleotide arm's probabilities are summed onto the same 19·L grid of
single amino-acid changes. `ablation.json` also carries `code_only`, the information gain of the genetic code
alone on that grid (a flat distribution over the reachable codon changes, no model) — the part of every arm's
amino-acid-space number that is reachability rather than prediction.

Reproduce step 7 runs the arms with manifold ref `40cf93a` (branch `s9-ablation`, off the DFE-capable
`card-curve-dfe`), which adds the three flags the arms set. `scripts/run_ablation.sh` is shared with the Rubisco
ablation, as are the two laptop builds. It skips training when an arm's curve reaches its step count and its
final model exists, and skips scoring when its `strat.json` exists. The committed seam is the joined per-fixation scores
and card curves; the ablation table is rebuilt from those on the laptop.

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
