# S9: ribosomal protein S9 substitution analysis

Co-train an ESM-C substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
(bac120 / PF00380.20), **pooled across five phyla** (actino + bacillota + bacter + cyano + pseudo)
under a single shared kappa with contextual mu, against a narrow S9-specific MLM rehearsal corpus, then score it
with a held-out report card. This directory is the reproducible driver; the heavy co-train + scoring
runs with [`manifold`](https://github.com/holotypebio/manifold) on a CUDA GPU host.

## Layout

```
configs/
  s9.yaml                 # vendored manifold recipe (narrow MLM, λ=0.5, 1 epoch) — the primary recipe
scripts/
  run_sweep.sh            # sequential, resumable GPU dispatcher for the recipe sweep (reads sweep.yaml)
  pull_sweep_curves.sh    # stage all six complete card curves from the host under data/ (laptop)
  nn_cases.py             # neutral network: the clade slices and lineages, picked from the actino tree by rule
  neutral_network.py      # neutral network: the tree-wide analyses (tree) and one slice's (slice); self-test
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum sources (corpus + tree + analysis), the narrow MLM sha, broad rehearsal,
                          #   the GTDB r226 taxonomy
  model.pin.yaml          # trained weights on S3, keyed by protein: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl
  ablation/               # ablation.yaml + scores.json + curves/; ablation.json is built from scores.json
  neutral-network/        # committed neutral-network seam: cases.json, tree.json, slice.<case>.json
data/                     # GITIGNORED: the model stage's corpora, trees, runs, weights, bundle; staged curves
```

The model itself comes from the shared [model stage](../model/README.md) (`model/model.smk`, entry `proteins.s9`
in `config.yaml`). It fetches the five sources and pools them under the recipe's group tag `s9_crossphylum` (one
shared κ). Then it builds the narrow MLM and scoring corpora, trains and scores on the GPU host, and publishes the
weights. `s9.smk` holds what starts from there: the figure data, the recipe sweep and the ablation builds.

The **reproducibility seams** are the eval bundle, sweep curves and ablation scores under `source-data/`.
They have no producing rule: results land in gitignored `data/`, then are promoted by hand. The laptop builds
the figure data and ablation table from those committed seams. GPU rules exist only under `--config gpu=true`,
so a laptop build cannot schedule training or scoring. Fresh weights are exported on the host, then pinned and
published from the laptop.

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

The primary and sweep use `~/manifold` at `65c6db7`; the ablation uses `~/manifold-ablation` at `40cf93a`.

In each laptop shell used below, set:

```bash
export AWS_PROFILE=holotype
P=s9
HOST="ubuntu@<ip>"                         # replace <ip> with the GPU host address
```

### 1–5. The primary model (laptop, then host, then laptop)

Follow [the model runbook](../model/README.md#reproduce), steps 1–5, with `P=s9`:

1. Laptop setup.
2. `snakemake --cores 4 s9_inputs`, adding `--config retrain=false` to also fetch the pinned weights.
3. Stage the host with `s9/data/host-inputs.txt`.
4. `s9_gpu --config gpu=true` on the host.
5. Pull back, publish (`s9_publish_weights`, retrain only), promote the eval seam and run `s9_auspice_fitness`.

Specific to S9:

- **Sources:** the five phyla `actino`, `bacillota`, `bacter`, `cyano` and `pseudo`, pooled in that order. The pool
  has 173,595 records (159,620 train, 13,975 test), all relabeled to `s9_crossphylum`. Its decompressed sha256 is
  checked by the ablation and sweep dispatchers against their manifests.
- **Narrow MLM:** 42,028 unique amino-acid sequences from all train nodes of the five trees, checked against
  `mlm_narrow` in the corpus pin (the same sha as `sweep.yaml`).
- **Scored tree:** `actino` only (`scored: [actino]`), as in the committed `branch_fitness.json`. `s9_gpu` also
  writes the per-node dump `s9/data/bundle/logp.actino.npz`, which the [neutral network](#neutral-network-actino)
  reads.
- **Memory:** the recipe peaks at ~31 GB at batch 16 on one 80 GB GPU. The broad atlas rehearsal is needed
  only for the sweep (step 6).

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

The twelve-arm ablation uses a separate manifold export at `source-data/ablation/ablation.yaml`'s `manifold_ref`
(`40cf93a`), which implements its additional model switches. It reuses the step-2 inputs and primary weights.
The dispatcher checks the corpus and primary-weight hashes before starting.

After a retrain, first update **only** `weights.sha256` in `s9/source-data/ablation/ablation.yaml` to the new
`s9` SHA in `s9/source-data/model.pin.yaml`. The base recipe's smoke comparison and the laptop join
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
    ("smoke", "s9/data/runs/s9_smoke/card_curve.jsonl"),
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
# host: ten trainings + twelve evals; two arms fit on one 80 GB H100 (~31 GB peak per fine-tuning arm).
LANES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh s9 > logs/s9/ablation.out 2>&1 < /dev/null &
tail -f logs/s9/ablation.out              # ends "=== ablation finished: all 12 arms trained and scored ==="
```

The measured original six-arm run (before `lambda1`, the λ-profile arms and the seed arms) took **2 h 31 min
on one H100 80 GB with `LANES=2`**. The 10,000-step training arms took 57–77 min with lane contention; the
2,000-step amino-acid arm took 36 min, and evals took 4–7 min. These are the recorded ablation timings in
[the S9 lab notebook](../notes/2026-10-20-s9-ablation.md), not timings for a fresh run of this runbook. The later
arms (`lambda1`, then `seed1`, `seed2`, `lambda0`, `lambda025` and `lambda075`) each add one more 10,000-step
training and eval; they were run on their own and merged into the committed scores, as below. Their timings
are in [the λ-profile note](../notes/2026-10-30-lambda-profile.md).

```bash
# laptop: all five pinned trees from step 2 are needed by this join, as well as the pooled corpus.
rsync -a "$HOST:next-step-prediction/s9/data/ablation/" s9/data/ablation/
snakemake --cores 1 s9_ablation_scores
cp s9/data/ablation/scores.json s9/source-data/ablation/
cp s9/data/ablation/curves/*.jsonl s9/source-data/ablation/curves/
```

To add arms to the committed ablation without re-running the others, whose weights are not kept, train and
score only the new ones with `ARMS_ONLY`. Then merge each into the committed `scores.json` with `--add-arm`.
That merge validates the arm against the committed file (rows line up by `rec`, roles match, and the
model-free `ig_aa_code` column is reproduced exactly), so it needs neither the corpus nor the trees, and it
copies the arm's curve into `curves/`. On a multi-GPU host, `CUDA_VISIBLE_DEVICES` gives the dispatcher its
GPUs (lane g runs on the g-th of them, wrapping), so the S9 and Rubisco dispatchers can split one host:

```bash
# host: five arms on GPUs 5-7, two to a GPU where they wrap
CUDA_VISIBLE_DEVICES=5,6,7 LANES=5 ARMS_ONLY="seed1 seed2 lambda0 lambda025 lambda075" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh s9 > logs/s9/ablation_lambda.out 2>&1 < /dev/null &
```

```bash
# laptop
for arm in seed1 seed2 lambda0 lambda025 lambda075; do
    rsync -a "$HOST:next-step-prediction/s9/data/ablation/$arm/" "s9/data/ablation/$arm/"
    python scripts/build_ablation_scores.py --manifest s9/source-data/ablation/ablation.yaml \
        --bundles s9/data/ablation --out s9/source-data/ablation/scores.json --add-arm "$arm"
done
snakemake --cores 1 s9/source-data/ablation/ablation.json
```

### 8. Build the figure data and annotated tree, then commit (laptop)

```bash
# laptop
snakemake --cores 1 s9
snakemake --cores 1 s9_auspice_fitness
git status --short s9/source-data manuscript/viz/fitness-effects manuscript/viz/card-curve
```

`snakemake s9` builds `manuscript/viz/fitness-effects/data/s9.json`, `manuscript/viz/card-curve/data/s9-sweep.json` (with its metadata),
and `s9/source-data/ablation/ablation.json` from the committed seams. `s9_auspice_fitness` builds
`s9/data/auspice/actino.fitness.auspice.json` for [auspice.us](https://auspice.us); this large tree stays gitignored.
Review and commit the promoted seams with the rebuilt figure data, plus `model.pin.yaml` and the updated
`ablation.yaml` after a retrain. Primary-only runs retain the previously committed sweep and ablation seams.

## Auspice fitness annotation

With the trained model in hand, every observed substitution can be scored by its predicted scaled selective
coefficient **γ = κ·ℓ**, and those scores carried back onto the phylogeny for inspection in
[auspice.us](https://auspice.us). The [model stage](../model/README.md) annotates the actino Auspice tree with two per-node attributes:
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
- `model_scoring_corpus` (laptop) runs the vendored builder with `--max-subs` lifted → every branch's
  substitutions, tagged with the shared group, keyed by `child_id` (= the Auspice `node_id` hash).
- `model_score_gamma` (GPU) scores that corpus with the exact DFE scoring path of `manifold.eval.card.dfe`
  (one shared κ, fp32 forward, γ = κ·ℓ), summing the *observed* substitution's γ per branch into
  `branch_fitness.json` = `{child_id: {branch_fitness, n_subs}}`. It prints a calibration line (median γ,
  fraction γ>0) that should track the eval `dfe.json` foreground.
- `model_annotate_auspice` (laptop, stdlib only) walks the tree and writes `branch_fitness`/`cumulative_fitness`
  on **every non-root node** (`--coverage all`: branches absent from the corpus — no-substitution or
  unscoreable — get 0), so `cumulative_fitness` is a complete root→node sum. Adds two continuous
  `meta.colorings`; leaves the big annotated tree in gitignored `data/`.

The committed `branch_fitness.json` covers **actino only** (`scored: [actino]` in `config.yaml`). The other
four trees contribute to training and narrow MLM. Scoring them too means dropping `scored`, which adds their
uncapped corpora to the pooled scoring corpus and needs a new GPU scoring pass.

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
`auspice.json` (`model_narrow_mlm_corpus`, sha-verified against the same sha as `sweep.yaml` so it can't diverge from the corpus
the sweep trained on). Reproduce step 6 fetches the broad stream, runs the sweep and stages all six complete
curves before explicit promotion. The dispatcher is resumable, skipping completed arms, and uses the same
DFE-capable manifold ref as the primary (`65c6db7`, tag `s9-primary-65c6db7`). The committed sweep's provenance
and hardware-rounding comparison are recorded in `sweep.yaml`.

The `card-curve` viz component (`manuscript/viz/card-curve/`) renders the 3×4 grid (A–L): rows are the three lever views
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

> **Pin note.** `corpus.pin.yaml` pins all five phyla, and `model.pin.yaml`'s `s9` entry names the
> primary **one-epoch narrow** weights (`b0325c4…`) that produced the committed bundle and the Figure 9 panel,
> uploaded to `s3://pegasus-model-weights/next-step-prediction/s9/`. `configs/s9.yaml` encodes this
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
| `seed1`, `seed2` | nothing but `train.seed` (1, 2; the primary ran at 42): the retraining noise floor | yes |
| `zeroshot` | no fine-tuning at all: raw ESM-C, κ=1, every mutation equally likely | no |
| `frozen` | the ESM-C trunk is frozen; only the readout learns | yes |
| `mu_uniform` | no mutation-spectrum head: every mutation equally likely | yes |
| `loglinear` | selection enters as exp(κℓ) instead of the Kimura fixation probability | yes |
| `lambda0` | MLM only: co-train mix λ=0, so the readout is untrained (κ=1, μ≡1) | yes |
| `lambda025` | co-train mix λ=0.25 | yes |
| `lambda075` | co-train mix λ=0.75 | yes |
| `lambda1` | pure substitution objective: co-train mix λ=1, so L_MLM is weighted to zero | yes |
| `aa` | amino acids only: no codons, no synonymous change, 19·L candidates | yes, 2,000 steps |

The five arms with a `lambda` key in `ablation.yaml` (`lambda0`, `lambda025`, `primary` at λ=0.5, `lambda075`,
`lambda1`) vary only the co-train mix, each at the primary's 10,000-step budget. The table build also collects
them, sorted by λ, into `ablation.json`'s `lambda_profile`. This is a different λ comparison from the recipe
sweep's: those arms run 20,000 steps on a cosine schedule, so their 10,000-step points are mid-anneal models,
not the primary recipe at another λ. At λ=0 the substitution readout gets no gradient: κ stays at 1, and the
arm drops the μ head (μ≡1), which would otherwise stay at its random init. That leaves `lambda0` an uncalibrated
readout of a trunk fine-tuned on the narrow MLM corpus. Against `zeroshot`, it shows what that fine-tuning buys;
against the primary, what co-training on substitutions buys.

**The retraining noise floor.** Every interval comes from resampling held-out clades, which covers sampling
over the held-out set but *not* run-to-run variability from data order, the MLM masks and initialization. The
two `replicate: true` arms measure that variability: the primary recipe re-trained with only `train.seed`
changed (1 and 2; the primary ran at manifold's default, 42). `ablation.json`'s `noise_floor` gives each
metric's values across the three runs, with their sd and range. Read another arm's Δ against both the clade
interval and that spread.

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

## Neutral network (actino)

Fontana and Schuster's neutral networks connect genotypes of equal fitness by single mutations. With Pinion's
fitness effect of every single amino-acid change at every node, this analysis maps S9's network on the
Actinomycetota tree, from the whole tree down to one clade and one lineage. The plan, with the reasoning behind
each choice, is [the spec](../notes/2026-11-08-s9-neutral-network-spec.md); what was run and why it departs from the
spec in places is [the lab note](../notes/2026-11-08-s9-neutral-network.md).

At node n carrying residue r at alignment column i, γ_n(i, v) = κ·(log p_n(v | i) − log p_n(r | i)) for every
alternative v, from the per-node dump. A mutation is **allowed** when γ > −1, the drift barrier. Columns are the
128 of 205 occupied in at least 99% of nodes. Nodes carrying residues at fewer than 95% of those columns (189
truncated sequences and the short reconstructed root) are left out of every sample.

### What it computes

- **Is γ a landscape?** On the 1,869 single-residue branches, forward γ_p(j, v) against reverse γ_c(j, r). Their
  half difference estimates the fitness change; their half sum is a both-ways bias that a landscape has at zero.
- **Ridge height.** A branch's fitness change from both of its ends, ½ Σ_j [γ_p(j, c_j) − γ_c(j, p_j)] over its
  residue changes, summed from the root. This is exact when a branch's changes interact at most pairwise, and it
  cancels the both-ways bias. The parent-only sum that `branch_fitness` accumulates misses every interaction among
  a branch's own changes.
- **Turnover.** For up to 200 sampled tips per main GTDB order (and 200 from the other orders), each tip against
  every ancestor on its root path: the share of the ancestor's allowed mutations at their shared sites (same
  residue in both) that are still allowed in the tip, by their residue differences. Without epistasis the share
  is exactly 1. Medians over tips, 95% intervals from a GTDB-family bootstrap, and the same for held-out tips.
- **Landscape space and sequence space.** Up to 400 nodes per main order, the case clades and lineages, and their
  LCA closure. Landscape distance is the RMS γ difference over the 19 alternatives at sites where two nodes carry
  the same residue, so a changed site's own flip never counts. Sequence distance is the share of differing
  residues. Both are embedded by classical MDS, the sequence layout Procrustes-aligned to the landscape layout.
- **Clade slices.** One case per main order (`nn_cases.py`): the clade with the most distinct tip sequences whose
  observed residues at its variable sites combine to at most 2^15 genotypes. Every combination is forwarded on the
  GPU host. On the slice, one fitness per genotype is fitted by least squares to the antisymmetric halves of both
  directions of every edge, then split into additive, pairwise and higher-order shares. The slice is also laid out
  by McCandlish's (2011) eigenvectors of the weak-mutation walk (uniform mutation, Kimura fixation).
- **Lineages.** The root-to-tip path to the case-clade tip with the most residue changes on its path. Shown are the
  mutations whose allowed status changes along it, the 120 with the largest γ swing.

### Results

- **γ behaves like a landscape in S9, unlike Rubisco.**
  - Forward and reverse γ are both positive on 19% of single-residue branches (Rubisco: 81%), with a median
    both-ways bias of +0.21.
  - On every slice, one fitness per genotype explains 97.5–99.7% of the antisymmetric halves.
- **Within a clade, fitness is nearly additive.**
  - The slices' fitness is 97.0–99.9% additive.
  - In every slice, the genotypes within the drift barrier of the clade ancestor form one connected set (4.5–70%
    of the slice).
  - The two-ended ridge height of the clade's nodes agrees with the slice fit (Pearson r 0.985–0.997).
  - McCandlish's layout therefore reduces to a grid of single neutral sites flipping (slowest relaxation times
    ≈ 0.5, the value for a neutral two-state site). The figure shows the slice as fitness against residue
    differences instead, with the layout behind a switch.
- **Across the tree, the allowed set turns over.** An ancestor's allowed mutations are still allowed in a
  descendant at these medians:

  | Residue differences | All tips | Held-out tips |
  |:--|--:|--:|
  | 1 | 97.5% | 98.0% |
  | 5–8 | 87.5% | 88.0% |
  | 9–16 | 72.9% | 72.2% |
  | 17–32 | 48.2% | 38.7% |
  | 33+ | 31.8% | 33.0% |

  - The half-life is 22 residue differences (18 for held-out tips).
  - The rank correlation of all γ at shared sites stays at 0.85 even at 33+ differences: the bulk of the landscape
    is conserved while its nearly neutral edge turns over.
- **Landscapes track sequence only loosely.**
  - Spearman ρ between sequence distance and shared-site landscape distance is 0.35. For the Rubisco-style
    full-profile distance, which includes each changed site's own flip, it is 0.73.
  - Landscape distance rises from 0.21 at one residue difference to 2.24 at 33–64, then levels off (2.16 at 65+).
  - Order explains 74% of the spread in landscape space and 91% in sequence space.
- **Summed from the root, ridge height is not level.**
  - The two-ended sum climbs to a median of +113 at the tips. The parent-only sum falls to −81 (the residue-level
    counterpart of `cumulative_fitness`).
  - Single-change branches average −0.02 and the per-branch mean is −0.52. The climb comes from a few deep
    backbone branches shared by thousands of tips, which the model scores as large gains over their reconstructed
    parents (+8 to +22 each).
  - The local view does not see deep ancestors below the ridge: about 0.5–0.8% of mutations go uphill (γ > 1)
    at every depth. The deep reconstructions are the likely cause, not a real rise in fitness.

### Reproduce

The GPU work is two forward passes on one host, after the [model runbook](../model/README.md#reproduce) steps 1–3
with `retrain=false`: the per-node dump of the actino tree (the model stage's `model_dump_logp`) and the slices.
An A100 40 GB took 3 minutes for the 12,117 unique actino sequences and 20 minutes for the 90,112 slice genotypes.

```bash
# laptop: the GTDB taxonomy, the cases and the slices' genotypes (seconds)
snakemake --cores 1 s9/data/neutral-network/cases.json
rsync -aR s9/data/gtdb s9/data/neutral-network "$HOST:next-step-prediction/"
```

```bash
# host
cd ~/next-step-prediction
PATH=~/manifold/.venv/bin:$PATH ~/snakemake-venv/bin/snakemake --cores 1 s9_nn_gpu --config gpu=true retrain=false
```

```bash
# laptop: pull the dumps, run the analyses (about a minute), promote, build the figure data
rsync -a "$HOST:next-step-prediction/s9/data/bundle/logp.actino.npz" s9/data/bundle/
rsync -a --include='logp.slice.*.npz' --exclude='*' "$HOST:next-step-prediction/s9/data/neutral-network/" \
    s9/data/neutral-network/
snakemake --cores 1 s9_nn_analyses
cp s9/data/neutral-network/{cases,tree,slice.*}.json s9/source-data/neutral-network/
snakemake --cores 1 s9_nn_fig
```

`python s9/scripts/neutral_network.py self-test` checks the estimators on planted landscapes:
- an additive landscape never turns over;
- the two-ended estimate is exact under pairwise interactions, and the parent-only sum misses exactly those;
- a three-way term breaks the two-ended estimate;
- a constant both-ways bias cancels;
- the least-squares fitness recovers a gradient flow;
- McCandlish's layout separates two peaks joined through a valley.

`python s9/scripts/nn_cases.py self-test` checks the slice enumeration on a toy tree. The slice forward reproduces
the tree dump exactly at each clade ancestor (maximum log-probability difference 0).

The figure is the `neutral-network` component (`manuscript/viz/neutral-network/`). Its row groups for `panels` are
`tree` (A, B) and `clade` (C, D). `case`, `space=sequence` and `walk=true` set its initial state.
