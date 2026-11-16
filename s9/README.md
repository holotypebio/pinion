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
  neutral_network.py      # neutral network: what one fixation does to the landscape (run); self-test
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum sources (corpus + tree + analysis), the narrow MLM sha, broad rehearsal,
                          #   the GTDB r226 taxonomy and the 8FR8 ribosome structure
  model.pin.yaml          # trained weights on S3, keyed by protein: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl
  ablation/               # ablation.yaml + scores.json + curves/; ablation.json is built from scores.json
  neutral-network/        # committed neutral-network seam: fixations.json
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
fitness effect of every single amino-acid change at every node, this analysis asks what one fixation does to the
nearly neutral mutations around S9. It digs into the distribution of fitness effects of the realized substitutions
(panel C of the S9 fitness-effects figure). The design is [the fixations spec](../notes/2026-11-08-s9-neutral-network-fixations-spec.md),
the third of the day; the run, the two designs it replaced, and why, are in [the lab note](../notes/2026-11-08-s9-neutral-network.md).
Its figure is no longer in the manuscript: the [hillside](#hillside-actino) below builds on it, and its closings and
openings per fixation are the hillside's panel D.

At node n carrying residue r at alignment column i, γ_n(i, v) = κ·(log p_n(v | i) − log p_n(r | i)) for every
alternative v, from the per-node dump. A mutation is **allowed** when γ > −1, the drift barrier. Columns are the
128 of 205 occupied in at least 99% of nodes; nodes are eligible when they carry residues at 95% or more of them.

### What it computes

- **Fixations.** Every eligible single-substitution branch: one column changes, r → s, with no gap change (3,129).
  The confident subset (1,667) adds the Rubisco rule: 80% of descendant tips carry s, 80% of sister tips carry r,
  support ≥ 0.8. The fixation's **effect** is γ_p(j, s), its fitness effect in the parent's background, the
  quantity whose distribution is the realized DFE.
- **What it does.** At the unchanged confident sites, the child's γ's against the parent's: a mutation **closes**
  when allowed before and not after, **opens** the reverse, and a site's **shift** is the RMS of its Δγ.
- **Where.** The mutations flipped (closed or opened) and the shift at the k-th nearest unchanged site, by sequence
  distance (residues along the protein) and by 3D distance: the minimum heavy-atom distance within S9 (chain k) of
  the *M. smegmatis* 70S ribosome, RCSB 8FR8 (2.76 Å), mapped to columns through the MC2 155 tip, whose protein
  contains the 126 resolved residues exactly. The null ranks sites by distance to a random other site.
- **By the fixation's effect.** The net opened − closed in a window of width 1 in γ sliding from −3 to +3 in steps of
  0.1 (the figure; the band is paired, so between-family variation in overall turnover cancels), and unit bins out to
  ±3 with open tails (the table below, and the primary-set checks).
- **The continuous view (the figure's Measure toggle).** Each fixation's mean change in γ over every mutation at its
  unchanged sites (all 19 alternatives at each): its distribution across fixations (A) and its mean in the sliding
  window (C); B shows the shift in place of the flips. The net is also split by distance from the fixed site (within
  3 residues, 4–10, beyond 10).
- **Uncertainty.** 95% intervals from resampling GTDB families (the majority family of a fixation's descendants).
- **Colors.** Opened and closed have their own palette roles, `OPENED` (teal) and `CLOSED` (mauve), two hues on the
  palette path that carry no other meaning; lines and dots use the teal's stroke companion.
- **Primary set.** All eligible fixations are primary unless a confident-set finding falls outside their intervals;
  all 17 checks pass, so the figure shows all 3,129. Both sets are in `fixations.json`.

### Results

- **A fixation closes and opens about one mutation each, with the same distribution.** Per fixation, 0.92 [0.71, 1.13]
  close and 0.95 [0.79, 1.14] open of about 50 allowed; 27% change none. The share of fixations closing 0,
  1, 2 and 3 mutations is 51%, 26%, 12% and 6.5%; opening, 50%, 26%, 12% and 6.4%.
  Closings and openings on a branch are nearly independent (ρ = 0.07). Both counts follow a geometric
  distribution at their pooled mean (0.93): χ² 11.2 on 5 df over 6,258 counts, against
  2,579 for a Poisson, which has too few zeros and too thin a tail (variance/mean 1.92). A negative binomial
  with its shape free lands on 1.07, barely off the geometric's 1: in a Poisson reading, how strongly a
  fixation reshapes its surroundings varies roughly exponentially across fixations.
- **A fixation's effects land near it; 3D distance is the better ruler only for the largest shifts.**
  - **Flips** (the figure's default). The 1,806 fixations at sites resolved in 8FR8 flip 2.2 mutations each at
    resolved sites. The 10 nearest unchanged sites take 40% [38%, 42%] of them when ranked by 3D distance and
    39% [36%, 43%] by sequence; 7% at random. Paired by fixation, 3D beats sequence by 0.9 points [−1.0, +3.5].
  - **Shift** (the Mean γ toggle). The 10 nearest carry 57% [51%, 62%] of the summed squared shift by 3D and
    50% [45%, 54%] by sequence; 7% at random. Paired, 3D beats sequence by 6.8 points [4.1, 10.6].
  - **Contacts.** Structural contacts under 5 Å that are more than 3 residues apart in sequence take 13.6% of the
    flips (null 3.2%) and 17.5% of the squared shift (null 3.8%). Sequence neighbours within 3 residues take 27% of
    the flips (null 5%) and 40% of the squared shift (null 4%).
  - **Why the rulers disagree.** It is the weighting, not where things happen: squaring lets the few largest shifts
    dominate, and those sit at 3D contacts. Flips grow roughly in proportion to the shift, and they tie as the
    plain RMS shift does (a one-off check in the lab note).
- **Deleterious fixations open new possibilities; beneficial ones open fewer.** The figure slides a window of width
  1 along the fixation's own effect, centers from −3 to +3 (199–500 fixations per window), and shows the net
  opened − closed with a paired family-bootstrap band: +0.49 [+0.20, +0.88] at −3, +0.11 at 0 and
  −0.24 [−0.52, +0.02] at +3, first below zero at +0.4. Openings run from 1.35 to 0.76 while
  closings stay between 0.80 and 1.04. It holds with the two-ended estimate of the fixation's effect
  (+0.60 and −0.41 in the tails) and on confident fixations (+0.45 and −0.45).
- **The whole distribution of fitness effects shifts with the fixation (the Mean γ toggle).** Averaged over every
  mutation at a fixation's unchanged sites (~2,421), the mean change in γ is +0.005 [+0.002, +0.009] per fixation
  (sd 0.079; 52% of fixations raise it). In the sliding window it runs from +0.036 [+0.024, +0.048] at −3
  through +0.009 at 0 to −0.022 [−0.031, −0.014] at +3, crossing zero at +0.6; Spearman with the
  fixation's effect −0.46, and −0.44 using only sites more than 10 residues away. After a deleterious fixation
  the bulk of strongly deleterious mutations becomes less deleterious, protein-wide; after a beneficial one, more.
- **Most of the net is that protein-wide shift, not local compensation.** In unit bins of the fixation's effect, with
  open tails beyond ±3 (250–599 fixations per bin), splitting the net by distance from the fixed site (within 3
  residues / 4–10 / beyond 10):

  | Fixation's effect (γ) | Fixations | Closed | Opened | Net | Net near / mid / far | Mean change in γ |
  |:--|--:|--:|--:|--:|:--|--:|
  | < −3 | 356 | 0.83 | 1.30 | +0.47 [+0.25, +0.69] | +0.09 / +0.06 / +0.32 | +0.082 [+0.064, +0.100] |
  | −3 to −2 | 250 | 0.98 | 1.32 | +0.34 [+0.04, +0.60] | +0.24 / −0.03 / +0.14 | +0.035 [+0.024, +0.041] |
  | −2 to −1 | 324 | 0.86 | 1.07 | +0.21 [+0.03, +0.42] | +0.06 / +0.06 / +0.09 | +0.018 [+0.011, +0.025] |
  | −1 to 0 | 431 | 0.88 | 1.05 | +0.17 [+0.00, +0.33] | +0.04 / +0.07 / +0.07 | +0.012 [+0.007, +0.016] |
  | 0 to 1 | 500 | 0.95 | 0.86 | −0.08 [−0.29, +0.06] | +0.04 / −0.07 / −0.05 | +0.001 [−0.006, +0.007] |
  | 1 to 2 | 366 | 0.99 | 0.98 | −0.01 [−0.28, +0.20] | −0.02 / +0.05 / −0.04 | −0.010 [−0.018, −0.003] |
  | 2 to 3 | 303 | 0.87 | 0.76 | −0.12 [−0.28, +0.11] | −0.03 / +0.06 / −0.15 | −0.015 [−0.022, −0.008] |
  | > 3 | 599 | 0.96 | 0.59 | −0.37 [−0.56, −0.17] | −0.01 / −0.03 / −0.34 | −0.040 [−0.047, −0.035] |

  Below −3, +0.32 of the +0.47 net comes from sites beyond 10 residues; above +3, −0.34 of −0.37. The
  shift pushes mutations near the barrier across it. Two readings fit and this analysis can't separate them: global
  epistasis (Fisher's geometric model predicts that a genotype pushed away from its optimum sees its whole
  distribution of fitness effects shift toward beneficial), or the model scoring a less typical sequence with
  flatter distributions everywhere (the sharpness seen with held-out tips and densely sampled clades). A smaller
  local component remains near the fixation (+0.09 within 3 residues below −3; mean change in γ +0.237 near against
  +0.070 far).
- **γ behaves like a landscape** (unlike Rubisco): on these fixations, forward and reverse γ are both positive on
  21% (Rubisco 81%), forward against minus reverse Spearman 0.61.
- **From the trajectory design it replaced:** along tip-to-ancestor trajectories of 40 substitutions, 71% of the
  start's allowed mutations were still allowed; the allowed set's drift came from long branches, which is why the
  analysis now uses single-substitution branches only.

### Reproduce

The one GPU input is the per-node dump of the actino tree, made by the model stage (`model_dump_logp`, in
`s9_gpu`; an A100 40 GB took 3 minutes). With it in `s9/data/bundle/logp.actino.npz`, on the laptop:

```bash
snakemake --cores 1 s9/data/neutral-network/fixations.json   # fetches the GTDB taxonomy and 8FR8; seconds
cp s9/data/neutral-network/fixations.json s9/source-data/neutral-network/
snakemake --cores 1 s9_nn_fig
```

`python s9/scripts/neutral_network.py self-test` checks the estimators: an additive landscape shifts nothing; a
planted coupling shifts only its partner site and closes and opens exactly the planted mutations; ranking breaks
ties by column and drops unresolved sites; a planted contact far along the chain but nearest in 3D takes all of B's
3D share and none of its sequence share; the structure mapping round-trips and fails on an absent sequence.

The figure is the `neutral-network` component (`manuscript/viz/neutral-network/`), one row of three panels (row
group `fixations`). Its Measure toggle switches all three panels between the open / closed counts (the default, and
the static export) and the change in γ; `measure=gamma` opens on the latter.

## Hillside (actino)

The main-text S9 figure. It reads nearly neutral evolution as a walk along a contour of the fitness landscape, a
hillside rather than a ridge: plenty of uphill is available, but drift holds the altitude down. The design is
[the hillside spec](../notes/2026-11-08-s9-hillside-spec.md); the explorations that led to it (Fisher's geometric model,
the summit, the epistasis budget, the band, the coupling map) are in [its lab note](../notes/2026-11-08-s9-hillside.md).
It uses the same inputs as the neutral network above, on the laptop.

### What it computes

- **Peak and altitude.** At node n a confident site's deficit is g_n(i) = max_v γ_n(i, v) ≥ 0, zero when the site
  carries its best residue. The **peak** is the best residue at every confident site. This is the additive
  approximation, which S9 supports: the landscape is 99.6% additive within clade slices, its specific couplings
  cancel in sign, and it shows no diminishing returns. A node's **altitude** is the sum of its deficits, in γ below
  the peak, and a site is **off peak** when its deficit is positive.
- **Drift–selection expectation** (Sella and Hirsh). Kimura's fixation probability gives φ(γ)/φ(−γ) = e^γ, so at
  stationarity a site carries residue v with probability ∝ π(v)·e^γ(v). Here π is the neutral residue frequency of a
  codon model at the GC content of the tips' S9 sequences (0.681).
- **Six panels.**
  - A: the altitude of every observed tip in tree order.
  - B: the share of tips off peak at each site along the sequence.
  - C: each tip's altitude as the number of sites off peak times their mean gap, for all tips and for GTDB families,
    with curves of equal altitude.
  - D: how many of the ~50 allowed mutations a fixation closes and opens at the sites it leaves unchanged.
  - E: closings and openings at other sites by 3D distance.
  - F: a coupling map from fixations against the 8FR8 contacts.
- **Coupling.** For a site with at least 3 fixations, it is the mean shift (RMS change in γ over the alternatives)
  that they cause at each other site. It is symmetrized and average-product corrected, as in contact prediction.
- **Fixations.** All eligible fixations, as in the neutral network; the confident set is reported for robustness.
  Intervals are 95% GTDB-family bootstraps.

### Results

- **S9 sits on a contour about 25 γ below its peak.** The median tip's altitude is 25.1 γ (IQR 18.4–32.8).
  Drift–selection balance on each tip's own landscape predicts 25.2 ± 8.3. With a uniform residue prior it predicts
  23.8, and with codon degeneracy alone 22.8.
- **That altitude is 13 of 128 sites off peak, by about 2 γ each.**
  - The median tip has 115 sites at peak and 13 off (IQR 11–17; 13.0 expected), each off by 1.86 γ on average
    (median 1.48).
  - By deficit, about 5.1 off-peak sites are off by under 1 γ (2.5 γ in all), 3.9 by 1–2 γ (5.7 γ), 3.6 by 2–4 γ
    (10.1 γ) and 1.5 by more than 4 γ (8.0 γ).
  - The off-peak sites hold 46 of the median 52 allowed mutations. All 30 uphill mutations are there, with 16.0
    sideways ones (−1 < γ ≤ 0); the 115 sites at peak offer 7.9 between them.
- **Altitude is count times gap, and both vary** (panel C).
  - Across tips, the number of sites off peak and their mean gap are uncorrelated (Spearman −0.03).
  - Among the 24 GTDB families with 30 or more tips, the count runs from 9.9 to 25.7 sites and the mean gap from 0.92
    to 2.41 γ, with similar spread (coefficient of variation 0.23 and 0.24).
  - Coriobacteriaceae sits low by gap: 13.7 sites at 0.92 γ, 12.6 γ in all. Propionibacteriaceae sits far out by
    count: 25.7 sites at 2.13 γ, 54.7 γ.
  - The drift–selection expectation (13.0 sites at 1.94 γ) falls on the median tip (13 sites at 1.93 γ).
- **Drift holds a site off peak when being off costs little** (in the seam, not drawn). By the gap between a site's best and second-best
  residue, the share of tips off peak and the expectation are:

  | Gap (γ, median) | Off peak, observed | Expected |
  |--:|--:|--:|
  | 0.12 | 64% [61%, 66%] | 61% |
  | 0.75 | 48% [46%, 50%] | 46% |
  | 1.24 | 38% [35%, 40%] | 35% |
  | 2.51 | 15% [14%, 16%] | 14% |
  | 3.52 | 4.4% [3.6%, 5.6%] | 5.5% |
  | 5.09 | 1.8% [1.2%, 2.5%] | 1.5% |

- **Each fixation turns over about one of the ~50 allowed mutations** (panel D, all 3,129 fixations, at the sites
  they leave unchanged). 0.92 [0.70, 1.14] close and 0.95 [0.78, 1.14] open, out of 49.9 allowed (median 47), and 27%
  change none. Both counts follow a geometric distribution at their pooled mean of 0.93, as in the neutral network
  above.
- **The walk is a turnover of which sites are off peak** (in the seam, not drawn). This covers the 1,866 fixations at
  confident columns; 1,263 fall at other columns and have no defined site state.
  - 65% [61%, 68%] happen at the sites that were off peak in the parent, which are 10.8% of sites: 15 times the
    per-site rate of sites at their peak.
  - From a site at its peak, every step goes down (mean −2.65; 10% go up by the two-ended effect).
  - From an off-peak site, 78% [73%, 82%] go up (61% two-ended), 55% [49%, 61%] straight to the best residue (mean
    +1.40).
- **Each fixation also opens and closes about one mutation elsewhere, mostly at 3D contacts.** This covers the 1,806
  fixations at sites resolved in 8FR8, at unchanged sites.

  | 3D distance from the fixed site | Sites per fixation | Closed per site | Opened per site | Random site |
  |:--|--:|--:|--:|--:|
  | Contact (< 5 Å) | 9.0 | 0.042 [0.031, 0.053] | 0.053 [0.043, 0.063] | 0.008 / 0.006 |
  | 5–10 Å | 18.2 | 0.012 [0.009, 0.016] | 0.013 [0.010, 0.015] | 0.009 / 0.009 |
  | 10 Å or more | 96.8 | 0.0047 [0.0039, 0.0058] | 0.0046 [0.0038, 0.0056] | 0.009 / 0.010 |

  On these fixations, 1.08 [0.86, 1.34] close and 1.17 [0.94, 1.40] open in all. A contact flips 6.6 times as often
  as a site placed at random; sites 10 Å or more away flip half as often.
- **The coupling map recovers the fold.**
  - 70 sites carry 3 or more fixations, which covers 6,475 of the 8,128 site pairs.
  - Among pairs 6 or more residues apart (2.8% of them in contact), 80% of the top 10 and top 25 couplings are
    contacts, 68% of the top 50 and 52% of the top 100. On confident fixations, 88% of the top 25.
  - The mean coupling is 0.36 at contacts, 0.15 at 5–10 Å and 0.07 beyond.
  - Of the five top-25 pairs that aren't contacts, two sit just over 5 Å, one is in the C-terminal tail, and two link
    residue 61 with the tail (134 and 140, 26 and 20 Å apart). The tail reaches toward the P-site tRNA in the
    ribosome, so these may run through partners that intra-S9 distances miss.
- **Caveats.**
  - **Altitude is model-relative.** Tips sit lower the more isolated they are: 24.4 γ with under one substitution on
    their own branch and 35.0 with eight or more. Ancestors sit lower the further they are above their tips (24.4
    to 34.7), so traces along lineages climb artificially toward the present. The contour therefore uses observed
    tips only.
  - **Clades differ.** Among 57 genera with 30 or more tips, the median altitude runs from 9.4 (Specibacter) and
    11.4 (Arthrobacter) to 52.9 (Cutibacterium) and 55.7 (Arachnia). The order doesn't follow effective population
    size: Mycobacterium, with its small-population pathogens, sits high. The likely reason is that the peak reflects
    the phylum, since the model sees S9 alone.
  - **Calibration.** The drift–selection fit is partly the model's own calibration, since e^γ ∝ p^κ. The peak and
    the expectation are additive, so specific couplings are ignored there.

### Reproduce

```bash
snakemake --cores 1 s9/data/neutral-network/hillside.json   # seconds, from the per-node dump, taxonomy and 8FR8
cp s9/data/neutral-network/hillside.json s9/source-data/neutral-network/
snakemake --cores 1 s9_hill_fig
```

`python s9/scripts/hillside.py self-test` checks the estimators:
- a toy node's deficits and off-peak count;
- the two-residue stationary expectation against its closed form, and a prior that favors the costly residue;
- the codon priors;
- average-product correction ranking a planted coupling first;
- the distance classes and the typical-tip rule.

The figure is the `hillside` component (`manuscript/viz/hillside/`), two rows of three panels in the row groups
`contour` (A–C) and `walk` (D–F).
