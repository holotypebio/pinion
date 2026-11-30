# S9: ribosomal protein S9 substitution analysis

Co-train an ESMC substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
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
  hillside.py             # the hillside: altitude below the peak, fixations, coupling (run); README plot; self-test
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum sources (corpus + tree + analysis), the narrow MLM sha, broad rehearsal,
                          #   the GTDB r226 taxonomy and the 8FR8 ribosome structure
  model.pin.yaml          # trained weights on S3, keyed by protein: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  sweep/                  # committed recipe-sweep seam: sweep.yaml + curves/<arm>.jsonl
  ablation/               # ablation.yaml + scores.json + curves/; ablation.json is built from scores.json
  hillside/               # committed hillside seam: hillside.json
figures/                  # README plots built from the seams: hillside-drift-selection.png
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

Run commands from the repo root: the laptop checkout, or `~/pinion` on the host. Blocks say which
machine runs them. Snakemake targets go **before** `--config`, since everything after it is parsed as config.

The primary and sweep use `~/manifold`, and the ablation a second export, `~/manifold-ablation`. Both are manifold
`v1.0.0`, its public release. The committed results were trained before that release, at `65c6db7` (primary and
sweep) and `40cf93a` (ablation), commits whose history is not public.

In each laptop shell used below, set:

```bash
export AWS_PROFILE=holotype                # holotype AWS access only; skip without it
P=s9
HOST="ubuntu@<ip>"                         # replace <ip> with the GPU host address
```

Without that AWS profile, skip the `export`: an unknown profile makes every `aws` command fail, even unsigned ones.
Instead, put `aws_no_sign_request=true` in each laptop command's `--config`, alongside any other settings:
`--config retrain=false aws_no_sign_request=true`. A second `--config` silently replaces the first.

Everything S9's laptop steps fetch is public, in `holotypebio-pinion`:
- the final trees, labeled trees and corpora of the five phyla;
- the trained weights and card curve;
- the actino per-node dump;
- the sweep's broad MLM corpus.

So `s9_prep`, `s9_inputs` (with or without `retrain=false`), `s9` and the hillside all work this way. The weights
are at `https://holotypebio-pinion.s3.us-east-2.amazonaws.com/s9/weights/model.safetensors`.

This was checked on 2026-11-22 from a fresh checkout with no AWS credentials at all, using `aws_no_sign_request=true`:
- `s9_prep`, `s9_inputs --config retrain=false`, `s9`, the hillside, the sweep's rehearsal fetch and
  `s9_auspice_fitness` all ran;
- every download matched its pin;
- the hillside reproduced its committed seam exactly;
- the figure data reproduced the committed files.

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
  writes the per-node dump `s9/data/bundle/logp.actino.npz`, which the [hillside](#hillside-actino)
  reads.
  - It is pinned in `model.pin.yaml` (`logp_actino`) and public. Step 5's `s9_publish_weights` republishes it,
    and refuses a dump that wasn't made from the pinned weights (`ckpt_sha16`).
  - A laptop without the rsync fetches the pinned dump instead.
- **Memory:** the recipe peaks at ~31 GB at batch 16 on one 80 GB GPU. The broad atlas rehearsal (the first
  shard of ESMC Atlas, 500,000 proteins) is needed only for the sweep (step 6).

### 6. Recipe sweep (host, then laptop; optional)

This rebuilds all six 20,000-step curves using the primary's `~/manifold` environment. It needs the
broad atlas stream as well as the staged narrow stream. The committed sweep ran on an 8×A100-80GB host; the
default below runs arms sequentially on one 80 GB GPU. `GPUS=N` uses N lanes, one arm per GPU.

```bash
# laptop
snakemake --cores 1 s9/data/atlas-500k.faa.zst
rsync -aR s9/data/atlas-500k.faa.zst "$HOST:pinion/"
```

```bash
# host
cd ~/pinion && mkdir -p logs/s9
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

The pull helper defaults to remote `~/pinion` (`REMOTE` overrides it). It requires a complete,
valid curve for every arm before replacing the staged set under `s9/data/sweep/curves/`. Missing or partial
remote runs fail without modifying the committed curves. The `cp` is the promotion step; `&&` prevents a
failed pull from promoting an older staged set.

### 7. Model ablation (host, then laptop; optional)

The twelve-arm ablation uses a separate manifold export at `source-data/ablation/ablation.yaml`'s `manifold_ref`
(`v1.0.0`), which implements its additional model switches. It reuses the step-2 inputs and primary weights.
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
    "$HOST:pinion/"
```

```bash
# host
cd ~/manifold-ablation && ~/.local/bin/uv sync --extra esmc --python 3.11 && ~/.local/bin/uv pip install httpx
cd ~/pinion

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
rsync -a "$HOST:pinion/s9/data/ablation/" s9/data/ablation/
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
    rsync -a "$HOST:pinion/s9/data/ablation/$arm/" "s9/data/ablation/$arm/"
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
`s9/source-data/ablation/ablation.json`, `manuscript/viz/hillside/data/actino.json` and the hillside's README plot
from the committed seams. `s9_auspice_fitness` builds
`s9/data/auspice/actino.fitness.auspice.json` for [auspice.us](https://auspice.us); this large tree stays gitignored.
Review and commit the promoted seams with the rebuilt figure data, plus `model.pin.yaml` and the updated
`ablation.yaml` after a retrain. Primary-only runs retain the previously committed sweep and ablation seams.

## Auspice fitness annotation

With the trained model in hand, every observed substitution can be scored by its predicted scaled selective
coefficient **γ = κ·ℓ**, and those scores carried back onto the phylogeny for inspection in
[auspice.us](https://auspice.us). The [model stage](../model/README.md) annotates the actino Auspice tree with two per-node attributes:
**`branch_fitness`** (Σ γ over the node's incoming-branch substitutions — the parent→node fitness delta) and
**`cumulative_fitness`** (the running root→node sum).

The trees arrive pruned and capped at 4 leaf children per node from the s9 repo, so the `auspice.json` and
the training `substitutions.jsonl.zst` share one tree. But the training corpus still drops branches with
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
DFE-capable manifold ref as the primary (`v1.0.0`). The committed sweep's provenance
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
> its 1.0 init and μ is untrained — the panel shows raw ESMC ℓ scored at κ=1, a real endpoint but not a fit model.

> **Pin note.** `corpus.pin.yaml` pins all five phyla, and `model.pin.yaml`'s `s9` entry names the
> primary **one-epoch narrow** weights (`b0325c4…`) that produced the committed bundle and the Figure 9 panel,
> public at `s3://holotypebio-pinion/s9/weights/`. `configs/s9.yaml` encodes this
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
| `zeroshot` | no fine-tuning at all: raw ESMC, κ=1, every mutation equally likely | no |
| `frozen` | the ESMC trunk is frozen; only the readout learns | yes |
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

Reproduce step 7 runs the arms with manifold `v1.0.0`, which has the three flags the arms set. The committed arms
were trained at `40cf93a`, before the release. `scripts/run_ablation.sh` is shared with the Rubisco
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

## Hillside (actino)

The main-text S9 figure (`#fig:s9-hillside`). It reads nearly neutral evolution as a walk along a contour of the
fitness landscape. Each tip sits about 25 γ below the best residue at every site: plenty of uphill is available, but
drift holds the altitude down. The design is [the hillside spec](../notes/2026-11-08-s9-hillside-spec.md). How it
came about is in [its lab note](../notes/2026-11-08-s9-hillside.md): three earlier designs of a neutral-network
analysis, and the explorations behind this one. Everything runs on the laptop from the per-node dump.

### What it computes

- **γ and allowed.** At node n carrying residue r at alignment column i, γ_n(i, v) = κ·(log p_n(v | i) − log p_n(r | i))
  for every alternative v, from the per-node dump (κ = 0.830). A mutation is **allowed** when γ > −1, the drift
  barrier.
- **Sites and nodes.**
  - The sites are the 128 of 205 alignment columns occupied in at least 99% of scored nodes.
  - In the 150-residue *M. smegmatis* protein they are residues 22–150, except 113, whose column is occupied in 95% of
    nodes.
  - Nodes are eligible when they carry residues at 95% or more of them: 22,696 nodes, 13,065 of them tips.
- **Peak and altitude.**
  - A site's deficit is g_n(i) = max_v γ_n(i, v) ≥ 0, zero when the site carries its best residue, and the site is
    **off peak** when it is positive.
  - The **peak** is the best residue at every site. This is the additive approximation, which S9 supports (from
    the explorations in the lab note): the landscape is 99.6% additive within clade slices, its specific couplings
    cancel in sign, and it shows no diminishing returns.
  - A node's **altitude** is the sum of its deficits, in γ below the peak.
- **Drift–selection expectation** (Sella and Hirsh).
  - Kimura's fixation probability gives φ(γ)/φ(−γ) = e^γ, so at stationarity a site carries residue v with
    probability ∝ π(v)·e^γ(v).
  - π is the neutral residue frequency of a codon model at the GC content of the tips' S9 sequences (0.681).
  - Summed over sites, this gives each node an expected altitude, its variance and an expected number of sites off
    peak.
- **Fixations.**
  - Every eligible single-substitution branch is a fixation: one column changes, r → s, with no gap change (3,129).
  - Its **effect** is γ_p(j, s), its fitness effect in the parent's background.
  - The confident subset (1,667) adds the Rubisco rule: 80% of descendant tips carry s, 80% of sister tips carry r,
    and support is at least 0.8.
  - All eligible fixations are primary, and the confident set is reported for robustness.
- **Closed, opened and shift.** At the sites a fixation leaves unchanged, a mutation **closes** when it was allowed
  in the parent and is not in the child, and **opens** the reverse. A site's **shift** is the RMS of its change in γ
  over the 19 alternatives.
- **3D distance.**
  - It is the minimum heavy-atom distance within S9 (chain k) of the *M. smegmatis* 70S ribosome, RCSB 8FR8
    (2.76 Å).
  - It is mapped to columns through the MC2 155 tip, whose protein contains the 126 resolved residues exactly (125 at
    the sites).
- **Coupling.**
  - For each site with at least 3 fixations, the mean shift they cause at each other site, over pairs with at least
    3 fixations behind them.
  - It is symmetrized and average-product corrected (APC), as in contact prediction. The correction removes sites
    that respond to everything and fixations that shake everything.
- **Uncertainty.** 95% intervals come from resampling GTDB r226 families: a tip's own family, or a fixation's
  majority family of descendants.

### The figure, beyond the caption

Panel by panel, what the caption leaves out.

- **A, the contour.**
  - The running quantiles (10, 25, 50, 75 and 90%) are taken over a window of 301 tips at every 25th tip, in tree
    order.
  - The median tip sits 25.1 γ below its peak (IQR 18.4–32.8).
  - Drift–selection balance on each tip's own landscape predicts 25.2 ± 8.3. The neutral prior hardly matters: a
    uniform prior gives 23.8, and codon degeneracy alone gives 22.8.
  - Only observed tips are drawn, because altitude drifts with distance from the data (see the caveats below).
- **B, the off-peak sites.**
  - The median tip has 115 sites at peak and 13 off (IQR 11–17; 13.0 expected). Each off-peak site is off by
    1.86 γ on average (median 1.48).
  - By deficit:
    - about 5.1 off-peak sites are off by under 1 γ (2.5 γ in all);
    - 3.9 by 1–2 γ (5.7 γ);
    - 3.6 by 2–4 γ (10.1 γ);
    - 1.5 by more than 4 γ (8.0 γ).
  - The off-peak sites hold 46 of the median 52 allowed mutations. These are all 30 uphill mutations plus 16.0
    sideways ones (−1 < γ ≤ 0). The 115 sites at peak offer 7.9 between them.
- **C, count times gap.**
  - Across tips, the number of sites off peak and their mean gap are uncorrelated (Spearman −0.03).
  - Among the 24 GTDB families with 30 or more tips:
    - the count runs from 9.9 to 25.7 sites and the mean gap from 0.92 to 2.41 γ;
    - the two vary about equally (coefficients of variation 0.23 and 0.24).
  - The labeled families are the two largest, Mycobacteriaceae (2,053 tips, 19.8 γ) and Streptomycetaceae (1,584,
    25.6 γ), and the two extremes:
    - Coriobacteriaceae sits nearest the peak, by gap: 13.7 sites at 0.92 γ, 12.6 γ in all;
    - Propionibacteriaceae sits farthest, by count: 25.7 sites at 2.13 γ, 54.7 γ.
  - The drift–selection expectation (13.0 sites at 1.94 γ) falls on the median tip (13 sites at 1.93 γ).
- **D, turnover.**
  - Per fixation, 0.92 [0.70, 1.13] mutations close and 0.95 [0.78, 1.14] open, out of 49.9 allowed (median 47).
    27% of fixations change none.
  - The share of fixations closing 0, 1, 2 and 3 mutations is 51%, 26%, 12% and 6.5%. For opening it is 50%, 26%,
    12% and 6.4%.
  - Both counts follow a geometric distribution at their pooled mean (0.93): χ² 11.2 on 5 df over 6,258 counts.
  - A Poisson at the same mean gives χ² 2,579. It has too few zeros and too thin a tail (variance/mean 1.92).
- **E, where it lands.** These are the 1,806 fixations at sites resolved in 8FR8, counted at their unchanged sites.

  | 3D distance from the fixed site | Sites per fixation | Closed per site | Opened per site | Random site |
  |:--|--:|--:|--:|--:|
  | Contact (< 5 Å) | 9.0 | 0.042 [0.031, 0.053] | 0.053 [0.043, 0.063] | 0.008 / 0.006 |
  | 5–10 Å | 18.2 | 0.012 [0.009, 0.016] | 0.013 [0.010, 0.015] | 0.009 / 0.009 |
  | 10 Å or more | 96.8 | 0.0047 [0.0039, 0.0058] | 0.0046 [0.0038, 0.0056] | 0.009 / 0.010 |

  - On these fixations, 1.08 [0.86, 1.34] mutations close and 1.17 [0.94, 1.40] open in all.
  - A contact flips (closes or opens a mutation) 6.6 times as often as a site placed by a random other site. Sites 10 Å or more away flip half as
    often.
- **F, the coupling map.**
  - 70 sites carry 3 or more fixations, which covers 6,475 of the 8,128 site pairs.
  - The precision is measured over the 5,650 pairs 6 or more residues apart, 2.8% of which are contacts:
    - 80% of the top 10 and top 25 couplings are contacts, 68% of the top 50 and 52% of the top 100;
    - on confident fixations, 90%, 88%, 66% and 51%.
  - Before the correction, the mean shift between two sites is 0.36 at contacts, 0.15 at 5–10 Å and 0.07 beyond.
  - Of the five top-25 pairs that aren't contacts:
    - two sit just over the cutoff (46–82 at 5.3 Å, 74–117 at 5.5 Å);
    - one lies within the C-terminal tail (136–142);
    - two link residue 61 with the tail (134 and 140, 26 and 20 Å apart). The tail reaches toward the P-site tRNA
      in the ribosome, so these may run through partners that distances within S9 miss.

### In the seam, not drawn

- **Drift holds a site off peak when being off costs little** (`balance`). This compares, by the gap between a
  site's best and second-best residue, the share of tips off peak against the drift–selection expectation:

  | Gap (γ, median) | Off peak, observed | Expected |
  |--:|--:|--:|
  | 0.12 | 64% [61%, 66%] | 61% |
  | 0.37 | 58% [56%, 60%] | 56% |
  | 0.75 | 48% [46%, 50%] | 46% |
  | 1.24 | 38% [35%, 40%] | 35% |
  | 1.75 | 29% [27%, 30%] | 26% |
  | 2.51 | 15% [14%, 16%] | 14% |
  | 3.52 | 4.4% [3.6%, 5.6%] | 5.5% |
  | 5.09 | 1.8% [1.2%, 2.5%] | 1.5% |
  | 6.95 | 0.7% [0.2%, 1.3%] | 0.3% |
  | 9.42 | 0% | 0.05% |

- **The walk is a turnover of which sites are off peak** (`steps`). This covers the 1,866 fixations at the sites;
  the 1,263 at other columns have no defined site state.
  - 65% [61%, 68%] happen at the sites that were off peak in the parent. Those are 10.8% of sites, so the per-site
    rate is 15 times that of sites at their peak.
  - From a site at its peak, every step goes down (mean −2.65). By the two-ended effect, 10% go up.
  - From an off-peak site:
    - 78% [73%, 82%] go up (61% two-ended);
    - 55% [49%, 61%] go straight to the best residue;
    - the mean effect is +1.40.
- **Robustness** (`robustness`). On confident fixations:
  - 62% [57%, 65%] are at off-peak sites, and 77% of those go up;
  - contacts close 0.039 and open 0.053 mutations per site;
  - 88% of the top 25 couplings are contacts.
- **Caveats** (`caveats`).
  - **Altitude is model-relative.**
    - Tips sit lower the more isolated they are: 24.4 γ with under one substitution at the sites on their own
      branch, and 35.0 with eight or more.
    - Ancestors sit lower the further they are above their tips (24.4 to 34.7), so traces along lineages climb
      artificially toward the present.
    - The contour therefore uses observed tips only.
  - **Clades differ.**
    - Among 57 genera with 30 or more tips, the median altitude runs from 9.4 (Specibacter) and 11.0–11.8 (three
      GTDB Arthrobacter genera) to 52.9 (Cutibacterium) and 55.7 (Arachnia).
    - The order doesn't follow effective population size: Mycobacteriaceae, with its small-population pathogens,
      sits nearer the peak (19.8 γ) than most families.
    - The likely reason is that the peak reflects the phylum, since the model sees S9 alone.
  - **Calibration.** The drift–selection fit is partly the model's own calibration, since e^γ ∝ p^κ.
  - **Additivity.** The peak and the expectation are additive, so specific couplings are ignored there.

### Why tips sit about 25 γ below their peak

Sella and Hirsh weight each genotype by its fitness: under drift–selection balance a genotype at altitude D has
probability ∝ e^−D (times the neutral prior), with γ already scaled by the population size. The peak is therefore the
single most probable genotype. Yet no tip sits there, because the peak is one genotype, and the number of genotypes at
an altitude grows fast with D. The probability of an altitude is that count times each genotype's weight:
P(D) ∝ Ω(D)·e^−D, entropy against fitness.

The `drift_selection` section of the seam works this through. It takes the tip whose own expected altitude is the
median (25.2 γ; `actinomycetota_GCF_000341815.1`) and computes its exact distribution of altitude by convolving the
128 per-site distributions on a 0.02 γ grid. The plot below shows it:

![Three panels against γ below the peak. Top: on a log scale, the number of genotypes at each altitude rises and each one's fitness weight falls. Middle: their slopes, the genotype count's falling from about 3 through 1 at 23.5 γ while the weight's stays at 1. Bottom: on a linear scale, the resulting distribution of altitude for this tip, the same for every tip's own landscape, and the observed tips.](figures/hillside-drift-selection.png)

- **The two lines (top).**
  - At the mode there are 10^15 times as many genotypes as in the peak's 1 γ bin, each 10^−10 times as probable.
  - So an altitude near the mode is 10^5 times as likely as one within 1 γ of the peak.
  - The product isn't drawn on this axis: across tens of orders of magnitude, a peak a few-fold wide looks flat.
    The bottom panel shows it on a linear scale.
- **The balance is a question of slopes (middle).**
  - Going one γ further down multiplies the genotypes by e^slope, while each genotype's weight falls by e^−1.
  - The slope of ln Ω is 3.2 next to the peak and 1.37 at 10 γ. It crosses 1 at 23.5 γ, the mode, and is 0.81 by
    40 γ.
  - Where it is above 1, probability piles up with distance (drift wins); below 1 it thins out (selection wins).
  - How fast the slope falls through 1 sets the spread: the curvature is −0.016 per γ², which gives an SD of
    1/√0.016 = 7.8 γ (exactly 7.9).
- **The result (bottom).**
  - For this tip, sitting exactly at the peak has probability 3 × 10^−9 (median over tips 2 × 10^−9). Its
    stationary distribution has an entropy of 37 nats, about 10^16 typical genotypes.
  - Over all 13,065 tips, 0.45 would be expected at their own peak. None is, and the fewest sites off peak in any
    tip is 5.
- **The same idea elsewhere.**
  - It is the drift load of Fisher's geometric model: at drift–selection balance in n dimensions the load follows a
    Gamma(n/2) distribution, whose mode leaves the optimum once n ≥ 3.
  - In raw fitness units the weight falls at a rate set by the population size, so larger populations sit nearer
    their peak.
  - It also explains why a family's consensus sequence, near the best residue at every site, is often more stable
    than any natural member (Steipe et al. 1994; Lehmann et al. 2000; Sternke et al. 2019): natural sequences sit at
    the balance point below the peak (Taverna and Goldstein 2002; Berg, Willmann and Lässig 2004 for the same
    fitness–entropy balance in binding sites).
  - Ancestral reconstruction's bias toward stable proteins (Williams et al. 2006) is a cousin of the same effect.
- **Limits: the agreement is between distributions, not tips.**
  - Tip by tip, a tip's own expectation predicts its altitude only weakly: Spearman 0.25, against 0.75 if each tip
    were one draw from its own stationary distribution (sites off peak: 0.77 against 0.88).
  - The observed tips also lack the low tail. 0.03% sit within 6 γ of their peak against 3.1% expected (5 draws per
    tip), and 4.0% within 10 γ against 9.2%. Above 50 γ, it is 3.0% against 4.9%.
  - Both fit the caveats above: the peak is phylum-wide and model-relative, and clades sit at their own distances
    from it.
  - The balance explains where tips sit as a population, not which tip sits where.

### Reproduce

The one GPU input is the per-node dump of the actino tree, made by the model stage (`model_dump_logp`, in `s9_gpu`;
an A100 40 GB took 3 minutes). With it in `s9/data/bundle/logp.actino.npz`, on the laptop:

```bash
snakemake --cores 1 s9/data/hillside/hillside.json   # ~15 s; fetches the GTDB taxonomy and 8FR8 first
cp s9/data/hillside/hillside.json s9/source-data/hillside/
snakemake --cores 1 s9_hillside_fig s9_hillside_plot
```

`python s9/scripts/hillside.py self-test` checks the estimators:
- a toy node's deficits and off-peak count;
- the two-residue stationary expectation against its closed form, and a prior that favors the costly residue;
- the codon priors;
- the altitude convolution against enumeration over two sites;
- a fixation on an additive landscape (nothing shifts, closes or opens) and on a planted coupling (only its partner
  site shifts, and exactly the planted mutations close and open);
- average-product correction ranking a planted coupling first;
- the structure mapping (it round-trips, and fails on an absent sequence);
- the distance classes and the family bootstrap.

The figure is the `hillside` component (`manuscript/viz/hillside/`), two rows of three panels in the row groups
`contour` (A–C) and `walk` (D–F). The README plot needs matplotlib (in `requirements.txt`).

## Model benchmark

The comparison with antiGen lives in [`benchmark/`](../benchmark/README.md), alongside the rbcL comparison.
That analysis owns its workflow, scripts and committed results, and scores this analysis's primary model
from its pinned checkpoint on the same held-out amino-acid changes as antiGen.
