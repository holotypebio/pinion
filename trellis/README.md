# Trellis: lattice-protein next-substitution analysis

The data behind the manuscript's three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`). A
from-scratch amino-acid trunk is trained on the trellis-v2 lattice-protein corpus with
[`manifold`](https://github.com/pegasus-research/manifold) `train-card` (`model.kind: small`, branch `trellis-small`),
co-training masked-language modeling with next-substitution prediction, `L = (1-λ)·L_MLM + λ·L_subst`. Each trained
trunk is scored with the lattice report card. Two metrics, information gain over the uniform null and recall at 10%,
are each computed over all fixations and over nonsynonymous fixations within the nonsynonymous candidate pool, as in
the S9 and rubisco panels. A third, the nonsynonymous Spearman correlation between the model's scaled selection
coefficients and the true (folded) fitness effects, completes the set. All are reported on four evaluation levels ×
two ligand families.

The experimental design, recipe, data handling and scorer are a port of the lattice analysis in the companion
research repo `contour` (Experiments A/B/C, 2026-09). See *Validation* for how the port was checked against it.

## Layout

```
configs/trellis.yaml        # vendored manifold recipe (950 ligands x 1 epoch; see its header)
scripts/
  lattice.py                # trellis-v2 readers, substitution tables, MLM streams + thinning, eval sampling, fold
  fetch_upstream.py         # mirror + verify the trellis-v2 objects            (rule trellis_fetch_upstream)
  build_corpus.py           # substitution corpus + full / thinned MLM streams  (rule trellis_build_corpus)
  build_eval_sets.py        # the report-card eval set, folded                  (rule trellis_build_eval)
  pin_derived.py            # content digests of the derived inputs              (rule trellis_verify_derived)
  adopt_prepared.sh         # mark copied-in prepared data up to date on a GPU host
  with_gpu.sh               # run a job pinned to a free GPU slot                (rules trellis_train, trellis_card)
  card.py, report_card.py   # the report card for a manifold checkpoint          (rule trellis_card)
  heldout_curve.py          # card every checkpoint along a run (diagnostic)
  publish_weights.py        # weights -> S3 + model.pin.yaml                     (rule trellis_publish_weights)
  promote_cards.sh          # GPU-host cards -> source-data/cards/ (the seam; by hand)
  run_arms.sh               # train arms outside Snakemake, one lane per call (fallback)
source-data/                # VERSIONED
  ligands.txt               # the 950 training ligands (every train-split ligand of the v2 manifest)
  eval-ligands.txt          # the 100 eval ligands (contour's 100-ligand subset; 50 simple + 50 complex)
  sweep.yaml                # the 88 arms: single source of truth for the rules AND the figure build
  upstream.sha256           # sha256 of every fetched trellis-v2 object
  derived.sha256            # content digests of the corpus, MLM streams and eval set
  model.pin.yaml            # per-arm weights on S3
  cards/trained/            # committed report cards: THE SEAM (no producing rule)
data/                       # GITIGNORED: upstream mirror, tables, corpus, MLM streams, eval set, runs, weights, cards
```

## Pipeline

1. **Fetch** (`trellis_fetch_upstream`). Source: `s3://pegasus-training-data/trellis-trajectories-v2/`. The
   2,886 objects (about 2.5 GB) are verified against `upstream.sha256`:
   - `parameters.json`
   - each train-split ligand's indep `forwards-{train,test}-000.tar.zst` and labeled phylo `auspice.json`
   - each ood_test ligand's indep test shard
2. **Corpus** (`trellis_build_corpus`). Each ligand gets contour's mixed table:
   - every branch of the labeled tree
     - The tree's `train_test` label marks the held-out clades.
     - Validation holds out seeded disjoint sub-clades.
     - Train branches that share a parent with a test branch are dropped.
   - plus a seeded 2,000-transition subsample of the indep train walks, with whole-trajectory validation.

   Over the 950 ligands that gives 10,245,294 train / 1,197,221 validation / 1,042,713 held-out-clade instances.
   - **Substitution corpus.** Written in manifold's compact substitutions schema with one `group` (one κ).
     `split: test` marks a fixed 31,350-row validation subsample, which the card curve monitors.
   - **MLM corpora.** These form a separate MLM stream:
     - `full`: every training parent, instance-weighted (10,245,294 rows)
     - `idθ`: the same stream, dereplicated per ligand by greedy protein-Hamming clustering at
       d = round((1−θ)·18), keeping one representative per cluster (id100 3,108,158 … id50 866,441)
3. **Eval set** (`trellis_build_eval`). 64 sense keyframes per (ligand, arm), seed 0. For every candidate it
   holds the true Δg, folded by the `trellis` oracle, and the exact v2 next-substitution distribution (the drawn
   mutation spectrum q, continuous haploid fixation at the ligand's Ne) for the oracle ceiling.
   - Seen arms, on the 100 eval ligands (all trained):
     - *train*: instances the model trained on
     - *held-out clade*: the tree's held-out clades
     - *held-out trajectory*: independent test walks on the same landscape
   - *Held-out ligand*: every ood_test ligand (17 simple, 18 complex).
4. **Train** (`trellis_train`, GPU). Each arm runs `manifold train-card` with `configs/trellis.yaml` plus the
   arm's λ, MLM stream, μ head and seed.
   - Model: d256/L6 trunk, ligand-blind (z = 0), one global κ (own LR 3e-4, no decay), contextual μ head.
   - Training: batch 2048, one epoch = 5,003 steps, constant LR 2.83e-3, fp32, BERT 80/10/10 masking.
5. **Weights** (`trellis_weights`). The model is the final checkpoint (fixed compute).
6. **Card** (`trellis_card`). Runs `report_card.py`:
   - One global κ is refit by NLL on the train rung.
   - Per family × arm, every metric is reported as mean ± sd over ligands, for the model and for the oracle,
     together with the μ recovery gate.
   - λ = 0 arms have no trained μ head, so they are scored with the fixed μ head of `lam-0p3-s0`.

## The sweep (`source-data/sweep.yaml`)

| exp | figure | arms | seeds |
|---|---|---|---|
| A | thinning | λ = 0 × θ ∈ {raw, 100, 94, 89, 83, 72, 67, 61, 56, 50}% | 3; 5 at raw / 83 / 89 |
| B | lambda | λ ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1}, raw MLM (λ = 0 from A) | 3; 5 at 0.3 |
| C | interaction | λ* = 0.3 × θ ∈ {100 … 50}% (raw from B) | 3; 5 at 83 |

## Reproduce

**Laptop (figure data from the committed cards):**

```
snakemake            # viz/metrics/data/{thinning,lambda,interaction}.json + viz/metrics/meta.json
```

**Data prep (CPU).** Needs `trellis-protein` at `ca3c480` (+ numba, zstandard), AWS credentials, and roughly 1.5 h
of folding on 60 cores:

```
source environment_pegasus.sh
snakemake --cores 60 trellis/data/eval/trained.npz trellis/data/.derived-verified
```

**GPU host.** Install manifold at `config.yaml: trellis.manifold_ref` (`uv sync --python 3.11`; no esm extra), copy
in `trellis/data/{corpus,mlm,tables,eval}`, then:

```
bash trellis/scripts/adopt_prepared.sh
NGPU=8 GPU_SLOTS=1 snakemake trellis_cards --resources gpu=8 -j 12 --configfile config.yaml <host overlay>
```

The host overlay sets `trellis.{manifold_python,manifold_bin,prep_python}`. Measured throughput is one arm per GPU
at about 4 it/s on an A100-SXM4 in fp32; two arms on one GPU split it. The 88 arms take about 4 h on 8×A100.
Then, on the laptop:

```
rsync -a HOST:nsp/trellis/data/cards/ trellis/data/cards/ && bash trellis/scripts/promote_cards.sh
snakemake trellis_publish_weights     # after syncing trellis/data/weights/ back; needs AWS credentials
```

## Validation

The port was checked against contour on 2026-10-16, using contour's 100-ligand × 8-epoch regime and its caches on
conatus:

- **Data.** For all 100 ligands, the substitution tables were byte-identical to contour's, as were all nine thinned
  MLM streams.
- **Eval keyframes and folds.** Contour's eval keyframes and folded Δg were bit-identical across all 288 segments.
- **Scorer.** Contour's own checkpoints, converted to manifold format, reproduced their committed cards to 1e-7.
- **Training.** manifold-trained trunks matched contour's cards within contour's seed spread on contour's ligand
  draw. Held-out-clade nonsyn ρ, families pooled:

  | arm | here | contour |
  |---|---|---|
  | MLM raw | 0.105 | 0.118 ± 0.018 |
  | MLM 83% | 0.182 | 0.223 ± 0.065 |
  | co-train | 0.462 | 0.448 ± 0.008 |

Two findings changed the analysis.

- **Contour's eval was confounded.** It drew its "seen" ligands from all 475 train-split ligands per family, and
  only 1–2 of 32 were trained. Its train / held-out clade / held-out trajectory arms therefore mostly measured
  unseen landscapes. The eval set here uses trained ligands, so the levels mean what their names say.
- **The training regime.** In a pilot, one epoch over all 950 ligands generalized better beyond the training
  landscapes than contour's 8 epochs over 100 ligands at matched compute (5,003 vs 4,213 steps). It also never
  repeats an example. Hence `configs/trellis.yaml`.

## Deviations from contour's recipe

- λ is set directly. Contour resolved λ from a gradient-norm ratio r at init, so a nominal r gave a seed-dependent λ.
- The model is the final checkpoint. Contour picked the best validation information gain every 200 steps, which for
  pure-MLM arms selects early, noisy checkpoints.
- Training is one epoch over 950 ligands rather than 8 epochs over 100.
- manifold's HF Trainer draws shuffled epochs; contour drew each batch independently.
