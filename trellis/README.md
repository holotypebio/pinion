# Trellis: lattice-protein next-substitution analysis

The data behind the manuscript's three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`) and its
scaling figure (`#fig:scaling`). Amino-acid trunks are trained on the trellis-v2 lattice-protein corpus with
[`manifold`](https://github.com/pegasus-research/manifold) `train-card` (`model.kind: small`, branch `trellis-small`)
in two stages. First, MLM bases are trained from scratch by masked-language modeling on a thinned or raw MLM stream.
Then each base is fine-tuned with the combined objective `L = (1-λ)·L_MLM + λ·L_subst` (next-substitution prediction),
as the paper later fine-tunes ESM-C. Each trained trunk is scored with the lattice report card. Two metrics, information
gain over the uniform null and recall at 10%, are each computed over all fixations and over nonsynonymous fixations
within the nonsynonymous candidate pool, as in the S9 and rubisco panels. A third, the nonsynonymous Spearman
correlation between the model's scaled selection coefficients and the true (folded) fitness effects, completes the
set. All are reported per evaluation level and ligand family.

The design, recipe, data handling and scorer are a port of the lattice analysis in the companion research repo
`contour` (Experiments A/B/C, 2026-09), checked against it (*Validation*). How the analysis got here is recorded in
`notes/2026-10-17-trellis-lattice-port.md` and `notes/2026-10-19-trellis-scaling-experiments.md`.

## Layout

```
configs/trellis.yaml        # vendored manifold recipe (950 ligands, batch 2048, constant LR; see its header)
scripts/
  lattice.py                # trellis-v2 readers, substitution tables, MLM streams + thinning, eval sampling, fold
  fetch_upstream.py         # mirror + verify the trellis-v2 objects            (rules trellis_fetch_upstream, _oodval)
  build_corpus.py           # substitution corpus + full / thinned MLM streams  (rule trellis_build_corpus)
  build_eval_sets.py        # the report-card eval sets, folded                 (rules trellis_build_eval, _oodval)
  pin_derived.py            # content digests of the derived inputs              (rule trellis_verify_derived)
  subset_ligands.py         # a subset's corpus + MLM stream, ligand filters     (rule trellis_scaling_data)
  subset_eval.py            # a derived eval draw (core50), a ligand filter      (rule trellis_derived_eval)
  scaling_ligands.py        # the scaling sweep's nested training-ligand subsets (run once; lists committed)
  with_gpu.sh               # run a job pinned to a free GPU slot                (train and card rules)
  best_checkpoint.py        # a scaling run's best-validation checkpoint          (rule trellis_best_weights)
  card.py, report_card.py   # the report card for a manifold checkpoint          (rules trellis_card, _best_card)
  adopt_prepared.sh         # mark copied-in prepared data up to date on a GPU host
  promote_cards.sh          # GPU-host cards -> source-data/cards*/ (the seam; by hand)
  publish_weights.py        # weights -> S3 + model.pin.yaml                     (rule trellis_publish_weights)
source-data/                # VERSIONED
  ligands.txt               # the 950 training ligands (every train-split ligand of the v2 manifest)
  eval-ligands.txt          # the 100 eval ligands (contour's 100-ligand subset; 50 simple + 50 complex)
  ligands-n{50,200,476}.txt # the scaling sweep's nested subsets (n50 = the eval core)
  sweep.yaml                # every arm (A/B/C lattice figures; L scaling): single source of truth for the rules
                            # AND the figure build
  upstream.sha256           # sha256 of every fetched trellis-v2 object
  derived.sha256            # content digests of the corpus, MLM streams and eval set
  upstream-oodval.sha256    # the 15 ood_val ligands' test shards (the scaling figure's extra held-out ligands)
  derived-oodval.sha256     # content digest of eval/oodval.npz
  model.pin.yaml            # the published weights on S3 (`<run>` final, `best/<run>` best-validation)
  cards/trained/            # the lattice arms' committed report cards: THE SEAM (no producing rule)
  cards-best/core50/        # the scaling fine-tunes' best-validation cards (the scaling figure; same seam)
  best-checkpoints.tsv      # every best-validation checkpoint's step and validation value (promote_cards.sh)
data/                       # GITIGNORED: upstream mirror, tables, corpus, MLM streams, eval sets, runs, weights, cards
```

## Pipeline

1. **Fetch** (`trellis_fetch_upstream`). Source: `s3://pegasus-training-data/trellis-trajectories-v2/`. The
   2,886 objects (about 2.5 GB) are verified against `upstream.sha256`:
   - `parameters.json`
   - each train-split ligand's indep `forwards-{train,test}-000.tar.zst` and labeled phylo `auspice.json`
   - each ood_test ligand's indep test shard

   `trellis_fetch_oodval` mirrors the 15 ood_val ligands' test shards against their own pin.
2. **Corpus** (`trellis_build_corpus`). Each ligand gets contour's mixed table:
   - every branch of the labeled tree
     - The tree's `train_test` label marks the held-out clades.
     - Validation holds out seeded disjoint sub-clades.
     - Train branches that share a parent with a test branch are dropped.
   - plus a seeded 2,000-transition subsample of the indep train walks, with whole-trajectory validation.

   Over the 950 ligands that gives 10,245,294 train / 1,197,221 validation / 1,042,713 held-out-clade instances.
   The train split is 10,245,294 realized substitutions on 6,202,137 distinct parent ORFs (3,108,158 distinct
   parent proteins).
   - **Substitution corpus.** Written in manifold's compact substitutions schema with one `group` (one κ).
     `split: test` marks a fixed 31,350-row validation subsample, which the card curve monitors.
   - **MLM corpora.** These form a separate MLM stream:
     - `full`: every training parent, instance-weighted (10,245,294 rows)
     - `idθ`: the same stream, dereplicated per ligand by greedy protein-Hamming clustering at
       d = round((1−θ)·18), keeping one representative per cluster (id100 3,108,158 … id50 866,441)
3. **Eval sets.** 64 sense keyframes per (ligand, arm), seed 0. For every candidate each holds the true Δg, folded
   by the `trellis` oracle, and the exact v2 next-substitution distribution (the drawn mutation spectrum q,
   continuous haploid fixation at the ligand's Ne) for the oracle ceiling.
   - `trained` (`trellis_build_eval`), the lattice figures' draw:
     - seen arms on the 100 eval ligands (all trained): *train* (instances the model trained on), *held-out clade*
       (the tree's held-out clades), *held-out trajectory* (independent test walks on the same landscape);
     - *held-out ligand*: every ood_test ligand (17 simple, 18 complex).
   - `oodval` (`trellis_build_oodval`): a held-out-ligand arm for every ood_val ligand (8 simple, 7 complex).
   - `core50` (`trellis_derived_eval`, `scripts/subset_eval.py`), the scaling figure's draw: `trained`'s segments
     for the 50 eval-core ligands plus all 50 non-training ligands (ood_test + oodval, 25 + 25) as held-out ligand,
     copied keyframe for keyframe.
4. **Train** (`trellis_train`, GPU). Each arm runs `manifold train-card` with `configs/trellis.yaml` plus the
   arm's λ, MLM stream, μ head and seed (and, for scaling arms, its trunk size, learning rate, ligand subset and
   steps).
   - Model: d256/L6 trunk, ligand-blind (z = 0), one global κ (own LR 3e-4, no decay), contextual μ head.
   - Training: batch 2048, one epoch = 5,003 steps, constant LR 2.83e-3, fp32, BERT 80/10/10 masking.
   - MLM bases start from random weights.
   - Fine-tunes start their trunk from the base named by the arm's `init` (`model.init_from`). The μ head,
     readout and optimizer are fresh, starting at step 0.
5. **Weights.** `trellis_weights` exports the final checkpoint, the model of a lattice arm. For a scaling arm,
   `trellis_best_weights` (`scripts/best_checkpoint.py`) keeps the saved checkpoint with the highest validation
   nonsyn info gain (`card_curve.jsonl` `test_nonsyn_ig`, the training ligands' held-out rows; never the eval arms)
   in `data/weights-best/<run>/` with `select.json`.
6. **Card** (`trellis_card`, `trellis_best_card`). Runs `report_card.py`:
   - One global κ is refit by NLL on the train rung.
   - Per family × arm, every metric is reported as mean ± sd over ligands, for the model and for the oracle,
     together with the μ recovery gate.
   - λ = 0 arms (the bases and the continued-MLM fine-tunes) have no trained μ head. They are scored with the fixed
     μ head of `reference_mu_arm` (`ft-id94-lam-1-s0`).
7. **Promote** (`scripts/promote_cards.sh`, by hand) the cards into `source-data/`, from which the laptop builds the
   figure data (`Snakefile`: `metrics_data` → `viz/metrics/data/`).

## The lattice sweep (exps A / B / C)

| exp | figure | arms | seeds |
|---|---|---|---|
| A | thinning | MLM bases from scratch: λ = 0 × θ ∈ {raw, 100, 94, 89, 83, 72, 67, 61, 56, 50}% | 3; 5 at raw / 83 / 89 |
| B | lambda | fine-tunes of the θ = 94% bases × λ ∈ {0, 0.2, 0.4, 0.6, 0.8, 1} (λ = 0 = continued MLM) | 3 |
| C | interaction | fine-tunes of the other θ bases × λ ∈ {0, λ* = 0.4} (θ = 94% from B) | 3 |

One epoch per stage; the model is the final checkpoint. A fine-tune's seed is its base's.

- **Base.** `base_level` (94%) is the A level with the best held-out-trajectory nonsyn Spearman (0.271 ± 0.022).
- **λ\*.** `interaction_lambda` is 0.4, chosen over the pre-set rule's 0.2 (within seed sd on held-out-trajectory
  nonsyn info gain) for its clear held-out-clade gain (+0.08 nats in all 3 seeds) and higher Spearman on every
  held-out level. The C arms were added after the B cards had fixed λ\*.

## The scaling sweep (exp L)

How do the held-out metrics scale with training data and with parameters? Each cell is the lattice recipe, an id94
MLM base then a λ = 0.4 fine-tune, seeds 0–2, with each stage trained up to 15,009 steps (3 passes over the
950-ligand corpus) and early-stopped by validation.

- **Training ligands** n ∈ {50, 100, 200, 476, 950}: nested, family-balanced subsets (`scripts/scaling_ligands.py`,
  seed 0; family from the pinned manifest). n = 50 is half of each family's eval ligands, the **eval core**; 100 is
  `eval-ligands.txt`; larger n add, per family, a prefix of one seeded permutation of the other training ligands
  (476 = 238 + 238). A subset's corpus and MLM stream are ligand filters of the full ones
  (`rule trellis_scaling_data`); the streams are thinned per ligand, so the filtered id94 stream is exactly the
  thinned stream of the subset. Validation (`split: test`) keeps its 33 rows per ligand. Passes per stage at the
  15,009-step cap:

  | n | train rows | passes (15,009 × 2,048) | id94 MLM rows | MLM passes |
  |---|---|---|---|---|
  | 50 | 539,471 | 57.0 | 108,582 | 283 |
  | 100 | 1,078,483 | 28.5 | 215,601 | 143 |
  | 200 | 2,156,273 | 14.3 | 433,842 | 71 |
  | 476 | 5,134,657 | 6.0 | 1,035,186 | 30 |
  | 950 | 10,245,294 | 3.0 | 2,068,293 | 15 |
- **Trunk sizes** (`scaling.sizes`, head dim 64): m1 d128/L4 (0.85M), m5 d256/L6 (4.9M), m26 d512/L8 (25.7M). The μ
  head (d128/L2, 0.59M) is the same for every size; `init_from` requires matching geometry, so each size has its
  own bases. Learning rates (from a pilot; the fine-tune uses its base's): m1 5.66e-3, m5 2.83e-3 (the lattice
  recipe's), m26 7.07e-4. TF32 matmuls (`scaling.overrides: train.tf32=true`, manifold `0248110`).
- **Early stopping.** Every 1,000-step checkpoint is kept. Each stage keeps the checkpoint with the best validation
  nonsyn info gain on its own training ligands' held-out rows (`init_select: best`: the fine-tune starts from the
  base's selected checkpoint; the n = 950 fine-tunes start from the final base, which is the best-validation one for
  8/9 seeds, the ninth 0.01 nats off). Each fine-tune is carded at its selected checkpoint on core50
  (`cards-best/core50/`; the steps are in `best-checkpoints.tsv`).
- **Evaluation** (core50): every n trains on the 50 eval-core ligands, so held-out clade and trajectory are measured
  on the same landscapes at every n (κ is refit on the core's train segments); held-out ligand is all 50
  non-training ligands, which nothing here selects on.

### Scaling results

The figure's numbers: best-validation fine-tunes on core50, nonsyn info gain and nonsyn Spearman, mean ± sd over
seeds 0–2. Oracle nonsyn info gain (the exact next-substitution distribution): clade 2.66, trajectory 2.34, ligand
2.43.

| arm | metric | trunk | n = 50 | 100 | 200 | 476 | 950 |
|---|---|---|---|---|---|---|---|
| trajectory | info gain | 0.85M | 0.67 ± 0.02 | 0.74 ± 0.01 | 0.80 ± 0.05 | 0.85 ± 0.02 | 0.96 ± 0.01 |
| trajectory | info gain | 4.9M | 0.65 ± 0.02 | 0.77 ± 0.07 | 0.89 ± 0.05 | 1.01 ± 0.03 | 1.11 ± 0.04 |
| trajectory | info gain | 26M | 0.66 ± 0.04 | 0.78 ± 0.12 | 0.95 ± 0.07 | 1.03 ± 0.03 | 1.13 ± 0.07 |
| trajectory | ρ | 0.85M | 0.406 ± 0.016 | 0.483 ± 0.012 | 0.470 ± 0.011 | 0.508 ± 0.009 | 0.533 ± 0.008 |
| trajectory | ρ | 4.9M | 0.438 ± 0.015 | 0.482 ± 0.007 | 0.508 ± 0.016 | 0.547 ± 0.007 | 0.566 ± 0.020 |
| trajectory | ρ | 26M | 0.434 ± 0.016 | 0.483 ± 0.018 | 0.527 ± 0.007 | 0.570 ± 0.009 | 0.589 ± 0.015 |
| ligand | info gain | 0.85M | 0.70 ± 0.05 | 0.81 ± 0.02 | 0.83 ± 0.04 | 0.90 ± 0.03 | 0.99 ± 0.02 |
| ligand | info gain | 4.9M | 0.68 ± 0.02 | 0.79 ± 0.05 | 0.92 ± 0.03 | 1.04 ± 0.03 | 1.14 ± 0.02 |
| ligand | info gain | 26M | 0.69 ± 0.07 | 0.81 ± 0.11 | 0.95 ± 0.06 | 1.07 ± 0.02 | 1.16 ± 0.07 |
| ligand | ρ | 0.85M | 0.391 ± 0.018 | 0.475 ± 0.012 | 0.466 ± 0.008 | 0.509 ± 0.009 | 0.534 ± 0.010 |
| ligand | ρ | 4.9M | 0.409 ± 0.015 | 0.468 ± 0.005 | 0.497 ± 0.015 | 0.546 ± 0.007 | 0.566 ± 0.021 |
| ligand | ρ | 26M | 0.416 ± 0.008 | 0.465 ± 0.015 | 0.516 ± 0.008 | 0.569 ± 0.006 | 0.592 ± 0.016 |
| clade | info gain | 0.85M | 1.91 ± 0.03 | 1.94 ± 0.04 | 1.94 ± 0.03 | 1.82 ± 0.02 | 1.62 ± 0.06 |
| clade | info gain | 4.9M | 1.95 ± 0.02 | 2.01 ± 0.03 | 2.06 ± 0.04 | 2.10 ± 0.02 | 1.98 ± 0.11 |
| clade | info gain | 26M | 1.97 ± 0.02 | 2.04 ± 0.02 | 2.12 ± 0.04 | 2.14 ± 0.03 | 2.16 ± 0.07 |
| clade | ρ | 0.85M | 0.712 ± 0.010 | 0.746 ± 0.007 | 0.724 ± 0.014 | 0.691 ± 0.009 | 0.648 ± 0.014 |
| clade | ρ | 4.9M | 0.737 ± 0.003 | 0.760 ± 0.008 | 0.769 ± 0.012 | 0.777 ± 0.008 | 0.756 ± 0.029 |
| clade | ρ | 26M | 0.733 ± 0.005 | 0.761 ± 0.007 | 0.781 ± 0.005 | 0.797 ± 0.006 | 0.798 ± 0.008 |

- **Held-out trajectory and ligand rise with n at every size**, with no flattening at 950. Larger trunks gain more
  at large n: at n ≥ 200 the order is 26M ≥ 4.9M > 0.85M. The best cells reach ~48% of the oracle on trajectory and
  ligand.
- **Held-out clade** keeps rising with n for 26M (2.16 at n = 950, ~81% of the oracle), peaks at n = 476 for 4.9M
  and falls beyond n = 200 for 0.85M (capacity): what larger trunks hold is lineage-specific context.
- **Selected steps.** Small n stops early: the 4.9M and 26M fine-tunes at n = 50 select step 1,000, the first saved
  checkpoint, so their true peak may be earlier. The 26M n = 950 and 0.85M n = 476 fine-tunes select the last
  checkpoint, and the n = 950 bases are still improving at the cap, so the largest-n points are lower bounds.
- **Selection is on info gain.** It scores the whole predicted distribution, overconfidence included. Spearman can
  keep improving after info gain peaks, so at small n the Spearman shown is the info-gain-selected checkpoint's, not
  Spearman's own best (the checkpoint-agreement diagnostic is in the scaling note).

## Published weights

`s3://pegasus-model-weights/next-step-prediction/trellis/` holds what the figures plot, pinned in `model.pin.yaml`
(sha256 + bytes, verified on download):

- the lattice arms' final checkpoints (108) at `<run>/`;
- the scaling figure's models: the 45 best-validation fine-tunes and the 36 best-validation bases they started from
  at `best/<run>/` (with `select.json`), and the 9 n = 950 bases (final checkpoints) at `<run>/`.

The other scaling checkpoints are not published. `retrain=false` fetches the pinned weights instead of training
(rules `trellis_fetch_weights`, `trellis_fetch_best_weights`).

## Reproduce

**Laptop (figure data from the committed cards):**

```
snakemake            # viz/metrics/data/{thinning,lambda,interaction,scaling}.json + viz/metrics/meta.json
```

**Data prep (CPU).** Needs `trellis-protein` at `ca3c480` (+ numba, zstandard), AWS credentials, and roughly 1.5 h
of folding on 60 cores:

```
source environment_pegasus.sh
snakemake --cores 60 trellis/data/eval/trained.npz trellis/data/eval/oodval.npz trellis/data/.derived-verified
```

The scaling subsets (`data/scaling/n*/`) and `core50` are cheap ligand filters, built on demand.

**GPU host.** Install manifold at `config.yaml: trellis.manifold_ref` (`uv sync --extra esmc --python 3.11` plus
`uv pip install httpx`). Copy in `trellis/data/{corpus,mlm,tables,eval}` (and `scaling/`), keeping mtimes, then:

```
bash trellis/scripts/adopt_prepared.sh       # verifies content digests, marks the copied prep outputs up to date
NGPU=8 GPU_SLOTS=1 snakemake trellis_cards --resources gpu=8 -j 12 --configfile config.yaml <host overlay>
NGPU=8 GPU_SLOTS=1 snakemake trellis_scaling --resources gpu=8 -j 12 --configfile config.yaml <host overlay>
```

The host overlay sets `trellis.{manifold_python,manifold_bin,prep_python}` and optionally `trellis.train_exps`
(e.g. `[B, C]` to train only the lattice fine-tunes, or `[L]` for the scaling sweep). Arms outside `train_exps` take
the fetch path, which keeps weights already on the host (so copied bases are adopted) and otherwise fetches them
from S3 by their pin. Sync code to a running host with its mtimes preserved: the scripts and `configs/trellis.yaml`
are inputs of the prep, train and card rules.

Throughput on A100-SXM4 40 GB, one arm per GPU:
- Lattice arms (fp32): about 4 it/s, 21 min per 5,003-step arm. The 72 fine-tunes took about 4 h on 8×A100;
  re-training the 36 bases adds about 1.7 h.
- Scaling arms (TF32), per 5,003 steps: 0.85M ≈ 11 min, 4.9M ≈ 13 min, 26M ≈ 30 min, including the validation every
  500 steps. The 15,009-step stages take 3×; the 72 n < 950 arms are about 63 GPU-h.

Then, on the laptop:

```
for d in cards cards-best weights weights-best; do rsync -a HOST:nsp/trellis/data/$d/ trellis/data/$d/; done
bash trellis/scripts/promote_cards.sh && snakemake
source environment_pegasus.sh && snakemake trellis_publish_weights --config retrain=false
```

From the pinned weights instead of training: `snakemake trellis_cards trellis_scaling --config retrain=false`.

## Validation

The port was checked against contour on 2026-10-16, using contour's 100-ligand × 8-epoch regime and its caches on
conatus: the substitution tables and all nine thinned MLM streams byte-identical; eval keyframes and folded Δg
bit-identical across 288 segments; contour's checkpoints, converted, reproduced their committed cards to 1e-7; and
manifold-trained trunks matched contour's cards within contour's seed spread. Details, and the findings that changed
the analysis (contour's confounded eval, the 950 × 1 regime, the from-scratch plateau that led to
base-then-fine-tune), are in `notes/2026-10-17-trellis-lattice-port.md`.

Deviations from contour's recipe:

- λ is set directly. Contour resolved λ from a gradient-norm ratio r at init, so a nominal r gave a seed-dependent λ.
- The eval set's seen arms use trained ligands. Contour's "seen" ligands were mostly untrained.
- Training is one epoch over 950 ligands rather than 8 epochs over 100.
- The λ > 0 arms are fine-tunes of MLM bases (one more epoch) rather than trained from scratch, and the λ figure's
  λ = 0 point is continued MLM at the same compute.
- A lattice arm's model is its final checkpoint. Contour picked the best validation information gain every 200
  steps, which for pure-MLM arms selects early, noisy checkpoints. (The scaling sweep early-stops by validation on
  purpose: its small subsets overfit.)
- manifold's HF Trainer draws shuffled epochs; contour drew each batch independently.

Known leftover: the prep scripts still carry the contour-faithful draw used for the replication (unused by any rule).
