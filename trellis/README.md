# Trellis: lattice-protein next-substitution analysis

The data behind the manuscript's three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`). Amino-acid
trunks are trained on the trellis-v2 lattice-protein corpus with
[`manifold`](https://github.com/pegasus-research/manifold) `train-card` (`model.kind: small`, branch `trellis-small`)
in two stages. First, MLM bases are trained from scratch by masked-language modeling on a thinned or raw MLM stream.
Then each base is fine-tuned with the combined objective `L = (1-λ)·L_MLM + λ·L_subst` (next-substitution prediction),
as the paper later fine-tunes ESM-C. Each trained trunk is scored with the lattice report card. Two metrics, information gain over the uniform null and recall at 10%,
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
  scaling_ligands.py        # the scaling sweep's nested training-ligand subsets (run once; lists committed)
  subset_ligands.py         # a subset's corpus + MLM stream, ligand filters     (rule trellis_scaling_data)
  subset_eval.py            # a derived eval draw (core50), a ligand filter      (rule trellis_derived_eval)
  lr_pilot.py               # read out the scaling lr pilot, apply its rule
  best_checkpoint.py        # a scaling fine-tune's best-validation checkpoint    (rule trellis_best_weights)
  run_arms.sh               # train arms outside Snakemake, one lane per call (fallback)
source-data/                # VERSIONED
  ligands.txt               # the 950 training ligands (every train-split ligand of the v2 manifest)
  eval-ligands.txt          # the 100 eval ligands (contour's 100-ligand subset; 50 simple + 50 complex)
  ligands-n{50,200,476}.txt # the scaling sweep's nested subsets (n50 = the eval core)
  sweep.yaml                # every arm (A/B/C lattice figures; P/S scaling): single source of truth for the rules
                            # AND the figure build
  upstream.sha256           # sha256 of every fetched trellis-v2 object
  derived.sha256            # content digests of the corpus, MLM streams and eval set
  upstream-oodval.sha256    # the 15 ood_val ligands' test shards (the scaling figure's extra held-out ligands)
  derived-oodval.sha256     # content digest of eval/oodval.npz
  model.pin.yaml            # the published weights on S3 (`<run>` final, `best/<run>` best-validation)
  cards/{trained,core50}/   # committed report cards, one dir per eval draw: THE SEAM (no producing rule)
  cards-best/core50/        # the scaling fine-tunes' best-validation cards (the scaling figure; same seam)
  best-checkpoints.tsv      # their chosen steps and validation values (written by promote_cards.sh)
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
   - MLM bases (A) start from random weights.
   - Fine-tunes (B, C) start their trunk from the base named by the arm's `init` (`model.init_from`). The μ head,
     readout and optimizer are fresh, starting at step 0.
5. **Weights** (`trellis_weights`). The model is the final checkpoint (fixed compute).
6. **Card** (`trellis_card`). Runs `report_card.py`:
   - One global κ is refit by NLL on the train rung.
   - Per family × arm, every metric is reported as mean ± sd over ligands, for the model and for the oracle,
     together with the μ recovery gate.
   - λ = 0 arms (the bases and the continued-MLM fine-tunes) have no trained μ head. They are scored with the fixed
     μ head of `reference_mu_arm` (`ft-id94-lam-1-s0`).

## The sweep (`source-data/sweep.yaml`)

| exp | figure | arms | seeds |
|---|---|---|---|
| A | thinning | MLM bases from scratch: λ = 0 × θ ∈ {raw, 100, 94, 89, 83, 72, 67, 61, 56, 50}% | 3; 5 at raw / 83 / 89 |
| B | lambda | fine-tunes of the θ = 94% bases × λ ∈ {0, 0.2, 0.4, 0.6, 0.8, 1} (λ = 0 = continued MLM) | 3 |
| C | interaction | fine-tunes of the other θ bases × λ ∈ {0, λ* = 0.4} (θ = 94% from B) | 3 |

A fine-tune's seed is its base's. The design is sequential:

1. **Base.** `base_level` (94%) is the A level with the best held-out-trajectory nonsyn Spearman (0.271 ± 0.022).
   It is also best on held-out-trajectory nonsyn info gain (0.580, tied with 72%) and recall@10%.
2. **λ\*.** `interaction_lambda` is 0.4.
   - The pre-set rule, the B λ with the best mean held-out-trajectory nonsyn info gain, gave 0.2 at
     1.052 ± 0.033. Next came 0.4 (1.033), 0.6 (0.997), 0.8 (0.970) and 1 (0.947); continued MLM (λ = 0) reaches
     0.668.
   - 0.2's edge over 0.4 is within seed sd, though consistent across the 3 paired seeds (−0.009, −0.023, −0.026).
     So 0.4 was chosen for its clear held-out-clade gain: nonsyn info gain +0.08 nats in all 3 seeds, plus higher
     Spearman on every held-out level.

The C arms were added only after the B cards had fixed λ\*.

## Scaling (`exp: P`, `exp: S`)

How do the held-out metrics scale with training data and with parameters? Each cell of the scaling figure is the
recipe above: an id94 MLM base, then a λ = 0.4 fine-tune, 5,003 steps per stage, seeds 0–2; the figure plots each
fine-tune's best-validation checkpoint (below).

- **Training ligands** n ∈ {50, 100, 200, 476, 950}: nested, family-balanced subsets
  (`scripts/scaling_ligands.py`, seed 0; family from the pinned manifest).
  - n = 50 is half of each family's eval ligands, the **eval core**; 100 is `eval-ligands.txt`; larger n add, per
    family, a prefix of one seeded permutation of the other training ligands. 476 = 238 + 238 (475 can't split).
  - A subset's corpus and MLM stream are ligand filters of the full ones (`rule trellis_scaling_data`). The streams
    are thinned per ligand, so the filtered id94 stream is exactly the thinned stream of the subset. Validation
    (`split: test`) keeps its 33 rows per ligand.
  - Steps are fixed, so small n repeats its data:

    | n | train rows | passes (5,003 × 2,048) | id94 MLM rows | MLM passes |
    |---|---|---|---|---|
    | 50 | 539,471 | 19.0 | 108,582 | 94 |
    | 100 | 1,078,483 | 9.5 | 215,601 | 48 |
    | 200 | 2,156,273 | 4.8 | 433,842 | 24 |
    | 476 | 5,134,657 | 2.0 | 1,035,186 | 9.9 |
    | 950 | 10,245,294 | 1.0 | 2,068,293 | 5.0 |
- **Best-validation checkpoint** (`scaling.best_draws`, `scripts/best_checkpoint.py`): at 19 passes the small-n
  fine-tunes overfit. m5 at n = 50 peaks at validation nonsyn info gain ≈ 1.57 by step 1,000 and ends at 0.35–0.81;
  its final checkpoint scores −3.4 nats on held-out trajectory and ligand (n = 100: +0.65), though Spearman holds
  (0.46). So the figure plots, per fine-tune, the saved checkpoint (every 1,000 steps) with the highest validation
  nonsyn info gain, the training ligands' held-out rows (never the eval arms), chosen after training
  (`rule trellis_best_weights` → `data/weights-best/<run>/`, carded into `cards-best/core50/`; the chosen steps are
  `source-data/best-checkpoints.tsv`). Runs that don't overfit pick a late step, so the large-n points barely move.
  The final-checkpoint cards are kept in `cards/core50/` (and `cards/trained/` at n = 950).
- **Eval core** (`derived_draws: core50`, `scripts/subset_eval.py`): `trained.npz`'s segments for the 50 core
  ligands plus every held-out-ligand segment, copied keyframe for keyframe. Every n trains on all 50, so held-out
  clade and trajectory are measured on the same landscapes at every n (κ is refit on the core's train segments). The
  figure reads `cards-best/core50/`, so its 4.9M / 950 point averages 50 landscapes, not the lattice figures' 100.
  Held-out ligand is all 50 non-training ligands (25 simple + 25 complex): the 35 ood_test ligands of
  `trained.npz` plus the 15 ood_val ligands (8 + 7), which nothing here selects on. Those are their own chain
  (`rule trellis_fetch_oodval`, pin `upstream-oodval.sha256`; `rule trellis_build_oodval` → `eval/oodval.npz`,
  content pin `derived-oodval.sha256`), appended by `add: [oodval]`, so `trained.npz` and the lattice figures'
  cards are untouched.
- **Trunk sizes** (`scaling.sizes`, head dim 64): m1 d128/L4 (0.85M), m5 d256/L6 (4.9M), m26 d512/L8 (25.7M), m86
  d768/L12 (86.0M). The μ head (d128/L2, 0.59M) is the same for every size; `init_from` requires matching geometry,
  so each size has its own bases. The figure draws `scaling.figure_sizes` (m1, m5, m26); m86 is a record (below).
- **86M, recorded but not drawn** (2026-10-18): its S cells are trained and carded like the others, but on held-out
  trajectory and ligand it is indistinguishable from 26M and 4.9M at n = 950, so it was dropped from the figure and
  from every later run (its long-budget runs were stopped). It is the one size with a clear held-out-clade
  (memorization) gain over 4.9M at n ≥ 476 (+0.1 nats). At n ≤ 100 it takes the earliest saved checkpoint (step
  1,000; 26M does at n = 50), so its true peak may be earlier. Best-validation checkpoints on core50 (50 held-out
  ligands), mean ± sd over seeds 0–2:

  | arm | metric | n = 50 | 100 | 200 | 476 | 950 |
  |---|---|---|---|---|---|---|
  | held-out trajectory | nonsyn IG | 0.46 ± 0.16 | 0.80 ± 0.01 | 0.78 ± 0.09 | 1.00 ± 0.00 | 1.01 ± 0.02 |
  | held-out trajectory | ρ | 0.436 ± 0.025 | 0.460 ± 0.007 | 0.511 ± 0.031 | 0.523 ± 0.009 | 0.548 ± 0.006 |
  | held-out ligand | nonsyn IG | 0.47 ± 0.21 | 0.86 ± 0.01 | 0.82 ± 0.08 | 1.04 ± 0.02 | 1.06 ± 0.01 |
  | held-out ligand | ρ | 0.413 ± 0.015 | 0.448 ± 0.007 | 0.503 ± 0.025 | 0.520 ± 0.009 | 0.546 ± 0.005 |
  | held-out clade | nonsyn IG | 1.83 ± 0.02 | 2.02 ± 0.02 | 1.98 ± 0.11 | 2.09 ± 0.01 | 1.88 ± 0.06 |
  | held-out clade | ρ | 0.740 ± 0.020 | 0.743 ± 0.012 | 0.750 ± 0.043 | 0.739 ± 0.005 | 0.710 ± 0.014 |
- **TF32** (`scaling.overrides: train.tf32=true`, manifold `0248110`): fp32 storage, TF32 matmuls, for every S and
  P arm, including the 4.9M cells. Those 4.9M / 950 fine-tunes rerun the λ figure's id94 λ = 0.4 arms and are also
  carded on `trained`, to compare.
- **Memory**: m86 at batch 2048 runs out of memory on a 40 GB A100 (fp32; both streams' graphs live), so it trains
  at batch 1024 × 2 gradient accumulation, the same effective batch (the MLM batch is drawn per micro-step).
- **Learning rate** (`exp: P`, `scripts/lr_pilot.py`): `optim.lr` is the only trunk rate (`backbone_lr` does
  nothing for kind=small). Per size, an MLM base on all 950 ligands, seed 0, at ×{½, 1, 2} around the width-scaled
  2.83e-3·256/d. Rule, fixed beforehand: the best final validation nonsyn info gain (`card_curve.jsonl`
  `test_nonsyn_ig`, the training ligands' held-out rows; never the eval arms); within 0.01 nats of the best, the
  rate nearest ×1 wins; a best at the grid edge takes one more rate beyond it (×¼ runs were started early, while ×½
  led mid-run). The fine-tune uses its base's rate, at every n.

  | size | ×¼ | ×½ | ×1 | ×2 | lr (×) |
  |---|---|---|---|---|---|
  | m1 | — | 0.4523 | **0.4525** | 0.3706 | 5.66e-3 (×1) |
  | m5 | — | 0.4846 | **0.4849** | 0.4342 | 2.83e-3 (×1, the lattice recipe) |
  | m26 | 0.2376 | **0.3003** | 0.1872 | 0.2307 | 7.07e-4 (×½; edge, so ×¼ joined) |
  | m86 | — | 0.3153 | **0.4553** | 0.4056 | 9.43e-4 (×1) |

  Final validation nonsyn info gain (nats), seed 0. The pilot bases show the same validation plateau (~0.2 nats) as
  the lattice sweep's from-scratch runs: m1 and m5 leave it by step ~2,000–2,500 at every rate, m86 by ~3,000 at ×1
  and ×2. m26 is the outlier: ×1 never left it in 5,003 steps, ×½ left at ~3,500 and ×¼ at ~4,500. So the escape is
  rate- and seed-dependent rather than monotone in size, and the S bases (3 seeds per cell) are checked for it
  (their `card_curve.jsonl`); each fine-tune trains the trunk 5,003 more steps.
- **Long-budget control** (`exp: L` at n = 950, `curve: true`): at n ≥ 476 (and n = 200 for 4.9M, 26M and 86M)
  every 1× fine-tune's best checkpoint was its last, validation still rising 0.02–0.10 nats per 1,000 steps. The
  control reran n = 950 for the three figure sizes × 3 seeds at 3× the steps per stage (`steps: 15009`, 3 epochs,
  every 1,000-step checkpoint kept) and carded every fine-tune checkpoint on core50 (`heldout_curve.py` →
  `data/curves/core50/`). The LR is constant, so a long run's prefix is a shorter run (the long bases' validation
  over the first 5,000 steps reproduces the 1× bases' exactly): the best-validation rule within 5,000 / 15,000
  fine-tune steps reads out the budgets. Nonsyn info gain on trajectory / ligand / clade, mean over seeds:

  | trunk | 1× base, 1× fine-tune | 3× base, ≤5k fine-tune | 3× base, 3× fine-tune |
  |---|---|---|---|
  | 0.85M | 0.94 / 0.99 / 1.46 | 0.97 / 1.00 / 1.55 | 0.96 / 0.99 / 1.62 |
  | 4.9M | 1.00 / 1.05 / 1.78 | 1.09 / 1.12 / 1.90 | 1.11 / 1.14 / 1.98 |
  | 26M | 0.99 / 1.05 / 1.79 | 1.12 / 1.15 / 2.07 | 1.13 / 1.16 / 2.16 |

  The rule fixed beforehand (compute-limited if any size gains > ~2 seed sd on trajectory or ligand, or the size
  order changes) tripped on both counts: 4.9M +0.11 / +0.09, and the order became 26M ≥ 4.9M > 0.85M (Spearman 0.589 /
  0.566 / 0.533). Most of the gain is the MLM base (validation 0.52 → 0.82 for 4.9M, 0.40 → 0.84 for 26M, still
  rising at 15k); 0.85M does not gain on trajectory / ligand (capacity) but recovers on clade (+0.16: part of the
  clade decline with n was fixed-step dilution). With a constant LR, two long fine-tunes went unstable (0.85M s0:
  NaN from step 6,500; 4.9M s0: collapses at 5k and 14k); early stopping takes their pre-collapse checkpoints.
- **The figure: the long-budget sweep** (`exp: L`, `scaling.figure_exp: L`, `rule trellis_long`): every cell trains
  up to 15,009 steps per stage with early stopping by validation on both stages: each fine-tune starts from its
  base's best-validation checkpoint (`init_select: best` → `data/weights-best/<base>`) and is scored at its own. The
  n = 950 control arms are its n = 950 cells (they started from the final base, which is the best-validation one for
  8/9 seeds, the ninth 0.01 nats off). The 1× S sweep stays as the record below.
- **Checkpoint agreement** (diagnostic, not selection; every checkpoint carded on core50): on info gain each arm's
  own best checkpoint matches the validation pick in 40 / 81 run-arm pairs of the 1× sweep at n ≤ 200, and the pick
  costs at most 0.04 nats (mostly < 0.02; held-out ligand peaks a checkpoint or two earlier); for the n = 950 long
  runs it costs ≤ 0.045. Spearman keeps improving after info gain peaks, so at n ≤ 100 the info-gain pick costs the
  larger trunks up to ~0.06 ρ (26M n = 100 trajectory: 0.462 at the pick vs ~0.53 at its own Spearman-best).
  Selection stays on info gain, pre-registered: it scores the whole predicted distribution, overconfidence included.
- **Throughput** (A100-SXM4 40 GB, TF32, one arm per GPU, per 5,003-step stage): m1 ≈ 11 min, m5 ≈ 13 min, m26 ≈
  30 min, m86 ≈ 70 min (1.3 it/s at 1024 × 2), including the along-run validation every 500 steps.

### Scaling results: the 1× sweep (5,003 steps per stage; the record, not the figure)

Best-validation checkpoints on core50 (50 landscapes for clade / trajectory, 50 held-out ligands), nonsyn info gain
and nonsyn Spearman, mean ± sd over seeds 0–2. Oracle nonsyn info gain (the exact next-substitution distribution):
clade 2.66, trajectory 2.34, ligand 2.43.

| arm | metric | trunk | n = 50 | 100 | 200 | 476 | 950 |
|---|---|---|---|---|---|---|---|
| trajectory | info gain | 0.85M | 0.62 ± 0.07 | 0.75 ± 0.02 | 0.75 ± 0.05 | 0.83 ± 0.01 | 0.94 ± 0.02 |
| trajectory | info gain | 4.9M | 0.64 ± 0.04 | 0.76 ± 0.09 | 0.84 ± 0.06 | 0.91 ± 0.06 | 1.00 ± 0.02 |
| trajectory | info gain | 26M | 0.47 ± 0.12 | 0.80 ± 0.00 | 0.87 ± 0.03 | 0.95 ± 0.03 | 0.99 ± 0.04 |
| trajectory | ρ | 0.85M | 0.403 ± 0.015 | 0.445 ± 0.006 | 0.452 ± 0.005 | 0.495 ± 0.003 | 0.532 ± 0.007 |
| trajectory | ρ | 4.9M | 0.423 ± 0.017 | 0.481 ± 0.008 | 0.484 ± 0.012 | 0.498 ± 0.010 | 0.550 ± 0.004 |
| trajectory | ρ | 26M | 0.448 ± 0.004 | 0.462 ± 0.019 | 0.507 ± 0.016 | 0.509 ± 0.013 | 0.540 ± 0.010 |
| ligand | info gain | 0.85M | 0.70 ± 0.04 | 0.78 ± 0.01 | 0.79 ± 0.04 | 0.87 ± 0.05 | 0.99 ± 0.03 |
| ligand | info gain | 4.9M | 0.70 ± 0.02 | 0.80 ± 0.05 | 0.86 ± 0.07 | 0.92 ± 0.03 | 1.05 ± 0.03 |
| ligand | info gain | 26M | 0.46 ± 0.16 | 0.84 ± 0.01 | 0.87 ± 0.06 | 0.97 ± 0.04 | 1.05 ± 0.05 |
| ligand | ρ | 0.85M | 0.388 ± 0.015 | 0.439 ± 0.006 | 0.447 ± 0.003 | 0.494 ± 0.005 | 0.535 ± 0.006 |
| ligand | ρ | 4.9M | 0.408 ± 0.014 | 0.470 ± 0.009 | 0.478 ± 0.011 | 0.497 ± 0.011 | 0.550 ± 0.004 |
| ligand | ρ | 26M | 0.417 ± 0.007 | 0.451 ± 0.018 | 0.498 ± 0.014 | 0.506 ± 0.013 | 0.539 ± 0.008 |
| clade | info gain | 0.85M | 1.90 ± 0.02 | 1.92 ± 0.02 | 1.82 ± 0.02 | 1.62 ± 0.07 | 1.46 ± 0.05 |
| clade | info gain | 4.9M | 1.94 ± 0.02 | 1.99 ± 0.04 | 2.03 ± 0.04 | 1.93 ± 0.06 | 1.78 ± 0.07 |
| clade | info gain | 26M | 1.90 ± 0.05 | 2.02 ± 0.01 | 2.08 ± 0.05 | 1.99 ± 0.06 | 1.79 ± 0.16 |
| clade | ρ | 0.85M | 0.712 ± 0.007 | 0.720 ± 0.005 | 0.676 ± 0.014 | 0.628 ± 0.020 | 0.612 ± 0.013 |
| clade | ρ | 4.9M | 0.729 ± 0.009 | 0.758 ± 0.012 | 0.744 ± 0.010 | 0.695 ± 0.019 | 0.690 ± 0.013 |
| clade | ρ | 26M | 0.743 ± 0.005 | 0.743 ± 0.017 | 0.748 ± 0.027 | 0.699 ± 0.029 | 0.678 ± 0.037 |

- **Held-out trajectory and ligand are data-limited.** Both rise with n at every size (4.9M: about +0.06–0.09
  nats per doubling, no flattening at 950), and at n = 950 the sizes converge (0.94 / 1.00 / 0.99 on trajectory,
  86M 1.01) at ~43% of the oracle. A bigger trunk helps a little at n = 100–476 (26M ≥ 4.9M by about a seed sd)
  and not at 950.
- **Held-out clade tracks the fit to the training trees.** It falls with n beyond 100–200 at every size, in step
  with the card's own `train_phylo` arm (the core ligands' training-tree branches): fixed steps spread updates over
  more ligands, and 0.85M falls furthest (capacity, or lower sample efficiency; the long-budget control separates
  them). Independent trajectories, trained-on or held out, show almost no size effect, so what larger trunks hold
  is lineage-specific context. The best clade cells reach ~78% of the oracle.
- **Small n overfits at fixed steps** (19 passes at n = 50). Best checkpoints (`best-checkpoints.tsv`): 0.85M at
  steps 1k–4k for n ≤ 200; 4.9M 1k at n = 50, 3k–4k at 100; 26M 1k at n = 50, 1k–2k at 100; every other cell takes
  its last checkpoint (5k), still improving. Large trunks at n = 50 take the earliest saved checkpoint, so their
  true peak may be earlier and those points are lower bounds. Final checkpoints at n = 50 score −3.4 (4.9M) and
  −18 to −21 nats (26M, 86M) on trajectory / ligand info gain; Spearman drops for the large trunks too (26M
  trajectory 0.45 → 0.34) but not for 4.9M (0.42 best, 0.46 final), which ranks well while badly overconfident.
- **Plateau.** Every S base leaves the MLM validation plateau (first eval above 0.3 nats: median step 1,500 / 2,500
  / 3,500 for 0.85M / 4.9M / 26M) except one 86M base (n = 950, seed 1; its fine-tune matches the other seeds).
- **TF32 check** (`cards/trained/`): the 4.9M / n = 950 S fine-tunes (TF32, final checkpoint) against the λ
  figure's fp32 id94 λ = 0.4 arms, clade / trajectory / ligand: info gain 1.784 / 1.023 / 1.055 vs 1.793 / 1.033 /
  1.043, ρ 0.677 / 0.542 / 0.544 vs 0.680 / 0.548 / 0.552, all within one seed sd.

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

**GPU host.** Install manifold at `config.yaml: trellis.manifold_ref` (`uv sync --extra esmc --python 3.11` plus
`uv pip install httpx`). Copy in `trellis/data/{corpus,mlm,tables,eval}` and the bases (`trellis/data/weights/mlm-*`),
keeping mtimes, then:

```
bash trellis/scripts/adopt_prepared.sh
NGPU=8 GPU_SLOTS=1 snakemake trellis_cards --resources gpu=8 -j 12 --configfile config.yaml <host overlay>
```

The host overlay sets `trellis.{manifold_python,manifold_bin,prep_python}` and `trellis.train_exps: [B, C]`. With
that, only the fine-tunes train. Every other arm takes the fetch path, which keeps weights already on the host, so the
copied bases are adopted (otherwise they are fetched from S3 by their pin).

Throughput:
- One arm per GPU runs at about 4 it/s on an A100-SXM4 in fp32 (about 21 min per arm); two arms on one GPU split
  it.
- The 72 fine-tunes took about 4 h on 8×A100 in two passes: B, then C once λ\* was set.
- Re-training the 36 bases too (no `train_exps`, the default) adds about 1.7 h.

Then, on the laptop:

```
rsync -a HOST:nsp/trellis/data/cards/ trellis/data/cards/ && bash trellis/scripts/promote_cards.sh
# scaling: also rsync data/cards-best/ and data/weights-best/ (select.json) before promoting
source environment_pegasus.sh && snakemake trellis_publish_weights --config retrain=false   # after syncing weights back
```

What is published (`s3://pegasus-model-weights/next-step-prediction/trellis/`, pinned in `model.pin.yaml`): the
lattice arms' final checkpoints at `<run>/`, and the scaling figure's models, each exp-L fine-tune's best-validation
checkpoint plus the base checkpoint it started from: 45 fine-tunes and 36 bases at `best/<run>/` (with `select.json`),
and the 9 n = 950 bases (final checkpoints) at `<run>/`, about 3.9 GB. The 1× S sweep and the other L checkpoints
stay local. `retrain=false` fetches and verifies them (rules `trellis_fetch_weights`, `trellis_fetch_best_weights`).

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

A third finding, on 2026-10-17, changed the recipe to base-then-fine-tune.

- **From-scratch co-training escapes a plateau at random.** Every run reaches a validation info gain of about 1.12
  nats within 500 steps. Some then take off at a seed-dependent step (1,500–4,500), and others never do within the
  one epoch:

  | arms (from scratch) | escaped |
  |---|---|
  | pure MLM | 35/36 |
  | co-train λ = 0.3 | 4/5 |
  | λ = 0.4–0.6 | 1/3 |
  | λ ≥ 0.8 | 0/6 |

  So the from-scratch λ figure mixed escaped seeds (held-out-clade nonsyn info gain 1.1–1.5) with stuck ones (about
  0.84).
- **Why contour didn't show it.** Under contour's 100 × 8 regime both co-train seeds escape early (about step 700,
  during the second pass over the same trees). Contour's confounded draw would have hidden the difference anyway.
- **The budget test** (7 runs) fine-tuned the same recipe from converged MLM bases:
  - Seed sd of held-out-clade nonsyn info gain fell from 0.26 to 0.035 (λ = 0.3, 3 seeds).
  - The seed and the λ values that never escaped from scratch were above the plateau from step 500.
  - Every λ beat its from-scratch counterpart.
  - At matched compute, continued MLM gained almost nothing on held-out trajectory or ligand; the substitution
    objective drives the gains.

## Deviations from contour's recipe

- λ is set directly. Contour resolved λ from a gradient-norm ratio r at init, so a nominal r gave a seed-dependent λ.
- The model is the final checkpoint. Contour picked the best validation information gain every 200 steps, which for
  pure-MLM arms selects early, noisy checkpoints.
- Training is one epoch over 950 ligands rather than 8 epochs over 100.
- The λ > 0 arms are fine-tunes of MLM bases (one more epoch) rather than trained from scratch, and the λ figure's
  λ = 0 point is continued MLM at the same compute.
- manifold's HF Trainer draws shuffled epochs; contour drew each batch independently.
