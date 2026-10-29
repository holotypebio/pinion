# Trellis: lattice-protein next-substitution analysis

The data behind the manuscript's three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`), its
scaling figure (`#fig:scaling`) and its climb figure (`#fig:climb`, the λ\* model followed along lineages as they climb
to a fitness peak). Amino-acid trunks are trained on the trellis-v2 lattice-protein corpus with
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
`notes/2026-10-17-trellis-lattice-port.md`, `notes/2026-10-19-trellis-scaling-experiments.md` and
`notes/2026-10-19-trellis-fitness-climb.md`.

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
  build_climb_set.py        # the climb eval set: keyframes along lineages        (rule trellis_build_climb)
  climb_score.py            # a model on the climb set, per candidate             (rule trellis_climb_score)
  climb_summary.py          # truth vs model per arm and step                    (rule trellis_climb_summary)
  entrenchment.py           # substitutions followed along the climb walks: folds / score / run
                            #   (rules trellis_entrenchment_folds, _score, trellis_entrenchment)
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
  climb-summary.json        # the climb figure's seam (promoted by hand from data/climb/summary.json)
  entrenchment.json         # the entrenchment figure's seam (promoted by hand from data/entrenchment/summary.json)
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

## The climb figure (`climb` in sweep.yaml)

How do the model's fitness predictions track the truth as a lineage climbs from a random sequence to a fitness peak
and then stays there? Every trellis-v2 lineage starts from a random sense sequence (fitness ≥ 0) and takes 100
single-nucleotide substitutions; most of the climb is done within 30–50. Step t is the t-th substitution: the walk's
frame index, or a tree branch's depth below the root. No training: `climb.models` (the λ\* = 0.4 id94 fine-tunes of
the λ figure, 3 seeds) are scored on a new eval set (`rule trellis_build_climb` → `eval/climb.npz`).

- **Arms, balanced.** Each of the 50 held-out ligands (35 ood_test + 15 ood_val) is matched by one training ligand of
  the same family and Ne (a seeded draw from all 950), so every arm has 25 simple + 25 complex ligands and the same
  Ne histogram (the true γ scales with Ne, and the model cannot see Ne). Per ligand and step, `per_step` (8)
  lineages:
  - *held-out clade*: the tree's held-out-clade branches at depth t, up to 8 (thin over the first steps: clades are
    subtrees);
  - *held-out trajectory*: 8 held-out walks of each matched training ligand;
  - *held-out ligand*: 8 walks of each held-out ligand.

  A row is a keyframe: the lineage's sequence before step t, with all 162 of its single-nucleotide neighbors folded.
- **Expected over the next substitution.** γ and information gain describe the step's nonsynonymous substitution.
  Each keyframe contributes its exact next-substitution distribution P (the law the lineages were simulated under),
  not only the substitution its lineage took, which on the plateau is synonymous ~75% of the time.
  - A keyframe x weighs w(x) = P(the next substitution is nonsynonymous | x).
  - The mean is Σ_x Σ_y P(y | x)·v(y) / Σ_x w(x), over the step's keyframes x and their nonsynonymous candidates y.
  - The median is the weighted median of those (x, y) values, with weights P(y | x).

  This is the quantity the realized nonsynonymous substitutions estimate, without the noise of which substitution
  happened. A lineage whose step was synonymous still counts, through its keyframe.
  - **Noise:** on the plateau, the step-to-step jitter of the information-gain lines falls from 0.11–0.15 nats
    (realized substitutions of the same keyframes) to 0.02–0.03. Jitter is the sd around a 5-step moving average,
    steps 41–98, of the 3-seed lines.
  - **Weights:** they are even. On the plateau they are worth ~260 of the 400 keyframes per step on walks (~240 of
    ~360 on held-out clade), against a median of ~80–90 realized nonsynonymous substitutions.
  - **Not all mutations:** each candidate is weighted by its chance of fixing next, so this is not the mean over all
    possible mutations, whose deleterious tail never fixes.
- **Truth** (the figure's *oracle* line), from every candidate folded:
  - a candidate's fixation relative to a neutral change, r = Ne·P_fix(Δg), under the v2 law (haploid; neutral
    dN/dS is 1);
  - the **φ-equivalent γ**, the γ with φ(γ) = γ/(1 − e^{−γ}) = r. This equals 2·Ne·Δg under weak selection and
    saturates near Ne for strong beneficial steps, as fixation does;
  - the **expected dN/dS** ω(x) = Σ_NS q·r / Σ_NS q;
  - the **oracle's information gain**: the exact distribution, renormalized over the nonsynonymous pool.
- **Model:** γ = κ·ℓ with each seed's κ from its committed trained-draw card, μ from its own μ head;
  ω(x) = Σ_NS μ·φ(γ) / Σ_NS μ. Information gain is as the card's `info_gain_ns`, for every nonsynonymous candidate
  (`climb_score.py`). Its expected information gain is the oracle's minus the KL divergence of its nonsynonymous
  distribution from the exact one, so the gap between the lines is that KL.
- **Per arm and step** (`climb_summary.py`), the mean or median of:
  - γ of the step's nonsynonymous substitutions (expected, as above);
  - ω(x) over the step's keyframes;
  - the information gain of the step's nonsynonymous substitutions (expected).

  Model values are the mean ± sd over seeds. The summary also records the keyframes and ligands per step and the
  expected 2·Ne·Δg. It adds two checks on the realized substitutions:
  - the empirical synonymous-clock dN/dS;
  - `ig_realized`: the mean information gain of the step's `n_ns` realized nonsynonymous substitutions (oracle and
    model), which the expected lines should match within sampling noise.

  The figure shows one arm at a time and draws a step when at least `min_ligands` ligands contribute.
- **Cost:** on 60 CPU cores at ~7.5 core-s per keyframe (the fold cache is resumable), the 112,129 keyframes take
  ~4 h to fold and assemble (3 min with the folds cached). Scoring then takes ~3 min per model on 20 CPU threads.

### Climb results

Means over each step range of the per-step values; model values are the mean of 3 seeds (seed sd: median 0.08 for
γ, 0.004 for dN/dS, 0.03 nats for information gain). Held-out clades start at step 5, and steps 5–7 (fewer than 25
ligands) are not drawn. Differences between arms below are ± 1 s.e., clustered by matched ligand pair.

| arm | steps | γ oracle | γ model | dN/dS oracle | dN/dS model | IG oracle | IG model |
|---|---|---|---|---|---|---|---|
| held-out clade | 8–10 | 24.9 | 3.3 | 4.32 | 1.35 | 2.04 | 1.04 |
| | 11–30 | 17.1 | 3.1 | 1.53 | 0.72 | 2.44 | 1.43 |
| | 31–100 | 4.7 | 0.4 | 0.17 | 0.15 | 2.72 | 1.91 |
| held-out trajectory | 1–10 | 22.8 | 1.9 | 5.96 | 1.58 | 1.75 | 0.52 |
| | 11–30 | 16.8 | 1.6 | 1.57 | 0.71 | 2.45 | 1.05 |
| | 31–100 | 4.4 | −0.4 | 0.16 | 0.19 | 2.77 | 1.43 |
| held-out ligand | 1–10 | 23.0 | 1.7 | 6.02 | 1.57 | 1.71 | 0.45 |
| | 11–30 | 17.6 | 1.7 | 1.72 | 0.80 | 2.42 | 0.98 |
| | 31–100 | 4.7 | −0.4 | 0.17 | 0.22 | 2.70 | 1.25 |

- **Balance.** Every arm has 25 simple + 25 complex ligands with the same Ne values (mean 30.1). The walk arms have
  400 keyframes per step. Held-out clade has up to 8 per ligand: 103–400 per drawn step, median 353.
- **γ.** The oracle's γ of nonsynonymous substitutions falls from ~23–25 to ~4.5 on the plateau. The model's is
  compressed throughout: 1.6–3.3 through step 30 and about 0 (−0.4 to 0.4) on the plateau.
- **Expected dN/dS.** The oracle's falls from ~6 to ~0.16 and crosses 1 at steps 23–25. The model's starts at ~1.6,
  crosses 1 at steps 15–16, and levels off slightly high on walks (0.19–0.22).
- **Information gain.**
  - On walks, the oracle rises from ~1.7 nats to a peak of 2.8–2.9 at steps 42–48, then eases to 2.6–2.7 by step
    100. The model rises from ~0.5 to 1.25–1.45 on the plateau.
  - The gap (the mean KL from the exact distribution) is 1.2–1.5 nats on walks.
  - Held-out clades are closest, with a gap of 0.8–1.0. From step 11 their gap is 0.4–0.5 nats below held-out
    trajectory's (± 0.05), on the same training ligands, while the oracle doesn't differ (−0.05 to 0.00, ± 0.04–0.06).
- **Unseen landscapes.**
  - Held-out ligands cost the model information gain against held-out trajectory: 0.07–0.08 nats through step 30
    (± 0.04), and 0.18 ± 0.05 on the plateau.
  - Part of that is the landscapes themselves: the oracle's is 0.03–0.07 nats lower there (± 0.03–0.10).
  - So the gap grows by 0.03–0.04 nats through step 30 (± 0.02–0.03).
  - On the plateau it grows by 0.12 ± 0.07 here, but by 0.00 ± 0.06 with up to ~40 more walks per ligand (the
    superseded top-up, in the notes). Eight walks per ligand don't resolve it (*Checks*).
- **Checks.**
  - On the same keyframes, the realized nonsynonymous substitutions' mean information gain (`ig_realized`) matches
    the expected lines within sampling noise. Per step range it agrees to within 0.021 nats for the oracle and 0.027
    for the model, except held-out clade's thin first steps (8–10), at 0.055.
  - Walks add ~0.024 nats of s.e. to an arm's plateau mean at 8 per ligand, against 0.035–0.078 from the 50
    ligands; the s.e. above include both.
  - Held-out ligand's 8 walks per ligand are an atypical draw. From sequences alone, their plateau nonsynonymous
    share is 0.261, against 0.268 over all 1,000 walks per ligand.
  - The empirical synonymous-clock dN/dS matches its own expectation. Because it pools fixations, it weights each
    sequence by 1/(ω(x) + S/N), where S/N is the ratio of synonymous to nonsynonymous mutational opportunity. It
    therefore runs below the mean expected dN/dS early in the climb (held-out trajectory, steps 1–10: 4.0 vs 6.0).

## The entrenchment figure (`entrenchment` in sweep.yaml)

What happens to a substitution after it fixes? Under epistasis a residue's standing changes as the rest of the
protein evolves: reverting can grow more deleterious as the background adapts to the new residue (entrenchment), and
the substitution itself may have needed the background it arrived on (contingency). This is the rbcL design
(`rubisco/scripts/entrenchment.py`) on the climb set's lattice walks, where the oracle gives the truth. The figure
component, `viz/entrenchment/`, is shared with rubisco.

- **Walks.** The climb set's 800 whole walks: 8 per ligand, the 50 matched training ligands' held-out walks
  (*held-out trajectory*) and the 50 held-out ligands' walks (*held-out ligand*). Frames F₀…F₉₉ are the keyframes of
  steps 1–100.
- **Focal substitution:** every nonsynonymous step t ≤ 99, P = F_{t−1} → C = F_t at site i, a → b. Its phase is
  *plateau* if it arrives at step `plateau_from` (31) or later, else *climb* (a figure toggle).
- **Divergence k:** the other 17 sites at which a frame differs from C (descendants and the next change) or from P
  (ancestors).
- **Selection** at frame x, site i, resident r → v: the oracle's log φ(γ) = log Ne·P_fix(g(x[i←v]) − g(x)) under
  the v2 law (the climb figure's φ-equivalent γ); the model's γ = κ·(logp_x,i(v) − logp_x,i(r)), the card's
  readout at the amino-acid level. Mutation weights: the oracle's are the ligand's q, the model's its μ head. The
  model is `climb.models` (the three λ\* fine-tunes), their mean.

Three panels:

1. **Rates around the substitution** (log fold change from arrival, selection only). Descendants (later frames up to
   the next amino-acid change at i): the reversion, log φ(γ_D(b→a)) − log φ(γ_C(b→a)), and the onward rate,
   log Σ μ_C·φ(γ_D(b→v)) − (the same at C) over the routes v ≠ a one nucleotide from C's codon (μ held at arrival).
   Ancestors (earlier frames before P that still carry a): the substitution itself and the other alternatives, the
   mirror forms from P. Each substitution counts once per divergence bin (its frames averaged first); a bin's value is
   the **median** over substitutions (some reversions turn effectively lethal, so means follow the tail).
2. **Reversion share of the next change.** At the next amino-acid change at i (from X = the frame before it):
   observed is whether it returns to a; expected is a's share of X's one-nucleotide nonsynonymous moves at i,
   ∝ μ_X·φ(γ), with selection from X (current background; the oracle's is the exact law, which observed estimates)
   or from C (frozen at arrival), and mutation only. A walk is one lineage, so a substitution has at most one next
   change: current − frozen on the same events is the change along the lineage.
3. **Forward vs reverse.** Every nonsynonymous step's γ_P(a→b) against γ_C(b→a). The oracle's Δg is exactly
   antisymmetric; the model has no such constraint.

Intervals resample ligands (1,000 draws). The pipeline (`scripts/entrenchment.py`):

- `folds` (prep env, rule `trellis_entrenchment_folds`): the proteins the analysis reads beyond the climb set's
  folds, found by running the analysis walk itself: the 31,889 distinct walk proteins and 142,367 mutants that are
  not one-nucleotide neighbours of their frame (3.9% of what it reads), plus 2,000 neighbours as a check. ~20 min on
  8 laptop cores, cached per ligand.
- `score` (manifold env, rule `trellis_entrenchment_score`): each model's full log-softmax and μ-head u at every walk
  frame, ~1 min per model on CPU.
- `run` (numpy, rule `trellis_entrenchment`): the summary, after hard anchors. The model's γ and information gain
  at every walk candidate must equal the climb scores'; the oracle's fitness chain g(F_f) + Δg = g(F_{f+1}) and
  the re-folded neighbours must agree with the climb set's Δg; the climb set's p_true must be the v2 law on its Δg.

### Entrenchment results

Plateau arrivals, both held-out arms pooled (14,128 focal substitutions, 7,508 next changes at the site): medians with
ligand-cluster 95% intervals. The two arms agree within their intervals; the figure shows each.

**Descendants** (change in log rate since arrival; *specific* = reversion − onward, per frame):

| differences | n | oracle reversion | model reversion | oracle onward | model onward | oracle specific | model specific |
|---|---|---|---|---|---|---|---|
| 1 | 10,972 | −0.04 [−0.06, −0.03] | −0.04 [−0.04, −0.03] | −0.00 | −0.02 | −0.03 | −0.01 |
| 2 | 8,572 | −0.17 [−0.24, −0.11] | −0.09 [−0.10, −0.07] | −0.02 | −0.06 | −0.12 | −0.02 |
| 3–4 | 6,624 | −0.40 [−0.62, −0.27] | −0.19 [−0.22, −0.16] | −0.04 | −0.13 | −0.29 | −0.06 |
| 5–8 | 3,707 | −0.86 [−1.30, −0.51] | −0.41 [−0.49, −0.35] | −0.07 | −0.29 | −0.56 [−0.84, −0.36] | −0.12 [−0.14, −0.09] |
| 9+ | 641 | −1.46 [−2.50, −0.68] | −0.84 [−1.04, −0.73] | −0.32 | −0.62 | −1.15 | −0.22 |

**Ancestors** (the substitution itself and the other alternatives in older backgrounds):

| differences | n | oracle substitution | model substitution | oracle alternatives | model alternatives | oracle specific | model specific |
|---|---|---|---|---|---|---|---|
| 1 | 11,695 | −0.02 | −0.00 | −0.01 | +0.02 | −0.00 | −0.02 |
| 2 | 10,020 | −0.10 | +0.00 | −0.07 | +0.04 | −0.03 | −0.04 |
| 3–4 | 8,728 | −0.32 [−0.40, −0.24] | +0.01 | −0.22 | +0.09 | −0.09 | −0.08 |
| 5–8 | 6,873 | −1.13 [−1.43, −0.93] | +0.07 | −0.66 | +0.32 | −0.41 | −0.24 |
| 9+ | 4,414 | −5.24 [−6.12, −4.39] | +0.33 | −1.44 | +1.07 | −2.85 | −0.64 |

**Reversion share of the next change** (current − frozen with intervals):

| differences | events | observed | oracle current | oracle frozen | model current | model frozen | mutation only | oracle current − frozen | model current − frozen |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2,486 | 0.409 | 0.412 | 0.412 | 0.384 | 0.384 | 0.284 | 0 | 0 |
| 1 | 1,604 | 0.408 | 0.402 | 0.418 | 0.375 | 0.378 | 0.278 | −0.015 [−0.022, −0.010] | −0.003 [−0.006, −0.000] |
| 2 | 1,096 | 0.377 | 0.369 | 0.389 | 0.346 | 0.355 | 0.266 | −0.020 [−0.032, −0.009] | −0.009 [−0.014, −0.003] |
| 3–4 | 1,299 | 0.357 | 0.376 | 0.417 | 0.350 | 0.366 | 0.261 | −0.041 [−0.055, −0.028] | −0.015 [−0.021, −0.009] |
| 5–8 | 909 | 0.337 | 0.340 | 0.395 | 0.323 | 0.345 | 0.252 | −0.055 [−0.078, −0.037] | −0.022 [−0.031, −0.013] |
| 9+ | 114 | 0.298 | 0.335 | 0.398 | 0.319 | 0.357 | 0.260 | −0.064 [−0.128, −0.006] | −0.038 [−0.067, −0.016] |

- **Entrenchment is real here, and the share test sees it.** Reverting grows steadily less likely as the background
  moves on: the oracle's reversion rate falls by a median 0.86 log units by 5–8 differences (a third to half of the
  other 17 sites), and nearly all of that is specific to the reversion (onward −0.07). The observed reversion share
  falls from 0.41 to 0.34 while the oracle frozen at arrival stays at ~0.40: the decline is a change along each
  lineage (current − frozen −0.055 at 5–8), not a change in which substitutions persist.
- **Contingency too.** In older ancestors the substitution was less favorable (−1.13 at 5–8, −5.2 at 9+), more so
  than the other alternatives at the site (specific −0.41, −2.85).
- **The model sees part of it.** Its reversion falls about half as far (−0.41 at 5–8), but mostly through a generic
  decline that it applies to every change at the site (onward −0.29; specific −0.12 against the oracle's −0.56). Its
  current − frozen share gap is about 40% of the oracle's (−0.022 at 5–8). In ancestors it reads older backgrounds as
  more open to every change (alternatives +0.32 at 5–8) and keeps only part of the specific contingency (−0.24 vs
  −0.41). Seed sd is ≤ 0.04 on the reversion and ≤ 0.008 on the share gap through 5–8.
- **Forward vs reverse.** The oracle's Δg is exactly antisymmetric (its φ-equivalent γ is +2.44 forward, −2.56
  reverse at the median). The model has no rubisco-like asymmetry: forward and reverse are both positive on 0.5% of
  plateau steps (rubisco: 81%). Its own bias favours the residue a sequence carries: median forward −0.29, reverse
  −1.99 (sum −1.99, −1.9 to −2.1 across seeds).
- **Climb arrivals** (steps 1–30, 18,086 substitutions) are a different regime. The oracle's reversion falls fast
  over the first few differences (−1.05 at 2, −1.25 at 3–4), then recovers and turns positive at 9+ (+2.1): once the
  lineage has climbed, many early adaptive residues lose their standing. The reversion share rises with divergence
  (0.04 → 0.15), with current above frozen at 9+ (+0.025). The model misses the recovery (reversion −2.0 at 9+). Its
  forward and reverse γ are both positive on 15% of climb steps.
- **Checks.** The model's γ and nonsynonymous information gain at every walk candidate match the climb scores to
  3e-4 (the same trunk, κ and μ head, scored on another machine). The oracle's fitness chain along every walk and the
  2,000 re-folded neighbours agree with the climb set's Δg to 2e-6, and the climb set's p_true is the v2 law on its Δg
  exactly. Observed shares fall within their intervals around the oracle's current expectation in every bin.
- **Cost:** folds ~20 min on 8 laptop cores (cached per ligand), scores ~1 min per model, summary ~70 s.

**Reproduce** (laptop; `build_climb_set.py` is newer than the adopted `climb.npz`, so restrict the rules; the
manifold env on a laptop without one: `trellis.manifold_python: "env PYTHONPATH=../manifold/src python"`):

```
snakemake trellis/data/entrenchment/summary.json -j 8 --allowed-rules trellis_entrenchment_folds \
    trellis_entrenchment_score trellis_entrenchment
cp trellis/data/entrenchment/summary.json trellis/source-data/entrenchment.json    # promote the seam
snakemake trellis_entrenchment_fig
```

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
snakemake            # viz/metrics/data/{thinning,lambda,interaction,scaling,climb}.json + viz/metrics/meta.json
```

**Data prep (CPU).** Needs `trellis-protein` at `ca3c480` (+ numba, zstandard), AWS credentials, and roughly 1.5 h
of folding on 60 cores:

```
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
snakemake trellis_publish_weights --config retrain=false
```

From the pinned weights instead of training: `snakemake trellis_cards trellis_scaling --config retrain=false`.

**The climb figure (CPU host).** It needs the upstream mirror (the fetch rules only verify objects already present)
and the three `climb.models` weights (pinned on S3; pre-placed copies, `model.safetensors` + `config.json`, are kept).
The host overlay sets `trellis.{prep_python, manifold_python, cores}` and, to share folds across checkouts,
`trellis.climb_folds`:

```
AWS_CLI=false snakemake trellis_climb -j 60 --config retrain=false --configfile config.yaml <host overlay>
cp trellis/data/climb/summary.json trellis/source-data/climb-summary.json    # on the laptop: promote the seam
```

## Validation

The port was checked against contour on 2026-10-16, using contour's 100-ligand × 8-epoch regime and its caches on
the training host: the substitution tables and all nine thinned MLM streams byte-identical; eval keyframes and
folded Δg bit-identical across 288 segments; contour's checkpoints, converted, reproduced their committed cards to 1e-7; and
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
