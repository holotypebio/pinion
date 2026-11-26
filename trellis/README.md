# Trellis: lattice-protein next-substitution analysis

The data behind the manuscript's three lattice figures (`#fig:thinning`, `#fig:lambda`, `#fig:interaction`), its
scaling figure (`#fig:scaling`) and its climb figure (`#fig:climb`, the λ\* model followed along lineages as they climb
to a fitness peak). Amino-acid trunks are trained on the trellis-v2 lattice-protein corpus with
[`manifold`](https://github.com/holotypebio/manifold) `train-card` (`model.kind: small`, branch `trellis-qknorm`)
in two stages. First, MLM bases are trained from scratch by masked-language modeling on a thinned or raw MLM stream.
Then each base is fine-tuned with the combined objective `L = (1-λ)·L_MLM + λ·L_subst` (next-substitution prediction),
as the paper later fine-tunes ESMC. Each trained trunk is scored with the lattice report card. Two metrics, information
gain over the uniform null and recall at 10%, are each computed over all fixations and over nonsynonymous fixations
within the nonsynonymous candidate pool, as in the S9 and rubisco panels. A third, the nonsynonymous Spearman
correlation between the model's scaled selection coefficients and the true (folded) fitness effects, completes the
set. All are reported per evaluation level and ligand family.

The design, recipe, data handling and scorer are a port of the lattice analysis in the companion research repo
`contour` (Experiments A/B/C, 2026-09), checked against it (*Validation*). How the analysis got here is recorded in
`notes/2026-10-17-trellis-lattice-port.md`, `notes/2026-10-19-trellis-scaling-experiments.md`,
`notes/2026-10-19-trellis-fitness-climb.md` and `notes/2026-11-25-trellis-instability.md`. The last explains the
current recipe: a training instability in long λ > 0 runs, traced to attention-logit growth and fixed with
QK-LayerNorm, after which every arm was retrained on a corpus of whole walks with best-validation checkpoints.

## Layout

```
configs/trellis.yaml        # vendored manifold recipe (950 ligands, batch 2048, constant LR, QK-LayerNorm; see its
                            # header)
scripts/
  lattice.py                # trellis-v2 readers, substitution tables, MLM streams + thinning, eval sampling, fold
  fetch_upstream.py         # mirror + verify the trellis-v2 objects            (rules trellis_fetch_upstream, _oodval)
  build_corpus.py           # substitution corpus + full / thinned MLM streams  (rule trellis_build_corpus)
  build_eval_sets.py        # the report-card eval sets, folded                 (rules trellis_build_eval, _oodval)
  pin_derived.py            # content digests of the derived inputs              (rules trellis_verify_derived, _eval)
  subset_ligands.py         # a subset's corpus + MLM stream, ligand filters     (rule trellis_scaling_data)
  subset_eval.py            # a derived eval draw (core50), a ligand filter      (rule trellis_derived_eval)
  scaling_ligands.py        # the scaling sweep's nested training-ligand subsets (run once; lists committed)
  with_gpu.sh               # run a job pinned to a free GPU slot                (train and card rules)
  with_gpu_whole.sh         # run a job holding every slot of one GPU            (rule trellis_train_whole)
  best_checkpoint.py        # a run's best-validation checkpoint                  (rule trellis_best_weights)
  card.py, report_card.py   # the report card for a manifold checkpoint          (rule trellis_card)
  build_climb_set.py        # the climb eval set: keyframes along lineages        (rule trellis_build_climb)
  climb_score.py            # a model on the climb set, per candidate             (rule trellis_climb_score)
  climb_summary.py          # truth vs model per arm and step                    (rule trellis_climb_summary)
  adopt_prepared.sh         # mark copied-in prepared data up to date on a GPU host
  promote_cards.sh          # GPU-host cards -> source-data/cards/ (the seam; by hand)
  publish_weights.py        # the published checkpoints -> S3 + model.pin.yaml  (rule trellis_publish_weights)
source-data/                # VERSIONED
  ligands.txt               # the 950 training ligands (every train-split ligand of the v2 manifest)
  eval-ligands.txt          # the 100 eval ligands (contour's 100-ligand subset; 50 simple + 50 complex)
  ligands-n{50,200,476}.txt # the scaling sweep's nested subsets (n50 = the eval core)
  sweep.yaml                # every arm (A/B/C lattice figures; L scaling): single source of truth for the rules
                            # AND the figure build
  upstream.sha256           # sha256 of every fetched trellis-v2 object
  derived.sha256            # content digests of the corpus and MLM streams (what training reads)
  derived-eval.sha256       # content digest of eval/trained.npz (what the cards read)
  upstream-oodval.sha256    # the 15 ood_val ligands' test shards (the scaling figure's extra held-out ligands)
  derived-oodval.sha256     # content digest of eval/oodval.npz
  derived-climb.sha256      # content digest of eval/climb.npz
  cards/trained/            # the lattice arms' committed report cards: THE SEAM (no producing rule)
  cards/core50/             # the scaling fine-tunes' cards (the scaling figure; same seam)
  best-checkpoints.tsv      # every arm's best-validation step and validation value (promote_cards.sh)
  climb-summary.json        # the climb figure's summary (same seam)
  model.pin.yaml            # the published checkpoints on S3 (sha256 + bytes)
data/                       # GITIGNORED: upstream mirror, tables, corpus, MLM streams, eval sets, runs, weights, cards
```

## Pipeline

1. **Fetch** (`trellis_fetch_upstream`). Source: the public release of the trellis-v2 corpus,
   `s3://holotypebio-pinion/trellis/upstream/` (`config.yaml: trellis.upstream_s3`). It is generated by
   [github.com/holotypebio/trellis](https://github.com/holotypebio/trellis), whose `DATA-V2.md` describes the
   release and whose `scripts/regenerate.py` rebuilds any trajectory or tree. The 2,886 objects (about 3.3 GB,
   nearly all of it trees) are verified against `upstream.sha256`:
   - `parameters.json`
   - each train-split ligand's indep `forwards-{train,test}-000.tar.zst` and labeled phylo `auspice.json`.
     The released train shard holds the first 100 of the ligand's 950 training walks, the ones step 2 uses.
   - each ood_test ligand's indep test shard

   The labeled trees can be browsed at `nextstrain.org/groups/holotypebio/trellis-v2/18aa/<ligand>`, for
   example [CSQK-FF-ne45-q0](https://nextstrain.org/groups/holotypebio/trellis-v2/18aa/CSQK-FF-ne45-q0).

   `trellis_fetch_oodval` mirrors the 15 ood_val ligands' test shards against their own pin.
2. **Corpus** (`trellis_build_corpus`). Each ligand gets contour's mixed table:
   - every branch of the labeled tree
     - The tree's `train_test` label marks the held-out clades.
     - Validation holds out seeded disjoint sub-clades.
     - Train branches that share a parent with a test branch are dropped.
   - plus the ligand's first 100 indep train walks, whole (100 steps each; `--n-walks 100 --n-max all`), with
     10 walks held out for validation.

   Over the 950 ligands that gives 17,087,194 train / 1,955,321 validation / 1,042,713 held-out-clade instances,
   about 9,000 tree branches and 9,000 walk transitions per ligand.
   - **Substitution corpus.** Written in manifold's compact substitutions schema with one `group` (one κ).
     `split: test` marks a fixed 31,350-row validation subsample, which the card curve monitors.
   - **MLM corpora.** These form a separate MLM stream:
     - `full`: every training parent, instance-weighted (17,087,194 rows)
     - `idθ`: the same stream, dereplicated per ligand by greedy protein-Hamming clustering at
       d = round((1−θ)·18), keeping one representative per cluster (id100 4,940,188, id94 2,055,639 … id50
       229,078)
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
4. **Train** (`trellis_train`, GPU; `trellis_train_whole` for m26, which needs a whole 40 GB GPU). Each arm runs
   `manifold train-card` with `configs/trellis.yaml` plus the arm's λ, MLM stream, μ head, seed, trunk size,
   learning rate and steps (and, for scaling arms, its ligand subset).
   - Model: d256/L6 trunk (m5, 4.9M parameters; the scaling sweep also trains 0.85M and 26M), ligand-blind (z = 0),
     one global κ (own LR 3e-4, no decay), contextual μ head. QK-LayerNorm (a LayerNorm with a gain and no bias on
     each head's queries and keys) in every trunk block and, for a contextual μ head, in its attention too.
   - Training: batch 2048, one epoch = 8,343 steps, constant LR (m5 1.13e-2; `sweep.yaml` gives each arm's), fp32
     with TF32 matmuls, BERT 80/10/10 masking.
   - MLM bases start from random weights.
   - Fine-tunes start their trunk from the base named by the arm's `init` (`model.init_from`): its final
     checkpoint, or with `init_select: best` (the scaling sweep) its best-validation one. The μ head, readout and
     optimizer are fresh, starting at step 0.
   - `train.seed` sets the initial weights and, through the HF Trainer, the batch order and the MLM masks.
5. **Weights.** `trellis_weights` exports the final checkpoint (the base a lattice fine-tune starts from).
   `trellis_best_weights` (`scripts/best_checkpoint.py`) keeps every run's saved checkpoint with the highest
   validation nonsyn info gain (`card_curve.jsonl` `test_nonsyn_ig`, the training ligands' held-out rows; never the
   eval arms) in `data/weights-best/<run>/` with `select.json`: the model every card scores.
6. **Card** (`trellis_card`). Runs `report_card.py` on the arm's best-validation checkpoint and each of its `draws`:
   - One global κ is refit by NLL on the train rung.
   - Per family × arm, every metric is reported as mean ± sd over ligands, for the model and for the oracle,
     together with the μ recovery gate.
   - λ = 0 arms (the bases and the continued-MLM fine-tunes) have no trained μ head. They are scored with the fixed
     μ head of `reference_mu_arm` (`ft-id94-lam-1-s0`).
   - A model with non-finite outputs gets a card marked `diverged`, with no metrics, which the figure build
     refuses.
7. **Promote** (`scripts/promote_cards.sh`, by hand) the cards into `source-data/`, from which the laptop builds the
   figure data (`Snakefile`: `metrics_data` → `manuscript/viz/metrics/data/`).

## The lattice sweep (exps A / B / C)

| exp | figure | arms | seeds |
|---|---|---|---|
| A | thinning | MLM bases from scratch: λ = 0 × θ ∈ {raw, 100, 94, 89, 83, 72, 67, 61, 56, 50}% | 3 |
| B | lambda | fine-tunes of the θ = 94% bases × λ ∈ {0, 0.2, 0.4, 0.6, 0.8, 1} (λ = 0 = continued MLM) | 3 |
| C | interaction | fine-tunes of the other θ bases × λ ∈ {0, λ* = 0.4} (θ = 94% from B) | 3 |

One epoch per stage, m5 at 1.13e-2; every arm's model is its best-validation checkpoint, and a fine-tune starts
from its base's final checkpoint. A fine-tune's seed is its base's.

- **Base.** `base_level` (94%): the pre-set rule (the A level with the best held-out-trajectory nonsyn Spearman)
  puts id94, id100 and id89 within 0.004 of each other (0.356, 0.354, 0.352), inside the checkpoint-to-checkpoint
  jitter (~0.02); id94 is at least id89 on every held-out metric.
- **λ\*.** `interaction_lambda` is 0.4. Held-out-clade info gain ties 0.4 and 0.6 (1.811 against 1.821 nats, seed
  sd 0.03–0.04), so the pre-set rule (best clade info gain) is a coin flip; 0.4 has the higher held-out-trajectory
  info gain and clade Spearman in every seed and the higher mean Spearman on every held-out level.

## The scaling sweep (exp L)

How do the held-out metrics scale with training data and with parameters? Each cell is the lattice recipe, an id94
MLM base then a λ = 0.4 fine-tune, seeds 0–2, with each stage trained for 25,029 steps (3 passes over the
950-ligand corpus) and early-stopped by validation.

- **Training ligands** n ∈ {50, 100, 200, 476, 950}: nested, family-balanced subsets (`scripts/scaling_ligands.py`,
  seed 0; family from the pinned manifest). n = 50 is half of each family's eval ligands, the **eval core**; 100 is
  `eval-ligands.txt`; larger n add, per family, a prefix of one seeded permutation of the other training ligands
  (476 = 238 + 238). A subset's corpus and MLM stream are ligand filters of the full ones
  (`rule trellis_scaling_data`); the streams are thinned per ligand, so the filtered id94 stream is exactly the
  thinned stream of the subset. Validation (`split: test`) keeps its 33 rows per ligand. Passes per stage:

  | n | train rows | passes (25,029 × 2,048) | id94 MLM rows | MLM passes |
  |---|---|---|---|---|
  | 50 | 899,571 | 57.0 | 107,800 | 476 |
  | 100 | 1,798,683 | 28.5 | 213,171 | 240 |
  | 200 | 3,596,673 | 14.3 | 429,037 | 119 |
  | 476 | 8,562,809 | 6.0 | 1,028,245 | 50 |
  | 950 | 17,087,194 | 3.0 | 2,055,639 | 25 |
- **Trunk sizes** (`scaling.sizes`, head dim 64): m1 d128/L4 (0.85M), m5 d256/L6 (4.9M), m26 d512/L8 (25.7M). The μ
  head (d128/L2, 0.59M) is the same for every size; `init_from` requires matching geometry, so each size has its
  own bases. Learning rates, per size and stage (each arm's `lr`; the sweep header gives the reasons): m1 5.66e-3
  for bases and 2.83e-3 for fine-tunes, m5 and m26 1.13e-2. An m26 trunk peaks at ~26–28 GiB, so it trains on a
  whole 40 GB GPU (`whole_gpu_sizes`).
- **Early stopping.** Every 1,000-step checkpoint is kept. Each stage keeps the checkpoint with the best validation
  nonsyn info gain on its own training ligands' held-out rows, and the fine-tune starts from the base's selected
  checkpoint (`init_select: best`). Each fine-tune is carded at its selected checkpoint on core50 (`cards/core50/`;
  the steps are in `best-checkpoints.tsv`).
- **Evaluation** (core50): every n trains on the 50 eval-core ligands, so held-out clade and trajectory are measured
  on the same landscapes at every n (κ is refit on the core's train segments); held-out ligand is all 50
  non-training ligands, which nothing here selects on.

### Scaling results

The figure's numbers: best-validation fine-tunes on core50, nonsyn info gain and nonsyn Spearman, mean ± sd over
seeds 0–2. Oracle nonsyn info gain (the exact next-substitution distribution): clade 2.66, trajectory 2.34, ligand
2.43.

| arm | metric | trunk | n = 50 | 100 | 200 | 476 | 950 |
|---|---|---|---|---|---|---|---|
| trajectory | info gain | 0.85M | 0.56 ± 0.03 | 0.72 ± 0.02 | 0.86 ± 0.04 | 0.99 ± 0.01 | 1.05 ± 0.03 |
| trajectory | info gain | 4.9M | 0.62 ± 0.05 | 0.78 ± 0.02 | 0.93 ± 0.03 | 1.11 ± 0.03 | 1.18 ± 0.03 |
| trajectory | info gain | 26M | 0.57 ± 0.02 | 0.76 ± 0.08 | 0.86 ± 0.03 | 1.08 ± 0.01 | 1.24 ± 0.02 |
| trajectory | ρ | 0.85M | 0.381 ± 0.018 | 0.461 ± 0.014 | 0.509 ± 0.007 | 0.532 ± 0.001 | 0.559 ± 0.004 |
| trajectory | ρ | 4.9M | 0.425 ± 0.015 | 0.457 ± 0.010 | 0.518 ± 0.003 | 0.582 ± 0.005 | 0.587 ± 0.014 |
| trajectory | ρ | 26M | 0.405 ± 0.013 | 0.449 ± 0.020 | 0.473 ± 0.015 | 0.552 ± 0.003 | 0.601 ± 0.005 |
| ligand | info gain | 0.85M | 0.63 ± 0.04 | 0.75 ± 0.02 | 0.90 ± 0.02 | 1.02 ± 0.01 | 1.10 ± 0.01 |
| ligand | info gain | 4.9M | 0.66 ± 0.02 | 0.80 ± 0.03 | 0.97 ± 0.01 | 1.15 ± 0.03 | 1.21 ± 0.01 |
| ligand | info gain | 26M | 0.61 ± 0.04 | 0.81 ± 0.07 | 0.89 ± 0.05 | 1.14 ± 0.01 | 1.27 ± 0.02 |
| ligand | ρ | 0.85M | 0.364 ± 0.018 | 0.449 ± 0.011 | 0.505 ± 0.006 | 0.537 ± 0.001 | 0.564 ± 0.004 |
| ligand | ρ | 4.9M | 0.408 ± 0.017 | 0.441 ± 0.010 | 0.506 ± 0.006 | 0.584 ± 0.004 | 0.589 ± 0.015 |
| ligand | ρ | 26M | 0.383 ± 0.013 | 0.435 ± 0.023 | 0.455 ± 0.017 | 0.550 ± 0.002 | 0.601 ± 0.003 |
| clade | info gain | 0.85M | 1.83 ± 0.03 | 1.90 ± 0.03 | 1.94 ± 0.01 | 1.88 ± 0.01 | 1.73 ± 0.04 |
| clade | info gain | 4.9M | 1.90 ± 0.02 | 1.99 ± 0.01 | 2.06 ± 0.05 | 2.09 ± 0.02 | 2.00 ± 0.04 |
| clade | info gain | 26M | 1.92 ± 0.02 | 1.93 ± 0.07 | 2.07 ± 0.01 | 2.12 ± 0.01 | 2.20 ± 0.01 |
| clade | ρ | 0.85M | 0.719 ± 0.002 | 0.743 ± 0.013 | 0.754 ± 0.002 | 0.732 ± 0.005 | 0.700 ± 0.004 |
| clade | ρ | 4.9M | 0.729 ± 0.006 | 0.757 ± 0.003 | 0.781 ± 0.005 | 0.794 ± 0.006 | 0.766 ± 0.011 |
| clade | ρ | 26M | 0.730 ± 0.005 | 0.746 ± 0.020 | 0.777 ± 0.003 | 0.784 ± 0.002 | 0.796 ± 0.009 |

- **Held-out trajectory and ligand info gain grow log-linearly with n at every size**: per doubling of n,
  0.115 / 0.135 / 0.155 nats (trajectory) and 0.112 / 0.135 / 0.153 (ligand) for 0.85M / 4.9M / 26M, R² 0.975–0.995
  over the 5 points. Larger trunks scale more steeply. 26M stays on its line through the last doubling (476 → 950:
  +0.17 on trajectory) while the smaller two begin to flatten (+0.06, +0.07). The best cells reach ~53% of the oracle
  on trajectory and ligand.
- **Does 4.9M constrain the primary model?** At n = 950, 26M − 4.9M is +0.06 nats on held-out ligand (Spearman
  +0.012, within seed sd), +0.07 on held-out trajectory and +0.20 on held-out clade (Spearman +0.030): a little for
  unseen landscapes, clearly for held-out clades.
- **Held-out clade** keeps rising with n for 26M (2.20 at n = 950, ~83% of the oracle), peaks at n = 476 for 4.9M and
  falls beyond n = 200 for 0.85M (capacity): what larger trunks hold is lineage-specific context.
- **Small n overfits early.** At n = 50–200 the fine-tunes' validation info gain peaks within 500–3,500 steps and
  then falls while the training loss keeps improving; best-validation selection keeps the early checkpoint (the
  1,000-step spacing costs at most 0.04 nats of validation info gain against the 500-step curve's peak in all but
  one stage). 26M at its rate overfits soonest, so it sits at or below 4.9M up to n = 476: the low intercept of its
  steeper line. At half its rate it gains ~0.05 nats at n = 200 and ties at n = 950
  (`notes/2026-11-25-trellis-instability.md`).
- **Selection is on info gain.** It scores the whole predicted distribution, overconfidence included. Spearman can
  keep improving after info gain peaks, so at small n the Spearman shown is the info-gain-selected checkpoint's, not
  Spearman's own best (the checkpoint-agreement diagnostic is in the scaling note).

## The climb figure (`climb` in sweep.yaml)

How do the model's fitness predictions track the truth as a lineage climbs from a random sequence to a fitness peak
and then stays there? Every trellis-v2 lineage starts from a random sense sequence (fitness ≥ 0) and takes 100
single-nucleotide substitutions; most of the climb is done within 30–50. Step t is the t-th substitution: the walk's
frame index, or a tree branch's depth below the root. No training: `climb.models` (the λ\* = 0.4 id94 fine-tunes of
the λ figure, 3 seeds, at their best-validation checkpoints) are scored on a new eval set (`rule trellis_build_climb`
→ `eval/climb.npz`).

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
- **Model:** γ = κ·ℓ with each seed's κ from its committed trained-draw card (`cards/trained/`), μ from its own μ
  head;
  ω(x) = Σ_NS μ·φ(γ) / Σ_NS μ. Information gain is as the card's `info_gain_ns`, for every nonsynonymous candidate
  (`climb_score.py`). Its expected information gain is the oracle's minus the KL divergence of its nonsynonymous
  distribution from the exact one, so the gap between the lines is that KL.
- **Per arm and step** (`climb_summary.py`), the mean or median of:
  - γ of the step's nonsynonymous substitutions (expected, as above);
  - ω(x) over the step's keyframes;
  - the information gain of the step's nonsynonymous substitutions (expected);
  - the model's Spearman with the truth over each keyframe's nonsynonymous candidates (model γ against true Δg,
    every candidate, as the lattice figures' fitness Spearman). It ignores scale, so Ne and a saturating γ don't
    move it: it shows when the model knows which mutations are better. The oracle's is 1, recorded as null.

  Model values are the mean ± sd over seeds. The summary also records the keyframes and ligands per step and the
  expected 2·Ne·Δg. It adds two checks on the realized substitutions:
  - the empirical synonymous-clock dN/dS;
  - `ig_realized`: the mean information gain of the step's `n_ns` realized nonsynonymous substitutions (oracle and
    model), which the expected lines should match within sampling noise.

  The figure shows one arm at a time and draws a step when at least `min_ligands` ligands contribute. Its three
  panels are the median γ, the mean ω(x) and the mean Spearman (model only); information gain stays in the summary
  for the text.
  - γ's mean carries the right tail of the few lineages still climbing (on held-out trajectories at step 100, mean
    1.39 against median 0.50), and its plateau jitter is 2.5× the median's.
  - The Spearman shows the model locking in: on held-out trajectories 0.22 at step 1, 0.50 at step 10, 0.64 at
    step 20 and 0.70 from step 50 (held-out ligands track it within 0.03; held-out clades reach 0.79). It locks in
    during the climb, while its γ magnitudes stay compressed.
  - The summary keeps both statistics for every panel.
- **Cost:** on 60 CPU cores at ~7.5 core-s per keyframe (the fold cache is resumable), the 112,129 keyframes take
  ~4 h to fold and assemble (3 min with the folds cached). Scoring then takes ~3 min per model on 20 CPU threads.

### Climb results

Means over each step range of the per-step values; model values are the mean of 3 seeds (seed sd: median 0.08 for
γ, 0.004 for dN/dS, 0.03 nats for information gain). Held-out clades start at step 5, and steps 5–7 (fewer than 25
ligands) are not drawn. Differences between arms below are ± 1 s.e., clustered by matched ligand pair.

| arm | steps | γ oracle | γ model | dN/dS oracle | dN/dS model | IG oracle | IG model |
|---|---|---|---|---|---|---|---|
| held-out clade | 8–10 | 24.9 | 4.1 | 4.32 | 1.51 | 2.04 | 1.05 |
| | 11–30 | 17.1 | 3.5 | 1.53 | 0.75 | 2.44 | 1.48 |
| | 31–100 | 4.7 | 0.3 | 0.17 | 0.15 | 2.72 | 1.89 |
| held-out trajectory | 1–10 | 22.8 | 2.4 | 5.96 | 1.81 | 1.75 | 0.59 |
| | 11–30 | 16.8 | 2.0 | 1.57 | 0.75 | 2.45 | 1.15 |
| | 31–100 | 4.4 | −0.5 | 0.16 | 0.16 | 2.77 | 1.55 |
| held-out ligand | 1–10 | 23.0 | 2.3 | 6.02 | 1.81 | 1.71 | 0.51 |
| | 11–30 | 17.6 | 2.1 | 1.72 | 0.84 | 2.42 | 1.10 |
| | 31–100 | 4.7 | −0.4 | 0.17 | 0.19 | 2.70 | 1.37 |

- **Balance.** Every arm has 25 simple + 25 complex ligands with the same Ne values (mean 30.1). The walk arms have
  400 keyframes per step. Held-out clade has up to 8 per ligand: 103–400 per drawn step, median 353.
- **γ.** The oracle's γ of nonsynonymous substitutions falls from ~23–25 to ~4.5 on the plateau. The model's is
  compressed throughout: 2.0–4.1 through step 30 and about 0 (−0.5 to 0.3) on the plateau.
- **Expected dN/dS.** The oracle's falls from ~6 to ~0.16 and crosses 1 at steps 23–25. The model's starts at ~1.8,
  crosses 1 at steps 16–17, and on the plateau sits at the oracle's on held-out trajectory and clade (0.16, 0.15)
  and slightly above it on held-out ligand (0.19 against 0.17).
- **Information gain.**
  - On walks, the oracle rises from ~1.7 nats to a peak of 2.8–2.9 at steps 42–48, then eases to 2.6–2.7 by step
    100. The model rises from ~0.5–0.6 to 1.37–1.55 on the plateau.
  - The gap (the mean KL from the exact distribution) is 1.2–1.3 nats on walks.
  - Held-out clades are closest, with a gap of 0.8–1.0. From step 11 their gap is ~0.35–0.4 nats below held-out
    trajectory's, on the same training ligands, while the oracle doesn't differ (−0.05 to 0.00).
- **Unseen landscapes.** Held-out ligands cost the model information gain against held-out trajectory: 0.05–0.08
  nats through step 30 and 0.18 on the plateau. Part of that is the landscapes themselves (the oracle's is 0.03–0.07
  nats lower there), so the gap grows by 0.02–0.04 nats through step 30 and by 0.11 on the plateau, which eight walks
  per ligand don't resolve (*Checks*; `notes/2026-10-19-trellis-fitness-climb.md` has the clustered standard errors
  of an earlier model, which are of this size).
- **Checks.**
  - On the same keyframes, the realized nonsynonymous substitutions' mean information gain (`ig_realized`) matches
    the expected lines within sampling noise. Per step range it agrees to within 0.021 nats for the oracle and 0.024
    for the model, except held-out clade's thin first steps (8–10), at 0.075.
  - Held-out ligand's 8 walks per ligand are an atypical draw. From sequences alone, their plateau nonsynonymous
    share is 0.261, against 0.268 over all 1,000 walks per ligand.
  - The empirical synonymous-clock dN/dS matches its own expectation. Because it pools fixations, it weights each
    sequence by 1/(ω(x) + S/N), where S/N is the ratio of synonymous to nonsynonymous mutational opportunity. It
    therefore runs below the mean expected dN/dS early in the climb (held-out trajectory, steps 1–10: 4.0 vs 6.0).

## Published weights

Seven best-validation checkpoints are public, listed with what each is in `sweep.yaml` `publish` and pinned in
`model.pin.yaml` (sha256 + bytes, verified on download): the primary model (m5, λ\* = 0.4, seeds 0–2), its MLM
base, the MLM-only comparator (λ = 0), the reference μ head (λ = 1) and the largest scaling model (m26, n = 950).
Each is at `s3://holotypebio-pinion/trellis/weights/<run>/` with its `config.json`, `select.json` and
`card_curve.jsonl`; loading needs the manifold pinned in `config.yaml` (`model.qk_norm`, `model.mu_qk_norm`). The
other checkpoints are not kept: the committed cards are what the figures read. With `retrain=false`, a published
run's weights are fetched instead of trained (rule `trellis_fetch_best_weights`); that is how the climb host gets
its three models.

## Reproduce

**Laptop (figure data from the committed cards):**

```
snakemake            # manuscript/viz/metrics/data/{thinning,lambda,interaction,scaling,climb}.json + manuscript/viz/metrics/meta.json
```

**Data prep (CPU).** Needs `trellis-protein` (`pip install trellis-protein==1.0.0`, which brings numba and
zstandard) and the AWS CLI, and takes roughly 1.5 h of folding on 60 cores. The fetch reads the public bucket;
add `--config aws_no_sign_request=true` to run it without AWS credentials:

```
snakemake --cores 60 trellis/data/.eval-verified trellis/data/eval/oodval.npz trellis/data/.derived-verified
```

The scaling subsets (`data/scaling/n*/`) and `core50` are cheap ligand filters, built on demand.

**GPU host.** Install manifold at `config.yaml: trellis.manifold_ref` (`uv sync --extra esmc --python 3.11`).
Start from an empty `trellis/data/` (outputs of an older recipe under the same run names would be taken as up to
date). Copy in `trellis/data/{corpus,mlm,tables,eval}` (and `scaling/`), keeping mtimes, then:

```
bash trellis/scripts/adopt_prepared.sh       # verifies content digests, marks the copied prep outputs up to date
NGPU=8 GPU_SLOTS=2 snakemake trellis_cards --resources gpu=16 -j 17 --configfile config.yaml <host overlay>
```

The host overlay sets `trellis.{manifold_python,manifold_bin,prep_python}` and optionally `trellis.train_exps`
(e.g. `[A]` for the thinning bases, `[B, C]` for the lattice fine-tunes, `[L]` for the scaling sweep). Arms outside
`train_exps` must have their weights on the host already (a fine-tune's base, copied in). Sync code to a running
host with its mtimes preserved: the scripts and `configs/trellis.yaml` are inputs of the prep, train and card rules.

Throughput on A100-SXM4 40 GB, two arms per GPU: one epoch takes about 26 min for an m1 base, 36–42 min for an m5
base and 48 min for an m5 fine-tune. On a whole GPU an m26 trunk runs 3.3 it/s, so its 25,029-step stages take
~2.1–2.3 h (~65 GPU-h for its 30); the scaling sweep took about 14 h of an 8×A100 box.

Then, on the laptop:

```
rsync -a HOST:pinion/trellis/data/cards/ trellis/data/cards/
rsync -a --include='*/' --include='select.json' --exclude='*' HOST:pinion/trellis/data/weights-best/ \
    trellis/data/weights-best/
bash trellis/scripts/promote_cards.sh && snakemake
snakemake trellis_publish_weights --config retrain=false     # the `publish` runs' weights + training curves too
```

**The climb figure (CPU host).** It needs the upstream mirror (the fetch rules only verify objects already present)
and the three `climb.models` best-validation weights, which `retrain=false` fetches from S3 (pre-placed copies in
`weights-best/<run>/` are kept).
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
- Checkpoints are selected every 1,000 steps by validation info gain, as the scaling sweep's overfitting subsets
  need. Contour selected every 200 steps, which for pure-MLM arms picked early, noisy checkpoints.
- The independent-trajectory data are 100 whole walks per ligand rather than contour's 2,000 transitions sampled
  across every walk, and every attention block has QK-LayerNorm (`notes/2026-11-25-trellis-instability.md`).
- manifold's HF Trainer draws shuffled epochs; contour drew each batch independently.
