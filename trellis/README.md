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
  run_arms.sh               # train arms outside Snakemake, one lane per call (fallback)
source-data/                # VERSIONED
  ligands.txt               # the 950 training ligands (every train-split ligand of the v2 manifest)
  eval-ligands.txt          # the 100 eval ligands (contour's 100-ligand subset; 50 simple + 50 complex)
  sweep.yaml                # the 108 arms: single source of truth for the rules AND the figure build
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

The host overlay sets `trellis.{manifold_python,manifold_bin,prep_python}` and `trellis.retrain_bases: false`. With
that, only the fine-tunes train; the copied bases are adopted (otherwise they are fetched from S3 by their pin).

Throughput:
- One arm per GPU runs at about 4 it/s on an A100-SXM4 in fp32 (about 21 min per arm); two arms on one GPU split
  it.
- The 72 fine-tunes took about 4 h on 8×A100 in two passes: B, then C once λ\* was set.
- Re-training the 36 bases too (`retrain_bases: true`, the default) adds about 1.7 h.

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
