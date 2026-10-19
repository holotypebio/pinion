# Trellis scaling experiments (2026-10-18 – 2026-10-19)

How do held-out next-substitution metrics scale with the number of training ligands and with trunk size? This note
records how the scaling figure (`#fig:scaling`) got to its final design. The final workflow and the figure's results
are in `trellis/README.md`. The lattice-port history that precedes this is in
`notes/2026-10-17-trellis-lattice-port.md`.

Where things are versioned (branch `trellis-scaling-v3`; the fine-grained original history is
`trellis-scaling-v2`, f473fb8, on origin):

| commit | versions |
|---|---|
| ddc9727 | the design: 1× sweep (exp S), lr pilot (exp P), core50 with 50 held-out ligands, best-validation checkpoints, the n = 950 long-budget control (exp L), 86M dropped |
| cc61bdb | **the 1× sweep's results**: 120 final-checkpoint cards (`cards/core50/`), 12 TF32-check cards (`cards/trained/sc-*`), 60 best-validation cards (`cards-best/core50/sc-*`), `best-checkpoints.tsv`, figure v1 |
| c1e5318 | the long-budget sweep (exp L) as the figure: design, 45 best-validation cards, figure v2 (final) |
| c89057f | the figure's models published to S3 and pinned (`model.pin.yaml`) |
| later | the cleanup: exp S / P, the curve diagnostic and their cards leave HEAD |

## 2026-10-18: the 1× sweep design (exp S)

Each cell is the lattice recipe: an id94 MLM base, then a λ = 0.4 fine-tune, seeds 0–2, at a fixed 5,003 steps
per stage (one epoch of the 950-ligand corpus at batch 2,048).

- **Training ligands** n ∈ {50, 100, 200, 476, 950}, nested and family-balanced (`scripts/scaling_ligands.py`,
  seed 0). n = 50 is half of each family's eval ligands (the eval core), 100 is `eval-ligands.txt`, and larger n add
  a prefix of one seeded permutation of the other training ligands per family (476 = 238 + 238). A subset's corpus
  and MLM stream are ligand filters of the full ones. At fixed steps small n repeats its data:

| n | train rows | passes (5,003 × 2,048) | id94 MLM rows | MLM passes |
|---|---|---|---|---|
| 50 | 539,471 | 19.0 | 108,582 | 94 |
| 100 | 1,078,483 | 9.5 | 215,601 | 48 |
| 200 | 2,156,273 | 4.8 | 433,842 | 24 |
| 476 | 5,134,657 | 2.0 | 1,035,186 | 9.9 |
| 950 | 10,245,294 | 1.0 | 2,068,293 | 5.0 |

- **Trunk sizes** (head dim 64): m1 d128/L4 (0.85M), m5 d256/L6 (4.9M), m26 d512/L8 (25.7M), m86 d768/L12 (86.0M).
  The μ head (d128/L2, 0.59M) is the same for every size. m86 ran out of memory at batch 2,048 on a 40 GB A100, so
  it trained at 1,024 × 2 gradient accumulation.
- **TF32** (manifold `0248110`, `train.tf32=true`) for every scaling arm. The 4.9M / n = 950 cells rerun the λ
  figure's fp32 id94 λ = 0.4 arms, so they were also carded on `trained` as a check (below).
- **Throughput** (A100-SXM4 40 GB, one arm per GPU, per 5,003-step stage): m1 ≈ 11 min, m5 ≈ 13 min, m26 ≈ 30 min,
  m86 ≈ 70 min.

### Learning rate (exp P)

`optim.lr` is the only trunk rate for kind=small. Per size, an MLM base on all 950 ligands, seed 0, at ×{½, 1, 2}
around the width-scaled 2.83e-3·256/d. Rule, fixed beforehand: the best final validation nonsyn info gain
(`card_curve.jsonl` `test_nonsyn_ig`, the training ligands' held-out rows); within 0.01 nats of the best, the rate
nearest ×1 wins; a best at the grid edge takes one more rate beyond it. The fine-tune uses its base's rate.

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

### Small n overfits → best-validation checkpoints

Mid-sweep, the small-n fine-tunes overfit at 19 passes: m5 at n = 50 peaked at validation nonsyn info gain ≈ 1.57
by step 1,000 and ended at 0.35–0.81, and its final checkpoint scored −3.4 nats on held-out trajectory and ligand
(Spearman held at 0.46). Decision: the figure plots each fine-tune's saved checkpoint (every 1,000 steps) with the
highest validation nonsyn info gain, chosen after training and never on the eval arms
(`scripts/best_checkpoint.py` → `data/weights-best/`, carded into `cards-best/core50/`, chosen steps in
`best-checkpoints.tsv`). Final-checkpoint cards were kept as well.

### Held-out ligand = all 50 non-training ligands

core50's held-out-ligand arm started as the 35 ood_test ligands (17 simple + 18 complex). The manifest's other 15
non-training ligands are ood_val (8 + 7), and nothing here selects on them, so they were added (25 + 25 in all,
matching the 50 clade / trajectory landscapes). They are their own chain (own upstream pin, own content pin), so
`trained.npz`, `.derived-verified` and the lattice figures' cards were untouched; only core50 and its cards were
redone. The GPU host had no fold environment, so `eval/oodval.npz` was built on the laptop and adopted on the host.

### 86M dropped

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

## 1× results (cc61bdb)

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

## Long-budget control at n = 950 (exp L)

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

Launched on the 8×A100 while the 1× sweep was re-carded; the 86M long-budget arms were stopped when 86M was dropped.

## Decision: the figure becomes the uniform long-budget sweep (2026-10-18)

The control tripped the rule, so the fixed-compute 1× sweep was not the right figure. Chosen design (option B of
those discussed): every cell (0.85M / 4.9M / 26M × n ∈ {50, 100, 200, 476, 950} × seeds 0–2) trains each stage up to
15,009 steps (3 passes over the 950-ligand corpus), keeping the checkpoint with the best validation information gain
on its own training ligands' held-out rows; the fine-tune starts from the selected base (`init_select: best`). The
n = 950 control arms are its n = 950 cells; they started from the final base, which is the best-validation one for
8/9 seeds (the ninth 0.01 nats off).

Rejected:
- Per-size base budgets (5k / 10k / 15k): confounds size with pretraining compute.
- A 10k-vs-15k base check: not needed for the one simple rule.
- A 1,900-ligand extension: deferred.

Stated limitation instead of more runs: at the largest n the bases still improve at the cap, so those points are
lower bounds. The convention is training to convergence with early stopping (Hestness 2017 / Kaplan 2020 style), not
fixed compute.

Caption notes passed to the manuscript: "up to 15,009 steps per stage with early stopping on validation information
gain", 50 held-out ligands, largest-n points are lower bounds, Spearman at the info-gain-selected checkpoint.

### Checkpoint agreement (diagnostic, not selection)

Every checkpoint of the 27 n ≤ 200 1× fine-tunes and of the long-budget fine-tunes was carded on core50
(`heldout_curve.py`; rule `trellis_long_curve` for the n = 950 control, a one-off host script for the rest).

- **Checkpoint agreement** (diagnostic, not selection; every checkpoint carded on core50): on info gain each arm's
  own best checkpoint matches the validation pick in 40 / 81 run-arm pairs of the 1× sweep at n ≤ 200, and the pick
  costs at most 0.04 nats (mostly < 0.02; held-out ligand peaks a checkpoint or two earlier); for the n = 950 long
  runs it costs ≤ 0.045. Spearman keeps improving after info gain peaks, so at n ≤ 100 the info-gain pick costs the
  larger trunks up to ~0.06 ρ (26M n = 100 trajectory: 0.462 at the pick vs ~0.53 at its own Spearman-best).
  Selection stays on info gain, pre-registered: it scores the whole predicted distribution, overconfidence included.

## 2026-10-19: the long-budget sweep adopted and published

- 72 new L arms trained overnight on the 8×A100 (planned at about 63 GPU-h; launched 23:15 UTC on 10-18). Best
  cards, weights-best, final weights and curves were copied back and sha256-verified, then the instance was
  terminated by hand after review.
- Adopted at c1e5318: 45 best-validation cards in `cards-best/core50/`, `best-checkpoints.tsv` (+ 45 fine-tunes,
  36 bases), the figure redrawn. `promote_cards.sh` records a diverged run's final validation as nan (constant-LR
  long fine-tunes can collapse late; early stopping takes their pre-collapse checkpoint).
- Published at c89057f (about 3.9 GB): the 45 best-validation fine-tunes and the 36 bases they started from at
  `s3://pegasus-model-weights/next-step-prediction/trellis/best/<run>/` (with `select.json`), and the 9 n = 950
  bases (final checkpoints) at `trellis/<run>/`, pinned as `best/<run>` and `<run>` in `model.pin.yaml`. The 1× S
  sweep (incl. 86M, 15.6 GB of the 86M models alone), the pilot and the other L checkpoints stay local
  (`trellis/data/weights/`, `trellis/data/weights-best/`). S3 was checked against the pin (477 objects); the publish
  left no noncurrent versions.
- Corpus counts for the caption, from `trellis/data/corpus/substitutions.jsonl.zst` (train split, 950 ligands):
  10,245,294 realized substitutions (8,537,194 tree branches + 1,708,100 independent-trajectory transitions) on
  6,202,137 distinct parent ORFs (3,108,158 distinct parent proteins); no parent is shared between ligands. The
  validation split adds 1,165,871 rows plus the 31,350-row monitoring subsample; held-out clades (1,042,713) are
  not in the corpus.

## Open items

- The lattice figures' bases are 1× (5,003-step) bases, which the long-budget control showed are still improving;
  revisit the lattice figures now that the scaling experiment is done.
- The 1,900-ligand extension (deferred).
- The manuscript caption's "at fixed compute" predates the long-budget design.
