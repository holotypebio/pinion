# The λ = 0.4 training instability, QK-LayerNorm and the rebuilt lattice analyses

2026-11-22 to 2026-11-25. How a gradient explosion in long co-training runs of the lattice trunk was found, traced
to attention-logit growth and fixed with QK-LayerNorm, and how every lattice figure was then retrained on a recipe
built around the fix. The current workflow is in `trellis/README.md`; the earlier history is in
`notes/2026-10-17-trellis-lattice-port.md`, `notes/2026-10-19-trellis-scaling-experiments.md` and
`notes/2026-10-19-trellis-fitness-climb.md`.

## Summary

- **Cause.** Under λ > 0, the first transformer block's attention logits grow without bound: the largest per-head
  σ_max(W_q)·σ_max(W_k) rises from ~1e3 to 1e4–5e5, the softmax saturates to one-hot (logits ~1e8), and the
  gradient through the block explodes at the input end of the network. Long λ = 0.4 runs reset (a sudden joint
  collapse of train and test information gain) or go NaN, after 5k–40k steps. λ = 0 runs never do.
- **Fix.** QK-LayerNorm: a LayerNorm with a learned gain and no bias on each head's queries and keys, which bounds
  the logits by construction. Needed in the trunk and, at the higher learning rates it allowed, in the contextual
  μ head's own attention.
- **Rebuild.** Every lattice figure was retrained on a recipe built around the fix: QK-LayerNorm, a corpus of 100
  whole walks per ligand, per-size learning rates, TF32 throughout, and best-validation checkpoints everywhere. 0 of
  the 45 scaling fine-tunes failed, against 5 of 45 before.
- **Results.** At the figures' cell (m5, id94, λ = 0.4) held-out-trajectory nonsyn information gain rises from 1.03
  to 1.15 nats; held-out trajectory and ligand information gain scale log-linearly with the number of training
  ligands at every trunk size, more steeply than before (0.115 / 0.135 / 0.155 nats per doubling for the 0.85M /
  4.9M / 26M trunks, against 0.065 / 0.106 / 0.111); the climb's Spearman with the truth rises 0.03–0.04.

## How it surfaced

The trajectory-depth experiment asked what the corpus's 2,000-transition cap on each ligand's independent walks
cost. The cap was inherited from contour (`notes/2026-10-17-trellis-lattice-port.md:22`) and sampled scattered
steps from 950 walks of 100, so ~79.5M of ~81.2M simulated training transitions went unused. The original corpus was
8,537,194 tree branches plus 1,708,100 walk transitions (10,245,294 training rows). Two arms rebuilt the corpus at
10,000 transitions per ligand and with every transition (89,762,194 rows, one epoch = 43,829 steps), each with its
own id94 MLM stream and bases, beside a control that fine-tuned the published n = 950 bases on the original data
for the same 43,829 steps. The m5 trunk, λ = 0.4, three seeds per arm.

Its own result, for the record: more walk data raised held-out-trajectory and ligand information gain at fixed
compute (+0.08 and +0.10 nats with every transition, at 15,009 steps) and lowered held-out-clade information gain by
more (−0.32), but the arms also shifted the corpus from 15% to 90% walks, so depth and mixture are confounded.
The rebuilt corpus below sets the mixture instead: one tree and an equal amount of walk data per ligand.

What it exposed: **4 of the 9 λ = 0.4 fine-tunes exploded** (pre-clip gradient norm 2e11 to 1e18, three to NaN), the
other five stayed at or below 20, and all six λ = 0 bases stayed below 0.8. The published `sl-m5-n950-lam-0p4-s0`
had already been damaged: validation information gain peaked at 1.572 (step 4,500) and fell to 0.883 by 15,000;
best-validation selection had kept the pre-collapse checkpoint for the scaling figure. The NaN runs' cards also
showed a plausible-looking κ of 1.778e-4: `card.py` had turned the NaN log-odds into zeros and fitted κ to the
bottom of its grid. Cards now mark such a model `diverged`.

## What it was not

- **Not κ.** Dying runs had κ nearer 1 than clean runs (maxima 1.41–1.94 against 1.61–2.32), and κ was climbing
  normally to the last finite checkpoint.
- **Not weight growth in general.** The dead seed's trunk L2 norm was 1,399 against a clean run's 1,238: no
  runaway. Clipping does not bound Adam's steps (Adam is scale-invariant), so overall weight norms were not the
  signal.
- **Not a batch.** `train.seed` did not reach the data: train-card passed no seed to the HF Trainer, which reseeds
  every RNG with 42 after building the model, so every seed of an arm saw the same batches and masks (the first
  batch's sha256 is identical under seeds 0 and 2), yet seeds failed at different times or not at all.
- **Not TF32, the readout or the corpus.** The hot state reproduces offline in fp32; the readout stays sane in hot
  states (|ℓ| ≤ 66, γ in [−128, 53], μ-head spread far from overflow); no corpus contains an observed nonsense
  substitution; the top 1% of rows by loss carry the same share of the gradient in hot and clean checkpoints.

Earlier claims this corrected: the failures are not "seed-determined" through the data; "seed 2 is clean in both
arms" missed `nm-n10000-lam-0p4-s2`, which exploded; the escalation quoted as consecutive was a subsample (logged:
342, 648, 396, 1,612, 7,293, 3.1e4, 9.2e8, 1.5e11, …); halving the learning rate did not delay every failure (on
one definition one seed escalated earlier, 13,400 against 19,200 steps, and another later, 28,000 against 10,000).

## Diagnosis

**Two events.** An audit of 414 logged runs (200-step train logs and 500-step card curves) separates a *hot phase*,
clipping active for thousands of steps (the 2,000-step rolling median of the pre-clip norm above 1.5; clean runs sit
at 0.3–0.8), which is what escalates to 1e11 and NaN, from a *reset*, a sudden joint collapse of train and test
nonsyn information gain with the predicted DFE snapping back toward the MLM base's. Resets can strike without a hot
phase, and no card metric warns of either: in all 11 first resets, test information gain was at or rising toward its
peak in the eval before.

| runs | resets | hot phases | max logged grad norm |
|---|---|---|---|
| λ = 0, any length (180) | 0 | 0 | 2.05 |
| λ > 0, ≤ 5,003 steps (129) | 0 | 0 | 2.48 |
| λ > 0, longer (60) | 14 | 11 | 1.1e18 |

None of the 30 m26 runs (then at a quarter of m5's learning rate) had an event or a block-0 QK product above ~300.
The predisposition lives in the base's block-0 attention: hot-phase onset is roughly reproducible per base (the
published s0 base went hot at ~10k steps in the original run, ~5k in a replay and ~16k at half rate; s2 never), while
the outcome and its timing are stochastic.

**Forensics** (each checkpoint rebuilt as train-card builds it, on eight fixed probe batches): in hot states both
loss terms' gradients explode (published s0 final, fp32: g_MLM 2.9e11, g_subst 5.3e10), concentrated in block 0's
adaLN biases and the token and position embeddings, the input end of the trunk.

| checkpoint | pre-clip norm | block-0 max attention logit | block-0 QK |
|---|---|---|---|
| base s0 | 0.61 | 7.0e3 | 1.4e3 |
| base s2 | 0.56 | 5.6 | 1.0e2 |
| published s0 just before its reset | 0.50 | 1.5e5 | 1.4e4 |
| published s0 final (hot) | 2.3e9 | 3.1e8 | 3.3e5 |
| published s2 final (clean) | 0.39 | 10.6 | 3.2e2 |

**The onset, step by step.** A per-step probe wrapped around train-card (per-tensor pre-clip norms, Adam update
ratios, both loss terms, attention and head logits, each block's max-head QK product every 50 steps) on the exp T
control recipe reproduced the published s0 run going hot at ~10k steps:

| step | block-0 QK | block-0 max attention logit | pre-clip norm |
|---|---|---|---|
| 8,000 | 8.3e3 | 8.0e4 | 0.60 |
| 9,400 | 5.6e4 | 3.5e6 | 0.43 |
| 10,000 | 1.7e5 | 5.4e7 | 2.2 (block-0 adaLN bias) |
| 10,250 | 2.1e5 | 9.6e7 | 8.3 |

Block-0 QK doubles every ~400 steps while every logged metric stays normal, and the gradient misbehaves only once
the logits reach ~5e7, where fp32 rounding (let alone TF32's) flips a saturated softmax: hence the sudden look, in
either precision. QK is a ~2,000-step leading indicator. The substitution term drives the growth: over 12k steps
block-0 QK grows ~130× with it and ~2× without it (λ = 0).

## Fixes compared

12k-step fine-tunes from the published bases (full learning rate), best validation nonsyn information gain; the
unfixed baseline is s0 1.658 (then hot at 9,957 steps, ending at 0.652), s1 1.711 (QK climbing), s2 1.741.

| fix | effect on QK / logits | best validation IG | verdict |
|---|---|---|---|
| global weight decay 0.1 | held at seed 2's level | −0.09 to −0.14 nats | too costly |
| weight decay 0.1 / 0.3 on the attention projections only | falls, then regrows (0.1) | −0.03 to −0.14 | costly, or regrows |
| global weight decay 0.03 | regrows | −0.04 to −0.06 | regrows |
| attention-only learning rate ×0.25 | slowed: QK 1.1e4, logits 1.9e7 at 12k | no cost | would fail later |
| cap σ(W_q,h)·σ(W_k,h) at 5e3 after each step | weights bounded, logits still 3.4e5 | 1.676 / 1.710 / 1.741 | works, bounds the wrong thing |
| **QK-LayerNorm** (new bases, same initial weights) | logits 3–5 throughout | **1.715 / 1.752 / 1.705** | **chosen** |

QK-LayerNorm bounds the logits rather than the weights (which also scale with |h|²), and its MLM bases are better
than the published ones (validation information gain 0.850 / 0.854 / 0.838 against 0.791 / 0.817 / 0.854). The
published s0 and s1 bases already had block-0 logits of ~7e3 before any fine-tuning. Its gains initialise to 1
without drawing random numbers, so a seed's other initial weights are unchanged.

## The rebuilt recipe and why

| | original | rebuilt | why |
|---|---|---|---|
| attention | plain | QK-LayerNorm in every trunk block and in the contextual μ head | the fix; the μ head needed it too (below) |
| walk data per ligand | 2,000 transitions sampled across 950 walks | the first 100 walks, whole (10 held out) | one tree and an equal amount of walk data; whole walks rather than scattered steps |
| training rows | 10,245,294 | 17,087,194 | ~9,000 tree branches + 9,000 walk transitions per ligand |
| epoch | 5,003 steps | 8,343 steps | |
| scaling stage | 15,009 steps | 25,029 steps | 3 epochs, as before |
| learning rate | m1 5.66e-3, m5 2.83e-3, m26 7.07e-4 | m1 5.66e-3 (bases) / 2.83e-3 (fine-tunes), m5 1.13e-2, m26 1.13e-2 | pilot and gates (below) |
| data order | HF's fixed 42 | `train.seed` | seeds replicate the data too |
| precision | fp32, TF32 for scaling | TF32 everywhere | |
| model carded | final checkpoint (lattice), best-validation (scaling) | best-validation everywhere | one rule; small subsets overfit |
| fine-tune start | final base (lattice and n = 950), best-validation base (other scaling) | final base (lattice), best-validation base (all scaling) | |

Held-out evaluation is unchanged: every held-out clade, trajectory and ligand segment of the eval draw (235) and the
tree training segments (100) are byte-identical to the original draw; only the 100 walk training segments differ,
so held-out numbers compare directly.

## Gates

**Learning-rate pilot** (exp P's rule from `notes/2026-10-19-trellis-scaling-experiments.md`: one-epoch MLM base on
the full corpus, id94, QK-LayerNorm, seed 0; best final validation nonsyn information gain wins, a best at the grid
edge takes one more step):

| size (original rate) | ×½ | ×1 | ×2 | ×4 | ×8 | ×16 | pick |
|---|---|---|---|---|---|---|---|
| m1 (5.66e-3) | 0.389 | **0.454** | 0.440 | | | | ×1 |
| m5 (2.83e-3) | 0.509 | 0.552 | 0.565 | **0.652** | 0.612 | | ×4 |
| m26 (7.07e-4) | 0.243 | 0.525 | 0.559 | 0.643 | 0.697 | **0.709** | ×16 (×32: 0.562) |

QK-LayerNorm moves the best rates up, as removing the logit runaway should. Carding the m5 pilot bases on core50
with κ fitted agrees (held-out information gain and Spearman rise with the rate).

**Stability gate**: λ = 0.4 fine-tunes for ~5 epochs (41,715 steps) through the probe, seeds 0–2; pass = no hot
phase, no reset, bounded logits, core50 held-out information gain at least the published cell's.

- **m1 at ×1: fail, 1 of 3.** One seed reset at step 30,800 (3.7 epochs) after a single gradient spike in blocks 0–1's
  adaLN biases, with the output head's logit range collapsing: a rarer, trunk-side event of a different kind, not
  the attention runaway (QK-LayerNorm kept the trunk's logits bounded, and the μ head's gradient stayed small). The same bases fine-tuned at ×½ passed 3 of 3 at equal
  validation information gain (−0.013 to 0 nats), so m1's fine-tunes run at ×½ and its bases at ×1.
- **m5 at ×4: fail, 2 of 3, in the μ head.** Two seeds went NaN at ~22k and ~29k steps with the trunk healthy
  (logits 5–12). The contextual μ head is its own two-layer Transformer, which `model.qk_norm` does not reach, and at
  4× the rate its layer-0 QK product climbed from ~10 to ~1e4 before the gradient exploded at its input end: the
  trunk's runaway, one module over. QK-LayerNorm in the μ head (`model.mu_qk_norm`) fixed it.
- **Re-gate with both: pass.** Six runs (m5 ×4, m1 ×½), no hot phase, no reset, no non-finite norm, trunk logits ≤
  15.7, the μ head's logit bound 14–53. Against the published cell on core50 (held-out nonsyn information gain,
  mean of 3 seeds): m5 clade 1.976 → 2.041, trajectory 1.106 → 1.193, ligand 1.139 → 1.234; m1 clade 1.621 → 1.754.
- **m26** was not gated before the sweep; its three n = 950 fine-tunes ran through the probe as its gate and pass
  (per-step pre-clip norm ≤ 3.6, logits ≤ 13.7). The probe only observes: a CPU run through it is bit-identical to a
  plain train-card run (weights, optimizer state and card curve).

## Choices

- **Base level: id94.** The pre-set rule (best held-out-trajectory nonsyn Spearman of the thinning bases) is a
  three-way tie inside the checkpoint-to-checkpoint jitter (~0.02): on the figure's best-validation cards id94
  0.356, id100 0.354, id89 0.352 (final checkpoints rank id89 first). id94 is at least id89 on every held-out metric,
  and its MLM stream is 1.7× id89's.
- **λ\* = 0.4.** At id94 held-out-clade information gain ties 0.4 and 0.6 (1.811 against 1.821, seed sd 0.03–0.04;
  paired 0.6 − 0.4: −0.004 / −0.005 / +0.038), so the pre-set rule (best clade information gain) is a coin flip; 0.4
  has the higher held-out-trajectory information gain and clade Spearman in every seed and the higher mean on every
  other column. Information gain plateaus over 0.4–0.6 and Spearman peaks at 0.4.
- **Reference μ head:** the λ = 1 fine-tune at id94 (`ft-id94-lam-1-s0`), through which every λ = 0 arm is carded.
- **m26's rate stays ×16** (below).

## Results against the original recipe

**The figures' cell** (m5, id94, λ = 0.4, one epoch, 3 seeds; original final checkpoints, rebuilt best-validation):
held-out-trajectory nonsyn information gain 1.033 → 1.153 (seed sd ~0.025), held-out clade 1.793 → 1.811 (within sd);
Spearman clade 0.680 → 0.712, trajectory 0.548 → 0.571. The trajectory gain holds at every thinning level
(co-training 0.77–1.06 → 1.11–1.19), and the λ curve's trajectory side no longer falls past 0.2 (1.05 → 0.95 over
λ = 0.2–1 before; 1.13 / 1.15 / 1.14 / 1.13 / 1.11 now). The λ = 0 fine-tunes, which never see substitutions, move
the other way on trajectory (0.668 → 0.659) while gaining on clade (0.892 → 0.966): the trajectory gain arrives with
the substitution data. The recipe changed several things at once (5× the walk rows, 1.67× the steps, m5 at 4× the
rate, QK-LayerNorm, best-validation selection), so this is not attributed to one of them.

**The rebuilt λ sweep at id94** (held-out nonsyn, pooled over families, mean of 3 seeds):

| λ | clade IG (sd) | trajectory IG | ligand IG | clade ρ | trajectory ρ | ligand ρ |
|---|---|---|---|---|---|---|
| 0 | 0.966 (0.030) | 0.659 | 0.682 | 0.556 | 0.366 | 0.370 |
| 0.2 | 1.723 (0.050) | 1.128 | 1.159 | 0.704 | 0.562 | 0.569 |
| 0.4 | 1.811 (0.031) | 1.153 | 1.192 | 0.712 | 0.571 | 0.578 |
| 0.6 | 1.821 (0.042) | 1.141 | 1.191 | 0.699 | 0.566 | 0.574 |
| 0.8 | 1.786 (0.027) | 1.129 | 1.170 | 0.679 | 0.559 | 0.567 |
| 1 | 1.744 (0.029) | 1.110 | 1.149 | 0.666 | 0.560 | 0.567 |

**The climb** (the λ\* fine-tunes along lineages, model mean over 3 seeds; the eval set is unchanged):

| arm, step | Spearman | median γ (truth) | mean dN/dS (truth) |
|---|---|---|---|
| trajectory, 5 | 0.382 → 0.390 | 1.74 → 2.30 (22.6) | 1.62 → 1.86 (6.09) |
| trajectory, 20 | 0.609 → 0.641 | 1.41 → 1.74 (14.5) | 0.677 → 0.696 (1.41) |
| trajectory, 90 | 0.660 → 0.701 | −0.74 → −1.00 (0.58) | 0.150 → 0.120 (0.083) |
| clade, 60 | 0.762 → 0.798 | 0.03 → −0.01 (1.53) | 0.143 → 0.140 (0.131) |
| ligand, 20 | 0.586 → 0.621 | 1.59 → 1.96 (15.6) | 0.777 → 0.795 (1.56) |
| ligand, 90 | 0.641 → 0.684 | −1.01 → −1.11 (0.43) | 0.176 → 0.144 (0.097) |

Spearman rises 0.03–0.04 on every arm once the climb is underway; early in the climb γ and dN/dS move toward the
truth (γ remains compressed); on the plateau dN/dS moves toward the truth.

**The scaling sweep** (core50, mean over 3 seeds; the full table is in `trellis/README.md`):

| size, n | trajectory IG | ligand IG | clade IG | trajectory ρ | clade ρ |
|---|---|---|---|---|---|
| m1, 50 | 0.667 → 0.565 | 0.698 → 0.629 | 1.915 → 1.829 | 0.406 → 0.381 | 0.712 → 0.719 |
| m1, 950 | 0.959 → 1.050 | 0.988 → 1.099 | 1.621 → 1.727 | 0.533 → 0.559 | 0.648 → 0.700 |
| m5, 50 | 0.654 → 0.618 | 0.680 → 0.664 | 1.948 → 1.896 | 0.438 → 0.425 | 0.737 → 0.729 |
| m5, 950 | 1.106 → 1.178 | 1.139 → 1.213 | 1.976 → 1.998 | 0.566 → 0.587 | 0.756 → 0.766 |
| m26, 50 | 0.656 → 0.572 | 0.691 → 0.612 | 1.967 → 1.917 | 0.434 → 0.405 | 0.733 → 0.730 |
| m26, 200 | 0.950 → 0.861 | 0.948 → 0.889 | 2.117 → 2.072 | 0.527 → 0.473 | 0.781 → 0.777 |
| m26, 950 | 1.130 → 1.243 | 1.164 → 1.268 | 2.163 → 2.200 | 0.589 → 0.601 | 0.798 → 0.796 |

- **Stability.** None of the 45 fine-tunes or 45 bases had a reset, a non-finite value or a logged gradient norm
  above 1.06; the original sweep had 5 of 45 λ = 0.4 fine-tunes escalate.
- **Large n is higher, small n lower.** At n = 476 and 950 every size gains on trajectory and ligand information
  gain (+0.05 to +0.14 nats). At n = 50 every size is lower (−0.04 to −0.10 on trajectory), and m26 stays lower
  through n = 200: small subsets overfit early (validation information gain peaks within 500–3,500 steps, then falls
  while the training loss improves), and best-validation selection keeps the early checkpoint (the 1,000-step
  spacing costs at most 0.04 nats against the 500-step curve's peak in all but one stage).
- **m26's rate.** At ×8 instead of ×16, m26 gains ~0.05 nats at n = 200 (trajectory 0.861 → 0.914; still below m5's
  0.929) and ties at n = 950 (1.243 against 1.247), with ×4 between them at n = 200. ×16 stays: the rate moves only
  m26's small-n points, not what the figure is for.

What the scaling figure shows:

1. **Co-training scales log-linearly with the number of training ligands.** Held-out trajectory and ligand
   information gain against log₂ n, 5 points per line: slopes per doubling 0.115 / 0.135 / 0.155 (trajectory) and
   0.112 / 0.135 / 0.153 (ligand) for m1 / m5 / m26, R² 0.975–0.995 (originally 0.065 / 0.106 / 0.111). Larger
   trunks scale more steeply; m26 stays on its line through the last doubling (+0.166 on trajectory, 476 → 950)
   while m1 and m5 begin to flatten (+0.062, +0.067). m26's lower small-n points are the low intercept of its steeper
   line.
2. **Is 4.9M constraining the primary model?** At n = 950, m26 − m5: held-out ligand +0.056 nats (Spearman +0.012,
   within m5's seed sd), trajectory +0.065, clade +0.202 (Spearman +0.030). Clade information gain falls with n for
   m1 and for m5 past n = 476, and keeps rising for m26: the capacity signature. So a little for unseen landscapes,
   clearly for held-out clades, and the tighter seeds now resolve the ligand gap (originally +0.025 with sd 0.072).

## Open questions

- **A second tree or 100 walks?** At a matched number of substitutions, does a second tree per ligand (sibling
  branches: several draws of the next substitution from nearly the same background) beat one tree plus 100 walks
  (one draw per context)? Held-out ligand and the climb are the neutral readouts. It needs the upstream simulator.
- **κ calibration.** Fitted κ drifts from 1 to ~2 over training; what it absorbs is not settled.
- **Depth without the mixture shift.** The trajectory-depth result above confounds depth with the tree-to-walk
  ratio; a mixture-controlled arm would separate them.

## Provenance

- **manifold** `trellis-qknorm`: `model.qk_norm` and `model.mu_qk_norm` beside `model.kind: small`, `data.lazy`,
  `model.init_from` and `train.tf32` (pinned in `config.yaml`, `4367325`). The runs trained at its earlier history,
  `85c962c` (tag `trellis-v2-85c962c`), which passed the arm's seed to the HF Trainer through `train.data_seed`;
  `4367325` passes `train.seed` itself. A small CPU base + fine-tune trains bit-identically under both, and the
  published checkpoints score bit-identically.
- **Run names.** The runs trained as `v2-<run>` (beside the original recipe's runs of the same names); the prefix
  was dropped when the original recipe was removed. Training logs and the training-time `card_curve.jsonl` `tag`s on
  the host carry the old names.
- **Pins.** `trellis/source-data/derived.sha256` (corpus, MLM streams), `derived-eval.sha256` (eval/trained.npz),
  `derived-oodval.sha256`, `derived-climb.sha256`; the published checkpoints in `model.pin.yaml`.
- **History.** The trajectory-depth arms, the diagnosis scripts (audit, forensics, the per-step probe and its fix
  options), the gates, the learning-rate pilot and the m26 rate test, and the day-by-day notes are on branch
  `trellis-instability`; none of them feeds a figure.
