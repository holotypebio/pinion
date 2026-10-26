# Trellis climb figure (2026-10-19)

The lattice section's final figure (`#fig:climb`, `### Modeling adaptive trajectories`): how the model's fitness
predictions track the truth as a lineage climbs from a random sequence to a fitness peak and then stays there. The
final design and the reproduce commands are in `trellis/README.md` (*The climb figure*). Earlier lattice history:
`notes/2026-10-17-trellis-lattice-port.md`, `notes/2026-10-19-trellis-scaling-experiments.md`.

The figure went through three designs:
1. realized substitutions over four arms (*Full run*);
2. a nonsynonymous top-up (*Top-up run*);
3. expectations over the next substitution (*Cleanup*), the one that was merged.

Each run below cites the commit it ran from. All but the final reproduction are commits on the pre-merge branch
`trellis-fitness-climb`, which are not in the merged history. Their run trees stay on the shared server under
`~/nsp-climb/<commit>`.

## The data

- **Walks.** An independent walk is 101 FASTA frames, one single-nucleotide substitution per frame. The headers
  read `NODE_t|1|<nt distance from the start>` and carry no fitness. The test shard holds 50 walks per training
  ligand and 1,000 per held-out ligand; the train shard holds 950.
- **Trees.** About 11k nodes, one root per ligand. Depth below the root (substitutions) runs 1–100, median ~54, and
  nodes carry `fitness`. Held-out clades are subtrees: their branches start at depth 4–10, 10th percentile 11–28.
- **Starts.** Random sense sequences with fitness ≥ 0 (`generate_start_sequence`). The climb is mostly done by
  step 30–50; later steps are mostly synonymous.

## Definitions (decided in discussion)

- **x:** step t, the t-th substitution of a lineage.
- **γ.** The user wanted the γ of *realized* substitutions, mean or median across lineages, not the mean over all
  possible mutations. Over all mutations the tail is heavy: at the peak the mean γ of candidates is ~−28 and the
  median ~−11, both below where fixation data can calibrate a model.
  - Truth is the **φ-equivalent γ**: the γ with φ(γ) = Ne·P_fix(Δg).
  - For weak selection this equals 2·Ne·Δg. For strong beneficial jumps the exact law saturates near Ne: a pilot
    step with 2·Ne·Δg = 94 is ~10 in φ terms.
- **dN/dS (middle panel):** the manuscript's ω(x) = Σ_NS μ φ(γ) / Σ_NS μ. Truth uses the true q and the true law.
- **Information gain:** nonsynonymous only (within the nonsynonymous pool), with the oracle as truth.
- **Toggles:** one mean/median toggle across all three panels, plus the arm toggle. On 2026-10-20 the user dropped
  train from the arm toggle, then from the set (*Cleanup* below).

### Is neutral dN/dS 1 on v2?

Yes. I had read `trellis/sswm.py`'s `fixation_probability_haploid` docstring ("Deliberately unused"), which predates
v2 and suggested the v1 diploid-zero factor of two. In fact v2 was generated with the haploid law: both
`v2_*_worker.py` scripts pass it, and every v2 manifest entry carries `zero_dg_weight: 1.0` (trellis 87a3387).

Empirically, the maximum-likelihood weight on synonymous candidates relative to the haploid law is **0.99 (95% CI
0.96–1.02)** over 27,840 realized v2 substitutions in `eval/trained.npz`. Every arm sits near 1, and 0.5 is
rejected by 1,045 log-likelihood units. The stale docstring was fixed in trellis `468b4c4`. This repo's oracle
(`lattice.p_true`, haploid) is the exact v2 sampler.

## Pilot (server CPU, scratch scripts)

- **Setup:** 4 training ligands (q6, q272, q502, q671) and 5 held-out (q2, q4, q508 ood_test; q126, q654 ood_val);
  seed 0 for the set, 3 seeds of `ft-id94-lam-0p4`.
- **Size:** 8,618 keyframes, about 25 min of folding on 60 cores (~7.7 core-s per keyframe on the server vs ~2.2 on the
  laptop); scoring a model on CPU takes seconds.
- **The train arm** pooled tree and walk training rows (changed later; see below).

Pooled keyframes by step range (pilot n is small):

| arm | steps | true γ | model γ | ρ(γ) | true ω | model ω | oracle IG | model IG |
|---|---|---|---|---|---|---|---|---|
| train | 1–10 | 16.0 | 2.0 | 0.14 | 3.80 | 1.41 | 1.72 | 0.69 |
| train | 71–100 | 1.5 | −0.1 | 0.81 | 0.168 | 0.177 | 2.24 | 1.76 |
| trajectory | 1–10 | 16.2 | 1.7 | 0.10 | 5.04 | 1.65 | 1.52 | 0.44 |
| trajectory | 71–100 | 1.3 | −1.1 | 0.62 | 0.094 | 0.152 | 2.66 | 1.24 |
| ligand | 1–10 | 28.4 | 2.0 | 0.09 | 7.51 | 1.62 | 1.61 | 0.45 |
| ligand | 71–100 | 5.1 | −0.7 | 0.35 | 0.084 | 0.144 | 3.09 | 1.32 |

- **dN/dS.** The true expected dN/dS falls from ~4–8 to 0.1–0.2, crossing 1 around step 15–20, and the empirical
  synonymous clock tracks it.
  - On seen landscapes the model matches the truth from about step 20 on.
  - Early it is too low (1.4–1.7). On held-out trajectories and ligands it is compressed both ways (0.14–0.15 vs
    0.08–0.09 on the plateau).
- **γ of realized substitutions.** The model's magnitudes are compressed throughout (~2 early vs a truth of 15–28),
  but its ranking locks in: the within-step Spearman rises from ~0.1 to 0.6–0.8 on train / clade / trajectory
  (ligand ~0.35). Two things drive the compression:
  - **Shrinkage early in the climb.**
  - **Ne.** The model is ligand-blind and Ne is drawn independently of the landscape. Per ligand, true early γ
    tracks Ne (r = 0.91: Ne 10 → 3.7, Ne 45–50 → 22–40), while the model's barely moves (1.1–2.4, r = 0.37).
- **Information gain.** The oracle's ceiling is evolution's own randomness: in expectation it is log(pool) − H(true
  nonsyn distribution).
  - At steps 1–10, ~24 effective options (top candidate p = 0.15) give 1.64 nats.
  - On the plateau, ~9–10 effective options (top p = 0.41, top-5 0.78) give 2.5–2.7 nats.
  - The observed oracle IG equals its P(nonsyn | x)-weighted expectation to within 0.05 nats in every step range.
  - The model's gap (= the mean KL divergence) halves on seen landscapes (1.0 → 0.5 nats) but stays 1.1–1.8 on held-out
    trajectories and ligands.
- **The held-out-ligand γ line started higher** because the pilot's held-out ligands had higher Ne (mean 38 vs 23),
  not because of small n. γ divided by Ne was similar (0.74 vs 0.64).

## Design changes after the pilot

- **Balance by family and Ne (user).** Each of the 50 held-out ligands is matched by one training ligand of the same
  family and Ne, a seeded draw from all 950. The 100 eval ligands alone fall short in 3 cells. Every arm samples 8 rows
  per ligand per step.
- **Train arm = walks only (user).** Tree rows are plentiful at mid-depths and scarce near the root and at depth,
  while the corpus's sampled walk rows are even (~18 per ligand per step). Pooling them shifts the arm's make-up with
  step. Walks only make the train arm comparable to held-out trajectory.
- **Thin steps.** A step is drawn only when at least 25 ligands contribute; this mostly affects held-out-clade steps
  near the root.
- **Figure (user).** The black line is labelled *oracle*, not *truth*: on every panel it is what a predictor that
  knows the folded landscape, the mutation spectrum and the fixation law reports, which is the right reading for the
  information-gain panel in particular. The summary keeps its `truth` keys. Each panel's y-axis follows the current
  arm and statistic, as in the other metrics figures (a first draft shared it across arms); the reference lines
  γ = 0 and dN/dS = 1 stay in view.

## Full run

- **Run.** Commit `7e0b79d`, `git archive`d to the shared server (`~/nsp-climb/7e0b79d`, host overlay `~/nsp-climb/host.yaml`;
  CPU only, `AWS_CLI=false`, `retrain=false`, weights pre-placed and pin-verified). `snakemake trellis_climb -j 60` ran
  12:04–17:33 PDT (5 h 29 min):
  - `trellis_build_climb`: 5 h 19 min. It folded 145,799 of 152,079 keyframes in 3,110 chunks of 48, at ~10.2 chunks
    a minute (~7.4 core-s per keyframe); the other 134 chunks were reused from the pilot and pre-flight, which drew the
    same walks.
  - Three `trellis_climb_score` jobs in parallel: ~9 min each on 20 threads.
  - `trellis_climb_summary`: 14 s.
- **Pin.** `source-data/derived-climb.sha256` records the content digest of `eval/climb.npz` (`8108fdd0…`). It verifies
  on the laptop after the copy back. `climb_summary.py` rerun on the laptop is byte-identical to the host's summary
  (6-significant-figure rounding). `snakemake -n trellis_climb` on the host has nothing to do.
- **Progress view during the run.** A scratch helper (`climb_progress.py`, not committed) assembled the folded chunks
  so far and refreshed the figure.
  - At 10% the held-out-ligand γ line again sat above held-out trajectory. Folding runs in ligand-key order, so
    matched partners finish far apart: the partial arms held different ligands (mean Ne 20 vs 34).
  - From then on the view kept only complete matched pairs: 2 pairs at 10%, 22 at 44%, all 50 at the end. The γ gap
    closed as pairs completed (steps 1–10: 15.9 vs 19.1 with 2 pairs; 22.3 vs 22.7 with 22; 22.7 vs 23.1 with 50).
- **Balance and counts.**
  - Every arm has 25 simple + 25 complex ligands with the same Ne values (mean 30.1).
  - n = 400 per step. Train has 350 at step 31 only: the corpus draw puts train rows at the same walk and step
    positions for every ligand, with 7 per ligand there.
  - Held-out clades start at step 5 and are thin at first; steps 5–7 have fewer than 25 ligands and are dropped.
- **Oracle check.** The observed oracle IG equals its P(nonsyn | x)-weighted expectation to within 0.06 nats in every
  arm × step range (the largest gap is held-out clade at steps 5–10: 2.09 vs 2.03).
- **The synonymous clock is not the mean ω(x).** In the pilot the empirical clock seemed to track the true expected
  dN/dS. At full n it runs below the mean ω(x) early in the climb, e.g. 4.0 vs 6.0 on held-out trajectory at steps
  1–10, but it matches its own expectation ΣP_ns / Σ P_s·opp under the exact distribution in every arm and range, to
  within sampling noise (steps 1–10 on the walk arms: observed 3.9–4.2, expected 3.8–4.1).
  - Pooling fixations weights each keyframe by N/Z = 1/(ω(x) + S/N), where N and S are the nonsynonymous and
    synonymous mutation weight and Z is the total substitution rate. Fast-evolving keyframes count less.
  - So the clock is a rate-weighted ω, consistent with the oracle, rather than a sign of miscalibration. It stays a
    summary diagnostic and is not drawn.
- **Results** of the base set (the README's *Climb results* now has the top-up's; see *Top-up run* below):
  - The model's γ stays compressed: ~2 against an oracle of ~22–24 early. Its expected dN/dS crosses 1 at steps
    15–16 against the oracle's 23–25, and levels off slightly high (0.19–0.22 vs 0.16–0.17) on walks.
  - The information-gain gap (the mean KL) stays at 1.2–1.45 nats on walks. The pilot's halving on seen landscapes
    was in its pooled tree + walk train arm (4 ligands); tree rows are the easier ones here too. Held-out clades are
    closest (gap 0.8–1.0).
  - Train and held-out trajectory agree to within 0.01 nats: one epoch over a walk does not make its transitions
    easier to predict. Unseen landscapes cost 0.1–0.15 nats.
- **Figure details (with the user).**
  - The black line is labelled *oracle* rather than *truth* (see *Design changes*).
  - Each panel's y-axis follows the current arm and statistic.
  - The dN/dS axis ticks at 1-2-5 per decade through an explicit `axisY`. Plot's log axis drops labels whose mantissa
    exceeds a density threshold (d3's log `tickFormat`), so the print render had no label above 2.

## Nonsynonymous top-up

**Why.** The γ and information-gain lines were noisy late in the climb (the user asked). Both panels count only
realized nonsynonymous substitutions, which fall from ~360 per arm and step at steps 1–10 to 55–111 at steps 61–100:
~80% of plateau substitutions are synonymous. One substitution's information gain has an sd of 1.1–1.5 nats, so a
plateau step's mean has an s.e. of ~0.16 nats; the observed step-to-step jitter (~0.13–0.14 around a 5-step moving
average) is that sampling noise. The oracle and model lines wiggle together (jitter correlation 0.62), because both
score the same substitutions. Options weighed:
- doubling every arm: ~5.4 h for a √2 reduction;
- 5-step bins: free, but coarser;
- **adding only nonsynonymous substitutions where they are scarce** (chosen). A substitution's kind is known from the
  sequences before any folding, and these two panels already condition on it.

**Rule.** Per arm and step:
- Extra lineages are taken in **whole rounds**: one more for every ligand with base rows at the step, each ligand's
  in a seeded order (rng `[seed, id, arm, 1]`).
- Rounds continue while every such ligand still has one, up to 50 lineages per ligand, until the step has ≥ 400
  realized nonsynonymous substitutions.
- Only the added nonsynonymous rows are folded.

A first draft allowed partial rounds (ligands with bigger pools kept adding), which would shift the ligand mix. The
design review caught it. With whole rounds, every ligand has exactly 8 + R(t) lineages at a step.

**Why the estimate is unbiased.**
- Stopping depends only on substitutions' kinds, never on γ or information gain.
- Lineages are independent (distinct random starts; train rows from distinct walks).
- So each step's pooled mean (and median) keeps the base's estimand, each realized nonsynonymous substitution counted
  once, and only its variance falls.

**The base only.** Expected dN/dS, the counts and the synonymous clock stay on the base rows. A row added because
its substitution was nonsynonymous comes preferentially from where ω(x) is high, so it would bias these upward.

**The oracle self-check changes.** The earlier check weighted every keyframe by P(nonsyn | x), which double-counts
selected rows, so it is valid only on the base. The summary now carries `ig_oracle_expected`: the mean of
log(pool) − H(the exact nonsynonymous distribution) over the same substitutions. On the base set it reproduces the
observed oracle line to within 0.03 nats per step range (0.06 at held-out clade's thin first steps).

**rng tag 1, not 0.** numpy zero-pads seed sequences, so `default_rng([s, id, arm, 0])` is the same stream as the
base's `[s, id, arm]` (checked); tag 0 would replay the base's draw.

**The spare lineages per arm**, and the dry run of the real code on the shared server (reads only the shared fold cache):

| arm | spare lineages | top-up keyframes | rounds | nonsyn per step after |
|---|---|---|---|---|
| held-out trajectory | the other 42 test walks | 25,136 | all 100 steps, max 39 | ≥ 400 at every step |
| held-out ligand | 42 more of 1,000 walks | 24,551 | all 100 steps, max 35 | ≥ 400 at every step |
| train | the other trained walk transitions at the step (~10 per ligand) | 12,380 | 99 steps, max 24 | median 275, min 82 |
| held-out clade | other held-out branches at the depth | 10 | 1 step | unchanged (median 99) |

- **Base unchanged:** all 3,244 base chunks were cache hits in the dry run.
- **Same population:** at matched step weights, the spare rows' nonsynonymous share equals the base's (train 0.305
  vs 0.308, trajectory 0.248 vs 0.245, ligand 0.269 vs 0.257).
- **Train is exactly balanced.** The corpus draw (`default_rng(0)` on each ligand's identical 950 × 100 walk grid)
  puts train rows at the same walk and step positions for every ligand: 8 per ligand at every step but step 31,
  where it is 7.
- **Held-out clade is effectively not topped up, and that's correct.**
  - At a plateau depth, only 30–50 of the 50 ligands have a spare branch, so whole rounds stop at once.
  - A partial top-up would reweight ligands by tree shape. Spare branches per ligand at steps 8–20 correlate with
    the simple family (−0.18) and with the ligand's oracle information gain (+0.17).
  - 52% of plateau clade rows share their keyframe with another row at the same depth: sibling branches from one
    parent. So extra rows would add less than their count.

**Cost and T.** T = 400 matches the base's early-climb count (~360), and the walk arms reach it at every step.
Options (read-only counts):
- 300: +45.8k keyframes;
- 360: +59.7k;
- **400: +62.1k with whole rounds** (the clade contribution drops out), ~2.1 h of folding;
- 500: walk arms short at some steps under the 50-lineage cap.

## Top-up run

- **Run.** Commit `cb76937`, `git archive`d to the shared server (`~/nsp-climb/cb76937`), with the same host overlay and shared
  fold cache. Upstream is symlinked and pin-verified; the weights are hard-linked from the first run's tree and
  pin-verified. `snakemake trellis_climb -j 60` ran 20:36–23:00 PDT (2 h 24 min):
  - `trellis_build_climb`: 2 h 19 min. All 3,244 base chunks were cache hits. It folded the top-up's 62,077
    keyframes in 1,380 chunks at ~10.3 chunks a minute (~7.8 core-s per keyframe), then took 4 min to assemble
    214,156 keyframes in 360 segments (200 base).
  - Three `trellis_climb_score` jobs in parallel: 5 min each on 20 threads, with κ as before.
  - `trellis_climb_summary`: 4 s.
- **Pin.**
  - The host re-recorded `source-data/derived-climb.sha256` (`4b55f7c0…`), and it verifies on the laptop.
  - The local `climb_summary.py` is byte-identical to the host's, and `snakemake -n trellis_climb` has nothing to do.
  - On the laptop, `snakemake` changed only `climb.json`. Press re-rendered only `climb.png`; the other 14 figures
    were unchanged.
- **Host checks against the first run** (scratch `topup_host_checks.py`):
  - The base slice, with the first run's five meta keys, digests to the old pin `8108fdd0…`. Its 20 arrays equal
    the old set's in values and dtypes.
  - Base-row scores are exact for all three seeds, including past the old last scoring chunk (row 151,552).
  - The summary's base-only fields are unchanged in every arm and step (n, ligands, simple, synonymous clock, ω
    oracle and model), and `n_ns_base` equals the old `n_ns`.
  - All 62,077 top-up rows are nonsynonymous, and no (arm, ligand, step, unit) repeats. The per-arm top-up is exactly
    the dry run's.
- **Counts** (realized nonsynonymous substitutions per drawn step, mean by range, old → new):

  | arm | 1–10 | 11–30 | 31–60 | 61–100 |
  |---|---|---|---|---|
  | train | 361 → 423 | 272 → 412 | 132 → 298 | 80 → 179 |
  | held-out clade | 154 (steps 8–10) | 211 | 116 | 71 → 72 |
  | held-out trajectory | 359 → 420 | 266 → 418 | 131 → 408 | 76 → 405 |
  | held-out ligand | 359 → 414 | 279 → 418 | 136 → 410 | 81 → 406 |

- **Noise** (sd around a 5-step moving average, steps 41–100, old → new). From the counts there (~90 → ~406 on the
  walk arms, ~91 → ~210 on train), the expected factor is ~2.2 on walks and ~1.5 on train. The seed sd's median
  fell from 0.11 to 0.09 for γ and from 0.04 to 0.03 nats for information gain.

  | arm | IG oracle | IG model | IG gap | γ oracle | γ model |
  |---|---|---|---|---|---|
  | train | 0.135 → 0.087 | 0.186 → 0.106 | 0.150 → 0.072 | 0.64 → 0.41 | 0.31 → 0.20 |
  | held-out clade (no top-up) | 0.120 → 0.121 | 0.110 | 0.115 | 0.82 | 0.35 |
  | held-out trajectory | 0.143 → 0.053 | 0.132 → 0.066 | 0.120 → 0.061 | 0.44 → 0.25 | 0.24 → 0.12 |
  | held-out ligand | 0.138 → 0.062 | 0.146 → 0.075 | 0.138 → 0.068 | 0.67 → 0.32 | 0.25 → 0.11 |

- **Means.**
  - The README table's information-gain cells moved by at most 0.05 nats; the largest move is held-out ligand's
    plateau, oracle −0.046 and model +0.036.
  - The γ oracle cells moved by at most 0.28, and the dN/dS cells are identical.
- **Oracle self-check** (`ig_oracle_expected`, n_ns-weighted over drawn steps). Observed against expected:
  - train: 1.736 vs 1.770, 2.465 vs 2.452, 2.765 vs 2.764;
  - held-out clade (steps 8–10, 11–30, 31–100): 2.109 vs 2.043, 2.405 vs 2.415, 2.724 vs 2.734;
  - held-out trajectory: 1.756 vs 1.756, 2.449 vs 2.442, 2.755 vs 2.759;
  - held-out ligand: 1.694 vs 1.708, 2.394 vs 2.409, 2.671 vs 2.665.

  All agree within 0.035 except held-out clade's thin first steps (+0.066), which are base only.
- **Top-up vs base, within step** (scratch `topup_vs_base_strat.py`). Per step, top-up minus base, weighted
  n_b·n_t/(n_b + n_t), with s.e. clustered by lineage and by ligand. A pooled comparison is confounded: the top-up
  sits at the late steps of each range, where the base was short, so it shows γ lower and information gain higher.
  - **Train and held-out trajectory:** all |z| < 1.6 for γ and information gain (oracle, model, gap) in every range.
  - **Held-out ligand, plateau (31–100):** the gap is −0.115 ± 0.038 (ligand-clustered), from the oracle (−0.062 ±
    0.034) and the model (+0.053 ± 0.023); γ agrees. The gap is lower in 35 of 50 ligands, in both families (simple
    −0.10 ± 0.04, complex −0.15 ± 0.06).
  - It is not the realized substitutions. The oracle's residual (observed − `ig_oracle_expected`) differs by only
    +0.001 ± 0.015, so the difference is in the keyframes: expected oracle IG −0.064 ± 0.033, log ω(x) +0.061 ±
    0.026.
  - It is not scoring either. The same code path scores both, and identical (keyframe, substitution) pairs score
    identically.
  - **The base draw is the atypical one.** Scratch `walk_share_check.py`, run on the shared server, uses sequences only, so it
    covers all 1,000 test walks per held-out ligand. Plateau nonsynonymous share:
    - base 0.2606, the other walks 0.2685, all 0.2684;
    - z = −1.5 against a random 8-walk draw; the base is below in 30 of 50 ligands.

    Held-out trajectory's base is typical (0.2485 vs 0.2492, z −0.1). So the 8 base walks per held-out ligand
    happened to sit on slightly tighter peaks, and pooling moves that arm toward its population. Its base-only
    expected dN/dS may run ~4% low on the plateau (the shortfall in the share's log-odds).
- **The comparisons, revised** (scratch `arm_diffs.py`; s.e. clustered by matched pair; steps 1–10 / 11–30 /
  31–100):

  | comparison | quantity | base only | base + top-up |
  |---|---|---|---|
  | train − held-out trajectory | IG model | +0.011 / +0.013 / +0.010 | +0.016 / +0.028 / +0.046 ± 0.018 |
  | | IG gap | −0.030 / +0.004 / −0.027 ± 0.037 | −0.034 / −0.013 / −0.056 ± 0.020 |
  | held-out ligand − trajectory | IG model | −0.106 / −0.115 / −0.147 | −0.108 / −0.102 / −0.084 ± 0.041 |
  | | IG oracle | −0.051 / −0.045 / −0.047 | −0.062 / −0.055 / −0.084 ± 0.087 |
  | | IG gap | +0.055 / +0.070 / +0.100 ± 0.066 | +0.047 / +0.046 / −0.000 ± 0.060 |

  Two README claims change with these numbers:
  - "Train and held-out trajectory agree to within 0.01 nats" becomes: they agree through step 30, and on the
    plateau trained walks are predicted slightly better (+0.05 ± 0.02 nats).
  - "Unseen landscapes cost 0.1–0.15 nats" becomes: 0.08–0.11 nats of the model's information gain. The oracle is
    also lower on those landscapes, so the gap grows by ~0.05 nats early and not measurably on the plateau.
- **Figure.** The γ and information-gain lines are visibly smoother on the plateau, and the dN/dS panel is unchanged.

## Cleanup (2026-10-20): expected values, no top-up, no train arm

Before merging, the user asked for something cleaner than the two-stage design. Every panel used 8 lineages per
ligand, and γ and information gain also took the top-up, which held-out clades never got. The user also offered to
drop the train arm, by then already off the figure's toggle.

- **The idea, and the user's question.** The user asked how synonymous frames could help when nonsynonymous steps
  are rare. The answer:
  - **Where the signal is.** The signal about step t is in the keyframe, not in which substitution came next. Every
    keyframe's 162 neighbors are folded. `p_true`, the v2 sampler the lineages were simulated with, gives each
    neighbor's exact probability of being the next substitution.
  - **The two estimators.** The realized estimator keeps a keyframe with probability P(NS | x) and records one draw
    from its nonsynonymous neighbors. The expected estimator weights every keyframe by P(NS | x) and uses its
    neighbors' P-weighted mean. They estimate the same quantity (Rao–Blackwell), but the expected one has neither
    source of noise.
  - **Rarity is not the obstacle.** Nonsynonymous substitutions are 25% at steps 31–100 and 20% at 61–100. The
    weights are even: their effective sample size is ~290 of 400 keyframes per step (the median over all steps) and
    ~260 on the plateau.
  - **Not all mutations.** Candidates are weighted by their chance of fixing next. So this is the distribution of
    realized substitutions, not the all-mutations average rejected under *Definitions*.
  - **The one assumption** is that the lineages follow the oracle's law, which holds by construction (see *Is
    neutral dN/dS 1 on v2?*). The old `ig_oracle_expected` self-check was this same calculation for the oracle.
- **Checks before deciding.** These were read-only: the local `eval/climb.npz`, and seed 0 re-scored in memory on
  the shared server. Plateau jitter is the sd around a 5-step moving average, in nats:

  | | realized, 8 lineages/ligand | realized, + top-up | expected, 8 lineages/ligand |
  |---|---|---|---|
  | model IG, held-out trajectory / ligand | 0.155 / 0.150 | 0.074 / 0.081 | 0.028 / 0.024 |
  | model IG, held-out clade | 0.122 | (no top-up) | 0.035 |
  | model γ (mean), held-out trajectory / ligand | — | 0.131 / 0.122 | 0.047 / 0.044 |
  | oracle IG, held-out trajectory / ligand | 0.143 / 0.138 | 0.053 / 0.062 | 0.017 / 0.015 |

  - **Same rows** (the base only), expected vs realized per step range, with mixed signs:
    - model information gain agrees within 0.035 nats, except held-out clade's thin steps 8–10 (−0.075);
    - the oracle agrees within 0.021.
  - **Walk spread.** At 8 walks per ligand, walks add ~0.024 nats of s.e. to an arm's plateau mean. The sd across
    walks within a ligand is ~0.47–0.51 for the model and the oracle. The 50 ligands add 0.035–0.078. So more walks
    would barely tighten arm comparisons.
  - **Held-out ligand − trajectory on the plateau.** Expected on the base, with s.e. clustered by matched pair:
    model −0.111 ± 0.051, oracle −0.018 ± 0.067, gap +0.093 ± 0.062. Realized with the top-up, these were −0.084,
    −0.084 and −0.000. The difference is the base's atypical walk draw (*Top-up run*), which is now a stated
    limitation.
- **Direct sampling of realized nonsynonymous substitutions, considered and rejected.** Counted from the sequences
  on the shared server:

  | plateau (steps 31–100) | nonsynonymous per ligand-step, median | ligand-steps with < 8 | per step using every lineage |
  |---|---|---|---|
  | held-out trajectory (50 held-out walks per ligand) | 12 (9 at steps 61–100) | 23% (36%) | ≥ 425 |
  | held-out clade (every held-out branch) | 2 | 91% | ≥ 89 |

  - "8 nonsynonymous per ligand" fails late on held-out trajectory, and no realized design reaches 400 per step on
    held-out clade.
  - The cleanest realized design pools every realized nonsynonymous substitution of 50 lineages per ligand and
    keeps dN/dS on the first 8. That needs two samples, a clade caveat and 4–6 h of refolding, for ~0.06 nats of
    plateau jitter.
- **What changed:**
  - `build_climb_set.py` loses the train arm (the build_corpus replay) and the top-up (whole rounds, spare pools,
    `seg_pool`). The kept arms' seeds are unchanged, so their rows and cached folds are the old base's.
  - `climb_score.py` writes per-candidate γ and information gain.
  - `climb_summary.py` computes the expected statistics and keeps the realized ones as a check (`ig_realized`).
  - The top-up's code and run are on the pre-merge branch (cb76937, 94d9a64), not in the merged history.
  - The README loses "train vs held-out trajectory" and the top-up's counts and checks.

### The run (shared server, 2026-10-20)

- **Run tree** `~/nsp-climb/add88dc`, set up like the top-up's: upstream symlinks, the three weights hard-linked
  and verified, and the shared fold cache. `snakemake trellis_climb` took 7 min 10 s:
  - the upstream verifications;
  - assembly of 112,129 keyframes, with 0 folded (2,394/2,394 chunks cached);
  - three scorings at ~3 min each, in parallel;
  - the summary.

  The pin is `derived-climb.sha256 = ae7da3b7…`.
- **Host checks** (scratch `climb_rb_checks.py`, against `~/nsp-climb/cb76937`):
  - the new set's arrays equal the old base rows of clade, trajectory and ligand, in order, and the meta is equal
    less the top-up keys;
  - every row's `omega_model` is exact;
  - the per-candidate values at the realized substitution exactly equal the old realized γ and information gain;
  - the summary's counts, ω and synonymous clock equal the old seam's.
- **On the laptop:**
  - the pin verifies;
  - `climb_summary.py` reproduces the host's summary byte for byte;
  - the seam's promotion changes only `climb.json`;
  - press re-renders only `climb.png`.
- **Reproduced from the merged workflow commit** (ea49fe5, run tree `~/nsp-climb/ea49fe5`, 7 min 27 s):
  - 0 keyframes folded, and the pin verifies;
  - the summary is byte-identical to the committed seam;
  - every score array equals the first run's.
- **The lines.** The 3-seed lines' plateau jitter (sd around a 5-step moving average, steps 41–98), expected vs
  realized on the same keyframes:
  - information gain, model: 0.031 vs 0.109 (held-out clade), 0.025 vs 0.131 (held-out trajectory), 0.021 vs 0.145
    (held-out ligand);
  - information gain, oracle: 0.025 vs 0.119, 0.018 vs 0.144, 0.015 vs 0.136;
  - γ: model 0.045–0.10, oracle 0.16–0.28. The φ-equivalent γ's right tail makes the oracle's γ the noisiest line.

  The smoother oracle line now shows a peak of 2.8–2.9 nats at steps 42–48 on walks, easing to 2.6–2.7 by step
  100; the realized-substitution noise had hidden it.
- **README numbers** (scratch `climb_rb_results.py`, the weighted version of `arm_diffs.py`).
  - Information-gain step-range means move by ≤ 0.04 nats from the top-up's, with two exceptions:
    - held-out ligand's plateau model, 1.25 against 1.31 (the base walks' draw);
    - held-out clade's thin steps 8–10, 1.04 against 1.10.
  - γ moves by ≤ 0.2, except held-out clade's steps 8–10 (24.9 against 24.4).
  - Held-out ligand − trajectory, by step range 1–10 / 11–30 / 31–100, s.e. clustered by matched pair:

    | | model IG | oracle IG | gap |
    |---|---|---|---|
    | 1–10 | −0.077 ± 0.039 | −0.043 ± 0.041 | +0.033 ± 0.022 |
    | 11–30 | −0.068 ± 0.037 | −0.026 ± 0.033 | +0.042 ± 0.032 |
    | 31–100 | −0.182 ± 0.054 | −0.065 ± 0.097 | +0.117 ± 0.067 |

  - Held-out clade − trajectory gap, on the same training ligands: −0.39 ± 0.05 at steps 11–30 and −0.53 ± 0.05 at
    31–100.
