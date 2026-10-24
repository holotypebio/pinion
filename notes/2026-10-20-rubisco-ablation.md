# Rubisco model ablation (2026-10-20)

The S9 one-lever ablation (`notes/2026-10-20-s9-ablation.md`), repeated against the rubisco primary: the committed
rbcL model (weights `8842723f…`) behind `fig:rubisco-fitness-effects` and `fig:rubisco-context-dependence`. Same six
arms, same overrides, same manifold ref, same metrics and the same clade bootstrap, so the two tables read side by
side. The final workflow and the reproduce commands are in `rubisco/README.md` (*Model ablation*); this is the lab
notebook behind it.

Code: manifold branch `s9-ablation` (`40cf93a`, unchanged from the S9 run). In this repo, `9e7c96d`…`4e97a83` on
the pre-merge branch `ablation`, on top of the S9 commits. Run host: the S9 ablation's Lambda H100 80GB.

## Arms and decisions

| arm | lever |
|---|---|
| `primary` | nothing — the committed recipe, re-scored as the anchor |
| `zeroshot` | no fine-tuning: raw ESM-C, κ=1, μ≡1 |
| `frozen` | the ESM-C trunk frozen; only the readout learns |
| `mu_uniform` | no contextual mutation-spectrum head (μ≡1) |
| `loglinear` | selection as exp(κℓ) instead of the Kimura fixation probability φ(κℓ) |
| `aa` | amino acids only: no codons, no synonymous change, 19·L candidates |

- **Exactly the S9 arms, so no seed arms.** S9 dropped its two same-recipe re-runs mid-run; repeating the experiment
  means repeating that too, so there is no retraining noise floor here either and every interval is sampling only.
- **Copies for the run, one shared copy for the merge.** The run used copies of the three S9 scripts in
  `rubisco/scripts/` with the rubisco specifics swapped in (one tree instead of five, the rbcL anchor, `rubisco/`
  paths), which left the finished S9 branch untouched. Before merging both ablations moved onto one shared copy in
  `scripts/` (*Cleanup before merging*, below). Every assertion is unchanged.
- **The amino-acid arm trains one epoch over its own records**, the S9 rule: 59,036 nonsynonymous train records at
  batch 16 are 3,690 steps, rounded to **3,700**, with a card eval every **185** steps (the 20 intervals every other
  arm has). It makes ~1.6 passes over the narrow MLM corpus (37,194 sequences) against ~4.3 for the 10,000-step arms.
  S9's ratio was 0.8 against 3.8, so the rehearsal confound is milder here, but it is still there.
- **One lane.** The rbcL recipe peaks at ~46 GB at batch 16 against S9's ~31 GB, so two fine-tuning arms do not fit
  on one 80 GB card. S9 found the GPU SM-bound anyway, so a second lane would only overlap the serial overhead.
- **Weights are not published**, as for S9.

## Definitions

As in the S9 note: nonsynonymous information gain is computed in the nonsynonymous-only candidate pool; the
amino-acid-space columns sum each nonsynonymous candidate's probability onto the 19·L grid; `ig_aa_code` is the
genetic code alone on that grid. The bootstrap unit is the held-out clade, a maximal connected block of held-out
nodes, with 2,000 replicates and seed 0.

- **Counts.** The rbcL tree holds 8,367 held-out nodes in 273 clades. The corpus's 10,833 held-out records sit on
  4,830 of those branches, in **268** clades, **257** of which carry an amino-acid-changing fixation (4,657 rows). That
  is fewer resampling units than S9's 640 / 435, so expect wider intervals.
- **A unit that differs from Analysis 1.** `context_gain.py`'s ΔI interval resamples taxonomic *families* (136). The
  ablation follows the S9 ablation and resamples held-out clades, so the two kinds of interval are not
  interchangeable.

## Verification

Everything below is measured, not assumed:

- **Default identity, three ways, as for S9.**
  - Parsing and collating all 10,833 held-out records hashes identically under `418d96d` (the primary's
    `65c6db7` plus a `callbacks.py` change) and under the ablation ref `40cf93a` (digest `8005eb7e…`).
  - The smoke `base` arm's step-0 held-out nonsynonymous IG reproduces the committed card curve **exactly**:
    0.20225598065351244, every digit. So does the frozen smoke arm's step 0, as it should, since freezing does not
    touch the step-0 model.
  - The re-scored primary reproduces the committed bundle bit for bit, row by row (*Results*).
- **The host's manifold** is the `40cf93a` export. All eight files that commit touches hash identically to
  `git show 40cf93a:<path>`.
- **`frozen`**: 368/368 trunk tensors bit-identical to pretrained ESM-C, and bit-identical to the S9 frozen arm's
  trunk. *Gotcha:* `~/check_frozen.py` must run with a GPU visible. With `CUDA_VISIBLE_DEVICES=""` its freshly built
  reference ESM-C does not match the checkpoints. It reported all 368 trunk tensors as changed (none within 1e-5)
  for the rubisco frozen checkpoint, whose trunk is bit-identical to the S9 frozen arm's. With the GPU visible, the
  same checkpoint reads 368/368 identical.
- **`mu_uniform`** and **`aa`**, smoke and real checkpoints alike: zero `mu_head.*` tensors, `readout.log_mu`
  exactly 0.
- **`aa`**: the 19·L projection is the identity on the arm's own candidate set, on the smoke arm's GPU output and
  again on the real bundle. `rq_aa` equals `rq_ns` on all 4,657 rows, `ig_aa` equals `ig_ns` to 1.7e-7, and
  `ig_aa_code` is 0.
- **One lever per checkpoint.** Each `config.json`, smoke and real, differs from the base recipe's in exactly its
  own lever: `freeze`, `mu_head`, `fixation`, or `alphabet` (`aa` also sets `mu_head=none`, which `alphabet=aa`
  requires).
- **GPU** (nvidia-smi, polled every 10 s): the smoke run peaked at 45,401 MiB and the full run at 45,701 MiB, of
  81,559. One lane it is.

## The run

The S9 ablation's Lambda H100 80GB, `LANES=1` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Started
06:00 UTC, last bundle 14:46 UTC: 8 h 46 min for the six arms.

Measured: a full fine-tuning arm trains at ~3.0–3.1 it/s alone on the card, the frozen arm at ~8.0 it/s. Each
in-training card eval takes ~2 min 57 s on rbcL (S9: ~30 s), so the 20 of them are about an hour, half of each
~2 h fine-tuning arm. Each `eval-card` pass takes 13–18 min (S9: 4–7 min).

## The mutation spectrum against selection: S9's reading, repeated

S9 explained why uniform μ costs so little with three measurements, all from the primary's own rows. The same
three on rbcL:

1. **What μ buys by itself**, from the γ = 0 decomposition each row carries, after subtracting the
   log(C/C_valid) = 0.0451 nats that any model gets just for excluding stop codons from the pool:

   | pool | genuine μ-only IG | μ-only rank quantile | S9 |
   |---|---|---|---|
   | full (synonymous included) | **+0.114** | 0.346 | +0.141, 0.328 |
   | nonsynonymous-only | **−0.144** | 0.452 (0.5 = chance) | −0.108, 0.428 |

   As in S9, within the nonsynonymous pool the mutation spectrum alone is worse than uniform. The 0.0451 term
   is the full-pool "μ-only" reading of both μ-free arms (zeroshot and mu_uniform), and both read exactly
   0.0000 in the nonsynonymous pool, where every candidate is valid.

2. **The DFE.** Of the 95,787,747 available nonsynonymous changes the median has γ = −5.43, and 3.3% have
   γ > 0 (S9: −7.96, 2.2%). That part repeats. The fixed changes do not. Of the 4,657 held-out nonsynonymous
   fixations the median is **+4.14** and **71.2%** have γ > 0 (committed card curve, step 10,000). S9's held-out
   figures are −1.21 and 31.2%. Pooling train and test, rbcL reads +4.55 and 73.5% of 63,693, against S9's
   −0.07 and 48.7%. So the model reads most rbcL fixations as moves to a residue it prefers over the parent's,
   where S9's mostly were not. This γ is the model's, not a measured fitness, and a model that predicts the
   fixations well will score them higher than the average available change anyway.

3. **The arm.** S9's argument predicts that dropping μ costs in the full pool and nothing in the
   nonsynonymous pool. The DFE difference above made that worth testing, not assuming. It holds, on the
   committed table's clade intervals:

   | | primary | mu_uniform | Δ [95%] |
   |---|---|---|---|
   | full-pool IG | 1.5077 | 1.3327 | **−0.175** [−0.195, −0.155] |
   | nonsyn-only IG | 2.4001 | 2.4100 | +0.010 [−0.008, +0.030] |
   | nonsyn recall@10% | 0.8312 | 0.8314 | +0.000 [−0.004, +0.004] |
   | amino-acid-space IG | 3.5903 | 3.6058 | +0.015 [−0.002, +0.034] |

   κ moves a little more than in S9 (0.842 against 0.893; S9 0.817 against 0.830).

S9's corroborating detail is much weaker here. Its frozen arm's μ head learned a far stronger full-pool μ
signal than the primary's (+0.319 against +0.177 before the nonsense term). On rbcL it is +0.181 against
+0.159. In the nonsynonymous pool the frozen arm's μ-only reading is −0.045 against the primary's −0.144.

## Results

Final, from the committed `rubisco/source-data/ablation/ablation.json`. Every number is a mean over the same
4,657 held-out nonsynonymous fixations (10,833 records for the full pool), paired, with 95% intervals from
resampling the 257 (nonsynonymous) / 268 (all) held-out clades that carry rows. The re-scored primary reproduces
the committed bundle bit for bit: every held-out row's `ig`, `ig_ns`, `rq` and `rq_ns` is identical. (Before the
cleanup the join compared against the anchor numbers rounded to four decimals and reported Δ +4.3e-6, +2.2e-5 and
+4.6e-5, which was the rounding.)

| arm | all-sub IG | nonsyn IG | recall@10% | AA-space IG | AA recall | κ |
|---|---|---|---|---|---|---|
| primary | 1.5077 | 2.4001 | 0.8312 | 3.5903 | 0.9229 | 0.893 |
| zeroshot | 0.3296 (−1.178) | 0.3048 (−2.095) | 0.5005 (−0.331) | 1.5005 (−2.090) | 0.8308 (−0.092) | 1.000 |
| frozen | 0.7449 (−0.763) | 0.7088 (−1.691) | 0.4584 (−0.373) | 1.8975 (−1.693) | 0.8102 (−0.113) | 0.533 |
| mu_uniform | 1.3327 (−0.175) | 2.4100 (+0.010) | 0.8314 (+0.000) | 3.6058 (+0.015) | 0.9208 (−0.002) | 0.842 |
| loglinear | 1.5170 (+0.009) | 2.4210 (+0.021) | 0.8289 (−0.002) | 3.6125 (+0.022) | 0.9236 (+0.001) | 0.661 |
| aa | – | – | – | 3.5210 (−0.069) | 0.9150 (−0.008) | 1.006 |

Genetic code alone (amino-acid space, no model): **1.1957** [1.184, 1.208].

Intervals on the deltas that decide the readings:

| arm | metric | Δ | 95% interval |
|---|---|---|---|
| zeroshot | nonsyn IG | −2.095 | [−2.208, −1.983] |
| frozen | nonsyn IG | −1.691 | [−1.823, −1.556] |
| mu_uniform | full-pool IG | **−0.175** | [−0.195, −0.155] |
| mu_uniform | nonsyn IG | +0.010 | [−0.008, +0.030] |
| loglinear | nonsyn IG | +0.021 | [+0.003, +0.040] |
| loglinear | full-pool IG | +0.009 | [+0.001, +0.018] |
| aa | AA-space IG | **−0.069** | [−0.094, −0.046] |
| aa | AA recall | −0.008 | [−0.013, −0.003] |

Four readings, each set against S9's:

1. **Fine-tuning the trunk is nearly the whole model, but less completely than in S9.** Zero-shot ESM-C is
   2.10 nats below the primary (S9: 0.98). Freezing the trunk and letting κ and the mutation spectrum fit
   recovers **0.40 of those 2.10 nats** (S9: 0.07 of 0.98). Unlike S9, the frozen arm's κ does not land on the
   primary's: 0.533 against 0.893 (S9 0.842 against 0.830). Open, and not investigated here: the frozen arm's
   top-10% recall (0.458) sits *below* zero-shot's (0.501) although its information gain is more than double
   (0.709 against 0.305), and the same holds in amino-acid space (0.810 against 0.831).
2. **The contextual μ head earns its place on nucleotides, not on proteins**, as in S9. Dropping it costs 0.175
   nats on the full pool (S9 0.226) and nothing on the nonsynonymous pool (S9 +0.016). It holds although
   rbcL's fixed changes sit on the other side of γ = 0 from S9's (see above).
3. **The Kimura law does not matter for the trained model, but it does matter for κ.** Log-linear selection
   scores +0.021 nats on the nonsynonymous pool, with an interval that just clears zero, and +0.009 on the full
   pool. Recall does not move. With no noise floor that difference cannot be told from retraining
   variability. S9's was +0.029 [−0.011, +0.082]: two positive draws of similar size, not a measurement of
   the law. κ settles at **0.661** against the primary's 0.893 (S9 0.613 against 0.830). It falls
   1.00 → 0.74 (step 500) → 0.68 (1,000) → 0.64 (3,000) and then drifts up to 0.66, while the primary's dips
   to 0.76 at step 1,500 and climbs back to 0.89. So, as in S9, the fitted selection scale is not comparable
   across the two laws. Before training the law matters: at step 0 (κ = 1, untrained trunk) log-linear scores
   **−1.934** against the Kimura readout's +0.202, below the uniform baseline (S9: −0.948 against +0.442).
4. **Amino acids alone cost 0.069 nats in amino-acid space**, a third of S9's 0.209, with AA recall down 0.008.
   The arm's caveats are milder than S9's: 3,700 steps against 10,000 (S9 2,000) and ~1.6 passes over the
   narrow MLM corpus against ~4.3 (S9 ~0.8 against ~3.8). S9's overfitting signature is absent. After its one
   epoch the train–test gap is +0.231, where the primary's is 0.235 at step 7,000 and 0.254 at the end (S9's
   aa gap +0.565 exceeded the primary's at 7,000). The held-out curve flattens over its last 370 steps
   (3.516 at step 3,330, 3.521 at 3,700); whether a longer run would close the gap is untested. As in S9,
   the step-0 value (0.794) sits *below* the 1.1957 genetic-code floor.

### Side by side with S9

| | S9 | rbcL |
|---|---|---|
| held-out nonsyn fixations / clades | 2,329 / 435 | 4,657 / 257 |
| zeroshot, nonsyn IG Δ | −0.982 | −2.095 |
| frozen recovers (of the zero-shot gap) | 0.07 of 0.98 | 0.40 of 2.10 |
| frozen κ / primary κ | 0.842 / 0.830 | 0.533 / 0.893 |
| mu_uniform Δ, full / nonsyn | −0.226 / +0.016 | −0.175 / +0.010 |
| loglinear Δ, nonsyn | +0.029 [−0.011, +0.082] | +0.021 [+0.003, +0.040] |
| loglinear κ | 0.613 | 0.661 |
| loglinear step 0 / Kimura step 0 | −0.948 / +0.442 | −1.934 / +0.202 |
| aa Δ, AA-space IG | −0.209 [−0.269, −0.149] | −0.069 [−0.094, −0.046] |
| aa step 0 / genetic-code floor | 1.056 / 1.2095 | 0.794 / 1.1957 |

### Run log

| arm | trained | scored |
|---|---|---|
| primary | — (pinned weights) | 18 min |
| zeroshot | — (`init`) | 17 min |
| frozen | 90 min | 17 min |
| mu_uniform | 123 min | 18 min |
| loglinear | 125 min | 18 min |
| aa | 81 min (3,700 steps) | 13 min |

## Fitness effects under the log-linear and amino-acid arms (2026-10-21)

The log-linear arm's near-tie with Kimura (+0.021 nats) raised a question. Does the fixation law matter for the fitness
effects, as opposed to the information gain? To find out, a third **Model** option was first added to the main
fitness-effects figure (reverted before merging; neither commit is in the history): the `loglinear` arm through
every panel. Panel D drew that model's dN/dS per γ class against both φ(γ) and exp(γ), and panel E showed its
tree-tile expectation.
It added three seams (`strat.loglinear.json`, `dfe.loglinear.json`, `dnds.loglinear.json`) and a `--law loglinear` mode
in `dnds_calibration.py`. The tile correlation was ρ = 0.81 under either law, so dN/dS calibration cannot pick the law.
Panel C could: under log-linear, the realized fixations' γ collapses toward the drift band.

The amino-acid arm was then put through the same panel C as a one-off. Its own bundle counts all 19·L changes, so it
cannot sit beside the primary's pool directly. Its available pool was re-scored from its per-node dump (`logp.aa.npz`,
run on the host with `--mu-head none`) over the primary's candidates. The user's reading was that both arms perform
close to the primary but harm legibility: they shrink the γ of the positively selected changes. The figure was
therefore moved out of the main text, and the main figure is unchanged. `strat.loglinear.json`,
`dnds.loglinear.json` and `--law loglinear` were dropped, while `dfe.loglinear.json` stayed as the supplement's source
data. The comparison became a static supplementary SVG (rubisco README, *Fitness effects under the log-linear and
amino-acid arms*). The figure has two rows, log-linear and amino acids. Each row has the primary's panel C, the arm's,
and a hexbin of fixed γ under the arm against the primary's.

**Verification of the re-scored pool** (`rubisco/scripts/matched_pool_dfe.py`). Every dump yields 30,815
distinct parent ORFs from the corpus's 31,957 parents and 95,787,747 available changes, exactly the primary's
`n_background_full`. The script was run on the primary's own dump and on the log-linear arm's, and each
background sample was compared with the one eval-card committed:

| dump | available median, re-scored / committed | two-sample KS D (p) |
|---|---|---|
| primary `logp.npz` | −5.435 / −5.427 | 0.0034 (0.21) |
| loglinear `logp.loglinear.npz` | −3.633 / −3.631 | 0.0023 (0.67) |

So the re-scored pool is eval-card's pool, and the amino-acid row compares like with like.

**Readings.** Fixed changes, 63,693 in every row:

| model | κ | available median γ | fixed median γ | fixed share γ > 0 | fixed max γ | Spearman ρ with primary |
|---|---|---|---|---|---|---|
| primary | 0.893 | −5.43 | 4.55 | 73.5% | 48.1 | — |
| log-linear | 0.661 | −3.63 | 1.57 | 73.3% | 5.5 | 0.97 |
| amino acids | 1.006 | −7.90 | −0.83 | 39.3% | 9.1 | 0.87 |

Log-linear keeps the primary's ranking and its share of positive effects but compresses their size:
exp(γ) overshoots φ(γ) ≈ γ for large γ, so matching log rates gives γ_log-linear ≈ log γ_Kimura (log 48 ≈ 3.9,
against an observed maximum of 5.5). Amino acids loses ranking and sign as well. The
available pool sits further out (median −7.90), and fewer than half the fixations come out positive.

## Cleanup before merging (2026-10-23)

The pre-merge branch `ablation` (`6b2e815`…`4e97a83`) was rebuilt as four commits on `main`: the S9 ablation, the
rubisco ablation, this supplement, and the two notes. Two changes to the code. Neither changes a number.

- **One shared copy of the scripts.** `scripts/run_ablation.sh <analysis>`, `scripts/build_ablation_scores.py`
  and `scripts/build_ablation_table.py` replace the two per-analysis copies.
  - The join takes the corpus and the tree(s) as arguments from each analysis's Snakemake rule.
  - It reads the anchor from the committed `strat.json` rather than from four-decimal constants.
- **The seed-arm machinery is gone.** The dropped noise-floor arms had left a `role` on every arm and an unused
  `role: noise` branch in the table build. Both are removed. The table still records `noise_floor.measured: false`
  with its note.

Verified on the laptop from the bundles on disk:
- Both joins pass every assertion, and the anchor Δ is exactly 0.
- Each `scores.json` is byte-identical to the run's once `role` is dropped, and the curves are byte-identical.
- Each `ablation.json` is identical apart from `role` and `generated_by`.
- Dry runs of the old and new dispatchers print identical commands, normal and smoke, for both analyses.
- The supplement SVG rebuilds byte-identical.
