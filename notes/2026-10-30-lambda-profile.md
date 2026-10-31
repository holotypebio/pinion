# λ profile and retraining noise floor for S9 and Rubisco (2026-10-30)

The question: does the best co-train mix λ move with the amount of positive selection and non-equilibrium
dynamics? The S9 recipe sweep picked λ=0.5 (it tried 0, 0.5 and 1), and the Rubisco primary reused it unchanged.
Rubisco has abundant adaptive substitution (median fixed γ +4.55 against S9's −0.07), so if the hunch is right,
Rubisco should prefer λ > 0.5. A hint pointed that way: going from λ=0.5 to λ=1 cost Rubisco 0.07 nats of held-out
nonsynonymous information gain against S9's 0.15, and Rubisco's recall barely moved.

The answer is no. Both proteins prefer λ ≤ 0.5. λ=0.25 is the best point measured for both, and λ=0.75 is worse
than 0.5 for both, by margins well outside the retraining noise floor measured alongside. The final workflow is
in `s9/README.md` and `rubisco/README.md` (*Model ablation*); this note is the lab notebook behind it.

## Design

- **Ablation arms, not the recipe sweep.** Each new arm is the primary recipe with one lever changed, at the
  primary's 10,000-step budget, scored on the same held-out rows with paired clade-bootstrap intervals. The S9
  sweep instead runs 20,000 steps on a cosine schedule, so its 10,000-step points are mid-anneal models rather
  than the primary recipe at another λ: the sweep's narrow λ=0.5 arm reads 1.465 at step 10,000 against the
  primary's 1.528, and its λ=1 arm 1.318 against the ablation's `lambda1` 1.377. The sweep also gives curves
  without intervals.
- **Five points per protein.** `lambda0`, `lambda025` and `lambda075` were added. λ=0.5 is the `primary`, and λ=1 is
  the existing `lambda1` (added 2026-10-29). The five carry a `lambda` key in `ablation.yaml`, and the table build
  collects them into `ablation.json`'s `lambda_profile`.
- **λ=0 drops the μ head.** With no substitution gradient, κ stays at its 1.0 init: κ = exp(log κ), and weight
  decay holds log κ at 0 (the sweep's `nlam0` curve logs κ=1.0 throughout, and so do both new λ=0 curves). A
  contextual μ head would stay at its random init, so `lambda0` sets `model.mu_head: none` (μ≡1), which leaves
  training unchanged. That makes it an uncalibrated readout of a trunk fine-tuned on the narrow MLM corpus,
  scored like `zeroshot`. The user wanted it as the general MLM-only vs co-train comparison.
- **Pre-registered reading.** The metric is held-out nonsynonymous information gain (`ig_ns`), with `ig_aa` as a
  secondary metric. "Rubisco wants λ > 0.5" would mean `lambda075`'s paired Δ vs the primary is above 0 with a 95%
  CI that excludes 0.
- **The noise floor came along for free.** The plan left a retraining noise floor as a decision for after the
  results. Once an 8-GPU host turned up, the λ arms needed only 5 GPUs, so the user chose to add two same-recipe
  re-runs per protein (`seed1`, `seed2`: `train.seed` 1 and 2; the primary ran at manifold's default, 42) on the
  idle GPUs. They are marked `replicate: true`, and the table build reports their spread as `noise_floor`. This
  removes the "no noise floor" caveat from both ablations.

## Code changes

- `ablation.yaml` (both): the five new arms, the `lambda` and `replicate` keys, and header comments.
- `scripts/build_ablation_table.py`: `--manifest`, the `lambda_profile` block, and a measured `noise_floor` block
  built from the replicate arms. It falls back to the old "not measured" text when there are none. Rebuilt from
  the unchanged scores, every existing row comes out identical.
- `scripts/run_ablation.sh`: `SMOKE_EVAL_ARMS` is overridable, to smoke-score `lambda0`. A preset
  `CUDA_VISIBLE_DEVICES` now names the dispatcher's GPUs (lane g runs on the g-th, wrapping), so the S9 and Rubisco
  dispatchers can split one host. Before, it always used GPU g % (all GPUs).
- `s9.smk` / `rubisco.smk`: the table rules pass the manifest.
- Merging used the existing `build_ablation_scores.py --add-arm`, once per arm. All ten arms passed its checks: rows
  line up with the held-out split by `rec`, roles match the committed `ns`, and `ig_aa_code` is reproduced exactly.

Commits on branch `lambda`: `9a42d1a` (λ arms and code), `9aaee4f` (seed arms), then the results commit.

## The run

- **A 2× H100 VM that never came up.** Lambda's first box (2× H100 SXM, 68.209.74.37) passed `nvidia-smi`, but
  CUDA failed with error 802 ("system not yet initialized"). `nvidia-smi -q` showed both GPUs' Fabric State stuck at
  `In Progress`. There were no NVSwitch devices inside the VM, so the fabric is set up by the hypervisor and the
  guest's (disabled) fabric manager can't help. It was still stuck 20 minutes after boot and again 10 minutes after
  a reboot, so the user terminated it. Check: `nvidia-smi -q | grep -A1 Fabric` must read `Completed`.
- **The run host.** Lambda 8× H100 80GB SXM (68.209.72.183), 208 cores, 1.7 TB RAM, fabric `Completed`. Manifold
  `40cf93a` was shipped by `git archive` to `~/manifold-ablation` (uv, python 3.11, torch 2.9.1+cu128), with the
  repo at `9aaee4f`. The inputs were the pinned corpora and narrow MLM streams (shas checked). Neither the primary
  weights nor AWS were needed, since `primary` is not re-scored.
- **Smoke test.** The base recipe's step-0 held-out nonsynonymous IG reproduced the committed curves exactly
  (S9 0.441710, Rubisco 0.202256). Both 20-step λ=0 curves logged κ=1.000, and the S9 λ=0 smoke eval (μ head off)
  wrote a valid bundle.
- **Layout.** Rubisco's five arms ran one per GPU on GPUs 0–4 (`CUDA_VISIBLE_DEVICES=0,1,2,3,4 LANES=5`). S9's five
  ran on GPUs 5–7 (`LANES=5`, so two arms each on GPUs 5 and 6). Everything was launched together at 22:50 UTC.
- **Timing.** S9: `lambda0` alone on its GPU trained in 45 min. The four doubled-up arms took 86–87 min, plus
  5–7 min to score. Rubisco: 124–126 min to train and 18 min to score, every arm. The whole run took **2 h 25 min**
  of wall time.
- **Peak memory.** 45.7 GB per Rubisco GPU, 46.7 GB on each GPU with two S9 arms, and 23.3 GB with one.

## Results

Held-out nonsynonymous information gain (nats). Each Δ is paired against the primary (λ=0.5), with a 95% interval
from resampling held-out clades (S9: 435 clades, 2,329 fixations; Rubisco: 257 clades, 4,657 fixations).

| λ | S9 ig_ns | S9 Δ | Rubisco ig_ns | Rubisco Δ |
|---|---|---|---|---|
| 0 (MLM only, uncalibrated) | 0.747 | −0.781 [−0.996, −0.592] | 1.760 | −0.641 [−0.724, −0.563] |
| 0.25 | 1.571 | +0.043 [+0.005, +0.092] | 2.459 | +0.059 [+0.040, +0.078] |
| 0.5 (primary) | 1.528 | — | 2.400 | — |
| 0.75 | 1.473 | −0.055 [−0.096, −0.009] | 2.347 | −0.053 [−0.070, −0.035] |
| 1 | 1.377 | −0.151 [−0.201, −0.098] | 2.328 | −0.072 [−0.093, −0.050] |

The amino-acid-space column (`ig_aa`) gives the same Δs to within 0.002 for λ ≥ 0.25 (λ=0: S9 −0.761, Rubisco
−0.635). Top-10% recall for
λ = 0.25/0.5/0.75/1: S9 74.6/73.4/71.6/67.7%; Rubisco 83.5/83.1/82.8/82.8% (all Rubisco recall Δs are within
±0.005, inside their intervals).

**The retraining noise floor.** Re-training the λ=0.5 recipe at seeds 1 and 2 gives:

| | primary (seed 42) | seed1 | seed2 | sd | range |
|---|---|---|---|---|---|
| S9 ig_ns | 1.528 | 1.538 | 1.544 | 0.008 | 0.016 |
| Rubisco ig_ns | 2.400 | 2.386 | 2.392 | 0.007 | 0.015 |

Both re-runs land above the primary in S9 and below it in Rubisco. κ varies by retraining from 0.830 to 0.832 in
S9 and from 0.893 to 0.929 in Rubisco. The other arms' clade intervals are two to six times wider than this spread, so
for these arms sampling over held-out clades is the larger uncertainty. The other ablation rows read the same with
the floor in hand: `mu_uniform` (S9 +0.016, Rubisco +0.010) and `loglinear` (+0.029, +0.021) are at most about
2× the range.

### Reading

- **The hypothesis is not supported.** For Rubisco, λ=0.75 is 0.053 below the primary (CI excludes 0) and 0.046
  below the mean of the three λ=0.5 runs, about 3× their range. Both proteins rank 0.25 > 0.5 > 0.75 > 1.
- **λ=0.25 beats λ=0.5 for both.** Against the mean of the three λ=0.5 runs, the gain is +0.034 for S9 and +0.066
  for Rubisco, about 2× and 4× the seed range. So the measured optimum is at or below 0.25. Nothing was run between
  0 and 0.25, and λ=0 is far worse, so the peak lies somewhere in (0, 0.5]. The lattice proteins peaked at λ ≈
  0.2–0.4 (`fig:lambda`, which selected 0.4).
- **The hint was real, but it concerns the λ=1 end, not the optimum.** From 0.25 to 0.75, both profiles fall at the
  same rate (S9 −0.098, Rubisco −0.112). Above 0.75 they part: S9 loses another 0.096 by λ=1, Rubisco only 0.019.
  Dropping MLM entirely costs Rubisco little more than going to 0.75 does, but it still prefers more MLM weight
  than the primary has.
- **What co-training buys.** λ=0 against `zeroshot` is what narrow-MLM fine-tuning alone does to the uncalibrated
  readout (κ=1, μ≡1): S9 0.546 → 0.747 (+0.20), Rubisco 0.305 → 1.760 (+1.45). The rbcL MLM corpus is one tree's
  sequences, so its masked conditionals already carry much of the phylogenetic profile. Co-training on
  substitutions then adds another 0.78 (S9) and 0.64 (Rubisco) over λ=0.

## Consequences and open items

- The manuscript's statement that λ=0.5 beats both pure MLM and pure substitution holds for both proteins. Its λ=1
  numbers (−0.15 S9, −0.07 Rubisco) are unchanged.
- The primary λ=0.5 is not the best measured mix: λ=0.25 is better by ~0.03 (S9) and ~0.07 (Rubisco) nats of
  held-out nonsynonymous IG. Re-training both primaries at 0.25 would change every downstream figure. Stating it
  as a limitation is the cheaper option. The user decides.
- Not examined: how the fitness-effect distributions (median fixed γ, the adaptive share) move with λ. Each arm's
  `dfe.json` is in the gitignored `<protein>/data/ablation/<arm>/` bundles pulled back from the host, if that
  becomes a question. The arm weights were not kept (ablation policy); the host is terminated after the pull.
