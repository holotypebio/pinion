# Rubisco: rbcL substitution analysis

Co-train an ESMC substitution predictor on realized substitutions in green-plant **rbcL** (the Rubisco large
subunit; one codon-aware full-CDS phylogeny across Viridiplantae, analysis `rubisco-nt-full-rbcL`),
against a narrow rbcL-specific MLM rehearsal corpus. Then score it with the held-out report card and carry
per-branch fitness back onto the tree. This is the [S9 primary](../s9/README.md) recipe applied unchanged: λ=0.5,
~1 epoch, contextual μ, one κ, block dropout off, mask-only MLM. The heavy co-train and scoring run with
[`manifold`](https://github.com/holotypebio/manifold) on a CUDA GPU host.

## Layout

```
configs/
  rubisco.yaml            # manifold recipe = s9/configs/s9.yaml with only group/run_name/project changed
  substitutions.yaml      # the substitutions prep stage's settings for rbcL (public S3 prefix, gene)
scripts/                  # the context analyses, the ablation's DFE supplement, the context figure build
source-data/              # VERSIONED
  corpus.pin.yaml         # the one source, rbcL: input tree, labeled tree (+ analysis) and corpus, all in the public
                          #   bucket holotypebio-pinion + the narrow MLM corpus sha + the 8RUC structure
  prep/                   # the prep gate's references: rbcL.sha256 (content digests), rbcL.meta.json
  model.pin.yaml          # trained weights in the public bucket, keyed by protein: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
                          #   + the context-free additive baseline: strat.additive.json, dfe.additive.json
                          #   + the synonymous yardstick: dnds.json
                          #   + two ablation arms' DFE (the supplementary figure): dfe.loglinear.json, dfe.aa.json
  context/                # committed context-dependence seam: context_gain.json (Analysis 1) +
                          #   preference_embedding.json (Analysis 2: per-node PCA/UMAP + positive-selection counts) +
                          #   c4_convergence.json (C3->C4 landscape convergence) +
                          #   effect_shifts.json, effect_shifts.branches.tsv (Analysis 3: branch effect shifts)
  ablation/               # the one-lever model ablation: ablation.yaml (arms) + scores.json, curves/ (promoted
                          #   seam) + ablation.json (the table, built from scores.json)
data/                     # GITIGNORED: the model stage's corpora, tree, runs, weights, bundle; the analyses' outputs
```

The model itself comes from the shared [model stage](../model/README.md) (`model/model.smk`, entry
`proteins.rubisco` in `config.yaml`): it fetches the source, pools it, builds the narrow MLM and scoring corpora,
trains, scores and dumps on the GPU host, and publishes the weights. `rubisco.smk` holds only the analyses that
start from those outputs. As for S9, the reproducibility seams under `source-data/` have no producing rule: they
are promoted from `data/` by hand.

## How it differs from S9

- **One source.** `proteins.rubisco.sources` is `[rbcL]`. Its records already carry the recipe's group
  `rubisco-nt-full-rbcL` (one κ), so the pool of this one source is its corpus record for record (recompressed, so
  the `.zst` bytes differ), and there is no
  broad atlas rehearsal. rbcL is also the one scored tree.
- **Inputs:** 166,006 records (155,173 train / 10,833 test; 63,693 nonsynonymous) from a 53,934-tip tree
  (91,638 nodes). The `rubisco` repo makes this final tree from its 61,193-tip build: rooted between Chlorophyta
  and Streptophyta, and capped at 4 leaf children per node.
- **Steps:** one epoch is 9,698 steps at batch 16. The recipe keeps S9's 10,000 (= 1.03 epochs), so the cosine
  schedule and the 500-step card-eval cadence match. Card evals fire only on multiples of `card_eval_steps`, and
  `model_select_ckpt` needs one at the saved step.
- **Sequence length:** rbcL is ~475 aa vs S9's ~130, so training costs several times more per step.
- **Upstream build:** the tree comes from the curated build in the `rubisco` repo (reviewed exclusions, IQ-TREE
  inside literature backbone constraints; every node carries a `pathway` C3/C4/CAM/C3-C4 label).
  - The pinned input is that repo's final tree (2026-11-22), browsable at
    [nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL](https://nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL).
  - Until then the input was the 2026-10-13 full tree, capped here. The final tree equals that capped tree apart
    from display metadata, and gives the byte-identical corpus.
  - [`substitutions/README.md`](../substitutions/README.md#public-data) shows how to check a Nextstrain copy.
- **Corpus build:** the labeled tree and corpus are rebuilt from that tree by the
  [substitutions prep stage](../substitutions/README.md) (`snakemake --cores 4 rubisco_prep`, under a minute). Its
  gate checks them byte for byte against `corpus.pin.yaml`. The input tree, labeled tree and corpus are public:
  `https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/{tree.json,auspice.json,substitutions.jsonl.zst}`.

## Reproduce

There are four tiers:

- **Figure data from the committed seams.** After step 1, run `snakemake --cores 1 rubisco` (minutes). It fetches
  the pinned tree, which the context figure reads.
- **Laptop analyses from the published weights and dump.** Run `rubisco_inputs` with `retrain=false` (step 2).
  Then all of step 6 and the annotated trees (step 8) need no GPU.
  - Analysis 1 needs only the weights.
  - Analyses 2–3, the C3→C4 convergence and the dN/dS yardstick also read the GPU step's per-node dump
    (`rubisco/data/bundle/logp.rbcL.npz`, ~1 GB). The dump is pinned and public like the weights, and a laptop
    fetches it on first use (`model_fetch_logp`).
- **Re-score the pinned weights (`retrain=false`).** Steps 1–8, without training.
- **Retrain from scratch (`retrain=true`, the default).** Steps 1–8: about 3 h on one H100 for the primary model
  (step 4), plus ~26 h for the ablation at one arm at a time (step 7).

The GPU steps also need [`manifold`](https://github.com/holotypebio/manifold).

Run every command from the repo root: the laptop checkout, or `~/pinion` on the host. In every
laptop shell, first set:

```
P=rubisco
HOST=ubuntu@<ip>                     # ssh destination of the GPU host
export AWS_PROFILE=holotype          # holotype AWS access only; skip without it
```

Without that AWS profile, skip the `export`: an unknown profile makes every `aws` command fail, even unsigned ones.
Instead, put `aws_no_sign_request=true` in each laptop command's `--config`, alongside any other settings:
`--config retrain=false aws_no_sign_request=true`. A second `--config` silently replaces the first.

Everything rubisco's laptop steps fetch is public: the tree, labeled tree and corpus, and the trained weights and
card curve. So `rubisco_prep`, `rubisco_inputs` (with or without `retrain=false`) and `rubisco` all work this way.
The weights are at `https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/weights/model.safetensors`.

### 1–5. The model (laptop, then host, then laptop)

Follow [the model runbook](../model/README.md#reproduce), steps 1–5, with `P=rubisco`:

1. Laptop setup.
2. `snakemake --cores 4 rubisco_inputs`, adding `--config retrain=false` to also fetch the pinned weights.
3. Stage the host with `rubisco/data/host-inputs.txt`.
4. `rubisco_gpu --config gpu=true` on the host.
5. Pull back, publish (`rubisco_publish_weights`, retrain only), promote the eval seam and run
   `rubisco_auspice_fitness`.

Specific to rbcL:

- **Memory:** the recipe peaks at ~46–48 GB at batch 16 (45.7 GB measured on an ablation arm), so a 40 GB A100
  does not fit.
- **The dump:** `rubisco_gpu` also writes `rubisco/data/bundle/logp.rbcL.npz` (~1 GB). It holds every node's
  per-site 20-amino-acid log-probabilities and feeds Analyses 2–3, the C3→C4 convergence and the dN/dS yardstick.
  Step 5's rsync of `data/bundle/` brings it back.
  - **Publishing:** it is pinned in `model.pin.yaml` (`logp_rbcL`) and public, so step 5's
    `rubisco_publish_weights` republishes it after a retrain or re-score.
  - **Pairing check:** the dump records the weights it came from (`ckpt_sha16`), and publishing refuses a dump
    that doesn't match the pinned weights.
  - **Laptop without the rsync:** it fetches the pinned dump instead.
- **Time:** the committed model took 2 h 48 min through `model_score_gamma` on one H100 SXM, 2 h 5 min of it
  training.

### 6. Context analyses (laptop)

Each analysis writes the gitignored `rubisco/data/context/` and is then promoted. They run in this order because
later ones read seams that earlier ones promoted: the additive baseline's β in `context_gain.json`, and
`dfe.additive.json` as an anchor. All run on CPU; the mutation-spectrum head uses MPS when available. Times are
for an Apple-silicon laptop.

```
# laptop
# Analysis 1: the context-free additive baseline (~25 min)
snakemake --cores 8 rubisco_context_gain
cp rubisco/data/context/context_gain.json rubisco/source-data/context/
cp rubisco/data/context/{strat,dfe}.additive.json rubisco/source-data/fitness-effects/

# Analysis 2: the preference-profile embedding (~8 min)
snakemake --cores 1 rubisco_preference_profiles
cp rubisco/data/context/preference_embedding.json rubisco/source-data/context/

# Analysis 3: effect shifts (~4 min; fetches 8RUC from RCSB, pinned in corpus.pin.yaml)
snakemake --cores 8 rubisco_effect_shifts
cp rubisco/data/context/effect_shifts.{json,branches.tsv} rubisco/source-data/context/

# C3→C4 landscape convergence
snakemake --cores 4 rubisco_c4_convergence
cp rubisco/data/context/c4_convergence.json rubisco/source-data/context/

# the synonymous yardstick (dN/dS, ~2 min)
python rubisco/scripts/dnds_calibration.py self-test
snakemake --cores 8 rubisco_dnds
cp rubisco/data/context/dnds.json rubisco/source-data/fitness-effects/
```

### 7. Model ablation (host, then laptop)

The ablation needs a second manifold environment at `ablation.yaml`'s `manifold_ref` (`40cf93a`, branch
`s9-ablation`), which adds the three flags the arms set. It runs on the step-4 host, which already holds the
inputs and the primary's weights. The dispatcher checks those weights against `weights.sha256` in `ablation.yaml`.
After a retrain, first set that value to the new sha256 in `model.pin.yaml`, then re-ship the file with
`rsync -aR rubisco/source-data/ablation/ablation.yaml $HOST:pinion/`. The host can run the ablation
while the laptop does step 6.

```
# laptop
ABL=$(python -c "import yaml; print(yaml.safe_load(open('rubisco/source-data/ablation/ablation.yaml'))['manifold_ref'])")
git -C ../manifold archive --format=tar $ABL | ssh $HOST 'mkdir -p ~/manifold-ablation && tar -x -C ~/manifold-ablation'
```

```
# host
cd ~/manifold-ablation && ~/.local/bin/uv sync --extra esmc --python 3.11 && ~/.local/bin/uv pip install httpx
cd ~/pinion

# Pre-flight: 20 steps per training arm, plus the unmodified base recipe end to end (its step-0 held-out
# nonsynonymous information gain must land on the committed card curve's 0.2023), plus an eval of the two arms
# whose scoring path is new. Nothing it writes collides with the real run.
SMOKE=1 bash scripts/run_ablation.sh rubisco 2>&1 | tee logs/rubisco/ablation_smoke.out

# The real run: 10 trainings + 12 evals, one arm at a time (~26 h on one H100). The rbcL recipe peaks at ~46-48 GB,
# so two fine-tuning arms do not fit on one 80 GB card; on a multi-GPU host, LANES=N runs one arm per GPU.
# DRY_RUN=1 prints the per-arm commands.
LANES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh rubisco > logs/rubisco/ablation.out 2>&1 < /dev/null &
tail -f logs/rubisco/ablation.out      # ends "=== ablation finished: all 12 arms trained and scored ==="

# Then the aa arm's per-node dump (~1 GB), in the ablation's env, for the supplementary figure:
~/manifold-ablation/.venv/bin/python scripts/dump_logp.py --auspice rubisco/data/auspice/rbcL.auspice.json \
    --ckpt rubisco/data/runs/rubisco_ab_aa/model.safetensors --corpus rubisco/data/substitutions.jsonl.zst \
    --mu-head none --out rubisco/data/bundle/logp.aa.npz
```

```
# laptop
rsync -a $HOST:pinion/rubisco/data/ablation/ rubisco/data/ablation/   # one bundle per arm
rsync -a $HOST:pinion/rubisco/data/bundle/logp.aa.npz rubisco/data/bundle/
snakemake --cores 1 rubisco_ablation_scores rubisco_ablation_aa_dfe
cp rubisco/data/ablation/scores.json rubisco/source-data/ablation/
cp rubisco/data/ablation/curves/*.jsonl rubisco/source-data/ablation/curves/
cp rubisco/data/ablation/aa/dfe.matched.json rubisco/source-data/fitness-effects/dfe.aa.json
cp rubisco/data/ablation/loglinear/dfe.json rubisco/source-data/fitness-effects/dfe.loglinear.json
```

New arms are added to the committed ablation the way the S9 runbook describes: train and score only them
with `ARMS_ONLY`, then merge each into the committed `scores.json` with `build_ablation_scores.py --add-arm`
(checked against that file, no corpus or tree needed). `CUDA_VISIBLE_DEVICES` gives the dispatcher its GPUs, so
the Rubisco and S9 dispatchers can split one multi-GPU host:

```bash
# host: five arms, one per GPU on GPUs 0-4
CUDA_VISIBLE_DEVICES=0,1,2,3,4 LANES=5 ARMS_ONLY="seed1 seed2 lambda0 lambda025 lambda075" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh rubisco > logs/rubisco/ablation_lambda.out 2>&1 < /dev/null &
```

```bash
# laptop
for arm in seed1 seed2 lambda0 lambda025 lambda075; do
    rsync -a "$HOST:pinion/rubisco/data/ablation/$arm/" "rubisco/data/ablation/$arm/"
    python scripts/build_ablation_scores.py --manifest rubisco/source-data/ablation/ablation.yaml \
        --bundles rubisco/data/ablation --out rubisco/source-data/ablation/scores.json --add-arm "$arm"
done
snakemake --cores 1 rubisco/source-data/ablation/ablation.json
```

### 8. Build the figure data and the annotated trees, then commit (laptop)

```
# laptop
snakemake --cores 1 rubisco                     # figure data, ablation table, supplementary SVG
snakemake --cores 1 rubisco_auspice_embedding   # rubisco/data/auspice/rbcL.embedding.auspice.json (gitignored)
git status --short rubisco/source-data manuscript/viz manuscript/figures
```

`snakemake rubisco` writes:

- `manuscript/viz/fitness-effects/data/rubisco.json` (`?dataset=rubisco`), and updates the rubisco entry in the
  shared `manuscript/viz/fitness-effects/meta.json`;
- `manuscript/viz/context-dependence/data/rubisco.json`, and updates `manuscript/viz/context-dependence/meta.json`;
- `source-data/ablation/ablation.json`;
- `manuscript/figures/rubisco-ablation-fitness-effects.svg`.

`rubisco_auspice_embedding` first writes the fitness-annotated tree (`rbcL.fitness.auspice.json`), then adds the
embedding, the effect shifts and the palette. Commit the promoted seams with the rebuilt figure data, and also
`model.pin.yaml` and `ablation.yaml` after a retrain.

## Auspice fitness annotation

The fitness annotation comes from the [model stage](../model/README.md), as for S9. It scores an uncapped
per-branch corpus rebuilt from the tree by the vendored builder, so branches with more than `max_subs`=10
substitutions are scored too. It writes
`branch_fitness` (Σγ on the incoming branch) and `cumulative_fitness` (root→node sum) on every non-root node.

## Context dependence (Analysis 1)

How much of the held-out next-substitution prediction comes from the sequence *background* rather than from
fixed per-site preferences and the raw mutation supply? `scripts/context_gain.py` fits a context-free
**site-specific additive baseline** `F_add(x)=Σ_i β_i(x_i)`, `γ_add(i:r→v)=β_i(v)−β_i(r)`, over the identical
candidate pools with the identical contextual μ and Kimura φ as the frozen model, and reports the paired
information gain `ΔI = I_full − I_add` (plus a shared mutation-only γ=0 null), with clade-bootstrap CIs and
candidate-capture curves. See `../notes/2026-10-14-rubisco-context-dependence-spec.md`.

This runs **on the laptop, no GPU** (Reproduce step 6). The only model-derived input is the contextual mutation
supply μ, computed from the frozen model's DNA-only `MuHead` (vendored at `scripts/vendor/mu_head.py`, no ESMC
trunk — validated to ~1e-4 against the GPU dump); the candidate enumeration is `scripts/vendor/candidates.py` and
the per-parent residue→alignment-column map is rebuilt from the tree via the vendored `parent_orf_and_map`. The
frozen contextual model's held-out numbers (the +2.40-nat anchor) are read straight from the committed
`source-data/fitness-effects/strat.json`.

The figure gains a **Model** toggle (context-dependent ⟷ context-free); `context_gain.json` holds the fitted
β, the chosen regularization (tuned on a clade-held-out validation split carved from train), the baseline
table (mutation-only / additive / full nonsyn IG + capture@10%), ΔI with its CI, and per-pathway / per-clade
strata.

The additive fit is not bit-reproducible: its LBFGS result shifts slightly with the thread count and with μ computed
on MPS rather than CPU. A rerun from the committed weights chose the same λ and reproduced ΔI to 3e-5 nats (+0.6828)
and the additive held-out IG to 3e-5 (1.7173), but moved the additive DFE's fixed-γ median from 0.131 to 0.144. The
full model's numbers, which don't depend on the fit, reproduce exactly.

## Preference-profile embedding (Analysis 2)

How do the model's mutational preferences shift across the phylogeny? For **every** tree node (reconstructed
ancestors AND tips) we score the frozen model's full per-site 20-amino-acid landscape, embed those per-node
preference profiles with PCA → UMAP, and push the coordinates onto the fitness-annotated Auspice tree so it can
be viewed **embedded in preference space** (Auspice scatterplot, x=PC1 y=PC2, colored by pathway/clade). While
scoring, we also count each node's nucleotide-accessible **positively-selected** swaps (γ>0, and γ>1 beyond the
drift band) for the full model vs the context-free additive baseline — the "variable set" vs "fixed set".

The per-node feature is the within-site-centered scaled effect γ̃_{i,v} = κ(logp_i(v) − mean_a logp_i(a)) over
the confidently-aligned sites × 20 AA (mean-centered across nodes, no variance scaling). PCA (loadings +
explained variance) is fit on a lineage-balanced subsample and all nodes are projected; UMAP runs on the
retained PCs. See `../notes/2026-10-14-rubisco-context-dependence-spec.md` §2.

This needs **one GPU pass**, the per-node forward (`model_dump_logp`, part of the host's `rubisco_gpu` in step 4);
the embedding itself runs on the laptop (step 6).

Load `rbcL.embedding.auspice.json` in auspice.us (or `nextstrain view rubisco/data/auspice`), choose the **scatter**
layout, set x=PC1 / y=PC2, and color by `pathway` or `clade`; the tree's branches draw ancestor→descendant
trajectories through preference space. The rule's last step (`scripts/color_auspice.py`) gives `clade`, `pathway`,
`train_test`, `order` (182 values, sampled along the palette path in tree order) and `cumulative_fitness` (low blue
↔ high red about 0, saturating at the 99th percentile of |value|) the manuscript figures' palette as JSON color scales;
any viewer built on upstream Auspice honors them. The
committed seam `preference_embedding.json` holds each node's PC1/PC2/UMAP coordinates, the accessible
positive-selection counts, and the PCA explained-variance / confident-site / sampling / seed metadata. The raw
`logp.rbcL.npz` dump (the cached node × site × amino-acid effects) is gitignored in `data/bundle/`; it is pinned in
`model.pin.yaml` and fetched from the public bucket when absent. A rerun reproduces
the full model's counts exactly and PC1/PC2 to 1e-4, which is what the context figure plots. The UMAP layout is
not reproducible across runs, even with its seed fixed.

## Substitutions that reshape other sites' effects (Analysis 3)

Which substitutions reshape *other* sites' effects, and do those reshapings predict later evolution? An additive
landscape predicts that a substitution at site j leaves every other site's effects unchanged. For each branch p→c,
`scripts/effect_shifts.py` measures the shift Δγ = γ_c − γ_p at the confident columns whose residue did not change
(the same 475 as Analysis 2). See `../notes/2026-10-14-rubisco-context-dependence-spec.md` §3.

- **A: branch effect shifts.**
  - The RMS shift and the count of reshaped sites (max |Δγ| > 1) on every branch, as an endpoint comparison.
  - Single-amino-acid branches add accessible-candidate RMS, sign flips beyond the drift band, rank change,
    reconstruction-confidence flags (tip concordance at j, branch support) and the share of the shift at
    sequence-local and 3D-contact sites.
  - 3D distances are minimum heavy-atom distances in spinach Rubisco **8RUC** (L8S8), indexed by alignment column.
  - Two nulls: a permuted-substitution null, and, for recurrent identities, distance-matched pairs.
- **B: frozen vs updated backgrounds.** Each of Analysis 1's held-out nonsynonymous events is rescored on its own
  candidate pool. The descendant's preferences at the unchanged sites are swapped for an ancestor's, k AA
  substitutions up. The loss ΔI_bg(k) comes with these controls:
  - a nested event set;
  - a curve restricted to held-out-clade ancestors;
  - a temperature recalibration fit on train events;
  - the spec-literal all-frozen contrast;
  - proximity strata.
- **C: later evolution.** Every later AA change in a single-AA branch's subtree is scored under the child's
  (updated) vs the parent's (frozen) preferences.
- **D: cases.** Prespecified heatmap cases, never selected on outcomes.

Everything runs **on the laptop, no GPU** (step 6): the logp dump from Analysis 2 already scores every node, and μ
comes from the vendored MuHead as in Analysis 1. 8RUC is fetched once from RCSB and pinned in `corpus.pin.yaml`
(`structure_8ruc`, trust-on-first-use). `structure_distances.py` fails unless the structure matches the spinach
tip's residues. `rubisco_auspice_embedding` (step 8) adds each branch's `shift_rms` and `n_reshaped` to the
embedding tree.

`effect_shifts.branches.tsv` is the single-AA branch table. `effect_shifts.json` holds:
- the distribution summaries;
- the distance decay;
- the recurrent identities;
- the lag curve;
- later evolution;
- the cases;
- each branch's shift (`nodes`), for the Auspice annotation.

### C3→C4 landscape convergence

Do independent C3→C4 origins converge in their fitness landscapes? `scripts/c4_convergence.py` takes each node's
full selective-effect profile (the 475 confident sites × 20 AA, all sites; convergent substitutions count) and, per
origin, its shift from the last non-C4 ancestor to the origin's internal C4 nodes. Origins follow the pathway-transition
rules (parent C3 or C3–C4, pathway confidence ≥ 0.9 at both, ≥ 2 C4 tips). Each origin's shift is compared with the
mean shift of the *other* families' origins (cosine), against matched non-nested pure-C3 placebo branches, with a
hierarchical (family → origin) bootstrap. Also reported: cross-family pairwise cosines, node-to-node landscape
distances (descendants vs ancestors), the same alignment at unchanged sites only, and the sites carrying the shared
shift. Laptop/CPU, about a minute (step 6).

### The synonymous yardstick (dN/dS ↔ DFE)

Synonymous candidates sit in the readout's pool at γ = 0 (φ = 1). So the sign of γ means "substitutes faster
or slower than a synonymous change of equal mutation supply". It also means each node's distribution of fitness
effects implies an exact dN/dS:

    ω(x) = Σ_NS μ φ(γ) / Σ_NS μ     (over the node's nonsynonymous single-nt candidates; nonsense excluded)

`scripts/dnds_calibration.py` checks this against the synonymous clock. On a branch with n_S synonymous changes,
a nonsynonymous class C is expected to contribute n_S · μ(C) / μ(S) fixations if it were neutral. Two comparisons
are made, for the full model and the additive baseline:

- **Per γ class (`#fig:rubisco-fitness-effects` panel D).** Observed nonsynonymous fixations over that neutral expectation, per unit γ
  bin, against φ(γ) unscaled. Computed for all branches and for held-out branches, with family-bootstrap CIs.
- **Tree tiles (`#fig:rubisco-dnds` panel A).** The tree is cut bottom-up into disjoint tiles of at least 200 synonymous changes.
  Each tile's empirical dN/dS is compared with the model's exact expectation from its parents' DFEs. Each tile also
  carries the median γ of its own nonsynonymous fixations, which the figure shows in the tile's tooltip. The script
  also reports per-clade pooled values, and robustness on internal-only, short-only and held-out-only tiles.
- **Fixed γ per clade (`#fig:rubisco-dnds` panel B).** Per major clade, the γ of nonsynonymous fixations on short branches (the
  `#fig:rubisco-fitness-effects` panel C set): median, adaptive share (γ > 1) and a 0.25-wide histogram, which the figure builder smooths into a
  ridgeline. As a check that γ is on a comparable scale across clades, the γ classes are also repeated within each
  clade, pooling observed over model-expected fixations below, inside and above the drift barrier (|γ| = 1). The
  model matches above the barrier in the land-plant clades (0.81–1.08) but over-expects in chlorophytes (0.56) and
  streptophyte algae (0.60).

It runs on the laptop (step 6), from the logp dump, the tree, the uncapped scoring corpus, the MuHead (μ, on MPS,
about 5 min) and the additive β. As anchors, the short-branch fixed-γ medians must reproduce the committed
`dfe.json` and `dfe.additive.json`. `dnds.json` is promoted beside the eval bundle and feeds panel D of `#fig:rubisco-fitness-effects` and both
panels of `#fig:rubisco-dnds`. The paper draws the two figures from the one fitness-effects dataset, as row subsets
(`panels=metrics+dfe` and `panels=dnds`, with `letters=true`).

### The context figure

`manuscript/viz/context-dependence/` is the paper's figure (`rubisco/scripts/build_context_figure.py` builds its data from the
committed context seams plus the tree):
- **Row 1, the landscape across the tree:** (A) preference space over the connecting phylogeny, colored by clade or
  pathway (shared palette colors from `scripts/palette.py`, not the tree's Auspice scales); (B) C3→C4 convergence:
  each origin's alignment with the other families' landscape shift, by family, over placebo bands; (C) the sites
  with the largest mean C4 shift (RMS Δγ per amino acid, family-balanced over origins).
- **Row 2, single substitutions reshape their 3D neighbourhood:** (D) example heatmaps of single substitutions'
  shifts; (E) shift at all unchanged sites vs 8RUC distance.

The paper shows the two rows as separate figures from the one dataset: `#fig:rubisco-context-pca` (`panels=embedding`,
row 1 as A–C) and `#fig:rubisco-context-proximity` (`panels=shift`, row 2 as A–B), both with `letters=true`.

Analysis 1 stays on the fitness-effects figure through its Model toggle. The beneficial-set counts (Analysis 2), the
frozen-ancestor loss curve and later evolution (Analysis 3 stages B and C) stay in the committed seams and the
annotated tree, not the figure.


## Model ablation (one lever at a time)

What does each modeling choice actually buy on rbcL? `source-data/ablation/` repeats the [S9
ablation](../s9/README.md#model-ablation-one-lever-at-a-time) against the rubisco primary — the committed model
behind the fitness-effects and context-dependence figures. The arms and overrides are the same twelve. Every arm
changes exactly **one** thing against the committed model and is scored on the same held-out fixations, so the
table reads as a decomposition of the headline numbers.

```
source-data/ablation/
  ablation.yaml         # single source of truth: arms + overrides + corpus/weights provenance + bootstrap spec
  scores.json           # the committed per-fixation seam: every arm's scores on identical rows (promoted by hand)
  curves/<arm>.jsonl    # the trained arms' card curves (promoted by hand)
  ablation.json         # the table itself — BUILT from scores.json by `snakemake rubisco` (rule rubisco_ablation_table)
```

| arm | what changes | trained |
|---|---|---|
| `primary` | nothing — the committed recipe, re-scored as the anchor | no (pinned weights) |
| `seed1`, `seed2` | nothing but `train.seed` (1, 2; the primary ran at 42): the retraining noise floor | yes |
| `zeroshot` | no fine-tuning at all: raw ESMC, κ=1, every mutation equally likely | no |
| `frozen` | the ESMC trunk is frozen; only the readout learns | yes |
| `mu_uniform` | no mutation-spectrum head: every mutation equally likely | yes |
| `loglinear` | selection enters as exp(κℓ) instead of the Kimura fixation probability | yes |
| `lambda0` | MLM only: co-train mix λ=0, so the readout is untrained (κ=1, μ≡1) | yes |
| `lambda025` | co-train mix λ=0.25 | yes |
| `lambda075` | co-train mix λ=0.75 | yes |
| `lambda1` | pure substitution objective: co-train mix λ=1, so L_MLM is weighted to zero | yes |
| `aa` | amino acids only: no codons, no synonymous change, 19·L candidates | yes, 3,700 steps |

`lambda0`, `lambda025`, the primary (λ=0.5), `lambda075` and `lambda1` vary only the co-train mix at the
primary's 10,000-step budget. `ablation.json` collects them into a `lambda_profile`, sorted by λ, as in S9; the
S9 README explains the λ=0 arm's untrained readout. rbcL has no recipe sweep, so this profile is its only λ
comparison.

The amino-acid arm trains one epoch over its **own** records, as in S9: the 59,036 nonsynonymous train records
at batch 16 are 3,690 steps, rounded to 3,700, with a card eval every 185 steps (the 20 intervals every other
arm has). That is ~1.6 passes over the narrow MLM corpus against ~4.3 for the 10,000-step arms, so part of any
gap may be thinner MLM rehearsal rather than the alphabet.

**The retraining noise floor**, as in S9: the clade intervals cover sampling over the held-out set but *not*
run-to-run variability from data order, the MLM masks and initialization. The `seed1` and `seed2` arms re-train
the primary recipe with only `train.seed` changed, and `ablation.json`'s `noise_floor` gives each metric's spread
across the three runs. Read another arm's Δ against both.

The amino-acid arm is scored on a different candidate set from the others, so only the **amino-acid-space**
columns compare it with them: each nucleotide arm's probabilities are summed onto the same 19·L grid of single
amino-acid changes. `ablation.json` also carries `code_only`, the information gain of the genetic code alone on
that grid (a flat distribution over the reachable codon changes, no model) — the part of every arm's
amino-acid-space number that is reachability rather than prediction.

The arms train and score on a CUDA host with manifold ref `40cf93a` (branch `s9-ablation`, off the DFE-capable
`card-curve-dfe`), which adds the three flags the arms set; the primary itself was trained at `65c6db7`, which
differs from that branch's base only in `callbacks.py`. `scripts/run_ablation.sh` is the driver, shared with the
S9 ablation like the two laptop builds. It is resumable at both steps (it skips an arm whose curve already reaches
that arm's own step count, and one whose `strat.json` exists), and it guards the corpus sha and the primary
weights' sha before starting. Measured end to end, the original six arms (before `lambda1`, the λ-profile arms
and the seed arms) take ~8.8 h on one H100. A full 10,000-step arm takes ~2 h, about half of it the 20
in-training card evals (~3 min each on rbcL); the frozen arm takes 90 min, the amino-acid arm 81 min, and each
eval-card 13–18 min. The later arms (`lambda1`, then `seed1`, `seed2`, `lambda0`, `lambda025` and `lambda075`)
are full 10,000-step nucleotide arms; `lambda1` took 2 h 55 min with its eval. They were run on their own and
merged into the committed scores (reproduce step 7); their timings are in
[the λ-profile note](../notes/2026-10-30-lambda-profile.md).

The join is where the checks live. It refuses to write unless every arm's rows line up with the corpus records
by `rec` (with matching roles), the re-scored primary reproduces the committed bundle's held-out numbers
(information gain 2.4001, top-10% recall 0.8312, all-substitution 1.5077), and the amino-acid-space columns
satisfy their algebra against the genetic code computed independently from the corpus. The table build then
reduces that file: means over identical rows, paired differences from the primary, and a 95% interval from
resampling **held-out clades** — not individual fixations, which share ancestry within a clade. A clade is a
maximal connected block of held-out nodes (its root is a held-out node whose parent is not held out). The rbcL
tree holds 273 of them; the corpus's 10,833 held-out records sit on 4,830 branches falling in 268 clades, 257 of
which contain an amino-acid-changing fixation, so the resampling is over 268 and 257 units respectively. This is
the S9 ablation's unit; Analysis 1's ΔI interval resamples taxonomic families instead.

> **Weights are not published for the ablation arms.** As for S9, the per-fixation scores are the seam:
> `scores.json` plus the card curves, not four 2.3 GB checkpoints.

### Fitness effects under the log-linear and amino-acid arms

A supplementary figure, `manuscript/figures/rubisco-ablation-fitness-effects.svg`, repeats panel C of the
fitness-effects figure for two arms. It shows the γ of the available changes against the γ of the 63,693 fixed
nonsynonymous changes. Row 1 is the `loglinear` arm and row 2 is the `aa` arm. Each row has three panels: the
primary, the arm, and each fixed change's γ under the arm plotted against the primary's. Both arms rank the fixed
changes much as the primary does, with Spearman ρ = 0.97 for log-linear and 0.87 for amino acids. Both compress
their positive tail: the median fixed γ is 4.55 for the primary, 1.57 for log-linear and −0.83 for amino acids.
Neither arm's fixed γ exceeds 10, while the primary's reaches 48. Either change shrinks the estimated strength
of positive selection.

The figure is rebuilt from three committed seams in `source-data/fitness-effects/`, without retraining or a GPU:

- `dfe.json`: the primary's eval bundle.
- `dfe.loglinear.json`: the `loglinear` arm's eval-card `dfe.json`, promoted unchanged. A nucleotide arm scores
  the primary's available pool (95,787,747 changes), so this seam compares directly.
- `dfe.aa.json`: the `aa` arm re-scored over the primary's pool. Its own bundle counts all 19·L amino-acid
  changes, 211,496,676 of them, most of which no single nucleotide change reaches.
  `rubisco/scripts/matched_pool_dfe.py` scores the pool from the arm's per-node dump as γ = κ(log p(v) − log p(r)).
  The pool is the single-nucleotide nonsynonymous changes of each distinct parent ORF, as eval-card counts it.
  The arm's own fixed changes are kept. The script fails unless the pool size matches the primary's and the
  fixed changes line up row for row.

Run on the primary's dump and on the log-linear arm's dump, the same script reproduces each bundle. The pool
size matches exactly. A two-sample KS test of the 200,000-value background samples gives p = 0.21 for the
primary and 0.67 for log-linear. The aa arm's dump and the re-score are the last commands of Reproduce step 7.

Like the other SVGs in `manuscript/figures/`, the figure embeds its fonts as WOFF2: IBM Plex Sans for labels and
IBM Plex Mono for tick numerals and the legend's medians. Each font is subset to the glyphs the figure uses,
because an SVG loaded as an image gets no page fonts. The faces come from `manuscript/viz/lib/fonts/` (SIL OFL,
`OFL.txt`). The build is byte-reproducible.

## Model benchmark

The comparison with antiGen lives in [`benchmark/`](../benchmark/README.md), alongside the S9 comparison.
That analysis owns its workflow, scripts and committed results, and scores this analysis's primary model
from its pinned checkpoint on the same held-out amino-acid changes as antiGen.
