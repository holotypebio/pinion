# Rubisco: rbcL substitution analysis

Co-train an ESM-C substitution predictor on realized substitutions in green-plant **rbcL** (the Rubisco large
subunit; one codon-aware full-CDS phylogeny across Viridiplantae, upstream analysis `rubisco-nt-full-rbcL`),
against a narrow rbcL-specific MLM rehearsal corpus. Then score it with the held-out report card and carry
per-branch fitness back onto the tree. This is the [S9 primary](../s9/README.md) recipe applied unchanged: λ=0.5,
~1 epoch, contextual μ, one κ, block dropout off, mask-only MLM. The heavy co-train and scoring run with
[`manifold`](https://github.com/pegasus-research/manifold) on a CUDA GPU host.

## Layout

```
configs/
  rubisco.yaml            # manifold recipe = s9/configs/s9_crossphylum.yaml with only group/run_name/project changed
source-data/              # VERSIONED
  corpus.pin.yaml         # S3 corpus + auspice tree (sha256 from upstream meta.json) + the narrow MLM corpus sha
  model.pin.yaml          # trained weights on S3, keyed by run_name: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
                          #   + the context-free additive baseline: strat.additive.json, dfe.additive.json
                          #   + two ablation arms' DFE (the supplementary figure): dfe.loglinear.json, dfe.aa.json
  context/                # committed context-dependence seam: context_gain.json (Analysis 1) +
                          #   preference_embedding.json (Analysis 2: per-node PCA/UMAP + positive-selection counts) +
                          #   c4_convergence.json (C3->C4 landscape convergence) +
                          #   effect_shifts.json, effect_shifts.branches.tsv (Analysis 3: branch effect shifts)
  ablation/               # the one-lever model ablation: ablation.yaml (arms) + scores.json, curves/ (promoted
                          #   seam) + ablation.json (the table, built from scores.json)
data/                     # GITIGNORED: fetched corpus + tree, narrow MLM + scoring corpora, runs, weights, bundle
```

The helpers (`verify_pin.py`, `select_ckpt.py`, `build_narrow_mlm_corpus.py`, `score_gamma.py`,
`annotate_auspice_fitness.py`, `vendor/build_substitutions.py`) are shared with S9 and live in the top-level
[`scripts/`](../scripts/). As for S9, the reproducibility seam is `source-data/fitness-effects/`, which has no
producing rule. The bundle has no `site.json`, because the compact substitutions schema has no per-candidate
alignment columns.

## How it differs from S9

- **One analysis, no pooling.** The fetched corpus is used as-is. Its records already carry the single group
  `rubisco-nt-full-rbcL` (one κ), so there is no pool/relabel step and no broad atlas rehearsal.
- **Inputs:** 166,006 records (155,173 train / 10,833 test; 63,693 nonsynonymous) from a 53,934-tip tree
  (61,193 before `max_per_parent=4` tip dereplication; 91,638 nodes). The tree is rooted upstream
  (Chlorophyta/Streptophyta), so there is no reroot or outlier pruning.
- **Steps:** one epoch is 9,698 steps at batch 16. The recipe keeps S9's 10,000 (= 1.03 epochs), so the cosine
  schedule and the 500-step card-eval cadence match. Card evals fire only on multiples of `card_eval_steps`, and
  `select_ckpt` needs one at the saved step.
- **Sequence length:** rbcL is ~475 aa vs S9's ~130, so training costs several times more per step.
- **Upstream build:** the tree comes from the curated build in the `rubisco` repo (reviewed exclusions, IQ-TREE
  inside literature backbone constraints; every node carries a `pathway` C3/C4/CAM/C3-C4 label). The corpus is
  substitutions commit `3f153eb` (clean). This is pin tag `-v2`; v1 (commit `ecc1dc0`, built dirty, tree of
  2026-10-11) is superseded and remains in the S3 version history.
- **Weights publishing:** under `retrain=true`, `rubisco_model_weights` only exports the selected checkpoint's
  `model.safetensors` locally. Recording its sha256 in `model.pin.yaml` and uploading it to
  `s3://pegasus-model-weights/next-step-prediction/rubisco/` is a separate rule, `rubisco_publish_weights`, run
  on a machine with AWS credentials. This lets a GPU host without credentials run the whole GPU chain. S9 does
  both in one rule.

## Reproduce

### Laptop (no GPU): fetch and build the inputs

```
pip install -r ../requirements.txt     # snakemake, pyyaml, numpy, biopython, zstandard; aws CLI on PATH

# Fetch + sha-verify the corpus and tree, build the narrow MLM corpus (every train node of the tree;
# trust-on-first-use sha in corpus.pin.yaml) and the uncapped scoring corpus:
snakemake --cores 1 rubisco/data/substitutions.jsonl.zst rubisco/data/mlm/narrow.faa.zst \
    rubisco/data/auspice/rbcL.scoring.jsonl.zst
```

### CUDA GPU host: train, score, annotate

Install manifold at the ref pinned in `../config.yaml` (see the S9 README for the install line).
`../config.yaml`'s `retrain` flag picks how the weights are obtained:

```
# retrain=true (default): train-card -> select-ckpt -> export weights -> eval-card, and score every branch.
snakemake --cores 1 rubisco_eval_card rubisco_score_gamma

# retrain=false: download the pinned weights (sha-verified) and score; no training.
snakemake --cores 1 rubisco_eval_card rubisco_score_gamma --config retrain=false
```

After a retrain, sync `data/weights/rubisco.safetensors`, `data/runs/rubisco/{card_curve.jsonl,best_ckpt.txt}` and
`data/bundle/` back to a credentialed machine. Then pin and upload the weights:

```
snakemake --cores 1 rubisco_publish_weights    # verify_pin --record into model.pin.yaml + aws s3 cp
```

### Promote the seam, then build the figure data and annotated tree (laptop)

```
cp rubisco/data/bundle/{strat.json,dfe.json,card_curve.jsonl,branch_fitness.json} rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco                   # -> viz/fitness-effects/data/rubisco.json (?dataset=rubisco)
snakemake --cores 1 rubisco_auspice_fitness   # -> rubisco/data/auspice/rbcL.fitness.auspice.json for auspice.us
git add rubisco/source-data && git commit
```

The fitness annotation works as for S9. It scores an uncapped per-branch corpus rebuilt from the tree by the
vendored builder, so branches with more than `max_subs`=10 substitutions are scored too. It writes
`branch_fitness` (Σγ on the incoming branch) and `cumulative_fitness` (root→node sum) on every non-root node.

## Context dependence (Analysis 1)

How much of the held-out next-substitution prediction comes from the sequence *background* rather than from
fixed per-site preferences and the raw mutation supply? `scripts/context_gain.py` fits a context-free
**site-specific additive baseline** `F_add(x)=Σ_i β_i(x_i)`, `γ_add(i:r→v)=β_i(v)−β_i(r)`, over the identical
candidate pools with the identical contextual μ and Kimura φ as the frozen model, and reports the paired
information gain `ΔI = I_full − I_add` (plus a shared mutation-only γ=0 null), with clade-bootstrap CIs and
candidate-capture curves. See `../notes/2026-10-14-rubisco-context-dependence-spec.md`.

This runs **on the laptop, no GPU**. The only model-derived input is the contextual mutation supply μ, computed
from the frozen model's DNA-only `MuHead` (vendored at `scripts/vendor/mu_head.py`, no ESM-C trunk — validated
to ~1e-4 against the GPU dump); the candidate enumeration is `scripts/vendor/candidates.py` and the per-parent
residue→alignment-column map is rebuilt from the tree via the vendored `parent_orf_and_map`. The frozen
contextual model's held-out numbers (the +2.40-nat anchor) are read straight from the committed
`source-data/fitness-effects/strat.json`.

```
# fit + compare + emit the figure's context-free variant (writes to gitignored data/context/)
snakemake --cores 1 rubisco_context_gain

# promote the committed seam, then rebuild the figure (now toggles context-dependent <-> context-free)
cp rubisco/data/context/context_gain.json rubisco/source-data/context/
cp rubisco/data/context/{strat,dfe}.additive.json rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco                   # -> viz/fitness-effects/data/rubisco.json with a `contextFree` variant
git add rubisco/source-data && git commit
```

The figure gains a **Model** toggle (context-dependent ⟷ context-free); `context_gain.json` holds the fitted
β, the chosen regularization (tuned on a clade-held-out validation split carved from train), the baseline
table (mutation-only / additive / full nonsyn IG + capture@10%), ΔI with its CI, and per-pathway / per-clade
strata.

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

This needs **one GPU pass** (the per-node forward); everything after is laptop/CPU.

```
# GPU host (manifold env): forward every node -> per-site 20-AA log-probs (logp.npz, ~1.8 GB, gitignored)
snakemake --cores 1 rubisco_dump_logp          # or run scripts/dump_logp.py directly

# laptop: sync logp.npz back to rubisco/data/bundle/, then embed (PCA/UMAP) + positive-selection counts
snakemake --cores 1 rubisco_preference_profiles   # -> gitignored rubisco/data/context/preference_embedding.json

# promote the committed seam, then push PC1/PC2/UMAP/counts onto the fitness Auspice tree
cp rubisco/data/context/preference_embedding.json rubisco/source-data/context/
snakemake --cores 1 rubisco_auspice_embedding     # -> rubisco/data/auspice/rbcL.embedding.auspice.json
git add rubisco/source-data && git commit
```

Load `rbcL.embedding.auspice.json` in auspice.us (or `nextstrain view rubisco/data/auspice`), choose the **scatter**
layout, set x=PC1 / y=PC2, and color by `pathway` or `clade`; the tree's branches draw ancestor→descendant
trajectories through preference space. The rule's last step (`scripts/color_auspice.py`) gives `clade`, `pathway`,
`train_test`, `order` (182 values, sampled along the palette path in tree order) and `cumulative_fitness` (low blue
↔ high red about 0, saturating at the 99th percentile of |value|) the manuscript figures' palette as JSON color scales;
any viewer built on upstream Auspice honors them. The
committed seam `preference_embedding.json` holds each node's PC1/PC2/UMAP coordinates, the accessible
positive-selection counts, and the PCA explained-variance / confident-site / sampling / seed metadata. The raw
`logp.npz` dump (the cached node × site × amino-acid effects) stays gitignored in `data/bundle/`.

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

Everything runs **on the laptop, no GPU**: the logp dump from Analysis 2 already scores every node, and μ comes
from the vendored MuHead as in Analysis 1. 8RUC is fetched once from RCSB and pinned in `corpus.pin.yaml`
(`structure_8ruc`, trust-on-first-use). `structure_distances.py` fails unless the structure matches the spinach
tip's residues.

```
# 8RUC fetch + distances, then the analysis (writes gitignored rubisco/data/context/effect_shifts.*)
snakemake --cores 1 rubisco_effect_shifts

# promote the committed seam, then rebuild the context figure and the annotated tree
cp rubisco/data/context/effect_shifts.{json,branches.tsv} rubisco/source-data/context/
snakemake --cores 1 rubisco                       # -> viz/context-dependence/data/rubisco.json (+ fitness-effects)
snakemake --cores 1 rubisco_auspice_embedding     # adds shift_rms / n_reshaped colorings to the embedding tree
git add rubisco/source-data && git commit
```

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
shift. Laptop/CPU, about a minute:

```
snakemake --cores 4 rubisco_c4_convergence
cp rubisco/data/context/c4_convergence.json rubisco/source-data/context/
```

### The synonymous yardstick (dN/dS ↔ DFE)

Synonymous candidates sit in the readout's pool at γ = 0 (φ = 1). So the sign of γ means "substitutes faster
or slower than a synonymous change of equal mutation supply". It also means each node's distribution of fitness
effects implies an exact dN/dS:

    ω(x) = Σ_NS μ φ(γ) / Σ_NS μ     (over the node's nonsynonymous single-nt candidates; nonsense excluded)

`scripts/dnds_calibration.py` checks this against the synonymous clock. On a branch with n_S synonymous changes,
a nonsynonymous class C is expected to contribute n_S · μ(C) / μ(S) fixations if it were neutral. Two comparisons
are made, for the full model and the additive baseline:

- **Per γ class (figure panel D).** Observed nonsynonymous fixations over that neutral expectation, per unit γ
  bin, against φ(γ) unscaled. Computed for all branches and for held-out branches, with family-bootstrap CIs.
- **Tree tiles (panel E).** The tree is cut bottom-up into disjoint tiles of at least 200 synonymous changes.
  Each tile's empirical dN/dS is compared with the model's exact expectation from its parents' DFEs. The script
  also reports per-clade pooled values, and robustness on internal-only, short-only and held-out-only tiles.
- **Fixed γ per clade (panel F).** Per major clade, the γ of nonsynonymous fixations on short branches (the
  panel C set): median, adaptive share (γ > 1) and a 0.25-wide histogram, which the figure builder smooths into a
  ridgeline. As a check that γ is on a comparable scale across clades, the γ classes are also repeated within each
  clade, pooling observed over model-expected fixations below, inside and above the drift barrier (|γ| = 1). The
  model matches above the barrier in the land-plant clades (0.81–1.08) but over-expects in chlorophytes (0.56) and
  streptophyte algae (0.60).

It runs on the laptop, from the logp dump, the tree, the uncapped scoring corpus, the MuHead (μ, on MPS, about
5 min) and the additive β. As anchors, the short-branch fixed-γ medians must reproduce the committed `dfe.json`
and `dfe.additive.json`.

```
python rubisco/scripts/dnds_calibration.py self-test
snakemake --cores 8 rubisco_dnds              # -> gitignored rubisco/data/context/dnds.json (log: logs/rubisco/dnds.txt)
cp rubisco/data/context/dnds.json rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco                   # -> viz/fitness-effects/data/rubisco.json (panels D re-anchored + E)
```

If Snakemake wants to re-run the GPU `rubisco_dump_logp` first (for example after `scripts/dump_logp.py` is
touched), run the rule's `python rubisco/scripts/dnds_calibration.py run ...` command directly instead. Running
the GPU rule on the laptop would delete `logp.npz`.

### The context figure

`viz/context-dependence/` is the paper's figure (`rubisco/scripts/build_context_figure.py` builds its data from the
committed context seams plus the tree):
- **Row 1, the landscape across the tree:** (A) preference space over the connecting phylogeny, colored by clade or
  pathway (shared palette colors from `scripts/palette.py`, not the tree's Auspice scales); (B) C3→C4 convergence:
  each origin's alignment with the other families' landscape shift, by family, over placebo bands; (C) the sites
  with the largest mean C4 shift (RMS Δγ per amino acid, family-balanced over origins).
- **Row 2, single substitutions reshape their 3D neighbourhood:** (D) example heatmaps of single substitutions'
  shifts; (E) shift at all unchanged sites vs 8RUC distance.

Analysis 1 stays on the fitness-effects figure through its Model toggle. The beneficial-set counts (Analysis 2), the
frozen-ancestor loss curve and later evolution (Analysis 3 stages B and C) stay in the committed seams and the
annotated tree, not the figure.


## Model ablation (one lever at a time)

What does each modeling choice actually buy on rbcL? `source-data/ablation/` repeats the [S9
ablation](../s9/README.md#model-ablation-one-lever-at-a-time) against the rubisco primary — the committed model
behind the fitness-effects and context-dependence figures. The arms and overrides are the same six. Every arm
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
| `zeroshot` | no fine-tuning at all: raw ESM-C, κ=1, every mutation equally likely | no |
| `frozen` | the ESM-C trunk is frozen; only the readout learns | yes |
| `mu_uniform` | no mutation-spectrum head: every mutation equally likely | yes |
| `loglinear` | selection enters as exp(κℓ) instead of the Kimura fixation probability | yes |
| `aa` | amino acids only: no codons, no synonymous change, 19·L candidates | yes, 3,700 steps |

The amino-acid arm trains one epoch over its **own** records, as in S9: the 59,036 nonsynonymous train records
at batch 16 are 3,690 steps, rounded to 3,700, with a card eval every 185 steps (the 20 intervals every other
arm has). That is ~1.6 passes over the narrow MLM corpus against ~4.3 for the 10,000-step arms, so part of any
gap may be thinner MLM rehearsal rather than the alphabet.

**There is no retraining noise floor**, as in S9: no same-recipe re-run is trained, so every interval here comes
from resampling held-out clades. That covers sampling over the held-out set but *not* run-to-run variability
from data order, the MLM masks and initialization, so a null result reads "indistinguishable given sampling"
rather than "inside the retraining floor".

The amino-acid arm is scored on a different candidate set from the others, so only the **amino-acid-space**
columns compare it with them: each nucleotide arm's probabilities are summed onto the same 19·L grid of single
amino-acid changes. `ablation.json` also carries `code_only`, the information gain of the genetic code alone on
that grid (a flat distribution over the reachable codon changes, no model) — the part of every arm's
amino-acid-space number that is reachability rather than prediction.

Train and score the arms on a CUDA host with manifold ref `40cf93a` (branch `s9-ablation`, off the DFE-capable
`card-curve-dfe`), which adds the three flags the arms set; the primary itself was trained at `65c6db7`, which
differs from that branch's base only in `callbacks.py`. `scripts/run_ablation.sh` is the driver, shared with the
S9 ablation like the two laptop builds. It is resumable at both steps (it skips an arm whose curve already reaches
that arm's own step count, and one whose `strat.json` exists), and it guards the corpus sha and the primary
weights' sha before starting:

```bash
# Pre-flight first: 20 steps per training arm, plus the unmodified base recipe end to end (its step-0 held-out
# nonsynonymous information gain must land on the committed card curve's 0.2023), plus an eval of the two arms
# whose scoring path is new. Nothing it writes collides with the real run.
SMOKE=1 bash scripts/run_ablation.sh rubisco 2>&1 | tee logs/rubisco/ablation_smoke.out

# The real run: 4 trainings + 6 evals, one arm at a time. The rbcL recipe peaks at ~46 GB at batch 16, so two
# fine-tuning arms do not fit on one 80 GB card (S9's ~31 GB did). Measured end to end: ~8.8 h on one H100. A
# full 10,000-step arm takes ~2 h, about half of it the 20 in-training card evals (~3 min each on rbcL); the
# frozen arm takes 90 min, the amino-acid arm 81 min, and each eval-card 13-18 min. DRY_RUN=1 prints the
# per-arm commands.
LANES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    setsid nohup bash scripts/run_ablation.sh rubisco > logs/rubisco/ablation.out 2>&1 < /dev/null &
```

Then pull the bundles back and build the table (laptop, no GPU):

```bash
rsync -av <host>:~/nsp-ablation/rubisco/data/ablation/ rubisco/data/ablation/       # one <arm>/strat.json per arm
snakemake --cores 1 rubisco_ablation_scores                                         # join -> rubisco/data/ablation/scores.json
cp rubisco/data/ablation/scores.json rubisco/source-data/ablation/scores.json       # promote (as for the eval bundle)
cp rubisco/data/ablation/curves/*.jsonl rubisco/source-data/ablation/curves/
snakemake --cores 1 rubisco                                                         # -> source-data/ablation/ablation.json
```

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
primary and 0.67 for log-linear.

```bash
# GPU host, in the ablation's manifold env (ref 40cf93a): the aa arm's per-node dump (~1 GB)
python scripts/dump_logp.py --auspice rubisco/data/auspice/rbcL.auspice.json \
    --ckpt rubisco/data/runs/rubisco_ab_aa/model.safetensors --corpus rubisco/data/substitutions.jsonl.zst \
    --mu-head none --out rubisco/data/bundle/logp.aa.npz

# laptop
rsync -av <host>:~/nsp-ablation/rubisco/data/bundle/logp.aa.npz rubisco/data/bundle/
snakemake --cores 1 rubisco_ablation_aa_dfe                                         # -> rubisco/data/ablation/aa/dfe.matched.json
cp rubisco/data/ablation/aa/dfe.matched.json rubisco/source-data/fitness-effects/dfe.aa.json        # promote
cp rubisco/data/ablation/loglinear/dfe.json rubisco/source-data/fitness-effects/dfe.loglinear.json  # promote
snakemake --cores 1 rubisco                                                         # -> the SVG (rule rubisco_ablation_dfe_figure)
```

Like the other SVGs in `manuscript/figures/`, the figure embeds its fonts as WOFF2: IBM Plex Sans for labels and
IBM Plex Mono for tick numerals and the legend's medians. Each font is subset to the glyphs the figure uses,
because an SVG loaded as an image gets no page fonts. The faces come from `viz/lib/fonts/` (SIL OFL,
`OFL.txt`). The build is byte-reproducible.
