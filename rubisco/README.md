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
  context/                # committed context-dependence seam: context_gain.json (Analysis 1) +
                          #   preference_embedding.json (Analysis 2: per-node PCA/UMAP + positive-selection counts)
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
source environment_pegasus.sh          # S3 credentials (until the bucket is public)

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

Load `rbcL.embedding.auspice.json` in auspice.us, choose the **scatter** layout, set x=PC1 / y=PC2, and color by
`pathway` or `clade`; the tree's branches draw ancestor→descendant trajectories through preference space. The
committed seam `preference_embedding.json` holds each node's PC1/PC2/UMAP coordinates, the accessible
positive-selection counts, and the PCA explained-variance / confident-site / sampling / seed metadata. The raw
`logp.npz` dump (the cached node × site × amino-acid effects) stays gitignored in `data/bundle/`.
