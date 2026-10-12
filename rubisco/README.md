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
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json,
                          #   fixed_groups.json (angiosperm vs other green-plant label per fixed γ; see below)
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
- **Inputs:** 166,091 records (155,656 train / 10,435 test; 63,789 nonsynonymous) from a 54,220-tip tree
  (62,318 before `max_per_parent=4` tip dereplication; 90,698 nodes). The tree is rooted upstream
  (Chlorophyta/Streptophyta), so there is no reroot or outlier pruning.
- **Steps:** one epoch is 9,729 steps at batch 16. The recipe keeps S9's 10,000 (= 1.03 epochs), so the cosine
  schedule and the 500-step card-eval cadence match. Card evals fire only on multiples of `card_eval_steps`, and
  `select_ckpt` needs one at the saved step.
- **Sequence length:** rbcL is ~475 aa vs S9's ~130, so training costs several times more per step.
- **Upstream build:** data-prep commit `ecc1dc0` was **dirty** (`defaults/rubisco.yaml` was uncommitted
  upstream when the S3 data was built; see `corpus.pin.yaml`).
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
snakemake --cores 1 rubisco/data/bundle/fixed_groups.json   # label each fixed γ by clade (laptop; checks the alignment)
cp rubisco/data/bundle/fixed_groups.json rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco                   # -> viz/fitness-effects/data/rubisco.json (?dataset=rubisco)
snakemake --cores 1 rubisco_auspice_fitness   # -> rubisco/data/auspice/rbcL.fitness.auspice.json for auspice.us
git add rubisco/source-data && git commit
```

The fitness annotation works as for S9. It scores an uncapped per-branch corpus rebuilt from the tree by the
vendored builder, so branches with more than `max_subs`=10 substitutions are scored too. It writes
`branch_fitness` (Σγ on the incoming branch) and `cumulative_fitness` (root→node sum) on every non-root node.

Panel C of the figure splits the fixed DFE into **angiosperms vs other green plants**. `dfe.json`'s `foreground`
(fixed nonsyn γ) is written in corpus file order, so `scripts/label_fixed_groups.py` labels each one by the `clade`
attribute of its branch's descendant node in the Auspice tree (`unassigned` taxonomy excluded, 81 records). It checks
that alignment against `foreground_nsub` / `foreground_terminal` before writing. No GPU is involved. The available pool
and panel D stay pooled: the saved `background` subsample has no per-record alignment.
