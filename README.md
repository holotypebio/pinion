# Next substitution modeling recovers protein fitness and enables evolutionary forecasting

This repo is for the manuscript and adjacent analyses. The heavy model training and scoring 
live in the companion `contour` repo. This repo distills the committed report cards 
(`metrics-analysis/cards/`) into the render-ready figure data the manuscript consumes.

## Reproduce

The repo data is regenerated from the committed cards by a Snakemake workflow with `snakemake -c1`.

## Analyses

Empirical analyses live in top-level per-analysis subdirectories, each wired into the workflow via
`include:` in the root `Snakefile` and configured under `config.yaml`. Each analysis keeps fetched
and generated files in a gitignored `data/` and commits its small reproducibility seam under
`source-data/`.

- [`s9/`](s9/README.md) — ribosomal protein S9 substitution analysis. Fetch the pinned S3
  inputs, then co-train and score with [`manifold`](https://github.com/pegasus-research/manifold)
  on a CUDA / H100 host; the committed eval bundle (`s9/source-data/fitness-effects/`) is what the manuscript
  figure is built from. `snakemake s9` validates the seam on a laptop.
- [`rubisco/`](rubisco/README.md) — green-plant rbcL (Rubisco large subunit) substitution analysis: the
  S9 primary recipe applied unchanged to one rbcL phylogeny. Same layout and reproducibility tiers as `s9/`;
  `snakemake rubisco` builds its figure data from the committed bundle (`rubisco/source-data/fitness-effects/`).

Analysis-agnostic helpers shared by the analyses (pin verification, checkpoint selection, the narrow MLM
corpus builder, γ scoring, Auspice annotation, and the vendored upstream `build_substitutions.py`) live in
`scripts/`.

## Manuscript

From `manuscript/`, preview or build with [`press`](https://github.com/pegasus-research/press):

```
press preview manuscript   # live dev server with the interactive figures
press build manuscript     # self-contained static bundle in manuscript/dist/
```
