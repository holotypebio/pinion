# Next substitution modeling recovers protein fitness and enables evolutionary forecasting

This repo is for the manuscript and the analyses behind it. Model training and scoring run through
[`manifold`](https://github.com/pegasus-research/manifold) on a GPU host. Each analysis commits a small seam of its
results (report cards or eval bundles), and this repo distills them into the render-ready figure data the
manuscript uses.

## Reproduce

`snakemake -c1` regenerates the figure data from the committed seams.

## Analyses

Empirical analyses live in top-level per-analysis subdirectories, each wired into the workflow via
`include:` in the root `Snakefile` and configured under `config.yaml`. Each analysis keeps fetched
and generated files in a gitignored `data/` and commits its small reproducibility seam under
`source-data/`.

- [`model/`](model/README.md) — the model stage shared by every protein under `proteins:` in `config.yaml`
  (`s9`, `rubisco`). It pools a protein's pinned upstream trees into one corpus, co-trains and scores with
  [`manifold`](https://github.com/holotypebio/manifold) on a CUDA host (`<protein>_gpu --config gpu=true`), and
  publishes the weights. Its runbook also shows how to add a protein.
- [`s9/`](s9/README.md) — ribosomal protein S9 substitution analysis, pooled across five phyla; its model
  comes from `model/`. `snakemake s9` builds the fitness and recipe-sweep figure data plus the ablation table
  from committed seams on a laptop; the runbook covers the sweep and the ablation.
- [`rubisco/`](rubisco/README.md) — green-plant rbcL (Rubisco large subunit) substitution analysis: the
  S9 primary recipe applied unchanged to one rbcL phylogeny (model from `model/`), plus the context analyses;
  `snakemake rubisco` builds its figure data from the committed bundle (`rubisco/source-data/fitness-effects/`).
- [`benchmark/`](benchmark/README.md) — comparisons of antiGen with the S9 and rbcL primary models on
  identical held-out amino-acid changes. `snakemake benchmark` builds both tables from committed per-fixation
  scores; the GPU workflow scores the pinned primary checkpoints and trains antiGen.
- [`trellis/`](trellis/README.md) — lattice-protein analysis (trellis-v2 corpus) behind the thinning, λ,
  interaction and scaling figures. A 108-arm lattice sweep and a 90-arm scaling sweep trained with manifold
  `train-card`; the committed report cards (`trellis/source-data/cards/trained/`, `cards-best/core50/`) are what the
  figures are built from.

Analysis-agnostic helpers shared by the analyses (pin verification, checkpoint selection, the narrow MLM
corpus builder, γ scoring, Auspice annotation, and the vendored upstream `build_substitutions.py`) live in
`scripts/`.

## Manuscript

From `manuscript/`, preview or build with [`press`](https://github.com/pegasus-research/press):

```
press preview manuscript   # live dev server with the interactive figures
press build manuscript     # self-contained static bundle in manuscript/dist/
```

### Figure colors

Every data color comes from the Pegasus palette (`../palette`). The components read `viz/lib/palette.js` and the
Python data builders read its mirror, `scripts/palette.py`; `python scripts/palette.py check` asserts the two agree.
Each hue keeps one meaning across figures:

- **blue** (#3471ae): the co-trained model, its training data and its signal (train, co-train, nonsynonymous,
  observed)
- **yellow** (#ebbc00): held-out data
- **gray**: the MLM-only (λ = 0) baseline in the lattice figures (#686b6e), nulls and references such as placebos, permuted
  substitutions and guides (#a2a4a6), and the available candidate pool (#d3d4d6)
- **ink, dashed** (#181b1e): the Kimura fixation curve
- **purple** (#8a629d): the lattice ligand, and the broad MLM corpus in the S9 sweep (which has no ligand); the
  S9 sweep shades each corpus's hue dark → base → light for λ = 0 → 0.5 → 1
- **brown** (#9f7d4b): all substitutions, synonymous included
- **red** (#dc2100): called-out sites (known C4 sites, the C4 pathway)
- **signed values** (the Δγ heatmap, cumulative fitness on Auspice trees): the palette's blue ↔ red diverging
  ramp, negative blue and positive red (a neutral near-white centre, equal chroma on both arms)

Rubisco clades sample the n = 10 categorical set in tree order, chlorophytes (slate) through angiosperms
(purple), skipping its blue and red so no clade shares the primary blue or the red of the known C4 sites.
The lattice residue classes (hydrophobic yellow, polar green, charged blue) are a self-contained key within the
lattice figures. After changing a color, rebuild the figure data with `snakemake` and the PNGs with
`press figures manuscript`. Auspice trees get the same colors as JSON color scales via `scripts/color_auspice.py`
(large categoricals such as taxonomic order draw from `scripts/palette_dense.json`, a dense sample of the palette
path written by `scripts/palette_dense.ts`).
