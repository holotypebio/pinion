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
