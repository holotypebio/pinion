# Next-substitution prediction maps protein fitness landscapes

This repo is for the manuscript and the analyses behind it. Model training and scoring run through
[`manifold`](https://github.com/holotypebio/manifold) on a GPU host. Each analysis commits a small seam of its
results (report cards or eval bundles), and this repo distills them into the render-ready figure data the
manuscript uses.

## Reproduce

The figure data are regenerated from the committed seams:
- `snakemake -c1` builds the lattice (trellis) figures;
- `snakemake -c1 s9` and `snakemake -c1 rubisco` build each protein's figures.

For rubisco, everything the laptop analyses need is public, in the S3 bucket `holotypebio-pinion`: the model's
inputs, the trained weights, and the GPU step's per-node log-probability dump.
- `snakemake -c4 rubisco_prep` rebuilds the substitutions corpus from the pinned phylogeny and checks it byte for
  byte against the pins.
- `snakemake -c4 rubisco_inputs --config retrain=false` fetches the model's inputs and the trained weights.
- The context analyses fetch the dump when they first need it (see [`rubisco/README.md`](rubisco/README.md#reproduce)).

Without AWS credentials, put `aws_no_sign_request=true` in the same `--config` as any other settings, as in
`--config retrain=false aws_no_sign_request=true`. A second `--config` silently replaces the first.

S9's trees, labeled trees and corpora are in the same bucket: `snakemake -c4 s9_prep` rebuilds the corpora from the
pinned final trees and checks them byte for byte. S9's weights and its broad MLM corpus are not public yet.

## Analyses

Empirical analyses live in top-level per-analysis subdirectories, each wired into the workflow via
`include:` in the root `Snakefile` and configured under `config.yaml`. Each analysis keeps fetched
and generated files in a gitignored `data/` and commits its small reproducibility seam under
`source-data/`.

- [`substitutions/`](substitutions/README.md) — the substitutions prep stage. It turns a protein's pinned final
  phylogeny into the labeled tree and substitutions corpus that `model/` trains on, via held-out clades and one
  record per observed point substitution.
  - The trees arrive pruned and rooted from their own repos (s9, rubisco).
  - A gate checks the rebuild byte for byte against the pins (`snakemake s9_prep`, `snakemake rubisco_prep`).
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
- [`trellis/`](trellis/README.md) — lattice-protein analysis (trellis-v2 corpus) behind the thinning, λ,
  interaction and scaling figures. A 108-arm lattice sweep and a 90-arm scaling sweep trained with manifold
  `train-card`; the committed report cards (`trellis/source-data/cards/trained/`, `cards-best/core50/`) are what the
  figures are built from.

Analysis-agnostic helpers shared by the analyses (pin verification, checkpoint selection, the narrow MLM
corpus builder, γ scoring, Auspice annotation, and the vendored upstream `build_substitutions.py`) live in
`scripts/`.

## Manuscript

The paper lives in [`manuscript/`](manuscript/): Markdown and a BibTeX bibliography, which
[`press`](https://github.com/holotypebio/press) renders into a self-contained HTML paper in the Holotype house style, with
the interactive figures from `manuscript/viz/` inline. press also prints the paper to PDF and writes LaTeX for journal submission.
[`manuscript/README.md`](manuscript/README.md) covers installing press, previewing, and building.

The schematic figures are viz components that draw no data, one per figure (`manuscript/viz/next-substitution-task`,
`next-substitution-model` and the supplement's four), on the shared `manuscript/viz/lib/schematic.js`. It holds one
canvas width and type scale, so their text reads the same size at column width, and one running example (K L Y G T,
Y → F). Each draws a wide composition at column width and a stacked one below 600 px, so it reflows on phones. Render
their PNGs for print and LaTeX with `press figures manuscript`.

### Figure colors

Every data color comes from the Pegasus palette (`../palette`). The components read `manuscript/viz/lib/palette.js` and the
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
