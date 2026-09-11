# Next substitution modeling recovers protein fitness and enables evolutionary forecasting

This repo is for the manuscript and adjacent analyses. The heavy model training and scoring 
live in the companion `contour` repo. This repo distills the committed report cards 
(`metrics-analysis/cards/`) into the render-ready figure data the manuscript consumes.

## Reproduce

The repo data is regenerated from the committed cards by a Snakemake workflow with `snakemake -c1`.

## Manuscript

From `manuscript/`, preview or build with [`press`](https://github.com/pegasus-research/press):

```
press preview manuscript   # live dev server with the interactive figures
press build manuscript     # self-contained static bundle in manuscript/dist/
```
