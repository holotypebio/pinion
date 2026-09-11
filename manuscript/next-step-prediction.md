---
title: Next substitution modeling recovers protein fitness and enables evolutionary forecasting
authors:
  - name: Rayan Chikhi
    affiliations: [pegasus]
  - name: Sanjay Srivatsan
    affiliations: [pegasus]
  - name: Trevor Bedford
    affiliations: [pegasus]
  - name: Zehui Li
    affiliations: [pegasus]
affiliations:
  - id: pegasus
    name: Pegasus Research (names alphabetical for the moment)
date: 2026-09-10
links:
  - name: github.com
    url: https://github.com/pegasus-research/next-step-prediction
---

## Abstract

TODO

## Introduction

TODO

## Results and discussion

### Lattice protein synthetic data

TODO

### Substitution modeling

In training protein language models via masked language modeling (MLM) it's standard practice to cluster by protein-identity and use a single representative for each cluster.
This thinning improves empirical correlations with deep mutational scanning datasets [@meier2021language].
We observe a similar result when training solely with a MLM objective ([@fig:thinning]).
We observe improved fitness prediction when thinning by protein-identity with a rough plateau between 94% and 56% identity.
Without thinning, phylogenetic happenstance in covariance across sites can masquerade as epistatic relationships. 

:::figure{#fig:thinning component=metrics dataset=thinning}
**Thinning the training corpus recovers protein fitness.**
Held-out performance of a next-substitution prediction task trained by masked language modeling ($\lambda = 0$) as a function of how aggressively the training corpus is thinned.
The x-axis clusters amino acid sequences at a protein-identity threshold from raw (no clustering) down to 50%.
Panels show, left to right, information gain over a uniform baseline (nats), the rank quantile of the observed substitution (lower is better) and the Spearman correlation between the model's log-odds and the true selective effect of nonsynonymous mutations.
Points are the mean over simple and complex ligands pooled (togglable to a per-family split) with error bars giving $\pm 1$ s.d. over training seeds.
The arm toggle switches between the in-sample training rung and the held-out clade, trajectory and ligand arms.
:::

## Methods

TODO
