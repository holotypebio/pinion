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

[Description of lattice protein folding and evolution]

:::figure{#fig:lattice component=lattice-schematic dataset=complex6_scurve panels=3 ligand=true}
**Lattice proteins as a synthetic system with a known fitness landscape.**
Each sequence folds as a self-avoiding walk on a two-dimensional square lattice.
Residues are colored by class (hydrophobic, polar, charged) and interact through contacts between lattice-adjacent, non-bonded positions.
Panels show representative conformations drawn from the Boltzmann ensemble at temperature $T$, with the target ligand (purple) held fixed.
Fitness combines fold stability and ligand binding as $f = \mathrm{EQ} \times (-\mathrm{BE})$, where $\mathrm{EQ}$ is the equilibrium fraction of the ensemble in the native (lowest-energy) fold and $-\mathrm{BE}$ is the negative binding energy of that native fold to the ligand (higher is better).
Every sequence thus has an exactly computable selective value against which model predictions can be scored.
Here, fitness $f$ = 43.4 for this particular protein sequence against this particular ligand.
:::

### Population genetics

#### Stationary distribution on a fixed fitness landscape

With a fixed fitness landscape mutation and selection balance into a stationary distribution over sequences,
$$\pi(a) \propto e^{\,2 N_e\, f(a)}$$
where $\pi(a)$ is the equilibrium frequency of amino acid sequence $a$, $f(a)$ is its fitness and $N_e$ is the haploid effective population size [@sella2005application].
This is a statistical energy function with inverse temperature $2 N_e$, where large $N_e$ sharpens the population onto peaks (selection) and small $N_e$ flattens it (drift).

The equilibrium log-odds is a scaled selection coefficient.
Detailed balance of the fixation chain $P_{r \rightarrow v}(s)\,/\,P_{v \rightarrow r}(-s) = e^{2 N_e s}$, gives the equilibrium odds of variant $v$ vs reference $r$ at a site
$$\log \frac{\pi_v}{\pi_r} = 2 N_e\,(f_v - f_r) = 2 N_e\,s \;\equiv\; \gamma$$
so the log-frequency-odds is exactly the scaled selection coefficient $\gamma$ [@halpern1998evolutionary].

:::figure{#fig:mlm_logodds_selection_coefficient src=figures/mlm_logodds_selection_coefficient.svg}
At stationarity, residue frequency distribution is proportional to log-odds of fitness. 
:::

Analogously, a masked language model of protein sequences learns site-conditional frequencies [@meier2021language].
Evolved sequences are draws from $\pi$.
A masked model $p_\theta(a_p \mid a_{\setminus p})$ trained on them estimates the site-conditional frequencies, so its log-odds $\ell(m)$ is proportional to scaled selection coefficient $\gamma$
$$\ell(m) = \log p_\theta(v \mid a_{\setminus p}) - \log p_\theta(r \mid a_{\setminus p}) \;\propto\; \gamma(m)$$
The standard MLM / PLM log-odds _is_ a selection coefficient.
It just sits on the classifier's own logit scale rather than on $\gamma$ and a single scalar separates the two.

:::figure{#fig:plm_site_conditional_frequencies src=figures/plm_site_conditional_frequencies.svg}
Protein language models rely on masked language modeling. 
:::

The model supplies γ and the readout is Kimura.
Same fixation readout as before, with scaled selection coefficient $\gamma$ calibrated from the masked model's log-odds by a single scalar $\kappa$
$$\gamma(m) = \kappa\,\ell(m) \qquad \phi(\gamma) = \frac{\gamma}{1 - e^{-\gamma}} \qquad P(m \mid a, f) = \frac{\phi(\gamma(m))}{\sum_{m'} \phi(\gamma(m'))}$$
$\phi$ is the Kimura fixation in relative to the neutral rate, so that synonymous mutations have $\gamma = 0$ and $\phi = 1$.
$\kappa$ absorbs the classifier's unknown logit gain, not effective population size.
$N_e$ appears nowhere outside $\gamma$, so only the product $2 N_e s$ is identified.

:::figure{#fig:kappa_calibration_kimura_readout src=figures/kappa_calibration_kimura_readout.svg}
Kappa calibration with Kimura readout. 
:::



### Substitution modeling

[Description of the next substitution task and evaluation metrics]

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

Co-training the masked-language-modeling objective with the next-substitution prediction task sharpens fitness prediction ([@fig:lambda]).
Here, 

:::figure{#fig:lambda component=metrics dataset=lambda}
**Co-training with the next-substitution objective sharpens fitness prediction.**
Held-out performance as a function of the co-training proportion $\lambda$, the weight on the next-substitution loss in the combined objective $L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}$.
$\lambda = 0$ is pure masked language modeling and $\lambda = 1$ is pure next-substitution training.
$L_\mathrm{MLM}$ uses un-thinned data.
Panels show, left to right, information gain over a uniform baseline (nats), the rank quantile of the observed substitution (lower is better) and the Spearman correlation between the model's log-odds and the true selective effect of nonsynonymous mutations.
Points are the mean over simple and complex ligands pooled (togglable to a per-family split) with error bars giving $\pm 1$ s.d. over training seeds.
The arm toggle switches between the in-sample training rung and the held-out clade, trajectory and ligand arms.
:::

Co-training does more than raise the whole curve: on the thinning axis it flattens the dependence on how aggressively the corpus is thinned, dissolving the need to thin at all ([@fig:interaction]).

:::figure{#fig:interaction component=metrics dataset=interaction}
**Co-training dissolves the need to thin the corpus.**
The same held-out metrics against the protein-identity thinning threshold as [@fig:thinning], now for two models: pure masked language modeling ($\lambda = 0$) and co-training with the next-substitution objective at $\lambda^\star \approx 0.3$.
Under co-training the curves are flat and high across the whole thinning axis — the model reaches near-plateau fitness already on the raw, un-thinned corpus — whereas pure MLM must thin to recover it, and co-training on the full corpus beats the best-thinned MLM on every arm and metric.
Panels show, left to right, information gain over a uniform baseline (nats), the rank quantile of the observed substitution (lower is better) and the Spearman correlation between the model's log-odds and the true selective effect of nonsynonymous mutations.
Points are the mean over simple and complex ligands pooled with error bars giving $\pm 1$ s.d. over training seeds.
The arm toggle switches between the in-sample training rung and the held-out clade, trajectory and ligand arms.
:::

## Methods

TODO
