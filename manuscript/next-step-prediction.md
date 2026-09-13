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

### Masked language modeling

Traditional approaches in protein language models apply _masked language modeling_ to predict masked amino acid residues given surrounding sequence context [@meier2021language].
This objective predicts protein fitness as validated by deep mutational scanning assay data with typical Spearman rank correlations of ~0.5.
Here, we describe the population genetic basis for this objective and demonstrate this approach on synthetic lattice protein data.

We consider a population evolving on a constant fitness landscape under strong-selection weak-mutation, where substitutions occur one at a time.
The success of each mutation depends on its selective effect $s$ scaled by effective population size $N_e$ to yield $\gamma = 2 N_e s$.
This gives
$$\phi(\gamma) = \frac{\gamma}{1 - e^{-\gamma}} \qquad P(m) = \frac{\phi(\gamma(m))}{\sum_{m'} \phi(\gamma(m'))},$$
where $\phi$ is Kimura fixation relative to the neutral rate [@kimura1962probability] and $P(m)$ is the relative probability of mutation $m$ being the next mutation to fix.
To isolate selection, we assume a reversible mutation process with a uniform reference distribution over amino acid sequences.

At stationarity, the probability of finding the population fixed for sequence $a$ at a randomly sampled time is
$$\pi(a) \propto e^{\,2 N_e^\star f(a)}$$
where $f(a)$ is its fitness, $N_e$ is the haploid effective population size and $N_e^\star = N_e - 1$ under the haploid Kimura convention used here [@sella2005application].
For large populations, $N_e^\star \approx N_e$ and we write $N_e$ in the following.
This is a statistical energy function with inverse temperature $2 N_e$, where large populations concentrate on fitness peaks and small populations are more dispersed by drift.

At a site $p$, we compare variant $v$ with reference $r$ with fitness difference $s = f_v - f_r$ while holding the remaining sequence $a_{\setminus p}$ fixed ([@fig:mlm_logodds_selection_coefficient]).
Detailed balance of the fixation chain, $P_{r \rightarrow v}(s) \,/\, P_{v \rightarrow r}(-s) = e^{2 N_e s}$, gives the equilibrium log-odds
$$\log \frac{\pi(v \mid a_{\setminus p})}{\pi(r \mid a_{\setminus p})} = 2 N_e\,(f_v - f_r) = \gamma.$$
Thus equilibrium log-odds measures the scaled selection coefficient [@halpern1998evolutionary].
Because the comparison holds the rest of the sequence fixed, it includes the effects of epistasis.

:::figure{#fig:mlm_logodds_selection_coefficient src=figures/mlm_logodds_selection_coefficient.svg}
**Equilibrium residue frequencies encode fitness differences.**
For a fixed sequence background, log-frequency odds gives the scaled selection coefficient.
:::

A masked language model of protein sequences [@meier2021language] learns these same site-conditional frequencies ([@fig:plm_site_conditional_frequencies]).
Evolved sequences are draws from $\pi$, so a masked model $p_\theta(a_i \mid a_{\setminus i})$ estimates the frequency of each residue given its background, and its log-odds
$$\ell(m) = \log p_\theta(v \mid a_{\setminus i}) - \log p_\theta(r \mid a_{\setminus i}) \;\propto\; \gamma(m)$$
is proportional to the scaled selection coefficient of the residue change that $m$ induces.
The standard MLM / pLM log-odds _is_ a selection coefficient.
A perfectly calibrated model would read out $\gamma$ directly, however, MLM doesn't guarantee calibration and in practice $\ell$ it sits on the classifier's own logit scale and needs to be rescaled.

:::figure{#fig:plm_site_conditional_frequencies src=figures/plm_site_conditional_frequencies.svg}
A masked model reconstructs a masked residue from its background, estimating the site-conditional frequency $p(\text{residue} \mid \text{background})$; its log-odds against the reference residue is $\ell$.
:::

The language model supplies the scaled selection coefficient and the Kimura fixation law turns it into a probability distribution over which mutation fixes next ([@fig:kappa_calibration_kimura_readout]).
We introduce a single positive scalar $\kappa$ to calibrate the overall scale of these estimates.
Each candidate is then weighted by its fixation probability, and these weights are normalized over the potential mutations,
$$\gamma(m) = \kappa\,\ell(m) \qquad \phi(\gamma) = \frac{\gamma}{1 - e^{-\gamma}} \qquad P(m) = \frac{\phi(\gamma(m))}{\sum_{m'} \phi(\gamma(m'))}.$$
Beneficial mutations receive weights greater than 1, deleterious mutations receive weights less than 1, and synonymous changes have $\gamma = 0$ and $\phi = 1$.
Within this approximation, $N_e$ and $s$ enter only through their product $2N_e s$, so $\kappa$ calibrates the model's estimate of this combined quantity.

:::figure{#fig:kappa_calibration_kimura_readout src=figures/kappa_calibration_kimura_readout.svg}
The readout maps the log-odds $\ell$ (arbitrary scale) to $\gamma = \kappa\,\ell$, applies the Kimura tilt $\phi(\gamma)$ and normalizes to a distribution over candidate substitutions.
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
