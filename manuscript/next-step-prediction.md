---
title: Next-substitution prediction recovers protein fitness and enables evolutionary forecasting
group: Holotype
author_order: alphabetical
authors:
  - name: Trevor Bedford
  - name: Rayan Chikhi
  - name: Zehui Li
  - name: Sanjay Srivatsan
date: 2026-11-18
kind: paper
links:
  - name: holotype.org
    url: https://holotype.org/posts/next-step-prediction
  - name: github.com
    url: https://github.com/holotypebio/next-step-prediction
---

# Abstract

Fitness scores from existing protein language models broadly correlate with experimental measurements from deep mutational scanning.
Recent models, including neural mutation–selection models of antibody evolution, have begun to learn from substitutions inferred on phylogenies.
Here, we develop next-substitution prediction as a population genetic training objective for protein language models, using substitutions inferred by ancestral state reconstruction on large phylogenies.
We implement this as Pinion, a neural mutation–selection model that weights each possible mutation by its rate and by the Kimura fixation probability of its fitness effect.
In Pinion, we co-train the next-substitution objective alongside standard masked language modeling, improving on either objective alone for synthetic lattice proteins and empirical proteins.
In training to predict substitutions, Pinion estimates a fitness landscape for each parent sequence and yields the fitness effect of observed substitutions.
In the conserved ribosomal protein S9, most mutations are strongly deleterious and the realized walk is nearly neutral.
In Rubisco, Pinion identifies a subset of highly adaptive substitutions and maps changes in fitness landscapes over the evolution of green plants, revealing convergence in fitness effects across 36 independent C3 to C4 transitions.
We believe that this approach could become a general addition to training protein language models, providing a complementary training signal and calibration to evolutionary outcomes.

# Introduction

Gould's classic thought experiment of "replaying the tape of life" emphasized the role of historical contingency in shaping evolutionary outcomes [@gould1989wonderful].
Yet at the molecular scale, adaptation often follows constrained or repeated paths.
Experiments on β-lactamase show that natural selection follows a small subset of mutational paths to increased antibiotic resistance [@weinreich2006darwinian], and distantly related insects independently evolved parallel amino acid changes in ATPα associated with resistance to plant toxins [@zhen2012parallel].
However, repeated functional adaptation does not always involve the same molecular changes.
In high-altitude birds, increases in hemoglobin oxygen affinity evolved repeatedly through different amino acid substitutions with effects dependent on genetic background [@natarajan2016predictable].
These observations suggest that evolutionary change may be predictable, but that predictability depends on the genetic and environmental context in which mutations arise.

Fitness landscapes provide a conceptual basis for evolutionary prediction by describing how genetic variation affects fitness in a given environment [@wright1932roles; @devisser2014empirical].
Epistasis makes these effects dependent on genetic background, so the same mutation can be favored in one background and disfavored in another [@starr2016epistasis].
Under a model of successive fixations, the probability of each next substitution is proportional to its mutation rate multiplied by its fixation probability, which depends on its selective effect and effective population size [@kimura1962probability; @mccandlish2014modeling].
This defines a concrete forecasting task: given a current sequence, assign probabilities to its possible next substitutions.
The challenge is to infer context-dependent fitness effects and translate them into next substitution probabilities.

Protein language models learn patterns of sequence variation and functional constraints from the diversity of naturally occurring proteins [@rives2021biological; @elnaggar2021prottrans; @madani2023large].
In masked language modeling, models learn the conditional probability of an amino acid given its surrounding sequence.
The log-odds of a variant residue relative to the reference are commonly used to score mutations, and these scores correlate with functional measurements from deep mutational scanning without requiring experimental labels during training [@meier2021language; @notin2023proteingym].
This success suggests that models trained on sequence variation recover information about the constraints imposed by selection.
However, correlation with an experimental phenotype does not establish that model scores are calibrated estimates of selective effects in natural populations [@weinstein2022nonidentifiability].
Language models also absorb the mutation process itself, conflating mutation accessibility and selective preference [@matsen2026separating; @maclean2026protein]. 
Connecting these scores to evolutionary forecasts requires separating selection from mutation, a population genetic interpretation of the selective effects and evaluation against substitutions that actually occur.

Extending DASM [@matsen2026separating], a neural mutation–selection model of antibody evolution trained on reconstructed phylogenies, we develop a framework grounded in population genetics for next-substitution prediction, by analogy with the next-token prediction used to train language models.
We connect context-dependent protein-model scores to scaled selective effects and combine these effects with mutation rates and fixation probabilities to define a next-substitution likelihood, normalized over the possible substitutions of a parent sequence as in antiGen [@specht2026forecasting] and the whichmut objective of the netam software [@matsen2025netam].
This likelihood provides both a forecasting criterion and a training objective, without requiring experimental fitness labels.
Because masked language modeling estimates the same scaled selective effects when sequences are sampled at stationarity [@halpern1998evolutionary; @sella2005application], the two objectives share one fitness scale and can be co-trained.

We call the resulting model Pinion, a neural mutation–selection model named for the small gear in rack-and-pinion steering, as it turns protein language model scores into the direction of the next substitution.
Like DASM, and unlike classical mutation–selection models that fit site-specific fitness to a single alignment [@halpern1998evolutionary; @yang2008mutation; @rodrigue2010mutation; @tamuri2012estimating], Pinion learns the fitness effect of every mutation in every genetic background, and it expresses these effects as scaled selection coefficients that can be directly interpreted.
Using synthetic lattice proteins, we evaluate recovery of known fitness effects and generalization across evolutionary histories and landscapes.
Applications to ribosomal protein S9 and rubisco demonstrate improved prediction of held-out substitutions and allow us to examine how genetic background shapes selective effects and evolutionary rates.

# Model

Our overall goal is to predict substitutions along evolutionary trajectories.
We evaluate models by predicting the next substitution from a parent coding sequence $x$, encoding a protein $a$ of $n$ amino acids, where a model places a probability distribution $P(m)$ over the candidate substitutions $m$, the single-nucleotide neighbors of the parent sequence ([@fig:next_substitution_task]).
We score the substitution that actually occurred, $m^*$, using information gain and top-10% recall.
Information gain above uniform baseline is defined as $\log P(m^* \mid x) - \log(1/C)$ in nats for the observed substitution $m^*$ against a uniform null over all $C = 9n$ possible DNA mutation candidates.
For nonsynonymous substitutions, $P$ is renormalized over the parent's nonsynonymous candidates and compared to a uniform null over that pool.
Because $P$ is normalized jointly over sites and replacements, information gain scores both where a substitution occurs and which residue it produces.
Top-10% recall is the fraction of observed substitutions that fall in the model's top 10% of candidates.
We evaluate each metric on unseen clades from training trees.

:::figure{#fig:next_substitution_task component=next-substitution-task}
**Next-substitution prediction task.**
The phylogeny holds evolutionary trajectories of proteins represented by their nucleotide sequences and we consider mutations at the level of codons.
For an observed parent → child transition, the model places a distribution $P(m)$ over the $9n$ single-nucleotide candidates $m$ of the parent $x$ and is scored on the realized substitution $m^*$.
:::

We introduce Pinion, a neural mutation–selection model designed around this task ([@fig:next_substitution_model]).
Pinion scores amino acid changes with a protein language model $p_\theta$.
When the mutation $m$ changes residue $i$ of the parent protein $a$ from $r$ to $v$, its wildtype-marginal log-odds,
$$\ell(m) = \log p_{\theta,i}(v \mid a) - \log p_{\theta,i}(r \mid a),$$
comes from a single forward pass over the unmasked parent [@meier2021language].
A learned scale $\kappa$ turns these into scaled selection coefficients $\gamma(m) = \kappa \, \ell(m)$, in the population genetic units of $2N_e s$.
Each candidate is then weighted by its Kimura fixation probability relative to neutral mutation $\phi(\gamma) = \gamma/(1 - e^{-\gamma})$ [@kimura1962probability] and by its rate under a learned, parent-specific mutation spectrum $\mu(m \mid x)$ [@halpern1998evolutionary; @yang2008mutation].
Normalizing across candidates [@specht2026forecasting; @matsen2025netam] yields the next-substitution distribution
$$P(m \mid x) = \frac{\mu(m \mid x) \; \phi(\gamma(m))}{\sum_{m'} \mu(m' \mid x) \; \phi(\gamma(m'))}.$$
Synonymous mutations have $\ell = 0$, and so $\gamma = 0$ and $\phi = 1$.
Training minimizes the substitution cross-entropy $L_\mathrm{subst} = -\log P(m^* \mid x)$, averaged over observed transitions (see [Supporting Results](supplement/#next-substitution-prediction)).

:::figure{#fig:next_substitution_model component=next-substitution-model}
**Pinion, a neural mutation–selection model.**
A protein language model (pLM) is co-trained with masked language modeling on a sequence corpus and a next-substitution objective on observed transitions.
The pLM wildtype-marginal log-odds $\ell$ become scaled selection coefficients $\gamma = \kappa \ell$, weighted by the fixation probability $\phi(\gamma)$ and the mutation spectrum $\mu$, and normalized into $P(m)$.
:::

Selection manifests in both the distribution of extant sequences and the substitutions along evolutionary trajectories.
In [Supporting Results](supplement/#sequence-frequencies-at-equilibrium), we demonstrate that with calibration the standard masked language modeling objective recovers scaled selection coefficients, but only when sequences are sampled at equilibrium on a fixed fitness landscape.
The substitution objective conditions on each parent and needs no such assumption, so we co-train one protein model on both, $$L = (1-\lambda) \, L_\mathrm{MLM} + \lambda \, L_\mathrm{subst},$$
where $\lambda = 0$ gives pure masked language modeling and $\lambda = 1$ pure substitution training.

# Results

## Recovering known fitness landscapes in lattice proteins

We first test Pinion on synthetic lattice proteins [@lau1989lattice; @bloom2004stability], where both the fitness landscape and the evolutionary history are known exactly ([@fig:lattice]).
We simulate DNA-level evolution with selection for ligand binding and evolve lattice proteins against 950 different ligands to construct a corpus of 10.2 million training substitutions.
We train a small 4.9M parameter transformer from scratch and evaluate on increasingly distant held-out data comprising unseen clades, independent trajectories and new ligands ([@fig:evaluation]).
As a baseline, we train the same model by masked language modeling alone with $\lambda = 0$, which is sensitive to how the sequence corpus is thinned ([@fig:thinning]).
Taking each objective at its best thinning threshold, co-training at $\lambda = 0.4$ raises nonsynonymous information gain on held-out clades from 1.0 to 1.8 nats, and on held-out trajectories from 0.7 to 1.1 nats ([@fig:interaction]).
Performance scales with the log of the size of the substitutions corpus ([@fig:scaling]) and we recover adaptive dynamics with initial substitutions climbing in fitness and later substitutions circling fitness peaks ([@fig:climb]).

## Purifying selection in ribosomal protein S9

We next apply Pinion to empirical protein evolution by adapting the ESMC 600M protein language base model [@candido2026language].
We use a co-train objective where $L_\mathrm{MLM}$ uses an amino-acid sequence corpus and $L_\mathrm{subst}$ follows substitutions derived from ancestral state reconstruction on large phylogenies (see [Methods](#ribosomal-protein-s9-phylogenies)).

We first examine ribosomal protein S9, which is a 130–170 amino acid protein of the small ribosomal subunit.
We reconstruct large phylogenies from 5 bacterial phyla, comprising 53,594 taxa and 159,620 training substitutions.
On a broad ESMC rehearsal corpus, we observe that an MLM-only objective with $\lambda = 0$ results in static behavior matched to ESMC base, while including S9 substitutions improves nonsynonymous information gain on held-out clades ([@fig:s9-sweep]A).
With a narrow MLM corpus constructed from just S9 sequences, we observe improved performance of co-training with $\lambda = 0.5$ relative to either pure-MLM or pure-substitution objectives ([@fig:s9-sweep]B).
Nonsynonymous information gain peaks for held-out clades at 1 epoch of training (dashed line at 10k steps), after which time memorization of the training data degrades generalization.
Comparing co-training with $\lambda =0.5$ between corpus types, we observe improved performance on the narrow S9-specific corpus ([@fig:s9-sweep]C).
We treat this $\lambda = 0.5$, one epoch, narrow corpus model as as our primary model in subsequent analyses and highlight it in [@fig:s9-sweep] with a blue dot. 

:::figure{#fig:s9-sweep component=card-curve dataset=s9-sweep metrics="train_nonsyn_ig,test_nonsyn_ig"}
**S9 recipe sweep over co-train weight and MLM rehearsal corpus.**
Each column varies one lever of the co-training recipe, and the rows track nonsynonymous information gain (nats) on training substitutions (top) and on held-out clades (bottom) versus training step, where 20,000 steps is equal to 2.0 epochs and the dashed vertical line at 10,000 steps indicates 1.0 epoch.
(A) The co-train mixing weight $\lambda$ swept over 0, 0.5 and 1 with the broad ESMC-Atlas rehearsal corpus.
(B) The same $\lambda$ sweep with the narrow S9-specific MLM corpus.
(C) The two rehearsal corpora compared directly at $\lambda = 0.5$, broad in purple and narrow in blue.
The blue dot marks the primary recipe of a narrow corpus at $\lambda = 0.5$ after one epoch.
:::

We find co-training on a narrow S9 MLM corpus along with realized S9 substitutions produces a capable model of S9 evolution.
We observe mean information gain for nonsynonymous substitutions of 1.53 ([@fig:s9-fitness-effects]A) and we find that the top 10% of model candidates represents 73% of realized nonsynonymous substitutions ([@fig:s9-fitness-effects]B).
We observe that the fitness effects of random mutations are usually highly negative with a median scaled selective coefficient $\gamma$ of −7.96, but with a tail of nearly neutral mutations available ([@fig:s9-fitness-effects]C).
It's primarily these nearly neutral mutations that fix as substitutions, where we observe median $\gamma$ of −0.07.
This fits our understanding of S9 as a conserved protein under strong purifying selection, where evolution occurs along a high fitness ridge and there is no systematic increase or decline of fitness over the phylogeny.
If we plot the ratio of fixed substitutions to available mutations we see a close correspondence to the Kimura expectation $\phi$ with an exponential decay in fixation probability of deleterious mutations and a linear improvement in fixation probability of advantageous mutations ([@fig:s9-fitness-effects]D). 

:::figure{#fig:s9-fitness-effects component=fitness-effects dataset=s9}
**Ribosomal protein S9 substitution forecast and fitness effects.**
(A) Per-substitution information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal; the dashed line marks the model's top 10% of candidates.
(C) Distribution of fitness effects measured as scaled selective coefficient $\gamma$ for available mutations (filled) versus realized substitutions (blue).
Vertical dotted lines indicate nearly neutral threshold.
(D) Fixation propensity (fixed substitutions / available mutations) versus the Kimura fixation expectation $\phi(\gamma)$; dotted lines indicate the drift barrier $|\gamma|=1$ of near neutrality.
:::

We use this learned model to interrogate molecular evolution of S9 ([@fig:s9-hillside]).
We find that S9 evolution in Actinomycetota follows a nearly neutral walk along a consistent fitness contour that lies 25 $\gamma$ below its fitness peak ([@fig:s9-hillside]A).
This 25 $\gamma$ reduction in fitness is expected from the interplay of selection pulling towards the single optimal genotype and drift spreading across the far more numerous less fit genotypes [@sella2005application].
The median tip has 115 amino acid sites at peak and 13 off peak, with these off-peak sites on average 1.86 $\gamma$ below optimum ([@fig:s9-hillside]B, C).
Evolution proceeds by flipping one of the 115 peak sites off or one of the 13 off-peak sites back on at roughly equal rates, so that fixed substitutions are as often beneficial as deleterious ([@fig:s9-fitness-effects]C).
At any given moment roughly 50 mutations are allowed, where allowed mutations are those with $\gamma > -1$.
Each fixation opens an average of 0.95 allowed mutations at other sites, but closes 0.92 allowed mutations to keep a dynamic equilibrium.
These fixation-driven openings and closings are geometrically distributed ([@fig:s9-hillside]D).
These epistatic shifts tend to be close in 3D distance ([@fig:s9-hillside]E), and 20 of the 25 strongest epistatic couplings are structural contacts, compared to 2.8% of site pairs overall ([@fig:s9-hillside]F).

:::figure{#fig:s9-hillside component=hillside dataset=actino}
**Molecular evolution of S9 in Actinomycetota.**
(A) Fitness relative to the peak for 13,065 tips in tree order (blue) against the drift–selection expectation (gray).
(B) Share of tips off peak at each site, with residues numbered as in *Mycobacterium smegmatis*, shaded by the mean gap when off.
(C) Total fitness gap from peak split into the number of sites off peak and their mean gap, for all tips (gray density) and GTDB families with at least 30 tips (blue, sized by tips).
Dashed curves mark equal altitude, the ring the median tip and the cross the drift–selection expectation.
(D) Share of 3129 single-substitution fixations that close (mauve) or open (teal) a given number of allowed mutations at other sites, where allowed mutations are those with $\gamma > -1$.
This is compared to a geometric distribution (dashed gray).
(E) Mutations closed (mauve) and opened (teal) per unchanged site and fixation by 3D distance from the fixed site in 8FR8, against sites placed by a random other site (gray).
(F) Coupling between sites estimated from fixations (upper triangle) against 8FR8 contacts within 5 Å (lower), numbered as in B.
Circles mark the 25 strongest couplings at least six residues apart, black when the pair is in contact.
:::

## Context-dependent adaptive evolution in Rubisco

We repeat the primary Pinion analysis on the Rubisco large subunit rbcL, co-training on taxon sequences and reconstructed substitutions across a Viridiplantae phylogeny of 53,934 green plant taxa comprising 155,173 training substitutions.
Tested against held-out clades across the Rubisco phylogeny, we find that the co-trained model recovers 2.40 nats of nonsynonymous information gain ([@fig:rubisco-fitness-effects]A) and nominates the realized substitution within its top 10% of candidates for 83% of nonsynonymous substitutions ([@fig:rubisco-fitness-effects]B).
We observe most available mutations to be deleterious with a median $\gamma$ of −5.43 ([@fig:rubisco-fitness-effects]C).
However, we observe abundant adaptive evolution with fixed substitutions showing median $\gamma$ of 4.55 and 34% of substitutions with $\gamma > 10$.

Because synonymous mutations are defined to not change fitness and thus have $\gamma = 0$ and $\phi = 1$, Pinion predicts that a nonsynonymous mutation with scaled selective coefficient $\gamma$ substitutes at $\phi(\gamma)$ times the rate of a synonymous mutation.
Thus, for mutations at a given $\gamma$, the model predicts a dN/dS ratio of $\phi(\gamma)$ [@kryazhimskiy2008population].
We test this by binning nonsynonymous candidates based on $\gamma$ and compare the substitutions observed in each bin to the number expected based on mutation rates and neutrality ([@fig:rubisco-fitness-effects]D).
We find that the dN/dS of each bin follows $\phi(\gamma)$ without rescaling, from 0.003 at $\gamma \approx -9$ to 1.19 at $0 \le \gamma < 1$ to 34 at $\gamma > 25$.

:::figure{#fig:rubisco-fitness-effects component=fitness-effects dataset=rubisco panels=metrics+dfe letters=true xmin=-10 xmax=20}
**Rubisco large subunit rbcL substitution forecast and fitness effects.**
(A) Per-fixation information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal; the dashed line marks the model's top 10% of candidates.
(C) Distribution of fitness effects measured as scaled selective coefficient $\gamma$ for available mutations (filled) versus realized substitutions (blue).
(D) dN/dS of nonsynonymous substitutions per unit-$\gamma$ class.
Blue points are all branches, with 95% family-bootstrap CIs; yellow rings are held-out branches.
The dashed curve is the Kimura fixation probability $\phi(\gamma)$, unscaled.
The dotted line at 1 is the synonymous rate: classes with $\gamma > 0$ substitute faster than synonymous changes, and classes with $\gamma < 0$ more slowly.
A _Model_ toggle switches all four panels between the context-dependent full model (default) and the context-free additive baseline (see Methods), which keeps the mutation supply and Kimura fixation law but gives each site one fixed fitness profile.
:::

Gene-wide dN/dS then follows by averaging $\phi$ over the distribution of fitness effects [@spielman2015relationship].
With $\mathcal{N}(x)$ as the set of nonsynonymous single-nucleotide mutations available from parent $x$,
$$\omega(x) = \frac{\sum_{m \in \mathcal{N}(x)} \mu(m)\,\phi(\gamma(m))}{\sum_{m \in \mathcal{N}(x)} \mu(m)}.$$
This explains how fixed substitutions can have a positive median $\gamma$ while dN/dS remains low.
Only 2.0% of available nonsynonymous mutations have $\gamma > 0$, but because $\phi$ is large for these mutations, this 2.0% accounts for 67% of realized nonsynonymous substitutions.
The model predicts a gene-wide dN/dS of 0.129 against an empirical dN/dS of 0.130.
Codon models of rbcL show the same pattern, with gene-wide dN/dS well below 1 alongside a small class of sites under positive selection in most land-plant lineages [@kapralov2007widespread].

This agreement extends across the tree.
We cut the phylogeny into 886 disjoint tiles of adjacent branches, each with at least 200 synonymous substitutions, and compare each tile's empirical dN/dS to the model's expectation from $\omega(x)$ at its parent nodes ([@fig:rubisco-dnds]A).
We find that empirical and model dN/dS closely correlate across tiles (Spearman $\rho$ = 0.81 with 95% CI 0.76–0.84 from bootstrapping plant families).
Pooled within major clades, empirical dN/dS is 0.050 in chlorophytes (model 0.061) and 0.197 in angiosperms (model 0.188).

:::figure{#fig:rubisco-dnds component=fitness-effects dataset=rubisco panels=dnds letters=true xmin=-10 xmax=20}
**Rubisco dN/dS across the tree.**
(A) The empirical dN/dS of 886 disjoint tree tiles against the model's expectation from their nodes' fitness-effect distributions.
Each tile closes at 200 or more synonymous changes; dot area is proportional to its synonymous changes, dots are colored by major clade as in (B), and the dashed line is 1:1.
(B) Distribution of scaled selective coefficient $\gamma$ for realized nonsynonymous substitutions within each major clade (the substitutions of [@fig:rubisco-fitness-effects]C, smoothed with a Gaussian kernel of bandwidth 0.75), with the median marked (black tick).
Right: each clade's empirical dN/dS and median $\gamma$.
A _Model_ toggle switches both panels between the context-dependent full model (default) and the context-free additive baseline (see Methods).
:::

Adaptive substitution also varies across the tree ([@fig:rubisco-dnds]B).
Algal clades show less adaptive evolution, with median $\gamma$ of −1.94 and 22% of substitutions adaptive ($\gamma > 1$) in chlorophytes and −0.34 and 43% in streptophyte algae.
Every land-plant clade has a positive median $\gamma$ (1.95 to 5.60) and a majority of adaptive substitutions (54% to 71%), while dN/dS remains well below 1 throughout (0.067 to 0.201).
Angiosperms show the largest degree of positive selection with median $\gamma$ of 5.60 and 71% of substitutions adaptive.
Within each land-plant clade, the number of realized substitutions in $\gamma > 1$ classes is close to the model's expectation (observed/expected 0.81 to 1.08), but it is lower in chlorophytes (0.56) and streptophyte algae (0.60).
This adaptive signal depends on genetic background.
If we compare to a context-free model, median $\gamma$ falls to between −2.64 and 0.23 and the adaptive share to between 18% and 38%.

Accounting for genetic background increases nonsynonymous information gain by 0.68 nats compared to a context-free model with fixed per-site preferences (see Methods).
The context-free model also fails to capture variation in dN/dS across the tree (Spearman $\rho$ = −0.04).
This indicates that context matters and we see individual substitutions reshape fitness effects at other sites, with A228S as one example ([@fig:rubisco-context-proximity]A).
Across 13,269 confidently reconstructed single-substitution branches, sites within 5 Å of the substitution in the spinach Rubisco structure carry 46% of the shift in fitness effects, compared with 4% when substitutions are permuted across branches ([@fig:rubisco-context-proximity]B).
Much of this comes from immediate sequence neighbors, but non-local structural contacts still carry 11% of the shift, compared with 2% under permutation.

:::figure{#fig:rubisco-context-proximity component=context-dependence dataset=rubisco panels=shift letters=true}
**Single substitutions reshape fitness effects at structurally nearby sites.**
(A) An example single substitution, A228S: the shift $\Delta\gamma = \gamma_\mathrm{child} - \gamma_\mathrm{parent}$ at its 12 most-reshaped unchanged sites, ordered by their distance to the substitution in 8RUC as in (B).
Outlined cells are reachable by a single nucleotide change; small black dots mark the reference residue, filled dots later occurrences in the subtree and hollow dots occurrences in the sister lineage.
A selector steps through six prespecified cases.
(B) Mean shift at unchanged sites (RMS $\Delta\gamma$) against the minimum heavy-atom distance to the substitution in spinach Rubisco (PDB 8RUC), in 2 Å bins over 13,269 confident single-substitution branches, against a permuted-substitution null.
:::

Over many substitutions these local shifts accumulate, so the fitness landscape itself changes along each lineage.
To view this across the whole tree, we represent each node's landscape by the fitness effect of every amino acid at each of 475 sites.
Projecting these profiles onto their first two principal components places nodes with similar landscapes close together ([@fig:rubisco-context-pca]A).
We find that fitness landscapes shift over the course of green plant evolution, with major clades occupying distinct regions of landscape space.
The first two principal components capture 39% of the variance in fitness effects across phylogeny nodes and clade membership accounts for 75% of the variation along these two components.

:::figure{#fig:rubisco-context-pca component=context-dependence dataset=rubisco panels=embedding letters=true}
**Shifts in the Rubisco fitness landscape across the tree and at C3→C4 transitions.**
(A) Fitness landscapes across the tree embedded by PCA.
Each node's within-site-centered selective-effect profile $\tilde\gamma_{i,v} = \kappa\,(\ell_{i,v} - \overline{\ell_{i}})$ over 475 confident sites $\times$ 20 amino acids, is projected onto its first two principal components, for a clade- and pathway-balanced sample of nodes colored by clade.
The plane of the two components is rotated 135° so the tree fits the panel, which leaves distances unchanged. 
Both axes share one scale, and the compass shows the PC1 and PC2 directions with the variance each captures.
Branches embed phylogenetic relationships within the plot.
(B) Fitness landscapes for angiosperms alone.
The PCA plot shows the same rotated plane colored by photosynthetic pathway, so C3→C4 transitions show as changes in branch color.
A toggle draws each of the 36 C3→C4 origins as an arrow from its last non-C4 ancestor to the mean of its internal C4 descendants.
(C) Convergence of C3→C4 landscapes.
Points represent 36 independent origins in 10 families, and mark the cosine between each origin's landscape shift (from the last non-C4 ancestor to its internal C4 nodes, over all sites) and the mean shift of origins in other families.
Light blue bands show matched pure-C3 placebo branches (light, 5–95%; dark, 25–75%).
The top row gives the mean over origins against the placebo sets.
(D) Sites with the largest mean landscape shift across C4 origins.
Points show the RMS over amino acids of $\Delta\tilde\gamma$ averaged across origins, weighting each family equally.
Light blue bands run from 0 to the 95th percentile of the same statistic for matched placebo branches.
:::

A clear pattern in these shifts is convergence after transitions from C3 to C4 photosynthesis ([@fig:rubisco-context-pca]B).
Across 36 independent C4 origins in 10 families, the landscape shift at each origin points in the same direction as the mean shift across families with mean cosine similarity of 0.57 (95% CI 0.35–0.70) compared with 0.09 for matched C3 placebo branches ([@fig:rubisco-context-pca]C).
We observe positive cosine alignment for 34 of 36 origins.
Convergence holds at sites that kept their ancestral residue (mean cosine similarity 0.54), so it does not simply reflect shared substitutions.
The mean shift across C4 origins is largest at the known C4 substitutions A281S and A328S [@studer2014stability; @parto2018molecular], which arose in 29 and 21 of the 36 origins respectively ([@fig:rubisco-context-pca]D).
Across C4 origins, fitness effects at site 281 shift by about 4 units of $\gamma$ per amino acid in a consistent direction, compared with 0.5 for the 95th percentile of placebo branches.

## Model performance comparison

We compare model performance of the primary Pinion model from above sections [3.2](/#purifying-selection-in-ribosomal-protein-s9) and [3.3](/#context-dependent-adaptive-evolution-in-rubisco) to a context-free baseline, ablated models and to antiGen [@specht2026forecasting] in [@tbl:model-comparison].
The antiGen transformer model directly predicts logits of next amino acid substitutions based on parent sequence rather than operating through fitness comparisons.
Because antiGen operates purely with amino acids we convert our predictions to AA-space and predict the probability of observing each of the $19n$ amino acid mutations on top of a parent amino acid sequence $a$. 
We score AA-space information gain for realized amino acid substitutions and how often the realized amino acid substitution falls in the model's top 10% of candidates.
We compare to antiGen trained at the published 32 epochs as well as 64 epochs as we saw continued improvement in performance on held-out clades with longer training.
We observe improved performance of Pinion over antiGen for S9 (+0.51 nats of info gain) and for Rubisco (+0.21 nats of info gain).
We also compare directly on PROTEIN with a large phylogeny of ~2.2 million taxa and 154,268 substitutions to train both Pinion and antiGen, finding equivalent performance in the two models.

:::table{#tbl:model-comparison .small}
**Next-substitution prediction in amino-acid space.**
Each realized substitution is scored against all $19n$ single amino-acid changes available from its parent amino acid sequence $a$ evaluated on held-out clades.
Information gain is measured relative to the uniform null and recall@10% is the fraction of substitutions ranked within the top 10% of candidates.
Parentheses give 95% confidence intervals.

| Protein  | Model                   | AA-space info gain | AA-space recall@10% |
|:---------|:--------------------------------|:----------------:|:-------------:|
| S9       | Context-free model              | 2.09 (1.95–2.21) | 90% (87%–92%) |
|          | Pinion at 1 epoch               | 2.72 (2.55–2.88) | 94% (91%–96%) |
|          | Pinion pure subst $\lambda = 1$ | 2.57 (2.41–2.72) | 93% (90%–95%) |
|          | Pinion AA-space training        | 2.51 (2.32–2.67) | 91% (87%–94%) |
|          | antiGen at 32 epochs            | 2.13 (1.98–2.27) | 85% (82%–88%) | 
|          | antiGen at 64 epochs            | 2.21 (2.04–2.38) | 87% (83%–90%) |
| Rubisco  | Context-free model              | 2.91 (2.78–3.03) | 92% (90%–94%) |
|          | Pinion at 1 epoch               | 3.59 (3.41–3.76) | 92% (91%–94%) |
|          | Pinion pure subst $\lambda = 1$ | 3.52 (3.33–3.69) | 92% (90%–94%) |
|          | Pinion AA-space training        | 3.52 (3.33–3.69) | 91% (90%–93%) |
|          | antiGen at 32 epochs            | 3.28 (3.07–3.46) | 91% (88%–93%) |
|          | antiGen at 64 epochs            | 3.38 (3.17–3.56) | 91% (89%–93%) |
| PROTEIN  | Pinion at 1 epoch               | 2.82 (2.67–2.97) | 93% (92%–94%) |
|          | Pinion pure subst $\lambda = 1$ | 2.79 (2.65–2.93) | 93% (91%–94%) |
|          | Pinion AA-space training        | 2.90 (2.75–3.05) | 94% (92%–95%) |
|          | antiGen at 32 epochs            | 2.76 (2.55–2.95) | 93% (90%–94%) |
|          | antiGen at 64 epochs            | 2.82 (2.61–3.02) | 93% (92%–95%) |
:::


The context-free model of per-site preferences from section [3.3](/#context-dependent-adaptive-evolution-in-rubisco) comes close to Pinion and matches or exceeds antiGen on top 10% recall, but trails both on information gain.
It is a site-wise mutation–selection model in the classical form [@halpern1998evolutionary; @tamuri2012estimating], with one amino acid fitness profile per site shared across the tree (see Methods).
Across models, recall varies much less than information gain, where for Rubisco, every model ranks 91–92% of realized substitutions in its top 10%, while information gain ranges from 2.91 to 3.59 nats.
The 0.68-nat gap between the context-free model and Pinion means Pinion assigns the realized substitution about twice the probability.
Per-site preferences are thus enough to place most realized substitutions among a site's tolerated changes, and what separates the models is how much probability they concentrate on the substitution that actually occurs.

Beyond differences in model size and the ability to fine-tune a base pLM, there are other key differences between Pinion and antiGen.
One difference in model formulation is co-training with $L_\mathrm{MLM}$ objective rather than solely training under a substitution-based objective.
We find that moving to pure substitution objective in the primary Pinion model changes AA-space info gain by −0.15 nats for S9, −0.07 nats for Rubisco and −0.03 nats for PROTEIN.
This suggests a spectrum in degree of adaptation and non-equilibrium dynamics where including MLM signal is more beneficial for proteins under more purifying selection.
Another difference in model formulation is that Pinion is formulated in DNA-space, which constrains single-step mutations by the genetic code and allows estimation of nucleotide mutation rate differences. 
We find that an ablated model trained in amino acid space degrades performance with changes in AA-space info gain of −0.21 nats for S9 and −0.07 nats for Rubisco, but improves performance with +0.08 nats for PROTEIN.

A third difference is the fixation law.
Pinion weights each mutation by its Kimura fixation probability, which suits long timescales, where a substitution on a reconstructed phylogeny must both arise and fix.
antiGen omits a fixation law, a reasonable choice for densely sampled viral phylogenies in which many branches carry mutations that have not yet fixed, and DASM likewise uses a non-Kimura selection factor ([@tbl:model-approaches]).
In an ablation replacing the Kimura fixation law with log-linear selection, $P(m \mid x) \propto \mu(m \mid x) \, e^{\kappa \ell(m)}$, AA-space information gain matched or slightly exceeded the primary model's (+0.03 nats for S9 and +0.02 nats for Rubisco).
The fixation law therefore matters for interpreting $\gamma$ in units of $2N_e s$ rather than for prediction.

Beyond performance comparisons, our direct representation of fitness allows for biological investigation of fitness landscapes (as seen with S9 and Rubisco above) whereas antiGen predicts next substitutions without allowing interrogation of fitness effects.

# Discussion

Here, we present an approach to training protein language models on substitutions occurring over evolutionary time.
Like DASM [@matsen2026separating], Pinion is a mutation–selection model of codon substitution [@halpern1998evolutionary; @yang2008mutation; @rodrigue2010mutation; @tamuri2012estimating] in which a neural network supplies the selective effects.
In Pinion, the selective effects are the scaled log-odds of a co-trained protein language model.
Like the classical models, it weights each mutation by its rate and its Kimura fixation probability, and so assumes weak mutation, in which each substitution fixes before the next arises [@mccandlish2014modeling].
This assumption may fail in large, rapidly adapting populations where beneficial mutations compete [@desai2007beneficial].
Classical mutation–selection models give each site a fixed amino acid fitness profile that is shared across the whole tree, and their extensions couple sites only through protein structure or pairwise potentials [@robinson2003protein; @kleinman2010statistical].
Neural mutation–selection models such as DASM and Pinion instead learn a function that maps sequence to landscape, so a single network scores every possible mutation in any genetic background, including backgrounds never seen in training, such as held-out clades.

DASM [@matsen2026separating] and antiGen [@specht2026forecasting] also learn from reconstructed evolutionary histories, of antibodies and viruses respectively, but Pinion differs in expressing selection in population genetic units through the fixation probability and in co-training with masked language modeling.
As such models multiply, we recommend comparing them by information gain on held-out substitutions.
Information gain is the log probability of the realized substitution relative to a uniform null, or $\log P(m^* \mid x) - \log(1/C)$.
This is a strictly proper scoring rule whose expected value is highest only when predicted probabilities match the true distribution [@gneiting2007strictly].
It is the held-out counterpart of the training loss, much as perplexity is for language models, and rewards proper model calibration.
Rank-based metrics such as top-10% recall ignore calibration and saturate quickly.
Once most realized substitutions fall within a model's top 10% of candidates ([@tbl:model-comparison]), recall cannot reward concentrating probability on the substitution that actually occurs.
Looking forwards, a shared set of held-out substitutions could serve evolutionary prediction as ProteinGym serves deep mutational scanning [@notin2023proteingym].

Next-substitution prediction gives protein language models a training signal that complements masked language modeling, and co-training outperformed either objective alone in both lattice proteins and S9 ([@fig:lambda; @fig:s9-sweep]).
Interpreting masked language model scores as fitness assumes that sequences are sampled from the stationary distribution on a fixed fitness landscape (see [Supporting Results](supplement/#sequence-frequencies-at-equilibrium) and [@weinstein2022nonidentifiability]).
By conditioning on each parent sequence, the substitution objective doesn't require stationarity and permits training on sequences actively climbing in fitness ([@fig:climb]).
Unlike masked language modeling, substitution training also does not require thinning, as closely related sequences add short, well-resolved branches rather than redundant samples ([@fig:thinning; @fig:interaction]).
However, substitution training depends on accurate phylogenetic reconstruction, and long branches with multiple hits will necessarily be an imperfect proxy.
Phylogenies can be built from existing collections of coding sequences, so substitution training draws additional signal from data already in hand.
We expect that protein and genome foundation models could benefit from adding it alongside their standard language modeling objectives.

Training on substitutions calibrates protein language model scores allowing evolutionary forecasting.
This calibration yields scaled fitness effects in the natural population genetic units of $\gamma = 2 N_e s$ for every available mutation and every realized substitution.
In Rubisco, substitution rates within each $\gamma$ class follow the Kimura expectation $\phi(\gamma)$ without rescaling and the model's expected dN/dS tracks empirical dN/dS across the tree ([@fig:rubisco-fitness-effects; @fig:rubisco-dnds]).
The dN/dS metric has long been a simple measure of natural selection during molecular evolution.
However, dN/dS below 1 can easily conceal a mixture of purifying and positive selection where most available mutations are deleterious but many fixations are advantageous [@eyrewalker2006genomic].
Rubisco shows exactly this pattern.
Its dN/dS is 0.13, yet the 2.0% of available nonsynonymous mutations with $\gamma > 0$ account for 67% of realized nonsynonymous substitutions ([@fig:rubisco-fitness-effects], [@fig:rubisco-dnds]).
This pinpoints selection and yields a more powerful site-specific and context-specific measurement of fitness effects compared to traditional approaches.
We demonstrate that estimating fitness landscapes allows next-substitution prediction in held-out clades ([@fig:s9-fitness-effects], [@fig:rubisco-fitness-effects], [@tbl:model-comparison]).
Because our trees are sampled at a single time point, substitutions occurring repeatedly between training and held-out test clades can inform predictions across the split, so this evaluation tests generalization across contemporaneous lineages rather than forecasting forward in time.
Future work should test forward-in-time-prediction in application areas including pathogen surveillance of viruses like seasonal influenza and SARS-CoV-2, antibiotic resistance evolution and antibody affinity maturation.

Pinion also serves as an evolutionary microscope, showing how fitness landscapes change across a phylogeny.
On a fixed landscape at equilibrium, uphill and downhill substitutions balance [@mustonen2010fitness], and a context-free model with one fitness profile per site finds little adaptive evolution in Rubisco.
With genetic background included, most fixed substitutions in land plants are adaptive, consistent with lineages tracking a landscape that shifts beneath them.
These shifts bear on the question of predictability and contingency raised at the outset [@gould1989wonderful].
Across 36 independent C3 to C4 origins in 10 families, Rubisco landscapes shifted in a shared direction, including at sites that kept their ancestral residue ([@fig:rubisco-context-pca]).
Predictability may therefore extend beyond repeated substitutions to repeated changes in the landscape that selects them.
Because Pinion sees only sequence, it cannot separate shifts caused by genetic background from those caused by environment, such as the move to C4 photosynthesis.
Future variants could condition fitness on environment directly, for example on photosynthetic pathway, temperature or host.

More broadly, evolution has tested mutations across countless genetic backgrounds and environments for billions of years, leaving a record only of those that fixed.
Models trained on this record at scale and conditioned on environment could chart the space that life has explored, and predict how fitness landscapes shift with each new mutation and each change in environment.

# Methods

## Ribosomal protein S9 phylogenies

We downloaded all NCBI RefSeq [@oleary2015refseq] genome assemblies from five bacterial phyla (Actinomycetota, Bacillota, Bacteroidota, Cyanobacteriota and Pseudomonadota) using the NCBI Datasets command-line tool [@oleary2024datasets].
The 120 bacterial marker genes of GTDB (bac120) were identified using GTDB-Tk [@chaumeil2022gtdbtk] version 2.6.1, subcommand `identify`, reference data r226 [@parks2025gtdb], which runs Prodigal version 2.6.3 [@hyatt2010prodigal] internally.
In total 450,770 assemblies had at least one bac120 marker.
We retained the nucleotide coding sequences of ribosomal protein S9 (Pfam PF00380.20 [@mistry2021pfam]), keeping one copy per genome. When several copies were found, the one closest in length to the median single-copy length was kept.
This yielded 2475 sequences for Cyanobacteriota, 22,574 for Bacteroidota, 53,232 for Actinomycetota, 122,009 for Bacillota, and 248,781 for Pseudomonadota.
Sequences were translated (genetic code 11), and aligned to the PF00380.20 profile HMM using hmmalign from HMMER version 3.4 [@eddy2011hmmer]. 

A tree was then inferred using VeryFastTree version 4.0.5 [@pineiro2024veryfasttree] with parameter `-lg`, run single-threaded since multi-threaded runs are non-deterministic.
Full-length proteins were aligned using FAMSA version 2.5.2 [@deorowicz2016famsa] and back-translated into a codon alignment.
Columns occupied by fewer than 2% of sequences were removed.
Ancestral sequences were inferred using TreeTime version 0.11.4 [@sagulenko2018treetime], and each tree was exported using Augur version 32.1.0 [@huddleston2021augur] in the Auspice JSON format of Nextstrain [@hadfield2018nextstrain] with its root sequence and per-branch nucleotide mutations. 
Note that branch lengths are those of the protein tree, not nucleotide substitutions per site.

## Rubisco large subunit phylogeny

The rbcL dataset follows the S9 procedure above, with the following differences. 
Sequences were retrieved from NCBI Nucleotide [@sayers2025genbank] (query `rbcL[Gene Name] AND txid33090[Organism:exp]`, October 9th, 2026, 332,600 records) and the annotated rbcL CDS was extracted from each record (326,483 candidates).
We kept complete and near-complete sequences (≥ 90% coverage of spinach rbcL, NP_054944.1), masked 1902 codons with reviewed frameshifting read errors, collapsed identical sequences within a species, and manually excluded 222 misplaced, chimeric, misidentified, or contaminated sequences, which yielded 61,193 sequences. 

Codon alignment (FAMSA version 2.4.1) was performed as for S9, but with a 0.1% occupancy floor instead of 2%, to retain more insertions. 
The tree was inferred from the 492-codon alignment rather than from proteins, as rbcL is much less divergent than S9.
Furthermore, as rbcL alone misplaces parts of the Panicoideae, Chenopodiaceae and Cyperaceae backbones, the tree was constrained to 36 splits from published phylogenies (listed with their sources at [github.com/holotypebio/rubisco/blob/c6d421e/phylogenetic/defaults/constraints.tsv](https://github.com/holotypebio/rubisco/blob/c6d421e/phylogenetic/defaults/constraints.tsv)). 

IQ-TREE version 3.1.4 [@wong2026iqtree3] was used with parameters `-m GTR+F+G4 -fast` from a VeryFastTree starting tree, then the tree was rooted between Chlorophyta and Streptophyta. 
In TreeTime version 0.12.1, terminal gaps were treated as missing data at ends annotated as partial, and as gaps elsewhere.
Finally, each tip was labelled C3, C4, C3–C4, or CAM from published rule tables [@sage2016; @osborne2014; @lundgren2017; @gilman2023], and pathways at internal nodes were reconstructed with the mugration model of TreeTime via Augur.
All rbcL steps used Augur 34.1.4.

## Tree post-processing

For both proteins above, we capped each internal node at four leaf children (internal children are always kept), so that large polytomies (nodes with many children) do not dominate the training data.
The S9 trees were further processed in two steps.
First, subtrees of at most 20 tips were pruned when their stem branch had a divergence greater than 1.0 expected amino-acid substitutions per site, or carried point substitutions in more than 20% of gene positions. 
Second, since VeryFastTree leaves an arbitrary root, each tree was rerooted on the edge that best separates the basal lineages of its phylum from the crown lineages in the GTDB r226 species tree, with tips mapped to GTDB species representatives by genome accession (at least 10 basal tips).
In total, the final S9 trees contain 53,594 tips (1112 to 21,818 per phylum), and the rbcL tree contains 53,934 tips.

## Substitutions

From trees to substitution records
  - What a record is. Each record is one parent node's sequence plus one observed single-nucleotide substitution on the branch to its child. The candidates are all $9n$ single-nucleotide neighbours of the parent. Each candidate is synonymous, nonsynonymous or nonsense.
  - Branches with several substitutions. On the empirical trees, each substitution becomes its own record against the same parent, because the order within a branch is unknown. Lattice branches always carry exactly one substitution, so this only applies to S9 and rbcL.
  - What is dropped. Indels, observed nonsense substitutions, and parents with an internal stop. Codons with gaps or ambiguous bases are removed from the parent's coding sequence.
  - Synonymous substitutions stay in as targets. S9 has 127,671 synonymous against 31,949 nonsynonymous training records.

## Data splits

Held-out clades (shared by both data types)
  - Algorithm. Pick a random tip and walk back until at least 5 nucleotide mutations have accumulated. Mark that ancestor's whole clade, including the ancestor, as test. Skip clades larger than 1% of tips, and repeat until 10% of tips are test.
  - Branch labels. A branch takes its child's label, so the stem branch into a test clade is a test branch.
  - Realised shares. About 8% of S9 substitutions and 6.5% of rbcL substitutions end up held out.
  - Held-out clade sequences appear in neither training stream. The MLM corpora are built only from training-split nodes: training keyframes on the lattice, and training tips plus reconstructed ancestors on the empirical trees.

Lattice-only levels
  - Held-out trajectories are independent walks from the test shard.
  - Held-out ligands are the 50 landscapes never trained on.
  - Training mix. Each ligand's training corpus is its tree's branches plus 2000 transitions sampled from its training trajectories. 

Validation for checkpoint selection
  - Lattice. A separate validation set comes from the training region: seeded sub-clades of at least 20 nodes covering about 10%, plus 10% of trajectories held out whole.
  - Empirical. There is no separate validation set. Held-out clades serve both for selection (the one-epoch length, λ and the MLM corpus in the S9 sweep) and for reporting.

## Model architecture

Architecture notes:
  - ESM C 600M [@candido2026language], fully fine-tuned from its pretrained weights, with no conditioning input.
  - Readout as for the lattice model: wildtype-marginal log-odds $\ell$ from the unmasked parent, and $\gamma = \kappa \ell$ with one learned $\kappa$ per protein (the five S9 phyla share one $\kappa$).
  - The same mutation head as the lattice model (2 layers, width 128, 4 heads), reading the parent's full coding sequence (about 435 nt for S9 and 1430 nt for rbcL) and averaging over positions to give 12 logits.
  - Candidates are all single-nucleotide changes of the parent coding sequence; synonymous changes have $\gamma = 0$ and nonsense changes are excluded.

## Model training

Training notes:
  - One stage from the pretrained weights under $L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}$ with $\lambda = 0.5$, for 10,000 steps at batch size 16 (1.0 epoch for S9, 1.03 for rbcL).
  - S9 data are 159,620 training substitutions (31,949 nonsynonymous) pooled across five phyla, with 13,975 in held-out clades. rbcL data are 155,173 training substitutions (59,036 nonsynonymous), with 10,833 held out. Held-out clades are whole clades assigned to the test split.
  - MLM sequences are every training-split node of the trees, tips and reconstructed ancestors, deduplicated: 42,028 for S9 (mean length 145) and 37,194 for rbcL (mean 476). A batch of 16 is drawn alongside each substitution batch.
  - Masking of 15% of residues, chosen independently, all replaced by the mask token (no 80/10/10). Special tokens are never masked and there is no per-sequence minimum.
  - Optimizer is AdamW with learning rate $10^{-4}$ for the pretrained trunk and $2 \times 10^{-3}$ for new parameters ($\kappa$, mutation head), weight decay 0.05 on all parameters, 100 warmup steps then cosine decay to zero, gradients clipped at norm 1. bf16 mixed precision; no dropout or label smoothing.
  - Replicates and selection. One run per protein (seed 42); the final checkpoint is used. $\lambda$, the MLM corpus and the one-epoch length were chosen from the S9 sweep on held-out-clade information gain, and rbcL uses the S9 recipe unchanged.
  - S9 sweep. 20,000 steps per arm; $\lambda \in \{0, 0.5, 1\}$ with a broad rehearsal corpus of 500,000 sequences [@candido2026language], and the broad and narrow corpora compared at $\lambda = 0.5$.
  - Compute. One 80 GB GPU per run; full fine-tuning takes about 1 h for S9 and 2 h for rbcL.

## Related modeling approaches

Pinion builds on recent models that learn protein evolution from phylogenetic data ([@tbl:model-approaches]).
DASM [@matsen2026separating] combines a neutral nucleotide mutation model with learned amino-acid selection factors to predict a child antibody sequence, given its parent and a fitted branch length.
A DASM-style model trained with whichmut objective of the netam implementation of DASM [@matsen2025netam] instead normalizes mutation–selection weights over the parent's single-nucleotide neighbors, as Pinion does.
Forthcoming work uses this objective to extend DASM to SARS-CoV-2 evolution.
antiGen [@specht2026forecasting], trained on viral phylogenies, normalizes scores jointly over positions and amino-acid replacements, without an explicit mutation model.
PEINT [@koehl2026peint] predicts a related protein sequence conditional on an input sequence and evolutionary distance, using pairs of observed sequences from phylogenetic trees.
MutaGAN [@berman2023mutagan] likewise generates descendant sequences, using a sequence-to-sequence generative adversarial network trained on parent–child pairs from an influenza hemagglutinin phylogeny.

:::table{#tbl:model-approaches .small}
**Neural models trained on phylogenetic data.**
The + whichmut column describes a DASM-style selection model trained with netam's whichmut objective.
A dash indicates that a component is not used or not represented separately.
The 'wiggle' selection factor is $f(z) = e^{0.3 (z-1)}$ when $z<1$ and $f(z) = z^{0.3}$ when $z\geq1$.

|                       | Pinion                       | DASM                              | + whichmut                   | antiGen                                | PEINT                   |
|:----------------------|:-----------------------------|:----------------------------------|:-----------------------------|:---------------------------------------|:------------------------|
| Training examples     | Substitutions                | Parent–child pairs                | Substitutions                | Substitutions                          | Sequence pairs          |
| Prediction target     | Next nucleotide substitution | Child codons, including unchanged | Next nucleotide substitution | Next amino-acid change, including gaps | Full protein sequence   |
| Evolutionary distance | —                            | Fitted per pair                   | —                            | —                                      | Model input             |
| Mutation component    | Jointly learned spectrum     | Separately fit; held fixed        | Separately fit; held fixed   | —                                      | —                       |
| Selection component   | Kimura $\phi(\kappa\ell)$    | 'Wiggle' $f(z)$                   | 'Wiggle' $f(z)$              | —                                      | —                       |
| MLM co-training       | Yes                          | —                                 | —                            | —                                      | Yes                     |
:::

The mutation–selection factorization shared by Pinion and DASM follows classical codon models [@halpern1998evolutionary; @yang2008mutation].
DASM extends DNSM [@matsen2025dnsm], which learns one selection factor per site, to one selection factor per site and amino acid.
Related work in antibodies combines nucleotide mutation models with selection scores derived from protein language models [@johnson2025nucleotide].

In Pinion, the selection factor is the Kimura fixation probability $\phi(\gamma)$, with $\gamma = \kappa\ell$ in the population genetic units of $2N_e s$.
We co-train the same protein model on masked residues and observed substitutions.
When sequences are sampled at equilibrium, masked language modeling estimates the same scaled selective effects, so the two objectives share one fitness scale (see [Supporting Results](supplement/#sequence-frequencies-at-equilibrium)).
PEINT also combines masked language modeling with evolutionary prediction, but predicts a complete sequence rather than a single substitution.

DASM uses Thrifty [@sung2025thrifty] to estimate mutation probabilities from out-of-frame antibody sequences and holds this mutation model fixed during selection training.
We instead learn a parent-specific spectrum of relative nucleotide mutation rates jointly with selection.
Synonymous changes have $\gamma = 0$ and $\phi = 1$, so their weights depend on the mutation spectrum alone and give the joint fit a neutral reference.

## Evaluation metrics

Core metrics
  - Information gain. $\log P(m^* \mid x) - \log(1/C)$ in nats for the observed substitution $m^*$, averaged over substitutions, against a uniform null over all $C = 9n$ candidates, nonsense included.
  - Nonsynonymous information gain. For nonsynonymous substitutions, $P$ is renormalized over the parent's nonsynonymous candidates and compared with a uniform null over that pool. This scores the selection model without credit for predicting synonymous changes.
  - Where and which. Nonsynonymous information gain splits exactly into a site term, $\log P(i^* \mid x) - \log(n_{i^*}/N)$, and a residue term, $\log P(m^* \mid i^*, x) - \log(1/n_{i^*})$, where $n_i$ is the number of nonsynonymous candidates at codon $i$ and $N = \sum_i n_i$. DASM scores held-out sequence pairs on these two questions separately, the second as a conditional perplexity over the amino acid at each changed site [@matsen2026separating]. The residue term corresponds to $\log 19 - \log(\text{cond-ppl})$, except that its null is the codon's nonsynonymous single-nucleotide candidates rather than all 19 amino acids.
  - Top-10% recall (recall@10%). The fraction of substitutions whose observed candidate ranks in the model's top 10% of candidates, with ties at the boundary split fractionally. The nonsynonymous version ranks within the nonsynonymous pool.
  - Fitness Spearman (lattice only). The rank correlation between the model's $\gamma$ and the true fitness effect $s$ over every nonsynonymous candidate of a ligand's evaluation parents. It doesn't depend on $\kappa$ or $\mu$.

Amino-acid space for model comparison
  - Candidates. The $19n$ single amino-acid changes of the parent protein, against a uniform null of $1/(19n)$.
  - Projection. Our model's probability for an amino-acid change is the sum of $P$ over the nonsynonymous nucleotide  candidates that produce it, within the nonsynonymous pool. Changes that no single nucleotide change reaches get zero. The comparison model scores the $19n$ changes directly.
  - Genetic code alone. A uniform distribution over reachable nucleotide changes already scores 1.21 nats for S9 and 1.20 for rbcL in this space. This part of every model's amino-acid-space information gain reflects reachability rather than prediction.

## Fitness effects

Distribution of fitness effects
  - Estimates. $\gamma = \kappa\,\ell$ from the unmasked parent for every nonsynonymous candidate. Available mutations are all nonsynonymous single-nucleotide candidates of the corpus parents, not weighted by $\mu$. Realized substitutions are the observed nonsynonymous substitutions.
  - Fixation propensity (S9). The ratio of realized to available $\gamma$ densities in 0.25-wide bins, compared with $\phi(\gamma)$ rescaled to the same mean, so the comparison is of shape only.

dN/dS from synonymous changes (rbcL)
  - Neutral expectation. A branch's synonymous changes act as its clock. With $k_\mathrm{syn}$ synonymous changes off parent $x$, the expected number of neutral changes in a set $\mathcal{S}$ of nonsynonymous candidates is $k_\mathrm{syn}\,\mu(\mathcal{S})/\mu(\mathrm{syn})$, using the model's mutation spectrum. Empirical dN/dS is observed over expected.
  - By $\gamma$ class. Nonsynonymous candidates are binned by $\gamma$ in unit bins, and each bin's dN/dS is compared with the unscaled $\phi(\gamma)$, over all branches and over held-out branches.
  - Tree tiles. The tree is cut bottom-up into disjoint tiles of adjacent branches, each closed once it holds at least 200 synonymous changes. Each tile's empirical dN/dS is compared with the model's expectation from $\omega(x)$ at its parent nodes.
    - Uncertainty. 95% intervals resample plant families.

Context-free baseline
  - Model. A site-wise mutation–selection model in the classical form [@halpern1998evolutionary; @tamuri2012estimating]. Each alignment column $i$ has one amino acid fitness profile $\beta_i(v)$, shared across the tree, so a change $r \to v$ at column $i$ has $\gamma_\mathrm{add}(i: r \to v) = \beta_i(v) - \beta_i(r)$ in any genetic background. Candidates are weighted $\mu(m \mid x)\,\phi(\gamma_\mathrm{add}(m))$ as in Pinion, with $\mu$ fixed to the trained model's mutation spectrum and the same fixation probability $\phi$, so only the selection term loses its dependence on sequence background. The mutation spectrum comes from Pinion's DNA-only mutation head; the baseline's selection term involves no neural network.
  - Fit. $\beta$ minimizes $L_\mathrm{subst}$ on the training substitutions, with an L2 penalty on the profiles centered within each column. The penalty is chosen from $10^{-4}$ to 1 by validation likelihood on whole families holding about 15% of the training substitutions, then $\beta$ is refit on all training data. Families are plant families for Rubisco and GTDB families for S9, where a node's family is the majority family of its descendant tips. S9's profiles are fit separately for each phylum's alignment. The selected penalty was 0.01 in every case.

Landscapes across the tree (rbcL)
  - Node landscape. Within-site-centered effects $\tilde\gamma_{i,v} = \kappa\,(\ell_{i,v} - \overline{\ell_i})$ over the 475 alignment columns present in at least 99% of nodes, times 20 amino acids.
  - Embedding. PCA is fit on up to 400 nodes per major clade, then every node is projected onto it.
  - C4 origins. An origin is a C4 node whose parent is C3 or C3–C4, with pathway confidence at least 0.9 at both and at least two C4 tips. Its family is the majority family of its C4 tips, and its shift is the mean landscape of its internal C4 descendants minus its parent's. Convergence is the cosine between an origin's shift and the mean shift of the other families, with each family weighted equally.
  - Placebos and intervals. The null uses pure-C3 internal branches matched by taxonomy, size and depth. Intervals come from a hierarchical bootstrap over families, then origins.
  - Effect shifts. On single-amino-acid branches, $\Delta\gamma = \gamma_\mathrm{child} - \gamma_\mathrm{parent}$ at columns that kept their residue. Branches count as confident when at least 80% of descendant tips carry the derived residue, at least 80% of sister tips carry the ancestral one, and branch support is at least 0.8. Distance is the minimum heavy-atom distance in spinach Rubisco (8RUC, spinach numbering). Sequence-local means within 3 columns. A structural contact is under 5 Å and not local. The null permutes substitution sites across branches.

## Reproducible research

All data, analysis workflows and figures are openly available in the GitHub repo [github.com/holotypebio/next-step-prediction](https://github.com/holotypebio/next-step-prediction).
Code for lattice protein simulations is available in [github.com/holotypebio/trellis](https://github.com/holotypebio/trellis).
Model training is orchestrated with the public repo [github.com/holotypebio/manifold](https://github.com/holotypebio/manifold).
