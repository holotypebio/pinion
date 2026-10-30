---
title: Next substitution modeling recovers protein fitness and enables evolutionary forecasting
group: Holotype
author_order: alphabetical
authors:
  - name: Trevor Bedford
  - name: Rayan Chikhi
  - name: Zehui Li
  - name: Sanjay Srivatsan
date: 2026-10-28
links:
  - name: holotype.bio
    url: https://holotype.bio/posts/next-step-prediction
  - name: github.com
    url: https://github.com/pegasus-research/next-step-prediction
---

# Abstract

Fitness scores from existing protein language models broadly correlate with experimental measurements from deep mutational scanning.
However, a direct connection to evolutionary outcomes have been largely lacking.
Here, we propose a new strategy for training protein language models by next substitution modeling where the training signal derives from phylogenetic ancestral state reconstruction and substitutions collected from  evolutionary datasets.
We combine this new substitution objective with traditional masked language modeling objective to arrive a new co-train objective that optimizes performance for synthetic lattice proteins and empirical proteins.
In training to predict next substitutions the model estimates a fitness landscape for each parent sequence and yields the fitness effect of observed substitutions.
In conserved ribosomal protein S9 this shows a preponderance of highly deleterious mutations and a realized nearly neutral walk.
In rubisco, we observe a subset of highly adaptive substitutions and we map changes in fitness landscape over the evolution of green plants, demonstrating converge in fitness effects during C3 to C4 transitions.
We believe that this new co-train objective can become a generic addition to training of protein language models providing an orthogonal training signal and calibration to evolutionary outcomes.

# Introduction

Gould's classic thought experiment of "replaying the tape of life" emphasized the role of historical contingency in shaping evolutionary outcomes [@gould1989wonderful].
Yet at the molecular scale, adaptation often follows constrained or repeated paths.
Experiments on β-lactamase show that only a small subset of mutational paths to increased antibiotic resistance are accessible to selection [@weinreich2006darwinian], while distantly related insects have independently evolved parallel amino acid changes in ATPα associated with resistance to plant toxins [@zhen2012parallel].
However, repeated functional adaptation does not always involve the same molecular changes.
In high-altitude birds, increases in hemoglobin oxygen affinity have evolved repeatedly through different amino acid substitutions whose effects depend on the genetic background [@natarajan2016predictable].
These observations suggest that evolutionary change may be predictable, but that predictability depends on the genetic and environmental context in which mutations arise.

Fitness landscapes provide a conceptual basis for evolutionary prediction by describing how genetic variation affects fitness in a given environment [@wright1932roles; @devisser2014empirical].
Epistasis makes these effects dependent on genetic background, so the same mutation can be favored in one background and disfavored in another [@starr2016epistasis].
Under a model of successive fixations, the probability of each next substitution is proportional to its mutation rate multiplied by its fixation probability, which depends on its selective effect and effective population size [@kimura1962probability].
This defines a concrete forecasting task: given a current sequence, assign probabilities to its possible next substitutions.
The challenge is to infer context-dependent fitness effects and translate them into substitution probabilities.

Protein language models learn patterns of sequence variation and functional constraints from the diversity of naturally occurring proteins [@rives2021biological; @elnaggar2021prottrans; @madani2023large].
In masked language modeling, models learn the conditional probability of an amino acid given its surrounding sequence.
The log-odds of a variant residue relative to the reference are commonly used to score mutations, and these scores correlate with functional measurements from deep mutational scanning without requiring experimental labels during training [@meier2021language].
This success suggests that models trained on sequence variation recover information about the constraints imposed by selection.
However, correlation with an experimental phenotype does not establish that model scores are calibrated estimates of selective effects in natural populations.
Connecting these scores to evolutionary forecasts requires both a population genetic interpretation and evaluation against substitutions that actually occur.

Following DASM [@matsen2026separating] and antiGen [@specht2026forecasting] in learning from reconstructed evolutionary histories, we develop a framework grounded in population genetics for next-substitution prediction.
We connect context-dependent protein-model scores to scaled selective effects and combine these effects with mutation rates and fixation probabilities to define a next-substitution likelihood.
This likelihood provides both a forecasting criterion and a training objective that can be combined with masked language modeling, without requiring experimental fitness labels.
Using synthetic lattice proteins, we evaluate recovery of known fitness effects and generalization across evolutionary histories and landscapes.
Applications to ribosomal protein S9 and rubisco demonstrate improved prediction of held-out substitutions and allow us to examine how genetic background shapes selective effects and evolutionary rates.

# Results

## Lattice protein synthetic data

### Lattice protein corpus generation

We use lattice proteins [@lau1989lattice] to test whether models can recover fitness effects and predict evolutionary substitutions in a system with known fitness landscapes and evolutionary histories.
Each protein consists of 18 amino acids encoded by a 54-nucleotide DNA sequence and folds as a self-avoiding walk on a two-dimensional square lattice ([@fig:lattice]).
Non-bonded residues at adjacent lattice positions interact through amino-acid-specific contact energies [@miyazawa1985estimation].
These energies determine the Boltzmann distribution over conformations, with the lowest-energy conformation defining the native fold.
We define fitness as the frequency of the protein in its native fold multiplied by the negative binding energy of that fold to the ligand [@bloom2004stability].
High fitness thus requires both stable folding and favorable binding.
<!--Within each landscape, substitutions can alter contacts and the preferred fold, making their fitness effects dependent on the surrounding sequence.-->

:::figure{#fig:lattice component=lattice-schematic dataset=complex6_scurve panels=3 ligand=true}
**Lattice proteins as a synthetic system with a known fitness landscape.**
Each sequence folds as a self-avoiding walk on a two-dimensional square lattice.
Residues are colored by class (hydrophobic, polar, charged) and interact through contacts between lattice-adjacent, non-bonded positions.
Panels show representative conformations drawn from the Boltzmann ensemble at temperature $T$, with the target ligand (purple) held fixed.
Fitness combines fold stability and ligand binding as $f = \mathrm{EQ} \times (-\mathrm{BE})$, where $\mathrm{EQ}$ is the equilibrium fraction of the ensemble in the native (lowest-energy) fold and $-\mathrm{BE}$ is the negative binding energy of that native fold to the ligand.
:::

We evolve these proteins at the DNA level under origin–fixation dynamics, where mutations arise rarely enough that each fixes or is lost before the next appears [@mccandlish2014modeling].
At each step, we evaluate the fitness effects of all single-nucleotide mutations and sample the next substitution in proportion to its mutation rate and Kimura fixation probability [@kimura1962probability], which depends on its fitness effect and the effective population size. 
Synonymous mutations are neutral and mutations introducing stop codons are lethal.
We generate distinct fitness landscapes for 1,000 ligands, divided equally between simple four-residue ligands and more complex bent shapes.
We vary mutation spectra and effective population sizes among ligands and generate both independent evolutionary trajectories and branching phylogenies on each landscape.
<!--Recording every substitution gives us sequence corpora with known evolutionary histories and fitness effects, allowing us to evaluate prediction across shared ancestry, independent trajectories and distinct landscapes.-->

### Objective and generalization

Our overall goal is to predict substitutions along evolutionary trajectories.
We evaluate models by predicting the next substitution, where each model places a probability distribution $P(m)$ over the single-nucleotide neighbors of the parent sequence.
We score the substitution that actually occurred using information gain over a uniform baseline and recall hit rate of the fraction of observed substitutions in the model's top 10% of candidates.
Because lattice protein fitness is exactly computable, we also measure the Spearman correlation between the model's fitness ranking and the true fitness ranking of nonsynonymous mutations.
We evaluate each metric on the training sequences themselves, unseen clades from the training trees, independent trajectories on training landscapes and entirely new ligands, a progression of increasing distribution shift ([@fig:evaluation]).

:::figure{#fig:evaluation component=eval-levels dataset=levels}
**Lattice protein evaluation uses increasing levels of held out data.**
Within a training landscape (defined by one ligand), *train* is the parent sequences and substitutions the model saw, *held-out clade* is unseen branches of the same phylogenetic tree, *held-out trajectory* is independent evolutionary walks on the same landscape, and *held-out ligand* uses branches and trajectories for an entirely new landscape.
:::

### Population genetics and masked language modeling

Traditional approaches in protein language models apply _masked language modeling_ (MLM) to predict masked amino acid residues given surrounding sequence context [@meier2021language].
Models trained with this objective predict mutational effects measured by deep mutational scanning, with  Spearman rank correlations of approximately 0.4 in the ProteinGym benchmark [@notin2023proteingym].
Here, we describe the population genetic basis for this objective and demonstrate this approach on synthetic lattice protein data.

We consider a haploid population evolving on a constant fitness landscape in the weak mutation regime, where substitutions occur one at a time.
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

At a site $i$, we compare variant $v$ with reference $r$ with fitness difference $s = f_v - f_r$ while holding the remaining sequence $a_{\setminus i}$ fixed ([@fig:mlm_logodds_selection_coefficient]).
Detailed balance of the fixation chain, $P_{r \rightarrow v}(s) \,/\, P_{v \rightarrow r}(-s) = e^{2 N_e s}$, gives the equilibrium log-odds
$$\log \frac{\pi(v \mid a_{\setminus i})}{\pi(r \mid a_{\setminus i})} = 2 N_e\,(f_v - f_r) = \gamma.$$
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
A perfectly calibrated model would read out $\gamma$ directly, however, MLM doesn't guarantee calibration [@guo2017calibration] and in practice $\ell$ sits on the classifier's own logit scale and needs to be rescaled.

:::figure{#fig:plm_site_conditional_frequencies src=figures/plm_site_conditional_frequencies.svg}
A masked model reconstructs a masked residue from its background, estimating the site-conditional frequency $p(\text{residue} \mid \text{background})$; its log-odds against the reference residue is $\ell$.
:::

We convert model log-odds into fixation probabilities and normalize across candidate mutations ([@fig:kappa_calibration_kimura_readout]).
We introduce a single positive scalar $\kappa$ to calibrate the overall scale of these estimates $\gamma(m) = \kappa\,\ell(m)$.
Each candidate is then weighted by its fixation probability and these weights are normalized over the potential mutations,
$$\phi(\gamma) = \frac{\gamma}{1 - e^{-\gamma}} \qquad P(m) = \frac{\phi(\gamma(m))}{\sum_{m'} \phi(\gamma(m'))}.$$
Beneficial mutations receive weights greater than 1, deleterious mutations receive weights less than 1, and synonymous changes have $\gamma = 0$ and $\phi = 1$.
Within this approximation, $N_e$ and $s$ enter only through their product $2N_e s$, so $\kappa$ calibrates the model's estimate of this combined quantity.

:::figure{#fig:kappa_calibration_kimura_readout src=figures/kappa_calibration_kimura_readout.svg}
The readout maps the language model's log-odds $\ell$ with arbitrary scale to $\gamma = \kappa\,\ell$, applies the Kimura tilt $\phi(\gamma)$ and normalizes to a distribution over candidate substitutions.
:::

The stationary relationship described above motivates masked language modeling (MLM) as a first training objective.
We mask residue positions $M$ in a protein sequence $a$ and train the model to reconstruct them from a corrupted input $\tilde a$.
The masked cross-entropy loss is
$$L_\mathrm{MLM} = -\frac{1}{|M|}\sum_{i \in M} \log p_{\theta,i}(a_i \mid \tilde a),$$
averaged over sequences and choices of $M$.
When the training corpus represents the stationary distribution on a fixed landscape, the masked conditionals provide estimates of scaled selection.
This is the standard approach for protein language models to learn fitness of sequences and variants.
To test this approach on lattice proteins, we train a small transformer with 4.9 million parameters from scratch (see [Methods](#methods)).

However, closely related sequences share inherited residue patterns and densely sampled lineages give these patterns greater weight in the training loss.
To reduce redundancy, protein language model training commonly clusters sequences by protein identity and samples representatives from the clusters [@meier2021language].
Without thinning, phylogenetic happenstance in covariance across sites can masquerade as epistatic relationships.
We find that this thinning also improves generalization of fitness prediction in the lattice system when training solely with the MLM objective ([@fig:thinning]).
Notably, performance for held-out clades declines with thinning, while performance for held-out trajectories improves with modest thinning.
Based on these results, we select thinning at 94% identity for our MLM model.

:::figure{#fig:thinning component=metrics dataset=thinning}
**Thinning the training corpus improves generalization of fitness prediction from masked language modeling.**
Performance of models trained solely by masked language modeling as a function of the protein-identity threshold used to thin the training corpus.
The x-axis ranges from raw sequences without clustering to representatives clustered at 50% identity.
Panels show information gain over a uniform baseline, recall at 10% and Spearman correlation between model log-odds and true selective effects.
Points show means over training seeds, with error bars giving $\pm 1$ sd.
Controls switch between showing combined, simple or complex ligands, and between showing nonsynonymous or all substitutions.
:::

### Next substitution modeling

Thinning reduces redundancy, but does not ensure that the remaining sequences represent equilibrium.
Lineages sampled during adaptation or following a change in environment need not have reached their stationary distribution.
We instead train the model to predict the observed transitions between sequences ([@fig:substitutions_recover_gamma]).
In the lattice trajectories and trees, each training transition consists of a parent DNA sequence $x$ and the single-nucleotide substitution $m$ producing its child.
The entire parent protein $a$ remains visible, and a single unmasked forward pass supplies the reference-to-variant log-odds for candidate amino acid changes.
These wildtype-marginal scores are distinct from the masked conditionals used above.
We gather the scores for the single-nucleotide neighbors of $x$, apply the same fixation weights and normalize jointly over candidate positions and replacements.

:::figure{#fig:substitutions_recover_gamma src=figures/substitutions_recover_gamma.svg}
**Realized substitutions learn scaled selection coefficient.**
Wildtype-marginal scores of potential 1-step mutations produce estimates of scaled selection coefficient $\gamma = \kappa \ell$.
These $\gamma$ estimates values are then converted into fixation probabilities and normalized to score realized substitutions.
:::

The substitution cross-entropy loss is
$$L_\mathrm{subst} = -\log P_{\theta,\kappa}(m \mid x),$$
averaged over observed transitions.
Synonymous events remain in the loss, with their selective effects fixed at zero.
Gradients pass through the fixation weights and their normalization into the protein language model and the global calibration parameter $\kappa$.
This objective fits the conditional probability of a substitution given its parent, so it does not require parent sequences to be sampled at equilibrium.
The supervision comes from observed sequence changes, without requiring fitness measurements as training labels.

Nucleotide mutation rates are unequal and can vary across sequence backgrounds.
DASM [@matsen2026separating] accounts for mutation bias using a fixed nucleotide mutation model fitted to out-of-frame antibody sequences, alongside a learned amino acid selection model.
Similarly, we use a separate nucleotide encoder to predict a parent-specific spectrum of relative rates for the 12 directed nucleotide changes.
These mutation weights multiply the fixation weights, so that the probability of the next substitution is proportional to $\mu_\psi(m \mid x) \cdot \phi(\gamma(m))$.
We train both components jointly, using synonymous changes to anchor the mutation spectrum and nonsynonymous changes to learn selective effects through the protein model.

### Co-training masked language and next substitution objectives

We next test whether combining residue reconstruction and substitution prediction improves performance.
Both objectives train the same protein model, with their relative weights controlled by $\lambda$ so that
$$L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}.$$
Here, $\lambda = 0$ gives pure masked language modeling and $\lambda = 1$ gives pure substitution training.

Using the full training corpus, we find clear evidence that training on substituion signal improves task performance over pure masked language modeling for both held-out clades and held-out trajectories ([@fig:lambda]).
However, we find that intermediate $\lambda$ weights give higher information gain, higher recall hit rate and higher Spearman correlation than pure substitution modeling as well.
Information gain generally peaks with $\lambda \approx 0.2$–$0.4$.
We select $\lambda = 0.4$ to move forward with based on optimizing information gain in held-out clades.

:::figure{#fig:lambda component=metrics dataset=lambda}
**Co-training improves next-substitution prediction.**
Performance as a function of the substitution weight $\lambda$ in the combined objective $L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}$.
$\lambda = 0$ is pure masked language modeling and $\lambda = 1$ is pure substitution training.
The training corpus is thinned at 94%.
Panels show information gain over a uniform baseline, recall hit rate and nonsynonymous fitness Spearman.
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between showing combined, simple or complex ligands, and between showing nonsynonymous or all substitutions.
:::

We then repeat the thinning experiment under co-training at $\lambda = 0.4$ ([@fig:interaction]).
Here we thin the sequences used for MLM while retaining the full set of substitution training examples.
Performance is less sensitive to thinning than under pure MLM, and co-training on the raw corpus outperforms the best-thinned MLM on the held-out evaluations.
For held-out clades, nonsynonymous info gain is approximately 1.80 under co-training on the full corpus, compared with 1.0 for the best MLM, and similarly for held-out trajectories, nonsynonymous info gain is approximately 1.06 under co-training and 0.68 under MLM.

:::figure{#fig:interaction component=metrics dataset=interaction}
**Co-training reduces the dependence on corpus thinning.**
Performance across the protein-identity thresholds in [@fig:thinning], comparing pure masked language modeling ($\lambda = 0$) with co-training at $\lambda = 0.4$.
Only the MLM sequence corpus is thinned; the substitution training examples are retained in full.
Panels show information gain over a uniform baseline, recall hit rate and nonsynonymous fitness Spearman.
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between showing combined, simple or complex ligands, and between showing nonsynonymous or all substitutions.
:::

### Scaling with data and model size

:::figure{#fig:scaling component=metrics dataset=scaling}
**Scaling of model performance with training data and model size at fixed compute.**
Held-out performance of the $\lambda = 0.4$ co-training runs as a function of the number of training ligands and model size measured as parameter count.
Training ligands are nested subsets scaling from 50 to 950, where 950 ligands represents 3.1M distinct amino acid sequences and 10.2M realized DNA substitutions.
Every training stage runs for the same number of steps at each ligand count, and each run is scored at its best-validation checkpoint.
Held-out clades and trajectories are evaluated on the 50 ligands shared by every subset.
Held-out ligands are evaluated on 50 ligands never seen during training.
Panels show information gain over a uniform baseline and Spearman correlation to true fitness of nonsynonymous mutations.
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between evaluation groups and between showing nonsynonymous or all substitutions.
:::

### Modeling adaptive trajectories

:::figure{#fig:climb component=metrics dataset=climb arm=trajectory subset=mean}
**Fitness predictions along lineages climbing to a fitness peak.**
Each lattice protein lineage starts from a random sequence and evolves to bind to a fixed ligand.
Each trajectory is 100 single-nucleotide substitutions and the fitness peak is generally reached within 30 to 50 substitutions.
At each step, we summarize substitutions that occurred, including scaled selection coefficient $\gamma$ of nonsynonymous substitutions (left), expected dN/dS based on distribution of selective effects (middle), and  nonsynonymous information gain of the next substitution (right).
Black lines show an oracle that knows the exact folded fitness landscape, the mutation spectrum and the fixation law.
Blue lines show the $\lambda = 0.4$ co-trained model from above (4.9M parameters, MLM corpus thinned at 94% identity), with bands giving $\pm 1$ s.d. over three training seeds.
Each step pools 8 lineages per ligand over 50 ligands per evaluation group.
For $\gamma$ and information gain, we weight the full model distribution by known exact nonsynonymous proportion at each transition to calculate the expected value.
Controls switch between evaluation groups and between the mean and median over lineages.
:::

## Empirical analyses

### Purifying selection and nearly neutral substitutions in ribosomal protein S9

We apply this model formulation to empirical protein evolution by adapting the ESMC 600M protein language base model [@candido2026language].
We use a co-train objective where $L_\mathrm{MLM}$ is the standard masked language modeling objective applied to an amino-acid sequence corpus and $L_\mathrm{subst}$ follows realized substitutions of particular proteins as derived from ancestral state reconstruction on large phylogenies (see Methods).

We first apply this model to ribosomal protein S9, which is a 130–170 amino acid protein of the small ribosomal subunit.
We reconstruct large phylogenies from 5 bacterial phyla, comprising 53,594 taxa and 159,620 training substitutions.
On a broad ESMC rehearsal corpus, we observe that an MLM-only objective with $\lambda = 0$ results in static behavior matched to ESMC base, while including S9 substitutions improves performance on held-out clades assessed as information gain of nonsynonymous substitutions over equal probability ([@fig:s9-sweep]A).
With a narrow MLM corpus constructed from just S9 sequences, we observe improved performance of co-train with $\lambda = 0.5$ relative to either pure-MLM or pure-substitution objectives ([@fig:s9-sweep]B).
Nonsynonymous information gain peaks for held-out clades at 1 epoch of training (dashed line at 10k steps).
After 1 epoch of training, memorization of the training data starts to degrade generalization.
In comparing co-train with $\lambda =0.5$ between corpus types, we observe improved performance on the narrow S9-specific corpus ([@fig:s9-sweep]C).
We treat this $\lambda = 0.5$, one epoch, narrow corpus model as as primary model in subsequent analyses and highlight it in [@fig:s9-sweep] with a blue dot. 

:::figure{#fig:s9-sweep component=card-curve dataset=s9-sweep}
**S9 recipe sweep over co-train weight and MLM rehearsal corpus.**
Each row varies one lever of the co-training recipe and within each row the four columns track training and held-out nonsynonymous information gain (nats) and training and held-out median distribution of fitness effects $\gamma$.
Each panel shows summary statistic versus training step, where 20,000 steps is equal to 2.0 epochs, and the dashed vertical line at 10,000 steps indicates 1.0 epoch.
The top row sweeps the co-train mixing weight $\lambda$ over 0, 0.5, 1 with the broad ESMC-Atlas rehearsal corpus (A).
The middle row sweeps the same $\lambda$ with the narrow S9-specific MLM corpus (B).
The bottom row compares the two rehearsal corpora directly at $\lambda = 0.5$ (C), broad in purple and narrow in blue.
:::

We find co-training on narrow S9 MLM corpus along with realized S9 substitutions produces a capable model of S9 evolution.
We observe mean information gain for nonsynonymous substitutions of 1.53 ([@fig:s9-fitness-effects]A) and we find that the top 10% of model candidates represents 73% of realized nonsynonymous substitutions ([@fig:s9-fitness-effects]B).
We observe that the fitness effect of random mutations is by-and-large highly negative with a median scaled selective coefficient $\gamma$ of –7.96, but with a tail of nearly neutral mutations available ([@fig:s9-fitness-effects]C).
It's primarily these nearly neutral mutations that become fixed substitutions, where we observe median $\gamma$ of –0.07.
This fits our understanding of S9 as a conserved protein under strong purifying selection, where evolution occurs along high fitness ridge and there is no systematic increase or decline of fitness over the phylogeny.
If we plot the ratio of fixed substitutions to available mutations we see a close correspondence to the Kimura expectation $\phi$ with an exponential decay in fixation probability of deleterious mutations and a linear improvement in fixation probability of advantageous mutations ([@fig:s9-fitness-effects]D). 

:::figure{#fig:s9-fitness-effects component=fitness-effects dataset=s9}
**Ribosomal protein S9 substitution forecast and fitness effects.**
(A) Per-substitution information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal; where hit@10 performance is indicated by the vertical dashed line.
(C) Distribution of fitness effects measured as scaled selective coefficient $\gamma$ for available mutations (filled) versus realized substitutions (blue).
(D) Fixation propensity (fixed substitutions / available mutations) versus the Kimura fixation expectation $\phi(\gamma)$; dotted lines indicate the drift barrier $|\gamma|=1$ of near neutrality.
:::

### Context-dependent adaptive evolution in Rubisco

We repeat the analysis on the Rubisco large subunit rbcL, co-training on taxon sequences and reconstructed substitutions across a Viridiplantae phylogeny of 53,934 green plant taxa comprising 155,173 training substitutions.
We again test the trained model against held-out clades across the Rubisco phylogeny.
The co-trained model recovers 2.40 nats of nonsynonymous information gain ([@fig:rubisco-fitness-effects]A) and nominates the realized substitution within its top 10% of candidates for 83% of nonsynonymous substitutions ([@fig:rubisco-fitness-effects]B).
Again for Rubisco we observe most available mutations to be deleterious with a median $\gamma$ of –5.43 ([@fig:rubisco-fitness-effects]C).
However, we observe abundant adaptive evolution with fixed substitutions showing median $\gamma$ of 4.55 and 34% of substitutions with $\gamma > 10$.

Because synonymous mutations are defined to have $\gamma = 0$ and $\phi = 1$, the model predicts that a nonsynonymous mutation with scaled selective coefficient $\gamma$ substitutes at $\phi(\gamma)$ times the rate of a synonymous mutation.
That is, for mutations at a given $\gamma$, the model predicts a dN/dS of $\phi(\gamma)$.
We test this by binning nonsynonymous candidates based on $\gamma$ and compare the substitutions observed in each bin to the number expected based on mutation rates and neutrality ([@fig:rubisco-fitness-effects]D).
We find that the dN/dS of each bin follows $\phi(\gamma)$ without rescaling, from 0.003 at $\gamma \approx -9$ to 1.19 at $0 \le \gamma < 1$ to 34 at $\gamma > 25$.

:::figure{#fig:rubisco-fitness-effects component=fitness-effects dataset=rubisco xmin=-10 xmax=20}
**Rubisco large subunit rbcL substitution forecast, fitness effects and dN/dS comparison.**
(A) Per-fixation information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal; where hit@10 performance is indicated by the vertical dashed line.
(C) Distribution of fitness effects measured as scaled selective coefficient $\gamma$ for available mutations (filled) versus realized substitutions (blue).
(D) dN/dS of nonsynonymous substitutions per unit-$\gamma$ class.
Blue points are all branches, with 95% family-bootstrap CIs; yellow rings are held-out branches.
The dashed curve is the Kimura fixation probability $\phi(\gamma)$, unscaled.
The dotted line at 1 is the synonymous rate: classes with $\gamma > 0$ substitute faster than synonymous changes, and classes with $\gamma < 0$ more slowly.
(E) The empirical dN/dS of 886 disjoint tree tiles against the model's expectation from their nodes' fitness-effect distributions.
Each tile closes at 200 or more synonymous changes; dot area is proportional to its synonymous changes, dots are colored by major clade as in (F), and the dashed line is 1:1.
(F) Distribution of scaled selective coefficient $\gamma$ for realized nonsynonymous substitutions within each major clade (the substitutions of C, smoothed with a Gaussian kernel of bandwidth 0.75), with the median marked (black tick).
Right: each clade's empirical dN/dS and median $\gamma$.
A _Model_ toggle switches all six panels between the context-dependent full model (default) and the context-free additive baseline $F_\mathrm{add}(x) = \sum_i \beta_i(x_i)$, which keeps per-site residue preferences and the identical mutation supply and fixation law but without sequence background shaping a site's score.
:::

Gene-wide dN/dS then follows by averaging $\phi$ over the distribution of fitness effects.
With $\mathcal{N}(x)$ as the set of nonsynonymous single-nucleotide mutations available from parent $x$,
$$\omega(x) = \frac{\sum_{m \in \mathcal{N}(x)} \mu(m)\,\phi(\gamma(m))}{\sum_{m \in \mathcal{N}(x)} \mu(m)}.$$
This explains how fixed substitutions can have a positive median $\gamma$ while dN/dS remains low.
Only 2.0% of nonsynonymous mutations have $\gamma > 0$, but because $\phi$ is large for these mutations, this 2.0% accounts for 67% of realized nonsynonymous substitutions.
The model predicts a gene-wide dN/dS of 0.129, against an empirical 0.130.

This agreement extends across the tree.
We cut the phylogeny into 886 disjoint tiles of adjacent branches, each with at least 200 synonymous substitutions, and compare each tile's empirical dN/dS to the model's expectation from $\omega(x)$ at its parent nodes ([@fig:rubisco-fitness-effects]E).
We find that empirical and model dN/dS are closely correlated across tiles (Spearman $\rho = 0.81$, 95% CI $[0.76, 0.84]$ from bootstrapping plant families).
Pooled within major clades, empirical dN/dS is 0.050 in chlorophytes (model 0.061) and 0.197 in angiosperms (model 0.188).

Adaptive substitution also varies across the tree ([@fig:rubisco-fitness-effects]F).
Algal clades show less adaptive evolution, with median $\gamma$ of –1.94 and 22% of substitutions adaptive ($\gamma > 1$) in chlorophytes and –0.34 and 43% in streptophyte algae.
Every land-plant clade has a positive median $\gamma$ (1.95 to 5.60) and a majority of adaptive substitutions (54% to 71%), while dN/dS remains well below 1 throughout (0.067 to 0.201).
Within each land-plant clade, the number of realized substitutions in $\gamma > 1$ classes is close to the model's expectation (observed/expected 0.81 to 1.08), but it is lower in chlorophytes (0.56) and streptophyte algae (0.60).
This adaptive signal depends on genetic background: under the context-free model, median $\gamma$ falls to between –2.64 and 0.23 and the adaptive share to between 18% and 38%.

Accounting for genetic background increases nonsynonymous information gain by 0.68 nats compared to a context-free model with fixed per-site preferences.
The context-free model also fails to capture variation in dN/dS across the tree (Spearman $\rho = -0.04$).
Given these context results, we next examine how the distribution of fitness effects varies by genetic background ([@fig:rubisco-context-dependence]).
We find that fitness landscapes shift over the course of green plant evolution, with major clades occupying distinct regions of landscape space ([@fig:rubisco-context-dependence]A).
The first two principal components capture 39% of the variance in fitness effects across phylogeny nodes and clade membership accounts for 75% of the variation along these two components.

:::figure{#fig:rubisco-context-dependence component=context-dependence dataset=rubisco}
**Context dependence of the Rubisco fitness landscape.**
(A) Fitness landscapes across the tree: the first two principal components of each node's within-site-centered selective-effect profile $\tilde\gamma_{i,v} = \kappa\,(\ell_{i,v} - \overline{\ell_{i}})$ over 475 confident sites $\times$ 20 amino acids, for a clade- and pathway-balanced sample of nodes.
PC1 runs vertically and both axes share one scale, so each axis's spread reflects its component's variance.
Branches join each node to its nearest drawn ancestor in the phylogeny.
Points and branches are colored by clade or by photosynthetic pathway; in the pathway view, the C3→C4 transitions show as changes in branch color.
(B) Convergence of C3→C4 landscapes.
For each of 36 independent origins in 10 families, the cosine between its landscape shift (from the last non-C4 ancestor to its internal C4 nodes, over all sites) and the mean shift of origins in the other families; grey bands show matched pure-C3 placebo branches (light, 5–95%; dark, 25–75%).
The top row gives the mean over origins against the placebo sets.
(C) Sites with the largest mean landscape shift across C4 origins: the RMS over amino acids of $\Delta\tilde\gamma$ averaged across origins, weighting each family equally, with ticks at the 95th percentile of matched placebo branches.
The known C4 substitutions A281S and A328S are in red.
(D) An example single substitution, A228S: the shift $\Delta\gamma = \gamma_\mathrm{child} - \gamma_\mathrm{parent}$ at its 12 most-reshaped unchanged sites, ordered by their distance to the substitution in 8RUC as in (E).
Outlined cells are reachable by a single nucleotide change; small black dots mark the reference residue, filled dots later occurrences in the subtree and hollow dots occurrences in the sister lineage.
A selector steps through six prespecified cases.
(E) Mean shift at unchanged sites (RMS $\Delta\gamma$) against the minimum heavy-atom distance to the substitution in spinach Rubisco (PDB 8RUC), in 2 Å bins over 13,269 confident single-substitution branches, against a permuted-substitution null.
Sites within 5 Å carry 46% of a substitution's shift (permuted: 4%).
:::

A clear pattern in these shifts is convergence after transitions from C3 to C4 photosynthesis.
Across 36 independent C4 origins in 10 families, the landscape shift at each origin points in the same direction as the mean shift across families with mean cosine similarity of 0.57 (95% CI [0.35, 0.70]) compared with 0.09 for matched C3 placebo branches ([@fig:rubisco-context-dependence]B).
We observe positive cosine alignment for 34 of 36 origins.
Convergence holds at sites that kept their ancestral residue (mean cosine similarity 0.54), so it does not simply reflect shared substitutions.
The mean shift across C4 origins is largest at the known C4 substitutions A281S and A328S, which arose in 29 and 21 of the 36 origins ([@fig:rubisco-context-dependence]C).
Across C4 origins, fitness effects at site 281 shift by about 4 units of $\gamma$ per amino acid in a consistent direction, compared with 0.5 for the 95th percentile of placebo branches.

Finally, we examine how individual substitutions reshape fitness effects at other sites, using A228S as an example ([@fig:rubisco-context-dependence]D).
Across 13,269 confidently reconstructed single-substitution branches, sites within 5 Å of the substitution in the spinach Rubisco structure carry 46% of the shift in fitness effects, compared with 4% when substitutions are permuted across branches ([@fig:rubisco-context-dependence]E).
Much of this comes from immediate sequence neighbors, but non-local structural contacts still carry 11% of the shift, compared with 2% under permutation.

### Performance comparison to other methods

We compare model performance of the primary co-trained model with comparison model ([@tbl:model-comparison]).
This comparison transformer model directly predicts logits of next amino acid substitutions based on parent sequence rather than operating through fitness comparisons.
Because the comparison model operates purely with amino acids we converge our predictions to AA-space and predict the probability of observing each of the $19L$ amino acid mutations on top of a parent amino acid sequence $a$. 
We score AA-space information gain for realized amino acid substitutions and we score fraction of the the time that the realized amino acid substitution is in the top 10% of model candidates, ie hit@10.
We observe improved performance of our model over comparison model for S9 (+0.51 nats of info gain), for Rubisco (+0.21 nats of info gain) and for PROTEIN3 (XXX nats of info gain).
Here, we used a large phylogeny of ~2.2 million taxa and 154,268 substitutions to train both our model and the comparison model.

:::table{#tbl:model-comparison}
**Next-substitution prediction in amino-acid space.**
Each realized substitution is scored against all $19L$ single amino-acid changes available from its parent amino acid sequence $a$.
Information gain is measured relative to the uniform null and hit@10 is the fraction of substitutions ranked within the top 10% of candidates.
Parentheses give 95% confidence intervals.

| Protein  | Model            | AA-space info gain | AA-space hit@10 |
|:---------|:---------------------|:----------------:|:-------------:|
| S9       | Uniform null         | 0.00             | 10%           |
|          | Comparison model     | 2.21 (2.04–2.38) | 87% (83%–90%) |
|          | Our co-trained model | 2.72 (2.55–2.88) | 94% (91%–96%) |
| Rubisco  | Uniform null         | 0.00             | 10%           |
|          | Comparison model     | 3.38 (3.17–3.56) | 91% (89%–93%) |
|          | Our co-trained model | 3.59 (3.41–3.76) | 92% (91%–94%) |
| PROTEIN3 | Uniform null         | XXX              | XXX           |
|          | Comparison model     | XXX              | XXX           |
|          | Our co-trained model | XXX              | XXX           |
:::

Beyond differences in model size and the ability to fine-tune a base pLM, there are other key differences between our model and the comparison transformer model.
One such primary difference in model formulation is our working in DNA-space and translating to amino acids to assign fitness.
This constrains single-step mutations by the genetic code and allows estimation of nucleotide mutation rate differences. 
We find that an ablated model trained in amino acid space degrades performance with drops in AA-space info gain of −0.21 nats for S9, −0.07 nats for Rubisco and XXX nats for PROTEIN3.
Another difference in model formulation is co-training with $L_\mathrm{MLM}$ objective rather than solely training under the $L_\mathrm{subst}$ objective.
We find that moving to pure substitution objective in our primary model results in drops in AA-space info gain of –0.15 nats for S9, –0.07 nats for Rubisco and XXX nats for PROTEIN3.
Additionally, our direct representation of fitness allows for biological investigation of fitness landscapes (as seen with S9 and Rubisco above) whereas the comparator model predicts next substitutions without allowing interrogation of fitness effects.

# Discussion

Discussion points:
1. Positioning as a neural, context-dependent mutation–selection model (Halpern–Bruno, MutSel and their epistatic extensions)
   - This assumes weak mutation and successive fixations
   - Classic MutSel fits site-specific fitness independently per alignment, and epistatic extensions are limited to small sets of interacting sites; here a single network learns fitness for every possible mutation in every genetic background 
   - Fitness becomes amortized: a function from sequence to landscape that generalizes to backgrounds never seen in training (held-out clades), rather than parameters tied to one alignment
   - Reference DASM and antiGen as related efforts
2. Substitution objective gives a complementary signal to train pLMs in addition to the standard MLM objective
   - This objective doesn't require the same equilibrium assumptions as the MLM objective
   - It also doesn't require thinning of genetically proximal sequences
   - This marshals additional signal for training pLMs broadly
   - (Limitation) this requires accurate phylogenetic reconstruction, and long branches with multiple hits will necessarily be an imperfect proxy
   - (Future) we imagine that foundation models could be improved with broad evolutionary training
3. Training or co-training with substitutions calibrates fitness estimates from pLMs allowing evolutionary forecasting
   - This yields scaled fitness effects for potential mutations and realized substitutions
   - These fitness effects are in the natural population genetics units of $\gamma = 2 N_e s$
   - dN/dS is the ubiquitous coarse metric; we demonstrate that Rubisco shows substantial positive selection (median fixed γ > 0) while dN/dS is about 0.13
   - This gives advantages of McDonald-Kreitman while not requiring polymorphism data
   - This is effectively a much more powerful dN/dS to detect positive and negative selection and how it varies based on sequence context
   - (Limitation) need to really test with rigorous forward-in-time prediction, not only held-out clades 
   - (Future) point at applications including pathogen surveillance (influenza, SARS-CoV-2), resistance evolution, antibody maturation
4. This provides a new evolutionary microscope to measure fitness landscapes and see how they vary
   - Bookend the introduction of "predictability and contingency" where we see remarkable convergence in consistent changes in fitness effects in Rubisco with independent C3 to C4 transitions
   - The context-free model loses most of the apparent adaptive signal. That suggests much "adaptation" is a sequence tracking its own shifting landscape
   - (Future) we imagine future models to condition fitness on environment more directly, separating environmental effects from genetic-background effects, e.g. conditioning on C4 pathway, temperature or host. 
5. Brief conclusion: models trained on the evolutionary record at scale, and conditioned on environment, become instruments both for forecasting evolution and for understanding it

Here, we present an approach to training protein language models on substitutions occurring over evolutionary time.
This approach yields a neural, context-dependent mutation–selection model that explicitly incorporates Kimura fixation probabilities.
This work builds on mutation–selection models of codon substitution [@halpern1998evolutionary; @yang2008mutation; @rodrigue2010mutation; @tamuri2012estimating], which combine mutation rates with Kimura fixation probabilities but fit site-specific fitness independently for each alignment, and on extensions that couple sites through protein structure or pairwise potentials [@robinson2003protein; @kleinman2010statistical].
In our approach, a single network learns the fitness effect of every possible mutation in every genetic background.
This network is a function that maps sequence to landscape and generalizes to backgrounds never seen in training such as held-out clades, rather than parameters tied to one alignment.
Other recent transformer models of substitution, DASM [@matsen2026separating] and antiGen [@specht2026forecasting], similarly learn from reconstructed evolutionary histories.

Our substitution objective $L_\mathrm{subst}$ gives a complementary signal to train protein language models in addition to the standard masked language modeling objective $L_\mathrm{MLM}$.
As described above, interpreting MLM predictions as fitness assumes that observed sequences are samples from the equilibrium distribution on a fixed fitness landscape.
By conditioning on each parent sequence, the substitution objective doesn't require stationarity and permits training on sequences actively climbing in fitness ([@fig:climb]).
Unlike masked language modeling, substitution training also does not require thinning, as closely related sequences add short, well-resolved branches rather than redundant samples ([@fig:thinning; @fig:interaction]).
However, substitution training requires accurate phylogenetic reconstruction, and long branches with multiple hits will necessarily be an imperfect proxy.
More broadly, we imagine that protein and genome foundation models could benefit from adding substitution training alongside their standard language modeling objectives.

# Methods

## Empirical data

TODO

### Ribosomal protein S9 phylogenies

We downloaded all NCBI RefSeq [@oleary2016refseq] genome assemblies from five bacterial phyla (Actinomycetota, Bacillota, Bacteroidota, Cyanobacteriota and Pseudomonadota) using the
NCBI Datasets command-line tool [@oleary2024datasets]. The 120 bacterial marker genes of GTDB (bac120) were identified using GTDB-Tk [@chaumeil2022gtdbtk]
version 2.6.1, subcommand `identify`, reference data r226 [@parks2025gtdb], which runs Prodigal version 2.6.3 [@hyatt2010prodigal] internally. In total 450,770 assemblies had at least one bac120 marker. We retained the
nucleotide coding sequences of ribosomal protein S9 (Pfam PF00380.20 [@mistry2021pfam]), keeping one copy per genome. When several copies were found, the one closest in length to
the median single-copy length was kept. This yielded 2,475 sequences for Cyanobacteriota, 22,574 for Bacteroidota, 53,232 for Actinomycetota, 122,009 for Bacillota, and 248,781
for Pseudomonadota. Sequences were translated (genetic code 11), and aligned to the PF00380.20 profile HMM using hmmalign from HMMER version 3.4 [@eddy2011hmmer]. 

A tree was then inferred using VeryFastTree version 4.0.5 [@pineiro2024veryfasttree] with parameter `-lg`, run single-threaded since multi-threaded runs are non-deterministic.
Full-length proteins were aligned using FAMSA version 2.5.2 [@deorowicz2016famsa] and back-translated into a codon alignment. Columns occupied by fewer than 2% of sequences were removed.
Ancestral sequences were inferred using TreeTime version 0.11.4 [@sagulenko2018treetime], and each tree was exported using Augur version 32.1.0 [@huddleston2021augur] in the Auspice JSON format of Nextstrain [@hadfield2018nextstrain] 
with its root sequence and per-branch nucleotide mutations. 
Note that branch lengths are those of the protein tree, not nucleotide substitutions per site.

### Rubisco large subunit phylogeny

The rbcL dataset follows the S9 procedure above, with the following differences. 
Sequences were retrieved from NCBI Nucleotide [@sayers2025genbank] (query `rbcL[Gene Name] AND txid33090[Organism:exp]`, October 9th, 2026, 332,600 records) 
and the annotated rbcL CDS was extracted from each record (326,483 candidates). We kept complete and near-complete sequences 
(≥ 90% coverage of spinach rbcL, NP_054944.1), masked 1,902 codons with reviewed frameshifting read errors, collapsed identical sequences within a species, and
manually excluded 222 misplaced, chimeric, misidentified, or contaminated sequences, which yielded 61,193 sequences. 

Codon alignment (FAMSA version 2.4.1) was performed as for S9, but with a 0.1% occupancy floor instead of 2%, to retain more insertions. 
The tree was inferred from the 492-codon alignment rather than from proteins, as rbcL is much less divergent than S9.
Furthermore, as rbcL alone misplaces parts of the Panicoideae, Chenopodiaceae and Cyperaceae backbones, the tree was constrained to 36 splits from published
phylogenies (listed with their sources at https://github.com/pegasus-research/rubisco/blob/c6d421e/phylogenetic/defaults/constraints.tsv). 

IQ-TREE version 3.1.4 [@wong2026iqtree3] was used with parameters `-m GTR+F+G4 -fast` from a VeryFastTree starting tree, then the tree was rooted between Chlorophyta and Streptophyta. 
In TreeTime version 0.12.1, terminal gaps were treated as missing data at ends annotated as partial, and as gaps elsewhere. Finally, each tip was
labelled C3, C4, C3–C4, or CAM from published rule tables [@sage2016; @osborne2014; @lundgren2017; @gilman2023], and pathways at internal nodes were reconstructed with the mugration model of TreeTime via Augur. All rbcL steps used Augur 34.1.4.

### Tree post-processing

For both proteins above, we capped each internal node at four leaf children (internal children are always kept), so that large polytomies (nodes with many children) do not
dominate the training data. The S9 trees were further processed in two steps. First, subtrees of at most 20 tips were pruned when their stem branch had a
divergence greater than 1.0 expected amino-acid substitutions per site, or carried point substitutions in more than 20% of gene positions. 
Second, since VeryFastTree leaves an arbitrary root, each tree was rerooted on the edge that best separates the basal lineages of its phylum from the crown lineages in the GTDB r226 species tree, with tips mapped to GTDB species
representatives by genome accession (at least 10 basal tips). In total, the final S9 trees contain 53,594 tips (1,112 to 21,818 per phylum), and the rbcL tree contains 53,934 tips.
