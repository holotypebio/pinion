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

# Abstract

TODO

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

Here, we develop a framework grounded in population genetics to learn from and predict evolutionary substitutions.
We connect context-dependent protein-model scores to scaled selective effects and combine these effects with mutation rates and fixation probabilities to define a next-substitution likelihood.
This likelihood provides both a forecasting criterion and a training objective that can be combined with masked language modeling, without requiring experimental fitness labels.
Using synthetic lattice proteins, we evaluate recovery of known fitness effects and generalization across evolutionary histories and landscapes.
Applications to ribosomal protein S9 and rubisco demonstrate improved prediction of held-out substitutions and allow us to examine how genetic background shapes selective effects and evolutionary rates.

# Results and discussion

## Lattice protein synthetic data

### Objective and generalization

Our overall goal is to predict substitutions along evolutionary trajectories.
We evaluate models by predicting the next substitution, where each model places a probability distribution $P(m)$ over the single-nucleotide neighbors of the parent sequence.
We score the substitution that actually occurred using information gain over a uniform baseline and its rank quantile among the candidates.
Because lattice protein fitness is exactly computable, we also measure the Spearman correlation between the model's fitness ranking and the true fitness ranking of nonsynonymous mutations.
We evaluate each metric on the training sequences themselves (train), unseen clades from the training trees (held-out clade), independent trajectories on training landscapes (held-out trajectory) and entirely new ligands (held-out ligand), a progression of increasing distribution shift ([@fig:evaluation]).

:::figure{#fig:evaluation component=eval-levels dataset=levels}
**Four evaluation levels of increasing distribution shift.**
Within a training landscape (defined by one ligand), *train* is the sequences the model saw, *held-out clade* is unseen branches of the same phylogenetic tree (shared recent ancestry) and *held-out trajectory* is an independent evolutionary walk on the same landscape with no shared ancestry.
*Held-out ligand* moves to an entirely new landscape (a new ligand), the most out-of-distribution test.
Simple and complex ligand families are evaluated separately within each level.
:::

### Lattice protein corpus generation

We use lattice proteins as a synthetic system in which sequence, structure and fitness are explicitly linked ([@fig:lattice]). 
Each protein consists of 18 amino acids encoded by a 54-nucleotide DNA sequence and folds as a self-avoiding walk on a two-dimensional square lattice.
Non-bonded residues at adjacent lattice positions interact through amino-acid-specific contact energies, scored using the Miyazawa–Jernigan contact potential [@miyazawa1985estimation], with additional contacts between the protein and a fixed ligand.
These energies determine the Boltzmann distribution over conformations, with the lowest-energy conformation defining the native fold.
We define fitness as the equilibrium fraction of the protein in its native fold multiplied by the negative binding energy of that fold to the ligand [@bloom2004stability].
High fitness thus requires both stable folding and favorable binding.
We generate distinct fitness landscapes for 1,000 ligands, divided equally between simple four-residue ligands and more complex bent shapes.
Within each landscape, substitutions can alter contacts and the preferred fold, making their fitness effects dependent on the surrounding sequence.

We evolve these proteins at the DNA level under strong-selection weak-mutation (SSWM) dynamics, where mutations arise rarely enough that each fixes or is lost before the next appears.
At each step, we evaluate the fitness effects of all single-nucleotide mutations and sample the next substitution in proportion to its mutation rate and Kimura fixation probability [@kimura1962probability], which depends on its fitness effect and the effective population size. 
Synonymous mutations are neutral and mutations introducing stop codons are lethal.
Beneficial mutations are more likely to fix, although neutral and deleterious substitutions can also accumulate through drift. 
We vary mutation spectra and effective population sizes among ligands and generate both independent evolutionary trajectories and branching phylogenies on each landscape.
Recording every substitution gives us sequence corpora with known evolutionary histories and fitness effects, allowing us to evaluate prediction across shared ancestry, independent trajectories and distinct landscapes.

:::figure{#fig:lattice component=lattice-schematic dataset=complex6_scurve panels=3 ligand=true}
**Lattice proteins as a synthetic system with a known fitness landscape.**
Each sequence folds as a self-avoiding walk on a two-dimensional square lattice.
Residues are colored by class (hydrophobic, polar, charged) and interact through contacts between lattice-adjacent, non-bonded positions.
Panels show representative conformations drawn from the Boltzmann ensemble at temperature $T$, with the target ligand (purple) held fixed.
Fitness combines fold stability and ligand binding as $f = \mathrm{EQ} \times (-\mathrm{BE})$, where $\mathrm{EQ}$ is the equilibrium fraction of the ensemble in the native (lowest-energy) fold and $-\mathrm{BE}$ is the negative binding energy of that native fold to the ligand (higher is better).
Every sequence thus has an exactly computable selective value against which model predictions can be scored.
Here, fitness $f$ = 43.4 for this particular protein sequence against this particular ligand.
:::

### Population genetics and masked language modeling

Traditional approaches in protein language models apply _masked language modeling_ (MLM) to predict masked amino acid residues given surrounding sequence context [@meier2021language].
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
A perfectly calibrated model would read out $\gamma$ directly, however, MLM doesn't guarantee calibration [@guo2017calibration] and in practice $\ell$ it sits on the classifier's own logit scale and needs to be rescaled.

:::figure{#fig:plm_site_conditional_frequencies src=figures/plm_site_conditional_frequencies.svg}
A masked model reconstructs a masked residue from its background, estimating the site-conditional frequency $p(\text{residue} \mid \text{background})$; its log-odds against the reference residue is $\ell$.
:::

The language model supplies the scaled selection coefficient and the Kimura fixation law turns it into a probability distribution over which mutation fixes next ([@fig:kappa_calibration_kimura_readout]).
We introduce a single positive scalar $\kappa$ to calibrate the overall scale of these estimates $\gamma(m) = \kappa\,\ell(m)$.
Each candidate is then weighted by its fixation probability and these weights are normalized over the potential mutations,
$$\phi(\gamma) = \frac{\gamma}{1 - e^{-\gamma}} \qquad P(m) = \frac{\phi(\gamma(m))}{\sum_{m'} \phi(\gamma(m'))}.$$
Beneficial mutations receive weights greater than 1, deleterious mutations receive weights less than 1, and synonymous changes have $\gamma = 0$ and $\phi = 1$.
Within this approximation, $N_e$ and $s$ enter only through their product $2N_e s$, so $\kappa$ calibrates the model's estimate of this combined quantity.

:::figure{#fig:kappa_calibration_kimura_readout src=figures/kappa_calibration_kimura_readout.svg}
The readout maps the log-odds $\ell$ (arbitrary scale) to $\gamma = \kappa\,\ell$, applies the Kimura tilt $\phi(\gamma)$ and normalizes to a distribution over candidate substitutions.
:::

The stationary relationship described above motivates masked language modeling (MLM) as a first training objective.
We mask residue positions $M$ in a protein sequence $a$ and train the model to reconstruct them from a corrupted input $\tilde a$.
The masked cross-entropy loss is
$$L_\mathrm{MLM} = -\frac{1}{|M|}\sum_{i \in M} \log p_{\theta,i}(a_i \mid \tilde a),$$
averaged over sequences and choices of $M$.
When the training corpus represents the stationary distribution on a fixed landscape, the masked conditionals provide estimates of scaled selection.
This is the standard approach for protein language models to learn fitness of sequences and variants.

However, closely related sequences share inherited residue patterns and densely sampled lineages give these patterns greater weight in the training loss.
To reduce redundancy, protein language model training commonly clusters sequences by protein identity and samples representatives from the clusters [@meier2021language].
We find that this thinning also improves fitness prediction in the lattice system when training solely with the MLM objective ([@fig:thinning]).
Performance improves from the raw corpus and reaches a broad plateau between roughly 94% and 56% identity.
Without thinning, phylogenetic happenstance in covariance across sites can masquerade as epistatic relationships.

:::figure{#fig:thinning component=metrics dataset=thinning}
**Thinning the training corpus improves fitness prediction from masked language modeling.**
Performance of models trained solely by masked language modeling ($\lambda = 0$) as a function of the protein-identity threshold used to thin the training corpus.
The x-axis ranges from raw sequences without clustering to representatives clustered at 50% identity.
Panels show information gain over a uniform baseline (nats; higher is better), the rank quantile of the observed substitution (lower is better) and the Spearman correlation between model log-odds and true selective effects of nonsynonymous mutations (higher is better).
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between the four evaluation groups and between results combining simple and complex ligands or showing each family separately.
:::

### Next substitution modeling

Thinning reduces redundancy, but does not ensure that the remaining sequences represent equilibrium.
Lineages sampled during adaptation or following a change in environment need not have reached their stationary distribution.
We instead train the model to predict the observed transitions between sequences.
In the lattice trajectories and trees, each training transition consists of a parent DNA sequence $x$ and the single-nucleotide substitution $m$ producing its child.
The entire parent protein remains visible, and a single unmasked forward pass supplies the reference-to-variant log-odds for candidate amino acid changes.
These wildtype-marginal scores are distinct from the masked conditionals used above.
We gather the scores for the single-nucleotide neighbors of $x$, apply the same fixation weights and normalize jointly over candidate positions and replacements.
The substitution cross-entropy loss is
$$L_\mathrm{subst} = -\log P_{\theta,\kappa}(m \mid x),$$
averaged over observed transitions.
Synonymous events remain in the loss, with their selective effects fixed at zero.
Gradients pass through the fixation weights and their normalization into the protein model and the global calibration parameter $\kappa$.

This objective fits the conditional probability of a substitution given its parent, so it does not require parent sequences to be sampled at equilibrium.
Each unique transition contributes once, regardless of how many descendants inherit the resulting mutation.
The supervision comes from observed sequence changes, without requiring fitness measurements as training labels.

We next test whether combining residue reconstruction and substitution prediction improves performance.
Both objectives train the same protein model, with their relative weights controlled by $\lambda$,
$$L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}.$$
Here, $\lambda = 0$ gives pure masked language modeling and $\lambda = 1$ gives pure substitution training.

Using the full training corpus, we find that intermediate weights give higher information gain and lower rank quantiles than either objective alone across the held-out evaluation groups ([@fig:lambda]).
Information gain generally peaks around $\lambda \approx 0.3$–$0.4$.
Fitness Spearman shows a different pattern, reaching its highest values under pure substitution training.
These results suggest that residue reconstruction adds useful constraints for substitution prediction, even though it does not maximize correlation with true selective effects.

:::figure{#fig:lambda component=metrics dataset=lambda}
**Co-training improves next-substitution prediction.**
Performance as a function of the substitution weight $\lambda$ in the combined objective $L = (1-\lambda)\,L_\mathrm{MLM} + \lambda\,L_\mathrm{subst}$.
$\lambda = 0$ is pure masked language modeling and $\lambda = 1$ is pure substitution training.
The training corpus is un-thinned throughout.
Panels show information gain over a uniform baseline, the rank quantile of the observed substitution and nonsynonymous fitness Spearman, as in [@fig:thinning].
Intermediate weights give the best next-substitution performance, while fitness Spearman is highest under pure substitution training.
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between evaluation groups and combined or separate ligand families.
:::

We then repeat the thinning experiment under co-training at $\lambda \approx 0.3$ ([@fig:interaction]).
Here we thin the sequences used for MLM while retaining the full set of substitution training examples.
Performance is much less sensitive to thinning than under pure MLM, and co-training on the raw corpus outperforms the best-thinned MLM on the held-out evaluations.
For held-out clades, nonsynonymous fitness Spearman is approximately 0.44 for simple ligands and 0.41 for complex ligands under co-training on the full corpus, compared with 0.26 and 0.14 for the best-thinned MLM.

:::figure{#fig:interaction component=metrics dataset=interaction}
**Co-training reduces the dependence on corpus thinning.**
Performance across the protein-identity thresholds in [@fig:thinning], comparing pure masked language modeling ($\lambda = 0$) with co-training at $\lambda^\star \approx 0.3$.
Only the MLM sequence corpus is thinned; the substitution training examples are retained in full.
Under co-training, performance is less sensitive to the thinning threshold and is already high on the raw corpus.
Panels show information gain over a uniform baseline, the rank quantile of the observed substitution and nonsynonymous fitness Spearman.
Points show means over training seeds, with error bars giving $\pm 1$ s.d.
Controls switch between the four evaluation groups.
:::

## Empirical analyses

### Purifying selection and nearly neutral substitutions in ribosomal protein S9

We apply this model formulation to empirical protein evolution by adapting the ESMC 600M protein language base model [@candido2026language].
We use a co-train objective where $L_\mathrm{MLM}$ is the standard masked language modeling objective applied to the diverse corpus of the ESMC Atlas protein sequence dataset.
Masked language training with just this diverse corpus results in little update to ESMC weights.
Here, the $L_\mathrm{subst}$ portion of the co-train objective follows realized substitutions of particular proteins as derived from ancestral state reconstruction on large phylogenies.

We find co-training on diverse MLM corpus along with realized S9 substitutions produces a model capable of predicting substitutions in held-out S9 clades ([@fig:s9-fitness-effects]).
We observe information gain for nonsynonymous mutations increase from ~0.5 from ESMC base to 1.53 with cotraining ([@fig:s9-fitness-effects]A).
We find that the top 10% of model candidates represents 73% of realized nonsynonymous substitutions ([@fig:s9-fitness-effects]B).

:::figure{#fig:s9-sweep component=card-curve dataset=s9-sweep}
**S9 recipe sweep over the co-train weight and MLM rehearsal corpus.**
Each row varies one lever of the co-training recipe; within each row the four columns track, versus training step (20,000 steps = 2.00 epochs, with the dashed vertical guide at 10,000 steps = 1.00 epoch), training and held-out nonsynonymous information gain (nats, higher is better) and training and held-out median distribution of fitness effects $\gamma$ (the horizontal gridline marks $\gamma = 0$).
The top row sweeps the co-train mixing weight $\lambda$ over 0, 0.5, 1 with the broad ESMC-Atlas rehearsal corpus (A–D); the middle row sweeps the same $\lambda$ with the narrow S9-specific rehearsal corpus over all tree nodes — reconstructed ancestors and observed tips (E–H); the bottom row compares the two rehearsal corpora directly at $\lambda = 0.5$ (I–L), broad in purple and narrow in blue.
At $\lambda = 0$ the substitution readout receives no gradient, so $\kappa$ stays at its initialization and the arm reports raw ESMC scored at $\kappa = 1$ (the darkest, nearly flat line in A–H). At $\lambda = 1$ the MLM forward is weighted to zero, so the broad and narrow arms become statistically identical (compare the $\lambda = 1$ lines in B and F).
With the narrow corpus at $\lambda = 0.5$ the held-out information gain peaks at one epoch — the highest of any arm (F, J) — exactly where the training median $\gamma$ is balanced near zero (G, K); training further overfits the rehearsal corpus, eroding held-out information gain while the training $\gamma$ inflates past $+2$ by two epochs. The broad corpus at $\lambda = 0.5$ rises more slowly and never reaches this peak (J), its training $\gamma$ crossing zero only near two epochs (K).
Across every arm the held-out median $\gamma$ stays negative (D, H, L) even where the training median centers, so a balanced DFE is an in-sample property. The flagship model ([@fig:s9-fitness-effects]) is the narrow $\lambda = 0.5$ arm at one epoch — the filled dot (E–L): its held-out information-gain optimum (F, J) with a near-balanced training DFE (G, K).
:::

:::figure{#fig:s9-fitness-effects component=fitness-effects dataset=s9}
**Ribosomal protein S9 substitution forecast.**
(A) Per-fixation information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Candidate-capture curve: fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal.
(C) Distribution of fitness effects over the scaled selective coefficient $\gamma = \kappa\ell$ for the available candidate pool (filled) versus realized fixations (blue).
(D) Fixation propensity (fixed/available) versus the Kimura fixation probability $\phi(\gamma)$; dotted lines mark the drift barrier $|\gamma|=1$.
:::

### Context-dependent adaptive evolution in Rubisco

We repeat the analysis on the Rubisco large subunit (rbcL), co-training on realized substitutions across a Viridiplantae-wide rbcL phylogeny ([@fig:rubisco-fitness-effects]). The co-trained model recovers 2.40 nats of held-out nonsynonymous information gain and nominates the realized substitution within its top 10% of candidates for 83% of held-out nonsynonymous fixations ([@fig:rubisco-fitness-effects]A, B).

We then ask how much of this prediction comes from the sequence *background* rather than from fixed per-site preferences and the raw mutation supply. We fit a context-free site-specific additive baseline $F_\mathrm{add}(x) = \sum_i \beta_i(x_i)$, with $\gamma_\mathrm{add}(i\!:\!r\!\to\!v) = \beta_i(v) - \beta_i(r)$, over the identical candidate pools, contextual mutation supply $\mu$ and Kimura fixation law as the frozen model, and compare the two through the figure's **Model** toggle. Fixed per-site preferences alone already carry most of the signal (1.72 nats; top-10% capture 79%), but removing context costs a paired $\Delta I = I_\mathrm{full} - I_\mathrm{add} = 0.68$ nats (95% CI $[0.40, 0.82]$ by clade bootstrap; $e^{\Delta I} \approx 2.0\times$): conditioning on the sequence background roughly doubles the per-event odds assigned to the realized nonsynonymous substitution. This gain is positive across photosynthetic pathways (C3, C4, CAM) and across the green-plant tree (mosses, ferns, lycophytes, gymnosperms and angiosperms). Context is most visible in the distribution of fitness effects: the median scaled coefficient $\gamma$ of realized fixations is $+4.6$ under the full model but collapses to $\approx 0$ under the additive baseline ([@fig:rubisco-fitness-effects]C), because without context the baseline cannot distinguish which of the available mutations were the ones actually favored.

Synonymous changes set the sign of $\gamma$. The readout weights each candidate by its mutation supply as well as its fixation weight, $P(m) \propto \mu(m)\,\phi(\gamma(m))$, and synonymous candidates stay in the pool at $\gamma = 0$, $\phi = 1$. A nonsynonymous change with $\gamma > 0$ is therefore predicted to substitute faster than a synonymous change of equal mutation supply, and one with $\gamma < 0$ more slowly. It follows that the distribution of fitness effects at a node $x$ fixes the model's dN/dS there exactly,
$$\omega(x) = \frac{\sum_{m \in \mathrm{NS}(x)} \mu(m)\,\phi(\gamma(m))}{\sum_{m \in \mathrm{NS}(x)} \mu(m)},$$
the mutation-weighted mean of $\phi$ over the nonsynonymous candidates. We check this against the synonymous clock. On a branch carrying $n_\mathrm{S}$ synonymous changes, a class $C$ of nonsynonymous candidates would contribute $n_\mathrm{S}\,\mu(C)/\mu(\mathrm{S})$ fixations if it were neutral. Grouping candidates by $\gamma$, the dN/dS of each class follows the Kimura curve without rescaling across four orders of magnitude: from 0.003 at $\gamma \approx -9$, through 1.19 at $0 \le \gamma < 1$, to 34 above $\gamma = 25$ ([@fig:rubisco-fitness-effects]D). Held-out branches follow the same curve, apart from an excess in the sparsely populated deleterious tail.

The same accounting resolves the apparent paradox of panel C. Only 2.0% of the mutation-weighted nonsynonymous supply has $\gamma > 0$, yet that 2.0% carries 67% of the model's expected nonsynonymous fixations, so a positive median fixed $\gamma$ coexists with a gene-wide dN/dS of 0.130 (model: 0.129).

The agreement extends across the tree. We cut the phylogeny into 886 disjoint tiles, each holding at least 200 synonymous changes. Each tile's empirical dN/dS tracks the model's expectation from its nodes' fitness-effect distributions (Spearman $\rho = 0.81$, 95% CI $[0.76, 0.84]$ by family bootstrap). Pooled over the major clades, the empirical values span a fourfold range, from chlorophytes (0.050; model 0.061) to angiosperms (0.197; model 0.188) ([@fig:rubisco-fitness-effects]E).

Most of this agreement is between clades. Within angiosperms and liverworts $\rho = 0.57$, but within ferns, mosses and chlorophytes $\rho \le 0.22$, and tiles built from held-out branches alone give $\rho = 0.38$ $[0.16, 0.58]$. Short branches also run above the model's expectation and long branches below it (0.19 vs 0.16; 0.09 vs 0.11). This is the familiar time dependence of dN/dS, which a per-node rate cannot represent, but the clade ordering holds on short branches alone.

The context-free baseline carries no such lineage signal. Its tile $\rho$ is $-0.04$, its clade expectations are flat (0.08–0.12), and its per-class dN/dS departs from $\phi$. Context is what lets the fitness-effect distribution track where nonsynonymous change is fast and where it is slow.

:::figure{#fig:rubisco-fitness-effects component=fitness-effects dataset=rubisco xmin=-10 xmax=20}
**Rubisco large subunit (rbcL) substitution forecast.**
(A) Per-fixation information gain (nats) for all substitutions (brown) and for nonsynonymous substitutions scored against the nonsynonymous candidate pool (blue); zero is the uniform null.
(B) Candidate-capture curve: fraction of realized substitutions recovered against the fraction of candidates nominated, versus the random diagonal.
(C) Distribution of fitness effects over the scaled selective coefficient $\gamma = \kappa\ell$ for the available candidate pool (filled) versus realized fixations (blue).
(D) dN/dS of nonsynonymous fixations per unit-$\gamma$ class: observed fixations over their neutral expectation from each branch's synonymous changes. Blue points are all branches, with 95% family-bootstrap CIs; yellow rings are held-out branches. The dashed curve is the Kimura fixation probability $\phi(\gamma)$, unscaled. The dotted line at 1 is the synonymous rate: classes with $\gamma > 0$ substitute faster than synonymous changes, and classes with $\gamma < 0$ more slowly.
(E) Left: the empirical dN/dS of 886 disjoint tree tiles against the model's expectation from their nodes' fitness-effect distributions, $\omega = \sum \mu\,\phi(\gamma) / \sum \mu$ over nonsynonymous candidates. Each tile closes at 200 or more synonymous changes; dot area is proportional to its synonymous changes, and the dashed line is 1:1. Right: dN/dS pooled per clade, empirical (dot, with 95% family-bootstrap CI) and model (tick).
A **Model** toggle switches all five panels between the context-dependent full model (default) and the context-free additive baseline $F_\mathrm{add}(x) = \sum_i \beta_i(x_i)$, which keeps per-site residue preferences and the identical mutation supply and fixation law but cannot let the sequence background reshape a site's score. The gap between the two is the extra predictive information context buys ($\Delta I = 0.68$ nats).
:::

:::figure{#fig:rubisco-context-dependence component=context-dependence dataset=rubisco}
**Context dependence of the Rubisco fitness landscape.**
(A) Fitness landscapes across the tree: the first two principal components of each node's within-site-centered selective-effect profile $\tilde\gamma_{i,v} = \kappa\,(\ell_{i,v} - \overline{\ell_{i}})$ over 475 confident sites $\times$ 20 amino acids, for a clade- and pathway-balanced sample of nodes. PC1 runs vertically and both axes share one scale, so each axis's spread reflects its component's variance. Branches join each node to its nearest drawn ancestor in the phylogeny. Points and branches are colored by clade or by photosynthetic pathway; in the pathway view, the C3→C4 transitions show as changes in branch color.
(B) Convergence of C3→C4 landscapes. For each of 36 independent origins in 10 families, the cosine between its landscape shift (from the last non-C4 ancestor to its internal C4 nodes, over all sites) and the mean shift of origins in the other families; grey bands show matched pure-C3 placebo branches (light, 5–95%; dark, 25–75%). The top row gives the mean over origins ($+0.57$, 95% CI $[0.35, 0.70]$ by family bootstrap) against the placebo sets ($+0.09$); restricted to sites that kept their ancestral residue, the mean is $+0.54$. C4 landscapes from different families also end 2% closer together, whereas placebo branches drift 3% apart.
(C) The sites carrying the shared shift (the norm of the family-balanced mean shift), with ticks at the placebo 95th percentile; the known C4 substitutions A281S and A328S are in red.
(D) An example single substitution, A228S: the shift $\Delta\gamma = \gamma_\mathrm{child} - \gamma_\mathrm{parent}$ at its 12 most-reshaped unchanged sites, ordered by their distance to the substitution in 8RUC as in (E). Outlined cells are reachable by a single nucleotide change; small black dots mark the reference residue, filled dots later occurrences in the subtree and hollow dots occurrences in the sister lineage. A selector steps through six prespecified cases.
(E) Mean shift at unchanged sites (RMS $\Delta\gamma$) against the minimum heavy-atom distance to the substitution in spinach Rubisco (PDB 8RUC), in 2 Å bins over 13,269 confident single-substitution branches, against a permuted-substitution null. Sites within 5 Å carry 46% of a substitution's shift (permuted: 4%).
:::

### Predicting SARS-CoV-2 substitutions and comparison to other methods

_Show that co-train on SARS-CoV-2 spike gives strong performance and pop gen make sense._
_Show that we're competitive with antiGen for this task._

# Methods

TODO
