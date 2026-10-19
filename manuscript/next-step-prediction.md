---
title: Next substitution modeling recovers protein fitness and enables evolutionary forecasting
authors:
  - name: Rayan Chikhi
    affiliations: [holotype]
  - name: Sanjay Srivatsan
    affiliations: [holotype]
  - name: Trevor Bedford
    affiliations: [holotype]
  - name: Zehui Li
    affiliations: [holotype]
affiliations:
  - id: holotype
    name: Holotype, Seattle, WA, USA (names alphabetical for the moment)
date: 2026-10-18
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
(C) Distribution of fitness effects over the scaled selective coefficient $\gamma = \kappa \ell$ for the available candidate pool (filled) versus realized fixations (blue).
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

## Forecasting substitutions in rapidly evolving proteins

We next evaluate co-training on the antiGen benchmark of viral protein evolution [@specht2026forecasting].
Our ensemble outperforms every evaluated external baseline in next-substitution recall across all four proteins at each of the three benchmark cutoffs.
We then examine prediction of previously unseen substitutions and their subsequent occurrence in descendant lineages.

### Benchmark and evaluation

The benchmark comprises four viral surface proteins: RSV-A F, dengue virus type 2 E, influenza H3N2 HA, and SARS-CoV-2 spike.
Each dataset contains a dated, mutation-annotated phylogeny in Nextstrain format [@hadfield2018nextstrain], partitioned into an earlier training window and a later test window.
The temporal split tests prediction of evolution after the training window.

We evaluate two complementary aspects of evolutionary forecasting: predicting the next substitution from an observed sequence and anticipating substitutions that subsequently recur within a descendant lineage.
*Next-mutation recall* measures the fraction of observed substitutions ranked within the top fraction $q$ of candidates for their parent sequence, pooled across test examples.
We report recall curves across $q$, with hit@10, hit@20, and hit@50 corresponding to $q = 0.1$, $0.2$, and $0.5$.
*PSSM precision* evaluates longer-term prediction from a fixed lineage-root sequence.
It measures the fraction of top-decile predictions observed in at least a specified number of sampled descendant sequences by a given date.
We denote this precision by q10 and track it across successive sampling dates, using matched observation thresholds for all methods within each protein.
Together, these metrics distinguish accurate ranking of immediate evolutionary changes from prediction of substitutions that accumulate in descendant populations.

We also evaluate *de novo* substitutions, defined as position–residue pairs absent from the training data.
This subset tests whether models can predict previously unseen changes rather than rely on the recurrence of substitutions already observed.
We report de novo performance separately because strong prediction of recurrent substitutions need not imply generalization to unseen ones.

To improve predictive performance, we ensemble ESM-C models trained with different substitution weights $\lambda$, combining models that place different emphasis on masked language modeling and substitution prediction.
The ensemble averages their predicted substitution probabilities, reducing dependence on any single choice of $\lambda$.
We evaluate how performance changes with the number of ensemble members using a bank of low-rank adapters ([@fig:antigen-scaling]); the main benchmark uses a fixed ensemble of four fully fine-tuned models.
We compare this ensemble with antiGen's two-layer transformer, its gated hybrid, a four-layer transformer, ESM-2, BLOSUM62 [@henikoff1992amino], and a position-specific frequency prior (PSSM).
The benchmark summary reports trained-model performance across three seeds, while the separate recall and precision curves show the single-seed evaluations specified in [@fig:antigen-fig2].

### The co-trained ensemble outperforms all baselines in benchmark recall

The fixed $\lambda$-ensemble outperforms every external baseline at hit@10, hit@20, and hit@50 across all four proteins: 12 of 12 protein–cutoff comparisons.
At hit@10, gains over the strongest baseline range from 1.30 to 5.41 percentage points, using the same ensemble configuration for every protein.
The comparison includes ESM-2, the transformers, the gated hybrid, BLOSUM62, the PSSM prior, and published antiGen reference values.

The separate single-seed curves also show higher recall than the PSSM prior across all four proteins ([@fig:antigen-fig2]A).
Partial recall AUCs over $q \in [0.1, 0.9]$ are $0.752$–$0.792$ for the ensemble and $0.630$–$0.780$ for the prior.
These partial AUCs have a maximum of $0.8$ and a chance value of $0.4$, unlike the full-range AUCs in the reference paper.
In this separate evaluation, the ensemble exceeds antiGen's transformer at hit@10 on RSV-A and SARS-CoV-2 but falls below it on dengue and influenza.

The ensemble retains predictive power for de novo substitutions, achieving partial AUCs of $0.688$–$0.783$ against the prior's chance performance of $0.400$ ([@fig:antigen-fig2]B).
It performs similarly to antiGen's transformer on dengue and influenza and better on RSV-A, with the largest advantage on SARS-CoV-2: $0.688$ versus $0.527$.
The gated hybrid scores $0.326$ on this SARS-CoV-2 subset, below chance.
The clearest separation among the learned models therefore occurs on previously unseen SARS-CoV-2 substitutions.

:::figure{#fig:antigen-fig2 src=figures/antigen_fig2_style.svg}
**Next-substitution recall and lineage-level precision measure different forecasting tasks.**
Columns show the four proteins.
(A) Recall of observed substitutions as a function of the candidate fraction $q$; the diagonal indicates chance.
(B) Recall restricted to de novo position–residue pairs absent from the training data.
(C) Precision among the top-decile predictions across successive sampling-date cutoffs, shown as cutoff-date indices.
The observation threshold is 10 sampled sequences for RSV-A, dengue, and influenza, and 100 for SARS-CoV-2.
Our curves show the $\lambda$-ensemble.
The antiGen transformer uses the released influenza checkpoint and models retrained with the benchmark recipe for the other three proteins.
The gated hybrid combines a transformer with BLOSUM62 and is retrained for all four proteins because no checkpoint is supplied.
:::

### The ensemble improves lineage-level precision

The ensemble exceeds the PSSM prior in final lineage-level precision on all four proteins ([@fig:antigen-fig2]C), with the largest absolute gains on RSV-A ($0.1567$ versus $0.1286$) and influenza ($0.4229$ versus $0.3548$).
It also exceeds antiGen's transformer on RSV-A, dengue, and influenza, while achieving similar precision on SARS-CoV-2 ($0.4475$ versus $0.4491$).
These single-seed results extend the comparison from immediate substitutions to their subsequent occurrence in descendant lineages.

### The preferred co-training weight varies across proteins

Performance peaks near $\lambda = 0.26$ for RSV-A F, $0.43$ for dengue E, $0.59$ for influenza HA, and $0.27$ for SARS-CoV-2 spike ([@fig:antigen-lambda]).
These optima do not follow a simple ordering by selective regime: spike favors a similarly low weight to the relatively conserved RSV-A F protein.
Training failures are reported separately; four of the five failed RSV-A models occur at $\lambda > 0.6$.

:::figure{#fig:antigen-lambda src=figures/antigen_lambda.svg}
**The preferred co-training weight is protein-specific.**
Each point is a rank-8 LoRA adapter [@hu2022lora] trained at one value of $\lambda$ on a frozen ESM-C backbone and evaluated without the mutation prior $\mu$.
Squares show binned means among successfully trained models; failed models are counted below each axis.
The performance peaks span $\lambda \approx 0.26$–$0.59$ across the four proteins.
:::

### Ensembling improves performance, while joint training has mixed effects

Ensembling across $\lambda$ reduces dependence on a protein-specific choice of weight.
In the low-rank adapter bank, performance improves rapidly up to approximately 5–10 ensemble members and then plateaus ([@fig:antigen-scaling]A–D).
The best ensemble exceeds a full fine-tune at fixed $\lambda = 1.0$ on all four proteins, with 2.0M trainable parameters per adapter compared with 572M in the full fine-tune.

Joint training improves performance on dengue by $0.028$ but reduces it on the other proteins by $0.008$–$0.015$ ([@fig:antigen-scaling]E–H).
The evaluated joint model shares its ranking function across proteins; its protein-specific calibration parameters rescale scores without reordering candidates.
The results therefore describe this shared model rather than multi-task learning in general.

:::figure{#fig:antigen-scaling src=figures/antigen_scaling_multitask.svg}
**Ensemble performance plateaus, while joint training has protein-dependent effects.**
Top: performance of uniform ensembles of $K$ $\lambda$-specific LoRA adapters, compared with the corresponding no-$\mu$ ensemble, a single adapter, and a full fine-tune at $\lambda = 1.0$.
The full fine-tune is evaluated over three seeds without $\mu$ and should be compared with the no-$\mu$ ensemble.
Bottom: joint training on all four corpora compared with protein-specific training over the common range of $K$.
Each panel has its own vertical scale.
:::

# Discussion

TODO

<!--
# Methods

## Models, adaptation and training

### The benchmark entry

Our entry in the antiGen comparison is one pre-specified configuration: a uniform ensemble over four full fine-tunes of ESM-C 600M [@candido2026language] at $\lambda = 1, 0.9, 0.5, 0.25$, read out through $P(m) \propto \mu(m)\\,\phi(\kappa\ell(m))$.
The configuration was fixed before scoring: choosing the best-performing configuration separately for each protein and metric would be selection on the test set, so the same four $\lambda$ values and the same uniform weighting are used throughout.
We train three seeds per protein and ensemble *within* seed rather than pooling all twelve checkpoints, which keeps the ensemble the same size as the one being compared against and leaves three independent values per protein; reported numbers are means with $\pm 1$ s.d. over those three.
The low-rank adapter bank described next is a separate, cheaper construction. It is what the $\lambda$-sweep and ensemble-size analyses are built from, and it reaches comparable accuracy at $0.33$% of the trainable parameters, but the headline benchmark entry is the full fine-tune ensemble, not the adapter bank.

### $\lambda$-specific low-rank adapters

The co-train weight $\lambda$ in $L = (1-\lambda)L_\mathrm{MLM} + \lambda L_\mathrm{subst}$ is a training-time constant, so a model trained at one $\lambda$ cannot be queried at another.
Sweeping it naively means training one full model per value, which does not scale past a handful of points: the benchmark entry above is exactly that — four full fine-tunes at four hand-picked $\lambda$ — and that cost is why only four values were tried there.
For the sweep and ensemble-size analyses we therefore train a bank of low-rank adapters [@hu2022lora] over a single frozen trunk instead.

Each attention projection in every transformer block — \`attn.layernorm_qkv.1\` and \`attn.out_proj\`, 72 projections across the 36 blocks of ESM-C 600M — is wrapped as

$$y = W_0 x + \tfrac{\alpha}{r} B A x,$$

with $W_0$ frozen, $r = 8$, $\alpha = 16$, $A$ initialized $\mathcal{N}(0, 0.01^2)$ and $B$ initialized to zero.
The zero initialization of $B$ makes each adapter exactly the pretrained layer at step 0, so any deviation from base ESM-C is learned rather than an initialization artifact.
This gives 1,990,656 trainable parameters per head (2.0M, or 0.33% of the trunk), against 572M for a full fine-tune.

One head is trained per $\lambda$ on a grid over $[0,1]$ — 100 values for RSV-A, 50 for the other three proteins — holding every other hyperparameter fixed: AdamW [@loshchilov2019decoupled] at $10^{-4}$ with constant schedule and 100 warmup steps, dropout 0.1, batch size 16, 6,000–7,000 steps, one seed per $\lambda$.
Because $W_0$ is shared and frozen, the bank costs one trunk plus $K$ small $A/B$ pairs in storage.
Inference cost is not shared, however: the adapters sit on all 36 blocks, so $K$ heads require $K$ full forward passes, not one forward with $K$ cheap residuals.

Heads whose training loss barely moved are identified as collapses and reported separately rather than averaged into any $\lambda$ trend (see [@fig:antigen-lambda]); a head is called collapsed when its single-head accuracy falls more than eight median absolute deviations below the median over the bank.

## Ensembling and multi-task training

### Ensembling over $\lambda$

For an ensemble of size $K$ we target the evenly spaced grid $\lambda_i = i/K$ for $i = 1 \dots K$ and, for each target, select the nearest trained head not yet used.
The selection is therefore deterministic given $K$ and the trained grid, and we record whether the realized set matched the ideal grid exactly or by nearest-neighbour substitution.

Heads are combined in probability space.
Each head $k$ supplies a normalized distribution $P_k(m)$ over the candidate pool from its own readout, and the ensemble score is the uniform mean followed by the prior,

$$S(m) = \mu(m)\,\frac{1}{K}\sum_{k=1}^{K} P_k(m).$$

We do not learn ensemble weights; a uniform mean has no fitted parameters and so cannot overfit the evaluation.
Note that because $\mu$ does not depend on $k$, applying it after the mean is algebraically identical to applying it within each head, $\mu \cdot \frac{1}{K}\sum_k P_k = \frac{1}{K}\sum_k \mu P_k$ — the two orderings differ only for a geometric mean or if each head were renormalized after reweighting, neither of which we do.

### Multi-task training

The multi-task arm trains one model on the union of all four substitution corpora (23,133 records), with records tagged by a group label mapped to a dense index in order of first appearance.
The readout carries one $\kappa$ per group, so each protein gets its own calibration of log-odds to selection coefficient.

This is a deliberately weak form of conditioning and bounds what the arm can show.
The trunk itself is not group-conditioned, so the only per-protein capacity is $\kappa$ — and since $\gamma = \kappa \ell$ is a positive scalar multiple of $\ell$ applied uniformly across a record's candidates, $\kappa$ rescales the fixation weights without reordering them.
A multi-task model therefore has no per-protein capacity in its *ranking*, which is what the recall metrics measure.
Results from this arm should be read as a test of shared representation under a shared ranking, not of multi-task learning in general.

## Scoring and evaluation

### The mutation prior $\mu$

The readout accepts an optional per-candidate weight entering as a log-space additive term before normalization,

$$\log P(m) \propto \log \phi(\kappa \ell(m)) + \log \mu(m),$$

so $\mu$ reweights candidates multiplicatively and is normalized jointly with the fixation term.

For the antiGen comparison $\mu(m)$ is an empirical count prior: for a candidate changing position $p$ to residue $a$, $\mu = c[p, a] + 1$, where $c$ is a position-specific count matrix over the 20 standard residues plus gap and stop, and the $+1$ is add-one smoothing so unobserved candidates receive unit weight rather than zero.

We do not use the count matrix shipped with the benchmark.
It is tallied over an alignment whose composition is not recoverable from the released code, and a direct test shows its extra coverage is concentrated on the evaluation targets: of the candidate cells a train-split-only prior misses, the shipped prior still covers 12.4% of realized test substitutions against 0.1% of random candidates, a 91-fold difference that sample size cannot explain.
We therefore rebuild the matrix from training data alone, tallying every train-split parent sequence together with the child sequences implied by its observed substitutions, and re-score every $\mu$-dependent number — including antiGen's own PSSM baseline — so that both sides of each comparison use the same prior.
Two controls accompany this: a size-matched prior, formed by thinning the original counts to the train-only sequence total via a per-position multinomial draw, which holds provenance fixed while varying only sample size; and the no-$\mu$ column, which is unaffected by any of this and is reported throughout.

### Evaluation protocol

Recall hit@$k$ is count-weighted and pooled over the test split,

$$\mathrm{hit}@k = \frac{\sum_r \text{realized substitutions of } r \text{ inside its top-}k\%}{\sum_r \text{realized substitutions of } r},$$

where the top-$k\%$ threshold is computed per record from its own candidate pool, since the gap pattern of an aligned corpus makes that pool width record-specific.
Candidates tied at the quantile boundary receive fractional credit equal to the expected share under random tie-breaking, which keeps the metric seed-free and avoids over-rewarding coarse-valued predictors such as BLOSUM62.
Micro- and macro-averaging agree closely in practice (0.7978 against 0.7964 on RSV-A), so the count weighting is not driving the result.

Evaluation uses the full test split for RSV-A (1,393 records) and dengue (1,685), and the first 1,500 records for influenza and SARS-CoV-2, matching the basis of the published cells for those two.
All trained models are run for three seeds, reported as mean $\pm 1$ s.d.
-->
