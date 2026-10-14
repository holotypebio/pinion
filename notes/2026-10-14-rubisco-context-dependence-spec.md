# Rubisco sequence context and evolutionary predictability

## Objective

Quantify how much nonsynonymous substitution prediction depends on sequence background, visualize how mutational preferences change across the phylogeny, and identify historical substitutions that reshape subsequent evolutionary opportunities.

The current figure reports **2.40 nats of nonsynonymous information gain**. Confirm its evaluation split and reproduce it before comparing baselines. This spec proposes analyses; it does not report their results.

## Inputs and shared conventions

- Aligned ancestral and tip coding sequences, phylogeny, reconstructed substitutions, and existing train/validation/test partitions.
- Frozen contextual model and its calibrated mutation-effect scorer, returning scaled effects $\gamma$.
- Existing candidate-generation and mutation-weighting code; retain codons, aligned site identifiers, and reconstruction confidence.
- Optional annotations: taxonomy, C3/C4/CAM status, and independent pathway origins.

Use identical evaluation events, candidate pools, mutation assumptions, and filtering across models. Keep stop-codon and synonymous treatment consistent with the existing pipeline. Hold out entire clades; where feasible, reserve independent C4 origins for biological generalization. Do not select examples or tune parameters on test outcomes.

## 1. Quantify the predictive contribution of context

Fit a site-specific additive baseline:

$$
F_{\mathrm{add}}(x)=\sum_i\beta_i(x_i),\qquad
\gamma_{\mathrm{add}}(i:r\to v)=\beta_i(v)-\beta_i(r).
$$

Here $F_{\mathrm{add}}$ is a score in scaled-selection units. Center each site's parameters for identifiability and regularize using validation data. Train with the existing next-substitution objective, including the existing synonymous calibration convention. This baseline retains site preferences, reference residues, and codon accessibility, while excluding effects of other residues on a replacement's selective score.

For nonsynonymous evaluation, normalize every model over the same nonsynonymous single-nucleotide neighbors $\mathcal M_{\mathrm{NS}}(x)$:

$$
P(m\mid x)=\frac{\mu_x(m)\phi(\gamma_x(m))}
{\sum_{m'\in\mathcal M_{\mathrm{NS}}(x)}\mu_x(m')\phi(\gamma_x(m'))},
\qquad \phi(\gamma)=\frac{\gamma}{1-e^{-\gamma}},\quad \phi(0)=1.
$$

Reuse the current mutation weights $\mu$; if currently uniform, state that explicitly. Any improved mutation model must be applied to all comparisons.

| Model | Purpose |
| --- | --- |
| Mutation-only: $\gamma=0$ | Accessibility and mutation supply |
| Site-specific additive | Fixed residue preferences without epistasis |
| Full contextual | Background-dependent scoring |
| Optional site × source × destination scores | Stronger baseline controlling focal-residue dependence |

Fit baselines independently on training branches. Do not simulate a context-free model by masking most of the contextual model's input.

Report each model's information gain against the same per-event uniform null, candidate-capture curve, and the paired difference:

$$
\Delta I=I_{\mathrm{full}}-I_{\mathrm{add}}
=\frac1N\sum_e\log\frac{P_{\mathrm{full}}(m_e\mid x_e)}{P_{\mathrm{add}}(m_e\mid x_e)}.
$$

Report $e^{\Delta I}$ as the geometric-mean probability improvement, with confidence intervals from paired clade/block bootstraps. Preserve per-event scores for stratification by lineage and pathway. An optional pathway-conditioned additive baseline tests how much improvement remains after accounting for known physiology.

**Interpretation:** extra predictive information supplied by contextual scoring beyond the specified baseline. This is not automatically the fraction of adaptive substitutions or a causal fraction attributable to epistasis; sequence context can also identify physiological regimes.

## 2. Map mutational preference profiles across the tree

At each selected node, score the same aligned sites × all 20 target amino acids, including alternatives unavailable through one nucleotide change. Set the current-residue effect to zero. Use unnormalized effects, not next-event probabilities, and center within each site:

$$
\widetilde\gamma_{i,v}(x)=\gamma_{i,v}(x)-\frac1{20}\sum_a\gamma_{i,a}(x).
$$

This removes the reference-offset change that occurs even on an additive landscape. Flatten the centered scores into a node-level vector. Use a common confidently aligned site set; do not replace missing scores with zero. Keep the nucleotide-accessible DFE as a separate summary.

Run PCA first, retaining loadings and explained variance, followed by UMAP on retained components; t-SNE is optional. Use lineage-balanced sampling and record preprocessing, hyperparameters, and seeds. Initially mean-center features without variance scaling, so nearly invariant sites are not amplified.

Color by pathway, clade, and divergence; connect selected ancestor–descendant paths. Quantify similarities in the original profile space rather than relying on embedding distances. Ask whether independent C4 origins approach similar preferences and whether preference distance adds information beyond sequence distance.

**Control:** wildtype-marginal scores still depend on the visible focal residue after centering. Repeat comparisons at sites sharing the same reference residue, or control for site × reference-residue effects. Global embedding separation alone does not establish epistasis.

## 3. Identify substitutions that reshape other sites' effects

For confidently reconstructed single-substitution branches with change $j$, compute:

$$
\Delta_j\gamma_{i,v}=\gamma_{i,v}(x+j)-\gamma_{i,v}(x),\qquad i\ne j.
$$

The reference residues and codons at these other sites are unchanged. An additive model predicts zero shift. Summarize RMS effect change, sign changes above a prespecified uncertainty/magnitude threshold, and changes in the ranking of accessible mutations. Exclude the changed site from these summaries.

For held-out descendant events, test whether updated backgrounds improve prediction over frozen ancestral preferences, rescoring both on each descendant's actual candidate pool. Express frozen preferences as effects relative to the descendant's current residue. Compare observed later mutations with matched opportunities; avoid selecting only successful examples. Treat multi-substitution branches as endpoint comparisons unless counterfactual orders are explicitly evaluated. Check selected cases across plausible ancestral reconstructions.

## Deliverables and priority

1. Baseline comparison table, paired $\Delta I$ intervals, and capture curves.
2. Cached node × site × amino-acid effects, PCA/UMAP coordinates, and annotated trajectory plots.
3. Branch-level effect-shift table and a few heatmaps linking preference changes to later substitutions.

Implement in that order. The intended result is a quantitative chain: **context improves held-out prediction; historical substitutions alter preferences elsewhere; those alterations help predict subsequent evolution.** Use “predicted effect” or “scaled selection” throughout; these analyses do not require interpreting scores as globally comparable organismal fitness.
