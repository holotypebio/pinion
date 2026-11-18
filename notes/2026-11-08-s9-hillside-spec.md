# S9 hillside: nearly neutral evolution as a walk along a contour

The design of the main-text S9 figure (`#fig:s9-hillside`), as built. It is the fourth design of a neutral-network
analysis begun on 2026-11-08. [The lab note](2026-11-08-s9-hillside.md) has the three earlier designs, the
explorations behind this one, and how the figure was refined. The workflow and numbers are in
[the README](../s9/README.md#hillside-actino).

## The picture

- **Where S9 sits.** Each genotype has a peak: the best residue at every site in its own landscape. Observed S9 sits
  on a contour about 25 γ below it, with about 13 of 128 sites off their best residue by about 2 γ each.
- **Why it stays there.** Drift–selection balance predicts that altitude. Site by site, a site sits off its best as
  often as being off costs little.
- **How it moves.** Substitutions concentrate at the off-peak sites. From a site at its peak every step goes down;
  from an off-peak site most steps go back up. The off-peak set turns over at constant size: a nearly neutral walk
  along the contour.
- **What else a step does.** Each fixation opens and closes about one mutation at other sites, mostly at 3D contacts.
  A coupling map built from the fixations recovers the fold.

## Definitions

- **γ and allowed.** At node n carrying residue r at alignment column i, γ_n(i, v) = κ·(log p_n(v | i) −
  log p_n(r | i)) for every alternative v, from the model stage's per-node dump of the actino tree. A mutation is
  allowed when γ > −1, the drift barrier.
- **Sites and eligible nodes.** The sites are the 128 confident columns, occupied in 99% or more of scored nodes.
  A node is eligible when it carries residues at 95% or more of them.
- **Fixation.**
  - A fixation is an eligible single-substitution branch: one column j changes r → s, with no gap change.
  - Its effect is γ_p(j, s), in the parent's background. The two-ended estimate, ½(γ_p(j, s) − γ_c(j, r)), is the
    check.
  - A fixation is confident under the Rubisco rule: 80% of descendant tips carry s, 80% of sister tips carry r, and
    support is at least 0.8.
- **Closed, opened and shift.** At the sites a fixation leaves unchanged:
  - a mutation closes when it is allowed in the parent and not in the child, and opens the reverse;
  - a site's shift is the RMS of its change in γ over the 19 alternatives.
- **Structure.** The *M. smegmatis* 70S ribosome, RCSB 8FR8, S9 chain k, by minimum heavy-atom distance. It is
  mapped to columns through the MC2 155 tip, whose protein contains the 126 resolved residues. Residues are numbered
  as in *M. smegmatis*.
- **Deficit and off peak.** A site's deficit is $g_n(i) = \max_v \gamma_n(i, v) \ge 0$, zero when the site
  carries its best residue. A site is off peak when $g > 0$. Off-peak sites are also reported in deficit bins:
  0–1, 1–2, 2–4 and over 4.
- **Peak.** The peak is the best residue at every site. This is the additive approximation, which S9 supports:
  99.6% additive within clade slices, specific couplings that cancel in sign, and no diminishing returns.
- **Altitude.** $D_n = \sum_i g_n(i)$, in γ below the peak. The off-peak count is $k_n = \#\{i: g_n(i) > 0\}$.
- **Drift–selection expectation** (Sella and Hirsh).
  - Kimura's fixation probability gives $\phi(\gamma)/\phi(-\gamma) = e^\gamma$. So at stationarity each site
    carries residue v with probability $P(v) \propto \pi(v)\, e^{\gamma(v)}$.
  - $\pi$ is the neutral stationary residue frequency of a codon model at S9's GC content. Codon positions are
    independent, and GC is measured on the tips' coding sequences.
  - The expected altitude is $\sum_i \sum_v P_i(v)(g_i - \gamma_i(v))$, and its variance is summed over sites.
  - The expected off-peak count is $\sum_i (1 - P_i(\text{best}))$.
  - Uniform and codon-degeneracy priors are reported for robustness.
- **Site state of a fixation.** The fixed site is either at its peak in the parent ($g_p(j) = 0$) or off peak. This
  is defined only for fixations at the sites.
- **Coupling.**
  - Take sites j with at least 3 fixations. The coupling is the mean shift that a fixation at j causes at unchanged
    site i, over pairs with at least 3 fixations.
  - It is symmetrized: the mean of both directions where both exist.
  - It is average-product corrected (APC), as in contact prediction. That removes sites that respond to everything
    and fixations that shake everything.
  - Contacts are under 5 Å. Long-range pairs are at least 6 residues apart.

## Panels: two rows of three

The row groups are `contour` (A–C) and `walk` (D–F), so a slide can step through them.

- **A. The contour.**
  - Altitude below the peak for every observed tip (13,065), in tree order across Actinomycetota.
  - A running median and running middle-50% and middle-80% bands, over a window of 301 tips at every 25th tip.
  - Against the drift–selection expectation (mean ± sd) and the peak at 0, labeled on its line.
  - Reconstructed ancestors are left out (see the caveats).
- **B. The off-peak sites.** The share of tips off peak at each site along the S9 residue axis, shaded by the mean
  deficit when off.
- **C. Count times gap.**
  - The axes are sites off peak (k) against their mean gap (D / k), so altitude = count × gap. Curves of equal
    altitude (10, 25 and 50 γ) are hyperbolas.
  - All tips are a gray density. GTDB families with 30 or more tips are blue points sized by tips, each placed at
    the ratio of its means so it sits on its own altitude contour.
  - The median tip is a ring and the drift–selection expectation a cross.
  - The labels name the two largest families and the two extremes in altitude. Each label goes next to its point
    (above, below, left or right) where that clears the points, the other labels and the edges. Otherwise it goes to
    the nearest clear spot farther out, with a leader line.
- **D. Turnover of the available set.** The share of all eligible fixations that close and that open k allowed
  mutations at the sites they leave unchanged (k = 0 to 8+). It is drawn as two histogram lines over a dashed
  geometric at their pooled mean, with each line's mean in the legend.
- **E. Where a step lands.**
  - Mutations closed and opened per unchanged site, per fixation, in three classes of 3D distance from the fixed
    site: contact (< 5 Å), 5–10 Å and 10 Å or more.
  - The null measures the same classes from a random other mapped site.
  - It covers the fixations whose site is resolved in 8FR8.
- **F. Couplings are contacts.**
  - The coupling map is in the upper triangle and the 8FR8 distances in the lower.
  - The top 25 long-range couplings are circled: ink when the pair is a contact, the highlight red when not.

**Text.** The figure carries axes, legends and the marks' own labels only: the peak, the equal-altitude curves and
the four families. Summary numbers go in the caption, the prose and the README.

**Layout.** Panels are 230 px tall inline (300 on slides). Both rows use equal columns, and every panel has one
56 px left margin, so the y axes line up down each column.

**Colors.**
- Observed tips and off-peak sites are blue (the primary role); expectations and nulls are gray.
- Openings and closings have their own roles, `OPENED` (teal) and `CLOSED` (mauve).
- Non-contact couplings are the highlight red.

## In the seam, not drawn

The README reports these:
- **`balance`.** The share of tips with a site off its best against the gap between its best and second-best
  residue, observed and expected.
- **`steps`.** Fixations by their site's state: the share at off-peak sites, the per-site rate ratio, the share that
  go up from each state (parent's view and two-ended), and the share that go straight to the best residue.
- **`robustness`.** The expectation under the three priors, and the confident set's headline numbers.
- **`caveats`.** Altitude by the length of a tip's own branch and by an ancestor's height above its tips, and the
  genera at the extremes.
- **`drift_selection`.** Why tips sit below a peak that is the single most probable genotype. It covers:
  - the exact distribution of altitude for the tip whose own expected altitude is the median, with the genotype
    count, fitness weight and slope per 1 γ bin;
  - for all tips: the probability of sitting at their own peak, the entropy, stationary draws against the observed
    altitudes, and tip-level rank correlations.

  `hillside.py plot` draws it for the README.

## Uncertainty and the fixation set

- **Bootstrap groups.** GTDB r226 families: a tip's own family, or a fixation's majority family of descendants.
- **What gets intervals.** E's rates, D's means, `balance` and `steps`.
- **Point estimates.** A, B, C and F. F's precision is read against its base rate.
- **Fixation set.** All eligible fixations are primary. The confident set's headline numbers go in the seam beside
  them.

## Caveats (README)

- **Altitude is model-relative.**
  - Isolated tips look lower: by the length of their own branch, the median goes from 24 to 35 γ.
  - Ancestors look lower the further they sit above their tips, so traces along lineages climb artificially toward
    the present.
  - The contour therefore uses observed tips only.
- **Clades differ.**
  - Genus medians run from about 9 to 56 γ, and the order doesn't follow effective population size.
  - The likely reason is that the peak reflects the phylum, since the model sees S9 alone.
- **Calibration.** The drift–selection fit is partly the model's own calibration, since $e^\gamma \propto p^\kappa$.
- **Additivity.** The peak and the expectation assume additivity, so specific couplings are ignored there.
- **Coverage.**
  - D counts every eligible fixation, since its counts are taken at the sites a fixation leaves unchanged.
  - E, F and `steps` need the fixed site to be one of the 128 (and, for E, resolved in 8FR8).
- **Distribution, not tips.** The drift–selection balance matches the tips' altitudes as a distribution. Tip by tip
  it predicts weakly, and the observed tips lack the low tail (`drift_selection`).

## Possible follow-ups

- A complete coupling map from the model itself (the categorical Jacobian, a GPU job).
- Checking the non-contact couplings against S9's partners in the 70S (rRNA, P-site tRNA, other proteins).
- Walks under the model (climb, ridge, descent), also on a GPU.
- Rubisco's anatomy, for contrast.

## Workflow

- **Script.** `s9/scripts/hillside.py`:
  - `run` takes about 15 s on a laptop from the per-node dump, the actino tree, the GTDB taxonomy and 8FR8;
  - `plot` draws the README plot from the seam;
  - `self-test` checks the estimators.
- **Self-tests:**
  - toy deficits and counts;
  - the stationary expectation against the closed form for two residues;
  - the altitude convolution against enumeration;
  - fixation statistics on an additive landscape and a planted coupling;
  - a planted coupling ranking first after APC;
  - the structure mapping, the distance classes and the bootstrap.
- **Rules.**
  - The fetch rules `s9_fetch_gtdb_taxonomy` and `s9_fetch_structure` (both pinned).
  - `s9_hillside_run` writes `s9/data/hillside/hillside.json`, which is promoted by hand to
    `s9/source-data/hillside/`.
  - `s9_hillside_fig` runs `scripts/build_hillside_figure.py` and writes
    `manuscript/viz/hillside/data/actino.json`.
  - `s9_hillside_plot` writes `s9/figures/hillside-drift-selection.png`.
- **Figure.** The component `manuscript/viz/hillside/`, in house style.
- **No GPU** beyond the model stage's dump.
