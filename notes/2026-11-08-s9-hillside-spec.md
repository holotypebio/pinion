# S9 hillside: nearly neutral evolution as a walk along a contour

The fourth design of the S9 neutral-network work, and the main-text figure. It follows the
[fixations spec](2026-11-08-s9-neutral-network-fixations-spec.md), whose figure leaves the manuscript (its closings and
openings per fixation become panel D here). The
exploratory analyses behind it (Fisher's geometric model tests, the summit, the epistasis budget, the band, the
coupling map) are in [the run note](2026-11-08-s9-hillside.md).

## The picture

- **Where S9 sits.** Each genotype has a summit: the best residue at every confident site in its own landscape.
  Observed S9 sits on a contour about 25 γ below it, with about 13 of 128 sites off their best residue by about 2 γ
  each.
- **Why it stays there.** Drift–selection balance predicts that altitude. Site by site, a site sits off its best as
  often as being off costs little.
- **How it moves.** Substitutions concentrate at the off-peak sites. From a site at its peak every step goes down;
  from an off-peak site most steps go back up. The off-peak set turns over at constant size: a nearly neutral walk
  along the contour.
- **What else a step does.** Each fixation opens and closes about one mutation at other sites, mostly at 3D contacts.
  A coupling map built from the fixations recovers the fold.

## Definitions

These carry over from the fixations spec:
- γ, allowed (γ > −1), the 128 confident columns, eligible nodes (residues at 95% or more of them);
- a fixation is an eligible single-substitution branch, with effect $\gamma_p(j, s)$ (the parent's view) and the
  two-ended estimate as a check;
- the 8FR8 structure (S9 chain k, minimum heavy-atom distance), mapped through the *M. smegmatis* MC2 155 tip.

New:
- **Site deficit** at node n: $g_n(i) = \max_v \gamma_n(i, v) \ge 0$, zero when the site carries its best residue.
  A site is **off peak** when $g > 0$. Off-peak sites are also reported in deficit bins: 0–1, 1–2, 2–4 and over 4.
- **Summit (peak).** The best residue at every confident site. This is the additive approximation, which S9 supports:
  99.6% additive within clade slices, specific couplings that cancel in sign, and no diminishing returns.
- **Altitude.** $D_n = \sum_i g_n(i)$, in γ below the peak. The off-peak count is $k_n = \#\{i: g_n(i) > 0\}$.
- **Drift–selection expectation** (Sella and Hirsh). Kimura's fixation probability gives
  $\phi(\gamma)/\phi(-\gamma) = e^\gamma$, so at stationarity each site carries residue v with probability
  $P(v) \propto \pi(v)\, e^{\gamma(v)}$.
  - $\pi$ is the neutral stationary residue frequency of a codon model at S9's GC content. Codon positions are
    independent, and GC is measured on the tips' coding sequences.
  - Expected altitude: $\sum_i \sum_v P_i(v)(g_i - \gamma_i(v))$. Its variance is summed over sites.
  - Expected off-peak count: $\sum_i (1 - P_i(\text{best}))$.
  - Uniform and codon-degeneracy priors are reported for robustness (23–25 γ in the exploration).
- **Typical tip.** Among tips with the median off-peak count, the one whose altitude is closest to the median, the
  first in tree order on ties.
- **Site state of a fixation.** The fixed site is at its peak in the parent ($g_p(j) = 0$) or off peak. This is
  defined only for fixations at confident columns.
- **Coupling (panel F).**
  - For sites j with at least 3 fixations, the mean site shift (RMS Δγ over the alternatives) that a fixation at j
    causes at unchanged site i, over at least 3 fixations.
  - Symmetrized: the mean of both directions where both exist.
  - Average-product corrected (APC), as in contact prediction, to remove sites that respond to everything and
    fixations that shake everything.
  - Contacts are under 5 Å. Long-range pairs are at least 6 residues apart along the *M. smegmatis* protein.

## Panels: two rows of three

Row groups `contour` (A–C) and `walk` (D–F), so a slide can step through them.

**A. The contour.**
- **Picture:** altitude below the peak for every observed tip, in tree order across Actinomycetota. A running median
  and running middle-50% and middle-80% bands, over a window of tips sliding along the tree.
- **Reference:** the drift–selection expectation (mean ± sd) and the peak at 0. The largest GTDB orders are labeled
  along the bottom.
- **Data:** observed tips only (13,065). Reconstructed ancestors are left out (see caveats).

**B. The off-peak sites.**
- **Picture:** along the *M. smegmatis* residue axis, the share of tips off peak at each site, colored by the mean
  deficit when off. Ticks above the bars mark the typical tip's off-peak sites.
- **Summary line:** sites at peak and off peak per tip, the mean deficit per off-peak site, and the deficit bins.
- **Availability:** where the ~50 allowed mutations sit. That is the uphill ones (all at off-peak sites), the
  sideways ones at off-peak sites, and those at peak sites.

**C. Drift–selection balance, site by site.**
- **Picture:** the share of tips with a site off its best against the gap between that site's best and second-best
  residue, binned on a log-like axis. Observed, with family-bootstrap intervals, against the expectation.
- **Reading:** a site with a near-tied alternative is often off its best; one with a gap over 5 γ almost never.

**D. Steps along the contour.**
- **Picture:** the fixation's effect (γ, parent's view), stacked by its site's state: from a site at its peak, or at
  an off-peak site. Together they make the realized distribution of these fixations. Dotted lines at ±1.
- **Summary:**
  - the share of fixations at off-peak sites, and the per-site rate ratio (the share divided by the fraction of
    sites off peak in the parents);
  - the share of steps that go up from each state, by the parent's view and two-ended;
  - the share of off-peak steps that go straight to the best residue.
- **Intervals:** family bootstrap.

**E. What a step opens and closes elsewhere.**
- **Picture:** mutations closed and opened per unchanged site, per fixation, in three classes of 3D distance from the
  fixed site: contact (< 5 Å), 5–10 Å and 10 Å or more.
- **Null:** the same classes measured from a random other mapped site.
- **Data:** fixations whose site is resolved in 8FR8.
- **Intervals:** family bootstrap.
- **Summary:** closings and openings per fixation in all.

**F. Couplings are contacts.**
- **Picture:** the coupling map in the upper triangle and the 8FR8 distances (contacts) in the lower. The top 25
  long-range couplings are circled: ink when the pair is a contact, the highlight red when not.
- **Summary:** the precision of the top 10, 25, 50 and 100 long-range couplings against the base rate.

**Colors**
- Off-peak sites and steps at them are blue (the observed, primary role), and steps from peak sites are gray.
- Openings and closings keep their teal and mauve roles.
- Expectations and nulls are gray.
- Non-contact couplings are the highlight red.

**Refinement after the first render (the user's).** Panel D as drawn above, the fixations' effects stacked by their
site's state, largely repeated the realized distribution of effects in the fitness-effects figure. D is now the
turnover of the available set:
- **Picture:** the share of all eligible fixations that close and that open k allowed mutations at the sites they
  leave unchanged (k = 0 to 8+). Two histogram lines over a dashed geometric at the pooled mean, as in the fixations
  figure.
- **Strip above:** the ~50 allowed mutations before and after an average fixation, one closing (mauve) and one
  opening (teal).
- **What moved out:** the site-state analysis (65% of fixations at off-peak sites, 78% of their steps up) stays in the
  seam and the README. D tells how many flip, E where, and F which pairs.

**Second refinement (the user's).** In panels B and C it was hard to read the summary: about 13 sites off peak, each
by about 2 γ. B is now that summary as a scatter.
- **Axes:** sites off peak (k) against their mean gap (D / k), so altitude = count × gap. Curves of equal altitude (10,
  25 and 50 γ) are hyperbolas.
- **Points:**
  - all tips as a gray density;
  - GTDB families with 30 or more tips as blue points sized by tips, each placed at the ratio of its means so it sits
    on its own altitude contour;
  - the median tip as a ring and the drift–selection expectation as a cross.
- **Labels:** the two largest families and the two extremes in altitude. Each label goes above, below, left or right
  of its point, whichever first clears the points and the plot edges.
- **What moved out:** the per-site view along the sequence stays in the seam (`anatomy`). C stays as the site-level
  mechanism.

**Third refinement (the user's).** The final top row is:
- **A**, the contour;
- **B**, the off-peak sites along the sequence, restored as first drawn;
- **C**, the count × gap scatter.

The balance-by-gap panel leaves the figure; its curve stays in the seam (`balance`) and the README.

**Fourth refinement (the user's, 2026-11-16).** The figure carries no text beyond axes, legends and the marks' own
labels.
- The summary line under each panel and panel A's order labels are gone. Their numbers stay in the seam and the README.
- So are the two strips above the plots: B's ticks for one typical tip's off-peak sites, and D's ~50 allowed
  mutations before and after an average fixation. The seam keeps both (`anatomy.typical`, `turnover.allowed`).
- A family label in C with no clear spot next to its point takes the nearest clear spot farther out, with a leader line.
- **Layout.** Panels are 230 px tall (from 270), since they read as tall. Both rows use equal columns, and every
  panel has one 56 px left margin, so the y axes line up down each column. D's x label is shortened to "Closed
  or opened per fixation" to fit.
- **Labels.** A's "peak" sits on its dashed line, and A's x axis has ticks ("Tips, in tree order"). B's and F's
  residue axes read "S9 residue"; the caption says the numbering is *M. smegmatis*'s and gives F's 5 Å contact
  cutoff, so F's legend fits in two rows.

## Uncertainty and the fixation set

- **Bootstrap groups:** GTDB r226 families (a tip's own family; a fixation's majority family of descendants).
- **What gets intervals:** C's observed shares, D's shares and E's rates.
- **Point estimates:** A, B and F. F's precision is read against its base rate.
- **Fixation set:** all eligible fixations are primary, as in the fixations figure. The confident set's headline
  numbers go in the seam beside them.

## Caveats (caption and README)

- **Altitude is model-relative.**
  - Isolated tips look lower: by the length of their own branch, the median goes from 24 to 35 γ.
  - Ancestors look lower the further they sit above their tips.
  - So traces along lineages climb artificially toward the present. The contour therefore uses observed tips only,
    and the seam records the effect.
- **Clades differ.** Genus medians run from about 9 to 56 γ, and the order doesn't follow effective population size.
  The likely reason is that the summit reflects the phylum (the model sees S9 alone).
- **Calibration.** The drift–selection fit is partly the model's own calibration, since $e^\gamma \propto p^\kappa$.
- **Additivity.** The summit and the expectation assume additivity, so specific couplings are ignored there.
- **Coverage.** Fixations at non-confident columns have no defined site state and are left out of D (they are counted
  in the seam).

## Out of this design

- **The fixations figure** leaves the manuscript (the user's call, after panel D took over its open/close panel). Its
  locality by rank, net by effect and Measure toggle stay in its seam and README section.
- **README and note:** the Fisher's geometric model tests and the weak global epistasis.
- **Possible follow-ups:**
  - a complete coupling map from the model itself (the categorical Jacobian, a GPU job);
  - checking the non-contact couplings against S9's partners in the 70S (rRNA, P-site tRNA, other proteins);
  - walks under the model (climb, ridge, descent), also on a GPU;
  - Rubisco's anatomy for contrast.

## Workflow

- **Script:** `s9/scripts/hillside.py`, with subcommands `run` and `self-test`. It imports the tree, landscape,
  structure and fixation code from `neutral_network.py`. The run takes about a minute on a laptop.
- **Self-tests:**
  - additive toy landscapes give the planted deficits and counts;
  - the stationary expectation matches the closed form for two residues;
  - a planted coupling ranks first after APC;
  - distance classes bin correctly.
- **Rules:**
  - `s9_hill_run` writes `s9/data/neutral-network/hillside.json`, promoted by hand to
    `s9/source-data/neutral-network/`;
  - `s9_hill_fig` runs `scripts/build_hillside_figure.py` and writes `manuscript/viz/hillside/data/actino.json`.
- **Figure:** the component `manuscript/viz/hillside/`, in house style.
- **Manuscript:** the main-text block becomes `#fig:s9-hillside`, and the fixations block is removed.
- **Writing:** a README section and the run note.
- **No GPU.**
