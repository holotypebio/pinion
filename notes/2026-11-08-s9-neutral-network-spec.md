# S9 neutral network

## Objective

Map the neutral network of ribosomal protein S9 within the Actinomycetota tree, and show it in one figure component
that zooms from the whole tree to one clade to one lineage.

Fontana and Schuster's neutral networks connect genotypes of equal fitness by single mutations. They have mostly been
conceptual objects, mapped exactly only in models such as RNA folding and lattice proteins. Pinion now gives the
fitness effect of every single mutation in every node's background. That lets us measure a natural protein's network.
S9 fits the picture well. Most available mutations are strongly deleterious (median $\gamma$ −7.96), while realized
substitutions are nearly neutral (median −0.07). Evolution walks a high-fitness ridge.

The analyses answer five questions:

1. Do Pinion's single-mutation effects add up to one fitness per genotype, that is, to a landscape?
2. Does the walk stay at constant height, as on a ridge?
3. How fast does the set of allowed mutations turn over as sequences diverge?
4. Do sequences far apart in sequence space have similar landscapes? This is Fontana's many genotypes, one phenotype,
   with the landscape playing the role of the phenotype.
5. What does the network look like where it is small enough to enumerate?

This spec proposes analyses. Apart from the exploratory numbers that sized the problem, it reports no results.

## What the exploration showed (2026-11-08)

These numbers came from the committed S9 seams and the five phylum trees, using throwaway scripts outside the repo.

**The full network is far too large to draw.**
- A typical parent has about 1,000 nonsynonymous single-nucleotide neighbors.
- Of these, 4.2% have $\gamma > -1$, so about 40 moves per genotype are allowed. Only 1.1% have $\gamma > 1$.
- Across ~150 sites this multiplies out to an astronomically large network.

**The observed network is too sparse.** Only 26–40% of branches that change the protein change exactly one residue.
If the ~45k unique observed sequences are linked by single-residue differences, they split into thousands of pieces.
The tree is what holds them together.

| Phylum | Unique aa sequences | Single-residue links | Of these, not tree branches | Largest piece |
|:--|--:|--:|--:|--:|
| Cyanobacteriota | 915 | 370 | 35 | 2.0% |
| Actinomycetota | 12,118 | 3,692 | 641 | 0.8% |
| Bacteroidota | 5,553 | 2,306 | 217 | 1.0% |
| Bacillota | 7,730 | 3,425 | 357 | 1.2% |
| Pseudomonadota | 18,816 | 7,172 | 941 | 0.9% |

**The walk is nearly neutral on average, not at each step.** Of realized nonsynonymous substitutions, 34% fall within
$|\gamma| < 1$, 32% have $\gamma > 1$ and 34% have $\gamma < -1$. Part of this spread may be the both-ways bias of §1.

**Connectivity cannot come from chance.** In the random-graph model of neutral networks (Reidys, Stadler & Schuster
1997), a network percolates once the neutral fraction exceeds $1 - \alpha^{-1/(\alpha-1)}$. That threshold is 0.37 for
RNA ($\alpha = 4$) and 0.15 for proteins ($\alpha = 20$). S9 sits at about 0.04, yet the tree connects every S9 we
have. The network therefore has structure: it is mostly built site by site, and epistasis bends it.

**Summed γ makes S9 look like it fell off the ridge.** Adding up branch fitness (`branch_fitness.json`) from root to
tip on the actino tree gives a tip median of −204 (5–95%: −449 to −72). Splitting branches by their number of
nucleotide substitutions shows where it comes from:

| Substitutions on branch | Branches | Mean branch γ sum | Median |
|:--|--:|--:|--:|
| 1 | 2,106 | +0.04 | 0.00 |
| 2–5 | 4,747 | +0.56 | 0.00 |
| 6 or more | 10,316 | −9.36 | −2.10 |

Summing only branches with at most 5 substitutions gives a tip median of +39. The decline comes from scoring every
change on a long branch against the parent alone, which misses compensation among the branch's own changes (§2). It
is not evidence that S9 left the ridge. The `cumulative_fitness` coloring on the actino Auspice tree has the same
problem.

**Actino specifics.**
- The tree has 22,885 nodes, about 12k unique protein sequences and 205 alignment columns.
- 128 columns are occupied in at least 99% of nodes.
- Root-to-tip paths carry a median of 46 residue differences (5–95%: 41–53).

**Taxonomy.** GTDB r226 (`../substitutions/data/gtdb/r226/bac120_taxonomy.tsv.gz`) matches 10,229 of 13,206 actino
tips by exact accession. Six orders hold 98% of the matched tips:

| Order | Tips |
|:--|--:|
| Actinomycetales | 3,496 |
| Mycobacteriales | 3,398 |
| Streptomycetales | 1,621 |
| Propionibacteriales | 704 |
| Streptosporangiales | 480 |
| Coriobacteriales | 355 |

## Scope

- **Actino only.** It has one alignment, so there is no cross-phylum column map, and its tree is already scored.
- **The primary S9 model**: `s9`, $\kappa = 0.830$, weights sha `b0325c4…`.
- **Out of scope for this pass:**
  - the other four phyla and connectivity between phyla;
  - small-population lineages (actino's own case would be Mycobacterium leprae);
  - selection for robustness;
  - S9 entrenchment;
  - the trellis dataset (phase 2, §8).

## Inputs and shared conventions

**Inputs**
- **Tree:** `s9/data/auspice/actino.auspice.json`.
- **Per-node dump:** `s9/data/bundle/logp.actino.npz`, from the existing `model_dump_logp` rule on the GPU host with
  `retrain=false`. It holds per-site log-probabilities over 20 amino acids for every node, with the schema in
  `scripts/dump_logp.py`. It has never been pulled to the laptop or S3, so it must be produced.
- **Slice dumps:** new (§5).
- **Taxonomy:** GTDB r226, matched by accession ignoring the version suffix. Unmatched tips are "other". Internal
  nodes take the majority order of their descendant tips.

**Definitions**
- **γ at a node.** At node $n$ with residue $r$ at site $i$,
  $\gamma_n(i, v) = \kappa\,(\log p_n(v \mid i) - \log p_n(r \mid i))$ for every alternative residue $v$, whether or
  not one nucleotide change reaches it. $\gamma_n(i, r) = 0$.
- **Allowed.** A mutation is allowed when $\gamma_n(i, v) > -1$, the drift barrier drawn in the manuscript figures.
  This one rule is used throughout.
- **Sites.** The 128 columns occupied in at least 99% of nodes, as Rubisco used its 475 of 492. Gaps are never
  compared.
- **Residue differences** between two nodes: the number of these columns where both carry a residue and the residues
  differ.
- **Shared sites** of two nodes: the columns where both carry the same residue.

**Conventions**
- **Uncertainty:** bootstrap over GTDB families. Rates and shares are medians across lineages, as in entrenchment.
- **Held-out check:** report the key numbers separately for test-split nodes, as a check against memorization. The
  figure uses all nodes.
- **Cases** are chosen by rule from sequences alone, never from outcomes.

**Caveat on γ.** The dump's log-probabilities are the model's distribution over next-substitution targets. So the
visible residue's own probability is pushed down: in Rubisco, A281 had S at ≈0 and A at ≈−6.7. That raises every
$\gamma$ at a site by the same amount, which is why forward and reverse $\gamma$ were both positive on 81% of Rubisco
single-residue branches. The comparisons below are built so that this term cancels: shared sites, and forward minus
reverse. §1 measures how large it is in S9.

## 1. Is γ a landscape?

A neutral network presumes one fitness $F(x)$ per genotype, with $\gamma(x \to y) = F(y) - F(x)$. Then
$\gamma(x \to y) = -\gamma(y \to x)$, and $\gamma$ sums to zero around any closed loop of moves. Pinion scores each
move from the parent's background, so neither property is guaranteed.

### 1a. Single-residue branches

Take actino branches where parent $p$ and child $c$ differ at exactly one site $j$, $r \to v$, with no change in
gaps. Split the forward and reverse scores into two halves:

$$
\widehat{\Delta F} = \tfrac12\,[\gamma_p(j, v) - \gamma_c(j, r)], \qquad
b = \tfrac12\,[\gamma_p(j, v) + \gamma_c(j, r)].
$$

- $\widehat{\Delta F}$ estimates the fitness difference.
- $b$ is zero on a landscape; it is the both-ways bias.

Report:
- the share of branches where both scores are positive (Rubisco: 81%);
- the median of $b$;
- the correlation between $\gamma_p(j, v)$ and $-\gamma_c(j, r)$.

Do this for all such branches and for the confident subset. The confident rule is the one from Rubisco effect shifts:
at least 80% of descendant tips carry $v$, and at least 80% of sister tips carry $r$. The exploration found about
3,200 actino parent → child pairs one residue apart, counting gaps.

### 1b. Loops

On each slice (§5), every edge is scored in both directions. Fit one $F$ per genotype by least squares to the
antisymmetric halves, and report the share of their variance that $F$ explains. The remainder is flow around loops,
which no fitness function can produce. In plain words, this is how well Pinion's local landscapes stitch together into
one global landscape.

### Decision point

Report 1a before going further. If the both-ways bias is large, every downstream figure uses $\widehat{\Delta F}$ and
$F$, never sums of raw $\gamma$. Shared-site comparisons are unaffected either way.

## 2. Ridge height along the tree

Estimate the fitness change across a branch from both of its ends. For branch $p \to c$ changing the set $S$ of sites:

$$
\widehat{\Delta F}(p \to c) = \tfrac12 \sum_{j \in S} \left[\gamma_p(j, c_j) - \gamma_c(j, p_j)\right].
$$

Sites whose change involves a gap are dropped from $S$, and those branches are counted.

**Why use both ends.** The current branch fitness is the parent-only sum $\sum_j \gamma_p(j, c_j)$. That sum captures
each change's own effect in the parent's background, but none of the interactions among the branch's changes. A
compensatory pair, where each change is deleterious alone and the pair is neutral, therefore reads as two deleterious
steps. Scoring the same changes from the child's end catches those interactions.

Suppose $F$ has main effects plus pairwise interactions. Let $a_j$ be change $j$'s effect in the parent and $b_{jk}$
the interaction between changes $j$ and $k$. Then $\gamma_p(j) = a_j$ and $-\gamma_c(j^{-1}) = a_j + \sum_{k \ne j}
b_{jk}$. Their average summed over $S$ is $\sum_j a_j + \sum_{j<k} b_{jk} = \Delta F$, exact.

So the two-ended estimate:
- is exact whenever interactions among a branch's changes are at most pairwise; interactions with the unchanged
  background are already inside the $a_j$;
- cancels the both-ways bias $b$.

The parent-only sum misses $\sum_{j<k} b_{jk}$, which is the −204 drift.

**Ridge height** $H(n)$ is the sum of $\widehat{\Delta F}$ along the path from the root to node $n$. Report:
- $H$ at the tips (median and 5–95%) and its relation to depth;
- the comparison with the parent-only sum.

The ridge reading holds if $H$ stays within a few units of the root while the parent-only sum drifts. Phase 2 (§8)
checks the estimate against trellis, where the true $F$ is known.

**Side deliverable:** annotate the actino Auspice tree with `ridge_height`, alongside `cumulative_fitness`, for
exploration in auspice.us.

## 3. Turnover of allowed mutations (panel B)

Take an ancestor $a$ and a descendant $d$ on the same root path. The ancestor's allowed mutations at their shared sites
are

$$
\mathcal{A}(a \mid d) = \{(i, v) : i \text{ shared},\ v \ne a_i,\ \gamma_a(i, v) > -1\},
$$

and the share of them still allowed in the descendant is

$$
R(a, d) = \frac{|\{(i, v) \in \mathcal{A}(a \mid d) : \gamma_d(i, v) > -1\}|}{|\mathcal{A}(a \mid d)|}.
$$

At a shared site both scores are relative to the same residue, so the comparison is fair.

**Null.** In a context-free (additive) model, a site's effects never depend on other sites, so $R = 1$ exactly at
every distance. Everything below 1 is epistasis. The null needs no fitted baseline.

**Design**
- **Sample:** up to 200 tips per main order, plus "other", in a fixed-seed sample. Pair each tip with every ancestor
  on its root path.
- **x-axis:** residue differences, binned 1, 2, 3–4, 5–8, 9–16, 17–32, 33+.
- **Aggregation:** for each tip, the median $R$ within each bin; then the median across tips. 95% intervals come from
  a bootstrap over GTDB families.
- **Half-life:** the residue difference at which the median crosses 0.5, interpolated on log distance. Report "not
  reached" if it never crosses.
- **Threshold-free companion** (note and README only, not the figure): the Spearman correlation of $\gamma_a$ and
  $\gamma_d$ over all $(i, v)$ at shared sites, in the same bins.
- **Held-out:** the same curve for test-split tips.

This is Fontana's curve in numbers: sequence distance on x, landscape similarity on y. Panel A shows the same thing as
a map.

## 4. Landscape space and sequence space (panel A)

This is the "epistatically equivalent genotypes" view: the Rubisco PCA, rebuilt so that it compares landscapes only
where sequences agree.

**Nodes**
- A fixed-seed sample of up to 400 nodes per main order, tips and ancestors.
- Their last-common-ancestor closure is added so the tree can be drawn, as in Rubisco panel A.

**Distances**
- **Landscape distance** is the RMS difference in $\gamma$ over shared sites and alternative residues:
  $D_L(x, y) = \sqrt{\operatorname{mean}_{i\ \text{shared},\, v \ne x_i} (\gamma_x(i, v) - \gamma_y(i, v))^2}$. This
  removes by construction the profile flip at a changed site (the A281S problem).
- **Sequence distance** $D_S(x, y)$ is residue differences divided by the number of columns compared.

**Embedding**
- Embed each distance by classical MDS, which is PCA on the distances.
- Report the share carried by the first two coordinates. Also report any negative-eigenvalue mass: $D_L$ is not
  exactly Euclidean, because the shared sites change from pair to pair.
- Align the sequence layout to the landscape layout by Procrustes (rotation, reflection, one scale), so the toggle
  between them shows real rearrangement rather than an arbitrary turn.

**Statistics**
- The Spearman correlation between $D_S$ and $D_L$ over pairs: how much sequence distance predicts landscape distance.
- The share of variance on the two landscape coordinates explained by order, computed as for Rubisco's "clade
  membership accounts for 75%".
- **Comparison, for the note only:** the Rubisco-style full-profile PCA of the same nodes, to show how much of that
  view's separation was the self-site flip.

**Reading the result.** If landscape distance levels off while sequence distance keeps growing, actino S9 wanders one
large neutral network under a nearly constant set of constraints. If landscape distance keeps growing too, that is
epistatic drift (Park, Metzger & Thornton 2022). §3 says which in numbers; panel A shows it.

## 5. Clade slice (panel C)

### Choosing the cases (laptop, before the GPU session, sequences only)

- **Variable sites.** A clade's variable sites $V$ are the columns where its nodes, tips and ancestors, carry at least
  two residues.
  - Columns where clade nodes differ only by gaps are fixed at the clade ancestor's state.
  - Nodes that carry such gaps are left off the overlay and counted.
- **Slice.** Every combination of the residues observed at $V$, on the clade ancestor's background. Its size is
  $\prod_i n_i$.
- **Rule.** Among clades with slice size at most $2^{15} = 32{,}768$, take the one with the most distinct observed
  sequences.
  - Apply the rule within each of the six main orders to give six cases.
  - The overall winner is the default.
  - No model output enters.
- **Record** in `cases.json`, for each case:
  - the order;
  - the clade ancestor's node;
  - the number of tips and of distinct sequences;
  - $|V|$ and the slice size;
  - the share of the slice that is observed.

Review the cases with the user before the GPU session.

### Scoring (host)

- Forward every slice genotype: at most $6 \times 32{,}768 \approx 197$k sequences, which takes minutes on an H100.
- `scripts/dump_logp.py` gains an `--orfs` mode: a TSV of id and protein sequence, the same `forward_unique`, and the
  same output arrays without the tree columns.
- Output: `s9/data/neutral-network/logp.slice.<case>.npz`.

### Network and fitness

- **Edges** join genotypes that differ at one site of $V$. This is the amino-acid Hamming graph, which is the standard
  for protein landscapes and for Fontana's networks. As a check on that simplification, report the share of edges
  that are single-nucleotide moves under the clade's codons.
- **Fitness.** $F$ comes from the least-squares fit of §1b, anchored at $F(\text{clade ancestor}) = 0$. Report the
  explained share and the median both-ways bias.
- **Epistasis within the slice.** On this complete combinatorial slice, nested least squares give the share of $F$'s
  variance that is additive (site effects), the extra share from pairwise terms, and the rest from higher order. The
  additive part $F_\mathrm{add}$ is the slice's own context-free null.

### Layout (McCandlish 2011)

- **The walk.** Lay out the slice by the weak-mutation substitution process on it. Every edge gets the same mutation
  rate, as in McCandlish's method, so the layout reflects selection alone. The rate from $x$ to $y$ is
  $\phi(F(y) - F(x))$.
- **Why it works.** Because $\phi(\gamma)/\phi(-\gamma) = e^{\gamma}$, this process is reversible with stationary
  distribution $\pi \propto e^{F}$.
- **Coordinates.**
  - Use the right eigenvectors for the two slowest nonzero decay rates of the rate matrix.
  - Scale each by one over the square root of its rate, so distances are in units of expected time.
  - Compute them with sparse `eigsh` on the symmetrized matrix $D_\pi^{1/2} Q D_\pi^{-1/2}$.
  - gpmap-tools (Martí-Gómez et al.) implements the same method. We compute directly with scipy, because ~30k
    genotypes is small.
- **Report** the two relaxation times: how long the slowest barriers in the slice take to cross.
- **Additive layout.** Repeat the layout for $F_\mathrm{add}$, for the toggle in panel C.

### Panel C

- **Points:** genotypes colored by $F$ on the diverging scale, with 0 at the clade ancestor.
- **Observed nodes:** tree nodes are outlined.
- **Tree branches:** drawn as arrows. Single-edge branches are solid; branches with several changes are dashed and
  straight.
- **What to expect:** low-fitness genotypes clump together. Ridges show as connected sheets and separate optima as
  islands.

## 6. Lineage (panel D)

**Lineage per case.** The root-to-tip path to the tip in the case clade whose path carries the most amino-acid
substitutions, with ties broken by name. This is a rule, not a choice based on what happens along the path.

**Layout**
- **Columns:** the nodes along the path, placed by cumulative residue differences from the root, so long branches take
  more room.
- **Rows:** mutations (site, target residue) that are allowed at one or more nodes on the path and not allowed at one
  or more others. These are the ones that turn over.
  - Rows always allowed collapse into a count strip; rows never allowed are omitted.
  - Rows are ordered by the first node where they are allowed, then by column, so mutations opening over time form a
    staircase.
  - If there are more than ~120 rows, show the 120 with the largest swing (max − min $\gamma$ along the path) and
    state the hidden count. The swing does not depend on which substitutions happened.
- **Cells:** $\gamma_n(i, v)$ relative to the node's current residue. The scale is diverging, blue for negative and
  red for positive, and the same as panel C.
  - The current residue is drawn as a dot, as in the Rubisco heatmap.
  - A ring marks where a realized substitution arrives.
- **Top strip:** ridge height $H$ along the path (§2).
- **Clade stretch:** the part of the path inside the case clade is marked so it lines up with panel C.

**What it should show.** Mutations become allowed and then forbidden as the background changes. A substitution takes
one of the allowed moves, and its own reversion may then become forbidden. The ridge height stays level.

## 7. Component: `manuscript/viz/neutral-network/`

**Files**
- `neutral-network.js`, `index.html` and `meta.json`.
- `data/actino.json` for panels A, B and D, plus `data/actino.case-<id>.json` per slice, loaded on demand.
- It imports `../lib/palette.js`, `plot.js`, `steps.js` and `d3.js` directly, so press freeze copies them.

**Layout:** 2×2, as in context-dependence.

| | |
|:--|:--|
| A: tree in landscape space | B: turnover of allowed mutations |
| C: clade slice | D: lineage |

The four views map onto the panels like this:

| View | Panel |
|:--|:--|
| Local | D |
| Middle | C |
| Global | A |
| Fontana | A's toggle and B |

**Steps and options**
- **Row groups** for `opts.panels`: `tree` (A, B) and `clade` (C, D). Letters are hidden in subsets unless
  `letters=true`.
- **`opts.case`** sets the default case. A case selector, like the Rubisco case selector, updates all four panels:
  - A highlights the clade;
  - B draws the case lineage over the tree-wide curve;
  - C shows the slice;
  - D shows the lineage.

**Toggles**
- **Panel A:** landscape space ⟷ sequence space, an animated morph of ~750 ms. The PDF shows landscape space.
- **Panel C:** fitted ⟷ additive part.

**Colors** (per the figure color rules)
- Orders use the categorical set, skipping blue and red, because blue and red carry the diverging $\gamma$ scale in C
  and D. "Other" is null gray.
- The null line at 1 in B is gray `#a2a4a6`.
- $\gamma$ and $F$ share one diverging scale in C and D, negative blue and positive red.

**Text and axes**
- Labels are plain words:
  - "Residue differences from ancestor";
  - "Share of ancestor's allowed mutations still allowed";
  - "Fitness relative to clade ancestor";
  - "Fitness effect γ".
- B's y-axis is linear from 0 to 1.

**Build**
- A shared builder, `scripts/build_neutral_network_figure.py`, takes the dataset as an argument so that trellis can be
  added later, as with entrenchment.
- `press figures` renders the static PNG.
- The manuscript block, caption and paragraph are the user's, on their own commit.

## 8. Trellis (phase 2)

Add trellis as a second dataset of the same component, as `viz/entrenchment` does. The oracle gives the true $F$, so:

- the oracle passes §1 by construction, and the model's scores are tested against it;
- §2's ridge-height estimate is compared with the true $F$ along plateau lineages from the climb set's walks;
- the §3 curve is compared, model against oracle;
- the slice layouts are shown side by side, model and oracle.

Lattice proteins are where protein neutral networks were first mapped (Lipman & Wilbur 1991; Bornberg-Bauer & Chan
1999), so this is the natural check. Not in this pass.

## Code, rules and seams

Work happens on branch `neutral-network`, off main.

| Piece | Where | Machine |
|:--|:--|:--|
| Case selection | `s9/scripts/nn_cases.py` → `cases.json` + `data/neutral-network/slice.<case>.tsv` | laptop |
| Actino dump | existing `model_dump_logp` (`scored: [actino]`), `retrain=false` | host |
| Slice dumps | `scripts/dump_logp.py --orfs`; rule `s9_nn_slice_logp` under `gpu=true` | host |
| Tree analyses (§1a, 2, 3, 4, 6) | `s9/scripts/neutral_network.py tree` → `tree.json` | laptop |
| Slice analyses (§1b, 5) | `s9/scripts/neutral_network.py slice` → `slice.<case>.json` | laptop |
| Self-test | `s9/scripts/neutral_network.py self-test` | laptop |
| Figure data | `scripts/build_neutral_network_figure.py` → `manuscript/viz/neutral-network/data/` | laptop |

**Self-test cases**
- **Planted additive landscape:** $R = 1$, the two-ended estimate is exact, the explained share is 1, and the
  additive variance share is 1.
- **Planted pairwise coupling:** the two-ended estimate is exact, and the parent-only sum is off by exactly
  $\sum b_{jk}$.
- **Planted three-way term:** the two-ended error is reported.
- **Toy landscape with two peaks:** the peaks separate in the McCandlish layout.

**Seams.** Outputs are promoted by hand into `s9/source-data/neutral-network/`, with no producing rule, per house
convention. The rules are `s9_nn_cases`, `s9_nn_slice_logp`, `s9_nn_tree`, `s9_nn_slice` and `s9_nn_fig`, plus a
README section and a dated note when done.

## Order of work and decision points

1. **Cases** (laptop). Review them with the user. *(decision)*
2. **One host session:** the actino dump and the slice dumps, together minutes on an H100.
3. **§1a, the γ check.** Report it and decide with the user how to proceed. *(decision)*
4. **Tree analyses:** §2 ridge height, §3 turnover, §4 embeddings, §6 lineage matrices.
5. **Slice analyses:** §1b and §5.
6. **Component and builder.** Iterate on the design with the user.
7. **Write-up:** README and note. The manuscript block is the user's.

## Defaults chosen here

| Decision | Default | Alternative |
|:--|:--|:--|
| Allowed rule | $\gamma > -1$ | $\lvert\gamma\rvert < 1$, or soft $\phi(\gamma)$ weights |
| Sites | columns occupied in ≥99% of nodes (128) | all 205 columns |
| Pairs in B | ancestor–descendant on root paths | all pairs |
| Embedding in A | classical MDS of shared-site distance | Rubisco full-profile PCA |
| Edges in C | amino-acid Hamming graph | genetic-code edges |
| Mutation in C's layout | uniform | Pinion's μ (not reversible; would need symmetrizing) |
| Slice cap | $2^{15}$ genotypes | larger, on the host |
| Cases | one per main order (six) | one |
| Rows in D | turnover rows, capped at ~120 by swing | all |

## Literature

- **Neutral networks.**
  - Schuster, Fontana, Stadler & Hofacker 1994, *From sequences to shapes and back*.
  - Huynen, Stadler & Fontana 1996, *Smoothness within ruggedness*.
  - Reidys, Stadler & Schuster 1997, the percolation threshold.
  - Fontana & Schuster 1998, *Continuity in evolution*.
- **Robustness.**
  - van Nimwegen, Crutchfield & Huynen 1999, *Neutral evolution of mutational robustness*.
  - Wagner 2008, *Robustness and evolvability: a paradox resolved*.
- **Lattice-protein networks.**
  - Lipman & Wilbur 1991.
  - Bornberg-Bauer & Chan 1999.
- **Visualization.**
  - McCandlish 2011, *Visualizing fitness landscapes*.
  - Zhou & McCandlish 2020.
  - Martí-Gómez, Zhou, Chen, Kinney & McCandlish, gpmap-tools.
- **Epistasis under purifying selection.**
  - Pollock, Thiltgen & Goldstein 2012, the evolutionary Stokes shift.
  - Shah, McCandlish & Plotkin 2015, contingency and entrenchment.
  - Starr et al. 2018, Hsp90.
  - Park, Metzger & Thornton 2022, epistatic drift.
- **Sequence space.**
  - Povolotskaya & Kondrashov 2010.
  - Breen et al. 2012.
- **Stationary distribution under weak mutation:** Sella & Hirsh 2005 (in the .bib as `sella2005application`).
