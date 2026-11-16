# S9 neutral network: the run

The [spec](2026-11-08-s9-neutral-network-spec.md) was written the same morning. This note records what was run, what
the two decision points showed, where the run departs from the spec and why, and what the results say. The final
workflow and results are in [the S9 README](../s9/README.md#neutral-network-actino).

## Setup

- **Host.** One A100-SXM4 40 GB (Lambda, `ubuntu@150.136.35.17`), set up as in the H100 runbook: uv, manifold
  at `65c6db7` by `git archive`, a snakemake venv, and inputs by rsync. The host never signed in to AWS.
- **Weights.** The pinned `s9` weights, checked on both ends (sha `b0325c4…`).
- **Pooled corpus.** Snakemake rebuilt it on the host from the per-phylum corpora (a script mtime), and its
  decompressed sha256 matched the laptop's (`a63cd9e9…`).
- **Actino dump.** `model_dump_logp` over the actino tree: 22,885 nodes, 12,117 unique sequences, κ 0.830271.
  It took 3 minutes at the default batch of 24.
- **Slices.** `s9_nn_slice_logp`, six cases and 90,112 genotypes, took 20 minutes. Each slice reproduces the tree
  dump exactly at its clade ancestor (maximum log-probability difference 0).
- **Laptop.** Everything after the forward passes ran here. The full laptop chain (`s9_nn_analyses`) takes about a
  minute.

## Cases (spec §5)

The rule is outcome-blind: the clade with the most distinct tip sequences whose observed residues combine to at
most 2^15 genotypes, applied within each main order.

| Case | Clade | Family | Tips | Distinct tips | Variable sites | Genotypes | Lineage residue changes |
|:--|:--|:--|--:|--:|--:|--:|--:|
| Mycobacteriales (default) | NODE_0007716 | Micromonosporaceae | 29 | 18 | 13 | 16,384 | 217 |
| Coriobacteriales | NODE_0006348 | Eggerthellaceae | 31 | 16 | 13 | 16,384 | 52 |
| Streptomycetales | NODE_0000023 | Streptomycetaceae | 27 | 14 | 10 | 2,048 | 218 |
| Actinomycetales | NODE_0003569 | Micrococcaceae | 23 | 13 | 12 | 18,432 | 301 |
| Streptosporangiales | NODE_0006090 | Streptosporangiaceae | 12 | 10 | 11 | 18,432 | 197 |
| Propionibacteriales | NODE_0005323 | Kribbellaceae | 10 | 9 | 13 | 18,432 | 168 |

- **Indels.** The spec's rule left any node whose gap pattern differs from the clade ancestor's off the slice.
  That dropped 16 of the default clade's nodes, nearly all over a five-residue N-terminal indel polymorphism in
  the clade. A node is now placed by its residues at the variable sites and flagged `indel` when its gaps differ
  elsewhere. Only a node with a gap at a variable site is left off (at most one per case).
- **Taxonomy.** GTDB r226 matches 10,236 of 13,206 actino tips by accession without the version suffix. It is
  pinned in `corpus.pin.yaml` (`gtdb_taxonomy`) and fetched from the GTDB release site.
- **Path length.** Lineage changes are residue changes summed over branches: a root-to-tip path carries about
  215 of them against about 46 net differences. Much of the path is back-and-forth.

## Decision point 1: is γ a landscape? (spec §1)

**Yes, mostly. This is the opposite of Rubisco.**

- **Single-residue branches** (1,869, at a confident column with no gap change):
  - forward and reverse γ are both positive on 19% (Rubisco 81%) and both negative on 10%;
  - the median both-ways bias is +0.21 (confident subset +0.16, held-out −0.09);
  - forward against minus reverse: Pearson 0.52, Spearman 0.56.
  - So the two directions agree in sign and order, with noise of about 1.6 units in the median half difference.
- **Loops on the slices.** One fitness per genotype explains 97.5–99.7% of the antisymmetric halves on all six
  slices. The remainder, flow around loops that no fitness function can produce, is at most 2.5%.

The spec said to use ΔF̂ and F, never raw γ sums, if the bias was large. It is small, but the downstream analyses
use the two-ended and fitted quantities anyway. Shared-site comparisons are unaffected either way.

## Decision point 2: ridge height (spec §2)

The spec expected the two-ended sum to stay level while the parent-only sum drifted. **It does not stay level.**

- **Tip values.** The two-ended H climbs to a median of +113 at the tips (5–95%: +32 to +158) and correlates with
  depth (Spearman 0.54). The residue-level parent-only sum falls to −81.
- **Per branch.** Single-change branches average −0.02 (3,365 branches) and 2–5-change branches −0.22. Branches
  with six or more changes average −2.7 two-ended against −12.2 parent-only. The per-branch mean is −0.52.
- **Weighted by tips.** The per-branch mean is +2.9 when each branch is weighted by its descendant tips. The climb
  sits on a few deep backbone branches shared by 4,000–12,700 tips, each scored as a large gain over its
  reconstructed parent: +17 over three changes, +9 over five, +11 for one single change above 7,663 tips.
- **Local view.** It does not put the deep ancestors below the ridge. The uphill share (γ > 1) is 0.5–0.8% at
  every depth. The allowed share does fall with nesting, from 3.0–3.5% at the deepest internal nodes to 1.3–1.4%
  more than 45 branches down. That fits a model that is sharper where the tree is densely sampled.
- **Within clades.** The two-ended H agrees with the slice fit: Pearson 0.985–0.997 over each case's nodes.
- **The root.** The reconstructed root is 116 residues long and carries residues at only 90% of the confident
  columns. It and 188 truncated tips fall under the 95% coverage rule now applied to every sample.

**Reading.** The estimator works where its assumptions hold (within clades). The deep-tree climb is most likely the
deep reconstructions, scored as improvable by substitutions on the backbone, rather than a real rise in fitness.
The ridge claim rests on single-substitution branches and on the slices, not on summed paths. Accordingly, panel D's
strip shows each branch's two-ended change rather than a cumulative line (a departure from the spec).

## Departures from the spec

- **Panel C.**
  - The slices are 97–99.9% additive, so the McCandlish layout degenerates. The slowest modes are single
    nearly neutral sites flipping, with relaxation time 0.5, the value for a neutral two-state site, and the
    layout is a grid of per-site clusters.
  - The default view is therefore every combination's fitness against its residue differences from the clade
    ancestor, observed nodes and branches on top: the ridge in cross-section.
  - The McCandlish layout stays behind a "Walk layout" switch.
  - The fitted/additive toggle was dropped; the two are indistinguishable at 99.6% additive.
- **Panel D.**
  - Columns are spaced by residue changes, as the spec said. A first version with equal-width columns spent the
    panel on the static clade tail.
  - Rows are ordered by first, then last, node where allowed.
  - The strip shows per-branch changes (decision point 2).
  - The root and truncated nodes are left out.
- **Coverage rule.** Every sample (turnover tips and ancestors, embedding nodes, lineages) requires residues at
  95% or more of the confident columns. The first embedding run failed on a pair of truncated sequences with no
  shared site.
- **Slice solvers.** Direct sparse factorizations of the slice Laplacian and the shift-inverted rate matrix took 6
  minutes per slice: the graphs are near-hypercubes, which fill in badly. Conjugate gradient and plain Lanczos for
  the largest eigenvalues take about a second, with identical results.
- **Auspice `ridge_height` annotation.** Not built. Given decision point 2 it would mostly show the backbone climb.
  The per-node H is in `tree.json` (`node_ridge`) if it is wanted.

## Results (spec §3–§6)

**Turnover.**
- An ancestor's allowed mutations still allowed in a descendant:

  | Residue differences | All tips (1,375 tips, 33–52 families) | Held-out tips (654) |
  |:--|--:|--:|
  | 1 | 97.5% | 98.0% |
  | 2 | 96.0% | 95.2% |
  | 3–4 | 92.9% | 93.1% |
  | 5–8 | 87.5% | 88.0% |
  | 9–16 | 72.9% | 72.2% |
  | 17–32 | 48.2% [32.1, 55.8] | 38.7% |
  | 33+ | 31.8% | 33.0% |

- The half-life is 22 residue differences (held-out 18).
- The rank correlation of all γ at shared sites goes 0.999 → 0.85 over the same bins. The bulk of the landscape
  holds while its nearly neutral edge, a few percent of all mutations, turns over.
- In Fontana's terms, the network's boundary moves as the walk moves.

**Landscape space.**
- First two MDS coordinates: 48% and 8% of the landscape distances; 17% and 15% of the sequence distances.
  Negative-eigenvalue mass is 14% and 18%.
- Sequence distance predicts shared-site landscape distance only weakly (Spearman 0.35). It predicts the
  Rubisco-style full-profile distance strongly (0.73): most of that view's structure is the self-site flip.
- Landscape distance by residue differences: 0.21, 0.30, 0.44, 0.74, 0.94, 1.69, 2.24 and 2.16 for 1, 2, 3–4, 5–8,
  9–16, 17–32, 33–64 and 65+. It levels off past about 33.
- Order explains 74% of the landscape layout's spread and 91% of the sequence layout's.
- Visually, the orders form separate clusters in sequence space but spread along one shared axis in landscape
  space.

**Slices.**

| Case | Explained by one fitness | Additive | Within barrier | Observed in that set | Observed fitness percentile (median) |
|:--|--:|--:|--:|--:|--:|
| Mycobacteriales | 99.3% | 99.6% | 12.1% | 68% | 91 |
| Coriobacteriales | 99.7% | 99.8% | 67.7% | 87% | 53 |
| Streptomycetales | 99.6% | 99.9% | 4.5% | 31% | 92 |
| Actinomycetales | 98.9% | 99.6% | 41.2% | 93% | 86 |
| Streptosporangiales | 97.5% | 97.0% | 70.3% | 83% | 59 |
| Propionibacteriales | 98.9% | 99.2% | 62.6% | 46% | 35 |

- The set within the drift barrier of the clade ancestor is one connected component in every slice.
- 65–84% of slice edges are single-nucleotide moves under the clade's own codons.
- In three of six clades, observed genotypes sit near the top of the combinations of their own residues. In the
  others, recombining the clade's residues is roughly neutral.

**Lineages.** Along a root-to-tip path (13–55 nodes, 44–164 residue changes), 97–450 mutations change allowed
status. Only 19–35 of the 2,432 possible stay allowed throughout.

## Open questions

- **The deep-backbone climb.** Do sharper reconstructions (joint or sampled ancestors), or scoring deep nodes with
  a held-out model, remove it?
- **Model sharpness.** The allowed share falls with nesting depth. Is that biology (robustness differing across
  the tree) or the model's sharpness where the tree is dense? The held-out turnover curve matches the all-tips
  curve through 9–16 differences and falls lower at 17–32.
- **Larger slices.** Would a slice spanning more divergence (two sister clades, more sites, on the GPU) show the
  epistasis the turnover curve accumulates, and give McCandlish's layout real structure?
- **Trellis (spec §8).** The oracle check for the two-ended estimate and the turnover curve.

## Redesign: divergence-matched trajectories (same day)

**The proposal (user's).** Replace clades with a large collection of lineages: each tip walked back a fixed number
of substitutions. That gives divergence-matched trajectories, and it avoids the deep reconstructions that drove the
ridge-height climb. The figure becomes three panels:
- decay of existing possibilities (the old B);
- emergence of new ones (new);
- one lineage showing both (the old D, with a selector).

Spec: [2026-11-08-s9-neutral-network-trajectories-spec.md](2026-11-08-s9-neutral-network-trajectories-spec.md).

**Prototype findings that shaped it.**
- **The test.** "Newly allowed" equals "closed" exactly when the allowed set keeps its size, so the two curves
  together test equilibrium.
- **First pass.** At 30 substitutions (12,815 trajectories), closing reached 26% but emergence only 7–9%; the set
  shrank to about 0.8.
- **Not reconstruction bias.** At matched depth, reconstruction-only ancestors and tips have the same allowed share
  (for example 2.06% against 2.14%), and the median tip-minus-parent difference is 0.
- **Model sharpness.** Allowed share falls with nesting (3.0% within 15 branches of the root, 1.4% beyond 45).
  Held-out tips run 15–20% above training tips at matched depth (1.93% against 1.60% in the most nested band).
  The model is sharper where it trained and where the tree is dense.
- **Few clean lineages.** At 30 substitutions only 12% of lineages have no indel, and the median longest branch
  carries 12 substitutions. 150 lineages have no indel and no branch over 6.

**User decisions.** Show the set-size drift and explain it, rather than normalizing it away. Drop the
landscape-space and clade-slice panels. X = 40.

**What left HEAD** (still in `da70565`):
- `s9/scripts/nn_cases.py`, the six slice forward passes, `dump_logp.py --orfs` and their rules;
- the seams `cases.json`, `tree.json` and `slice.*.json`;
- the landscape embedding;
- the tree-wide ridge-height sums;
- `ORDER_COLORS`.

The run step (`s9_nn_run`) is laptop-only and takes about 10 s.

**Results** (`trajectories.json`).
- **Trajectories.** 12,750 from 13,065 eligible tips: a median of 11 branches and 43 substitutions, from 882
  starts. 1,249 end at held-out tips.

| Substitutions since start | Still allowed | Newly allowed | Set size | Held-out still allowed | Held-out newly allowed |
|:--|--:|--:|--:|--:|--:|
| 1–2 | 96.6% | 2.8% | 1.00 | 96.7% | 4.2% |
| 9–10 | 87.5% | 8.6% | 0.96 | 87.8% | 9.4% |
| 19–20 | 79.4% | 10.7% | 0.91 | 80.4% | 10.4% |
| 39–40 | 70.9% | 12.7% | 0.84 | 73.5% | 16.2% |

- **One trajectory per start ancestor** (882): 78.4% still allowed and 15.5% new at 39–40, set size 0.96. The
  drift is weakest when each region of the tree counts once.
- **Per substitution, closing and opening balance.** On 3,129 single-substitution branches, 0.92 closed and 0.95
  opened of about 50 allowed; set change +0.03 per branch.
- **The drift sits on long branches.** Set change per branch by substitutions carried: −0.06 (2–3), −0.36 (4–6),
  −1.40 (7–10), −2.86 (11 or more). Opened per substitution falls from 0.95 to 0.36 over the same classes, while
  closed falls only from 0.92 to 0.55. Long branches are where the reconstruction compresses many changes into one
  step, and where the endpoints differ most in nesting.
- **Lineage candidates** (longest branch, nodes seen among tips, counts):

| Lineage | Longest branch | Seen among tips | Closed / opened / both ways | Set |
|:--|--:|--:|:--|:--|
| Actinomycetales · Herbiconiux sp023264895 (default) | 6 | 17% | 8 / 4 / 7 | 35 → 31 |
| Coriobacteriales · Thermophilibacter sp002159535 | 7 | 25% | 5 / 1 / 2 | 15 → 11 |
| Propionibacteriales · Nocardioides sp000015265 | 7 | 6% | 15 / 0 / 4 | 44 → 29 |
| Streptomycetales · Streptomyces paludis | 8 | 10% | 2 / 3 / 3 | 10 → 11 |
| Streptosporangiales · Streptosporangium sp035917995 | 10 | 50% | 1 / 1 / 3 | 12 → 12 |
| Mycobacteriales · Gordonia alkaliphila | 10 | 10% | 0 / 13 / 4 | 8 → 21 |

  Individual lineages range from mostly closing to mostly opening. The balance is a property of the collection.

**Figure details.**
- Panels A and B share 0–100% axes, so B's dashed closed curve is A's curve mirrored.
- B's annotation gives the per-substitution rates and the set size at 40.
- Panel C colors γ on the diverging scale centered on the drift barrier (−1 ± 4), so allowed reads warm and not
  allowed blue. A first version centered on 0 made both states shades of blue.

## Third design: what one fixation does (same day)

**The proposal (user's).** The long-branch drift made the "through time" curves hard to read. So the user asked to
focus on single-substitution branches, the best-reconstructed part of the tree, and show distributions: how many
mutations a fixation opens and closes, and how fitness effects shift. The user frames this as digging into the
realized DFE (panel C of the S9 fitness-effects figure).

**User decisions:**
- test both confident and all eligible fixations, making all eligible primary if it doesn't change the findings;
- panel B as a distance curve with both sequence and structure distance;
- no example-fixation panel, so one row of three panels;
- the trajectory analysis dropped entirely.

Spec: [2026-11-08-s9-neutral-network-fixations-spec.md](2026-11-08-s9-neutral-network-fixations-spec.md).

**Exploration that led here.**
- **Per-fixation balance.** On the 3,129 single-substitution branches, closings and openings balance per fixation.
- **Locality.** Closings and openings sit near the fixed site: 18–21% within 3 columns, against 6% for a random
  column.
- **The fixation's effect.** Deleterious fixations open more and beneficial ones open fewer.
- **Circularity checked.** The two-ended effect uses the child's landscape, so the trend could have been circular.
  It holds with the parent-only γ, with the child-only reverse γ, and on confident branches.

**Structure.**
- **Choice.** *M. smegmatis* 70S (RCSB 8FR8, 2.76 Å) over *M. tuberculosis* 70S (7MSC, 2.97 Å). Both have exact
  matching tips. 8FR8's S9 (chain k) resolves the 126-residue core; 125 confident columns map.
- **Pin.** `structure_8fr8`, trust-on-first-use sha `33f7bc75…`.
- **Scope.** Distances are within S9 only.

**Primary set.** All 11 checks pass: A means, C nets and B shares of the confident set (1,667) lie within, or
overlap, the all-eligible intervals. So all eligible fixations (3,129) are primary. Confident intervals are about
1.5× wider in C.

**Results:** see the README. In brief:
- **Counts.** 0.92 closed and 0.95 opened per fixation, and 27% change none.
- **Where.** The 10 nearest sites carry 57% of the shift in 3D against 50% in sequence. 3D beats sequence by 6.8
  points [4.1, 10.5], paired by fixation. Non-local contacts carry 17.5% against 3.4%.
- **By the fixation's effect.** Openings fall from 1.31 for fixations with γ < −2 to 0.64 for γ > 2. Closings stay
  flat at about 0.9.

**Figure.**
- **A:** a grid of closed by opened per fixation, shaded by count, with the diagonal outlined.
- **B:** mean shift at the k-th nearest site, 3D (solid) and sequence (dashed), against the random-site null (dotted).
- **C:** closed (blue) and opened (red) per fixation by effect bin.

A first render failed on Plot's constant `dy`, which isn't a channel: one text mark per line fixed it, the same bug
the context-dependence figure had.

**What left HEAD:** the trajectory analysis (its seam `trajectories.json`, the decay, emergence and lineage panels,
and the lineage candidates). Its headline stays as a sentence in the README.

### Refinements to the third design

- **Panel A** is now two histogram lines, the share of fixations closing and opening k mutations. They are nearly
  identical: 51%, 26%, 12% and 6.5% closing 0–3, against 50%, 26%, 12% and 6.4% opening.
- **Panel C** uses unit bins out to ±3 with open tails, 250–599 fixations per bin. Net change goes +0.47, +0.34,
  +0.21, +0.17, −0.08, −0.01, −0.12 and −0.37. Openings fall from 1.30 to 0.59 while closings stay at 0.83–0.99.
  Deciles and unit bins out to ±4 showed the same trend; ±3 matched the user's suggestion and keeps every bin at 250
  fixations or more.
- **Colors.** New palette roles `OPENED` (teal `#83c2b5`, stroke `#5e9c90`) and `CLOSED` (mauve `#975a74`), from the
  palette path (dense entries 224 and 960). The user asked for two new colors.
- **Palette check bug.** `scripts/palette.py check` had been truncating `ROLE` at a ';' inside a comment ("in
  schematics; the C4 pathway"), so its entries after `highlight` were never compared. The check now strips comments
  first and compares all 20 constants in full.
- **Panel A's expectation.** The user asked whether panel A fits a Poisson. It doesn't: closings and openings are
  overdispersed (variance/mean 1.92), with too many zeros and too thin a tail; χ² is 2,579 on 5 df over the 6,258
  pooled counts.
  - A geometric at the pooled mean (0.93) fits closely, χ² 11.2. Observed shares for 0–4 mutations are 0.509,
    0.260, 0.117, 0.065, 0.026, against 0.517, 0.250, 0.121, 0.058, 0.028 for the geometric.
  - A negative binomial with its shape free lands on 1.07 and improves on it by only 1.2 log-likelihood units.
  - The figure draws the geometric dashed gray beneath the two histogram lines. The legend carries each line's
    mean, as the fitness-effects figure's legends do.
- **Panel C as a sliding window** (the user's suggestion). The window is 1 wide in γ, with centers from −3 to +3 in
  steps of 0.1, and holds 199–500 fixations. Openings run from 1.35 at −3 through 0.97 at 0 to 0.76 at +3, while
  closings stay near 0.9. The unit bins stay in the seam and README, and the primary-set checks still use them.
  - The family-bootstrap bands of the two series overlap more than the binned net intervals suggest. Each band
    carries the between-family variation in overall turnover, which the paired net (opened − closed, +0.47
    [+0.26, +0.68] below −3) cancels.
- **Panel C as the net** (the user's suggestion). The panel now shows opened − closed in the sliding window, with
  a paired family-bootstrap band.
  - Shading is teal above zero (fixations open more than they close) and mauve below, so the opened/closed colors
    carry over.
  - The net is +0.49 [+0.20, +0.92] at −3 and +0.11 at 0, first turns negative just above 0, and reaches −0.24
    [−0.51, +0.02] at +3.
  - The upper tail is noisier in a window of width 1 than in the open bin above +3 (n = 599, −0.37 [−0.58, −0.18]).
- **Measure toggle: open / closed against mean γ** (the user's idea, 2026-11-08). The question was whether a fixation
  also nudges γ across the ~50 available mutations, beyond flipping about one in and one out.
  - **The ~50 available mutations.** Selected without regression-to-the-mean bias (near the barrier on average
    across parent and child), their mean γ barely moves: +0.001 per fixation (sd 0.046), and only ±0.007 between
    deleterious and beneficial fixations. Selecting them in the parent biases the mean change to −0.005; selecting
    them in the child biases it to +0.007. This was exploration, not in the seam.
  - **All mutations.** Over all ~2,400 mutations at the unchanged sites, the mean change in γ tracks the fixation's
    effect (Spearman −0.46): +0.082 below −3 down to −0.040 above +3. It is protein-wide (−0.44 using only sites more
    than 10 residues away) and sits in the strongly deleterious bulk (parent γ < −5).
  - **Panel C's net, split by distance.** Most of it is that protein-wide shift pushing mutations near the barrier
    across it: near / mid / far net +0.09 / +0.06 / +0.32 below −3, and −0.01 / −0.03 / −0.34 above +3. Local
    compensation within 3 residues is the smaller part.
  - **Two readings.** Global epistasis (Fisher's geometric model) and the model's sharpness responding to how
    typical a sequence is both fit; this data can't separate them. The README says so.
  - **What was built.** A "Measure:" segmented control above the panels (`role=radiogroup`, so press strips it from
    the static export, which shows the counts), styled like the fitness-effects Model toggle. It switches A to the
    distribution of each fixation's mean change in γ (bars teal above 0, mauve below) and C to the mean change in γ
    in the sliding window. B is unchanged.
  - **RNG side effect.** The new bootstrap draws shifted later random draws, so a few intervals and the random-site
    share in B moved slightly (6% to 7%). The README was regenerated from the seam.
- **Panel B joins the toggle** (the user's question, 2026-11-08: B was already continuous). In the open / closed mode
  B now shows the mean number of mutations flipped (closed or opened) at the k-th nearest unchanged site, ranked by
  3D and by sequence distance against a random site; the Mean γ mode keeps the RMS shift. The seam's B carries both
  views (`b.shift`, `b.flips`), each with curves and shares, and the primary-set rule adds the three flip shares
  (17 checks, all pass).
  - **Flips are local, but 3D and sequence tie.** The 1,806 fixations at resolved sites flip 2.2 mutations each
    there. The 10 nearest take 40% [38, 42] by 3D and 39% [36, 43] by sequence, 7% at random; paired, +0.9 points
    [−1.0, +3.5]. Non-local contacts take 13.6% (null 3.2%), sites within 3 residues 27% (null 4.7%).
  - **The curve.** It is jagged: ranks 1–2 are the two chain neighbours in both rankings (1.3 Å, the peptide bond),
    and the 3D curve bumps at rank 7 in both views.
  - **Why the rulers disagree** (a one-off check, not in the seam). It is the weighting, not where things happen.
    Shares at the 10 nearest, 3D against sequence:

    | Weight | 3D | Sequence | Difference |
    |:--|--:|--:|--:|
    | Squared shift (the seam's) | 56.6% | 49.8% | +6.8 |
    | Plain RMS shift | 27.6% | 26.9% | +0.6 |
    | Flips | 40.3% | 39.4% | +0.9 |
    | Sites with RMS shift > 0.8 | 69.7% | 58.6% | +11.1 |

    Flips per unit RMS shift are the same at sequence neighbours within 3 residues (0.27) and at non-local contacts
    (0.28); those sites average RMS shifts of 0.38 and 0.25 and flips of 0.10 and 0.07. The squared shift's 3D edge
    comes from a few very large shifts at contacts. Flips scale like the plain shift, so they tie.
  - **Figure.** B's y axis reads "Mutations closed or opened per site" in the counts mode and its note gives the
    flip shares. B's left margin is now 58 px in both modes, since the 0.15-style tick labels crowded the label.
  - **RNG side effect again.** The flip bootstraps come after B's shift draws, so A and B's shift numbers on all
    fixations are unchanged. C's intervals and the confident set's moved in the second decimal, and the README was
    regenerated from the seam.
