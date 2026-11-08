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
