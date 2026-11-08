# S9 neutral network: divergence-matched trajectories

A redesign of the [first neutral-network figure](2026-11-08-s9-neutral-network-spec.md), after its
[run](2026-11-08-s9-neutral-network.md). Clades and slices are replaced by a large collection of lineages, one per
tip, each walked back the same number of substitutions. The figure is three panels:
- the decay of existing possibilities;
- the emergence of new ones;
- one lineage showing both at once.

Together they show a ridge that winds: the walk stays on it while the set of nearly neutral mutations around it
turns over.

## Why the redesign

- **Deep reconstructions.** Pairing tips with every ancestor back to the root mixed in the deep backbone, whose
  reconstructed nodes the model scores oddly. Walking back a fixed number of substitutions keeps every ancestor
  close to its tip: a median of 9 branches back at 30 substitutions.
- **Equal weight.** Every lineage spans the same divergence and counts once.
- **No opening curve.** The first figure measured only how existing possibilities decay. Comparing decay with
  emergence is what shows an equilibrium.
- **Panels without a clear message.** The clade slices (nearly additive within a clade) and the landscape
  embedding go. Their results stay in the run note, and their code stays in git history at `da70565`.

## Definitions

These carry over from the first spec:
- **γ.** At node n carrying residue r at alignment column i, $\gamma_n(i, v) = \kappa(\log p_n(v \mid i) - \log
  p_n(r \mid i))$ for every alternative v, from the per-node dump of the actino tree (`logp.actino.npz`).
- **Allowed.** A mutation is allowed when γ > −1.
- **Columns.** The 128 confident columns, occupied in at least 99% of nodes.
- **Eligible nodes.** Nodes that carry residues at 95% or more of those columns.

**Substitutions.** A branch's substitutions are the columns where parent and child both carry a residue and the
residues differ. Gap changes are not counted.

**Trajectory.** For each eligible tip:
1. Walk toward the root, summing the substitutions on each branch.
2. Stop at the first ancestor where the sum reaches X = 40. That ancestor is the trajectory's start.
3. Keep the trajectory only if every node on it is eligible.

Each node n on the trajectory has a position x(n), the substitutions from the start to n. A trajectory spans 40 or
slightly more, because the last branch can overshoot.

**Closed, opened and set size.** Compare the start a with a later node n at their shared sites: the confident
columns where a and n carry the same residue, so both γ's are relative to the same residue. Let $A_a$ and $A_n$ be
the allowed alternatives at those sites.
- **Still allowed** $= |A_a \cap A_n| / |A_a|$, the decay of existing possibilities. Closed is 1 − still allowed.
- **Newly allowed** $= |A_n \setminus A_a| / |A_n|$, the emergence of new possibilities.
- **Set size** $= |A_n| / |A_a|$.

If the allowed set keeps its size, the newly allowed share equals the closed share exactly. So the gap between
them is the drift in set size: an equilibrium that holds per substitution can still drift in total.

## Analyses

### 1. Decay and emergence along trajectories (panels A and B)

- **Bins.** x in bins of two substitutions (1–2, 3–4, …, 39–40). Points beyond 40, from the overshoot of a last
  branch, are dropped.
- **Per trajectory.** Within each bin, a trajectory contributes the mean over its nodes in that bin, so it counts
  once per bin.
- **Across trajectories.** Each bin reports the mean over trajectories of still allowed, newly allowed, closed and
  set size. Means are used because these are shares of a set of about 50 mutations: the median of such shares is
  jumpy and often 0 at small x.
- **Uncertainty.** 95% intervals from a bootstrap over the tips' GTDB families. Tips without a GTDB match count as
  their own family.
- **Held-out.** The same curves for trajectories ending at held-out tips.
- **Robustness (note only).** One trajectory per start ancestor, keeping the tip that comes first in the tree's
  preorder.

### 2. Rates per substitution

On every eligible single-substitution branch (no gap change), count the allowed mutations at shared sites that
close and that open, and the size of the parent's allowed set. Report mean closed and opened per substitution,
the per-branch drift in set size, and the same for held-out branches. These are the equilibrium numbers that
panel B's annotation reports.

### 3. γ check (kept from the first run)

On single-residue branches, forward γ against reverse γ: the share where both are positive, the median both-ways
bias and the correlation. This supports reading γ > −1 as "allowed" on one fitness scale. It is reported, not
plotted.

### 4. Lineages (panel C)

**Choosing candidates**, one per main GTDB order. The rule uses only the reconstruction, never the γ's:
- the trajectory has no gap change on any branch;
- the lowest maximum substitutions on any one branch;
- then the largest share of trajectory nodes whose sequence is identical to some sampled tip;
- then the tip name.

The default is the overall best candidate by the same ranking. Each candidate is labeled by order and the tip's
GTDB species.

**Rows** are mutations (column, residue) at columns whose residue is unchanged along the whole lineage, in three
blocks:
- **Closed:** allowed at the start, not allowed at the end.
- **Opened:** not allowed at the start, allowed at the end.
- **Transient:** the same status at both ends, but it changes in between.

Within a block, rows are ordered by the node of their first change. Mutations allowed throughout are counted, not
drawn.

**Layout.**
- **Columns** are the lineage's nodes, placed by substitutions since the start. A node holds until the next node
  arrives.
- **Cells** show γ on the diverging blue–red scale, clamped at ±5.
- **Strip.** Above the heatmap, each branch's two-ended fitness change, $\tfrac12\sum_j[\gamma_p(j, c_j) -
  \gamma_c(j, p_j)]$, as a bar spanning its substitutions.

**Summary line:** substitutions, the closed, opened and transient counts, and the set size at the end relative to
the start.

## Figure: `manuscript/viz/neutral-network/`

The component keeps its name and is rewritten for three panels.

**Panel A, decay.**
- y is the share of the start's allowed mutations still allowed, linear from 0 to 100%.
- x is substitutions since the start, 0–40.
- All trajectories in blue with the bootstrap band, held-out in yellow, and the selected lineage as a thin ink line.

**Panel B, emergence.**
- y is the share of the current allowed mutations that are newly allowed, on the same axes as A.
- A dashed gray line marks the closed share (1 − A's curve): what emergence would equal if the set kept its size.
- The gap between them is the set-size drift. An annotation gives the set size at 40 substitutions and the rates
  per substitution.

**Panel C, lineage.** The dropdown of candidates sits in its header, and the panel spans the full width of the
second row.

**Steps.** Row groups for `panels` are `curves` (A, B) and `lineage` (C).

**Colors and text.**
- Colors follow the figure rules: blue for all trajectories, yellow held-out, gray for the constant-size reference,
  and the diverging scale for γ.
- `ORDER_COLORS` is no longer needed and leaves both palette files.
- Text is in plain words, such as "Substitutions since the start of the lineage", "Start's allowed mutations still
  allowed" and "Allowed mutations that are new".

## Workflow

- **Laptop only.** The actino per-node pass is the only GPU input, made by the model stage's `model_dump_logp`.
  The slice forward passes, `nn_cases.py`, the `--orfs` mode of `dump_logp.py` and their rules leave HEAD.
- **Script.** `s9/scripts/neutral_network.py`, with subcommands `run` and `self-test`, writes one seam,
  `s9/source-data/neutral-network/trajectories.json`, which is promoted by hand. The old seams
  (`cases.json`, `tree.json`, `slice.*.json`) are removed.
- **Rules.** `s9_nn_run` (laptop) and `s9_nn_fig` (from the promoted seam). The taxonomy fetch stays.

**Self-tests.**
- An additive landscape closes and opens nothing.
- A turnover that keeps the set size gives newly allowed equal to closed.
- Trajectory construction on a toy tree stops at the first ancestor reaching X.
- Lineage rows fall into the right blocks.
- The two-ended estimate keeps its existing tests.

**Write-ups.** A section in the run note records the redesign and the superseded pieces with their commit. The
README section and the manuscript caption are rewritten for the new figure.

## Decisions taken

- Set-size drift is shown and explained, not normalized away.
- The landscape embedding and clade-slice panels are dropped.
- X = 40 substitutions.
