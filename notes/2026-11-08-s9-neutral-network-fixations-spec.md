# S9 neutral network: what one fixation does to the landscape

The third design of the neutral-network figure, after the
[trajectories spec](2026-11-08-s9-neutral-network-trajectories-spec.md). It replaces the "through time" curves with
per-fixation distributions on single-substitution branches, the best-reconstructed part of the tree. It digs into
the distribution of fitness effects of S9's realized substitutions (panel C of the S9 fitness-effects figure): what
each fixation does to the fitness effects of the mutations around it.

## Why

- **Cleaner units.** A single-substitution branch is the cleanest unit the tree offers. Parent and child differ by
  one residue, so any change in the landscape is that fixation's doing.
- **The long-branch problem.** The trajectory analysis showed the set-size drift comes from branches carrying many
  substitutions.
- **Rate, not trajectory.** Per substitution, closings and openings balance (0.92 against 0.95 of about 50
  allowed). The per-fixation view states that directly instead of integrating it over a trajectory.
- **The new result.** Deleterious fixations open more mutations than they close, and beneficial ones close more
  than they open.

The trajectory analysis and its panels leave HEAD (still in git history); its headline goes into the README and
the note as a sentence.

## Definitions

These carry over from the earlier specs:
- **γ.** $\gamma_n(i, v) = \kappa(\log p_n(v \mid i) - \log p_n(r \mid i))$ at node n carrying residue r at
  column i, from the per-node dump of the actino tree.
- **Allowed.** A mutation is allowed when γ > −1.
- **Columns.** The 128 confident columns.
- **Eligible nodes.** Nodes carrying residues at 95% or more of those columns.

**A fixation** is an eligible single-substitution branch: parent and child both eligible, exactly one column where
both carry a residue and the residues differ (column j, r → s), and no gap change.
- **Confident fixations** add the Rubisco rule: at least 80% of descendant tips carry s at j, at least 80% of
  sister tips carry r, and branch support is at least 0.8 where recorded.
- **The fixation's effect** is $\gamma_p(j, s)$: its fitness effect in the parent's background when it arose, the
  quantity whose distribution is the realized DFE. The two-ended estimate $\tfrac12[\gamma_p(j,s) - \gamma_c(j,r)]$
  is a robustness check.
- **Unchanged sites** are the confident columns other than j where both nodes carry a residue. At each, compare the
  19 alternatives before and after:
  - $\Delta\gamma = \gamma_c(i, v) - \gamma_p(i, v)$;
  - **closed:** allowed in the parent, not in the child;
  - **opened:** the reverse.
- **Site shift** is the RMS of Δγ over a site's 19 alternatives.

## Distances

- **Sequence.** The number of residues between site i and the fixation along the parent's protein.
- **Structure.** The minimum heavy-atom distance between the two residues within S9 (chain k) of the
  *Mycobacterium smegmatis* 70S ribosome, PDB 8FR8 (2.76 Å). It is pinned like Rubisco's 8RUC.
  - Structure residues map to alignment columns through the *M. smegmatis* MC2 155 tip (GCF_000015005), whose
    protein contains the 126 resolved residues exactly; the run fails otherwise.
  - Columns outside the resolved core have no structure distance.
  - Only distances within S9 count. Contacts through rRNA or other proteins do not.

## Analyses and panels (one row of three)

**A. Closings and openings per fixation.**
- **Picture:** a grid of fixations by the number of mutations closed (0 to 5+) and opened (0 to 5+).
- **Summary:** mean closed and opened with family-bootstrap intervals, the share of fixations that change nothing,
  and the correlation of closings with openings.
- **Reading:** balance appears as symmetry about the diagonal.

**B. Where fitness effects shift: sequence against structure.**
- **Picture:** mean site shift at the k-th nearest unchanged site (k = 1 to 30), ranked once by sequence distance
  and once by structural distance, on one axis.
- **Fair comparison:** both rankings use the same fixations (site mapped in the structure) and the same candidate
  sites (mapped columns). Ties in sequence distance are broken by column order.
- **Null:** the same curve ranked by distance to a random other mapped column instead of the fixation's site.
- **Summaries:**
  - the share of all shift (sum of squared Δγ) carried by the 10 nearest sites by each ranking, against the null;
  - the share at structural contacts under 5 Å that are more than 3 residues apart in sequence, against the null.
- **In the seam only:** shift against sequence distance (1, 2, 3–4, 5–8, 9–16, 17–32, 33–64, 65+ residues) and
  against structural distance (2 Å bins), each with its null.

**C. Closings and openings by the fixation's effect.**
- **Picture:** mean closed and opened per fixation in five bins of $\gamma_p(j, s)$: < −2, −2 to −0.5, −0.5 to 0.5,
  0.5 to 2, and > 2. Each bin shows its number of fixations, family-bootstrap intervals, and net (opened − closed).
- **Robustness (seam):** the same by the two-ended estimate.

**Uncertainty.** 95% intervals come from resampling GTDB families, where a fixation's family is the majority
family of the child's descendant tips (a tip without a GTDB match is its own family). The γ check on
single-residue branches stays as a reported number.

## Which set is primary

Compute everything for both sets: all eligible fixations (about 3,100) and confident ones (about 1,700).
All-eligible becomes primary, with less noise, if it does not change the findings: each confident estimate in A
and C, and the locality shares in B, falls within the all-eligible interval or the two intervals overlap. Both sets
go in the seam.

## Workflow

- **Script.** `s9/scripts/neutral_network.py`, with subcommands `run` and `self-test`.
- **Rules.** `s9_fetch_structure` (pinned 8FR8 mmCIF), `s9_nn_run` (laptop, seconds) writing
  `fixations.json`, promoted by hand to `s9/source-data/neutral-network/` in place of `trajectories.json`, and
  `s9_nn_fig`.
- **Self-tests.**
  - An additive landscape shifts nothing.
  - Planted local coupling shows up in the nearest ranks.
  - The structure mapping round-trips.
  - Closed and opened counts on a planted case.
- **Figure.** `manuscript/viz/neutral-network/`, rewritten as one row of three panels (group `fixations`). The
  manuscript caption, README section and run note are updated.

## Refinements after the first render (same day)

Asked for by the user once the figure was up:

1. **Panel A as two histogram lines.** The share of fixations that close k mutations and that open k (k = 0 to
   8+). The grid hid the distribution; two lines that coincide show the balance directly.
2. **Colors for opened and closed from the palette.** Two new roles, `OPENED` = teal `#83c2b5` (stroke companion
   `#5e9c90`) and `CLOSED` = mauve `#975a74`. Both come from the palette path (`categorical(seed, 1024)` entries 224
   and 960, hue 180 and 353), where neither hue carries a role or a categorical meaning. The pair stays separable
   under simulated deuteranopia, protanopia and tritanopia (OKLab ΔE 0.22–0.28). Rust (hue 41) was the alternative,
   but it sits 10° from the red highlight role.
3. **A finer panel C.** Unit bins of the fixation's effect with open tails beyond ±3, eight bins of 250–599
   fixations. Each sits at its bin's median effect on a numeric γ axis, with dotted lines at ±1 as in the DFE figure.
   The primary-set rule now runs 14 checks (all pass).
4. **A Measure toggle.** "Open / closed" (the default and the static export) or "Mean γ", for all three panels.
   - **A.** The distribution of each fixation's mean change in γ over every mutation at its unchanged sites.
   - **B.** The flips per site (the counts) or the RMS shift (γ).
   - **C.** The mean change in γ in the sliding window.

   B's flips add three shares to the primary-set rule, for 17 checks (all pass). The run note has the findings.
