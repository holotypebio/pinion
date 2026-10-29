# Trellis entrenchment (2026-10-29)

The rbcL entrenchment analysis (`rubisco/scripts/entrenchment.py`) found little entrenchment in Rubisco: the
reversion share of the next change at a site falls with divergence across substitutions but not within one, and
the model's forward and reverse γ are both positive on 81% of single-amino-acid branches, which reads as sites
toggling between two states. This note repeats the design on the trellis lattice proteins, where the answer can
be checked against the truth: every protein's fitness comes from the fold oracle, the sequences are simulated (no
reconstruction error), and the next-substitution law is exact. It is a positive control for the rubisco test: when
entrenchment is there, does the test see it, and does the model? The final design and the reproduce commands are
in `trellis/README.md` (*The entrenchment figure*); the figure component is shared with rubisco
(`viz/entrenchment/`).

## Decisions (user, 2026-10-29)

- **Data:** the climb eval set's 800 whole walks (`eval/climb.npz`: 8 walks × 50 matched training ligands, the
  *held-out trajectory* arm; 8 × 50 held-out ligands, the *held-out ligand* arm). No new simulation; every frame's
  162 one-nucleotide neighbours are already folded. The held-out clade arm is not used: the climb set samples tree
  branches per step, not whole lineages.
- **Phase:** a toggle, *plateau* (arrival at step 31+, the climb figure's plateau range; the default) and *climb*
  (steps 1–30). Pooling would let the climb's global fitness rise dominate every curve.
- **Statistic:** rates are the **median** over substitutions, in both datasets. The oracle's log-rate changes are
  heavy-tailed (some reversions become effectively lethal), so means follow a few cases. Rubisco's rate panels
  switched from means to medians at the same time; shares stay means.
- **Figure:** one `viz/entrenchment/` component with `data/rubisco.json` and `data/trellis.json`, on the
  `rubisco-entrenchment` branch; the trellis files stay separable for their own commit.

## Design

Each nonsynonymous walk step t ≤ 99 is a focal substitution (P = F_{t−1} → C = F_t, site i, a → b). Descendants
are the later frames up to the next amino-acid change at i; ancestors are the earlier frames before P that still
carry a; divergence k counts the other 17 sites that differ from C (or P). Every quantity is computed for the oracle
(log φ(γ) = log Ne·P_fix(Δg), μ = the ligand's q) and for the model (γ = κ·Δlogp at the amino-acid level, μ from
its μ head; seed mean of the three λ\* fine-tunes). Differences from rubisco:

- **No within-substitution pairing.** A walk is one lineage, so a substitution has at most one next change.
  Current versus frozen-at-arrival on the same events does that job, and the oracle's version is exact.
- **No context-free model.** The oracle is the reference; the share panel keeps mutation-only.
- **Codon-free selection terms.** The analysis reads a protein's fitness wherever the definitions need it, not only
  at one-nucleotide neighbours of the frame: 142,367 mutants beyond the climb set's folds (3.9% of what it reads),
  plus the 31,889 distinct walk proteins and 2,000 neighbour checks.

## Pilots (read-only, while planning; scratchpad, seed-mean γ, one-nucleotide-reachable cases only)

On the 32,214 nonsynonymous walk steps:

1. **Forward vs reverse.** The oracle's Δg forward + reverse is exactly 0. The trellis model does not repeat
   rubisco's pattern: on the plateau both are positive on 0–1% of steps (forward median −0.30, reverse −1.96,
   correlation −0.74); during the climb on 14–15%. Rubisco's 81% is not a generic property of next-step models,
   and this model's own bias runs the other way (it favours the residue a sequence carries).
2. **Descendants, plateau** (median log-rate change at 1 / 2 / 3–4 / 5–8 / 9+ differences): oracle reversion −0.07
   / −0.34 / −0.96 / −1.67 / −2.28, with a heavy tail (q10 −36 at 5–8; mean −11.6); about half specific to the
   reversion (reversion − onward −0.05 / −0.21 / −0.41 / −0.94 / −1.63); strongest for beneficial arrivals, small
   for the 15% fixed while deleterious. Model −0.04 / −0.11 / −0.25 / −0.60 / −1.02.
3. **Ancestors, plateau** (contingency): the oracle's a→b in older ancestors −0.03 / −0.16 / −0.40 / −1.06 /
   −2.92; the model about 0.
4. **Reversion share, plateau** (ligand-cluster 95% CI): observed 0.41 → 0.41 (1–2) → 0.36 (3–4) → 0.35 (5+),
   matching the oracle's current expectation; the oracle frozen at arrival flat at ~0.43. Current − frozen, oracle
   −0.017 [−0.025, −0.011], −0.038 [−0.054, −0.024], −0.058 [−0.085, −0.033]; model −0.006, −0.020, −0.028.
5. **Climb arrivals:** every rate falls as fitness rises (oracle reversion −7.8 at k = 1); the share is low (0.04)
   and rises with k.

## Run (2026-10-29, laptop)

- **Folds** (`entrenchment.py folds`, 8 cores): 175,333 proteins over 100 ligands in 19 min. My planning estimate (14 ms
  per fold) had timed numba's threads across all cores; one core takes ~85 ms. Each ligand's conformation DB is
  ~250 MB, so each task clears its cache.
- **Scores** (`entrenchment.py score`, CPU): 49–67 s per model. manifold is not installed on the laptop; the score
  ran with `PYTHONPATH=../manifold/src` (the checkout is at the pinned 0248110).
- **Summary** (`entrenchment.py run`): 65–70 s, including the median bootstraps. Anchors: the model's γ and
  information gain match the climb scores to 3.1e-4 / 3.0e-4 (κ identical); the oracle's chain 8e-7, neighbour
  checks 1.7e-6, p_true exact.
- **Two fixes after the first run** (same data, numbers otherwise unchanged): per-seed quantities were picked out by
  the substring `_s`, which also matched `oracle_substitution` and `*_specific`, so those had no intervals (now a
  `_s<digits>$` pattern); and the oracle's φ-equivalent γ underflowed to −∞ for 162 strongly deleterious climb-phase
  reversals (now inverted from the log rate). The model-γ histogram widened to −12…8 (0.8% of plateau steps
  outside).

## Results

Plateau arrivals, both arms pooled; the full tables are in `trellis/README.md` (*Entrenchment results*).

- **Entrenchment, confirmed by the oracle.** Median reversion change −0.04 / −0.17 / −0.40 / −0.86 / −1.46 at 1 / 2
  / 3–4 / 5–8 / 9+ differences, nearly all reversion-specific (onward −0.00 … −0.07 through 5–8). The pilot's
  pooled-frame medians (−1.67 at 5–8) were larger: a substitution's later frames dominated the pool.
- **Contingency.** The substitution in older ancestors −0.02 / −0.10 / −0.32 / −1.13 / −5.24; specific to it beyond
  the site's other alternatives −0.00 / −0.03 / −0.09 / −0.41 / −2.85.
- **The share test detects it.** Observed 0.41 → 0.34 at 5–8 (0.30 at 9+), matching the oracle's current expectation
  in every bin; the oracle frozen at arrival stays 0.39–0.42; current − frozen −0.015 / −0.020 / −0.041 / −0.055 /
  −0.064, every interval below 0. In rubisco the frozen expectation fell with divergence too, so the decline there
  was which substitutions persist; here it is the lineage's own background.
- **The model.** Reversion −0.04 / −0.09 / −0.19 / −0.41 / −0.84, but mostly generic (onward −0.29 at 5–8; specific
  −0.12 vs the oracle's −0.56). Share gap about 40% of the oracle's (−0.022 at 5–8). In ancestors it reads older
  backgrounds as more open to every change (alternatives +0.32 at 5–8) while keeping some specific contingency (−0.24
  vs −0.41).
- **Forward vs reverse.** Model both > 0 on 0.5% of plateau steps and 15% of climb steps (rubisco 81%); plateau
  medians forward −0.29, reverse −1.99. The oracle's Δg is exactly antisymmetric (max |sum| 0).
- **Climb arrivals.** The oracle's reversion falls over the first few differences (−1.05 at 2), then turns positive
  at 9+ (+2.1, onward +0.29): many early adaptive residues lose their standing once the lineage has climbed
  (senescence in the sense of Stolyarova et al. 2020). The share rises with divergence (0.04 → 0.15) and current
  sits above frozen at 9+ (+0.025). The model's reversion keeps falling (−2.0 at 9+).

## The rubisco contrast

The rubisco rate panels switched to medians in the same change (rerun 2026-10-29, ~2.5 min; shares unchanged). The
descendant reversion medians are small there (−0.03 at 9–16, −0.17 at 33+ of 475 sites; means −0.10, −0.25), the
onward rate rises slightly (+0.03, +0.14), and the ancestors' own substitution falls (−0.85 at 17–32, −2.18 at 33+;
alternatives −0.46, −0.90). Reading the two together:

- the share test that finds no within-lineage change in rbcL does find one in lattice proteins, so its rbcL null is
  informative, within the divergence it covers;
- the divergence ranges differ: rbcL's bins reach 33+ of 475 sites (~7%), where lattice entrenchment is still small
  (1 of 17 sites is 6%: share gap −0.015);
- the lattice model has no forward/reverse asymmetry, so rbcL's 81% is not a generic property of a next-step model
  trained this way. Whether it is rbcL biology (toggling sites) or an ESM-C-specific bias stays open; the observed
  rbcL reversion share (0.80, above even the model's 0.71) favours biology, with the reconstruction-error caveat.

## Caveats

- Walks are single lineages: no tree, no branching descendants, one next change per substitution.
- The plateau is still climbing slowly (the climb figure's plateau dN/dS is ~0.16 with mean oracle γ ~4.5), so part
  of any decline is the protein getting fitter. The onward and alternatives lines measure that generic part.
- The model's mutation weights are its own μ head; the oracle's are the true q. The share compares each within
  itself, so the μ difference does not enter current − frozen.
