# A context-free baseline in the antiGen benchmark (2026-11-18)

Lab note for the `context_free` arm of [the benchmark](../benchmark/README.md). The workflow and final numbers are in
the README; this records why the arm exists, the choices behind it, and what the runs showed.

## Why

Feedback on the manuscript suggested widening the comparison with simple statistical baselines. The suggestion
came from a group that found such baselines can come close to a transformer on top-10% recall when data are
limited. Their family factors a substitution's probability into where it happens and what it becomes:
- P(mutation at site i), counted from the phylogeny;
- times P(j → j′), from a max-likelihood fit, BLOSUM, a codon-distance table, HKY, or learned mixtures of these;
- extended with mixtures with the raw or deduplicated PSSM.

The user wanted one non-epistatic, non-transformer baseline in `tbl:model-comparison`, not a family of them.

**The choice.** The paper already has one: the context-free model of the rubisco context-dependence analysis
(`rubisco/scripts/context_gain.py`). It is the classical mutation–selection model. Each alignment column has one
amino-acid fitness profile β_i(v), fit by likelihood on the training substitutions, combined with the mutation
spectrum, the genetic code and Kimura fixation.

How it maps onto the reviewer's family:
- per-site profiles take the PSSM's place, but are fit to substitutions rather than counted from sequences;
- the genetic code and mutation spectrum take the place of the codon-distance and HKY tables;
- one shared j → j′ matrix is subsumed, since every site has its own profile;
- the one thing missing is a free per-site rate. A site's rate follows from its profile: conserved sites are slow
  and sites with near-tied residues fast.

It is also what the Discussion contrasts Pinion with: "classical mutation–selection models [that] give each site a
fixed amino acid fitness profile that is shared across the whole tree".

**Scope.**
- The user proposed rbcL only. I suggested S9 as well: a row in only one protein's block would invite the
  question, and S9 is the data-limited, purifying-selection case where the reviewer's claim should bite hardest.
  The hillside analysis also found S9's landscape nearly additive.
- The spike protein (PROTEIN in the manuscript) was left out.

**The caveat.** The mutation supply μ is the primary's own DNA-only mutation head, a small transformer over the
nucleotide sequence. So selection is context-free and has no transformer, but the arm is not free of neural
networks. That was deliberate in the context-dependence analysis, which isolates what context adds. In the S9 ablation, a uniform mutation spectrum left Pinion's nonsynonymous information gain unchanged (+0.016
nats), so a simple nucleotide model would likely change little here. That check was not run.

## What was built

The work is on branch `benchmark`, after 6c95a84.

- **`benchmark/scripts/score_context_free.py`.** One frame at a time, as antiGen is run. It reuses
  `context_gain.py` for the tree walk, the mutation head, `Pools`, `fit_beta`, `carve_validation` and `eval_nll`.
  - A manifest arm with `beta` loads committed profiles (rbcL). One with `fit` fits them (S9).
  - Rows are scored with manifold's projection: nonsynonymous probabilities summed onto the 19·L grid, then the
    midrank.
  - It writes the raw `rows.json` that antiGen's runs write, carrying the primary's checkpoint, corpus and index
    hashes in place of antiGen's ref and seed.
- **`build_scores.py`.**
  - The per-arm join is now one function, `load_arm`, with provenance checks for context-free runs.
  - A new `--add-arm` mode adds one arm to committed scores on their rows. antiGen's raw runs and the primary's
    scores are not on the laptop, and the full join needs both.
- **`benchmark.smk`.** The new rule `benchmark_context_free` produces the runs. The antiGen rule's arm wildcard now
  excludes the arm.
- **Manifests.** Both list the arm. The S9 manifest pins the GTDB r226 taxonomy by sha256, since its trees carry no
  family labels.
- **Tests.** Seven new ones (48 in all) cover the added arm on the fixture, its provenance checks, and the
  scorer's self-test.

**The row index.** The examples index was rebuilt on the laptop with `benchmark_examples`. Both proteins' index
files are byte-identical to those the committed scores were joined on (sha256 in `_meta.primary_source`). The
existing arms' numbers are unchanged.

## Runs

**rbcL.**
- The committed profiles reproduce the context-dependence analysis exactly: 1.7172 nats of nonsynonymous
  information gain and 78.8% capture, on the same 4,657 held-out fixations.
- In amino-acid space they score 2.9075 nats and 91.90% recall. The guess before the run was about 2.9: the
  nucleotide-space 1.72 plus the 1.19-nat offset that Pinion's projection adds.
- The paired gap to Pinion, −0.68 nats, is the context-dependence analysis's ΔI again, now in amino-acid space.

**S9.**

| frame | rows | validation families | λ | AA-space IG | recall |
|:--|--:|--:|--:|--:|--:|
| actino | 717 | 8 | 0.01 | 2.0100 | 89.8% |
| bacillota | 410 | 27 | 0.01 | 2.2087 | 91.2% |
| bacter | 294 | 3 | 0.01 | 2.3185 | 94.2% |
| cyano | 12 | 10 | 0.01 | 3.2624 | 100% |
| pseudo | 896 | 45 | 0.01 | 2.0008 | 88.3% |
| all S9 | 2,329 | | | 2.0868 [1.947, 2.208] | 90.1% [87.3%, 92.5%] |

Validation families are GTDB families held out from the training substitutions. Their number varies with family
size: actino's 15% is 8 families, pseudo's 45.

**Reproducibility.** A rerun of one frame first gave slightly different numbers, cyano 3.2616 against 3.2624 nats.
- The mutation head is deterministic on each device (MPS and CPU agree to 1e-6).
- The fit was the cause: two multithreaded runs differed in the fourth decimal, while single-threaded runs
  reproduced bit for bit. torch's multithreaded float32 sums vary with scheduling, and the L-BFGS path follows.
- The fit now runs on one CPU thread. The committed S9 numbers come from single-threaded runs through the
  Snakemake rule, about 5 minutes for all five frames.
- A different device for the mutation head (CUDA on a GPU host) would still shift results in the fourth decimal.

## Results

| | Pinion | context-free | antiGen, 64 epochs | antiGen PSSM |
|:--|--:|--:|--:|--:|
| S9 info gain | 2.72 | 2.09 | 2.21 | −0.25 |
| S9 recall | 93.5% | 90.1% | 86.6% | 53.5% |
| rbcL info gain | 3.59 | 2.91 | 3.38 | 1.06 |
| rbcL recall | 92.3% | 91.9% | 91.2% | 83.9% |

- **Recall.** The context-free model nearly matches Pinion and beats antiGen on both proteins. On rbcL the paired
  gap to Pinion is −0.39 points [−1.07, +0.24], within noise; on S9 it is −3.43 points [−4.83, −1.98].
- **Information gain.** It trails Pinion by 0.68 nats on rbcL and 0.63 [0.55, 0.71] on S9, and antiGen on both.
- This is the reviewer's observation (simple baselines come close on recall) and the Discussion's point (recall
  saturates, and information gain separates models) in one table.
- The antiGen PSSM arm, upstream's own zero-parameter baseline, was already in the benchmark but not in the
  manuscript table. It is far weaker on information gain: a sub-uniform likelihood on S9.
