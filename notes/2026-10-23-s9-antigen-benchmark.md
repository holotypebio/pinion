# S9 antiGen benchmark (2026-10-23)

> Historical experiment notebook. The current workflow, manifests and results live in
> [`benchmark/`](../benchmark/README.md); paths and commands below record the original runs.

Is the S9 forecast competitive with a published next-substitution model? The manuscript has carried a stub
for this — *"Show that we're competitive with antiGen for this task"* — with nothing behind it. This runs
antiGen (Specht, Park, … Hie; `evo-design/antiGen`, MIT) on our own S9 dataset and scores it on the same
held-out fixations in the same candidate pool as our primary model, so the claim rests on one table instead
of on two papers' numbers. The final workflow and the reproduce commands are in `s9/README.md`
(*antiGen benchmark*); this is the lab notebook behind it.

Code: antiGen at `de963f68` (2026-09-05, the current `main`; PyPI `antigen-model` 0.1.0 is the same code),
pinned in `s9/source-data/antigen/antigen.yaml`. In this repo, `s9/antigen.smk` plus the five scripts
`{run_antigen.sh, train_antigen.py, build_antigen_{examples,scores,table}.py}`, on branch
`antigen-benchmark` off `main` (`6cac863`). They were written under `s9/scripts/` and hoisted to top-level
`scripts/` when the rubisco repeat landed — the same path the ablation scripts took — so the dispatcher now
takes the analysis as its argument and the manifest key for a per-model alignment is `frames`, not `phyla`.
Verified at the hoist: every S9 number is bit-identical, only key names changed. Nothing in the ablation or
fitness-effects seams is touched. Rubisco's repeat: `notes/2026-10-23-rubisco-antigen-benchmark.md`.

## The framing correction that made this easy

The request was "train antiGen to predict the next amino acid, like the original model is set up for".
antiGen is not set up for that, and it turns out not to matter — the comparison is *more* direct, not less.

antiGen is not a next-token protein language model, publishes no weights, and has no pretraining. It is a
from-scratch transformer encoder (learned amino-acid embedding + learned absolute positional encoding + 1–2
`nn.TransformerEncoderLayer`s + a linear head, ~0.43M parameters at our widths) that takes an ancestral
sequence on a fixed aligned coordinate frame and predicts **which substitution appears on that node's child
branches**. Its output distribution is one softmax over the whole (position × amino acid) map with the
wild-type cell at each position removed and the rest renormalized (`antiGen/eval_utils.py:compute_probs`).

That is exactly the object our ablation's `ig_aa` / `rq_aa` columns score: the 19·L grid of single amino-acid
changes of the parent protein, wild type excluded. And antiGen's headline metric, the count-weighted quantile
hit-rate with fractional tie-breaking, is the same statistic as our `recall_aa = mean(rq_aa <= 0.1)` — they
call the top-10% value hit@10. Because each of our rows is one observed substitution, our unweighted row mean
*is* their count-weighted micro-average.

So no objective change and no re-normalization antiGen was never trained under is needed. We gather its
logits at our pool's cells and softmax over those, which is its own distribution conditioned on our candidate
set (renormalizing a softmax over a subset is the softmax of that subset's logits). Scored targets:
**`ig_aa` = 2.7177 nats** and **`recall_aa` = 0.9352** for our primary, with the model-free genetic-code floor
at **1.2095 nats**, all from `s9/source-data/ablation/ablation.json`.

## The coordinate problem, and how it resolved

antiGen's positional encoding is a fixed `(1, seq_len, d_model)` parameter, so every example in a file must
share one length and one homologous coordinate frame. Our metric pool, by contrast, is the **unaligned** 19·L
grid of the parent ORF. Getting both at once was the one real feasibility risk, and it resolved exactly:

- Each node's aligned **nucleotide** window reconstructs from `root_sequence["nuc"]` plus the `nuc` mutations
  down each branch. Handing that to the vendored `scripts/vendor/build_substitutions.py:parent_orf_and_map`
  — the function that *built* the corpus — returns `(orf_nt, orf_aa, codon_map)`, where `codon_map` is the
  alignment column of every ORF residue.
- Checked over the whole corpus: `orf_nt`, `orf_aa` and `sub_aa_aln_pos` reproduce **exactly for all 173,595
  records**, 0 mismatches, 0 unscoreable, and every ORF residue has a column on every row. Every record's
  `parent_id` resolves in the trees (173,595/173,595).
- So the 19·L pool maps cell-for-cell onto antiGen's (width × 22) grid, and the join asserts per row that the
  count of cells it scored equals 19·L recomputed from the corpus by the ablation's own `aa_space_geometry`.

Two wrinkles found along the way:

- **Alignment widths are per phylum** — actino 205, bacillota 132, bacter 129, cyano 139, pseudo 163. There
  is no cross-phylum frame, so antiGen needs five models where our primary is one. (My first reading of
  `max(sub_aa_aln_pos) = 205` across the pooled corpus as a single global width was wrong; it is just the
  widest phylum.)
- **The amino-acid sequence fed to antiGen is derived from the aligned nucleotide window**, translating each
  codon and emitting `-` for any codon that is not all-ACGT, rather than taken from the tree's amino-acid
  CDS. Two reasons. antiGen's alphabet is the fixed 22 characters `ACDEFGHIKLMNPQRSTVWY*-`, which has no `X`
  and raises on one, and 6,388 records have a parent whose aligned CDS carries an `X`. And deriving it from
  the nucleotides makes the column map identically `codon_map`, so the fed sequence and the pool cannot
  drift apart. Asserted: the fed sequence's residue at column `codon_map[k]` equals `orf_aa[k]`, on every row.

### Rejected alternatives

- **Pad every phylum to width 205 and train one model.** Column 50 is not the same site in actino and
  pseudo, so the positional encoding would be averaging non-homologous positions. A strictly worse model and
  a strawman.
- **Build one cross-phylum S9 MSA.** Principled, but it is new alignment work that would change
  `sub_aa_aln_pos` and invalidate the pinned corpus and the five pinned trees — i.e. it would break the
  thing that makes the comparison paired.
- **Use antiGen's own `antiGen-data` generator.** It needs `node_attrs.num_date` (our bacterial trees carry
  divergence, not dates), splits train/test on a time cutoff in years rather than on clades, and takes its
  dataset type from a closed enum (`sc2|h3n2|rsv_a|rsv_b|denv2|toy`). Writing the `examples_cutoff_0.txt`
  directly is far shorter, and their `load.py` validates it for us.

## Data construction

One example per `(parent node, split)` bucket carrying at least one amino-acid change, written per phylum:

- The target is their dense `MUTATIONS_TO_CHILDREN` count matrix, built from the corpus's own nonsynonymous
  records so train/test membership, the 10-substitutions-per-branch cap and the dropped nonsense are
  identical to what our primary saw.
- Record `split` is the **child** node's `train_test`, so 2,001 of the 13,975 held-out records sit on a node
  that is itself a training node — the held-out clade roots. Such a node therefore appears as both a
  TRAINING and a TESTING example with disjoint targets. That is exactly the situation our primary trained
  under, so it is kept rather than engineered away. The *sequence* can be seen in training; the *target cell*
  cannot.
- Examples with no amino-acid target are omitted. This is a no-op, not a distributional choice: antiGen's
  loss is `loss.sum() / target.sum().clamp(min=1)` summed over a batch, so an all-zero example contributes
  exactly 0 to both numerator and denominator.
- Synonymous records contribute nothing, because antiGen cannot represent them. Of the 159,620 training
  records only the 31,949 nonsynonymous ones are visible to it. Emitted totals: 14,721 TRAINING + 1,272
  TESTING examples carrying **34,278** child amino-acid changes, which is exactly the corpus's
  31,949 + 2,329 nonsynonymous count.
- `pssms/root.csv` for their PSSM baseline is a port of their C++ `update_pssm`: for each node, add its
  number of descendant leaves to the cell of the residue it carries. Their cutoff is a date; ours is the
  train/test label, so the profile is built from **training leaves only** and the baseline never sees a
  held-out clade.

Per-phylum sizes (held-out rows are nonsynonymous fixations):

| phylum | width | TRAINING examples | TESTING | held-out rows |
|---|---|---|---|---|
| actino | 205 | 4,006 | 324 | 717 |
| bacillota | 132 | 2,807 | 243 | 410 |
| bacter | 129 | 1,920 | 179 | 294 |
| cyano | 139 | 225 | 8 | 12 |
| pseudo | 163 | 5,763 | 518 | 896 |
| **total** | | **14,721** | **1,272** | **2,329** |

## Arms

Two, chosen in discussion out of four candidates:

| arm | what | kept? |
|---|---|---|
| `antigen` | their transformer at their published size, d_model 128 / 2 layers | yes, 64 epochs (2x their 32) |
| `pssm` | their zero-parameter PSSM baseline (`pssm_root`) | yes |
| ~~512 × 4 capacity check~~ | their CLI-default size | dropped |
| ~~3 seeds~~ | the retraining noise floor | dropped |

Decisions worth recording:

- **The published config had to be set explicitly, and every default is wrong.** antiGen's own training
  scripts — `examples/slurm/train_transformer{,_flu,_rsv_a,_denv2,_xfg}.sh` and all 36 arms of
  `examples/slurm/sweep/` — run `--d-model 128 --num-layers 2 --epochs 32 --batch-size 64 --lr 0.0001`.
  Its CLI defaults are 512 / 4 / 10 epochs and its YAML default is 128 × 1, none of which is that.
  `nhead` 4 and `dim_feedforward` 4·d_model follow their `train.py`. Their scripts also pass
  `--ignore-dead-ends`, which matches this build's `drop_empty` (an example with no amino-acid target).
- **Epoch choice is symmetric with the primary.** The reported checkpoint is the epoch with maximum held-out
  amino-acid-space information gain — the rule `scripts/select_ckpt.py` applies to the primary, which also
  selects on the held-out metric. Giving antiGen a stricter rule (a validation split carved from training
  clades) would have understated it against a primary that did not get one. Each arm's final-epoch numbers
  are kept beside the selected ones so the size of the selection effect is visible.
- **antiGen's own code does the modelling.** `create_model`, `load_examples`, `MutationDataset`,
  `compute_probs`, `compute_loss_batch`, their Adam and their grad-norm clip of 1.0. Only the driver and the
  eval are ours, because `antiGen-train` has no hook for a per-epoch held-out metric and no resume, and
  selecting on held-out information gain needs the loop in hand. The same arrangement reproduced their
  published h3n2 hit@10 (0.889 against the paper's 0.881) in an earlier head-to-head on their own data.
- **No retraining noise floor**, so a null reads "indistinguishable given sampling", not "inside the
  retraining floor". Unlike the ablation's, this one is cheap — these models train in minutes — so it is a
  seed field and one more pass whenever it is wanted.

## Verification

- The coordinate map reproduces the corpus exactly on all 173,595 records (above).
- All five `examples_cutoff_0.txt` parse with **antiGen's own** `load_examples` and pass their
  `antiGen-validate-examples` invariants (one consistent `seq_len` per file, alphabet-only characters,
  in-range positions, at least one TRAINING example). Round-tripped through their reader, every held-out
  row's target cell is set in its own TESTING example at the column `rows.json` claims, the sequence carries
  the parent residue at that column, and the totals come to 34,278.
- `pssms/root.csv` has the exact shape their `PSSMFitnessPredictor` demands, `(width, 22)`.
- The held-out rows are the ablation seam's own: 2,329 rows in **435 clades**, which matches the ablation's
  independently computed `n_clades_nonsyn` of 435.
- The join refuses to write unless the `rec` keys, the clades, the 19·L pool size, the primary anchors
  (2.7177 / 0.9352) and the genetic-code anchor (1.2095) all agree, and unless each arm's stored
  `ig_aa` / `rq_aa` match the raw `p_obs` / `n_above` / `n_eq` they derive from.
- **The null check that came free.** Epoch 0 of each run is the untrained model, and it scores the uniform
  null on the 19·L grid — actino epoch 0 is `ig_aa = -0.0411`, `recall_aa = 0.1255` against a null of exactly
  0 nats and 0.10. Nothing in the pipeline forces that; it is independent evidence that the pool, the
  normalization and the metric are all right.
- **Deterministic.** The SMOKE pass re-trained cyano from scratch and its first three epochs are
  bit-identical to the real run's — same losses, same held-out info gain to the last digit — so the seed
  reaches initialization, data order and the eval. The examples build is byte-reproducible too.
- `snakemake -n s9` is unchanged by the new rules file (3 jobs, no antigen rules), `snakemake -n rubisco
  trellis` still parses, the ablation seam is untouched (`git diff --exit-code`), and `snakemake antigen`
  rebuilds `antigen.json` byte-identically from the committed seam alone, with no GPU, no torch and no
  antiGen checkout.

## Results

Final, from the committed `source-data/antigen/antigen.json`. Pooled over all 2,329 held-out nonsynonymous
fixations, 95% intervals from resampling the 435 held-out clades (the ablation's unit, reps and seed):

| model | amino-acid-space IG (nats) | top-10% recall (hit@10) |
|---|---|---|
| uniform null on the 19·L grid | 0.0000 | 0.1000 |
| genetic code alone (no model) | 1.2095 [1.196, 1.225] | — |
| antiGen PSSM baseline (`pssm_root`) | **−0.2543** [−0.540, −0.002] | **0.5354** [0.505, 0.566] |
| antiGen transformer (published config) | **2.2145** [2.044, 2.376] | **0.8656** [0.829, 0.896] |
| ours (primary, cross-phylum) | 2.7177 [2.549, 2.877] | 0.9352 [0.908, 0.957] |

Paired against the primary on the same fixations: antiGen is **−0.5032 nats** [−0.566, −0.438] and
**−0.0696 recall** [−0.0868, −0.0526]. Both intervals exclude zero.

So the headline is: **antiGen is competitive but behind.** It gets to 2.21 nats, well clear of the 1.2095
the genetic code gives for free — it is learning real site- and residue-level structure from amino acids
alone — and recovers 87% of held-out changes in its top 10% of candidates. The primary is 0.50 nats and 7
recall points ahead. Read it as "antiGen-as-published on this dataset", not "transformer vs ESM-C": it is
~0.43M parameters trained from scratch on the 31,949 nonsynonymous records, against a fine-tuned ESM-C 600M
that also saw 127,671 synonymous records and the genetic code.

Per phylum (antiGen's five models against the one cross-phylum primary):

| phylum | rows | width | primary IG / recall | antiGen IG / recall | PSSM IG / recall |
|---|---|---|---|---|---|
| actino | 717 | 205 | 2.7092 / 0.9512 | 2.2116 / 0.8787 | −0.0974 / 0.5091 |
| bacillota | 410 | 132 | 2.7872 / 0.9195 | 2.3205 / 0.8659 | −0.9388 / 0.4829 |
| bacter | 294 | 129 | 2.8694 / 0.9762 | 2.2365 / 0.8844 | 0.3614 / 0.6463 |
| cyano | 12 | 139 | 3.8937 / 1.0000 | 2.0874 / 0.9167 | 1.7252 / 0.9167 |
| pseudo | 896 | 163 | 2.6273 / 0.9152 | 2.1628 / 0.8482 | −0.2953 / 0.5391 |

antiGen trails in every phylum, so the pooled gap is not an artefact of one clade. Its spread across phyla
(2.09–2.32) is narrower than one might expect given that actino's model has 18× cyano's training examples —
cyano's 12 held-out rows make its row a curiosity rather than evidence, and the primary's 3.89 there is
small-sample noise in the same way.

### The PSSM baseline is a good ranker and a bad likelihood

Its negative information gain looked like a bug, and is not. antiGen's `PSSMFitnessPredictor` scores every
cell by `log1p(occupancy count)`, and `softmax(log1p(c)) = (1+c)/Σ(1+c)` exactly — so pushed through the pool
softmax it *is* an add-one-smoothed occupancy proportion, the same `c+1` form the manuscript's antiGen
section already uses as a baseline. Recomputed independently from `root.csv`, it reproduces the written
`p_obs` to the last digit.

**Correction (2026-10-23, after the rubisco repeat).** I first wrote that "42.7% of held-out rows are
changes to a residue never once seen at that site in the training profile". That conflated two different
things and is wrong. Measured exactly over all 2,329 rows: the observed cell was **never seen** in just
**3.1%** of them. What 45.5% of rows do have is an observed cell with **below-uniform probability**, and the
condition for that is not "never seen" but "count below the pool's *mean* count" — since
`(1+c)/Σ(1+c) < 1/C` exactly when `c < Σc/C`.

So the real mechanism is concentration, not absence. The prior is sharply peaked: 37% of a row's pool mass
sits in its top 1% of cells (uniform would be 1%). Peaked is high-variance — it pays off when the peak is
right and is punished when it is wrong — and on S9 it is often wrong, giving mean IG −0.25 alongside a
median rank quantile of 0.0973. That ranking is still 5× better than chance, which is why recall is 0.54 and
not 0.10. The two metrics disagree for this model, and that disagreement is the argument for reporting both:
antiGen's own papers score `pssm_root` only by rank, never as a likelihood, and this is what happens when you
ask it for one. The rubisco repeat is the control that settles the reading — see that note.

### The epoch budget — a correction

**This ran at 64 epochs, which is double antiGen's published budget of 32.** I had it the other way round
while writing this up ("64 is antiGen's own budget"), which was wrong: 64 came from the `--epochs 64` default
of `../manifold/experiments/antigen_train_wandb.py`, the earlier head-to-head harness, and I carried it over
without checking antiGen's own SLURM scripts. Every one of those scripts uses `--epochs 32`.

The error runs in antiGen's favour, so the reported gap is the conservative one. From the same committed
curves, with the same selection rule:

| epoch budget | IG (nats) | recall |
|---|---|---|
| ≤ 16 | 1.9794 | 0.8300 |
| ≤ 32 — **antiGen's published budget** | 2.1267 | 0.8489 |
| ≤ 64 — what is reported | 2.2145 | 0.8656 |

So doubling the budget bought antiGen +0.088 nats and +1.7 recall points, and the selection rule picked
epochs 59–63, past where their own scripts stop. Under their published 32 the paired gap would widen from
−0.50 to about −0.59 nats. The curves are flattening but not flat: epoch 32 → 64 gains +0.063 (actino),
+0.071 (bacillota), +0.185 (bacter), +0.120 (cyano), +0.100 (pseudo), so a still longer budget would plausibly
add of order 0.1 nats, not the 0.50 needed to close the gap.

Caveat on the caveat: the 32-epoch row above is a row-count-weighted pooling of the per-phylum curves, which
is exact for the means but gives no interval and no paired Δ — only the selected and final epochs' per-row
blocks were saved. A faithful published-budget arm with full intervals needs a re-run.

With no retraining noise floor measured, the right reading of any Δ here is "well outside sampling
variation", not a claim about run-to-run spread.

## Cost

35 min of CPU for all five transformer arms plus five PSSM arms, on the laptop (10-core, torch 2.14,
single process): actino 13.6 min, pseudo 13.1, bacillota 5.0, bacter 3.3, cyano 0.4, and the PSSM arms
seconds each. No GPU was used or needed — antiGen is stock `nn.TransformerEncoderLayer` with no compiled
extensions, and the dense (width × 22) float32 target per example is ~18 KB at these widths, so host memory
never became the issue their 256 GB SLURM requests imply for 1273-residue spike. conatus's H100 would cut
this to a few minutes and is the documented path in the README; the device is recorded per run in the seam.
Re-running on a GPU should reproduce these numbers to within run-to-run noise, which, with no floor measured,
is itself unquantified — the sweep's cross-hardware check saw info gain move 0.1–0.4% between an A100 and an
H100.
