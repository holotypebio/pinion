# Rubisco antiGen benchmark (2026-10-23)

> Historical experiment notebook. The current workflow, manifests and results live in
> [`benchmark/`](../benchmark/README.md); paths and commands below record the original runs.

The rbcL repeat of [the S9 antiGen benchmark](2026-10-23-s9-antigen-benchmark.md): antiGen (Specht, Park, …
Hie; `evo-design/antiGen`, MIT) trained on our rbcL dataset and scored on the same held-out fixations, in the
same 19·L amino-acid pool, as our primary model. The final workflow and the reproduce commands are in
`rubisco/README.md` (*antiGen benchmark*); this is the lab notebook behind it.

Read the S9 note first for the framing — that antiGen is not a next-token protein language model but predicts
which substitution appears on a node's child branches, as one softmax over the (position × amino acid) map
with the wild-type cell removed, which is exactly what our `ig_aa` / `rq_aa` columns score. All of that
carries over unchanged. Scored targets here: **`ig_aa` = 3.5903 nats** and **`recall_aa` = 0.9229** for the
rbcL primary, with the genetic-code floor at **1.1957 nats**, from
`rubisco/source-data/ablation/ablation.json`.

Code: antiGen at `de963f68`, pinned in `rubisco/source-data/antigen/antigen.yaml`. In this repo,
`rubisco/antigen.smk` plus the five scripts now shared at top-level `scripts/`, on branch
`antigen-benchmark` off `main` (`6cac863`). The scripts were hoisted out of `s9/scripts/` for this repeat —
the same path the ablation scripts took — and the manifest key for a per-model alignment became `frames`
rather than `phyla`, since rbcL's frame is a gene alignment and calling it a phylum would be wrong. At the
hoist every S9 number was verified bit-identical; only key names moved.

## Why this is the cleaner half of the pair

S9 forced an asymmetry: antiGen's positional encoding is a fixed `(1, seq_len, d_model)` parameter, so its
coordinate frame is one alignment, and S9's five phyla have five different widths — five antiGen models
against one cross-phylum primary. rbcL is a **single tree on a single 492-column alignment**, so antiGen gets
exactly one model here, against our one rbcL model. A gap on rubisco cannot be blamed on splitting antiGen's
training data five ways, which makes this the comparison to quote.

It is also a much bigger dataset for antiGen than S9 was:

| | S9 (all five frames) | rubisco (rbcL) |
|---|---|---|
| alignment width | 129–205 | 492 |
| TRAINING examples | 14,721 | 22,165 |
| child amino-acid changes | 34,278 | 63,693 |
| held-out rows / clades | 2,329 / 435 | 4,657 / 257 |
| antiGen parameters per model | 419k–428k | 465,174 |

Per-epoch work is ~13× S9's largest single run (22,165 examples × 492 columns against actino's 4,006 × 205),
which is why this one went to the GPU where S9 did not.

## What is identical to S9

The pool, the metric, the selection rule, the bootstrap and the data construction are all unchanged — the
same shared scripts read this analysis's manifest. In particular: one example per `(parent node, split)`
bucket carrying at least one amino-acid change; the target is antiGen's dense `MUTATIONS_TO_CHILDREN` count
matrix built from the corpus's own nonsynonymous records; examples with no amino-acid target are omitted (a
no-op for antiGen's loss, and the same thing their own `--ignore-dead-ends` does); the fed amino-acid
sequence is translated from the tree-reconstructed aligned nucleotide window so it stays inside antiGen's
22-character alphabet; and `pssms/root.csv` is their C++ `update_pssm` with the time cutoff replaced by the
train/test label, so the profile is built from TRAINING leaves only.

Synonymous records remain invisible to antiGen: of the 155,173 training records only the 59,036
nonsynonymous ones carry signal for it, against a primary that used all of them.

## The epoch budget, done properly this time

The S9 run used 64 epochs on the mistaken belief that this was antiGen's own budget; it is 32
(`examples/slurm/train_transformer.sh` and all 36 arms of their sweep). See the correction in the S9 note.

Here the arm declares `report_epochs: [32, 64]`, a capability added for this repeat: one training pass saves
a per-row block for *each* budget, each holding the best epoch at or below it under the selection rule. So
rubisco reports antiGen under **its own published 32-epoch budget with a full interval and a paired Δ** (the
`_e32` arm), alongside 64 for comparability with S9 (the headline). S9's 32-epoch number, by contrast, is
only a row-weighted pooling of its curves with no interval — a gap left deliberately rather than re-run.

## Verification

- The examples build reconstructs every one of the **166,006 corpus records exactly** from the rbcL tree:
  `orf_nt`, `orf_aa` and `sub_aa_aln_pos` all match, via the vendored
  `scripts/vendor/build_substitutions.py:parent_orf_and_map` that built the corpus in the first place, and
  every ORF residue has an alignment column.
- 24,136 examples (22,165 TRAINING / 1,971 TESTING) carrying **63,693** child amino-acid changes, which is
  exactly the corpus's 59,036 + 4,657 nonsynonymous count.
- **4,657 held-out rows in 257 clades**, matching the ablation's independently computed `n_clades_nonsyn`.
- The file parses with antiGen's own `load_examples` and passes their `antiGen-validate-examples` invariants
  at `seq_len` 492; round-tripped through their reader, all 4,657 held-out target cells are set in their own
  TESTING example at the column `rows.json` claims, with the parent residue at that column. `root.csv` has
  the `(492, 22)` shape their `PSSMFitnessPredictor` demands.
- The join refuses to write unless the `rec` keys, the clades, the 19·L pool size and both anchors (3.5903 /
  0.9229 and 1.1957) agree with the committed ablation seam.
- **The free null check again.** Epoch 0 is the untrained model and it lands on the uniform null:
  `ig_aa = -0.1823`, `recall_aa = 0.0790` against a null of exactly 0 nats and 0.10.

### A determinism difference worth recording

S9 ran on a laptop CPU and a re-run was **bit-identical**. This ran on conatus's H100, and it is **not**: the
smoke pass and the real run, same seed and same code, gave epoch-2 `ig_aa` of 2.5922 and 2.5920. That is
ordinary CUDA non-associativity, not a bug, but it means the rubisco numbers are reproducible to about 1e-4
rather than to the last digit. With no retraining noise floor measured, that is a lower bound on run-to-run
spread, not a substitute for one.

## Results

Final, from the committed `source-data/antigen/antigen.json`. Pooled over all 4,657 held-out nonsynonymous
fixations, 95% intervals from resampling the 257 held-out clades:

| model | amino-acid-space IG (nats) | top-10% recall (hit@10) |
|---|---|---|
| uniform null on the 19·L grid | 0.0000 | 0.1000 |
| genetic code alone (no model) | 1.1957 [1.184, 1.208] | — |
| antiGen PSSM baseline (`pssm_root`) | **1.0613** [0.704, 1.381] | **0.8392** [0.809, 0.866] |
| antiGen at their published 32 epochs | **3.2771** [3.072, 3.461] | **0.9090** [0.883, 0.930] |
| antiGen at 64 epochs (headline) | **3.3783** [3.174, 3.563] | **0.9117** [0.888, 0.932] |
| ours (primary) | 3.5903 [3.406, 3.758] | 0.9229 [0.906, 0.938] |

Paired against the primary on the same fixations:

| arm | Δ IG (nats) | Δ recall |
|---|---|---|
| antiGen @ 64 | −0.2120 [−0.2603, −0.1690] | −0.0112 [−0.0209, −0.0031] |
| antiGen @ 32 | −0.3132 [−0.3631, −0.2671] | −0.0140 [−0.0254, −0.0053] |
| PSSM | −2.5290 [−2.737, −2.351] | −0.0837 [−0.1010, −0.0695] |

**The headline: antiGen is close on rbcL, and much closer than on S9.** −0.21 nats and −1.1 recall points,
against S9's −0.50 and −6.96. Both intervals still exclude zero, but the recall interval reaches to within
0.3 points of zero, so the recall gap is only marginally resolved. And this is the symmetric comparison —
one antiGen model against our one model — so unlike S9 the margin cannot be attributed to splitting
antiGen's training data five ways. If one number is to be quoted for "competitive with antiGen", it is this
one, not S9's.

Why the difference between the two analyses? Two things point the same way. rbcL gives antiGen a single deep
alignment with 22,165 training examples and 63,693 amino-acid changes, where S9 gave it five shallow
per-phylum models (the smallest, cyano, had 225 training examples). And rbcL's per-site constraint is strong
and consistent, which an alignment-position model can exploit — visible in how well the PSSM baseline does
here (below).

### The budget is not saturated — and here it matters

The selected epoch is **64, the boundary**, and the curve is still rising: 3.2771 at 32, 3.3138 at 48,
3.3783 at 64, so +0.101 nats over the second half and +0.065 over the last quarter. On S9 the same slope was
a footnote because the gap was 0.50 nats; here the remaining gap is 0.21 nats, of the same order as the
improvement still accruing. So 3.3783 is a lower bound, and a longer budget would plausibly narrow the gap
further. The published-32 and doubled-64 rows are both reported so the reader can see the trend rather than
take a single point.

This is also where the `report_epochs` capability earned itself: antiGen's own published budget is 32
(`examples/slurm/train_transformer.sh`), and here that number carries a full interval and a paired Δ from
the same training pass. S9's equivalent is only a row-weighted pooling of its curves.

### The PSSM baseline, and a correction to the S9 note

On rbcL antiGen's zero-parameter PSSM baseline scores **+1.0613 nats and 0.8392 recall**, where on S9 the
same baseline scored **−0.2543 and 0.5354**. Its recall is within 7 points of antiGen's own, so on rbcL most
of the *ranking* performance is site-preference information, and what the trained models add over it shows up
mainly in the likelihood.

Working out why forced a correction to what I wrote in the S9 note. I had said S9's negative information
gain came from "42.7% of held-out rows being changes to a residue never once seen at that site". That
conflates two things and is wrong. Measured exactly:

| | observed cell never seen | observed cell below uniform | pool mass in top 1% of cells |
|---|---|---|---|
| S9 | 3.1% | 45.5% | 37% |
| rubisco | 1.2% | 33.2% | 94% |

`softmax(log1p(c)) = (1+c)/Σ(1+c)` exactly, so a cell falls below uniform when `c < Σc/C` — its count is
below the pool's *mean* count, which is a much weaker condition than never having been seen. The real
mechanism is concentration, not absence: this prior is sharply peaked, and peaked is high-variance. It pays
off when the peak is right and is punished when it is wrong. Note the direction — rubisco's prior is *more*
concentrated (94% of mass in 1% of cells) yet scores far better, because on one deep rbcL alignment the peak
is in the right place. On S9's shallow per-phylum profiles it often is not.

## Cost

5.9 min for the 64-epoch arm on conatus's H100 (1.7 GB resident, ~30% utilization) plus seconds for the PSSM
arm — against an estimated ~3 h had it run on the laptop CPU like S9 did, which is why this one went to the
GPU. Setup was free: antiGen needs only torch plus numpy/pandas/biopython/pyyaml, and `~/manifold-s9/.venv`
already had all of them (torch 2.9.1+cu128), so no environment had to be built. The box was idle (0 MiB
used, 0% util, load 0.09). Work tree shipped by `git archive` to `~/nsp-antigen/5a1d3b7` with the 25 MB of
examples rsynced alongside; results came back as `runs/<arm>/rbcL/{rows.json, curve.jsonl}`.
