# Benchmark: antiGen, a context-free baseline and the primary substitution models

Compare [antiGen](https://github.com/evo-design/antiGen) and a context-free mutation–selection baseline with the
primary S9, rbcL and SARS-CoV-2 spike S1 models on the same held-out amino-acid substitutions. This analysis owns
the benchmark workflow, scripts, manifests and results for all three proteins. It uses the pinned corpora, trees
and primary checkpoints maintained by [`s9/`](../s9/README.md), [`rubisco/`](../rubisco/README.md) and
[`spike/`](../spike/README.md).

## Layout

```text
benchmark.smk                # all three proteins: examples, checkpoint scoring, antiGen runs, joins and tables
scripts/
  build_examples.py          # pinned corpus + trees -> aligned antiGen examples and held-out row index
  score_primary.py           # pinned primary checkpoint -> independent amino-acid-space scores
  train_antigen.py            # antiGen's models and loss, with per-epoch evaluation and checkpoint selection
  score_context_free.py       # the context-free baseline: per-site profiles -> the same rows (laptop)
  run_benchmark.sh            # primary scoring + antiGen + joined scores on a GPU host
  build_scores.py             # validate and join every model on identical held-out rows (or add one arm)
  build_table.py              # committed scores -> means, paired differences and clade bootstrap intervals
source-data/{s9,rubisco,spike}/ # VERSIONED
  benchmark.yaml             # inputs, pins, models, training budgets, anchors and bootstrap settings
  scores.json                # promoted per-fixation results
  curves/                    # promoted antiGen curves, one per alignment frame
  benchmark.json             # table built from scores.json
data/{s9,rubisco,spike}/     # GITIGNORED: examples, row index, model outputs and joined scores
```

The committed `scores.json` files are the reproducibility seam. Rebuilding their tables needs no GPU,
antiGen checkout or model weights. Regenerating the seam scores each primary from its pinned checkpoint;
it does not read the model-ablation results. Primary training remains in the protein analyses.

## What is scored

For a parent protein of length L, every model is scored over its **19·L single amino-acid changes**, with
wild type excluded. antiGen predicts a distribution over position × amino acid on one fixed alignment.
The examples builder reconstructs each parent ORF from its tree and records the alignment column for
every residue, so the evaluator gathers exactly the cells in that parent's 19·L candidate set. The
primary's probabilities over nonsynonymous single-nucleotide changes are summed over paths reaching the
same amino-acid change and normalized in this candidate space. Unreachable changes have zero primary
probability.

Each row is one held-out nonsynonymous fixation. The metrics are:

- **AA-space information gain:** `log(p_observed × 19L)`, in nats above a uniform distribution on the grid.
- **hit@10:** the fraction of observed substitutions whose rank quantile is at most 0.1, meaning top 10%
  of candidates, rather than the ten highest-ranked candidates. Tied model scores use the observed
  cell's midrank.

The uniform reference has zero information gain and expected 0.1 recall under random ranking. It is an
analytic reference, separate from a randomly initialized antiGen model. The **genetic-code reference**
assigns equal probability to nonsynonymous single-nucleotide candidates, then sums paths reaching the
same amino-acid change. Its amino-acid probabilities include this path multiplicity; they are not a
uniform distribution over reachable amino-acid cells.

The join verifies the corpus checksum and record count, model and code pins, row identities, clade
membership, the 19·L candidate counts and the manifest's numerical anchors. antiGen's per-row probabilities
and rank counts are retained so the table builder can rederive its information gains and rank quantiles.

## Models and data

The antiGen code is pinned at `de963f685a575157b802b087bc1b6022f19ef490`. The transformer uses the published
training scripts' architecture and optimizer settings: d_model 128, two layers, four attention heads,
feed-forward width 512, dropout 0.1, Adam at 0.0001, batch size 64, gradient-norm clipping at 1.0, seed 42.
The benchmark trains for **64 epochs**, twice the published scripts' 32-epoch budget. The manifests set
these fields explicitly because upstream CLI and YAML defaults differ from the published scripts.

`train_antigen.py` uses upstream `create_model`, `load_examples`, `MutationDataset`, `compute_probs` and
`compute_loss_batch`. Our driver adds evaluation after each epoch and retains the checkpoint with maximum
held-out AA-space information gain within each reported epoch budget. The original primary checkpoints
were selected using held-out nonsynonymous nucleotide-space information gain. The benchmark keeps those
checkpoints fixed. The table retains antiGen's final-epoch scores beside its selected scores.

The other antiGen arm, `pssm`, is upstream's `pssm_root` baseline. It scores a cell by `log1p(count)` using
a residue-occupancy profile built from training leaves; after softmax this is an add-one-smoothed
occupancy prior. It has no learned parameters. We build antiGen's examples directly from the pinned
corpus and reconstructed trees to retain the existing clade split. Upstream's data generator instead
expects dates and a temporal split. The generated examples are read by upstream's own loader.

| dataset | antiGen alignment frames | held-out nonsynonymous fixations | held-out clades |
|---|---|---:|---:|
| S9 | actino 205, bacillota 132, bacter 129, cyano 139, pseudo 163 columns | 2,329 | 435 |
| rbcL | one 492-column alignment | 4,657 | 257 |
| spike | one 685-column alignment (S1 region) | 22,320 | 80 |

The `context_free` arm is the classical mutation–selection model with no epistasis, the non-transformer
baseline the other two arms lack.
- **The model.** Each alignment column i has one amino-acid fitness profile β_i(v), shared across the tree, so a
  change r → v there has γ = β_i(v) − β_i(r) in any background. A parent's single-nucleotide candidates are
  weighted μ(m)·φ(γ(m)), with μ the primary checkpoint's mutation head and φ Kimura's fixation law, exactly as in
  the primary. Its probabilities are projected onto the 19·L grid the way the primary's are.
- **The mutation supply is the primary's.** μ comes from the primary's DNA-only mutation head (a small transformer
  over the nucleotide sequence, with no protein language model). Only selection is context-free, so the arm
  measures what context-dependent selection adds.
- **rbcL** uses the committed profiles of the context-dependence analysis
  (`rubisco/source-data/context/context_gain.json`), the paper's context-free baseline. The scorer first
  reproduces that analysis's held-out nucleotide-space numbers (1.7172 nats, 78.8% of fixations in the top 10%).
- **S9** is fit here per frame, with the same code (`rubisco/scripts/context_gain.py`):
  - the L2 penalty is chosen from 10⁻⁴ to 1 by validation likelihood on whole held-out GTDB families, about 15%
    of the training substitutions (a node's family is the majority family of its descendant tips, from the
    pinned GTDB r226 taxonomy);
  - the profiles are then refit on all training substitutions;
  - λ = 0.01 in all five frames, as in rbcL;
  - the fit runs on one CPU thread, since multithreaded float32 sums vary from run to run.
- **spike** is fit the same way on its single 685-column frame, with two manifest settings (`fit.lam: 0.01`,
  `dedup_parents: true`):
  - the L2 penalty is fixed at λ = 0.01 (the value chosen by both rbcL and all five S9 frames), because the
    spike tree carries no family or lineage attribute to hold out whole in a validation carve;
  - identical `(orf_nt, res2col)` parent sequences are collapsed onto one canonical representative before
    building the candidate pool (exact, since the pool, μ and log Z depend on the parent ORF and column map
    alone: 133,622 parents collapse to 13,821 distinct ORFs, ~9.4 minutes on a laptop).
- Like antiGen it is one model per frame. It has 20 parameters per column and runs on a laptop in about
  5 minutes for S9, under a minute for rbcL, and ~9.5 minutes for spike.

S9 requires five antiGen models because its phylum alignments have different coordinate frames; the
primary is one model trained across all five phyla. rbcL and spike each use one model on each side. The tables
retain per-frame summaries so S9's uneven sample sizes remain visible: cyano contributes only 12 held-out rows.

Both comparisons also differ in training information and model scale. antiGen learns from amino-acid
changes alone, with no codon input or synonymous-change signal, and trains roughly 0.43–0.47 million
parameters from scratch. The primaries fine-tune pretrained ESM-C 600M and use codons, contextual mutation
rates and synonymous records. The results compare these complete methods on the same data split; they
do not isolate the contribution of architecture, pretraining, the genetic code or pooling across phyla.

## Results

The committed [S9 table](source-data/s9/benchmark.json), [rbcL table](source-data/rubisco/benchmark.json) and
[spike table](source-data/spike/benchmark.json) use 95% intervals from 2,000 held-out-clade bootstrap draws,
seed 0.
Each draw samples whole clades with replacement and retains all their fixations. Differences from the
primary use the same rows and bootstrap draws, so they are paired.

### S9

| model | AA-space IG (nats) | hit@10 |
|---|---|---|
| uniform reference | 0.0000 | 0.1000 |
| genetic code alone | 1.2095 | — |
| antiGen PSSM | −0.2543 [−0.540, −0.002] | 0.5354 [0.505, 0.566] |
| antiGen, published 32-epoch budget | 2.1267 [1.972, 2.270] | 0.8489 [0.815, 0.879] |
| antiGen, published architecture, **64-epoch budget** | 2.2145 [2.044, 2.376] | 0.8656 [0.829, 0.896] |
| context-free mutation–selection | 2.0868 [1.947, 2.208] | 0.9008 [0.873, 0.925] |
| primary | 2.7177 [2.549, 2.877] | 0.9352 [0.908, 0.957] |

The paired antiGen-minus-primary difference is −0.5032 nats [−0.566, −0.438] and −6.96 recall percentage
points [−8.68, −5.26]. The selected antiGen epochs range from 59 to 63. Thus **2.2145 is not the result at
the published 32-epoch budget**.

S9 now retains per-fixation outputs at both budgets (`report_epochs: [32, 64]`), like rbcL.
- **The re-run:** the original S9 run kept no per-row scores at the 32-epoch budget, so S9 was re-trained on 2026-11-22 (laptop
  CPU, torch 2.14.1, antiGen at the manifest ref). The re-run reproduced the committed 64-epoch scores, curves
  and selected epochs exactly.
- **At 32 epochs:** the selected epochs are 29 for actino, bacillota, bacter and pseudo, and 32 for cyano. The
  paired difference from the primary is −0.5911 nats [−0.660, −0.519] and −8.63 recall percentage points
  [−10.26, −7.06].

The context-free arm trails the primary by −0.6309 nats [−0.712, −0.546] and −3.43 recall points
[−4.83, −1.98]. By frame, it scores:

| frame | rows | AA-space IG (nats) | hit@10 |
|---|--:|--:|--:|
| actino | 717 | 2.0100 | 0.8982 |
| bacillota | 410 | 2.2087 | 0.9122 |
| bacter | 294 | 2.3185 | 0.9422 |
| cyano | 12 | 3.2624 | 1.0000 |
| pseudo | 896 | 2.0008 | 0.8828 |

### rbcL

| model | AA-space IG (nats) | hit@10 |
|---|---|---|
| uniform reference | 0.0000 | 0.1000 |
| genetic code alone | 1.1957 | — |
| antiGen PSSM | 1.0613 [0.704, 1.381] | 0.8392 [0.809, 0.866] |
| antiGen, published 32-epoch budget | 3.2771 [3.072, 3.461] | 0.9090 [0.883, 0.930] |
| antiGen, 64-epoch budget | 3.3783 [3.174, 3.563] | 0.9117 [0.888, 0.932] |
| context-free mutation–selection | 2.9075 [2.775, 3.028] | 0.9190 [0.901, 0.936] |
| primary | 3.5903 [3.406, 3.758] | 0.9229 [0.906, 0.938] |

rbcL retains per-fixation outputs at both budgets (`report_epochs: [32, 64]`). The paired difference at
64 epochs is −0.2120 nats [−0.260, −0.169] and −1.12 recall percentage points [−2.09, −0.31]. At 32 epochs
it is −0.3132 nats [−0.363, −0.267] and −1.40 points [−2.54, −0.53]. The selected epoch is the budget
boundary, 64, and information gain increased by 0.101 nats from epochs 32 to 64. A longer run could narrow
the gap; this experiment does not establish convergence.

The context-free arm trails the primary by −0.6829 nats [−0.747, −0.620], the context-dependence analysis's
gain from context (0.68 nats in nucleotide space) carried onto the amino-acid grid. Its recall gap, −0.39 points
[−1.07, +0.24], is within noise.

### SARS-CoV-2 spike S1

| model | AA-space IG (nats) | hit@10 |
|---|---|---|
| uniform reference | 0.0000 | 0.1000 |
| genetic code alone | 1.1787 | — |
| antiGen PSSM | −3.1366 [−3.412, −2.772] | 0.9142 [0.904, 0.923] |
| antiGen, published 32-epoch budget | 2.7593 [2.550, 2.947] | 0.9254 [0.905, 0.943] |
| antiGen, 64-epoch budget | 2.8204 [2.608, 3.016] | 0.9336 [0.917, 0.948] |
| context-free mutation–selection | 2.4846 [2.374, 2.586] | 0.9125 [0.899, 0.923] |
| primary | 2.8230 [2.672, 2.971] | 0.9334 [0.921, 0.943] |

Spike retains per-fixation outputs at both budgets (`report_epochs: [32, 64]`). At 64 epochs (selected epoch 60),
antiGen and the primary are statistically indistinguishable: −0.0027 nats [−0.073, +0.061] and +0.03 recall
percentage points [−0.56, +0.79]. At the published 32-epoch budget (selected epoch 29), antiGen trails the
primary by −0.0637 nats [−0.130, −0.003] and −0.80 recall points [−1.92, +0.28].

The context-free arm trails the primary by −0.3384 nats [−0.451, −0.235] and −2.09 recall percentage points
[−2.65, −1.53].

### What the context-free arm shows

- **Recall.** On top-10% recall, one fitness profile per site comes close to the primary and matches or beats
  antiGen across all three proteins: 90.1% against 93.5% and 86.6% on S9, 91.9% against 92.3% and 91.2% on rbcL,
  and 91.3% against 93.3% and 93.4% on spike.
- **Information gain.** It trails the primary by 0.63 nats on S9, 0.68 on rbcL and 0.34 on spike, and trails
  64-epoch antiGen by 0.13, 0.47 and 0.34 nats.
- **Reading.** Most realized substitutions land in the top 10% of a model that knows only which residues each site
  tolerates. What context buys is concentrating probability on the substitution that actually occurs, which recall
  can't see and information gain can.

The intervals measure sampling over the held-out clades for these fitted models. There are no repeated
training seeds, and checkpoint selection used the same held-out split that is reported here. The
bootstrap neither measures run-to-run variability nor corrects for checkpoint selection. It is therefore
not an independent test-set estimate after model selection.

## Reproduce

Run commands from the repository root. The following rebuilds all three committed tables using the laptop
dependencies in `requirements.txt`:

```bash
snakemake --cores 1 benchmark
# The same analysis can run independently of the root workflow:
snakemake --snakefile benchmark/benchmark.smk --cores 1 benchmark_tables
```

### Prepare the inputs

The standalone workflow reads existing corpus, tree and checkpoint files at the manifest paths. It does
not fetch them or train either primary. If these files are absent, the root workflow can fetch the
protein analyses' pinned inputs and saved checkpoints:

```bash
snakemake --cores 1 \
  s9/data/substitutions.jsonl.zst rubisco/data/substitutions.jsonl.zst \
  s9/data/auspice/{actino,bacillota,bacter,cyano,pseudo}.auspice.json \
  rubisco/data/auspice/rbcL.auspice.json \
  s9/data/weights/s9.safetensors rubisco/data/weights/rubisco.safetensors \
  --config retrain=false

snakemake --snakefile benchmark/benchmark.smk --cores 1 benchmark_examples
```

Fetching uses the analyses' S3 settings and credentials. The second command writes the antiGen examples,
PSSM profiles and common `examples/rows.json` index under `benchmark/data/{s9,rubisco}/`. Copy the same
pinned corpora, trees, checkpoints and generated examples to the GPU checkout, preserving their paths.
Existing copies of those inputs on conatus can be reused. The benchmark verifies corpus and checkpoint
pins and checks reconstructed parent sequences against the corpus.

### Run on a GPU host

Use a CUDA environment with the manifold revision pinned in each manifest's `primary` block and access to
the ESM-C base model. antiGen additionally needs its pinned checkout and PyTorch, numpy, pandas, biopython
and PyYAML. `PY` selects the interpreter for antiGen and the CPU builders; `PRIMARY_PY` can select a
separate manifold environment. `ANTIGEN_SRC` selects the upstream antiGen checkout. Install Snakemake in
the environment selected by `SNAKEMAKE`, or put it on `PATH`.

On conatus, enter the repository checkout and set those paths for its environments. Then run:

```bash
# Plan both datasets, including primary checkpoint scoring.
bash benchmark/scripts/run_benchmark.sh all --dry-run --printshellcmds

# Run all three, or replace all with s9, rubisco or spike.
bash benchmark/scripts/run_benchmark.sh all
```

The wrapper runs `benchmark_full`, writes fresh results under `benchmark/data/`, and resumes incomplete
jobs on the next invocation. It assigns one shared GPU resource, so primary scoring and antiGen training
run one at a time. `CORES` defaults to 4; `DEVICE` defaults to `cuda` and controls both primary scoring and antiGen. Logs are in
`logs/benchmark/{s9,rubisco,spike}/`.

To point at existing host files without copying them, pass Snakemake configuration overrides:

```bash
bash benchmark/scripts/run_benchmark.sh s9 --config \
  benchmark_s9_corpus=/path/to/substitutions.jsonl.zst \
  benchmark_s9_checkpoint=/path/to/model.safetensors
```

The corresponding rbcL keys begin `benchmark_rubisco_`. Recipe paths use `benchmark_s9_config` or
`benchmark_rubisco_config`; tree paths are declared per frame in the manifests. Path overrides do not
change the expected file contents. `benchmark_primary_batch_size` adjusts primary scoring batch size.

Individual stages are available through the standalone workflow:

```bash
# Score only the two primary checkpoints, building the common row indices if needed.
snakemake --snakefile benchmark/benchmark.smk benchmark_primary --cores 1 --resources gpu=1

```

### The context-free arm (laptop)

The context-free arm needs no GPU. It reads the corpora, trees and primary checkpoints at their manifest paths
(the checkpoint only for its mutation head), and for S9 the GTDB r226 taxonomy at
`s9/data/gtdb/bac120_taxonomy_r226.tsv.gz`, which is checked against the manifest's sha256. Each frame's run
writes the same raw `rows.json` as antiGen's runs, so a full join (`benchmark_full`) includes it. To add it to the
committed scores without antiGen's runs or the primary's scores, use the join's `--add-arm` mode. It requires the
examples index to be byte-identical to the one the committed scores were joined on.

```bash
snakemake --snakefile benchmark/benchmark.smk --cores 1 \
  benchmark/data/s9/runs/context_free/{actino,bacillota,bacter,cyano,pseudo}/rows.json \
  benchmark/data/rubisco/runs/context_free/rbcL/rows.json
for protein in s9 rubisco; do
  python benchmark/scripts/build_scores.py --manifest benchmark/source-data/$protein/benchmark.yaml \
    --runs benchmark/data/$protein/runs --index benchmark/data/$protein/examples/rows.json \
    --add-arm context_free --scores benchmark/source-data/$protein/scores.json \
    --out benchmark/data/$protein/scores.json
  cp benchmark/data/$protein/scores.json benchmark/source-data/$protein/scores.json
done
snakemake --snakefile benchmark/benchmark.smk --cores 1 benchmark_tables
```

`python benchmark/scripts/score_context_free.py self-test` checks the amino-acid projection against a brute-force
sum over a toy parent's candidates, the rank counts against manifold's midrank, the exclusion of residues without
a column, and the family majority over a toy tree.

### Promote the results

Copy `benchmark/data/` back from the GPU host if it ran in a separate checkout. Inspect the fresh
`benchmark/data/{s9,rubisco}/benchmark.json` tables before promoting their validated scores and curves:

```bash
for protein in s9 rubisco spike; do
  cp "benchmark/data/$protein/scores.json" "benchmark/source-data/$protein/scores.json"
done
for frame in actino bacillota bacter cyano pseudo; do
  cp "benchmark/data/s9/runs/antigen/$frame/curve.jsonl" \
    "benchmark/source-data/s9/curves/antigen.$frame.jsonl"
done
cp benchmark/data/rubisco/runs/antigen/rbcL/curve.jsonl \
  benchmark/source-data/rubisco/curves/antigen.rbcL.jsonl
cp benchmark/data/spike/runs/antigen/spike/curve.jsonl \
  benchmark/source-data/spike/curves/antigen.spike.jsonl
snakemake --cores 1 benchmark
```

Commit the promoted scores, curves, rebuilt tables and any deliberate manifest changes together. The
antiGen weights are not part of the published seam; its per-fixation outputs and training curves are. The
context-free arm's one-line curves are not promoted, since it has no training curve.

## Validation of this reorganization

On 2026-10-24, both primaries were independently evaluated on conatus's H100 from the checkpoint and
config hashes in the manifests, using manifold `b7d54500306e5b2eaab5a621fcfd30a1fa9316ed` (a commit from
before manifold's public release, whose history is not public), PyTorch
2.9.1+cu128 and batch size 64. The resulting scores reproduced both headline means and confidence
intervals above. Their provenance is recorded in `scores.json` and `benchmark.json` under
`_meta.primary_source`. The existing antiGen predictions and curves were retained, so the comparison
isolates this reorganization and independent primary scoring from antiGen retraining.

On 2026-11-18 the context-free arm was added on the laptop (see
[the lab note](../notes/2026-11-18-context-free-benchmark.md)). The examples index rebuilt there is byte-identical
to the one the committed scores were joined on. `build_scores.py --add-arm` added the arm and changed no other
column, and the existing arms' table entries are unchanged. The full dry run now has 27 jobs: the six
context-free runs join the original 21.

The standalone Snakemake table build and the complete 21-job dry run passed on conatus. A two-epoch
antiGen smoke run exercised the relocated trainer and source checks. The regression tests cover row
pairing, provenance, candidate geometry, epoch budgets and the reported benchmark numbers. With pytest
installed, run them from this directory's `tests/` folder:

```bash
cd benchmark/tests
python -m pytest -q --rootdir . --confcutdir .
```
