# Benchmark: antiGen and the primary substitution models

Compare [antiGen](https://github.com/evo-design/antiGen) with the primary S9 and rbcL models on the same
held-out amino-acid substitutions. This analysis owns the benchmark workflow, scripts, manifests and
results for both proteins. It uses the pinned corpora, trees and primary checkpoints maintained by
[`s9/`](../s9/README.md) and [`rubisco/`](../rubisco/README.md).

## Layout

```text
benchmark.smk                # both proteins: examples, checkpoint scoring, antiGen runs, joins and tables
scripts/
  build_examples.py          # pinned corpus + trees -> aligned antiGen examples and held-out row index
  score_primary.py           # pinned primary checkpoint -> independent amino-acid-space scores
  train_antigen.py            # antiGen's models and loss, with per-epoch evaluation and checkpoint selection
  run_benchmark.sh            # primary scoring + antiGen + joined scores on a GPU host
  build_scores.py             # validate and join every model on identical held-out rows
  build_table.py              # committed scores -> means, paired differences and clade bootstrap intervals
source-data/{s9,rubisco}/     # VERSIONED
  benchmark.yaml             # inputs, pins, models, training budgets, anchors and bootstrap settings
  scores.json                # promoted per-fixation results
  curves/                    # promoted antiGen curves, one per alignment frame
  benchmark.json             # table built from scores.json
data/{s9,rubisco}/           # GITIGNORED: examples, row index, model outputs and joined scores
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

S9 requires five antiGen models because its phylum alignments have different coordinate frames; the
primary is one model trained across all five phyla. rbcL uses one model on each side. The tables retain
per-frame summaries so S9's uneven sample sizes remain visible: cyano contributes only 12 held-out rows.

Both comparisons also differ in training information and model scale. antiGen learns from amino-acid
changes alone, with no codon input or synonymous-change signal, and trains roughly 0.43–0.47 million
parameters from scratch. The primaries fine-tune pretrained ESM-C 600M and use codons, contextual mutation
rates and synonymous records. The results compare these complete methods on the same data split; they
do not isolate the contribution of architecture, pretraining, the genetic code or pooling across phyla.

## Reproduce

Run commands from the repository root. The following rebuilds both committed tables using the laptop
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
  s9/data/weights/s9_crossphylum.safetensors rubisco/data/weights/rubisco.safetensors \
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

# Run both, or replace all with s9 or rubisco.
bash benchmark/scripts/run_benchmark.sh all
```

The wrapper runs `benchmark_full`, writes fresh results under `benchmark/data/`, and resumes incomplete
jobs on the next invocation. It assigns one shared GPU resource, so primary scoring and antiGen training
run one at a time. `CORES` defaults to 4; `DEVICE` defaults to `cuda` and controls both primary scoring and antiGen. Logs are in
`logs/benchmark/{s9,rubisco}/`.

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

### Promote the results

Copy `benchmark/data/` back from the GPU host if it ran in a separate checkout. Inspect the fresh
`benchmark/data/{s9,rubisco}/benchmark.json` tables before promoting their validated scores and curves:

```bash
for protein in s9 rubisco; do
  cp "benchmark/data/$protein/scores.json" "benchmark/source-data/$protein/scores.json"
done
for frame in actino bacillota bacter cyano pseudo; do
  cp "benchmark/data/s9/runs/antigen/$frame/curve.jsonl" \
    "benchmark/source-data/s9/curves/antigen.$frame.jsonl"
done
cp benchmark/data/rubisco/runs/antigen/rbcL/curve.jsonl \
  benchmark/source-data/rubisco/curves/antigen.rbcL.jsonl
snakemake --cores 1 benchmark
```

Commit the promoted scores, curves, rebuilt tables and any deliberate manifest changes together. The
antiGen weights are not part of the published seam; its per-fixation outputs and training curves are.
