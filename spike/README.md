# Spike: SARS-CoV-2 spike S1 substitution analysis

Co-train an ESMC 600M substitution predictor on realized substitutions in the SARS-CoV-2 **spike S1** region
(685 amino acids; Viridian curated global phylogeny, analysis `viral-spike`), against a narrow spike-specific
MLM rehearsal corpus. This applies the [S9 primary](../s9/README.md) recipe unchanged: λ=0.5, ~1 epoch
(10,000 steps at batch 16), contextual μ, one κ, block dropout off, mask-only MLM.

## Layout

```text
configs/
  spike.yaml              # manifold recipe = s9/configs/s9.yaml with group/run_name/project set for spike
source-data/              # VERSIONED
  corpus.pin.yaml         # the one source, spike: labeled tree (+ analysis) and corpus on S3 + narrow MLM sha
  model.pin.yaml          # trained weights on S3, keyed by protein: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json
  ablation/               # manuscript ablation arms (primary, lambda1, aa): ablation.yaml + scores.json,
                          #   curves/ (promoted seam) + ablation.json (rebuilt table)
data/                     # GITIGNORED: corpora, tree, runs, weights, bundles
spike.smk                 # laptop ablation table and bundle-join rules (included by root Snakefile)
```

The model itself comes from the shared [model stage](../model/README.md) (`model/model.smk`, entry
`proteins.spike` in `config.yaml`). The cross-model comparison against antiGen and the context-free baseline
lives in [`benchmark/`](../benchmark/README.md) (`benchmark/source-data/spike/`).

> Note: Unlike S9 and rbcL, the spike corpus, tree and trained weights in `corpus.pin.yaml` and `model.pin.yaml`
> currently point to the private `pegasus-training-data` and `pegasus-model-weights` buckets rather than the
> public `holotypebio-pinion` bucket.

## Dataset and training

- **Inputs:** 188,978 substitution records (154,268 train / 34,710 test; 93,966 train and 22,320 test
  nonsynonymous) from a 2,245,309-tip tree (3,118,749 nodes, 685 aa S1 region, 81 held-out clades; 80 clades
  carry held-out nonsynonymous substitutions).
- **Steps:** 10,000 steps at batch 16 = 1.04 epochs; learned κ = 0.9237.

## Model ablation

The committed [ablation seam](source-data/ablation/ablation.json) backs the three Pinion spike rows in Table 1
(`tbl:model-comparison`) using 2,000 held-out-clade bootstrap draws (seed 0):

| arm | AA-space IG (nats) | AA-space recall@10% | Δ IG vs primary |
|---|---:|---:|---:|
| `primary` (λ=0.5, 1 epoch) | 2.8230 [2.672, 2.971] | 0.9334 [0.921, 0.943] | — |
| `lambda1` (pure substitution, λ=1) | 2.7939 [2.646, 2.933] | 0.9289 [0.915, 0.940] | −0.0291 [−0.046, −0.013] |
| `aa` (amino-acid-space training) | 2.9029 [2.750, 3.052] | 0.9375 [0.924, 0.949] | +0.0798 [+0.042, +0.112] |

Rebuild the ablation table from the committed per-fixation scores with no GPU or AWS credentials:

```bash
snakemake --cores 1 spike
```
