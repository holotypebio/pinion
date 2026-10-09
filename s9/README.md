# S9: ribosomal protein S9 substitution analysis

Co-train an ESM-C substitution predictor on realized bacterial ribosomal-protein-S9 substitutions
(bac120 / PF00380.20), **pooled across four phyla** (actino + bacillota + bacter + cyano)
under a single shared kappa with contextual mu, against a broad MLM rehearsal corpus, then score it
with a held-out report card. This directory is the reproducible driver; the heavy co-train + scoring
runs with [`manifold`](https://github.com/pegasus-research/manifold) on a CUDA GPU host.

## Layout

```
configs/
  s9.yaml                 # vendored manifold recipe, clean arm (paths adjusted to this layout)
  s9_frozen.yaml          # vendored frozen-trunk baseline arm (defaults: [s9.yaml])
scripts/
  verify_pin.py           # sha256-verify a fetched asset against corpus.pin.yaml
  relabel_group.py        # relabel records to one shared group (pool -> single shared kappa)
  select_ckpt.py          # pick the best checkpoint by held-out test_nonsyn_ig
source-data/              # VERSIONED
  corpus.pin.yaml         # 5 per-phylum S3 corpora + rehearsal: sha256 + data-prep commit (the pin)
  bundle/                 # committed eval seam: strat.json, dfe.json, card_curve.jsonl
data/                     # GITIGNORED: fetched per-phylum corpora, pooled corpus, training runs
```

The **reproducibility seam** is `source-data/bundle/`. The GPU stage can't live in a laptop DAG, so
it runs out-of-band on a GPU host and only the small eval bundle is committed. Everything the
manuscript needs is downstream of that bundle.

Note: the compact `substitutions` schema carries no per-candidate alignment columns, so manifold's
`eval-card` skips the per-site forecast — the bundle is `{strat, dfe, card_curve}`, with no
`site.json`. That absence is expected.

## Reproduce

### Laptop (no GPU) — validate the seam / refresh the pinned inputs

```
pip install -r ../requirements.txt           # snakemake, pyyaml, numpy; aws CLI on PATH
snakemake --cores 1 s9                       # asserts source-data/bundle/ is present (no GPU)

# Fetch + sha256-verify the 5 pinned per-phylum corpora and pool them into one single-group corpus
# (needs AWS credentials until the bucket is public; set aws_no_sign_request: true in ../config.yaml).
# The pool target pulls the 5 per-phylum fetches automatically:
snakemake s9/data/substitutions.jsonl.zst s9/data/atlas-500k.faa.zst
```

### CUDA / H100 GPU host — (re)produce the eval bundle

manifold is a GPU-host tool (torch is pinned to CUDA 12.8; there is no Apple-Silicon path). Pin the
version in `../config.yaml` (`manifold.ref`). Install it, then run the three GPU rules:

```
# Python 3.11 is required for the esmc extra (the lock's `esm` pin splits at 3.12).
pip install "manifold[esmc] @ git+https://github.com/pegasus-research/manifold.git@<ref>" \
    --extra-index-url https://download.pytorch.org/whl/cu128
pip install httpx                            # esm imports it at load; not in the lock

# From the repo root, with the inputs fetched into s9/data/:
snakemake --cores 1 s9_train_card s9_select_ckpt s9_eval_card
```

- `s9_train_card` → `data/runs/s9_crossphylum/{checkpoint-*, card_curve.jsonl}` (3000 steps,
  contextual mu, ESM-C 600M; `WANDB_MODE=offline`). The committed recipe is the 80GB H100 batch-16
  recipe; on a 40GB GPU (e.g. an A100) override with `train.batch_size=8 optim.grad_accum=2` (same
  effective batch 16) and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Checkpoints are
  multi-GB and stay in gitignored `data/`.
- `s9_select_ckpt` → `data/runs/s9_crossphylum/best_ckpt.txt` (max held-out `test_nonsyn_ig`,
  restricted to steps that have a checkpoint on disk — best-checkpointing is load-bearing).
- `s9_eval_card` → writes the bundle to gitignored `data/bundle/{strat,dfe,card_curve}` (eval forward
  is fp32; use `--bs 16` on a 40GB GPU).

Promote the fresh bundle to the committed seam (the seam has no producing rule, so laptop builds
never try to regenerate it):

```
cp s9/data/bundle/{strat.json,dfe.json,card_curve.jsonl} s9/source-data/bundle/
git add s9/source-data/bundle s9/source-data/corpus.pin.yaml && git commit
```

The frozen-trunk baseline is the same flow with `configs/s9_frozen.yaml` (run name `s9_frozen`);
`manifold eval-card --ckpt init` gives the untrained ESM-C baseline. Once manifold ships on PyPI the
install shortens to `pip install manifold[esmc]`.
