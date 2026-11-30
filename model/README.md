# Model stage: a substitution predictor for any protein

`model.smk` trains and scores the substitution predictor for every protein listed under `proteins:` in
[`config.yaml`](../config.yaml). The steps are:

1. Fetch the protein's pinned upstream trees and pool them into one training corpus.
2. Co-train ESMC against a narrow MLM rehearsal corpus built from the same trees.
3. Score the model with the held-out report card, then carry per-branch fitness and per-node log-probabilities back
   onto the trees.

Training and scoring run with [`manifold`](https://github.com/holotypebio/manifold) on a CUDA GPU host. Everything
else runs on a laptop. Each protein's own analyses (`s9/s9.smk`, `rubisco/rubisco.smk`) start from this stage's
outputs and never run manifold.

## A protein

A protein is a top-level directory with three committed files, plus one entry in `config.yaml`:

```
<protein>/
  configs/<protein>.yaml          # the manifold recipe (train-card / eval-card config)
  source-data/corpus.pin.yaml     # each source's corpus + tree on S3 (sha256, bytes, analysis), the narrow MLM sha
  source-data/model.pin.yaml      # the trained weights on S3, keyed by <protein>
  source-data/fitness-effects/    # the committed eval seam, promoted by hand (strat, dfe, card_curve, branch_fitness)
  data/                           # GITIGNORED: everything below
```

```yaml
# config.yaml
proteins:
  s9:
    sources: [actino, bacillota, bacter, cyano, pseudo]   # pooled in this order
    scored: [actino]                                      # default: all sources
  rubisco:
    sources: [rbcL]
```

- **Sources.** A source is one upstream tree from the `substitutions` repo. Each has a `corpus_<src>` asset (its
  `substitutions.jsonl.zst`) and an `auspice_<src>` asset (its labeled `auspice.json`) in the corpus pin. The
  auspice entry also records `analysis`, the tree's node_id namespace:
  `node_id = sha256("{analysis}|{name}")[:20]`, the same hash as the corpus `child_id`.
- **Pooling.** Every protein is a pool, and a single tree is a pool of one. The sources' records are
  concatenated in config order and given the recipe's `data.group`, so the pool trains under one shared κ.
  Records that already carry that tag pass through byte for byte. Rubisco's one source is tagged
  `rubisco-nt-full-rbcL` upstream, so its pool is identical to its own corpus. The narrow MLM corpus is every
  train node of every source tree, deduplicated in the same order. Both corpora therefore depend on the source
  order, and both are checked against shas (`mlm_narrow` in the corpus pin; the pool in each ablation manifest).
- **Scored trees.** For each tree in `scored`, the GPU host scores every branch (branch fitness, from an uncapped
  per-branch corpus) and forwards every node (per-site log-probabilities). The laptop then annotates the tree.
  Each scored tree gets its own dump, `logp.<src>.npz`, because each tree has its own alignment columns. Branch
  IDs never collide across trees, so all scored trees share one `branch_fitness.json`.
- **Names.** The model is named after the protein. The recipe's `train.run_name` must be `<protein>`, which
  fixes the weights at `data/weights/<protein>.safetensors` and the run at `data/runs/<protein>/`. The weights'
  S3 URL is whatever `<protein>/source-data/model.pin.yaml` names, with the card curve beside it:
  - rubisco: `s3://holotypebio-pinion/rubisco/weights/` (public);
  - S9: `s3://holotypebio-pinion/s9/weights/` (public).

  `model.smk` checks the recipe at parse time: `run_name`, `out_dir:
  data/runs`, `corpus: data/substitutions.jsonl.zst`, `mlm_data: data/mlm/narrow.faa.zst`.

The files under `<protein>/data/`:

| file | rule | where |
|---|---|---|
| `<src>.jsonl.zst`, `auspice/<src>.auspice.json` | `model_fetch_corpus`, `model_fetch_auspice` (sha-verified) | laptop |
| `substitutions.jsonl.zst` | `model_pool_corpus`: the training corpus | laptop |
| `mlm/narrow.faa.zst` | `model_narrow_mlm_corpus` (checked against `mlm_narrow`) | laptop |
| `auspice/<src>.scoring.jsonl.zst` (+ `.stats.json`) | `model_scoring_corpus`: one scored tree, every branch | laptop |
| `scoring.jsonl.zst` | `model_pool_scoring_corpus`: the scored trees pooled | laptop |
| `runs/<protein>/`, `weights/<protein>.safetensors` | `model_train_card` → `model_select_ckpt` → `model_export_weights` (or `model_fetch_weights`) | host |
| `bundle/{strat,dfe}.json`, `bundle/card_curve.jsonl` | `model_eval_card` | host |
| `bundle/branch_fitness.json` | `model_score_gamma` | host |
| `bundle/logp.<src>.npz` | `model_dump_logp`, per scored tree | host |
| `auspice/<src>.fitness.auspice.json` | `model_annotate_auspice`, from the committed `branch_fitness.json` | laptop |

The GPU rules exist only under `--config gpu=true`. On the laptop, their outputs synced back from the host are
plain inputs, so a laptop build can never schedule a GPU job or delete its output. The host exports fresh weights
locally, and the laptop pins and uploads them, so the host needs no AWS sign-in. The eval seam has no producing
rule: the GPU outputs land in `data/bundle/` and are promoted by hand.

Each protein gets four targets:

| target | where | what |
|---|---|---|
| `<protein>_inputs` | laptop | fetch and build everything the host needs, and list it in `data/host-inputs.txt` |
| `<protein>_gpu` | host, `--config gpu=true` | the eval bundle, branch fitness and per-node log-probabilities |
| `<protein>_publish_weights` | laptop | pin freshly trained weights in `model.pin.yaml` and upload them |
| `<protein>_auspice_fitness` | laptop | the scored trees annotated with `branch_fitness` and `cumulative_fitness` |

## Reproduce

Every command runs from the repo root: the laptop checkout, or `~/pinion` on the host. Snakemake
reads everything after `--config` as config entries, so targets go before it. In every laptop shell, set:

```bash
P=rubisco                            # the protein: s9, rubisco, ...
HOST=ubuntu@<ip>                     # ssh destination of the GPU host
export AWS_PROFILE=holotype          # holotype AWS access only; skip without it
```

Without that profile in `~/.aws/config`, skip the `export`: an unknown profile makes every `aws` command fail,
even unsigned ones. Instead, put `aws_no_sign_request=true` in each laptop command's `--config`, alongside any
other settings: `--config retrain=false aws_no_sign_request=true`. A second `--config` silently replaces the first.
That reaches only the public bucket, which today holds everything rubisco's laptop steps fetch.

There are two paths, and only steps 2 and 5 differ between them:

- **`retrain=true`** (the default) trains on the host.
- **`retrain=false`** scores the pinned weights.

### 1. Laptop setup (once)

```bash
brew install python@3.12 awscli zstd                          # macOS: Python 3.12, AWS CLI v2, zstd
git clone https://github.com/holotypebio/pinion.git && cd pinion
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                                # snakemake, numpy, torch (CPU/MPS), ...
git clone https://github.com/holotypebio/manifold.git ../manifold  # source of the host's manifold installs
aws sso login --profile holotype                                # about weekly
aws sts get-caller-identity
```

The last three lines are for the GPU path and for holotype AWS access. A laptop that only rebuilds a protein's
corpus, fetches its inputs and weights, and runs its laptop analyses needs neither.

Laptop blocks read from one bucket, **`holotypebio-pinion`**, which is public. For each protein it holds:
- the input tree, labeled tree and corpus from the [substitutions prep stage](../substitutions/README.md);
- the trained weights and card curve;
- the per-node dump of each scored tree (`logp.rbcL.npz`, `logp.actino.npz`). Each is pinned as `logp_{src}` in
  `model.pin.yaml`; a laptop fetches it with `model_fetch_logp`, and `{protein}_publish_weights` republishes it
  with the weights.

For S9 it also holds the broad MLM corpus the sweep reads (`rehearsal` in the corpus pin). Without credentials, use
`aws_no_sign_request=true` as above.

Publishing needs write access to `holotypebio-pinion`, for weights and prep builds alike. No access keys are stored
anywhere.

Rubisco's corpus and weights pins moved to `holotypebio-pinion` on 2026-11-20 with unchanged bytes. A checkout that
fetched the corpus before then needs a one-time `snakemake --cm rubisco/data/rbcL.jsonl.zst`; without it, the changed
URL makes Snakemake re-fetch the corpus and rebuild everything downstream of it. The fetched weights carry no such
record, so they need nothing.

S9's pins moved there on 2026-11-22: the corpora and weights with unchanged bytes, and the labeled trees re-pinned
because their display metadata changed. A checkout that fetched them before then should re-fetch the labeled trees
(`s9/data/auspice/*.auspice.json`). For the corpora, run a one-time `snakemake --cm s9/data/{actino,bacillota,bacter,cyano,pseudo}.jsonl.zst`,
which avoids the same re-fetch and rebuild.

### 2. Fetch and build the inputs (laptop)

```bash
snakemake --cores 4 ${P}_inputs                          # retrain=true
snakemake --cores 4 ${P}_inputs --config retrain=false   # retrain=false: also the pinned weights + card curve
```

This fetches and sha-verifies every source, then builds the pool, the narrow MLM corpus and the scoring corpora.
Under `retrain=false` it also downloads and sha-verifies the pinned weights. It writes the list of files to stage
on the host to `$P/data/host-inputs.txt`. The list covers the GPU rules' inputs and every input of the prep chain
behind them. After changing a prep script or a pin, re-run this step before staging.

### 3. Stage the GPU host (once per host, again after code or input changes)

The host needs a CUDA GPU with 80 GB. It needs neither an AWS sign-in nor GitHub access: code and inputs reach
it by rsync from the laptop, and results come back the same way. `rsync -a` keeps the laptop's mtimes, so
Snakemake on the host sees the inputs as up to date and schedules only the GPU jobs.

```bash
# laptop: manifold at the ref pinned in config.yaml (an exact-ref export, with its uv.lock), then the repo + inputs
REF=$(python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['manifold']['ref'])")
git -C ../manifold fetch --tags origin
git -C ../manifold archive --format=tar $REF | ssh $HOST 'mkdir -p ~/manifold && tar -x -C ~/manifold'
{ git ls-files; cat $P/data/host-inputs.txt; } | rsync -a --files-from=- . $HOST:pinion/
```

On the host, install uv, manifold's locked environment and Snakemake in its own venv. The `esmc` extra needs
Python 3.11. `esm` imports httpx, which the lock includes only for Python ≥ 3.12, so it is installed separately.
ESMC 600M downloads from Hugging Face (ungated) on first use.

```bash
# host
curl -LsSf https://astral.sh/uv/install.sh | sh
cd ~/manifold && ~/.local/bin/uv sync --extra esmc --python 3.11 && ~/.local/bin/uv pip install httpx && cd
~/.local/bin/uv venv ~/snakemake-venv --python 3.12
~/.local/bin/uv pip install --python ~/snakemake-venv/bin/python snakemake==9.27.0 pyyaml
```

### 4. Train, score and dump (host)

```bash
# host
P=rubisco
cd ~/pinion && mkdir -p logs/$P
export PATH=~/manifold/.venv/bin:$PATH CUDA_VISIBLE_DEVICES=0   # manifold's `manifold` and `python`; one GPU
~/snakemake-venv/bin/snakemake -n --cores 1 ${P}_gpu --config gpu=true                 # dry run: GPU jobs only
setsid nohup ~/snakemake-venv/bin/snakemake --cores 1 ${P}_gpu --config gpu=true \
    > logs/$P/gpu.out 2>&1 < /dev/null &
tail -f logs/$P/gpu.out
```

For `retrain=false`, use `--config gpu=true retrain=false` in both Snakemake lines. The dry run should then list
only:

- `model_eval_card`;
- `model_score_gamma`;
- one `model_dump_logp` per scored tree.

Under `retrain=true` it also lists `model_train_card`, `model_select_ckpt` and `model_export_weights`. If it lists
any fetch, pool or corpus job, staging is incomplete: repeat steps 2 and 3. With `CUDA_VISIBLE_DEVICES=0`, a
multi-GPU host still trains on one card. Otherwise HF Trainer would use DataParallel and double the effective batch.

`${P}_gpu` runs this chain:

- `model_train_card` (`retrain=true`): `manifold train-card` → `data/runs/$P/{checkpoint-*, card_curve.jsonl}`.
- `model_select_ckpt` → `best_ckpt.txt`: the saved step with the highest held-out `test_nonsyn_ig`.
- `model_export_weights` → `data/weights/$P.safetensors`, the selected checkpoint's `model.safetensors` only
  (~2.3 GB, without optimizer state).
- `model_eval_card` → `data/bundle/{strat.json, dfe.json, card_curve.jsonl}`. There is no `site.json`, because the
  compact substitutions schema carries no per-candidate alignment columns.
- `model_score_gamma` → `data/bundle/branch_fitness.json`: γ = κ·ℓ for every substitution of the pooled scoring
  corpus, summed per branch.
- `model_dump_logp` → `data/bundle/logp.<src>.npz`: every node's per-site 20-amino-acid log-probabilities.

Logs are in `logs/$P/<rule>.txt`.

### 5. Pull back, publish and promote (laptop)

```bash
# laptop
rsync -a $HOST:pinion/$P/data/bundle/ $P/data/bundle/

# retrain=true only: pull the trained weights and their card curve, then pin and upload them
mkdir -p $P/data/weights $P/data/runs/$P
rsync -a $HOST:pinion/$P/data/weights/$P.safetensors $P/data/weights/
rsync -a $HOST:pinion/$P/data/runs/$P/card_curve.jsonl $P/data/runs/$P/
snakemake --cores 1 ${P}_publish_weights

# promote the eval seam, then annotate the scored trees from it (gitignored)
mkdir -p $P/source-data/fitness-effects
cp $P/data/bundle/{strat.json,dfe.json,card_curve.jsonl,branch_fitness.json} $P/source-data/fitness-effects/
snakemake --cores 1 ${P}_auspice_fitness
```

`${P}_publish_weights` writes the new sha256 into `model.pin.yaml` (`verify_pin.py --record`), uploads the weights
and card curve to the pinned S3 key, and writes `data/weights/$P.s3.txt` as its receipt. Commit the promoted seam
together with `model.pin.yaml` after a retrain.

## Adding a protein

Take hemoglobin, with two upstream trees, as an example:

1. **Recipe:** `hemoglobin/configs/hemoglobin.yaml`. Start from `rubisco/configs/rubisco.yaml` (the S9 primary
   recipe), then set:
   - `data.group`: the pool's κ tag;
   - `train.run_name: hemoglobin`;
   - `train.project`;
   - `train.steps`: about one epoch, i.e. the train records divided by `batch_size`.

   Keep `save_steps` a multiple of `card_eval_steps`, because `model_select_ckpt` needs a card eval at a saved
   step. Memory grows with sequence length: rbcL (~475 aa) peaks at ~46–48 GB at batch 16, S9 (~130 aa) at ~31 GB.
2. **Corpus pin:** `hemoglobin/source-data/corpus.pin.yaml`. Each source needs both assets, with `sha256` and
   `bytes` of a gated build from the [substitutions prep stage](../substitutions/README.md), plus the input tree it
   was built from:

   ```yaml
   assets:
     tree_hba:                                   # the prep stage's input tree
       s3: "s3://holotypebio-pinion/hemoglobin/prep/hba/tree.json"
       sha256: "…"
       bytes: …
     corpus_hba:
       s3: "s3://holotypebio-pinion/hemoglobin/prep/hba/substitutions.jsonl.zst"
       sha256: "…"
       bytes: …
     auspice_hba:
       s3: "s3://holotypebio-pinion/hemoglobin/prep/hba/auspice.json"
       analysis: "<analysis>"                    # the tree's node_id namespace
       sha256: "…"
       bytes: …
     # … the same three for hbb …
     mlm_narrow:                                 # built locally; recorded on the first build (trust-on-first-use)
       path: "hemoglobin/data/mlm/narrow.faa.zst"
       sha256: "<recorded on first fetch>"
       bytes: 0
   ```

   Check `analysis` before the first build: a tree's `node_attrs.node_id.value` must equal
   `sha256("{analysis}|{name}")[:20]` for its nodes.
3. **Model pin:** `hemoglobin/source-data/model.pin.yaml`. The first `hemoglobin_publish_weights` fills in the
   sha:

   ```yaml
   assets:
     hemoglobin:
       s3: "s3://holotypebio-pinion/hemoglobin/weights/model.safetensors"
       sha256: "<recorded on first fetch>"
       bytes: 0
   ```
4. **Config:** add `hemoglobin: {sources: [hba, hbb]}` under `proteins:` in `config.yaml`, with `scored:` if only
   some trees should be scored. Add `hemoglobin/data/` to `.gitignore`.
5. **Run:** Reproduce steps 2–5 with `P=hemoglobin`. `snakemake -n --cores 1 hemoglobin_inputs` first checks the
   recipe and pins at parse time.

The protein's own analyses go in `hemoglobin/hemoglobin.smk`, included from the top-level `Snakefile` after
`model/model.smk`, with its globals prefixed (`HEMOGLOBIN_*`): all included files share one Python namespace.
They read the files in the table above as plain inputs, for example `hemoglobin/data/bundle/logp.hba.npz` and the
committed `hemoglobin/source-data/fitness-effects/`.
