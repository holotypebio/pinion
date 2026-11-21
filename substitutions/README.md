# Substitutions prep

This stage turns a protein source's phylogeny into the two files the model stage trains on:
- **the labeled tree** (`auspice.json`): every node carries a train/test label and an opaque `node_id`;
- **the substitutions corpus** (`substitutions.jsonl.zst`): one record per observed point substitution.

It rebuilds both from a pinned input tree and checks them byte for byte against the protein's corpus pin. So the
corpus the published model was trained on can be regenerated and verified from public data.

A protein takes part when it has `{protein}/configs/substitutions.yaml`. At present that is rubisco (source
`rbcL`).

## Pipeline

Rules are in `substitutions.smk`. Outputs go to `{protein}/data/prep/{src}/`, which is gitignored.

| rule | script | output |
|---|---|---|
| `subst_fetch_tree` | `aws s3 cp`, then `scripts/verify_pin.py --strict` | `auspice_unpruned.json`: the pinned input tree (`tree_{src}` in the corpus pin) |
| `subst_prune_tree` | `scripts/prune_tree.py` | `auspice_pruned.json`: at most `max_per_parent` (4) leaf children per parent |
| `subst_reroot_tree` | `scripts/reroot_tree.py` | `auspice_raw.json` + `reroot.json`: a passthrough here, as the trees are rooted upstream |
| `subst_branches` | `scripts/branches.py` | `branches_raw.tsv`: per-branch Hamming distance on `gene`, and divergence |
| `subst_split` | `scripts/train_test_split.py` | `branches.tsv`: held-out clades |
| `subst_label` | `scripts/label_auspice_json.py` | `auspice.json`: train/test on every node, and `node_id = sha256("{analysis}\|{name}")[:20]` |
| `subst_build` | `scripts/build_substitutions.py` | `substitutions.jsonl.zst` + `substitutions.stats.json` |
| `subst_meta` | `scripts/build_meta.py` | `meta.json`: input fingerprint and URL, git commit, settings, tree and corpus counts |
| `subst_gate` | `gate.py` | `gate.txt`: the receipt, written only when every check passes |
| `subst_publish` | `publish.py` | `publish.s3.txt`: the uploaded URLs and sha256s |

**The held-out split** walks back `mutations_back` (5) substitutions from randomly chosen tips (seed 42) and
marks whole clades as test, until `test_proportion` (0.1) of tips are held out. No clade may exceed
`max_clade_proportion` (0.01) of tips.

**The corpus** drops branches with more than `max_subs` (10) point substitutions and is written at zstd level 10.

**Settings** default to those values in `substitutions.smk`. A source may override them in its
`configs/substitutions.yaml` entry. The node_id namespace is the pin's `auspice_{src}.analysis`, so the corpus's
`child_id`s are the labeled tree's `node_id`s.

## Running

```bash
snakemake --cores 4 rubisco_prep            # fetch the pinned tree, rebuild, pass the gate
python -m pytest substitutions/tests -q     # unit tests for the scripts
```

Without AWS credentials, add `--config aws_no_sign_request=true`. The prep inputs and outputs are in a public
bucket.

Neither target is part of `all`, `rubisco` or `rubisco_inputs`. The model stage still fetches the corpus and
labeled tree from their pins, so this stage is a check on them, not a dependency.

## The gate

`gate.py` runs four checks, in order; the first failure stops it.
1. **Shared scripts.** `build_substitutions.py`, `genetic_code.py` and `provenance.py` must be identical to
   their copies in `scripts/vendor/`, which other rules use.
2. **Content digests.** The input tree, every intermediate and both outputs must match
   `{protein}/source-data/prep/{src}.sha256` (via `trellis/scripts/pin_derived.py`). A `.zst` is digested by its
   decompressed content, and the failure message lists every file that differs.
3. **Build record.** `meta.json` must match `{protein}/source-data/prep/{src}.meta.json`, apart from `source` and
   `build`.
4. **Pins.** The input tree, labeled tree and corpus must match their pins byte for byte
   (`scripts/verify_pin.py --strict`, which never records a placeholder).

If check 2 passes but check 4 fails on the corpus, the data is identical and only the zstd library differs. The
pinned corpus was written with zstandard 0.25.0 (libzstd 1.5.7); `requirements.txt` pins it. `gate.txt` records
the versions used.

## Public data

Inputs and outputs live in the public bucket `holotypebio-pinion`, under `{protein}/prep/{src}/`. They can be
read with `aws s3 cp --no-sign-request s3://holotypebio-pinion/...` or over https:

- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/auspice_unpruned.json — input tree
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/auspice.json — labeled tree
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/substitutions.jsonl.zst — corpus
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/meta.json — build record

Their sha256s are in `rubisco/source-data/corpus.pin.yaml`.

The input tree is archived here rather than fetched from Nextstrain, because a Nextstrain dataset changes bytes
with every re-upload. The browsable copy,
[nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL](https://nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL),
has the same tree and root sequence; only its display metadata differs. Downloaded and run through these scripts
(2026-11-20), it reproduced the pinned corpus byte for byte (`ab0cbc39…`), along with the held-out split. Only the
labeled tree's metadata differed.

`snakemake --cores 1 rubisco_publish_prep` uploads a gated build. It needs AWS credentials, and its rules are:
- the build must come from a clean checkout, so `meta.json` names a commit;
- each object carries its sha256 as metadata (`x-amz-meta-sha256`);
- an existing object is never overwritten with different content.

## Adding a source

1. Pin the input tree as `tree_{src}` at `<s3_prefix>/{protein}/prep/{src}/auspice_unpruned.json`, beside
   `auspice_{src}` and `corpus_{src}`.
2. Add the source to `{protein}/configs/substitutions.yaml` with its `gene`.
3. Commit the reference digests and `meta.json`.

This stage doesn't yet support rerooting or trimming, and it refuses a config that asks for either.
