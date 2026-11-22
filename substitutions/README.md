# Substitutions prep

This stage turns a protein source's phylogeny into the two files the model stage trains on:
- **the labeled tree** (`auspice.json`): every node carries a train/test label and an opaque `node_id`;
- **the substitutions corpus** (`substitutions.jsonl.zst`): one record per observed point substitution.

It rebuilds both from a pinned input tree and checks them byte for byte against the protein's corpus pin. So the
corpus the published model was trained on can be regenerated and verified from public data.

Its input is a finished tree. Pruning, the cap of four leaf children per node and rooting all happen in the
tree's own repo, as in the manuscript's Methods:
- [github.com/holotypebio/s9](https://github.com/holotypebio/s9) for the five S9 trees;
- [github.com/holotypebio/rubisco](https://github.com/holotypebio/rubisco) for rbcL.

This stage counts branches, holds out clades, labels the tree and builds the corpus.

A protein takes part when it has `{protein}/configs/substitutions.yaml`. At present that is S9 (sources `actino`,
`bacillota`, `bacter`, `cyano`, `pseudo`) and rubisco (source `rbcL`).

## Pipeline

Rules are in `substitutions.smk`. Outputs go to `{protein}/data/prep/{src}/`, which is gitignored.

| rule | script | output |
|---|---|---|
| `subst_fetch_tree` | `aws s3 cp`, then `scripts/verify_pin.py --strict` | `tree.json`: the pinned input tree, the tree repo's final tree (`tree_{src}` in the corpus pin) |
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
snakemake --cores 4 s9_prep                 # the same for the five S9 trees
python -m pytest substitutions/tests -q     # unit tests for the scripts
```

Without AWS credentials, run `snakemake --cores 4 rubisco_prep --config aws_no_sign_request=true`; the prep inputs
and outputs are in a public bucket. Put any other settings in that same `--config`, because a second `--config`
silently replaces the first. Also leave `AWS_PROFILE` unset unless you have that profile: an unknown profile makes
even unsigned `aws` commands fail.

No prep target is part of `all`, `{protein}` or `{protein}_inputs`. The model stage still fetches the corpus and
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

- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/tree.json — input tree
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/auspice.json — labeled tree
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/substitutions.jsonl.zst — corpus
- https://holotypebio-pinion.s3.us-east-2.amazonaws.com/rubisco/prep/rbcL/meta.json — build record

S9 has the same four files per phylum, under
`https://holotypebio-pinion.s3.us-east-2.amazonaws.com/s9/prep/{actino,bacillota,bacter,cyano,pseudo}/`.

The first three are pinned, with their sha256s, in `{protein}/source-data/corpus.pin.yaml`. `meta.json` is not
pinned: it records the commit and time of the published build.
- Its object metadata carries its sha256, like every published object.
- Apart from `source` and `build`, it equals the committed reference `{protein}/source-data/prep/{src}.meta.json`.
- Its `source.type` reads `local`, because `build_meta.py` has no S3 type. `source.url` gives the S3 URL the tree
  came from.

The input trees are also the browsable datasets on Nextstrain:
- [nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL](https://nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL);
- `nextstrain.org/groups/holotypebio/bac120-nt-full/{src}/PF00380.20` for S9.

They are pinned here rather than fetched from Nextstrain, because a dataset there can be re-uploaded, with new display
metadata for instance. To check that a Nextstrain copy is the pinned input tree:

```bash
nextstrain remote download https://nextstrain.org/groups/holotypebio/rubisco-nt-full/rbcL rbcL.json
python scripts/verify_pin.py --strict rubisco/source-data/corpus.pin.yaml tree_rbcL rbcL.json
```

If a copy differs only in its display metadata, it still gives the pinned corpus byte for byte. Run it through
`rubisco_prep` in a scratch clone, as `rubisco/data/prep/rbcL/tree.json`. The gate then stops at its content digests
and names only `tree.json` and `auspice.json`. The split, the branch table and the corpus all match.

`snakemake --cores 1 rubisco_publish_prep` (or `s9_publish_prep`) uploads a gated build. It needs AWS credentials, and its rules are:
- the build must come from a clean checkout, so `meta.json` names a commit;
- each object carries its sha256 as metadata (`x-amz-meta-sha256`);
- an existing object with different content is replaced, and the receipt (`publish.s3.txt`) records the sha256 it
  replaced.

The URLs are a convenience, and an object may be republished. The sha256s in the pins identify the bytes, so check
a download against them; `scripts/verify_pin.py --strict` does this on every fetch.

## Adding a source

1. Make the final tree in the tree's own repo: pruned, capped and rooted.
2. Pin it as `tree_{src}` at `<s3_prefix>/{protein}/prep/{src}/tree.json`, beside `auspice_{src}` and
   `corpus_{src}`.
3. Add the source to `{protein}/configs/substitutions.yaml` with its `gene`.
4. Commit the reference digests and `meta.json`.

This stage does no pruning, capping, rooting or trimming, and it refuses a config that asks for any of them.
