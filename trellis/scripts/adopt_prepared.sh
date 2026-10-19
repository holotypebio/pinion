#!/usr/bin/env bash
# Adopt prepared trellis data that was COPIED onto this host (e.g. a GPU box) instead of built here, so Snakemake
# schedules only the GPU chain. Run from the repo root after copying trellis/data/{corpus,mlm,tables,eval} (and, for
# the scaling sweep, trellis/data/scaling/). Content is checked first: the corpus, MLM streams and trained.npz against
# source-data/derived.sha256, and oodval.npz against source-data/derived-oodval.sha256 (pin_derived.py; PREP_PY is a
# python with zstandard, default python3). Then every data-prep output is touched in DAG order, newer than its inputs:
# the upstream stamps -> corpus / MLM streams / tables / summary -> eval sets -> .derived-verified -> the scaling
# subsets and the derived core50 draw.
set -euo pipefail
D=trellis/data
PY=${PREP_PY:-python3}
for f in "$D/corpus/substitutions.jsonl.zst" "$D/corpus/summary.json" "$D/eval/trained.npz" "$D/tables" \
         "$D/mlm/full.faa.zst"; do
  [ -e "$f" ] || { echo "adopt_prepared: missing $f" >&2; exit 1; }
done
rel=(corpus/substitutions.jsonl.zst $(cd "$D" && ls mlm/*.faa.zst) eval/trained.npz)
"$PY" trellis/scripts/pin_derived.py trellis/source-data/derived.sha256 "$D" "${rel[@]}"
[ -e "$D/eval/oodval.npz" ] && "$PY" trellis/scripts/pin_derived.py trellis/source-data/derived-oodval.sha256 "$D" \
  eval/oodval.npz
mkdir -p "$D/upstream"
touch "$D/upstream/.verified"
[ -e "$D/eval/oodval.npz" ] && touch "$D/upstream/.oodval-verified"
sleep 1
touch "$D/corpus/substitutions.jsonl.zst" "$D/corpus/summary.json" "$D"/mlm/*.faa.zst "$D/tables"
sleep 1
touch "$D/eval/trained.npz"
[ -e "$D/eval/oodval.npz" ] && touch "$D/eval/oodval.npz"
sleep 1
touch "$D/.derived-verified"
sleep 1
[ -d "$D/scaling" ] && find "$D/scaling" -type f -exec touch {} +
[ -e "$D/eval/core50.npz" ] && touch "$D/eval/core50.npz"
echo "adopted prepared data under $D"
