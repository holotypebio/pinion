#!/usr/bin/env bash
# Adopt prepared trellis data that was COPIED onto this host (e.g. a GPU box) instead of built here, so Snakemake
# schedules only verification + the GPU chain. Creates the upstream fetch stamp and touches every data-prep output in
# DAG order (stamp -> corpus / MLM streams / tables / summary -> eval sets), newer than their inputs. Run from the
# repo root after copying trellis/data/{corpus,mlm,tables,eval}. Content is still checked: rule
# trellis_verify_derived digests the corpus, MLM streams and eval sets against source-data/derived.sha256 before any
# training job can start.
set -euo pipefail
D=trellis/data
for f in "$D/corpus/substitutions.jsonl.zst" "$D/corpus/summary.json" "$D/eval/trained.npz" "$D/tables" \
         "$D/mlm/full.faa.zst"; do
  [ -e "$f" ] || { echo "adopt_prepared: missing $f" >&2; exit 1; }
done
mkdir -p "$D/upstream"
touch "$D/upstream/.verified"
sleep 1
touch "$D/corpus/substitutions.jsonl.zst" "$D/corpus/summary.json" "$D"/mlm/*.faa.zst "$D/tables"
sleep 1
touch "$D"/eval/*.npz
rm -f "$D/.derived-verified"
echo "adopted prepared data under $D (run: snakemake trellis_verify_derived)"
