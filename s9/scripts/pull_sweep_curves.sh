#!/usr/bin/env bash
# Pull the current (possibly partial) sweep card curves from the training host into the committed seam
# s9/source-data/sweep/curves/<arm>.jsonl, mapping run_name -> arm id via sweep.yaml. Safe to re-run as the
# run progresses: lever arms are copied at whatever length they've reached; the anchor is only copied once it
# is COMPLETE (step 20000), so the full reference line (currently the conatus curve) stays intact meanwhile.
#
#   HOST=ubuntu@64.181.198.137 REMOTE=~/nsp bash s9/scripts/pull_sweep_curves.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO_ROOT"
HOST="${HOST:?set HOST=user@ip}"
REMOTE="${REMOTE:-~/nsp}"
SWEEP="s9/source-data/sweep/sweep.yaml"
CURVES="s9/source-data/sweep/curves"
ANCHOR_ID="$(python3 -c "import yaml;print(yaml.safe_load(open('$SWEEP'))['anchor'])")"

# emit "<arm_id>\t<run_name>" for every arm
mapfile -t ROWS < <(python3 -c "
import yaml
d=yaml.safe_load(open('$SWEEP'))
for a in d['arms']: print(a['id']+'\t'+a['run'])
")

mkdir -p "$CURVES"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r arm run <<< "$row"
  remote="$REMOTE/s9/data/runs/$run/card_curve.jsonl"
  # does the remote curve exist, and (for the anchor) is it complete?
  laststep=$(ssh -o ConnectTimeout=20 "$HOST" "tail -1 $remote 2>/dev/null | grep -oE '\"step\": [0-9]+' | grep -oE '[0-9]+' || echo ''")
  if [ -z "$laststep" ]; then
    # No remote curve. The anchor keeps its committed reference (conatus) until the Lambda anchor completes;
    # any other arm's local curve is now ORPHANED (the run was reset/not started) — drop it so the figure
    # never shows stale data for an arm that has no current run.
    if [ "$arm" = "$ANCHOR_ID" ]; then
      echo "  $arm: no remote yet — keeping the committed reference curve"
    elif [ -f "$CURVES/$arm.jsonl" ]; then
      rm -f "$CURVES/$arm.jsonl"; echo "  $arm: no remote curve — removed orphaned local curve"
    else
      echo "  $arm: (no remote curve yet — skip)"
    fi
    continue
  fi
  if [ "$arm" = "$ANCHOR_ID" ] && [ "$laststep" -lt 20000 ]; then
    echo "  $arm: Lambda anchor still partial (step $laststep) — keeping the complete reference curve"; continue
  fi
  scp -q "$HOST:$remote" "$CURVES/$arm.jsonl"
  echo "  $arm: pulled ($(wc -l < "$CURVES/$arm.jsonl") rows, last step $laststep)"
done
echo "done. rebuild the figure: snakemake --cores 1 viz/card-curve/data/s9-sweep.json"
