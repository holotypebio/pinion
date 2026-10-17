#!/usr/bin/env bash
# Train sweep arms sequentially in one GPU lane, outside Snakemake (same command + overrides as rule
# trellis_train). Resumable: an arm whose log already shows `train_runtime` is skipped. Run from the repo root on
# the GPU host; start one invocation per lane. Snakemake adopts the finished runs afterwards
# (`snakemake --touch trellis/data/runs/<run>/card_curve.jsonl`).
#
#   MANIFOLD=~/manifold-trellis/.venv/bin/manifold bash trellis/scripts/run_arms.sh mlm-full-s2 mlm-id83-s0 ...
set -uo pipefail
MANIFOLD=${MANIFOLD:-manifold}
PY=${PY:-python3}
mkdir -p logs/trellis/train
for run in "$@"; do
  log=logs/trellis/train/$run.txt
  if [ -f "$log" ] && grep -aq train_runtime "$log"; then echo "skip $run (done)"; continue; fi
  ov=$($PY - "$run" <<'EOF'
import sys, yaml
a = {x["id"]: x for x in yaml.safe_load(open("trellis/source-data/sweep.yaml"))["arms"]}[sys.argv[1]]
print(f"train.run_name={a['id']} train.seed={a['seed']} loss.lambda_subst={a['lambda']} "
      f"model.mu_head={a['mu_head']} data.mlm_data={a['mlm_data']}")
EOF
)
  echo "=== $run $(date)"
  ( cd trellis && WANDB_MODE=offline $MANIFOLD train-card --config configs/trellis.yaml $ov ) > "$log" 2>&1
  echo "    exit $? $(date)"
done
