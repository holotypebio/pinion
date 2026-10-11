#!/usr/bin/env bash
# Dispatcher for the S9 recipe sweep (λ × backbone-LR × MLM-corpus). Reads s9/source-data/sweep/sweep.yaml (the
# single source of truth for arms + overrides) and trains each non-`reuse` arm whose card_curve.jsonl is missing
# or incomplete. Resumable: a complete arm (curve's last step == train.steps) is skipped.
#
#   GPUS=1  (default)  sequential, one arm at a time           — a shared / single-GPU host (e.g. conatus)
#   GPUS=N  (>1)       N parallel lanes, one arm per GPU        — a multi-GPU box (e.g. 8×A100); lane = idx % N
#
# Run from the repo root:
#     nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &      # conatus
#     GPUS=8 MANIFOLD_SRC=~/manifold/src MANIFOLD_BIN=~/manifold/.venv/bin/manifold PY=~/manifold/.venv/bin/python \
#         nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &  # 8×A100
#
# Env: MANIFOLD_SRC (PYTHONPATH to the 65c6db7 tree), MANIFOLD_BIN, PY, GPUS, DRY_RUN=1, SMOKE=1.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SWEEP="s9/source-data/sweep/sweep.yaml"
MANIFOLD_SRC="${MANIFOLD_SRC:-$HOME/manifold-dfe/src}"
MANIFOLD_BIN="${MANIFOLD_BIN:-$HOME/manifold-s9/.venv/bin/manifold}"
PY="${PY:-$HOME/manifold-s9/.venv/bin/python}"
GPUS="${GPUS:-1}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"

mkdir -p logs/s9 s9/data/runs
[[ -d "$MANIFOLD_SRC/manifold" ]] || { echo "ERROR: MANIFOLD_SRC=$MANIFOLD_SRC has no manifold/ package" >&2; exit 2; }
[[ -x "$MANIFOLD_BIN" ]] || { echo "ERROR: MANIFOLD_BIN=$MANIFOLD_BIN not executable" >&2; exit 2; }

# Corpus guard: the file on disk must be the pinned 5-phylum pool (record count + decompressed sha256).
"$PY" - "$SWEEP" <<'PYEOF'
import sys, yaml, hashlib, io
import zstandard as zstd
d = yaml.safe_load(open(sys.argv[1]))
c = d["corpus"]; path = "s9/" + c["path"]
r = zstd.ZstdDecompressor().stream_reader(open(path, "rb"))
data = io.TextIOWrapper(r, encoding="utf-8").read()
n = data.count("\n"); sha = hashlib.sha256(data.encode()).hexdigest()
assert n == c["records"], f"corpus {path}: {n} records, pin expects {c['records']}"
assert sha == c["decompressed_sha256"], f"corpus {path}: sha {sha[:16]} != pin {c['decompressed_sha256'][:16]}"
print(f"corpus OK: {n} records, sha {sha[:16]}…", file=sys.stderr)
PYEOF

STEPS="$("$PY" -c "import yaml;print(yaml.safe_load(open('$SWEEP'))['shared_overrides']['train.steps'])")"
TARGET=$([[ "$SMOKE" == "1" ]] && echo 20 || echo "$STEPS")

# Emit one TSV row per arm-to-train: "<id>\t<run>\t<overrides...>"
mapfile -t ARMS < <("$PY" - "$SWEEP" <<'PYEOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
shared = d["shared_overrides"]
fmt = lambda v: str(v).lower() if isinstance(v, bool) else str(v)
for a in d["arms"]:
    if a.get("reuse"): continue
    ov = dict(shared); ov.update(a.get("overrides") or {})
    ov["train.run_name"] = a["run"]
    print(f"{a['id']}\t{a['run']}\t" + " ".join(f"{k}={fmt(v)}" for k, v in ov.items()))
PYEOF
)

# train_one <id> <run> <overrides> <gpu>  — one arm on one GPU; continue-on-failure (returns rc).
train_one() {
  local id="$1" run="$2" overrides="$3" gpu="$4"
  if [[ "$SMOKE" == "1" ]]; then
    run="${run}_smoke"
    overrides="$(sed "s/train.run_name=[^ ]*/train.run_name=${run}/" <<<"$overrides") train.steps=20 train.card_eval_steps=10"
  fi
  local curve="s9/data/runs/$run/card_curve.jsonl"
  if [[ -f "$curve" ]] && "$PY" -c "
import json,sys
rows=[json.loads(l) for l in open('$curve') if l.strip()]
sys.exit(0 if rows and rows[-1]['step']>=$TARGET else 1)" 2>/dev/null; then
    echo "[$id] SKIP complete ($curve)"; return 0
  fi
  echo "[$id] TRAIN gpu=$gpu run=$run"
  [[ "$DRY_RUN" == "1" ]] && { echo "       CUDA_VISIBLE_DEVICES=$gpu $overrides"; return 0; }
  local log="logs/s9/sweep_${id}.txt" start; start=$(date +%s)
  set +e
  ( cd s9 && CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$MANIFOLD_SRC" WANDB_MODE=offline TOKENIZERS_PARALLELISM=false \
      "$MANIFOLD_BIN" train-card --config configs/s9_crossphylum.yaml $overrides ) > "$log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then echo "[$id] FAILED rc=$rc (see $log)"; return $rc; fi
  echo "[$id] DONE gpu=$gpu run=$run in $(( ($(date +%s)-start)/60 )) min"
}

echo "=== S9 recipe sweep: ${#ARMS[@]} arm(s), GPUS=$GPUS (steps=$STEPS, smoke=$SMOKE, dry_run=$DRY_RUN) ==="

if [[ "$GPUS" -le 1 ]]; then
  FAILED=()
  for row in "${ARMS[@]}"; do
    IFS=$'\t' read -r id run overrides <<< "$row"
    train_one "$id" "$run" "$overrides" 0 || FAILED+=("$id")
    sleep 15
  done
else
  # Parallel: one lane per GPU; lane g runs arms idx%GPUS==g sequentially. All lanes run concurrently.
  for g in $(seq 0 $((GPUS-1))); do
    (
      i=0
      for row in "${ARMS[@]}"; do
        if [[ $((i % GPUS)) -eq $g ]]; then
          IFS=$'\t' read -r id run overrides <<< "$row"
          train_one "$id" "$run" "$overrides" "$g" || true
        fi
        i=$((i+1))
      done
    ) &
  done
  wait
  FAILED=()
fi

# Report any arms whose curve is still incomplete (covers both modes).
INCOMPLETE=()
for row in "${ARMS[@]}"; do
  IFS=$'\t' read -r id run _ <<< "$row"
  [[ "$SMOKE" == "1" ]] && run="${run}_smoke"
  c="s9/data/runs/$run/card_curve.jsonl"
  "$PY" -c "
import json,sys
try: rows=[json.loads(l) for l in open('$c') if l.strip()]
except FileNotFoundError: sys.exit(1)
sys.exit(0 if rows and rows[-1]['step']>=$TARGET else 1)" 2>/dev/null || INCOMPLETE+=("$id")
done

if [[ ${#INCOMPLETE[@]} -gt 0 ]]; then
  echo "=== sweep finished WITH INCOMPLETE ARMS: ${INCOMPLETE[*]} (re-run to retry) ==="
  exit 1
fi
echo "=== sweep finished: all ${#ARMS[@]} arms complete ==="
