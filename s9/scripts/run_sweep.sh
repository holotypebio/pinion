#!/usr/bin/env bash
# Dispatcher for the S9 recipe sweep (λ × MLM-corpus). Reads s9/source-data/sweep/sweep.yaml (the
# single source of truth for arms + overrides) and trains each non-`reuse` arm whose card_curve.jsonl is missing
# or incomplete. Resumable: a complete arm (curve's last step >= train.steps) is skipped.
#
#   GPUS=1  (default)  sequential, one arm at a time           — a shared / single-GPU host
#   GPUS=N  (>1)       N parallel lanes, one arm per GPU        — a multi-GPU box (e.g. 8×A100); lane = idx % N
#
# Run from the repo root:
#     nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &      # single-GPU host
#     GPUS=8 MANIFOLD_SRC=~/manifold/src MANIFOLD_BIN=~/manifold/.venv/bin/manifold PY=~/manifold/.venv/bin/python \
#         nohup bash s9/scripts/run_sweep.sh > logs/s9/sweep.out 2>&1 &  # 8×A100
#
# Env: MANIFOLD_SRC / MANIFOLD_BIN / PY (default ~/manifold at the pinned ref), GPUS,
# DRY_RUN=1 (print every command without training), SMOKE=1 (20 steps in separate run dirs and logs).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SWEEP="s9/source-data/sweep/sweep.yaml"
MANIFOLD_SRC="${MANIFOLD_SRC:-$HOME/manifold/src}"
MANIFOLD_BIN="${MANIFOLD_BIN:-$HOME/manifold/.venv/bin/manifold}"
PY="${PY:-$HOME/manifold/.venv/bin/python}"
GPUS="${GPUS:-1}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"

[[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: GPUS must be a positive integer" >&2; exit 2; }
[[ -d "$MANIFOLD_SRC/manifold" ]] || { echo "ERROR: MANIFOLD_SRC=$MANIFOLD_SRC has no manifold/ package" >&2; exit 2; }
[[ -x "$MANIFOLD_BIN" ]] || { echo "ERROR: MANIFOLD_BIN=$MANIFOLD_BIN not executable" >&2; exit 2; }
[[ "$DRY_RUN" == "1" ]] || mkdir -p logs/s9 s9/data/runs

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

BASE_CONFIG="$("$PY" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["base_config"])' "$SWEEP")"

# Emit one TSV row per arm-to-train: "<id>\t<run>\t<steps>\t<overrides...>".
# Capture Python's status before reading the rows; Bash 3 supports this on laptops too.
ARM_ROWS="$("$PY" - "$SWEEP" "$SMOKE" <<'PYEOF'
import pathlib, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
base = yaml.safe_load(open(pathlib.Path("s9") / d["base_config"]))
shared = d.get("shared_overrides") or {}
smoke = sys.argv[2] == "1"
fmt = lambda v: str(v).lower() if isinstance(v, bool) else str(v)
for a in d["arms"]:
    if a.get("reuse"): continue
    ov = dict(shared); ov.update(a.get("overrides") or {})
    run = a["run"] + ("_smoke" if smoke else "")
    if smoke:
        ov.update({"train.steps": 20, "train.card_eval_steps": 10})
    ov["train.run_name"] = run
    steps = int(ov.get("train.steps", base["train"]["steps"]))
    print(f"{a['id']}\t{run}\t{steps}\t" + " ".join(f"{k}={fmt(v)}" for k, v in ov.items()))
PYEOF
)"
ARMS=()
while IFS= read -r row; do
  [[ -z "$row" ]] || ARMS+=("$row")
done <<< "$ARM_ROWS"

complete() {
  [[ -f "$1" ]] && "$PY" - "$1" "$2" <<'PYEOF'
import json, sys
try:
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    complete = bool(rows) and rows[-1]["step"] >= int(sys.argv[2])
except (OSError, ValueError, KeyError, TypeError):
    complete = False
sys.exit(0 if complete else 1)
PYEOF
}

# train_one <id> <run> <steps> <overrides> <gpu> — one arm on one GPU; returns its status.
train_one() {
  local id="$1" run="$2" steps="$3" overrides="$4" gpu="$5"
  local curve="s9/data/runs/$run/card_curve.jsonl" log="logs/s9/sweep_${id}.txt" start
  [[ "$SMOKE" == "1" ]] && log="logs/s9/sweep_smoke_${id}.txt"
  local -a arm_overrides command
  read -r -a arm_overrides <<< "$overrides"
  command=(env "CUDA_VISIBLE_DEVICES=$gpu" "PYTHONPATH=$MANIFOLD_SRC" WANDB_MODE=offline
           TOKENIZERS_PARALLELISM=false "$MANIFOLD_BIN" train-card --config "$BASE_CONFIG" "${arm_overrides[@]}")
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'mkdir -p %q && ( cd %q &&' logs/s9 s9
    printf ' %q' "${command[@]}"
    printf ' ) > %q 2>&1\n' "$log"
    return 0
  fi
  if complete "$curve" "$steps"; then
    echo "[$id] SKIP complete ($curve)"; return 0
  fi
  echo "[$id] TRAIN gpu=$gpu run=$run steps=$steps"
  start=$(date +%s)
  set +e
  ( cd s9 && "${command[@]}" ) > "$log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then echo "[$id] FAILED rc=$rc (see $log)"; return $rc; fi
  echo "[$id] DONE gpu=$gpu run=$run in $(( ($(date +%s)-start)/60 )) min"
}

echo "=== S9 recipe sweep: ${#ARMS[@]} arm(s), GPUS=$GPUS (smoke=$SMOKE, dry_run=$DRY_RUN) ==="

if [[ "$GPUS" -le 1 || "$DRY_RUN" == "1" ]]; then
  i=0
  for row in "${ARMS[@]}"; do
    IFS=$'\t' read -r id run steps overrides <<< "$row"
    train_one "$id" "$run" "$steps" "$overrides" "$((i % GPUS))" || true
    i=$((i+1))
    [[ "$DRY_RUN" == "1" ]] || sleep 15
  done
else
  # Parallel: one lane per GPU; lane g runs arms idx%GPUS==g sequentially. All lanes run concurrently.
  for g in $(seq 0 $((GPUS-1))); do
    (
      i=0
      for row in "${ARMS[@]}"; do
        if [[ $((i % GPUS)) -eq $g ]]; then
          IFS=$'\t' read -r id run steps overrides <<< "$row"
          train_one "$id" "$run" "$steps" "$overrides" "$g" || true
        fi
        i=$((i+1))
      done
    ) &
  done
  wait
fi

[[ "$DRY_RUN" == "1" ]] && { echo "=== dry run: nothing was trained ==="; exit 0; }

# Report any arms whose curve is still incomplete (covers both modes).
INCOMPLETE=()
for row in "${ARMS[@]}"; do
  IFS=$'\t' read -r id run steps _ <<< "$row"
  c="s9/data/runs/$run/card_curve.jsonl"
  complete "$c" "$steps" || INCOMPLETE+=("$id")
done

if [[ ${#INCOMPLETE[@]} -gt 0 ]]; then
  echo "=== sweep finished WITH INCOMPLETE ARMS: ${INCOMPLETE[*]} (re-run to retry) ==="
  exit 1
fi
echo "=== sweep finished: all ${#ARMS[@]} arms complete ==="
