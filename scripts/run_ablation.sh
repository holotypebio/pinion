#!/usr/bin/env bash
# Dispatcher for a model ablation, shared by the S9 and rubisco analyses. Reads
# <analysis>/source-data/ablation/ablation.yaml (the single source of truth for arms + overrides), trains each
# `train: true` arm and then scores every arm into <analysis>/data/ablation/<id>/ with the SAME overrides it was
# trained with (eval-card takes its flags from the config, not from the checkpoint). Resumable at both steps: an
# arm whose curve already reaches its own train.steps is not retrained, and one whose strat.json exists is not
# re-scored.
#
#   LANES=1  (default)  one arm at a time
#   LANES=N  (>1)       N arms concurrently; lane g runs on GPU g % <n GPUs>, so lanes > GPUs share a GPU
#
# The GPUs are every GPU nvidia-smi lists, or the ones named in CUDA_VISIBLE_DEVICES if it is set: e.g.
# CUDA_VISIBLE_DEVICES=1 keeps a dispatcher on GPU 1, so two dispatchers can split a multi-GPU host.
#
# On one 80 GB H100 the S9 recipe peaks at ~31 GB, so two lanes fit; the rbcL recipe peaks at ~46 GB, so it
# runs one lane.
#
# Run from the repo root, with the analysis as the one argument (s9 or rubisco):
#     setsid nohup bash scripts/run_ablation.sh s9 > logs/s9/ablation.out 2>&1 < /dev/null &
#
# Env: MANIFOLD_SRC / MANIFOLD_BIN / PY (default ~/manifold-ablation), LANES, DRY_RUN=1, SMOKE=1, ARMS_ONLY,
# SMOKE_EVAL_ARMS.
#
# SMOKE=1 is the pre-flight: every training arm for 20 steps under a _smoke run name, plus a `base` arm with
# NO overrides (so the default path is exercised end to end — its step-0 test_nonsyn_ig must land on the
# committed card curve's step-0 value), then an eval of the aa and mu_uniform smoke checkpoints (the two arms
# whose eval path is new: amino-acid candidates and the no-mu-head checkpoint guard; SMOKE_EVAL_ARMS overrides
# the list). Nothing in smoke touches the real run dirs or the real <analysis>/data/ablation/ outputs.
set -euo pipefail

ANALYSIS="${1:?usage: run_ablation.sh <analysis>   (s9 or rubisco)}"
ANALYSIS="${ANALYSIS%/}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ABLATION="$ANALYSIS/source-data/ablation/ablation.yaml"
[[ -f "$ABLATION" ]] || { echo "ERROR: no $ABLATION" >&2; exit 2; }
MANIFOLD_SRC="${MANIFOLD_SRC:-$HOME/manifold-ablation/src}"
MANIFOLD_BIN="${MANIFOLD_BIN:-$HOME/manifold-ablation/.venv/bin/manifold}"
PY="${PY:-$HOME/manifold-ablation/.venv/bin/python}"
LANES="${LANES:-1}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
SMOKE_EVAL_ARMS="${SMOKE_EVAL_ARMS:-aa mu_uniform}"   # smoke-scored arms (default: the two whose eval path is new)

mkdir -p "logs/$ANALYSIS" "$ANALYSIS/data/runs" "$ANALYSIS/data/ablation"
[[ -d "$MANIFOLD_SRC/manifold" ]] || { echo "ERROR: MANIFOLD_SRC=$MANIFOLD_SRC has no manifold/ package" >&2; exit 2; }
[[ -x "$MANIFOLD_BIN" ]] || { echo "ERROR: MANIFOLD_BIN=$MANIFOLD_BIN not executable" >&2; exit 2; }

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then                  # the GPUs this dispatcher may use
  IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
  NGPU="$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')" || NGPU=0   # || : no nvidia-smi (DRY_RUN on a laptop)
  [[ "${NGPU:-0}" -ge 1 ]] || NGPU=1
  mapfile -t GPUS < <(seq 0 $((NGPU-1)))
fi
NGPU=${#GPUS[@]}

# Guards: the corpus on disk must be the pinned corpus (record count + decompressed sha256) and the primary's
# weights must match the model pin. The manifold tree's ref is then logged beside the one the manifest names.
"$PY" - "$ABLATION" "$ANALYSIS" <<'PYEOF'
import hashlib, io, pathlib, sys
import yaml
import zstandard as zstd

d = yaml.safe_load(open(sys.argv[1]))
root = pathlib.Path(sys.argv[2])
c = d["corpus"]; path = root / c["path"]
r = zstd.ZstdDecompressor().stream_reader(open(path, "rb"))
data = io.TextIOWrapper(r, encoding="utf-8").read()
n = data.count("\n"); sha = hashlib.sha256(data.encode()).hexdigest()
assert n == c["records"], f"corpus {path}: {n} records, pin expects {c['records']}"
assert sha == c["decompressed_sha256"], f"corpus {path}: sha {sha[:16]} != pin {c['decompressed_sha256'][:16]}"
print(f"corpus OK: {n} records, sha {sha[:16]}…", file=sys.stderr)

w = d["weights"]; wp = root / w["path"]     # the primary arm is scored from these
if wp.exists():
    h = hashlib.sha256()
    with open(wp, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    assert h.hexdigest() == w["sha256"], f"{wp}: sha {h.hexdigest()[:16]} != pin {w['sha256'][:16]}"
    print(f"primary weights OK: {wp} sha {w['sha256'][:16]}…", file=sys.stderr)
else:
    print(f"WARNING: {wp} missing — the primary arm cannot be scored (fetch it first)", file=sys.stderr)
PYEOF

echo "manifold ref: $(cd "$MANIFOLD_SRC/.." && git rev-parse --short HEAD 2>/dev/null || echo '(not a git tree)') " \
     "| manifest says $("$PY" -c "import yaml;print(yaml.safe_load(open('$ABLATION'))['manifold_ref'])")"

# Emit one TSV row per arm: "<id>\t<train 0|1>\t<run>\t<ckpt>\t<steps>\t<overrides...>".
# `steps` is the arm's own train.steps (its override, else the base config's) — what "complete" means for it.
mapfile -t ARMS < <("$PY" - "$ABLATION" "$SMOKE" "$ANALYSIS" <<'PYEOF'
import pathlib, sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
smoke = sys.argv[2] == "1"
shared = d.get("shared_overrides") or {}
base = yaml.safe_load(open(pathlib.Path(sys.argv[3]) / d["base_config"]))
base_steps = base["train"]["steps"]
base_run = base["train"]["run_name"]
fmt = lambda v: str(v).lower() if isinstance(v, bool) else str(v)

arms = list(d["arms"])
if smoke:                                  # + the unmodified base recipe: the default path, end to end
    arms = [a for a in arms if a.get("train")]
    arms.append({"id": "base", "label": "base recipe (smoke only)", "train": True,
                 "run": base_run, "overrides": {}})
for a in arms:
    ov = dict(shared); ov.update(a.get("overrides") or {})
    train = bool(a.get("train"))
    run = a.get("run", base_run)
    steps = int(ov.get("train.steps", base_steps))
    if smoke:
        run = f"{run}_smoke"
        steps = 20
        ov.update({"train.steps": 20, "train.card_eval_steps": 10})
    if train:
        ov["train.run_name"] = run
        ckpt = f"data/runs/{run}/model.safetensors"
    else:
        ckpt = a["ckpt"]
    dotlist = " ".join(f"{k}={fmt(v)}" for k, v in ov.items())
    print(f"{a['id']}\t{int(train)}\t{run}\t{ckpt}\t{steps}\t{dotlist}")
PYEOF
)

# Optional subset: ARMS_ONLY="lambda1 aa" restricts the run to those arm ids (for adding one arm to an
# already-scored ablation without retraining the rest). Default empty = every arm, the usual full run.
if [[ -n "${ARMS_ONLY:-}" ]]; then
  _filtered=()
  for row in "${ARMS[@]}"; do
    IFS=$'\t' read -r _id _ <<< "$row"
    for want in $ARMS_ONLY; do [[ "$_id" == "$want" ]] && _filtered+=("$row"); done
  done
  [[ ${#_filtered[@]} -gt 0 ]] || { echo "ERROR: ARMS_ONLY='$ARMS_ONLY' matched no arm" >&2; exit 2; }
  ARMS=("${_filtered[@]}")
  echo "ARMS_ONLY='$ARMS_ONLY' -> ${#ARMS[@]} arm(s)"
fi

BASE_CONFIG="$("$PY" -c "import yaml;print(yaml.safe_load(open('$ABLATION'))['base_config'])")"

# complete <curve> <steps> — true when the card curve's last row reached <steps>.
complete() {
  [[ -f "$1" ]] && "$PY" -c "
import json,sys
rows=[json.loads(l) for l in open('$1') if l.strip()]
sys.exit(0 if rows and rows[-1]['step']>=$2 else 1)" 2>/dev/null
}

# run_arm <id> <train> <run> <ckpt> <steps> <overrides> <gpu> — train (if asked) then score one arm.
run_arm() {
  local id="$1" train="$2" run="$3" ckpt="$4" steps="$5" overrides="$6" gpu="$7"
  local log="logs/$ANALYSIS/ablation_${id}.txt"
  [[ "$SMOKE" == "1" ]] && log="logs/$ANALYSIS/ablation_smoke_${id}.txt"
  local env_pre=(env "CUDA_VISIBLE_DEVICES=$gpu" "PYTHONPATH=$MANIFOLD_SRC" WANDB_MODE=offline
                 TOKENIZERS_PARALLELISM=false)

  if [[ "$train" == "1" ]]; then
    if complete "$ANALYSIS/data/runs/$run/card_curve.jsonl" "$steps" && [[ -f "$ANALYSIS/$ckpt" ]]; then
      echo "[$id] SKIP train (complete at $steps steps)"
    else
      echo "[$id] TRAIN gpu=$gpu run=$run steps=$steps"
      if [[ "$DRY_RUN" == "1" ]]; then
        echo "       train-card --config $BASE_CONFIG $overrides"
      else
        local start; start=$(date +%s)
        set +e
        ( cd "$ANALYSIS" && "${env_pre[@]}" "$MANIFOLD_BIN" train-card --config "$BASE_CONFIG" $overrides ) > "$log" 2>&1
        local rc=$?
        set -e
        [[ $rc -ne 0 ]] && { echo "[$id] TRAIN FAILED rc=$rc (see $log)"; return $rc; }
        echo "[$id] trained in $(( ($(date +%s)-start)/60 )) min"
      fi
    fi
  fi

  if [[ "$SMOKE" == "1" ]] && ! grep -qw "$id" <<<"$SMOKE_EVAL_ARMS"; then
    echo "[$id] SKIP eval (smoke scores only: $SMOKE_EVAL_ARMS)"; return 0
  fi
  local out="data/ablation/$id"
  [[ "$SMOKE" == "1" ]] && out="data/ablation/smoke_$id"
  if [[ -f "$ANALYSIS/$out/strat.json" ]]; then
    echo "[$id] SKIP eval ($ANALYSIS/$out/strat.json exists)"; return 0
  fi
  echo "[$id] EVAL gpu=$gpu ckpt=$ckpt -> $ANALYSIS/$out"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "       eval-card --config $BASE_CONFIG --ckpt $ckpt --out-dir $out $overrides"; return 0
  fi
  local start; start=$(date +%s)
  set +e
  ( cd "$ANALYSIS" && mkdir -p "$out" && "${env_pre[@]}" "$MANIFOLD_BIN" eval-card --config "$BASE_CONFIG" \
      --ckpt "$ckpt" --out-dir "$out" $overrides ) >> "$log" 2>&1
  local rc=$?
  set -e
  [[ $rc -ne 0 ]] && { echo "[$id] EVAL FAILED rc=$rc (see $log)"; return $rc; }
  echo "[$id] scored in $(( ($(date +%s)-start)/60 )) min"
}

echo "=== $ANALYSIS model ablation: ${#ARMS[@]} arm(s), LANES=$LANES on GPU(s) ${GPUS[*]} (smoke=$SMOKE, dry_run=$DRY_RUN) ==="

if [[ "$LANES" -le 1 ]]; then
  for row in "${ARMS[@]}"; do
    IFS=$'\t' read -r id train run ckpt steps overrides <<< "$row"
    run_arm "$id" "$train" "$run" "$ckpt" "$steps" "$overrides" "${GPUS[0]}" || true
    [[ "$DRY_RUN" == "1" ]] || sleep 15              # let the GPU drain between arms
  done
else
  for lane in $(seq 0 $((LANES-1))); do
    (
      i=0
      for row in "${ARMS[@]}"; do
        if [[ $((i % LANES)) -eq $lane ]]; then
          IFS=$'\t' read -r id train run ckpt steps overrides <<< "$row"
          run_arm "$id" "$train" "$run" "$ckpt" "$steps" "$overrides" "${GPUS[$((lane % NGPU))]}" || true
        fi
        i=$((i+1))
      done
    ) &
  done
  wait
fi

[[ "$DRY_RUN" == "1" ]] && { echo "=== dry run: nothing was trained or scored ==="; exit 0; }

# Report what is still missing (covers both modes; re-run to retry).
MISSING=()
for row in "${ARMS[@]}"; do
  IFS=$'\t' read -r id train run ckpt steps _ <<< "$row"
  if [[ "$SMOKE" == "1" ]]; then
    complete "$ANALYSIS/data/runs/$run/card_curve.jsonl" "$steps" || MISSING+=("$id:curve")
    grep -qw "$id" <<<"$SMOKE_EVAL_ARMS" && [[ ! -f "$ANALYSIS/data/ablation/smoke_$id/strat.json" ]] && MISSING+=("$id:strat")
  else
    [[ "$train" == "1" ]] && { complete "$ANALYSIS/data/runs/$run/card_curve.jsonl" "$steps" || MISSING+=("$id:curve"); }
    [[ -f "$ANALYSIS/data/ablation/$id/strat.json" ]] || MISSING+=("$id:strat")
  fi
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  echo "=== ablation finished INCOMPLETE: ${MISSING[*]} (re-run to retry) ==="
  exit 1
fi
echo "=== ablation finished: all ${#ARMS[@]} arms trained and scored ==="
