#!/usr/bin/env bash
# Stage a COMPLETE recipe sweep from the GPU host in s9/data/sweep/curves/<arm>.jsonl.
# All arms must download, parse, and reach their manifest step targets before replacing the previous stage.
# A missing or partial remote run leaves both the previous stage and the committed curves untouched.
# Uses Bash 3-compatible syntax so the laptop's /bin/bash works on macOS.
#
#   HOST=user@host bash s9/scripts/pull_sweep_curves.sh
# Env: HOST (required), REMOTE (default ~/next-step-prediction), PY (default python3).
# Promote the validated stage explicitly, then rebuild: see s9/README.md.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
HOST="${HOST:?set HOST=user@host}"
REMOTE="${REMOTE:-~/next-step-prediction}"
PY="${PY:-python3}"
SWEEP="s9/source-data/sweep/sweep.yaml"
STAGE_ROOT="s9/data/sweep"
CURVES="$STAGE_ROOT/curves"

# Command substitution propagates manifest errors; no mapfile or process-substitution reader is needed.
ROWS="$("$PY" - "$SWEEP" <<'PYEOF'
import re, sys, yaml
manifest = yaml.safe_load(open(sys.argv[1]))
seen = set()
for arm in manifest["arms"]:
    aid, run = arm["id"], arm["run"]
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in (aid, run)):
        raise SystemExit(f"invalid arm id or run name: {aid!r}, {run!r}")
    if aid in seen:
        raise SystemExit(f"duplicate arm id: {aid}")
    seen.add(aid)
    print(f"{aid}\t{run}")
if not seen:
    raise SystemExit("sweep manifest has no arms")
PYEOF
)"

mkdir -p "$STAGE_ROOT"
SCRATCH="$(mktemp -d "$STAGE_ROOT/.pull.XXXXXX")"
INCOMING="$SCRATCH/curves"
PREVIOUS="$SCRATCH/previous"
mkdir -p "$INCOMING"

cleanup() {
  local status=$?
  # If installing the validated directory failed, put the previous stage back.
  if [[ -d "$PREVIOUS" && ! -e "$CURVES" ]]; then
    mv "$PREVIOUS" "$CURVES" || return 1
  fi
  rm -rf "$SCRATCH"
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

while IFS=$'\t' read -r arm run; do
  remote="${REMOTE%/}/s9/data/runs/$run/card_curve.jsonl"
  echo "  $arm: downloading $remote"
  scp -q -o ConnectTimeout=20 "$HOST:$remote" "$INCOMING/$arm.jsonl" || {
    echo "ERROR: could not fetch $arm; previous staged curves were preserved" >&2
    exit 1
  }
done <<< "$ROWS"

"$PY" - "$SWEEP" "$INCOMING" <<'PYEOF'
import json, math, pathlib, sys, yaml

manifest = yaml.safe_load(open(sys.argv[1]))
base = yaml.safe_load(open(pathlib.Path("s9") / manifest["base_config"]))
curves = pathlib.Path(sys.argv[2])
for arm in manifest["arms"]:
    overrides = dict(manifest.get("shared_overrides") or {})
    overrides.update(arm.get("overrides") or {})
    target = int(overrides.get("train.steps", base["train"]["steps"]))
    path = curves / f"{arm['id']}.jsonl"
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        steps = [row["step"] for row in rows]
        if not steps or any(not isinstance(step, (int, float)) or not math.isfinite(step) for step in steps):
            raise ValueError("no valid step sequence")
        if any(right <= left for left, right in zip(steps, steps[1:])):
            raise ValueError("steps are not strictly increasing")
        if steps[-1] < target:
            raise ValueError(f"only reached step {steps[-1]}, expected {target}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"ERROR: {arm['id']}: {error}; previous staged curves were preserved")
    print(f"  {arm['id']}: complete ({len(rows)} rows, final step {steps[-1]})")
print(f"validated all {len(manifest['arms'])} sweep arms")
PYEOF

# Swap directories only after every download and validation succeeds. The EXIT trap restores the old
# directory if the second move fails; neither step touches source-data/.
[[ ! -e "$CURVES" ]] || mv "$CURVES" "$PREVIOUS"
mv "$INCOMING" "$CURVES"
echo "staged complete sweep in $CURVES/"
echo "Promote explicitly: cp $CURVES/*.jsonl s9/source-data/sweep/curves/"
echo "Then rebuild: snakemake --cores 1 s9"
