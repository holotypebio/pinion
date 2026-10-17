#!/usr/bin/env bash
# Run a command pinned to one free GPU slot: CUDA_VISIBLE_DEVICES=<gpu> for the first unlocked
# /tmp/trellis-gpu-<gpu>-<slot>.lock among NGPU GPUs x GPU_SLOTS slots (flock; released when the command exits),
# waiting until one frees up. Snakemake's `--resources gpu=N` caps concurrency at N = NGPU x GPU_SLOTS; this picks
# the device. Pinning to ONE device matters: on a multi-GPU box the HF Trainer would otherwise DataParallel and
# double the effective batch.
#
#   NGPU=8 GPU_SLOTS=2 bash trellis/scripts/with_gpu.sh manifold train-card ...
set -uo pipefail
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
SLOTS=${GPU_SLOTS:-1}
[ "$NGPU" -ge 1 ] || { echo "with_gpu: no GPUs found" >&2; exit 1; }
while true; do
  for s in $(seq 0 $((SLOTS - 1))); do
    for g in $(seq 0 $((NGPU - 1))); do
      exec 9>"/tmp/trellis-gpu-$g-$s.lock"
      if flock -n 9; then
        echo "with_gpu: GPU $g slot $s" >&2
        CUDA_VISIBLE_DEVICES=$g "$@"
        rc=$?
        flock -u 9
        exit $rc
      fi
    done
  done
  sleep 5
done
