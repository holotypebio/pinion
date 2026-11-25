#!/usr/bin/env bash
# Run a command pinned to one free GPU slot: CUDA_VISIBLE_DEVICES=<gpu> for the first unlocked
# /tmp/trellis-gpu-<gpu>-<slot>.lock among NGPU GPUs x GPU_SLOTS slots (flock; released when the command exits),
# waiting until one frees up. Snakemake's `--resources gpu=N` caps concurrency at N = NGPU x GPU_SLOTS; this picks
# the device. Pinning to ONE device matters: on a multi-GPU box the HF Trainer would otherwise DataParallel and
# double the effective batch.
#
#   NGPU=8 GPU_SLOTS=2 bash trellis/scripts/with_gpu.sh manifold train-card ...
#
# A report card (report_card.py: inference, a few GiB, about a minute) takes slot index GPU_SLOTS only, one per GPU
# beside its training jobs: polling the training slots, cards waited hours behind training runs, and a card that took
# a training slot kept a whole-GPU job (with_gpu_whole.sh) off the GPU its own run had just freed.
set -uo pipefail
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
SLOTS=${GPU_SLOTS:-1}
ORDER=$(seq 0 $((SLOTS - 1)))
case " $* " in *report_card.py*) ORDER=$SLOTS ;; esac
[ "$NGPU" -ge 1 ] || { echo "with_gpu: no GPUs found" >&2; exit 1; }
while true; do
  for s in $ORDER; do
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
