#!/usr/bin/env bash
# Like with_gpu.sh, but takes every slot of one GPU: for a run that needs a whole device (an m26 trunk peaks at
# ~26-28 GiB, so on a 40 GB A100 it cannot share with another m26 or an m5 fine-tune). A GPU with all its slots free is
# taken at once; otherwise the first free slot on a GPU not in AVOID_GPUS (e.g. devices busy with hours-long jobs
# outside the workflow) is held while the same GPU's other slots are waited for (blocking, so the polling with_gpu.sh jobs cannot
# starve it). At most one whole-GPU job waits on a GPU (a per-GPU lock), so two of them never hold one slot each and
# wait on each other.
#
#   NGPU=8 GPU_SLOTS=2 AVOID_GPUS="0 1 2" bash trellis/scripts/with_gpu_whole.sh <command...>
set -uo pipefail
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
SLOTS=${GPU_SLOTS:-1}
AVOID=" ${AVOID_GPUS:-} "
[ "$NGPU" -ge 1 ] || { echo "with_gpu_whole: no GPUs found" >&2; exit 1; }

run() {                                                 # holding every slot of GPU $1 on the fds in "${FDS[@]}"
  echo "with_gpu_whole: GPU $1 (all $SLOTS slots)" >&2
  shift
  CUDA_VISIBLE_DEVICES=$G "$@"
  rc=$?
  for fd in "${FDS[@]}"; do flock -u "$fd"; done
  exit $rc
}

while true; do
  for G in $(seq 0 $((NGPU - 1))); do                   # 1) a GPU with every slot free
    FDS=()
    for t in $(seq 0 $((SLOTS - 1))); do
      exec {fd}>"/tmp/trellis-gpu-$G-$t.lock"
      if flock -n "$fd"; then FDS+=("$fd"); else exec {fd}>&-; break; fi
    done
    [ "${#FDS[@]}" -eq "$SLOTS" ] && run "$G" "$@"
    for fd in "${FDS[@]}"; do flock -u "$fd"; exec {fd}>&-; done
  done
  for G in $(seq 0 $((NGPU - 1))); do                   # 2) hold a free slot and wait for its neighbours
    [[ "$AVOID" == *" $G "* ]] && continue
    exec {wfd}>"/tmp/trellis-gpu-$G-whole.lock"         # the one whole-GPU job allowed to wait on this GPU
    flock -n "$wfd" || { exec {wfd}>&-; continue; }
    for s in $(seq 0 $((SLOTS - 1))); do
      exec {fd}>"/tmp/trellis-gpu-$G-$s.lock"
      if flock -n "$fd"; then
        FDS=("$wfd" "$fd")
        for t in $(seq 0 $((SLOTS - 1))); do
          [ "$t" -eq "$s" ] && continue
          exec {fd2}>"/tmp/trellis-gpu-$G-$t.lock"
          flock "$fd2"
          FDS+=("$fd2")
        done
        run "$G" "$@"
      fi
      exec {fd}>&-
    done
    flock -u "$wfd"; exec {wfd}>&-
  done
  sleep 5
done
