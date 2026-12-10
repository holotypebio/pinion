#!/usr/bin/env bash
# Run the complete benchmark on this host, including scoring the existing primary checkpoints.
# Usage: bash benchmark/scripts/run_benchmark.sh [s9|rubisco|spike|all] [snakemake options...]
# Dry run: bash benchmark/scripts/run_benchmark.sh all --dry-run --printshellcmds
# GPU host: ssh conatus, enter this checkout, then run the same command there.
# PY runs antiGen and the CPU builders; PRIMARY_PY can point to a separate manifold environment.
# ANTIGEN_SRC is the pinned upstream checkout; DEVICE defaults to cuda for both models.
# Pass checkpoint/corpus path overrides via Snakemake's --config, for example:
#   --config benchmark_s9_checkpoint=/path/to/model.safetensors
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '2,9p' "${BASH_SOURCE[0]}"
    exit 0
fi

benchmark_analysis=all
if [[ $# -gt 0 && "$1" != -* ]]; then
    benchmark_analysis="${1%/}"
    shift
fi
case "$benchmark_analysis" in
    all) benchmark_targets=(benchmark_full) ;;
    s9|rubisco|spike) benchmark_targets=("benchmark/data/$benchmark_analysis/benchmark.json") ;;
    *) echo "usage: run_benchmark.sh [s9|rubisco|spike|all] [snakemake options...]" >&2; exit 2 ;;
esac

benchmark_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$benchmark_root"

# One shared GPU resource prevents primary scoring and antiGen runs from competing for memory.
# Snakemake tracks failed/incomplete jobs and resumes them on the next invocation.
exec "${SNAKEMAKE:-snakemake}" --snakefile benchmark/benchmark.smk \
    --cores "${CORES:-4}" --resources gpu=1 --rerun-incomplete \
    "${benchmark_targets[@]}" "$@"
