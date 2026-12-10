# antiGen versus checkpointed primary models, in a shared amino-acid candidate pool.
# Run from the repository root, either via Snakefile or with -s benchmark/benchmark.smk.
# The default target rebuilds committed tables using only their committed per-row scores.
# benchmark_full explicitly builds examples, scores primary checkpoints, trains antiGen,
# joins their rows, and writes fresh tables under benchmark/data/. It never promotes them.

import os as benchmark_os
import yaml as benchmark_yaml

BENCHMARK_ANALYSES = ["s9", "rubisco", "spike"]
BENCHMARK_SOURCE = "benchmark/source-data"
BENCHMARK_WORK = "benchmark/data"
BENCHMARK_MANIFESTS = {}
for _benchmark_analysis in BENCHMARK_ANALYSES:
    with open(f"{BENCHMARK_SOURCE}/{_benchmark_analysis}/benchmark.yaml") as _benchmark_fh:
        BENCHMARK_MANIFESTS[_benchmark_analysis] = benchmark_yaml.safe_load(_benchmark_fh)

BENCHMARK_PYTHON = config.get("benchmark_python", benchmark_os.environ.get("PY", "python3"))
BENCHMARK_PRIMARY_PYTHON = config.get(
    "benchmark_primary_python", benchmark_os.environ.get("PRIMARY_PY", BENCHMARK_PYTHON))
BENCHMARK_ANTIGEN_SOURCE = config.get(
    "benchmark_antigen_source", benchmark_os.environ.get("ANTIGEN_SRC", benchmark_os.path.expanduser("~/antiGen")))
BENCHMARK_DEVICE = config.get("benchmark_device", benchmark_os.environ.get("DEVICE", "cuda"))
BENCHMARK_THREADS = int(config.get("benchmark_threads", 4))
BENCHMARK_BATCH_SIZE = int(config.get("benchmark_primary_batch_size", 64))


def benchmark_manifest(analysis):
    return f"{BENCHMARK_SOURCE}/{analysis}/benchmark.yaml"


def benchmark_artifact(analysis, name):
    """Host path overrides never alter the pinned contents checked by the scoring scripts."""
    manifest = BENCHMARK_MANIFESTS[analysis]
    default = manifest["corpus"]["path"] if name == "corpus" else manifest["primary"][name]
    return config.get(f"benchmark_{analysis}_{name}", default)


def benchmark_runs(analysis, filename):
    manifest = BENCHMARK_MANIFESTS[analysis]
    return [f"{BENCHMARK_WORK}/{analysis}/runs/{arm['id']}/{frame}/{filename}"
            for arm in manifest["arms"] for frame in sorted(manifest["frames"])]


rule benchmark_tables:
    """Laptop default: reproduce all committed benchmark tables, with no model dependencies."""
    input:
        expand("benchmark/source-data/{analysis}/benchmark.json", analysis=BENCHMARK_ANALYSES),


rule benchmark_examples:
    """Prepare all antiGen examples and the identical held-out row index used by both models."""
    input:
        expand("benchmark/data/{analysis}/examples", analysis=BENCHMARK_ANALYSES),


rule benchmark_primary:
    """Score all pinned primary checkpoints, without retraining or reading ablation scores."""
    input:
        expand("benchmark/data/{analysis}/primary/scores.json", analysis=BENCHMARK_ANALYSES),


rule benchmark_full:
    """Run all complete benchmarks; fresh results stay in the uncommitted data directory."""
    input:
        expand("benchmark/data/{analysis}/benchmark.json", analysis=BENCHMARK_ANALYSES),


rule benchmark_build_examples:
    input:
        script="benchmark/scripts/build_examples.py",
        manifest=lambda wildcards: benchmark_manifest(wildcards.analysis),
        vendor="scripts/vendor/build_substitutions.py",
        genetic_code="scripts/vendor/genetic_code.py",
    output:
        examples=directory("benchmark/data/{analysis}/examples"),
    params:
        python=BENCHMARK_PYTHON,
        # Corpus, trees and weights are external, pinned artifacts, deliberately not DAG inputs.
        # Naming them as inputs would activate sibling workflows' fetch/retrain rules when included
        # from the root Snakefile. The builders verify their identity before writing any result.
        corpus=lambda wildcards: benchmark_artifact(wildcards.analysis, "corpus"),
        trees=lambda wildcards: [spec["tree"] for _, spec in
                                sorted(BENCHMARK_MANIFESTS[wildcards.analysis]["frames"].items())],
    wildcard_constraints:
        analysis="s9|rubisco|spike",
    log:
        "logs/benchmark/{analysis}/examples.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {output.examples:q})" "$(dirname {log:q})"
        stage=$(mktemp -d {output.examples:q}.stage.XXXXXX)
        trap 'rm -rf "$stage"' EXIT
        {params.python:q} {input.script:q} --manifest {input.manifest:q} \
            --corpus {params.corpus:q} --trees {params.trees:q} \
            --out-dir "$stage" 2>&1 | tee {log:q}
        rm -rf {output.examples:q}
        mv "$stage" {output.examples:q}
        """


rule benchmark_score_primary:
    input:
        script="benchmark/scripts/score_primary.py",
        candidates="scripts/vendor/candidates.py",
        genetic_code="scripts/vendor/genetic_code.py",
        manifest=lambda wildcards: benchmark_manifest(wildcards.analysis),
        examples="benchmark/data/{analysis}/examples",
    output:
        scores="benchmark/data/{analysis}/primary/scores.json",
    params:
        python=BENCHMARK_PRIMARY_PYTHON,
        corpus=lambda wildcards: benchmark_artifact(wildcards.analysis, "corpus"),
        recipe=lambda wildcards: benchmark_artifact(wildcards.analysis, "config"),
        checkpoint=lambda wildcards: benchmark_artifact(wildcards.analysis, "checkpoint"),
        batch_size=BENCHMARK_BATCH_SIZE,
        device=BENCHMARK_DEVICE,
    resources:
        gpu=1,
    wildcard_constraints:
        analysis="s9|rubisco|spike",
    log:
        "logs/benchmark/{analysis}/primary.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {output.scores:q})" "$(dirname {log:q})"
        stage=$(mktemp {output.scores:q}.stage.XXXXXX)
        trap 'rm -f "$stage"' EXIT
        {params.python:q} -u {input.script:q} --manifest {input.manifest:q} \
            --corpus {params.corpus:q} --index {input.examples:q}/rows.json \
            --config {params.recipe:q} --checkpoint {params.checkpoint:q} \
            --batch-size {params.batch_size} --device {params.device:q} \
            --out "$stage" 2>&1 | tee {log:q}
        mv "$stage" {output.scores:q}
        """


rule benchmark_train_antigen:
    input:
        script="benchmark/scripts/train_antigen.py",
        manifest=lambda wildcards: benchmark_manifest(wildcards.analysis),
        examples="benchmark/data/{analysis}/examples",
    output:
        rows="benchmark/data/{analysis}/runs/{arm}/{frame}/rows.json",
        curve="benchmark/data/{analysis}/runs/{arm}/{frame}/curve.jsonl",
    params:
        python=BENCHMARK_PYTHON,
        source=BENCHMARK_ANTIGEN_SOURCE,
        ref=lambda wildcards: BENCHMARK_MANIFESTS[wildcards.analysis]["antigen_ref"],
        device=BENCHMARK_DEVICE,
        out_dir=lambda wildcards: f"{BENCHMARK_WORK}/{wildcards.analysis}/runs/{wildcards.arm}/{wildcards.frame}",
    threads:
        BENCHMARK_THREADS
    resources:
        gpu=1,
    wildcard_constraints:
        analysis="s9|rubisco|spike",
        arm="|".join(sorted({arm["id"] for manifest in BENCHMARK_MANIFESTS.values() for arm in manifest["arms"]
                             if arm["model_type"] != "context_free"})),
        frame="|".join(sorted({frame for manifest in BENCHMARK_MANIFESTS.values() for frame in manifest["frames"]})),
    log:
        "logs/benchmark/{analysis}/{arm}_{frame}.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p {params.out_dir:q} "$(dirname {log:q})"
        test "$(git -C {params.source:q} rev-parse HEAD)" = {params.ref:q} || {{
            echo "antiGen checkout does not match the manifest ref: {params.ref}" >&2
            exit 2
        }}
        stage=$(mktemp -d {params.out_dir:q}/.stage.XXXXXX)
        trap 'rm -rf "$stage"' EXIT
        env PYTHONPATH={params.source:q} OMP_NUM_THREADS={threads} \
            {params.python:q} -u {input.script:q} --manifest {input.manifest:q} \
            --arm {wildcards.arm:q} --frame {wildcards.frame:q} \
            --examples-dir {input.examples:q} --device {params.device:q} \
            --out-dir "$stage" 2>&1 | tee {log:q}
        mv "$stage/curve.jsonl" {output.curve:q}
        mv "$stage/rows.json" {output.rows:q}
        """


rule benchmark_context_free:
    """The context-free mutation-selection baseline on one frame: committed per-site profiles, or profiles fit here
    the same way (laptop; the primary checkpoint's DNA-only mutation head runs on MPS, CUDA or CPU)."""
    input:
        script="benchmark/scripts/score_context_free.py",
        model="rubisco/scripts/context_gain.py",
        candidates="scripts/vendor/candidates.py",
        manifest=lambda wildcards: benchmark_manifest(wildcards.analysis),
        examples="benchmark/data/{analysis}/examples",
        beta=lambda wildcards: [arm["beta"] for arm in BENCHMARK_MANIFESTS[wildcards.analysis]["arms"]
                                if arm["model_type"] == "context_free" and "beta" in arm],
    output:
        rows="benchmark/data/{analysis}/runs/context_free/{frame}/rows.json",
        curve="benchmark/data/{analysis}/runs/context_free/{frame}/curve.jsonl",
    params:
        python=BENCHMARK_PYTHON,
        corpus=lambda wildcards: benchmark_artifact(wildcards.analysis, "corpus"),
        checkpoint=lambda wildcards: benchmark_artifact(wildcards.analysis, "checkpoint"),
        out_dir=lambda wildcards: f"{BENCHMARK_WORK}/{wildcards.analysis}/runs/context_free/{wildcards.frame}",
    wildcard_constraints:
        analysis="s9|rubisco|spike",
        frame="|".join(sorted({frame for manifest in BENCHMARK_MANIFESTS.values() for frame in manifest["frames"]})),
    log:
        "logs/benchmark/{analysis}/context_free_{frame}.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p {params.out_dir:q} "$(dirname {log:q})"
        stage=$(mktemp -d {params.out_dir:q}/.stage.XXXXXX)
        trap 'rm -rf "$stage"' EXIT
        {params.python:q} -u {input.script:q} run --manifest {input.manifest:q} --frame {wildcards.frame:q} \
            --index {input.examples:q}/rows.json --corpus {params.corpus:q} --checkpoint {params.checkpoint:q} \
            --out-dir "$stage" 2>&1 | tee {log:q}
        mv "$stage/curve.jsonl" {output.curve:q}
        mv "$stage/rows.json" {output.rows:q}
        """


rule benchmark_join_scores:
    input:
        script="benchmark/scripts/build_scores.py",
        manifest=lambda wildcards: benchmark_manifest(wildcards.analysis),
        examples="benchmark/data/{analysis}/examples",
        primary="benchmark/data/{analysis}/primary/scores.json",
        rows=lambda wildcards: benchmark_runs(wildcards.analysis, "rows.json"),
        curves=lambda wildcards: benchmark_runs(wildcards.analysis, "curve.jsonl"),
    output:
        scores="benchmark/data/{analysis}/scores.json",
    params:
        python=BENCHMARK_PYTHON,
        corpus=lambda wildcards: benchmark_artifact(wildcards.analysis, "corpus"),
        runs=lambda wildcards: f"{BENCHMARK_WORK}/{wildcards.analysis}/runs",
    wildcard_constraints:
        analysis="s9|rubisco|spike",
    log:
        "logs/benchmark/{analysis}/scores.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {log:q})"
        stage=$(mktemp {output.scores:q}.stage.XXXXXX)
        trap 'rm -f "$stage"' EXIT
        {params.python:q} {input.script:q} --manifest {input.manifest:q} \
            --runs {params.runs:q} --index {input.examples:q}/rows.json \
            --primary {input.primary:q} --corpus {params.corpus:q} \
            --out "$stage" 2>&1 | tee {log:q}
        mv "$stage" {output.scores:q}
        """


rule benchmark_build_table:
    input:
        script="benchmark/scripts/build_table.py",
        scores="benchmark/{storage}/{analysis}/scores.json",
    output:
        table="benchmark/{storage}/{analysis}/benchmark.json",
    params:
        python=BENCHMARK_PYTHON,
    wildcard_constraints:
        analysis="s9|rubisco|spike",
        storage="source-data|data",
    log:
        "logs/benchmark/{analysis}/{storage}_table.txt",
    shell:
        r"""
        set -euo pipefail
        mkdir -p "$(dirname {log:q})"
        stage=$(mktemp {output.table:q}.stage.XXXXXX)
        trap 'rm -f "$stage"' EXIT
        {params.python:q} {input.script:q} --scores {input.scores:q} \
            --out "$stage" 2>&1 | tee {log:q}
        mv "$stage" {output.table:q}
        """
