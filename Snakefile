# Build the manuscript's figure data.
#
# The lattice figures, the scaling figure and the climb figure (manuscript/viz/metrics: thinning, lambda, interaction,
# scaling, climb) come from the trellis/ analysis: manifold trains each sweep arm on a GPU host and
# trellis/scripts/report_card.py scores its best-validation checkpoint; the committed cards
# (trellis/source-data/cards/trained/, and cards/core50/ for the scaling figure) and the climb summary
# (trellis/source-data/climb-summary.json) are the seam this workflow distills into the render-ready JSON the manuscript/viz/metrics component consumes. Run `snakemake` (or `nextstrain build .`) to regenerate the figure data;
# `snakemake figures` additionally renders the static PNGs the PDF/LaTeX build uses (needs `press`).
#
# Per-analysis workflows live in top-level subdirs (`s9/`, `rubisco/`, `spike/`, `trellis/`, `benchmark/`) and are wired in via
# `include:`. The proteins' models (s9, rubisco, spike; `proteins` in config.yaml) all come from the shared model stage,
# model/model.smk (see model/README.md); each protein's own .smk starts from its outputs. `rule all` stays the
# lattice-metrics build so the laptop default never triggers GPU work; run a per-analysis target (e.g.
# `snakemake s9`, `snakemake rubisco`, `snakemake spike`) explicitly.
import glob

configfile: "config.yaml"

FIGURES = ["thinning", "lambda", "interaction", "scaling", "climb"]


include: "model/model.smk"
include: "substitutions/substitutions.smk"
include: "s9/s9.smk"
include: "rubisco/rubisco.smk"
include: "spike/spike.smk"
include: "trellis/trellis.smk"
include: "benchmark/benchmark.smk"


rule all:
    default_target: True
    input:
        expand("manuscript/viz/metrics/data/{fig}.json", fig=FIGURES),
        "manuscript/viz/metrics/meta.json",


rule metrics_data:
    """Distill the trellis lattice cards and the climb summary into manuscript/viz/metrics/data/<figure>.json (+ the
    component's meta.json)."""
    input:
        script="scripts/build_metrics_data.py",
        palette="scripts/palette.py",
        sweep="trellis/source-data/sweep.yaml",
        cards=glob.glob("trellis/source-data/cards/*/*.json"),
        climb="trellis/source-data/climb-summary.json",
    output:
        expand("manuscript/viz/metrics/data/{fig}.json", fig=FIGURES),
        "manuscript/viz/metrics/meta.json",
    shell:
        ("python scripts/build_metrics_data.py --cards-root trellis/source-data/cards"
         " --sweep {input.sweep} --climb {input.climb}")


rule s9:
    """Build S9 figures and the ablation table from committed seams. See model/README.md for the model itself."""
    input:
        rules.all_s9.input,


rule benchmark:
    """Rebuild the S9, rubisco and spike benchmark tables from committed per-fixation scores."""
    input:
        rules.benchmark_tables.input,


rule rubisco:
    """Build the rubisco figure data from the committed eval bundle (laptop seam). See rubisco/rubisco.smk."""
    input:
        rules.all_rubisco.input,


rule spike:
    """Rebuild the spike ablation table from committed per-fixation scores (laptop seam). See spike/spike.smk."""
    input:
        rules.all_spike.input,


rule trellis:
    """Build the lattice figure data from the committed cards (laptop seam). See trellis/trellis.smk for the
    data-prep and GPU-host rules."""
    input:
        rules.all_trellis.input,
