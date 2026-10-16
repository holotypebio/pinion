# Build the viz/metrics figure data for the manuscript.
#
# The heavy analysis (trellis training + report_card scoring) lives in ../contour; this repo is the
# figures+manuscript side. `metrics-analysis/cards/` holds the committed report cards (the canonical
# per-cell outputs, copied from contour), and this workflow distills them into the render-ready JSON the
# viz/metrics component consumes. Run `snakemake` (or `nextstrain build .`) to regenerate the figure data;
# `snakemake figures` additionally renders the static PNGs the PDF/LaTeX build uses (needs `press`).
#
# Per-analysis workflows live in top-level subdirs (`s9/`, `rubisco/`) and are wired in via `include:`.
# `rule all` stays the lattice-metrics build so the laptop default never triggers GPU work; run a
# per-analysis target (e.g. `snakemake s9`, `snakemake rubisco`) explicitly.
import glob

configfile: "config.yaml"

FIGURES = ["thinning", "lambda", "interaction"]


include: "s9/s9.smk"
include: "rubisco/rubisco.smk"


rule all:
    default_target: True
    input:
        expand("viz/metrics/data/{fig}.json", fig=FIGURES),
        "viz/metrics/data/meta.json",


rule metrics_data:
    """Distill the report-card pile into viz/metrics/data/<figure>.json (+ meta.json)."""
    input:
        script="scripts/build_metrics_data.py",
        palette="scripts/palette.py",
        cards=glob.glob("metrics-analysis/cards/*.json"),
    output:
        expand("viz/metrics/data/{fig}.json", fig=FIGURES),
        "viz/metrics/data/meta.json",
    shell:
        "python scripts/build_metrics_data.py"


rule s9:
    """Validate the committed S9 eval bundle (laptop seam). See s9/s9.smk for the GPU-host rules."""
    input:
        rules.all_s9.input,


rule rubisco:
    """Build the rubisco figure data from the committed eval bundle (laptop seam). See rubisco/rubisco.smk."""
    input:
        rules.all_rubisco.input,
