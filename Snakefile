# Build the viz/metrics figure data for the manuscript.
#
# The heavy analysis (trellis training + report_card scoring) lives in ../contour; this repo is the
# figures+manuscript side. `metrics-analysis/cards/` holds the committed report cards (the canonical
# per-cell outputs, copied from contour), and this workflow distills them into the render-ready JSON the
# viz/metrics component consumes. Run `snakemake` (or `nextstrain build .`) to regenerate the figure data;
# `snakemake figures` additionally renders the static PNGs the PDF/LaTeX build uses (needs `press`).
import glob

FIGURES = ["thinning", "lambda", "interaction"]


rule all:
    default_target: True
    input:
        expand("viz/metrics/data/{fig}.json", fig=FIGURES),
        "viz/metrics/data/meta.json",


rule metrics_data:
    """Distill the report-card pile into viz/metrics/data/<figure>.json (+ meta.json)."""
    input:
        script="scripts/build_metrics_data.py",
        cards=glob.glob("metrics-analysis/cards/*.json"),
    output:
        expand("viz/metrics/data/{fig}.json", fig=FIGURES),
        "viz/metrics/data/meta.json",
    shell:
        "python scripts/build_metrics_data.py"
