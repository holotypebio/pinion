# Build the manuscript's figure data.
#
# The lattice figures, the scaling figure and the climb figure (manuscript/viz/metrics: thinning, lambda, interaction,
# scaling, climb) come from the trellis/ analysis: manifold trains each sweep arm on a GPU host and
# trellis/scripts/report_card.py scores it; the committed cards (trellis/source-data/cards/trained/, and
# cards-best/core50/ for the scaling figure) and the climb summary (trellis/source-data/climb-summary.json) are the
# seam this workflow distills into the render-ready JSON the manuscript/viz/metrics component consumes. Run `snakemake` (or `nextstrain build .`) to regenerate the figure data;
# `snakemake figures` additionally renders the static PNGs the PDF/LaTeX build uses (needs `press`).
#
# Per-analysis workflows live in top-level subdirs (`s9/`, `rubisco/`, `trellis/`) and are wired in via
# `include:`. The proteins' models (s9, rubisco; `proteins` in config.yaml) all come from the shared model stage,
# model/model.smk (see model/README.md); each protein's own .smk starts from its outputs. `rule all` stays the
# lattice-metrics build so the laptop default never triggers GPU work; run a per-analysis target (e.g.
# `snakemake s9`, `snakemake rubisco`) explicitly.
import glob

configfile: "config.yaml"

FIGURES = ["thinning", "lambda", "interaction", "scaling", "climb"]


include: "model/model.smk"
include: "s9/s9.smk"
include: "rubisco/rubisco.smk"
include: "trellis/trellis.smk"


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
        cards=glob.glob("trellis/source-data/cards/*/*.json") + glob.glob("trellis/source-data/cards-best/*/*.json"),
        climb="trellis/source-data/climb-summary.json",
    output:
        expand("manuscript/viz/metrics/data/{fig}.json", fig=FIGURES),
        "manuscript/viz/metrics/meta.json",
    shell:
        ("python scripts/build_metrics_data.py --cards-root trellis/source-data/cards"
         " --best-root trellis/source-data/cards-best --sweep {input.sweep} --climb {input.climb}")


rule s9:
    """Build S9 figures and the ablation table from committed seams. See model/README.md for the model itself."""
    input:
        rules.all_s9.input,


rule rubisco:
    """Build the rubisco figure data from the committed eval bundle (laptop seam). See rubisco/rubisco.smk."""
    input:
        rules.all_rubisco.input,


rule trellis:
    """Build the lattice figure data from the committed cards (laptop seam). See trellis/trellis.smk for the
    data-prep and GPU-host rules."""
    input:
        rules.all_trellis.input,


# The manuscript's schematic figures: drawn by scripts from no data into manuscript/figures/, committed like the
# other figures press reads. Not part of `rule all`: run `snakemake schematic_figures`, then
# `press figures manuscript` for the PNGs the LaTeX build uses.
# Each figure has its own script; all share scripts/svg_schematic.py (canvas, type scale, running example, IBM Plex
# embedded from manuscript/viz/lib/fonts).
SCHEMATIC_LIB = ["scripts/svg_schematic.py"] + glob.glob("manuscript/viz/lib/fonts/*.woff2")


rule task_figure:
    """The main text's overview of the next-substitution task."""
    input:
        script="scripts/build_task_figure.py",
        lib=SCHEMATIC_LIB,
    output:
        "manuscript/figures/next_substitution_task.svg",
    shell:
        "python scripts/build_task_figure.py --out {output}"


rule model_figure:
    """The main text's overview of the next-substitution model."""
    input:
        script="scripts/build_model_figure.py",
        lib=SCHEMATIC_LIB,
    output:
        "manuscript/figures/next_substitution_model.svg",
    shell:
        "python scripts/build_model_figure.py --out {output}"


rule substitutions_figure:
    """Why next-substitution training needs no equilibrium corpus: sampled substitutions, their wildtype-marginal
    scores, the Kimura tilt and P(m)."""
    input:
        script="scripts/build_substitutions_figure.py",
        lib=SCHEMATIC_LIB,
    output:
        "manuscript/figures/substitutions_recover_gamma.svg",
    shell:
        "python scripts/build_substitutions_figure.py --out {output}"


rule schematic_figures:
    """Draw every schematic figure."""
    input:
        rules.task_figure.output,
        rules.model_figure.output,
        rules.substitutions_figure.output,
