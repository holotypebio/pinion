# S9 analysis: bacterial ribosomal protein S9 (bac120 / PF00380.20) fixation forecast,
# pooled across five phyla (actino + bacillota + bacter + cyano + pseudo) under a single shared kappa.
#
# The model is built by the shared model stage (model/model.smk; `proteins.s9` in config.yaml): fetch the five
# sources, pool them under one group tag, build the narrow MLM and scoring corpora, train/eval/score on the GPU host,
# publish the weights. This file holds what is S9's own: the figure data, the recipe sweep and the ablation builds,
# all from committed seams in s9/source-data/ that have no producing rule (promoted by hand). See s9/README.md.
# Included .smk files share one Python namespace, so analysis globals carry an S9_ / _S9_ prefix.
import yaml

S9_SOURCES = PROTEINS["s9"]["sources"]                   # the five phyla, in pool order (model/model.smk)
S9_CORPUS = "s9/data/substitutions.jsonl.zst"            # the model stage's pooled corpus
S9_REHEARSAL = "s9/data/atlas-500k.faa.zst"              # broad atlas rehearsal; fetch on demand for the sweep (explicit target, not a DAG dep)

# The committed seam (consumed by downstream / validated by `rule s9`). It has NO producing rule,
# so Snakemake treats it as a static input and never tries to rebuild it on a laptop.
S9_SEAM = [
    "s9/source-data/fitness-effects/strat.json",
    "s9/source-data/fitness-effects/dfe.json",
    "s9/source-data/fitness-effects/card_curve.jsonl",
]  # promoted by hand from the model stage's s9/data/bundle/

# Render-ready figure data distilled from the committed seam (laptop-runnable, no GPU / no manifold). Only the dataset
# file is declared: manuscript/viz/fitness-effects/meta.json is shared with other analyses (rubisco) and is upserted by
# build_fitness_effects_data.py. Declaring it would let Snakemake delete it before the job runs, dropping the other
# analyses' entries.
S9_FIG = ["manuscript/viz/fitness-effects/data/s9.json"]

# --- Recipe sweep (λ × MLM-corpus) ------------------------------------------------------------
# sweep.yaml is the single source of truth (arms + overrides); the per-arm card_curve.jsonl under curves/ is the
# committed seam (promoted by hand like source-data/fitness-effects/, no producing rule). The card-curve component data is
# distilled from them by the laptop-runnable s9_card_curve_data rule.
S9_SWEEP_DIR = "s9/source-data/sweep"
S9_SWEEP_YAML = f"{S9_SWEEP_DIR}/sweep.yaml"
S9_CARD_CURVE_FIG = ["manuscript/viz/card-curve/data/s9-sweep.json", "manuscript/viz/card-curve/meta.json"]
with open(S9_SWEEP_YAML) as _S9_sfh:
    _S9_SWEEP = yaml.safe_load(_S9_sfh)
S9_SWEEP_ARMS = [a["id"] for a in _S9_SWEEP["arms"]]                        # 6 arms (anchor + 5 lever arms)
S9_SWEEP_CURVES = [f"{S9_SWEEP_DIR}/curves/{a}.jsonl" for a in S9_SWEEP_ARMS]

# --- Model ablation (one lever at a time against the primary recipe) --------------------------
# ablation.yaml is the single source of truth (arms + overrides), read by both the GPU dispatcher
# (scripts/run_ablation.sh s9) and the two laptop builds below; the scripts are shared with the rubisco
# ablation (rubisco/rubisco.smk). The GPU host writes one eval bundle per arm
# into the gitignored s9/data/ablation/<arm>/; s9_ablation_scores joins those into scores.json, which is
# promoted BY HAND to source-data/ablation/ (like the sweep curves). s9_ablation_table then builds the
# committed table from the promoted file, so a laptop reproduces ablation.json with no GPU and no bundles.
S9_ABLATION_DIR = "s9/source-data/ablation"
S9_ABLATION_YAML = f"{S9_ABLATION_DIR}/ablation.yaml"
S9_ABLATION_SCORES = f"{S9_ABLATION_DIR}/scores.json"          # promoted seam (per-fixation rows, all arms)
S9_ABLATION_TABLE = f"{S9_ABLATION_DIR}/ablation.json"         # the committed table (built from it)
S9_ABLATION_BUNDLES = "s9/data/ablation"                       # eval bundles from the GPU host (gitignored)
S9_ABLATION_SCORES_OUT = f"{S9_ABLATION_BUNDLES}/scores.json"  # what the join writes (gitignored)
with open(S9_ABLATION_YAML) as _S9_afh:
    _S9_ABLATION = yaml.safe_load(_S9_afh)
S9_ABLATION_ARMS = [a["id"] for a in _S9_ABLATION["arms"]]                  # one table row each

# S3 keys are the single source of truth in the pin; read them at parse time.
with open("s9/source-data/corpus.pin.yaml") as _S9_fh:
    _S9_PIN = yaml.safe_load(_S9_fh)
S9_REHEARSAL_S3 = _S9_PIN["assets"]["rehearsal"]["s3"]


rule all_s9:
    """Laptop seam: build the S9 figure data from the committed eval bundle + sweep curves (no GPU work)."""
    input:
        S9_SEAM,
        S9_FIG,
        S9_CARD_CURVE_FIG,
        S9_ABLATION_TABLE,
        "manuscript/viz/neutral-network/data/actino.json",      # S9_NN_FIG (defined with its rule, below)
        "manuscript/viz/hillside/data/actino.json",             # S9_HILL_FIG (defined with its rule, below)


rule s9_fitness_effects_data:
    """Distill the committed bundle into manuscript/viz/fitness-effects/data/s9.json (+ root meta.json)."""
    input:
        script="scripts/build_fitness_effects_data.py",
        palette="scripts/palette.py",
        dfe="s9/source-data/fitness-effects/dfe.json",
        strat="s9/source-data/fitness-effects/strat.json",
    output:
        S9_FIG,
    log:
        "logs/s9/fitness_effects_data.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_fitness_effects_data.py --bundle s9/source-data/fitness-effects \
            --dataset s9 --label "Ribosomal protein S9 substitution forecast" \
            --out-dir manuscript/viz/fitness-effects/data 2>&1 | tee {log}
        """


rule s9_card_curve_data:
    """Distill the committed recipe-sweep card curves into manuscript/viz/card-curve/data/s9-sweep.json (+ meta.json)."""
    input:
        script="scripts/build_card_curve_data.py",
        palette="scripts/palette.py",
        sweep=S9_SWEEP_YAML,
        curves=S9_SWEEP_CURVES,
    output:
        S9_CARD_CURVE_FIG,
    log:
        "logs/s9/card_curve_data.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_card_curve_data.py --sweep {S9_SWEEP_DIR} \
            --out-dir manuscript/viz/card-curve/data 2>&1 | tee {log}
        """


rule s9_ablation_scores:
    """Join the ablation arms' eval bundles into s9/data/ablation/scores.json (laptop; no GPU).

    Inputs are the per-arm strat.json files the GPU dispatcher wrote (rsynced back into the gitignored
    s9/data/ablation/) and the committed bundle the re-scored primary must reproduce; the script also reads
    the pinned corpus and the five pinned trees (for the held-out clades). Promote the output + curves/ to
    source-data/ablation/ by hand, as for the sweep curves; the committed table is then rebuilt from the
    promoted file by s9_ablation_table. Not in `rule all`: a laptop with no bundles has nothing to join."""
    input:
        script="scripts/build_ablation_scores.py",
        manifest=S9_ABLATION_YAML,
        anchor=S9_SEAM[0],                                     # the committed strat.json
        strat=expand(f"{S9_ABLATION_BUNDLES}/{{arm}}/strat.json", arm=S9_ABLATION_ARMS),
    params:
        # The corpus and trees are params, not inputs: naming them as inputs puts the S3 fetch rules in this
        # rule's DAG, and a fetch that fails (no credentials) deletes the file it was "rebuilding". The script
        # checks them itself, more strictly: the corpus's decompressed sha256 and record count against the
        # manifest, and a clear failure if a tree is missing.
        corpus=S9_CORPUS,
        trees=expand("s9/data/auspice/{src}.auspice.json", src=S9_SOURCES),
    output:
        S9_ABLATION_SCORES_OUT,
    log:
        "logs/s9/ablation_scores.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_ablation_scores.py --manifest {input.manifest} \
            --bundles {S9_ABLATION_BUNDLES} --corpus {params.corpus} --trees {params.trees} \
            --anchor {input.anchor} --out {output} 2>&1 | tee {log}
        """


rule s9_ablation_table:
    """Reduce the promoted per-fixation scores to the committed ablation table (laptop; no GPU).

    This is the rule `snakemake s9` runs: it rebuilds source-data/ablation/ablation.json from the committed
    scores.json, so the table in the manuscript section is reproducible from the repo alone."""
    input:
        script="scripts/build_ablation_table.py",
        scores=S9_ABLATION_SCORES,
        manifest=S9_ABLATION_YAML,                             # its `lambda` (λ profile) and `replicate` (noise floor) keys
    output:
        S9_ABLATION_TABLE,
    log:
        "logs/s9/ablation_table.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_ablation_table.py --scores {input.scores} --manifest {input.manifest} \
            --out {output} 2>&1 | tee {log}
        """


# ---- Recipe sweep inputs (laptop) ----------------------------------------------------------

rule s9_fetch_rehearsal:
    """Fetch the pinned atlas-500k MLM rehearsal corpus from S3 and verify its sha256."""
    output:
        S9_REHEARSAL,
    params:
        url=S9_REHEARSAL_S3,
        flag=MODEL_AWS_FLAG,
        pin="s9/source-data/corpus.pin.yaml",
    log:
        "logs/s9/fetch_rehearsal.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} rehearsal {output}
        ) 2>&1 | tee {log}
        """


# ---- Neutral network (actino) ---------------------------------------------------------------
# notes/2026-11-08-s9-neutral-network-fixations-spec.md. What one fixation does to the landscape: on every eligible
# single-substitution branch of the actino tree, the mutations it closes and opens at the sites it leaves unchanged
# (allowed = gamma > -1), where those effects shift (by sequence and by 3D distance within S9 in 8FR8), and how both
# depend on the fixation's own effect. Laptop only: the one GPU input is the model stage's per-node dump of the actino
# tree (model_dump_logp, scored: [actino]). The seam is promoted BY HAND to s9/source-data/neutral-network/ (no
# producing rule, like the sweep curves); the figure data is built from it.
S9_NN_DATA = "s9/data/neutral-network"
S9_NN_SEAM = "s9/source-data/neutral-network"
S9_NN_TREE = "s9/data/auspice/actino.auspice.json"
S9_NN_DUMP = "s9/data/bundle/logp.actino.npz"
S9_GTDB_TAXONOMY = "s9/data/gtdb/bac120_taxonomy_r226.tsv.gz"
S9_STRUCTURE = "s9/data/structure/8FR8.cif"
S9_STRUCTURE_TIP = "GCF_000015005"                       # M. smegmatis MC2 155: its protein contains 8FR8's S9
S9_NN_FIG = "manuscript/viz/neutral-network/data/actino.json"


rule s9_fetch_gtdb_taxonomy:
    """Fetch the GTDB r226 bacterial taxonomy and verify it against the pin (gtdb_taxonomy)."""
    output:
        S9_GTDB_TAXONOMY,
    params:
        url=_S9_PIN["assets"]["gtdb_taxonomy"]["url"],
        pin="s9/source-data/corpus.pin.yaml",
    log:
        "logs/s9/fetch_gtdb_taxonomy.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/gtdb
        (
          curl -sSfL --retry 3 -o {output} {params.url}
          python scripts/verify_pin.py {params.pin} gtdb_taxonomy {output}
        ) 2>&1 | tee {log}
        """


rule s9_fetch_structure:
    """Fetch the M. smegmatis 70S ribosome (RCSB 8FR8) and verify it against the pin (structure_8fr8)."""
    output:
        S9_STRUCTURE,
    params:
        url=_S9_PIN["assets"]["structure_8fr8"]["url"],
        pin="s9/source-data/corpus.pin.yaml",
    log:
        "logs/s9/fetch_structure.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/structure
        (
          curl -sSfL --retry 3 -o {output} {params.url}
          python scripts/verify_pin.py {params.pin} structure_8fr8 {output}
        ) 2>&1 | tee {log}
        """


rule s9_nn_run:
    """The neutral-network analyses (laptop, seconds) from the per-node dump of the actino tree, for all eligible
    fixations and for confident ones, with the rule that picks the primary set. Promote
    data/neutral-network/fixations.json to the seam by hand."""
    input:
        script="s9/scripts/neutral_network.py",
        dump=S9_NN_DUMP,
        auspice=S9_NN_TREE,
        taxonomy=S9_GTDB_TAXONOMY,
        structure=S9_STRUCTURE,
    output:
        f"{S9_NN_DATA}/fixations.json",
    log:
        "logs/s9/nn_run.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} run --dump {input.dump} --auspice {input.auspice} --taxonomy {input.taxonomy} \
            --structure {input.structure} --structure-tip {S9_STRUCTURE_TIP} --out {output} 2>&1 | tee {log}
        """


rule s9_nn_fig:
    """The neutral-network figure data from the promoted seam (laptop, no GPU)."""
    input:
        script="scripts/build_neutral_network_figure.py",
        seam=f"{S9_NN_SEAM}/fixations.json",
    output:
        S9_NN_FIG,
    log:
        "logs/s9/nn_fig.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} --seam {input.seam} --dataset actino \
            --label "Ribosomal protein S9: what one fixation does (Actinomycetota)" \
            --out-dir manuscript/viz/neutral-network/data 2>&1 | tee {log}
        """


# ---- Hillside (actino) ----------------------------------------------------------------------
# notes/2026-11-08-s9-hillside-spec.md. Nearly neutral evolution as a walk along a contour: each node's altitude below
# its own peak (the best residue at every confident site), the off-peak sites, drift-selection balance site by site,
# the fixations by their site's state, what they open and close elsewhere by 3D distance, and the coupling map from
# fixations against the 8FR8 contacts. Same inputs as the neutral network; laptop only. The seam is promoted BY HAND to
# s9/source-data/neutral-network/hillside.json, and the figure data is built from it.
S9_HILL_FIG = "manuscript/viz/hillside/data/actino.json"


rule s9_hill_run:
    """The hillside analyses (laptop, about 10 s) from the per-node dump of the actino tree. Promote
    data/neutral-network/hillside.json to the seam by hand."""
    input:
        script="s9/scripts/hillside.py",
        lib="s9/scripts/neutral_network.py",
        dump=S9_NN_DUMP,
        auspice=S9_NN_TREE,
        taxonomy=S9_GTDB_TAXONOMY,
        structure=S9_STRUCTURE,
    output:
        f"{S9_NN_DATA}/hillside.json",
    log:
        "logs/s9/hill_run.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} run --dump {input.dump} --auspice {input.auspice} --taxonomy {input.taxonomy} \
            --structure {input.structure} --structure-tip {S9_STRUCTURE_TIP} --out {output} 2>&1 | tee {log}
        """


rule s9_hill_fig:
    """The hillside figure data from the promoted seam (laptop, no GPU)."""
    input:
        script="scripts/build_hillside_figure.py",
        seam=f"{S9_NN_SEAM}/hillside.json",
    output:
        S9_HILL_FIG,
    log:
        "logs/s9/hill_fig.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} --seam {input.seam} --dataset actino \
            --label "Ribosomal protein S9: the hillside (Actinomycetota)" \
            --out-dir manuscript/viz/hillside/data 2>&1 | tee {log}
        """
