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
        "manuscript/viz/neutral-network/data/actino.json",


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
# notes/2026-11-08-s9-neutral-network-spec.md. The cases (one clade slice + one lineage per main GTDB order) are
# picked on the laptop from the actino tree alone. The GPU host forwards the whole actino tree (the model stage's
# model_dump_logp, scored: [actino]) and every slice genotype (s9_nn_slice_logp). The laptop analyses read those
# gitignored dumps and write the seams, which are promoted BY HAND to s9/source-data/neutral-network/ (no
# producing rule, like the sweep curves); the figure data is built from the promoted seams.
S9_NN_DATA = "s9/data/neutral-network"
S9_NN_SEAM = "s9/source-data/neutral-network"
S9_NN_TREE = "s9/data/auspice/actino.auspice.json"
S9_NN_DUMP = "s9/data/bundle/logp.actino.npz"
S9_GTDB_TAXONOMY = "s9/data/gtdb/bac120_taxonomy_r226.tsv.gz"
# One case per main GTDB order, in nn_cases.MAIN_ORDERS order (case id = order, lower case).
S9_NN_CASES = ["actinomycetales", "mycobacteriales", "streptomycetales", "propionibacteriales",
               "streptosporangiales", "coriobacteriales"]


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


rule s9_nn_cases:
    """Pick the neutral-network cases from the actino tree's sequences (no model): per main GTDB order, the clade
    with the most distinct tip sequences whose slice fits 2^15 genotypes, and one lineage through it. Writes the
    case table and each slice's genotypes for the GPU forward (laptop, seconds)."""
    input:
        script="s9/scripts/nn_cases.py",
        auspice=S9_NN_TREE,
        taxonomy=S9_GTDB_TAXONOMY,
    output:
        cases=f"{S9_NN_DATA}/cases.json",
        slices=expand(f"{S9_NN_DATA}/slice.{{case}}.tsv", case=S9_NN_CASES),
    log:
        "logs/s9/nn_cases.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} run --auspice {input.auspice} --taxonomy {input.taxonomy} \
            --out-dir {S9_NN_DATA} 2>&1 | tee {log}
        """


if MODEL_GPU:

    rule s9_nn_slice_logp:
        """Forward every genotype of one case's slice through the frozen S9 model (GPU host): the same per-site
        20-AA log-probabilities as the tree dump, keyed by genotype id."""
        input:
            weights="s9/data/weights/s9.safetensors",
            orfs=f"{S9_NN_DATA}/slice.{{case}}.tsv",
            corpus=S9_CORPUS,
            script="scripts/dump_logp.py",
        output:
            f"{S9_NN_DATA}/logp.slice.{{case}}.npz",
        wildcard_constraints:
            case="|".join(S9_NN_CASES),
        params:
            group=PROTEINS["s9"]["group"],
        log:
            "logs/s9/nn_slice_logp_{case}.txt",
        shell:
            """
            set -euo pipefail
            python {input.script} --orfs {input.orfs} --ckpt {input.weights} --corpus {input.corpus} \
                --group {params.group:q} --out {output} 2>&1 | tee {log}
            """

    rule s9_nn_gpu:
        """Host target: the actino tree dump and every case's slice dump."""
        input:
            S9_NN_DUMP,
            expand(f"{S9_NN_DATA}/logp.slice.{{case}}.npz", case=S9_NN_CASES),


rule s9_nn_tree:
    """The tree-wide neutral-network analyses (laptop, ~5 min) from the GPU dump of every actino node: the gamma
    check (§1a), ridge height (§2), turnover of allowed mutations (§3), landscape and sequence space (§4) and the
    case lineages (§6). Promote data/neutral-network/tree.json to the seam by hand."""
    input:
        script="s9/scripts/neutral_network.py",
        helper="s9/scripts/nn_cases.py",
        dump=S9_NN_DUMP,
        auspice=S9_NN_TREE,
        taxonomy=S9_GTDB_TAXONOMY,
        cases=f"{S9_NN_DATA}/cases.json",
    output:
        f"{S9_NN_DATA}/tree.json",
    log:
        "logs/s9/nn_tree.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} tree --dump {input.dump} --auspice {input.auspice} --taxonomy {input.taxonomy} \
            --cases {input.cases} --out {output} 2>&1 | tee {log}
        """


rule s9_nn_slice:
    """One case's slice (laptop, seconds): fitness fitted to both directions of every edge (§1b), its additive share,
    the neutral set and the McCandlish layout (§5). Promote data/neutral-network/slice.<case>.json by hand."""
    input:
        script="s9/scripts/neutral_network.py",
        cases=f"{S9_NN_DATA}/cases.json",
        slice_dump=f"{S9_NN_DATA}/logp.slice.{{case}}.npz",
        dump=S9_NN_DUMP,
        tree=f"{S9_NN_DATA}/tree.json",
    output:
        f"{S9_NN_DATA}/slice.{{case}}.json",
    wildcard_constraints:
        case="|".join(S9_NN_CASES),
    log:
        "logs/s9/nn_slice_{case}.txt",
    shell:
        """
        set -euo pipefail
        python {input.script} slice --case {wildcards.case} --cases {input.cases} --slice-dump {input.slice_dump} \
            --dump {input.dump} --tree-json {input.tree} --out {output} 2>&1 | tee {log}
        """


rule s9_nn_analyses:
    """Laptop target: every neutral-network seam, in data/neutral-network/ (promote by hand)."""
    input:
        f"{S9_NN_DATA}/tree.json",
        expand(f"{S9_NN_DATA}/slice.{{case}}.json", case=S9_NN_CASES),


S9_NN_FIG = "manuscript/viz/neutral-network/data/actino.json"


rule s9_nn_fig:
    """The neutral-network figure data from the promoted seams (laptop, no GPU)."""
    input:
        script="scripts/build_neutral_network_figure.py",
        palette="scripts/palette.py",
        tree=f"{S9_NN_SEAM}/tree.json",
        slices=expand(f"{S9_NN_SEAM}/slice.{{case}}.json", case=S9_NN_CASES),
    output:
        S9_NN_FIG,
    log:
        "logs/s9/nn_fig.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python {input.script} --seam {S9_NN_SEAM} --dataset actino \
            --label "Ribosomal protein S9 neutral network (Actinomycetota)" \
            --out-dir manuscript/viz/neutral-network/data 2>&1 | tee {log}
        """
