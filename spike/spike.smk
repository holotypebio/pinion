# Spike analysis: SARS-CoV-2 spike S1 region — the S9 primary recipe (narrow MLM co-train, λ=0.5,
# ~1 epoch, contextual mu, one kappa) applied to one viral-spike phylogeny.
#
# The model is built by the shared model stage (model/model.smk; `proteins.spike` in config.yaml): fetch and pool
# the one source (spike), build the narrow MLM and scoring corpora, train/eval/score/dump on the GPU host, publish
# the weights. This file holds spike's own ablation builds from the committed seam in spike/source-data/ablation/.
# Included .smk files share one Python namespace, so analysis globals carry a SPIKE_ / _SPIKE_ prefix.
import yaml

SPIKE_CORPUS = "spike/data/substitutions.jsonl.zst"
SPIKE_AUSPICE = "spike/data/auspice/spike.auspice.json"

# The committed eval seam, promoted by hand from the model stage's spike/data/bundle/.
SPIKE_SEAM = [
    "spike/source-data/fitness-effects/strat.json",
    "spike/source-data/fitness-effects/dfe.json",
    "spike/source-data/fitness-effects/card_curve.jsonl",
]

# Model ablation (the manuscript's spike ablation arms: primary, lambda1, aa).
# ablation.yaml is the single source of truth (arms + overrides), read by both scripts/run_ablation.sh and the
# two laptop builds below, shared with the S9 and rubisco ablations.
SPIKE_ABLATION_DIR = "spike/source-data/ablation"
SPIKE_ABLATION_YAML = f"{SPIKE_ABLATION_DIR}/ablation.yaml"
SPIKE_ABLATION_SCORES = f"{SPIKE_ABLATION_DIR}/scores.json"          # promoted seam (per-fixation rows, all arms)
SPIKE_ABLATION_TABLE = f"{SPIKE_ABLATION_DIR}/ablation.json"         # the committed table (built from it)
SPIKE_ABLATION_BUNDLES = "spike/data/ablation"                       # eval bundles from the GPU host (gitignored)
SPIKE_ABLATION_SCORES_OUT = f"{SPIKE_ABLATION_BUNDLES}/scores.json"  # what the join writes (gitignored)
with open(SPIKE_ABLATION_YAML) as _spike_afh:
    _SPIKE_ABLATION = yaml.safe_load(_spike_afh)
SPIKE_ABLATION_ARMS = [a["id"] for a in _SPIKE_ABLATION["arms"]]


rule all_spike:
    """Laptop seam: rebuild the spike ablation table from the committed per-fixation scores (no GPU work)."""
    input:
        SPIKE_SEAM,
        SPIKE_ABLATION_TABLE,


rule spike_ablation_scores:
    """Join the ablation arms' eval bundles into spike/data/ablation/scores.json (laptop; no GPU).

    Inputs are the per-arm strat.json files in spike/data/ablation/ and the committed primary bundle the anchor
    check reproduces; the script also reads the pinned corpus and tree (for the held-out clades). Promote the
    output + curves/ to source-data/ablation/ by hand; the committed table is then rebuilt from the promoted file
    by spike_ablation_table. Not in `all_spike`: a laptop with no bundles has nothing to join."""
    input:
        script="scripts/build_ablation_scores.py",
        manifest=SPIKE_ABLATION_YAML,
        anchor=SPIKE_SEAM[0],
        strat=expand(f"{SPIKE_ABLATION_BUNDLES}/{{arm}}/strat.json", arm=SPIKE_ABLATION_ARMS),
    params:
        # Params, not inputs, as in s9_ablation_scores / rubisco_ablation_scores: avoids pulling S3 fetch rules
        # into the DAG. The script checks the corpus sha and record count against the manifest itself.
        corpus=SPIKE_CORPUS,
        trees=SPIKE_AUSPICE,
    output:
        SPIKE_ABLATION_SCORES_OUT,
    log:
        "logs/spike/ablation_scores.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/spike
        python scripts/build_ablation_scores.py --manifest {input.manifest} \
            --bundles {SPIKE_ABLATION_BUNDLES} --corpus {params.corpus} --trees {params.trees} \
            --anchor {input.anchor} --out {output} 2>&1 | tee {log}
        """


rule spike_ablation_table:
    """Reduce the promoted per-fixation scores to the committed ablation table (laptop; no GPU).

    `snakemake spike` runs this: it rebuilds source-data/ablation/ablation.json from the committed scores.json,
    so the table is reproducible from the repo alone."""
    input:
        script="scripts/build_ablation_table.py",
        scores=SPIKE_ABLATION_SCORES,
        manifest=SPIKE_ABLATION_YAML,
    output:
        SPIKE_ABLATION_TABLE,
    log:
        "logs/spike/ablation_table.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/spike
        python scripts/build_ablation_table.py --scores {input.scores} --manifest {input.manifest} \
            --out {output} 2>&1 | tee {log}
        """
