# S9 analysis: bacterial ribosomal protein S9 (bac120 / PF00380.20) fixation forecast,
# pooled across five phyla (actino + bacillota + bacter + cyano + pseudo) under a single shared kappa.
#
# Laptop rules prepare inputs and build figures/tables from the committed seams. Under --config gpu=true,
# s9_gpu trains (or reuses staged weights), evaluates and scores branches into the gitignored s9/data/bundle/.
# Fresh weights are exported locally on the host, then pinned and uploaded by s9_publish_weights on the laptop.
# Promote bundles to source-data/ by hand: the seams have no producing rule. See s9/README.md.
# Included .smk files share one Python namespace, so analysis globals carry an S9_ / _S9_ prefix.
import yaml

S9 = config["s9"]
S9_RUN = S9["run_name"]                                   # s9_crossphylum
S9_RUNDIR = f"s9/data/runs/{S9_RUN}"
S9_CORPUS = "s9/data/substitutions.jsonl.zst"
S9_REHEARSAL = "s9/data/atlas-500k.faa.zst"              # broad atlas rehearsal; fetch on demand for the sweep (explicit target, not a DAG dep)
S9_NARROW_MLM = "s9/data/mlm/narrow.faa.zst"            # narrow S9-specific MLM rehearsal (built locally; the PRIMARY recipe)
S9_CONFIG = "s9/configs/s9_crossphylum.yaml"                          # the primary recipe (narrow MLM, λ=0.5, 1 epoch)

# The committed seam (consumed by downstream / validated by `rule s9`). It has NO producing rule,
# so Snakemake treats it as a static input and never tries to rebuild it on a laptop.
S9_SEAM = [
    "s9/source-data/fitness-effects/strat.json",
    "s9/source-data/fitness-effects/dfe.json",
    "s9/source-data/fitness-effects/card_curve.jsonl",
]
# What eval-card produces on the GPU host (gitignored). Promote to the seam with a manual commit.
S9_EVAL_OUT = [p.replace("s9/source-data/fitness-effects/", "s9/data/bundle/") for p in S9_SEAM]

# Render-ready figure data distilled from the committed seam (laptop-runnable, no GPU / no manifold). Only the dataset
# file is declared: viz/fitness-effects/meta.json is shared with other analyses (rubisco) and is upserted by
# build_fitness_effects_data.py. Declaring it would let Snakemake delete it before the job runs, dropping the other
# analyses' entries.
S9_FIG = ["viz/fitness-effects/data/s9.json"]

# --- Recipe sweep (λ × MLM-corpus) ------------------------------------------------------------
# sweep.yaml is the single source of truth (arms + overrides); the per-arm card_curve.jsonl under curves/ is the
# committed seam (promoted by hand like source-data/fitness-effects/, no producing rule). The card-curve component data is
# distilled from them by the laptop-runnable s9_card_curve_data rule.
S9_SWEEP_DIR = "s9/source-data/sweep"
S9_SWEEP_YAML = f"{S9_SWEEP_DIR}/sweep.yaml"
S9_CARD_CURVE_FIG = ["viz/card-curve/data/s9-sweep.json", "viz/card-curve/meta.json"]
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
S9_ABLATION_ARMS = [a["id"] for a in _S9_ABLATION["arms"]]                  # 6 arms, one table row each

S9_PHYLA = ["actino", "bacillota", "bacter", "cyano", "pseudo"]   # pooled cross-phylum S9 (PF00380.20); pseudo added for the 5-phylum sweep pool

# S3 keys are the single source of truth in the pin; read them at parse time.
with open(S9["corpus_pin"]) as _S9_fh:
    _S9_PIN = yaml.safe_load(_S9_fh)
S9_PHYLUM_S3 = {p: _S9_PIN["assets"][f"corpus_{p}"]["s3"] for p in S9_PHYLA}
S9_REHEARSAL_S3 = _S9_PIN["assets"]["rehearsal"]["s3"]
S9_AWS_FLAG = "--no-sign-request" if S9.get("aws_no_sign_request") else ""

# Model weights are exported on the GPU host, then pinned and published explicitly on the laptop.
# In reuse mode the laptop fetches the pinned weights and ships them to the host with their card curve.
S9_WEIGHTS = f"s9/data/weights/{S9_RUN}.safetensors"
S9_PUBLISHED = f"s9/data/weights/{S9_RUN}.s3.txt"  # receipt of s9_publish_weights
S9_CARD_CURVE = f"{S9_RUNDIR}/card_curve.jsonl"
with open(S9["model_pin"]) as _S9_mfh:
    _S9_MODELPIN = yaml.safe_load(_S9_mfh)
S9_MODEL_S3 = _S9_MODELPIN["assets"][S9_RUN]["s3"]                 # .../<run_name>/model.safetensors
S9_MODEL_S3_PREFIX = S9_MODEL_S3.rsplit("/", 1)[0]             # .../<run_name>
S9_RETRAIN = str(config.get("retrain", True)).lower() not in ("false", "0", "no")
S9_GPU = str(config.get("gpu", False)).lower() in ("true", "1", "yes")

# ---- Auspice fitness annotation (score the pinned corpus; annotate the actino tree) ----------
# s9_score_gamma (GPU) scores every substitution's gamma = kappa*ell and sums it per branch (child_id) into a
# small committed seam (branch_fitness.json, like the eval bundle); s9_annotate_auspice (laptop) joins that
# onto the actino Auspice tree by node_id -> {branch_fitness, cumulative_fitness} node attributes. Every non-root
# node is annotated; branches absent from the seam get zero. The tree S3 keys live in the pin
# (auspice_<phylum>); s9_fetch_auspice fetches any one by its {phylum} wildcard.
S9_AUSPICE = "s9/data/auspice/actino.auspice.json"                 # downloaded tree (gitignored)
S9_AUSPICE_ANALYSIS = S9["auspice_analysis"]                       # --analysis namespace (child_id == node_id)
S9_SCORING_CORPUS = "s9/data/auspice/actino.scoring.jsonl.zst"     # uncapped per-branch corpus, ALL branches
S9_BRANCH_FITNESS_OUT = "s9/data/bundle/branch_fitness.json"       # score_gamma output (gitignored)
S9_BRANCH_FITNESS = "s9/source-data/fitness-effects/branch_fitness.json"   # committed seam (promoted by hand)
S9_AUSPICE_OUT = "s9/data/auspice/actino.fitness.auspice.json"    # annotated tree for auspice.us (gitignored)


rule all_s9:
    """Laptop seam: build the S9 figure data from the committed eval bundle + sweep curves (no GPU work)."""
    input:
        S9_SEAM,
        S9_FIG,
        S9_CARD_CURVE_FIG,
        S9_ABLATION_TABLE,


rule s9_fitness_effects_data:
    """Distill the committed bundle into viz/fitness-effects/data/s9.json (+ root meta.json)."""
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
            --out-dir viz/fitness-effects/data 2>&1 | tee {log}
        """


rule s9_card_curve_data:
    """Distill the committed recipe-sweep card curves into viz/card-curve/data/s9-sweep.json (+ meta.json)."""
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
            --out-dir viz/card-curve/data 2>&1 | tee {log}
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
        trees=expand("s9/data/auspice/{phylum}.auspice.json", phylum=S9_PHYLA),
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
    output:
        S9_ABLATION_TABLE,
    log:
        "logs/s9/ablation_table.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_ablation_table.py --scores {input.scores} --out {output} 2>&1 | tee {log}
        """


# ---- Data prep (laptop-runnable: aws CLI + python, no manifold) ------------------------------

rule s9_fetch_phylum:
    """Fetch one pinned per-phylum S9 substitutions corpus from S3 and verify its sha256 against the pin."""
    output:
        "s9/data/{phylum}.jsonl.zst",
    wildcard_constraints:
        phylum="|".join(S9_PHYLA),
    params:
        url=lambda w: S9_PHYLUM_S3[w.phylum],
        flag=S9_AWS_FLAG,
        pin=S9["corpus_pin"],
    log:
        "logs/s9/fetch_{phylum}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} corpus_{wildcards.phylum} {output}
        ) 2>&1 | tee {log}
        """


rule s9_pool_corpus:
    """Pool the per-phylum corpora into the single-group corpus train-card consumes.

    Relabels every record's `group` to one shared tag so the pool collapses to a single shared kappa
    (n_groups=1), matching the published cross-phylum result. manifold reads one corpus file, so the 5
    (decompressed) streams are concatenated and recompressed. Dereplication is already applied upstream.
    """
    input:
        script="s9/scripts/relabel_group.py",
        corpora=expand("s9/data/{phylum}.jsonl.zst", phylum=S9_PHYLA),
    output:
        S9_CORPUS,
    params:
        group=S9["group"],
    log:
        "logs/s9/pool_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        ( for f in {input.corpora}; do zstd -dc "$f"; done \
            | python {input.script} {params.group} \
            | zstd -c > {output} ) 2> {log}
        """


rule s9_fetch_rehearsal:
    """Fetch the pinned atlas-500k MLM rehearsal corpus from S3 and verify its sha256."""
    output:
        S9_REHEARSAL,
    params:
        url=S9_REHEARSAL_S3,
        flag=S9_AWS_FLAG,
        pin=S9["corpus_pin"],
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


# ---- Model weights -------------------------------------------------------------------------
#
# Only the GPU host with retrain=true trains and exports weights. Elsewhere the laptop fetches pinned weights
# and their card curve (or keeps the files already staged). Publishing is an explicit laptop step after syncing
# fresh weights back, so a fully staged host needs no AWS access.

if S9_GPU and S9_RETRAIN:

    rule s9_train_card:
        """Co-train the S9 substitution predictor (manifold train-card). GPU host only."""
        input:
            corpus=S9_CORPUS,
            rehearsal=S9_NARROW_MLM,                      # primary recipe co-trains on the narrow MLM corpus (configs/s9_crossphylum.yaml)
            config=S9_CONFIG,
        output:
            S9_CARD_CURVE,
        log:
            "logs/s9/train_card.txt",
        shell:
            # cd into the analysis dir so the vendored config's relative paths (data/, data/runs/) resolve;
            # the pipe to tee runs in the parent shell (repo root) so {log} is correct.
            """
            set -euo pipefail
            mkdir -p logs/s9
            ( cd s9 && WANDB_MODE=offline manifold train-card --config configs/s9_crossphylum.yaml ) 2>&1 | tee {log}
            """

    rule s9_select_ckpt:
        """Pick the best checkpoint by held-out test_nonsyn_ig, restricted to steps saved on disk."""
        input:
            S9_CARD_CURVE,
        output:
            f"{S9_RUNDIR}/best_ckpt.txt",
        params:
            run_dir=S9_RUNDIR,
        log:
            "logs/s9/select_ckpt.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9
            python scripts/select_ckpt.py {input} --run-dir {params.run_dir} --out {output} 2>&1 | tee {log}
            """

    rule s9_model_weights:
        """Export the selected checkpoint's weights only (~2.3 GB). Local copy, no pin update or network."""
        input:
            best=f"{S9_RUNDIR}/best_ckpt.txt",
        output:
            S9_WEIGHTS,
        params:
            rundir=S9_RUNDIR,
        log:
            "logs/s9/model_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/weights
            cp {params.rundir}/$(cat {input.best})/model.safetensors {output} 2>&1 | tee {log}
            """

else:

    rule s9_fetch_weights:
        """Download the pinned model weights from S3 and verify their sha256 against model.pin.yaml."""
        output:
            S9_WEIGHTS,
        params:
            s3=S9_MODEL_S3, pin=S9["model_pin"], run=S9_RUN, flag=S9_AWS_FLAG,
        log:
            "logs/s9/fetch_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/weights
            (
              aws s3 cp {params.flag} {params.s3} {output}
              python scripts/verify_pin.py {params.pin} {params.run} {output}
            ) 2>&1 | tee {log}
            """

    rule s9_fetch_card_curve:
        """Download the pinned weights' card curve separately, so a missing curve never overwrites weights."""
        output:
            S9_CARD_CURVE,
        params:
            prefix=S9_MODEL_S3_PREFIX, flag=S9_AWS_FLAG,
        log:
            "logs/s9/fetch_card_curve.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 "$(dirname {output})"
            aws s3 cp {params.flag} {params.prefix}/card_curve.jsonl {output} 2>&1 | tee {log}
            """


rule s9_publish_weights:
    """Pin and upload freshly trained weights plus their card curve after syncing them back to the laptop."""
    input:
        weights=S9_WEIGHTS,
        card=S9_CARD_CURVE,
    output:
        S9_PUBLISHED,
    params:
        s3=S9_MODEL_S3, prefix=S9_MODEL_S3_PREFIX,
        pin=S9["model_pin"], run=S9_RUN, flag=S9_AWS_FLAG,
    log:
        "logs/s9/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        (
          python scripts/verify_pin.py --record {params.pin} {params.run} {input.weights}
          aws s3 cp {params.flag} {input.weights} {params.s3}
          aws s3 cp {params.flag} {input.card} {params.prefix}/card_curve.jsonl
          echo "{params.s3} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > {output}
        ) 2>&1 | tee {log}
        """


if S9_GPU:

    rule s9_gpu:
        """Produce the primary eval bundle and actino branch scores, training first when retrain=true."""
        input:
            S9_EVAL_OUT,
            S9_BRANCH_FITNESS_OUT,


    rule s9_eval_card:
        """Score the model weights into the eval bundle (manifold eval-card). GPU host only.

        Writes strat.json + dfe.json + card_curve.jsonl to the gitignored s9/data/bundle/. Promote it
        to the committed seam (s9/source-data/fitness-effects/) with a manual `cp` + commit — this keeps the seam
        free of a producing rule so laptop builds never try to regenerate it.

        Consumes exported or staged pinned weights; manifold copies the run-dir
        card_curve into the bundle. site.json is intentionally not produced: the compact `substitutions` schema
        carries no per-candidate alignment columns, so manifold's eval-card skips the site forecast.
        """
        input:
            weights=S9_WEIGHTS,
            card_curve=S9_CARD_CURVE,
            corpus=S9_CORPUS,
            config=S9_CONFIG,
        output:
            S9_EVAL_OUT,
        params:
            run=S9_RUN,
        log:
            "logs/s9/eval_card.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/bundle
            ( cd s9 && manifold eval-card --config configs/s9_crossphylum.yaml \
                --ckpt data/weights/{params.run}.safetensors \
                --out-dir data/bundle ) 2>&1 | tee {log}
            """


    rule s9_score_gamma:
        """Score every substitution (gamma = kappa*ell) and sum per branch -> branch_fitness.json. GPU host only.

        Scores the UNCAPPED scoring corpus (s9_scoring_corpus) with the trained weights via the exact DFE scoring
        path of manifold.eval.card.dfe, so every tree branch (incl. the >10-sub branches absent from the training
        corpus) gets a per-branch gamma sum. Writes the gitignored s9/data/bundle/branch_fitness.json; promote it to
        the committed seam (s9/source-data/fitness-effects/branch_fitness.json) with a manual cp + commit — the seam has no
        producing rule so laptop builds never try to regenerate it. Not in `rule all`; run explicitly on a GPU host."""
        input:
            weights=S9_WEIGHTS,
            corpus=S9_SCORING_CORPUS,
            script="scripts/score_gamma.py",
        output:
            S9_BRANCH_FITNESS_OUT,
        params:
            group=S9["group"],
        log:
            "logs/s9/score_gamma.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/bundle
            python scripts/score_gamma.py \
                --corpus {input.corpus} \
                --ckpt {input.weights} \
                --group {params.group} \
                --out {output} 2>&1 | tee {log}
            """


# ---- Recipe sweep training ----
# The λ × MLM-corpus sweep is trained out-of-band by s9/scripts/run_sweep.sh (sequential or N-GPU lanes,
# resumable, reads sweep.yaml, with a corpus-sha guard). Each arm's card_curve.jsonl is promoted by hand to
# source-data/sweep/curves/<arm>.jsonl (the committed seam); s9_card_curve_data then distills them into the
# figure. There is deliberately no Snakemake training rule for the sweep -- it is many-armed GPU work the
# dispatcher handles better, and the main train/eval rules above remain the Snakemake-driven path.


# ---- Auspice fitness annotation ---------------------------------------------------------------
#
# Four rules carry model-predicted fitness back onto the actino phylogeny for inspection in auspice.us:
# fetch the tree (laptop) -> rebuild an UNCAPPED per-branch scoring corpus from it (laptop) -> score that into
# the branch_fitness seam (GPU) -> annotate (laptop). The scoring corpus lifts the training corpus's
# max_subs=10 cap so EVERY branch is scored (incl. the >10-substitution branches dropped from training). The
# seam (branch_fitness.json) is promoted to source-data/ by hand like the eval bundle, so a laptop can rebuild
# the annotated tree from the pinned tree + committed seam with no GPU.

rule s9_fetch_auspice:
    """Fetch a pinned per-phylum Auspice tree from S3 and verify (or TOFU-record) its sha256.

    actino feeds the fitness-annotation workflow below (S9_AUSPICE); all five feed s9_narrow_mlm_corpus."""
    output:
        "s9/data/auspice/{phylum}.auspice.json",
    wildcard_constraints:
        phylum="|".join(S9_PHYLA),
    params:
        url=lambda w: _S9_PIN["assets"][f"auspice_{w.phylum}"]["s3"],
        flag=S9_AWS_FLAG,
        pin=S9["corpus_pin"],
    log:
        "logs/s9/fetch_auspice_{phylum}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/auspice
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} auspice_{wildcards.phylum} {output}
        ) 2>&1 | tee {log}
        """


rule s9_narrow_mlm_corpus:
    """Build the narrow MLM-corpus stream (all train nodes: reconstructed internal ancestors ∪ observed leaves)
    from the five pinned per-phylum Auspice trees. Laptop-runnable (stdlib + zstandard). Dedup is insertion-
    ordered, so the trees are passed in the fixed S9_PHYLA order; the freshly built file is checked against the
    sha256 recorded in the sweep manifest (mlm_corpora.narrow) so any drift from the sweep's corpus fails loudly."""
    input:
        script="scripts/build_narrow_mlm_corpus.py",
        builder="scripts/vendor/build_substitutions.py",
        helpers=["scripts/vendor/genetic_code.py", "scripts/vendor/provenance.py"],
        auspice=expand("s9/data/auspice/{phylum}.auspice.json", phylum=S9_PHYLA),
    output:
        "s9/data/mlm/narrow.faa.zst",
    params:
        want=_S9_SWEEP["mlm_corpora"]["narrow"]["sha256"],
    log:
        "logs/s9/narrow_mlm_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/mlm
        python scripts/build_narrow_mlm_corpus.py --auspice {input.auspice} --out {output} 2>&1 | tee {log}
        got=$(shasum -a 256 {output} | cut -d' ' -f1)
        [ "$got" = "{params.want}" ] || {{ echo "narrow sha $got != pinned {params.want}" | tee -a {log} >&2; exit 1; }}
        """


rule s9_scoring_corpus:
    """Rebuild an UNCAPPED per-branch corpus from the fetched tree so every branch can be scored.

    Runs the vendored (pinned) build_substitutions.py with --max-subs lifted, so branches with >10
    substitutions (dropped from the training corpus) are kept. Writes the group tag directly, so the output
    feeds score_gamma without a separate relabel. node_id namespace (--analysis) must match how the tree was
    labeled, so each record's child_id equals the tree node_id. Needs biopython + zstandard (requirements.txt).
    """
    input:
        script="scripts/vendor/build_substitutions.py",
        helpers=["scripts/vendor/genetic_code.py", "scripts/vendor/provenance.py"],
        auspice=S9_AUSPICE,
    output:
        corpus=S9_SCORING_CORPUS,
        stats="s9/data/auspice/actino.scoring.stats.json",
    params:
        analysis=S9_AUSPICE_ANALYSIS,
        group=S9["group"],
    log:
        "logs/s9/scoring_corpus.txt",
    shell:
        # --max-subs 100000000 effectively disables the long-branch cap (keeps every branch's substitutions).
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/auspice
        python scripts/vendor/build_substitutions.py \
            --auspice {input.auspice} --analysis {params.analysis} --group {params.group} \
            --max-subs 100000000 --output {output.corpus} --stats {output.stats} 2>&1 | tee {log}
        """


rule s9_annotate_auspice:
    """Annotate the actino Auspice tree with per-node branch_fitness + cumulative_fitness. Laptop-runnable.

    Joins the committed branch_fitness seam onto the tree by node_id and annotates every non-root node (branches
    absent from the seam -- no-substitution or unscoreable -- get 0), so cumulative_fitness is a complete
    root->node sum. Writes the gitignored annotated tree to open in auspice.us."""
    input:
        script="scripts/annotate_auspice_fitness.py",
        auspice=S9_AUSPICE,
        fitness=S9_BRANCH_FITNESS,
    output:
        S9_AUSPICE_OUT,
    log:
        "logs/s9/annotate_auspice.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9 s9/data/auspice
        python scripts/annotate_auspice_fitness.py \
            --auspice {input.auspice} --fitness {input.fitness} --out {output} 2>&1 | tee {log}
        """


rule s9_auspice_fitness:
    """Convenience target: the annotated actino tree (fetch + annotate; scoring/seam done out of band)."""
    input:
        S9_AUSPICE_OUT,
