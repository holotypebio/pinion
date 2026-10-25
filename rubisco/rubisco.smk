# Rubisco analysis: green-plant rbcL (Rubisco large subunit) fixation forecast — the S9 primary recipe
# (narrow MLM co-train, λ=0.5, ~1 epoch, contextual mu, one kappa) applied to one rbcL phylogeny.
#
# Mirrors s9/s9.smk minus the pooling (one analysis -> the fetched corpus is used as-is), the broad rehearsal and
# the sweep. Laptop rules fetch + pin the inputs, build the narrow MLM and scoring corpora, run the context analyses
# and build the figure data; GPU-host rules (train-card -> select-ckpt -> export, eval-card, score-gamma, dump-logp)
# produce the eval bundle and the per-node log-prob dump, promoted by hand to rubisco/source-data/ (the seams have
# no producing rule). Two deliberate divergences from s9.smk:
#   - The GPU rules exist only under `--config gpu=true` (the GPU host). On the laptop their outputs, synced back
#     from the host, are plain inputs, so a laptop build can never schedule a GPU job (or delete its output).
#   - Freshly trained weights are exported locally on the host and pinned + uploaded to S3 by a separate laptop rule
#     (rubisco_publish_weights), so the GPU host needs no AWS sign-in.
# See rubisco/README.md.
#
# Included .smk files share one Python namespace (s9.smk's lambdas read its globals at DAG time), so every
# module-level name here carries a RUBISCO_ / _RUBISCO_ prefix. Never rebind s9's names (_PIN, AWS_FLAG, ...).
import yaml

RUBISCO = config["rubisco"]
RUBISCO_RUN = RUBISCO["run_name"]                                  # rubisco
RUBISCO_GROUP = RUBISCO["group"]                                   # rubisco-nt-full-rbcL (the corpus's own tag)
RUBISCO_RUNDIR = f"rubisco/data/runs/{RUBISCO_RUN}"
RUBISCO_CORPUS = "rubisco/data/substitutions.jsonl.zst"
RUBISCO_NARROW_MLM = "rubisco/data/mlm/narrow.faa.zst"
RUBISCO_CONFIG = "rubisco/configs/rubisco.yaml"

# The committed seam (no producing rule) and what eval-card writes on the GPU host (gitignored).
RUBISCO_SEAM = [
    "rubisco/source-data/fitness-effects/strat.json",
    "rubisco/source-data/fitness-effects/dfe.json",
    "rubisco/source-data/fitness-effects/card_curve.jsonl",
]
RUBISCO_EVAL_OUT = [p.replace("rubisco/source-data/fitness-effects/", "rubisco/data/bundle/") for p in RUBISCO_SEAM]

# Render-ready figure data. Only the dataset file is declared: viz/fitness-effects/meta.json is shared across analyses
# and is upserted by build_fitness_effects_data.py, so no rule declares it (S9 stays the default).
RUBISCO_FIG = "viz/fitness-effects/data/rubisco.json"

# Context-dependence (Analysis 1): the site-specific additive baseline. context_gain.py writes the committed
# analysis result (source-data/context/context_gain.json) and the figure's context-free variant bundle
# (strat.additive.json + dfe.additive.json, alongside the frozen bundle in source-data/fitness-effects/). Like the
# eval bundle these are a committed seam with no producing rule reading them; rubisco_context_gain writes the
# gitignored data/context/ copies, promoted by hand. See rubisco/README.md.
RUBISCO_CONTEXT = "rubisco/source-data/context/context_gain.json"
RUBISCO_ADDITIVE_BUNDLE = [
    "rubisco/source-data/fitness-effects/strat.additive.json",
    "rubisco/source-data/fitness-effects/dfe.additive.json",
]
RUBISCO_CONTEXT_OUT = [
    "rubisco/data/context/context_gain.json",
    "rubisco/data/context/strat.additive.json",
    "rubisco/data/context/dfe.additive.json",
]

with open(RUBISCO["corpus_pin"]) as _rubisco_fh:
    _RUBISCO_PIN = yaml.safe_load(_rubisco_fh)
RUBISCO_AWS_FLAG = "--no-sign-request" if RUBISCO.get("aws_no_sign_request") else ""

RUBISCO_WEIGHTS = f"rubisco/data/weights/{RUBISCO_RUN}.safetensors"
RUBISCO_PUBLISHED = f"rubisco/data/weights/{RUBISCO_RUN}.s3.txt"  # receipt of rubisco_publish_weights
RUBISCO_CARD_CURVE = f"{RUBISCO_RUNDIR}/card_curve.jsonl"
with open(RUBISCO["model_pin"]) as _rubisco_mfh:
    _RUBISCO_MODELPIN = yaml.safe_load(_rubisco_mfh)
RUBISCO_MODEL_S3 = _RUBISCO_MODELPIN["assets"][RUBISCO_RUN]["s3"]     # .../<run_name>/model.safetensors
RUBISCO_MODEL_S3_PREFIX = RUBISCO_MODEL_S3.rsplit("/", 1)[0]         # .../<run_name>
RUBISCO_RETRAIN = str(config.get("retrain", True)).lower() not in ("false", "0", "no")
RUBISCO_GPU = str(config.get("gpu", False)).lower() in ("true", "1", "yes")  # the GPU host passes --config gpu=true

# Auspice fitness annotation (same scheme as S9: uncapped scoring corpus -> per-branch gamma -> node attrs).
RUBISCO_AUSPICE = "rubisco/data/auspice/rbcL.auspice.json"
RUBISCO_SCORING_CORPUS = "rubisco/data/auspice/rbcL.scoring.jsonl.zst"
RUBISCO_BRANCH_FITNESS_OUT = "rubisco/data/bundle/branch_fitness.json"
RUBISCO_BRANCH_FITNESS = "rubisco/source-data/fitness-effects/branch_fitness.json"
RUBISCO_AUSPICE_OUT = "rubisco/data/auspice/rbcL.fitness.auspice.json"

# Preference-profile embedding (Analysis 2): a GPU dump of every node's per-site 20-AA log-probs (logp.npz,
# gitignored, ~1 GB) -> laptop PCA/UMAP of the within-site-centered preference profiles + accessible
# positive-selection counts -> preference_embedding.json -> pushed onto the fitness tree as PC1/PC2/UMAP/count
# node attrs (Auspice scatterplot). preference_embedding.json is the committed seam (promoted by hand from
# rubisco/data/context/, like the eval bundle); logp.npz and the annotated tree stay gitignored in data/.
RUBISCO_LOGP = "rubisco/data/bundle/logp.npz"
RUBISCO_EMBEDDING = "rubisco/source-data/context/preference_embedding.json"
RUBISCO_EMBEDDING_OUT = "rubisco/data/context/preference_embedding.json"
RUBISCO_EMBED_AUSPICE_OUT = "rubisco/data/auspice/rbcL.embedding.auspice.json"

# Effect shifts (Analysis 3): which substitutions reshape other sites' effects, and do the reshapings predict later
# evolution? Laptop/CPU from the same logp.npz dump + the pinned 8RUC structure (residue-pair 3D distances).
# effect_shifts.{json,branches.tsv} is the committed seam (promoted by hand from rubisco/data/context/). The paper's
# context figure (viz/context-dependence) combines it with the Analysis 2 embedding seam.
RUBISCO_STRUCT_CIF = "rubisco/data/structure/8RUC-assembly1.cif"
RUBISCO_STRUCT_DIST = "rubisco/data/structure/8ruc_min_dist.npz"
RUBISCO_SHIFTS = "rubisco/source-data/context/effect_shifts.json"
RUBISCO_SHIFTS_OUT = ["rubisco/data/context/effect_shifts.json", "rubisco/data/context/effect_shifts.branches.tsv"]
RUBISCO_CONTEXT_FIG = "viz/context-dependence/data/rubisco.json"
# C3->C4 landscape convergence: do independent origins shift the full selective-effect profile the same way?
# Laptop/CPU from the same logp.npz dump + the tree; c4_convergence.json is the committed seam (promoted by hand).
RUBISCO_CONVERGENCE = "rubisco/source-data/context/c4_convergence.json"
RUBISCO_CONVERGENCE_OUT = "rubisco/data/context/c4_convergence.json"
# The synonymous yardstick: each node's DFE implies an exact dN/dS (omega = sum mu*phi(gamma) / sum mu over its
# nonsynonymous moves); compared per gamma class and over disjoint tree tiles against the synonymous clock, for the
# full and the additive model. Laptop (MuHead on MPS, else CPU) from the logp dump + the uncapped scoring corpus.
# dnds.json is the committed seam (promoted by hand into source-data/fitness-effects/, beside the eval bundle);
# it feeds panels D (per gamma class) and E (tree tiles) of the fitness-effects figure.
RUBISCO_DNDS = "rubisco/source-data/fitness-effects/dnds.json"
RUBISCO_DNDS_OUT = "rubisco/data/context/dnds.json"

# Model ablation (one lever at a time against the primary recipe; the S9 ablation's six arms, repeated on rbcL).
# ablation.yaml is the single source of truth (arms + overrides), read by both the GPU dispatcher
# (scripts/run_ablation.sh rubisco) and the two laptop builds below, all shared with the S9 ablation (s9/s9.smk).
# The GPU host writes one eval bundle per arm
# into the gitignored rubisco/data/ablation/<arm>/; rubisco_ablation_scores joins those into scores.json, which is
# promoted BY HAND to source-data/ablation/ (like the eval bundle). rubisco_ablation_table then builds the
# committed table from the promoted file, so a laptop reproduces ablation.json with no GPU and no bundles.
RUBISCO_ABLATION_DIR = "rubisco/source-data/ablation"
RUBISCO_ABLATION_YAML = f"{RUBISCO_ABLATION_DIR}/ablation.yaml"
RUBISCO_ABLATION_SCORES = f"{RUBISCO_ABLATION_DIR}/scores.json"          # promoted seam (per-fixation rows, all arms)
RUBISCO_ABLATION_TABLE = f"{RUBISCO_ABLATION_DIR}/ablation.json"         # the committed table (built from it)
RUBISCO_ABLATION_BUNDLES = "rubisco/data/ablation"                       # eval bundles from the GPU host (gitignored)
RUBISCO_ABLATION_SCORES_OUT = f"{RUBISCO_ABLATION_BUNDLES}/scores.json"  # what the join writes (gitignored)
with open(RUBISCO_ABLATION_YAML) as _rubisco_afh:
    _RUBISCO_ABLATION = yaml.safe_load(_rubisco_afh)
RUBISCO_ABLATION_ARMS = [a["id"] for a in _RUBISCO_ABLATION["arms"]]     # 6 arms (the S9 ablation's six rows)
# The ablation's fitness-effects supplement: the primary's panel C (available vs fixed gamma) against the loglinear
# and aa arms', as a static SVG built from three committed dfe seams in source-data/fitness-effects/: dfe.json (the
# primary), dfe.loglinear.json (the loglinear arm's eval bundle, promoted as is) and dfe.aa.json (the aa arm
# re-scored over the primary's pool from its GPU logp dump, by rubisco_ablation_aa_dfe; promoted by hand).
RUBISCO_ABLATION_DFE = ["rubisco/source-data/fitness-effects/dfe.loglinear.json",
                        "rubisco/source-data/fitness-effects/dfe.aa.json"]
RUBISCO_AA_LOGP = "rubisco/data/bundle/logp.aa.npz"                      # the aa arm's dump (GPU, gitignored)
RUBISCO_AA_DFE_OUT = f"{RUBISCO_ABLATION_BUNDLES}/aa/dfe.matched.json"   # what the re-score writes (gitignored)
RUBISCO_ABLATION_DFE_FIG = "manuscript/figures/rubisco-ablation-fitness-effects.svg"


rule all_rubisco:
    """Laptop seam: build the rubisco figure data from the committed eval bundle and context seams (no GPU work)."""
    input:
        RUBISCO_SEAM,
        RUBISCO_ADDITIVE_BUNDLE,
        RUBISCO_CONTEXT,
        RUBISCO_DNDS,
        RUBISCO_FIG,
        RUBISCO_CONTEXT_FIG,
        RUBISCO_ABLATION_TABLE,
        RUBISCO_ABLATION_DFE_FIG,


rule rubisco_fitness_effects_data:
    """Distill the committed bundle into viz/fitness-effects/data/rubisco.json (+ upsert the root meta.json).

    Passes the context-free additive baseline (strat.additive.json + dfe.additive.json) as a `contextFree`
    variant, so the figure can toggle context-dependent <-> context-free (rubisco/scripts/context_gain.py), and
    the synonymous-yardstick seam (dnds.json), which re-anchors panel D on synonymous changes and adds panel E."""
    input:
        script="scripts/build_fitness_effects_data.py",
        palette="scripts/palette.py",
        dfe="rubisco/source-data/fitness-effects/dfe.json",
        strat="rubisco/source-data/fitness-effects/strat.json",
        additive=RUBISCO_ADDITIVE_BUNDLE,
        dnds=RUBISCO_DNDS,
    output:
        RUBISCO_FIG,
    log:
        "logs/rubisco/fitness_effects_data.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python scripts/build_fitness_effects_data.py --bundle rubisco/source-data/fitness-effects \
            --additive-bundle rubisco/source-data/fitness-effects --dnds {input.dnds} \
            --dataset rubisco --label "Rubisco large subunit (rbcL) substitution forecast" \
            --out-dir viz/fitness-effects/data 2>&1 | tee {log}
        """


rule rubisco_context_gain:
    """Fit the context-free site-specific additive baseline and compare its held-out prediction to the frozen
    contextual model and a mutation-only (gamma=0) null (Analysis 1 of the context-dependence spec).

    Laptop CPU, no GPU: the only model-derived input is the contextual mutation supply mu, computed from the
    frozen model's DNA-only MuHead (vendored, no ESM-C trunk); the frozen model's held-out numbers are read from
    the committed bundle (strat.json). Writes context_gain.json + strat.additive.json + dfe.additive.json to the
    gitignored rubisco/data/context/; promote to the committed seam by hand (cp -> source-data/context/ and
    source-data/fitness-effects/, then commit), exactly as the eval bundle is promoted."""
    input:
        script="rubisco/scripts/context_gain.py",
        corpus=RUBISCO_CORPUS,
        auspice=RUBISCO_AUSPICE,
        weights=RUBISCO_WEIGHTS,
        strat="rubisco/source-data/fitness-effects/strat.json",
    output:
        RUBISCO_CONTEXT_OUT,
    threads: 8                                    # torch (the LBFGS fit, the CPU MuHead) honors OMP_NUM_THREADS
    log:
        "logs/rubisco/context_gain.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/context_gain.py run \
            --corpus {input.corpus} --auspice {input.auspice} --weights {input.weights} \
            --full-bundle rubisco/source-data/fitness-effects \
            --out-context rubisco/data/context --out-bundle rubisco/data/context 2>&1 | tee {log}
        """


rule rubisco_ablation_scores:
    """Join the ablation arms' eval bundles into rubisco/data/ablation/scores.json (laptop; no GPU).

    Inputs are the per-arm strat.json files the GPU dispatcher wrote (rsynced back into the gitignored
    rubisco/data/ablation/) and the committed bundle the re-scored primary must reproduce; the script also reads
    the pinned corpus and the pinned tree (for the held-out clades). Promote the output + curves/ to
    source-data/ablation/ by hand, as for the eval bundle; the committed table is then rebuilt from the promoted
    file by rubisco_ablation_table. Not in `all_rubisco`: a laptop with no bundles has nothing to join."""
    input:
        script="scripts/build_ablation_scores.py",
        manifest=RUBISCO_ABLATION_YAML,
        anchor=RUBISCO_SEAM[0],                                # the committed strat.json
        strat=expand(f"{RUBISCO_ABLATION_BUNDLES}/{{arm}}/strat.json", arm=RUBISCO_ABLATION_ARMS),
    params:
        # Params, not inputs, as in s9_ablation_scores: as inputs they would put the S3 fetch rules in this rule's
        # DAG. The script checks the corpus sha and record count against the manifest itself.
        corpus=RUBISCO_CORPUS,
        trees=RUBISCO_AUSPICE,
    output:
        RUBISCO_ABLATION_SCORES_OUT,
    log:
        "logs/rubisco/ablation_scores.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python scripts/build_ablation_scores.py --manifest {input.manifest} \
            --bundles {RUBISCO_ABLATION_BUNDLES} --corpus {params.corpus} --trees {params.trees} \
            --anchor {input.anchor} --out {output} 2>&1 | tee {log}
        """


rule rubisco_ablation_table:
    """Reduce the promoted per-fixation scores to the committed ablation table (laptop; no GPU).

    `snakemake rubisco` runs this: it rebuilds source-data/ablation/ablation.json from the committed scores.json,
    so the table is reproducible from the repo alone."""
    input:
        script="scripts/build_ablation_table.py",
        scores=RUBISCO_ABLATION_SCORES,
    output:
        RUBISCO_ABLATION_TABLE,
    log:
        "logs/rubisco/ablation_table.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python scripts/build_ablation_table.py --scores {input.scores} --out {output} 2>&1 | tee {log}
        """


rule rubisco_ablation_aa_dfe:
    """Re-score the amino-acid arm's available pool over the primary's candidates (laptop; no GPU).

    The aa arm's own dfe.json counts all 19·L amino-acid changes; this scores the primary's pool (the
    single-nucleotide nonsynonymous changes of each distinct parent ORF) from that arm's per-node logp dump, and
    keeps the arm's own fixed changes. It fails unless the pool holds exactly the primary's n_background_full
    changes. Promote the output to source-data/fitness-effects/dfe.aa.json by hand. Not in `all_rubisco`: the
    dump comes from the GPU host."""
    input:
        script="rubisco/scripts/matched_pool_dfe.py",
        lib=["rubisco/scripts/dnds_calibration.py", "rubisco/scripts/effect_shifts.py",
             "rubisco/scripts/preference_profiles.py"],
        dump=RUBISCO_AA_LOGP,                                  # GPU outputs, synced back from the host
        bundle=f"{RUBISCO_ABLATION_BUNDLES}/aa/dfe.json",
        anchor="rubisco/source-data/fitness-effects/dfe.json",
        corpus=RUBISCO_CORPUS,
        auspice=RUBISCO_AUSPICE,
    output:
        RUBISCO_AA_DFE_OUT,
    log:
        "logs/rubisco/ablation_aa_dfe.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/matched_pool_dfe.py --dump {input.dump} --bundle {input.bundle} \
            --anchor {input.anchor} --corpus {input.corpus} --auspice {input.auspice} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_ablation_dfe_figure:
    """The ablation's fitness-effects supplement (manuscript/figures/rubisco-ablation-fitness-effects.svg) from the
    three committed dfe seams alone: two rows (loglinear, aa) of the primary's panel C, the arm's, and the arm's
    fixed gamma against the primary's. Labels in embedded IBM Plex Sans, tick numerals in IBM Plex Mono."""
    input:
        script="rubisco/scripts/build_ablation_dfe_figure.py",
        palette="scripts/palette.py",
        fonts=["viz/lib/fonts/IBMPlexSans-Variable.woff2", "viz/lib/fonts/IBMPlexMono-400.woff2"],
        primary="rubisco/source-data/fitness-effects/dfe.json",
        arms=RUBISCO_ABLATION_DFE,
    output:
        RUBISCO_ABLATION_DFE_FIG,
    log:
        "logs/rubisco/ablation_dfe_figure.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/build_ablation_dfe_figure.py --bundle rubisco/source-data/fitness-effects \
            --out {output} 2>&1 | tee {log}
        """


# ---- Data prep (laptop-runnable: aws CLI + python, no manifold) ------------------------------

rule rubisco_fetch_corpus:
    """Fetch the pinned rbcL substitutions corpus from S3 and verify its sha256 against the pin.

    Used as-is: the records already carry the single group `rubisco-nt-full-rbcL` (one kappa), so unlike S9
    there is no pool/relabel step."""
    output:
        RUBISCO_CORPUS,
    params:
        url=_RUBISCO_PIN["assets"]["corpus"]["s3"],
        flag=RUBISCO_AWS_FLAG,
        pin=RUBISCO["corpus_pin"],
    log:
        "logs/rubisco/fetch_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} corpus {output}
        ) 2>&1 | tee {log}
        """


rule rubisco_fetch_auspice:
    """Fetch the pinned rbcL Auspice tree from S3 and verify its sha256 (feeds the narrow MLM corpus, the
    scoring corpus and the fitness annotation)."""
    output:
        RUBISCO_AUSPICE,
    params:
        url=_RUBISCO_PIN["assets"]["auspice"]["s3"],
        flag=RUBISCO_AWS_FLAG,
        pin=RUBISCO["corpus_pin"],
    log:
        "logs/rubisco/fetch_auspice.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/auspice
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} auspice {output}
        ) 2>&1 | tee {log}
        """


rule rubisco_narrow_mlm_corpus:
    """Build the narrow rbcL MLM-corpus stream (every train node: reconstructed internal ancestors ∪ observed
    leaves) from the pinned tree, then check it against the pin (mlm_narrow; trust-on-first-use)."""
    input:
        script="scripts/build_narrow_mlm_corpus.py",
        auspice=RUBISCO_AUSPICE,
    output:
        RUBISCO_NARROW_MLM,
    params:
        pin=RUBISCO["corpus_pin"],
    log:
        "logs/rubisco/narrow_mlm_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/mlm
        (
          python scripts/build_narrow_mlm_corpus.py --auspice {input.auspice} --out {output}
          python scripts/verify_pin.py {params.pin} mlm_narrow {output}
        ) 2>&1 | tee {log}
        """


rule rubisco_scoring_corpus:
    """Rebuild an UNCAPPED per-branch corpus from the fetched tree so every branch can be scored.

    Runs the vendored (pinned) build_substitutions.py with --max-subs lifted. --analysis must match how the tree
    was labeled, so each record's child_id equals the tree node_id; --group writes the training group tag."""
    input:
        script="scripts/vendor/build_substitutions.py",
        auspice=RUBISCO_AUSPICE,
    output:
        corpus=RUBISCO_SCORING_CORPUS,
        stats="rubisco/data/auspice/rbcL.scoring.stats.json",
    params:
        analysis=RUBISCO["auspice_analysis"],
        group=RUBISCO_GROUP,
    log:
        "logs/rubisco/scoring_corpus.txt",
    shell:
        # --max-subs 100000000 effectively disables the long-branch cap (keeps every branch's substitutions).
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/auspice
        python scripts/vendor/build_substitutions.py \
            --auspice {input.auspice} --analysis {params.analysis} --group {params.group} \
            --max-subs 100000000 --output {output.corpus} --stats {output.stats} 2>&1 | tee {log}
        """


# ---- Model weights -----------------------------------------------------------------------------------------
#
# On the GPU host with retrain=true: train-card -> select-ckpt -> export the selected weights (a local copy, no
# network); rubisco_publish_weights then pins and uploads them from the laptop. Everywhere else the weights are the
# pinned ones, downloaded from S3 and sha-verified, or kept when already present: copied onto a GPU host that is not
# signed in to AWS, or synced back to the laptop after a retrain (before publishing).

if RUBISCO_GPU and RUBISCO_RETRAIN:

    rule rubisco_train_card:
        """Co-train the rbcL substitution predictor (manifold train-card). GPU host only."""
        input:
            corpus=RUBISCO_CORPUS,
            rehearsal=RUBISCO_NARROW_MLM,
            config=RUBISCO_CONFIG,
        output:
            RUBISCO_CARD_CURVE,
        log:
            "logs/rubisco/train_card.txt",
        shell:
            # cd into the analysis dir so the config's relative paths (data/, data/runs/) resolve.
            """
            set -euo pipefail
            mkdir -p logs/rubisco
            ( cd rubisco && WANDB_MODE=offline manifold train-card --config configs/rubisco.yaml ) 2>&1 | tee {log}
            """

    rule rubisco_select_ckpt:
        """Pick the best checkpoint by held-out test_nonsyn_ig, restricted to steps saved on disk."""
        input:
            RUBISCO_CARD_CURVE,
        output:
            f"{RUBISCO_RUNDIR}/best_ckpt.txt",
        params:
            run_dir=RUBISCO_RUNDIR,
        log:
            "logs/rubisco/select_ckpt.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco
            python scripts/select_ckpt.py {input} --run-dir {params.run_dir} --out {output} 2>&1 | tee {log}
            """

    rule rubisco_model_weights:
        """Export the selected checkpoint's weights (model.safetensors only, ~2.3 GB). Local copy, no network."""
        input:
            best=f"{RUBISCO_RUNDIR}/best_ckpt.txt",
        output:
            RUBISCO_WEIGHTS,
        params:
            rundir=RUBISCO_RUNDIR,
        log:
            "logs/rubisco/model_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/weights
            cp {params.rundir}/$(cat {input.best})/model.safetensors {output} 2>&1 | tee {log}
            """

else:

    rule rubisco_fetch_weights:
        """Download the pinned model weights from S3 and verify their sha256 against model.pin.yaml."""
        output:
            RUBISCO_WEIGHTS,
        params:
            s3=RUBISCO_MODEL_S3, pin=RUBISCO["model_pin"], run=RUBISCO_RUN, flag=RUBISCO_AWS_FLAG,
        log:
            "logs/rubisco/fetch_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/weights
            (
              aws s3 cp {params.flag} {params.s3} {output}
              python scripts/verify_pin.py {params.pin} {params.run} {output}
            ) 2>&1 | tee {log}
            """

    rule rubisco_fetch_card_curve:
        """Download the pinned weights' training card curve from S3 (eval-card copies it into the bundle). A rule of
        its own, so a missing curve never re-downloads, and overwrites, weights that are already present."""
        output:
            RUBISCO_CARD_CURVE,
        params:
            prefix=RUBISCO_MODEL_S3_PREFIX, flag=RUBISCO_AWS_FLAG,
        log:
            "logs/rubisco/fetch_card_curve.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco "$(dirname {output})"
            aws s3 cp {params.flag} {params.prefix}/card_curve.jsonl {output} 2>&1 | tee {log}
            """


rule rubisco_publish_weights:
    """Record freshly trained weights' sha256 in model.pin.yaml and upload them (+ card_curve.jsonl) to
    s3://pegasus-model-weights/next-step-prediction/<run_name>/. Laptop (signed in to AWS), after the GPU host's
    weights and card curve are synced back. --record forces the pin to the fresh weights."""
    input:
        weights=RUBISCO_WEIGHTS,
        card=RUBISCO_CARD_CURVE,
    output:
        RUBISCO_PUBLISHED,
    params:
        s3=RUBISCO_MODEL_S3, prefix=RUBISCO_MODEL_S3_PREFIX,
        pin=RUBISCO["model_pin"], run=RUBISCO_RUN, flag=RUBISCO_AWS_FLAG,
    log:
        "logs/rubisco/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        (
          python scripts/verify_pin.py --record {params.pin} {params.run} {input.weights}
          aws s3 cp {params.flag} {input.weights} {params.s3}
          aws s3 cp {params.flag} {input.card} {params.prefix}/card_curve.jsonl
          echo "{params.s3} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > {output}
        ) 2>&1 | tee {log}
        """


# ---- GPU host: eval bundle, branch fitness, per-node log-probs (defined only under --config gpu=true) ---------
#
# Run in the manifold env, with its `manifold` and `python` first on PATH. The outputs land in the gitignored
# rubisco/data/; the laptop syncs them back and promotes the seams by hand.

if RUBISCO_GPU:

    rule rubisco_gpu:
        """Everything the laptop needs from the GPU host: the eval bundle, branch fitness and the logp dump (and,
        under retrain=true, the trained weights and their card curve on the way)."""
        input:
            RUBISCO_EVAL_OUT,
            RUBISCO_BRANCH_FITNESS_OUT,
            RUBISCO_LOGP,

    rule rubisco_eval_card:
        """Score the model weights into the eval bundle (manifold eval-card).

        Writes strat.json + dfe.json + card_curve.jsonl to the gitignored rubisco/data/bundle/; promote to the
        committed seam (rubisco/source-data/fitness-effects/) with a manual cp + commit. As for S9, no site.json:
        the compact substitutions schema carries no per-candidate alignment columns."""
        input:
            weights=RUBISCO_WEIGHTS,
            card_curve=RUBISCO_CARD_CURVE,
            corpus=RUBISCO_CORPUS,
            config=RUBISCO_CONFIG,
        output:
            RUBISCO_EVAL_OUT,
        params:
            run=RUBISCO_RUN,
        log:
            "logs/rubisco/eval_card.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/bundle
            ( cd rubisco && manifold eval-card --config configs/rubisco.yaml \
                --ckpt data/weights/{params.run}.safetensors \
                --out-dir data/bundle ) 2>&1 | tee {log}
            """

    rule rubisco_score_gamma:
        """Score every substitution of the uncapped scoring corpus (gamma = kappa*ell) and sum per branch ->
        branch_fitness.json, for the Auspice fitness annotation. Promote to the committed seam by hand like the eval
        bundle."""
        input:
            weights=RUBISCO_WEIGHTS,
            corpus=RUBISCO_SCORING_CORPUS,
            script="scripts/score_gamma.py",
        output:
            RUBISCO_BRANCH_FITNESS_OUT,
        params:
            group=RUBISCO_GROUP,
        log:
            "logs/rubisco/score_gamma.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/bundle
            python scripts/score_gamma.py \
                --corpus {input.corpus} \
                --ckpt {input.weights} \
                --group {params.group} \
                --out {output} 2>&1 | tee {log}
            """

    rule rubisco_dump_logp:
        """Forward the frozen model over EVERY tree node and dump its per-site 20-AA log-probs -> logp.npz (~1 GB,
        gitignored): the raw material for the context analyses (preference embedding, effect shifts, C3->C4
        convergence, the dN/dS yardstick). Deduped forward by ORF-aa string; alignment columns kept per node."""
        input:
            weights=RUBISCO_WEIGHTS,
            auspice=RUBISCO_AUSPICE,
            corpus=RUBISCO_CORPUS,
            script="scripts/dump_logp.py",
        output:
            RUBISCO_LOGP,
        params:
            group=RUBISCO_GROUP,
        log:
            "logs/rubisco/dump_logp.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/bundle
            python scripts/dump_logp.py \
                --auspice {input.auspice} --ckpt {input.weights} --corpus {input.corpus} \
                --group {params.group} --out {output} 2>&1 | tee {log}
            """


# ---- Auspice fitness annotation ---------------------------------------------------------------

rule rubisco_annotate_auspice:
    """Annotate the rbcL Auspice tree with per-node branch_fitness + cumulative_fitness from the committed seam
    (every non-root node; absent branches get 0). Laptop-runnable; the annotated tree stays in gitignored data/."""
    input:
        script="scripts/annotate_auspice_fitness.py",
        auspice=RUBISCO_AUSPICE,
        fitness=RUBISCO_BRANCH_FITNESS,
    output:
        RUBISCO_AUSPICE_OUT,
    log:
        "logs/rubisco/annotate_auspice.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/auspice
        python scripts/annotate_auspice_fitness.py \
            --auspice {input.auspice} --fitness {input.fitness} --out {output} 2>&1 | tee {log}
        """


rule rubisco_auspice_fitness:
    """Convenience target: the annotated rbcL tree (fetch + annotate; scoring/seam done out of band)."""
    input:
        RUBISCO_AUSPICE_OUT,


# ---- Preference-profile embedding (Analysis 2) ------------------------------------------------

rule rubisco_preference_profiles:
    """Embed each node's mutational-preference profile (PCA then UMAP of the within-site-centered 20-AA effects
    over confident sites) and count its nucleotide-accessible positively-selected swaps (full model vs the
    additive baseline). Laptop/CPU: reads the GPU logp.npz dump + the committed additive beta/kappa
    (context_gain.json) + the tree (clade for lineage-balanced PCA sampling). Writes preference_embedding.json to
    gitignored rubisco/data/context/; promote to the committed seam by hand (cp -> source-data/context/)."""
    input:
        script="rubisco/scripts/preference_profiles.py",
        dump=RUBISCO_LOGP,
        context_gain=RUBISCO_CONTEXT,
        auspice=RUBISCO_AUSPICE,
    output:
        RUBISCO_EMBEDDING_OUT,
    log:
        "logs/rubisco/preference_profiles.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/preference_profiles.py run \
            --dump {input.dump} --context-gain {input.context_gain} --auspice {input.auspice} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_annotate_auspice_embedding:
    """Push PC1/PC2/UMAP + the accessible positive-selection counts (Analysis 2) and each branch's background shift
    at unchanged sites (Analysis 3: shift_rms, n_reshaped) onto the fitness-annotated rbcL tree (flat per-node
    join on node_id), so Auspice's scatterplot layout can embed the tree in preference space (x=PC1, y=PC2).
    Then gives clade / pathway / train_test / order / cumulative_fitness the shared figure palette
    (scripts/color_auspice.py), as meta.colorings[].scale. Reads the committed context seams; chained after
    rubisco_annotate_auspice. Laptop-runnable."""
    input:
        script="scripts/annotate_auspice_embedding.py",
        color="scripts/color_auspice.py",
        palette="scripts/palette.py",
        dense="scripts/palette_dense.json",
        auspice=RUBISCO_AUSPICE_OUT,
        embedding=RUBISCO_EMBEDDING,
        shifts=RUBISCO_SHIFTS,
    output:
        RUBISCO_EMBED_AUSPICE_OUT,
    log:
        "logs/rubisco/annotate_auspice_embedding.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/auspice
        python scripts/annotate_auspice_embedding.py \
            --auspice {input.auspice} --embedding {input.embedding} {input.shifts} --out {output} 2>&1 | tee {log}
        python scripts/color_auspice.py --auspice {output} --out {output} \
            --tree-order order --diverging cumulative_fitness 2>&1 | tee -a {log}
        """


rule rubisco_auspice_embedding:
    """Convenience target: the rbcL tree annotated with both cumulative fitness and the preference embedding."""
    input:
        RUBISCO_EMBED_AUSPICE_OUT,


# ---- Effect shifts (Analysis 3) + the paper's context figure ------------------------------------

rule rubisco_fetch_structure:
    """Fetch spinach Rubisco 8RUC (RCSB biological assembly 1, L8S8) and verify it against the pin
    (structure_8ruc; trust-on-first-use, like mlm_narrow)."""
    output:
        RUBISCO_STRUCT_CIF,
    params:
        url=_RUBISCO_PIN["assets"]["structure_8ruc"]["url"],
        pin=RUBISCO["corpus_pin"],
    log:
        "logs/rubisco/fetch_structure.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/structure
        (
          curl -sSfL -o {output} {params.url}
          python scripts/verify_pin.py {params.pin} structure_8ruc {output}
        ) 2>&1 | tee {log}
        """


rule rubisco_structure_distances:
    """Residue-pair minimum heavy-atom distances in the 8RUC L8S8 assembly (min over large-subunit chain pairs),
    indexed by alignment column through the spinach tip's column map; fails unless 8RUC matches the spinach
    tip's residues. Laptop; gitignored output (derivable from the pin)."""
    input:
        script="rubisco/scripts/structure_distances.py",
        cif=RUBISCO_STRUCT_CIF,
        dump=RUBISCO_LOGP,
    output:
        RUBISCO_STRUCT_DIST,
    log:
        "logs/rubisco/structure_distances.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/structure_distances.py --cif {input.cif} --dump {input.dump} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_effect_shifts:
    """Analysis 3 (spec section 3): per-branch effect shifts at unchanged sites, frozen-vs-updated backgrounds on the
    held-out events, later evolution under updated vs frozen preferences, and prespecified heatmap cases.
    Laptop/CPU: the logp dump, the tree, the capped corpus + strat.json (the +2.40 anchor), the MuHead (mu) and
    the 8RUC distances. Writes to gitignored rubisco/data/context/; promote to the committed seam by hand."""
    input:
        script="rubisco/scripts/effect_shifts.py",
        lib=["rubisco/scripts/context_gain.py", "rubisco/scripts/preference_profiles.py"],
        dump=RUBISCO_LOGP,
        weights=RUBISCO_WEIGHTS,
        auspice=RUBISCO_AUSPICE,
        corpus=RUBISCO_CORPUS,
        strat="rubisco/source-data/fitness-effects/strat.json",
        structure=RUBISCO_STRUCT_DIST,
    output:
        RUBISCO_SHIFTS_OUT,
    threads: 8                                    # torch (the CPU MuHead) honors OMP_NUM_THREADS, which Snakemake sets
    log:
        "logs/rubisco/effect_shifts.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/effect_shifts.py run \
            --dump {input.dump} --auspice {input.auspice} --corpus {input.corpus} --weights {input.weights} \
            --strat {input.strat} --structure {input.structure} --out-dir rubisco/data/context 2>&1 | tee {log}
        """


rule rubisco_c4_convergence:
    """C3->C4 landscape convergence: per origin (pathway_transition.py's rules), the shift in the full centered
    selective-effect profile from the last non-C4 ancestor to its internal C4 nodes, aligned against the other
    families' shifts, vs matched non-nested pure-C3 placebo branches; hierarchical (family -> origin) bootstrap.
    Laptop/CPU; writes to gitignored rubisco/data/context/, promote to the committed seam by hand."""
    input:
        script="rubisco/scripts/c4_convergence.py",
        lib=["rubisco/scripts/effect_shifts.py", "rubisco/scripts/preference_profiles.py"],
        dump=RUBISCO_LOGP,
        auspice=RUBISCO_AUSPICE,
    output:
        RUBISCO_CONVERGENCE_OUT,
    log:
        "logs/rubisco/c4_convergence.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/c4_convergence.py run --dump {input.dump} --auspice {input.auspice} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_dnds:
    """The synonymous yardstick: dN/dS per gamma class (observed nonsynonymous fixations over their neutral
    expectation from each branch's synonymous clock, against phi) and over disjoint tree tiles (empirical vs the
    model's exact expectation from each parent's DFE), for the full and the additive model. Laptop: the logp dump,
    the tree, the uncapped scoring corpus, the MuHead (mu) and the additive beta; the committed dfe.json /
    dfe.additive.json are the anchors. Writes to gitignored rubisco/data/context/; promote to
    source-data/fitness-effects/ by hand."""
    input:
        script="rubisco/scripts/dnds_calibration.py",
        lib=["rubisco/scripts/effect_shifts.py", "rubisco/scripts/preference_profiles.py",
             "rubisco/scripts/context_gain.py", "rubisco/scripts/build_context_figure.py"],
        dump=RUBISCO_LOGP,
        weights=RUBISCO_WEIGHTS,
        auspice=RUBISCO_AUSPICE,
        corpus=ancient(RUBISCO_SCORING_CORPUS),
        context=RUBISCO_CONTEXT,
        anchors=["rubisco/source-data/fitness-effects/dfe.json", "rubisco/source-data/fitness-effects/dfe.additive.json"],
    output:
        RUBISCO_DNDS_OUT,
    threads: 8                                    # torch (the CPU MuHead) honors OMP_NUM_THREADS, which Snakemake sets
    log:
        "logs/rubisco/dnds.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/dnds_calibration.py run \
            --dump {input.dump} --auspice {input.auspice} --corpus {input.corpus} --weights {input.weights} \
            --context-gain {input.context} --full-bundle rubisco/source-data/fitness-effects \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_context_fig:
    """The paper's context figure data (viz/context-dependence/data/rubisco.json + upsert of its meta.json) from the
    committed context seams (the Analysis 2 embedding, the C3->C4 convergence and the Analysis 3 effect shifts),
    plus the pinned tree (clade / pathway / parents for the preference-space panel)."""
    input:
        script="rubisco/scripts/build_context_figure.py",
        palette="scripts/palette.py",
        embedding=RUBISCO_EMBEDDING,
        convergence=RUBISCO_CONVERGENCE,
        shifts=RUBISCO_SHIFTS,
        auspice=RUBISCO_AUSPICE,
    output:
        RUBISCO_CONTEXT_FIG,
    params:
        # panel C opens on a case whose strongest reshaping is a 3D contact (I225 at 3.3 A), matching panel D
        default_case="A228S",
    log:
        "logs/rubisco/context_fig.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/build_context_figure.py --embedding {input.embedding} \
            --convergence {input.convergence} --shifts {input.shifts} \
            --auspice {input.auspice} --dataset rubisco --label "Rubisco large subunit (rbcL) context dependence" \
            --default-case {params.default_case} \
            --out-dir viz/context-dependence/data 2>&1 | tee {log}
        """
