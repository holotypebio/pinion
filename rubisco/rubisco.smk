# Rubisco analysis: green-plant rbcL (Rubisco large subunit) fixation forecast — the S9 primary recipe
# (narrow MLM co-train, λ=0.5, ~1 epoch, contextual mu, one kappa) applied to one rbcL phylogeny.
#
# Mirrors s9/s9.smk minus the pooling (one analysis -> the fetched corpus is used as-is), the broad rehearsal and
# the sweep. Laptop-runnable rules fetch + pin the inputs and build the narrow MLM and scoring corpora; GPU-host
# rules (train-card -> select-ckpt -> weights -> eval-card, and score-gamma) produce the eval bundle, promoted by
# hand to rubisco/source-data/fitness-effects/ (the seam has no producing rule). One deliberate divergence from
# s9.smk: under retrain=true the weights are exported locally and published to S3 by a separate laptop-side
# rule (rubisco_publish_weights), so a GPU host without AWS credentials can run the whole GPU chain. See
# rubisco/README.md.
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

# Auspice fitness annotation (same scheme as S9: uncapped scoring corpus -> per-branch gamma -> node attrs).
RUBISCO_AUSPICE = "rubisco/data/auspice/rbcL.auspice.json"
RUBISCO_SCORING_CORPUS = "rubisco/data/auspice/rbcL.scoring.jsonl.zst"
RUBISCO_BRANCH_FITNESS_OUT = "rubisco/data/bundle/branch_fitness.json"
RUBISCO_BRANCH_FITNESS = "rubisco/source-data/fitness-effects/branch_fitness.json"
RUBISCO_AUSPICE_OUT = "rubisco/data/auspice/rbcL.fitness.auspice.json"

# Pathway-transition analysis (C3->C4 / C3->CAM / C3->C3-C4 origins). score_gamma also writes per-record gamma and
# a per-parent candidate dump; both are promoted by hand like the eval bundle (the dump stays gitignored; only
# priming.json, extracted from it on the laptop, is committed).
RUBISCO_GAMMA_RECORDS_OUT = "rubisco/data/bundle/substitution_gamma.json"
RUBISCO_CANDIDATES = "rubisco/data/bundle/candidates.npz"
RUBISCO_PRIMING_OUT = "rubisco/data/bundle/priming.json"
RUBISCO_GAMMA_RECORDS = "rubisco/source-data/fitness-effects/substitution_gamma.json"
RUBISCO_PRIMING = "rubisco/source-data/fitness-effects/priming.json"
# Mutation-selection follow-up (selection_shift.py): the model's own per-parent mu (MuHead) and the fitted
# departures from the C3 landscape; selection.json is promoted by hand to the committed seam like priming.json.
RUBISCO_MU = "rubisco/data/bundle/mu.json"
RUBISCO_SELECTION_OUT = "rubisco/data/bundle/selection.json"
RUBISCO_SELECTION = "rubisco/source-data/fitness-effects/selection.json"
RUBISCO_TRANSITIONS = {"c4": "C4", "cam": "CAM", "c2": "C3-C4"}   # dataset tag -> pathway target
RUBISCO_TRANSITION_LABELS = {
    "c4": "rbcL fitness effects around C3→C4 origins",
    "cam": "rbcL fitness effects around C3→CAM origins",
    "c2": "rbcL fitness effects around C3→C3-C4 (C2) origins",
}


rule all_rubisco:
    """Laptop seam: build the rubisco figure data from the committed eval bundle (no GPU work)."""
    input:
        RUBISCO_SEAM,
        RUBISCO_FIG,


rule rubisco_fitness_effects_data:
    """Distill the committed bundle into viz/fitness-effects/data/rubisco.json (+ upsert the root meta.json)."""
    input:
        script="scripts/build_fitness_effects_data.py",
        dfe="rubisco/source-data/fitness-effects/dfe.json",
        strat="rubisco/source-data/fitness-effects/strat.json",
    output:
        RUBISCO_FIG,
    log:
        "logs/rubisco/fitness_effects_data.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python scripts/build_fitness_effects_data.py --bundle rubisco/source-data/fitness-effects \
            --dataset rubisco --label "Rubisco large subunit (rbcL) substitution forecast" \
            --out-dir viz/fitness-effects/data 2>&1 | tee {log}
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


# ---- GPU host (CUDA GPU): produce the model weights, then score. Not in `rule all`; run explicitly. ----
#
# retrain=true trains + selects + exports the weights locally (no network); rubisco_publish_weights then pins and
# uploads them from a credentialed machine. retrain=false downloads the pinned weights and skips training.

if RUBISCO_RETRAIN:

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

    rule rubisco_publish_weights:
        """Record the trained weights' sha256 in model.pin.yaml and upload them (+ card_curve.jsonl) to
        s3://pegasus-model-weights/next-step-prediction/<run_name>/. Run on a machine with AWS credentials (the
        laptop), after the GPU outputs are synced back. --record forces the pin to the fresh weights."""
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

else:

    rule rubisco_model_weights:
        """Download the pinned model weights (+ card curve) from S3 and verify the sha (retrain=false)."""
        output:
            weights=RUBISCO_WEIGHTS,
            card=RUBISCO_CARD_CURVE,
        params:
            s3=RUBISCO_MODEL_S3, prefix=RUBISCO_MODEL_S3_PREFIX,
            pin=RUBISCO["model_pin"], run=RUBISCO_RUN, flag=RUBISCO_AWS_FLAG,
        log:
            "logs/rubisco/model_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/rubisco rubisco/data/weights "$(dirname {output.card})"
            (
              aws s3 cp {params.flag} {params.s3} {output.weights}
              python scripts/verify_pin.py {params.pin} {params.run} {output.weights}
              aws s3 cp {params.flag} {params.prefix}/card_curve.jsonl {output.card}
            ) 2>&1 | tee {log}
            """


rule rubisco_eval_card:
    """Score the model weights into the eval bundle (manifold eval-card). GPU host only.

    Writes strat.json + dfe.json + card_curve.jsonl to the gitignored rubisco/data/bundle/; promote to the
    committed seam (rubisco/source-data/fitness-effects/) with a manual cp + commit. As for S9, no site.json: the
    compact substitutions schema carries no per-candidate alignment columns."""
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


# ---- Auspice fitness annotation ---------------------------------------------------------------

rule rubisco_score_gamma:
    """Score every substitution of the uncapped scoring corpus (gamma = kappa*ell) and sum per branch ->
    branch_fitness.json; also write per-record gamma (+ candidate percentile) and the per-parent candidate dump for
    the pathway-transition analysis. GPU host only; promote branch_fitness.json and substitution_gamma.json to the
    committed seam by hand like the eval bundle (candidates.npz stays gitignored)."""
    input:
        weights=RUBISCO_WEIGHTS,
        corpus=RUBISCO_SCORING_CORPUS,
        script="scripts/score_gamma.py",
    output:
        fitness=RUBISCO_BRANCH_FITNESS_OUT,
        records=RUBISCO_GAMMA_RECORDS_OUT,
        candidates=RUBISCO_CANDIDATES,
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
            --out {output.fitness} --records-out {output.records} \
            --candidates-out {output.candidates} 2>&1 | tee {log}
        """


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


# ---- Pathway transitions: fitness effects around C3->C4 / C3->CAM / C3->C3-C4 origins ---------------------

rule rubisco_extract_priming:
    """Read the model gamma of each convergent / literature state at the origin and placebo pre-path ancestors out
    of the candidate dump -> priming.json. CPU-only, but part of the GPU-host chain (run it right after
    rubisco_score_gamma, from the bundle): targeting it on the laptop would pull in the GPU rule whenever
    scripts/score_gamma.py is newer than the bundle. Promote the output to the committed seam by hand."""
    input:
        script="rubisco/scripts/pathway_transition.py",
        auspice=RUBISCO_AUSPICE,
        corpus=RUBISCO_SCORING_CORPUS,
        gamma=RUBISCO_GAMMA_RECORDS_OUT,
        candidates=RUBISCO_CANDIDATES,
    output:
        RUBISCO_PRIMING_OUT,
    log:
        "logs/rubisco/extract_priming.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/pathway_transition.py extract-priming --auspice {input.auspice} \
            --corpus {input.corpus} --gamma {input.gamma} --candidates {input.candidates} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_dump_mu:
    """The model's per-parent mutation spectrum (contextual MuHead, exp(u - mean u) over MUT_ORDER) for every unique
    parent ORF of the scoring corpus -> mu.json, the mu the landscape was trained against. GPU host (manifold env);
    stays gitignored."""
    input:
        weights=RUBISCO_WEIGHTS,
        corpus=RUBISCO_SCORING_CORPUS,
        script="scripts/dump_mu.py",
    output:
        RUBISCO_MU,
    log:
        "logs/rubisco/dump_mu.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/bundle
        python scripts/dump_mu.py --corpus {input.corpus} --ckpt {input.weights} --out {output} 2>&1 | tee {log}
        """


rule rubisco_selection_shift:
    """Adaptation vs relaxed constraint after C4 / CAM origins, and in the heterotroph control: shape (k, eps per
    site class), rate (A) and gamma-free convergent-state gain/loss rates against matched placebos, plus the power
    simulation -> selection.json. CPU-only (~1 h), but it reads the candidate dump and mu, so it belongs to the
    GPU-host chain like rubisco_extract_priming. Promote the output to the committed seam by hand."""
    input:
        script="rubisco/scripts/selection_shift.py",
        lib="rubisco/scripts/pathway_transition.py",
        auspice=RUBISCO_AUSPICE,
        corpus=RUBISCO_SCORING_CORPUS,
        gamma=RUBISCO_GAMMA_RECORDS_OUT,
        candidates=RUBISCO_CANDIDATES,
        mu=RUBISCO_MU,
    output:
        RUBISCO_SELECTION_OUT,
    log:
        "logs/rubisco/selection_shift.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/selection_shift.py run --auspice {input.auspice} --corpus {input.corpus} \
            --gamma {input.gamma} --candidates {input.candidates} --mu {input.mu} --out {output} 2>&1 | tee {log}
        """


rule rubisco_pathway_transition_data:
    """Fitness effects of rbcL substitutions around every origin of one pathway (x_-k / x_0 / x_+k), with matched
    placebo and sister baselines and the model-free convergence / timing tests ->
    viz/pathway-transition/data/rubisco-<tag>.json (+ upsert the root meta.json) and a per-origin table."""
    input:
        script="rubisco/scripts/pathway_transition.py",
        auspice=RUBISCO_AUSPICE,
        corpus=RUBISCO_SCORING_CORPUS,
        gamma=RUBISCO_GAMMA_RECORDS,
        priming=RUBISCO_PRIMING,
        selection=RUBISCO_SELECTION,
    output:
        fig="viz/pathway-transition/data/rubisco-{tag}.json",
        origins="rubisco/data/transitions/{tag}_origins.tsv",
    wildcard_constraints:
        tag="|".join(RUBISCO_TRANSITIONS),
    params:
        target=lambda wc: RUBISCO_TRANSITIONS[wc.tag],
        label=lambda wc: RUBISCO_TRANSITION_LABELS[wc.tag],
    log:
        "logs/rubisco/pathway_transition_{tag}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python rubisco/scripts/pathway_transition.py build --target {params.target} \
            --auspice {input.auspice} --corpus {input.corpus} --gamma {input.gamma} --priming {input.priming} \
            --selection {input.selection} --dataset rubisco-{wildcards.tag} --label "{params.label}" \
            --out-dir viz/pathway-transition/data --origins-tsv {output.origins} 2>&1 | tee {log}
        """


rule rubisco_pathway_transition:
    """Convenience target: all three pathway-transition datasets."""
    input:
        expand("viz/pathway-transition/data/rubisco-{tag}.json", tag=list(RUBISCO_TRANSITIONS)),
