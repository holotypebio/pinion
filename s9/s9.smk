# S9 analysis: bacterial ribosomal protein S9 (bac120 / PF00380.20) fixation forecast,
# pooled cross-phylum (actino + bacillota + bacter + cyano) under a single shared kappa.
#
# Laptop-runnable rules fetch the pinned per-phylum corpora + rehearsal into the gitignored `s9/data/`
# and pool them into one single-group corpus; three GPU-host rules (train-card -> select-ckpt ->
# eval-card) run manifold on a CUDA GPU host and
# (re)produce the committed eval bundle in `s9/source-data/bundle/`. The GPU rules are deliberately
# NOT reachable from the default `rule all`: on a laptop the committed bundle is present, so
# `snakemake s9` is a no-op; the bundle is the reproducibility seam. See s9/README.md.
import yaml

S9 = config["s9"]
S9_RUN = S9["run_name"]                                   # e.g. s9_bb1e-4
S9_RUNDIR = f"s9/data/runs/{S9_RUN}"
S9_CORPUS = "s9/data/substitutions.jsonl.zst"
S9_REHEARSAL = "s9/data/atlas-500k.faa.zst"
S9_CONFIG = "s9/configs/s9.yaml"                          # the clean arm (s9_frozen available by swapping)

# The committed seam (consumed by downstream / validated by `rule s9`). It has NO producing rule,
# so Snakemake treats it as a static input and never tries to rebuild it on a laptop.
S9_SEAM = [
    "s9/source-data/bundle/strat.json",
    "s9/source-data/bundle/dfe.json",
    "s9/source-data/bundle/card_curve.jsonl",
]
# What eval-card produces on the GPU host (gitignored). Promote to the seam with a manual commit.
S9_EVAL_OUT = [p.replace("s9/source-data/bundle/", "s9/data/bundle/") for p in S9_SEAM]

# Render-ready figure data distilled from the committed seam (laptop-runnable, no GPU / no manifold).
S9_FIG = ["viz/fitness-effects/data/s9.json", "viz/fitness-effects/meta.json"]

PHYLA = ["actino", "bacillota", "bacter", "cyano"]   # pooled cross-phylum S9 (PF00380.20)

# S3 keys are the single source of truth in the pin; read them at parse time.
with open(S9["corpus_pin"]) as _fh:
    _PIN = yaml.safe_load(_fh)
S9_PHYLUM_S3 = {p: _PIN["assets"][f"corpus_{p}"]["s3"] for p in PHYLA}
S9_REHEARSAL_S3 = _PIN["assets"]["rehearsal"]["s3"]
AWS_FLAG = "--no-sign-request" if S9.get("aws_no_sign_request") else ""

# Model-weights persistence (keyed by run_name) + the retrain flag. retrain=true trains and uploads the
# weights; retrain=false downloads the pinned weights and skips training. The weights S3 key is read from
# the model pin (its single source of truth), mirroring the corpus pin.
S9_WEIGHTS = f"s9/data/weights/{S9_RUN}.safetensors"
S9_CARD_CURVE = f"{S9_RUNDIR}/card_curve.jsonl"
with open(S9["model_pin"]) as _mfh:
    _MODELPIN = yaml.safe_load(_mfh)
S9_MODEL_S3 = _MODELPIN["assets"][S9_RUN]["s3"]                 # .../<run_name>/model.safetensors
S9_MODEL_S3_PREFIX = S9_MODEL_S3.rsplit("/", 1)[0]             # .../<run_name>
RETRAIN = str(config.get("retrain", True)).lower() not in ("false", "0", "no")


rule all_s9:
    """Laptop seam: build the S9 figure data from the committed eval bundle (no GPU work)."""
    input:
        S9_SEAM,
        S9_FIG,


rule s9_fitness_effects_data:
    """Distill the committed bundle into viz/fitness-effects/data/s9.json (+ root meta.json)."""
    input:
        script="scripts/build_fitness_effects_data.py",
        dfe="s9/source-data/bundle/dfe.json",
        strat="s9/source-data/bundle/strat.json",
    output:
        S9_FIG,
    log:
        "logs/s9/fitness_effects_data.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        python scripts/build_fitness_effects_data.py --bundle s9/source-data/bundle \
            --dataset s9 --label "Ribosomal protein S9 substitution forecast" \
            --out-dir viz/fitness-effects/data 2>&1 | tee {log}
        """


# ---- Data prep (laptop-runnable: aws CLI + python, no manifold) ------------------------------

rule s9_fetch_phylum:
    """Fetch one pinned per-phylum S9 substitutions corpus from S3 and verify its sha256 against the pin."""
    output:
        "s9/data/{phylum}.jsonl.zst",
    wildcard_constraints:
        phylum="|".join(PHYLA),
    params:
        url=lambda w: S9_PHYLUM_S3[w.phylum],
        flag=AWS_FLAG,
        pin=S9["corpus_pin"],
    log:
        "logs/s9/fetch_{phylum}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        (
          aws s3 cp {params.flag} {params.url} {output}
          python s9/scripts/verify_pin.py {params.pin} corpus_{wildcards.phylum} {output}
        ) 2>&1 | tee {log}
        """


rule s9_pool_corpus:
    """Pool the per-phylum corpora into the single-group corpus train-card consumes.

    Relabels every record's `group` to one shared tag so the pool collapses to a single shared kappa
    (n_groups=1), matching the published cross-phylum result. manifold reads one corpus file, so the 5
    (decompressed) streams are concatenated and recompressed. Dereplication is already applied upstream.
    """
    input:
        expand("s9/data/{phylum}.jsonl.zst", phylum=PHYLA),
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
        ( for f in {input}; do zstd -dc "$f"; done \
            | python s9/scripts/relabel_group.py {params.group} \
            | zstd -c > {output} ) 2> {log}
        """


rule s9_fetch_rehearsal:
    """Fetch the pinned atlas-500k MLM rehearsal corpus from S3 and verify its sha256."""
    output:
        S9_REHEARSAL,
    params:
        url=S9_REHEARSAL_S3,
        flag=AWS_FLAG,
        pin=S9["corpus_pin"],
    log:
        "logs/s9/fetch_rehearsal.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/s9
        (
          aws s3 cp {params.flag} {params.url} {output}
          python s9/scripts/verify_pin.py {params.pin} rehearsal {output}
        ) 2>&1 | tee {log}
        """


# ---- GPU host (CUDA GPU): produce the model weights, then score. Not in `rule all`; run explicitly. ----
#
# The weights (model.safetensors, keyed by run_name) are the seam between training and eval. retrain=true
# trains + selects + uploads them; retrain=false downloads the pinned weights and skips training. The two
# modes define `s9_model_weights` (and, for the training path, train/select) differently, so exactly one
# producer exists for each of `card_curve.jsonl` and the weights file.

if RETRAIN:

    rule s9_train_card:
        """Co-train the S9 substitution predictor (manifold train-card). GPU host only."""
        input:
            corpus=S9_CORPUS,
            rehearsal=S9_REHEARSAL,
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
            ( cd s9 && WANDB_MODE=offline manifold train-card --config configs/s9.yaml ) 2>&1 | tee {log}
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
            python s9/scripts/select_ckpt.py {input} --run-dir {params.run_dir} --out {output} 2>&1 | tee {log}
            """

    rule s9_model_weights:
        """Export the selected checkpoint's weights (model.safetensors only), record the pin, upload to S3.

        Uploads the ~2.3 GB weights (no optimizer/scheduler state) + the tiny card_curve.jsonl to
        s3://pegasus-model-weights/next-step-prediction/<run_name>/, keyed by run_name. --record forces the
        pin's sha256 to the freshly trained weights (retraining intentionally changes them)."""
        input:
            best=f"{S9_RUNDIR}/best_ckpt.txt",
        output:
            S9_WEIGHTS,
        params:
            rundir=S9_RUNDIR, s3=S9_MODEL_S3, prefix=S9_MODEL_S3_PREFIX,
            pin=S9["model_pin"], run=S9_RUN, flag=AWS_FLAG,
        log:
            "logs/s9/model_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/weights
            (
              cp {params.rundir}/$(cat {params.rundir}/best_ckpt.txt)/model.safetensors {output}
              python s9/scripts/verify_pin.py --record {params.pin} {params.run} {output}
              aws s3 cp {params.flag} {output} {params.s3}
              aws s3 cp {params.flag} {params.rundir}/card_curve.jsonl {params.prefix}/card_curve.jsonl
            ) 2>&1 | tee {log}
            """

else:

    rule s9_model_weights:
        """Download the pinned model weights (+ card curve) from S3 and verify the sha (retrain=false).

        No training: reproduce the eval bundle from the exact weights that made the committed one."""
        output:
            weights=S9_WEIGHTS,
            card=S9_CARD_CURVE,
        params:
            s3=S9_MODEL_S3, prefix=S9_MODEL_S3_PREFIX, pin=S9["model_pin"], run=S9_RUN, flag=AWS_FLAG,
        log:
            "logs/s9/model_weights.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/s9 s9/data/weights "$(dirname {output.card})"
            (
              aws s3 cp {params.flag} {params.s3} {output.weights}
              python s9/scripts/verify_pin.py {params.pin} {params.run} {output.weights}
              aws s3 cp {params.flag} {params.prefix}/card_curve.jsonl {output.card}
            ) 2>&1 | tee {log}
            """


rule s9_eval_card:
    """Score the model weights into the eval bundle (manifold eval-card). GPU host only.

    Writes strat.json + dfe.json + card_curve.jsonl to the gitignored s9/data/bundle/. Promote it
    to the committed seam (s9/source-data/bundle/) with a manual `cp` + commit — this keeps the seam
    free of a producing rule so laptop builds never try to regenerate it.

    Consumes the weights file (produced by s9_model_weights in either mode); manifold copies the run-dir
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
        ( cd s9 && manifold eval-card --config configs/s9.yaml \
            --ckpt data/weights/{params.run}.safetensors \
            --out-dir data/bundle ) 2>&1 | tee {log}
        """
