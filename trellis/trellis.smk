# Trellis analysis: lattice-protein (trellis-v2) next-substitution modeling — the three lattice figures
# (#fig:thinning, #fig:lambda, #fig:interaction) through manifold's kind=small train-card path.
#
# Data prep (CPU; trellis package + AWS creds for the fetch): fetch the pinned trellis-v2 upstream objects -> build
# the 950-ligand mixed substitution corpus + the full / thinned MLM streams -> build the report-card eval set
# (folded Δg + exact ceiling for the 100 eval ligands and every ood_test ligand). GPU host: per sweep arm, manifold
# train-card (one epoch; a fine-tune arm starts from its MLM base arm's trunk) -> export the final checkpoint ->
# score it (report_card.py). Cards are promoted by hand
# (scripts/promote_cards.sh) into source-data/cards/<draw>/, the committed seam (no producing rule), from which the
# laptop builds the figure data (Snakefile: metrics_data). See trellis/README.md.
#
# Included .smk files share one Python namespace, so every module-level name here carries a TRELLIS_ prefix.
import os

import yaml

TRELLIS = config["trellis"]
_trellis_true = lambda v: str(v).lower() not in ("false", "0", "no")  # noqa: E731  (`--config k=false` is a string)
TRELLIS_RETRAIN = _trellis_true(config.get("retrain", True))
TRELLIS_RETRAIN_BASES = _trellis_true(TRELLIS.get("retrain_bases", True))  # false: adopt / fetch the MLM bases
TRELLIS_PREP_PY = TRELLIS.get("prep_python", "python")          # numpy + numba + zstandard + trellis-protein
TRELLIS_MANIFOLD_PY = TRELLIS.get("manifold_python", "python")  # the manifold env (torch), for report_card.py
TRELLIS_MANIFOLD = TRELLIS.get("manifold_bin", "manifold")
TRELLIS_CORES = int(TRELLIS.get("cores", 8))
TRELLIS_AWS_FLAG = "--no-sign-request" if TRELLIS.get("aws_no_sign_request") else ""
TRELLIS_GPU = f"bash {os.path.abspath('trellis/scripts/with_gpu.sh')}"  # a command on a free GPU slot (NGPU x GPU_SLOTS)

with open(TRELLIS["sweep"]) as _fh:
    _TRELLIS_SWEEP = yaml.safe_load(_fh)
TRELLIS_ARMS = {a["id"]: a for a in _TRELLIS_SWEEP["arms"]}
# Fine-tune arms carry `init` (the MLM base they start from). retrain=true trains every arm (bases first); with
# trellis.retrain_bases=false only the fine-tunes train and the bases take the fetch path (weights pinned on S3, or
# already copied onto the host); retrain=false fetches every arm's weights.
TRELLIS_TRAINED = sorted(r for r, a in TRELLIS_ARMS.items()
                         if TRELLIS_RETRAIN and (TRELLIS_RETRAIN_BASES or a.get("init")))
TRELLIS_FETCHED = sorted(set(TRELLIS_ARMS) - set(TRELLIS_TRAINED))
TRELLIS_DRAWS = list(_TRELLIS_SWEEP["draws"])
TRELLIS_REF_MU = _TRELLIS_SWEEP["reference_mu_arm"]
TRELLIS_LEVELS = list(_TRELLIS_SWEEP["levels"])                 # full + the thinned identities
TRELLIS_LIGANDS = f"trellis/{_TRELLIS_SWEEP['ligands']}"
TRELLIS_EVAL_LIGANDS = f"trellis/{_TRELLIS_SWEEP['eval_ligands']}"
TRELLIS_CONFIG = f"trellis/{_TRELLIS_SWEEP['base_config']}"

TRELLIS_UPSTREAM = "trellis/data/upstream"
TRELLIS_UPSTREAM_PIN = "trellis/source-data/upstream.sha256"
TRELLIS_DERIVED_PIN = "trellis/source-data/derived.sha256"
TRELLIS_CORPUS = "trellis/data/corpus/substitutions.jsonl.zst"
TRELLIS_MLM = {lv: f"trellis/data/mlm/{lv}.faa.zst" for lv in TRELLIS_LEVELS}
TRELLIS_EVAL = {d: f"trellis/data/eval/{d}.npz" for d in TRELLIS_DRAWS}

wildcard_constraints:
    run="|".join(sorted(TRELLIS_ARMS)),
    draw="|".join(TRELLIS_DRAWS),


rule all_trellis:
    """Laptop seam: the lattice figure data, from the committed cards (no GPU, no fetch)."""
    input:
        "viz/metrics/data/thinning.json",


# ---- data prep (CPU) --------------------------------------------------------------------------------------

rule trellis_fetch_upstream:
    """Mirror the trellis-v2 objects the analysis reads (every train-split ligand's indep shards + labeled tree;
    every ood_test ligand's indep test shard) and verify them against the committed sha list."""
    input:
        ligands=TRELLIS_LIGANDS,
        pin=TRELLIS_UPSTREAM_PIN,
    output:
        stamp=f"{TRELLIS_UPSTREAM}/.verified",
    log:
        "logs/trellis/fetch_upstream.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( {TRELLIS_PREP_PY} trellis/scripts/fetch_upstream.py --ligands {input.ligands} \
            --root {TRELLIS_UPSTREAM} --pin {input.pin} && touch {output.stamp} ) 2>&1 | tee {log}
        """


rule trellis_build_corpus:
    """The 950-ligand mixed substitution corpus (manifold compact schema) + the full / thinned MLM streams."""
    input:
        stamp=rules.trellis_fetch_upstream.output.stamp,
        ligands=TRELLIS_LIGANDS,
        script="trellis/scripts/build_corpus.py",
        lib="trellis/scripts/lattice.py",
    output:
        corpus=TRELLIS_CORPUS,
        mlm=list(TRELLIS_MLM.values()),
        summary="trellis/data/corpus/summary.json",
        tables=directory("trellis/data/tables"),
    log:
        "logs/trellis/build_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} {input.script} --upstream {TRELLIS_UPSTREAM} --ligands {input.ligands} \
            --out-dir trellis/data 2>&1 | tee {log}
        """


rule trellis_build_eval:
    """The report-card eval set, folded on CPU: the 100 eval ligands' four seen arms (train = instances trained
    on; held-out clade; held-out trajectory) and every ood_test ligand's held-out-ligand arm."""
    input:
        stamp=rules.trellis_fetch_upstream.output.stamp,
        tables=rules.trellis_build_corpus.output.tables,
        ligands=TRELLIS_EVAL_LIGANDS,
        script="trellis/scripts/build_eval_sets.py",
        lib="trellis/scripts/lattice.py",
    output:
        list(TRELLIS_EVAL.values()),
    params:
        draws=",".join(TRELLIS_DRAWS),
    log:
        "logs/trellis/build_eval_sets.txt",
    threads: TRELLIS_CORES
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} {input.script} --upstream {TRELLIS_UPSTREAM} --tables {input.tables} \
            --ligands {input.ligands} --draws {params.draws} --out-dir trellis/data/eval --cores {threads} 2>&1 | tee {log}
        """


rule trellis_verify_derived:
    """Content digests of the derived inputs (recorded on first build, then verified — e.g. after copying them to
    a GPU host)."""
    input:
        corpus=TRELLIS_CORPUS,
        mlm=list(TRELLIS_MLM.values()),
        evals=list(TRELLIS_EVAL.values()),
    output:
        touch("trellis/data/.derived-verified"),
    params:
        rel=lambda wc, input: " ".join(p.removeprefix("trellis/data/") for p in
                                       [input.corpus, *input.mlm, *input.evals]),
    log:
        "logs/trellis/verify_derived.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} trellis/scripts/pin_derived.py {TRELLIS_DERIVED_PIN} trellis/data {params.rel} 2>&1 | tee {log}
        """


# ---- GPU host: train -> final checkpoint -> card, per sweep arm ---------------------------------------------

def _trellis_overrides(wc):
    a = TRELLIS_ARMS[wc.run]
    init = f" model.init_from=data/weights/{a['init']}" if a.get("init") else ""
    return (f"train.run_name={wc.run} train.seed={a['seed']} loss.lambda_subst={a['lambda']} "
            f"model.mu_head={a['mu_head']} data.mlm_data=data/mlm/{a['level']}.faa.zst{init}")


def _trellis_init(wc):
    """A fine-tune's MLM base weights (ancient: a re-exported base never re-triggers its fine-tunes)."""
    init = TRELLIS_ARMS[wc.run].get("init")
    return [ancient(f"trellis/data/weights/{init}/model.safetensors")] if init else []


if TRELLIS_TRAINED:

    rule trellis_train:
        """manifold train-card for one sweep arm (kind=small, one epoch) on one GPU slot. `--resources gpu=N` caps
        concurrent arms; with_gpu.sh pins each to a single device (HF Trainer would otherwise DataParallel). A
        fine-tune arm starts its trunk from its base's weights (model.init_from)."""
        wildcard_constraints:
            run="|".join(TRELLIS_TRAINED),
        input:
            verified="trellis/data/.derived-verified",
            corpus=TRELLIS_CORPUS,
            mlm=lambda wc: TRELLIS_MLM[TRELLIS_ARMS[wc.run]["level"]],
            config=TRELLIS_CONFIG,
            init=_trellis_init,
        output:
            curve="trellis/data/runs/{run}/card_curve.jsonl",
            model="trellis/data/runs/{run}/model.safetensors",
        params:
            config=_TRELLIS_SWEEP["base_config"],
            overrides=_trellis_overrides,
        resources:
            gpu=1,
        log:
            "logs/trellis/train/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            ( cd trellis && WANDB_MODE=offline {TRELLIS_GPU} {TRELLIS_MANIFOLD} train-card --config {params.config} \
                {params.overrides} ) > {log} 2>&1
            """

    rule trellis_weights:
        """The model is the FINAL checkpoint (fixed compute): export it to data/weights/<run>/. Intermediate
        checkpoints' weights are kept (optimizer / scheduler state dropped) for along-run curves."""
        wildcard_constraints:
            run="|".join(TRELLIS_TRAINED),
        input:
            model="trellis/data/runs/{run}/model.safetensors",
        output:
            weights="trellis/data/weights/{run}/model.safetensors",
            config="trellis/data/weights/{run}/config.json",
        params:
            rundir="trellis/data/runs/{run}",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {output.weights})"
            cp {input.model} {output.weights}
            cp {params.rundir}/config.json {output.config}
            rm -f {params.rundir}/checkpoint-*/optimizer.pt {params.rundir}/checkpoint-*/scheduler.pt \
                  {params.rundir}/checkpoint-*/rng_state.pth
            """

if TRELLIS_FETCHED:

    rule trellis_fetch_weights:
        """Download one arm's pinned weights from S3 and verify the sha (retrain=false; with
        trellis.retrain_bases=false, the MLM bases). Weights already present (e.g. copied onto a GPU host) are kept."""
        wildcard_constraints:
            run="|".join(TRELLIS_FETCHED),
        output:
            weights="trellis/data/weights/{run}/model.safetensors",
            config="trellis/data/weights/{run}/config.json",
        params:
            prefix=lambda wc: f"{TRELLIS['weights_s3']}/{wc.run}",
            pin=TRELLIS["model_pin"],
        log:
            "logs/trellis/fetch_weights/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})" "$(dirname {output.weights})"
            (
              aws s3 cp {TRELLIS_AWS_FLAG} {params.prefix}/model.safetensors {output.weights}
              aws s3 cp {TRELLIS_AWS_FLAG} {params.prefix}/config.json {output.config}
              python scripts/verify_pin.py {params.pin} {wildcards.run} {output.weights}
            ) > {log} 2>&1
            """


def _trellis_mu_from(wc):
    """λ = 0 arms never train a μ head: score them with the reference arm's."""
    return [] if TRELLIS_ARMS[wc.run]["lambda"] != 0 else [f"trellis/data/weights/{TRELLIS_REF_MU}/model.safetensors"]


rule trellis_card:
    """The lattice report card for one arm on one eval draw (manifold env, on a GPU slot)."""
    input:
        weights="trellis/data/weights/{run}/model.safetensors",
        eval=lambda wc: TRELLIS_EVAL[wc.draw],
        mu_ref=_trellis_mu_from,
        script="trellis/scripts/report_card.py",
        lib="trellis/scripts/card.py",
    output:
        "trellis/data/cards/{draw}/{run}.json",
    params:
        mu=lambda wc, input: f"--mu-head-from {os.path.dirname(input.mu_ref[0])}" if input.mu_ref else "",
    resources:
        gpu=1,
    log:
        "logs/trellis/card/{draw}/{run}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p "$(dirname {log})"
        {TRELLIS_GPU} {TRELLIS_MANIFOLD_PY} {input.script} --ckpt "$(dirname {input.weights})" --eval {input.eval} \
            --name {wildcards.run} {params.mu} --out {output} > {log} 2>&1
        """


rule trellis_cards:
    """The sweep: every arm's card on every draw. GPU host, e.g. on 8 GPUs with 2 arms each:
    `NGPU=8 GPU_SLOTS=2 snakemake trellis_cards --resources gpu=16 -j 16`."""
    input:
        [f"trellis/data/cards/{d}/{r}.json" for d in TRELLIS_DRAWS for r in TRELLIS_ARMS],


rule trellis_publish_weights:
    """Upload every arm's weights (+ config.json) to S3 and regenerate model.pin.yaml. Laptop (creds), after the
    GPU outputs are synced back."""
    input:
        weights=[f"trellis/data/weights/{r}/model.safetensors" for r in TRELLIS_ARMS],
    output:
        "trellis/data/weights/.published",
    params:
        s3=TRELLIS["weights_s3"], pin=TRELLIS["model_pin"],
    log:
        "logs/trellis/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( python trellis/scripts/publish_weights.py --weights trellis/data/weights --s3 {params.s3} \
            --pin {params.pin} {TRELLIS_AWS_FLAG} && touch {output} ) 2>&1 | tee {log}
        """
