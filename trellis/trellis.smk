# Trellis analysis: lattice-protein (trellis-v2) next-substitution modeling through manifold's kind=small
# train-card path. The three lattice figures (#fig:thinning, #fig:lambda, #fig:interaction; exps A/B/C) and the
# scaling figure (#fig:scaling; exp L).
#
# Data prep (CPU; trellis package + AWS creds for the fetch): fetch the pinned trellis-v2 upstream objects -> build
# the 950-ligand mixed substitution corpus + the full / thinned MLM streams -> build the report-card eval sets
# (folded Δg + exact ceiling: `trained`, the 100 eval ligands + every ood_test ligand; `oodval`, every ood_val
# ligand; `core50`, derived from both) -> the scaling sweep's training-ligand subsets. GPU host: per sweep arm,
# manifold train-card (a fine-tune arm starts from its MLM base's trunk) -> export the final checkpoint -> card it
# (report_card.py); a scaling arm also keeps its best-validation checkpoint (best_checkpoint.py), and a scaling
# fine-tune is carded there. Cards are promoted by hand (scripts/promote_cards.sh) into source-data/cards/<draw>/ and
# source-data/cards-best/<draw>/, the committed seam (no producing rule), from which the laptop builds the figure
# data (Snakefile: metrics_data). See trellis/README.md.
#
# Included .smk files share one Python namespace, so every module-level name here carries a TRELLIS_ prefix.
import os

import yaml

TRELLIS = config["trellis"]
_trellis_true = lambda v: str(v).lower() not in ("false", "0", "no")  # noqa: E731  (`--config k=false` is a string)
TRELLIS_RETRAIN = _trellis_true(config.get("retrain", True))
_trellis_exps = TRELLIS.get("train_exps")                       # host overlay: train only these experiments' arms
TRELLIS_TRAIN_EXPS = (None if _trellis_exps is None else
                      set(_trellis_exps.split(",") if isinstance(_trellis_exps, str) else map(str, _trellis_exps)))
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
# trellis.train_exps (e.g. [B, C] or [L]) only those experiments' arms train and every other arm takes the fetch
# path (weights pinned on S3, or already copied onto the host: the fetch rule has no inputs, so they are kept);
# retrain=false fetches every arm's weights.
TRELLIS_TRAINED = sorted(r for r, a in TRELLIS_ARMS.items() if TRELLIS_RETRAIN and
                         (TRELLIS_TRAIN_EXPS is None or str(a["exp"]) in TRELLIS_TRAIN_EXPS))
TRELLIS_FETCHED = sorted(set(TRELLIS_ARMS) - set(TRELLIS_TRAINED))
# Eval draws: built ones (trellis_build_eval) and derived ones (a ligand subset of a built draw). An arm is carded
# on its own `draws` (default: the built draws); scaling arms carry `draws: []` (they are carded at their best
# checkpoint instead).
TRELLIS_DRAWS = list(_TRELLIS_SWEEP["draws"])
TRELLIS_DERIVED_DRAWS = dict(_TRELLIS_SWEEP.get("derived_draws") or {})
TRELLIS_ALL_DRAWS = TRELLIS_DRAWS + list(TRELLIS_DERIVED_DRAWS)
_trellis_arm_draws = lambda a: list(a.get("draws", TRELLIS_DRAWS))  # noqa: E731
# Scaling (exp L): per-size trunk geometry + learning rate, and nested training-ligand subsets (`n`) whose corpus /
# MLM stream are ligand filters of the full ones (rule trellis_scaling_data).
TRELLIS_SCALING = dict(_TRELLIS_SWEEP.get("scaling") or {})
TRELLIS_SIZES = dict(TRELLIS_SCALING.get("sizes") or {})
TRELLIS_SUBSETS = {int(n): f"trellis/{p}" for n, p in (TRELLIS_SCALING.get("ligand_sets") or {}).items()
                   if p != _TRELLIS_SWEEP["ligands"]}              # the full ligand list uses the full corpus
# Each scaling fine-tune is carded at its best-validation checkpoint on scaling.best_draws (cards-best/<draw>/); with
# `init_select: best` it starts from its base's best-validation checkpoint (data/weights-best/<base>).
TRELLIS_BEST_DRAWS = list(TRELLIS_SCALING.get("best_draws") or [])
TRELLIS_SCALING_FT = sorted(r for r, a in TRELLIS_ARMS.items() if a["exp"] == "L" and float(a["lambda"]) > 0)
TRELLIS_BEST_BASES = sorted({a["init"] for a in TRELLIS_ARMS.values() if a.get("init_select") == "best"})
TRELLIS_BEST_CARDS = TRELLIS_SCALING_FT if TRELLIS_BEST_DRAWS else []
TRELLIS_BEST_WEIGHTS = sorted(set(TRELLIS_BEST_CARDS) | set(TRELLIS_BEST_BASES))
TRELLIS_BEST_FETCHED = sorted(set(TRELLIS_BEST_WEIGHTS) - set(TRELLIS_TRAINED))
# A fine-tune's base checkpoint: the final one (data/weights/) or, with `init_select: best`, the best-validation one.
_trellis_init_dir = lambda a: "weights-best" if a.get("init_select") == "best" else "weights"  # noqa: E731
# Published to S3 (rule trellis_publish_weights): the lattice arms' final checkpoints, and the scaling figure's models,
# each scaling fine-tune's best-validation checkpoint plus the base checkpoint it started from. The other scaling
# checkpoints stay local.
_trellis_scaling_fts = [TRELLIS_ARMS[r] for r in TRELLIS_SCALING_FT]
TRELLIS_PUBLISH = sorted([r for r, a in TRELLIS_ARMS.items() if a["exp"] in ("A", "B", "C")] +
                         [a["init"] for a in _trellis_scaling_fts if _trellis_init_dir(a) == "weights"])
TRELLIS_PUBLISH_BEST = sorted(TRELLIS_SCALING_FT +
                              [a["init"] for a in _trellis_scaling_fts if _trellis_init_dir(a) == "weights-best"])
# The climb figure (sweep.yaml `climb`; no training): `climb.models` scored per candidate along lineages. The fold
# cache is a host-overlay key (trellis.climb_folds) so every checkout on a host shares one.
TRELLIS_CLIMB = dict(_TRELLIS_SWEEP.get("climb") or {})
TRELLIS_CLIMB_MODELS = list(TRELLIS_CLIMB.get("models") or [])
TRELLIS_CLIMB_EVAL = "trellis/data/eval/climb.npz"
TRELLIS_CLIMB_PIN = "trellis/source-data/derived-climb.sha256"
TRELLIS_CLIMB_FOLDS = TRELLIS.get("climb_folds", "trellis/data/eval/folds-climb")
# The entrenchment figure (sweep.yaml `entrenchment`; no training): the climb set's walks, folded further where the
# analysis reads proteins beyond each frame's one-nucleotide neighbours, and `climb.models` rescored per frame.
TRELLIS_ENTRENCH = dict(_TRELLIS_SWEEP.get("entrenchment") or {})
TRELLIS_ENTRENCH_DIR = "trellis/data/entrenchment"
TRELLIS_ENTRENCH_SEAM = "trellis/source-data/entrenchment.json"
TRELLIS_ENTRENCH_FIG = "viz/entrenchment/data/trellis.json"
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
TRELLIS_EVAL = {d: f"trellis/data/eval/{d}.npz" for d in TRELLIS_ALL_DRAWS}

wildcard_constraints:
    run="|".join(sorted(TRELLIS_ARMS)),
    draw="|".join(TRELLIS_ALL_DRAWS),


rule all_trellis:
    """Laptop seam: the lattice figure data, from the committed cards (no GPU, no fetch), and the entrenchment
    figure data from its committed seam."""
    input:
        "viz/metrics/data/thinning.json",
        *([TRELLIS_ENTRENCH_FIG] if TRELLIS_ENTRENCH else []),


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
        [TRELLIS_EVAL[d] for d in TRELLIS_DRAWS],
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
        evals=[TRELLIS_EVAL[d] for d in TRELLIS_DRAWS],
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


# ---- the extra held-out ligands: every ood_val ligand, for core50's held-out-ligand arm (CPU) -------------
# A chain of its own (own upstream pin, own content pin), so trained.npz and .derived-verified, inputs of every
# training run, never change.
TRELLIS_OODVAL_PIN = "trellis/source-data/upstream-oodval.sha256"
TRELLIS_OODVAL_DERIVED_PIN = "trellis/source-data/derived-oodval.sha256"


rule trellis_fetch_oodval:
    """Mirror every ood_val ligand's indep test shard (+ parameters.json) and verify them against their own pin
    (laptop, AWS creds; on a GPU host the copied-in shards are only verified)."""
    input:
        pin=TRELLIS_OODVAL_PIN,
    output:
        stamp=f"{TRELLIS_UPSTREAM}/.oodval-verified",
    log:
        "logs/trellis/fetch_oodval.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( {TRELLIS_PREP_PY} trellis/scripts/fetch_upstream.py --split ood_val --root {TRELLIS_UPSTREAM} \
            --pin {input.pin} && touch {output.stamp} ) 2>&1 | tee {log}
        """


rule trellis_build_oodval:
    """The oodval draw: a held-out-ligand arm for every ood_val ligand (build_eval_sets.py --draws oodval, folded on
    CPU), verified against its committed content digest."""
    input:
        stamp=rules.trellis_fetch_oodval.output.stamp,
        pin=TRELLIS_OODVAL_DERIVED_PIN,
        script="trellis/scripts/build_eval_sets.py",
        lib="trellis/scripts/lattice.py",
    output:
        "trellis/data/eval/oodval.npz",
    log:
        "logs/trellis/build_oodval.txt",
    threads: TRELLIS_CORES
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( {TRELLIS_PREP_PY} {input.script} --upstream {TRELLIS_UPSTREAM} --draws oodval --out-dir trellis/data/eval \
            --cores {threads} && {TRELLIS_PREP_PY} trellis/scripts/pin_derived.py {input.pin} trellis/data \
            eval/oodval.npz ) 2>&1 | tee {log}
        """


# ---- scaling: training-ligand subsets and the eval core (CPU) ---------------------------------------------

if TRELLIS_SUBSETS:

    rule trellis_scaling_data:
        """A training-ligand subset's corpus + MLM stream for the scaling arms: ligand filters of the full ones (the
        streams are thinned per ligand, so a filter equals thinning the subset)."""
        wildcard_constraints:
            n="|".join(map(str, TRELLIS_SUBSETS)),
        input:
            verified="trellis/data/.derived-verified",
            corpus=TRELLIS_CORPUS,
            mlm=TRELLIS_MLM[TRELLIS_SCALING["level"]],
            ligands=lambda wc: TRELLIS_SUBSETS[int(wc.n)],
            script="trellis/scripts/subset_ligands.py",
        output:
            corpus="trellis/data/scaling/n{n}/substitutions.jsonl.zst",
            mlm=f"trellis/data/scaling/n{{n}}/{TRELLIS_SCALING['level']}.faa.zst",
            summary="trellis/data/scaling/n{n}/summary.json",
        log:
            "logs/trellis/scaling_data/n{n}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            {TRELLIS_PREP_PY} {input.script} --ligands {input.ligands} --corpus {input.corpus} --mlm {input.mlm} \
                --out-dir "$(dirname {output.corpus})" > {log} 2>&1
            """

if TRELLIS_DERIVED_DRAWS:

    rule trellis_derived_eval:
        """A derived eval draw (sweep.yaml derived_draws): a built draw's segments for a ligand subset, plus every
        held-out-ligand segment, plus the draws in `add` (held-out ligands only). core50 scores held-out clade /
        trajectory on the 50 landscapes every scaling subset trains on, and held-out ligand on all 50 non-training
        ligands (ood_test + oodval)."""
        wildcard_constraints:
            draw="|".join(TRELLIS_DERIVED_DRAWS),
        input:
            verified="trellis/data/.derived-verified",
            eval=lambda wc: TRELLIS_EVAL[TRELLIS_DERIVED_DRAWS[wc.draw]["from"]],
            ligands=lambda wc: f"trellis/{TRELLIS_DERIVED_DRAWS[wc.draw]['ligands']}",
            add=lambda wc: [f"trellis/data/eval/{d}.npz" for d in TRELLIS_DERIVED_DRAWS[wc.draw].get("add", [])],
            script="trellis/scripts/subset_eval.py",
        output:
            "trellis/data/eval/{draw}.npz",
        log:
            "logs/trellis/derived_eval/{draw}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            {TRELLIS_PREP_PY} {input.script} --eval {input.eval} --ligands {input.ligands} --draw {wildcards.draw} \
                --add {input.add} --out {output} > {log} 2>&1
            """


# ---- GPU host: train -> final checkpoint -> card, per sweep arm ---------------------------------------------

def _trellis_data(a):
    """An arm's (corpus, MLM stream), relative to trellis/: the full ones, or its training-ligand subset's."""
    n = a.get("n")
    if n is not None and int(n) in TRELLIS_SUBSETS:
        return f"data/scaling/n{n}/substitutions.jsonl.zst", f"data/scaling/n{n}/{a['level']}.faa.zst"
    return TRELLIS_CORPUS.removeprefix("trellis/"), f"data/mlm/{a['level']}.faa.zst"


def _trellis_overrides(wc):
    a = TRELLIS_ARMS[wc.run]
    corpus, mlm = _trellis_data(a)
    init = f" model.init_from=data/{_trellis_init_dir(a)}/{a['init']}" if a.get("init") else ""
    o = (f"train.run_name={wc.run} train.seed={a['seed']} loss.lambda_subst={a['lambda']} "
         f"model.mu_head={a['mu_head']} data.mlm_data={mlm}{init}")
    if corpus != TRELLIS_CORPUS.removeprefix("trellis/"):
        o += f" data.corpus={corpus}"
    if a.get("size"):                                           # scaling: trunk geometry + its learning rate
        z = TRELLIS_SIZES[a["size"]]
        o += (f" model.d_model={z['d_model']} model.n_layers={z['n_layers']} model.n_heads={z['n_heads']}"
              f" optim.lr={z['lr']} optim.backbone_lr={z['lr']}")
        o += f" {TRELLIS_SCALING.get('overrides', '')}".rstrip()
    if a.get("steps"):                                          # a longer budget; keep every 1,000-step checkpoint
        o += f" train.steps={a['steps']} train.save_limit={int(a['steps']) // 1000 + 2}"
    return o


def _trellis_init(wc):
    """A fine-tune's MLM base weights: the final checkpoint, or with `init_select: best` its best-validation one
    (ancient: a re-exported base never re-triggers its fine-tunes)."""
    a = TRELLIS_ARMS[wc.run]
    return [ancient(f"trellis/data/{_trellis_init_dir(a)}/{a['init']}/model.safetensors")] if a.get("init") else []


if TRELLIS_TRAINED:

    rule trellis_train:
        """manifold train-card for one sweep arm (kind=small; one epoch, or the arm's `steps`) on one GPU slot.
        `--resources gpu=N` caps concurrent arms; with_gpu.sh pins each to a single device (HF Trainer would otherwise
        DataParallel). A fine-tune arm starts its trunk from its base's weights (model.init_from)."""
        wildcard_constraints:
            run="|".join(TRELLIS_TRAINED),
        input:
            verified="trellis/data/.derived-verified",
            corpus=lambda wc: f"trellis/{_trellis_data(TRELLIS_ARMS[wc.run])[0]}",
            mlm=lambda wc: f"trellis/{_trellis_data(TRELLIS_ARMS[wc.run])[1]}",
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
        """Export the final checkpoint to data/weights/<run>/ (the model for the lattice arms). Intermediate
        checkpoints' weights are kept (optimizer / scheduler state dropped) for trellis_best_weights."""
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

if set(TRELLIS_BEST_WEIGHTS) & set(TRELLIS_TRAINED):

    rule trellis_best_weights:
        """A scaling run's best-validation checkpoint (scripts/best_checkpoint.py; the highest card_curve
        `test_nonsyn_ig` among its saved checkpoints) -> data/weights-best/<run>/, with select.json (the step and its
        validation value): the figure's fine-tunes, and the bases that `init_select: best` fine-tunes start from.
        Needs the run's checkpoints, so it runs where the arm trained."""
        wildcard_constraints:
            run="|".join(sorted(set(TRELLIS_BEST_WEIGHTS) & set(TRELLIS_TRAINED))),
        input:
            curve="trellis/data/runs/{run}/card_curve.jsonl",
            model="trellis/data/runs/{run}/model.safetensors",
            script="trellis/scripts/best_checkpoint.py",
        output:
            weights="trellis/data/weights-best/{run}/model.safetensors",
            config="trellis/data/weights-best/{run}/config.json",
            select="trellis/data/weights-best/{run}/select.json",
        params:
            rundir="trellis/data/runs/{run}",
        shell:
            "python3 {input.script} --run {params.rundir} --out $(dirname {output.weights})"

if TRELLIS_FETCHED:

    rule trellis_fetch_weights:
        """Download one arm's pinned weights from S3 and verify the sha (retrain=false, or an arm outside
        trellis.train_exps). Weights already present (e.g. copied onto a GPU host) are kept."""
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

if TRELLIS_BEST_FETCHED:

    rule trellis_fetch_best_weights:
        """Download one run's pinned best-validation checkpoint (+ config.json, select.json) from S3 and verify the
        sha (retrain=false, or a run outside trellis.train_exps). Weights already present are kept."""
        wildcard_constraints:
            run="|".join(TRELLIS_BEST_FETCHED),
        output:
            weights="trellis/data/weights-best/{run}/model.safetensors",
            config="trellis/data/weights-best/{run}/config.json",
            select="trellis/data/weights-best/{run}/select.json",
        params:
            prefix=lambda wc: f"{TRELLIS['weights_s3']}/best/{wc.run}",
            pin=TRELLIS["model_pin"],
        log:
            "logs/trellis/fetch_best_weights/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})" "$(dirname {output.weights})"
            (
              for f in model.safetensors config.json select.json; do
                aws s3 cp {TRELLIS_AWS_FLAG} {params.prefix}/$f "$(dirname {output.weights})/$f"
              done
              python scripts/verify_pin.py {params.pin} best/{wildcards.run} {output.weights}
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


rule trellis_best_card:
    """A scaling fine-tune's best-validation checkpoint carded on one draw: cards-best/<draw>/ (GPU slot)."""
    wildcard_constraints:
        run="|".join(TRELLIS_BEST_CARDS) or "^$",
    input:
        weights="trellis/data/weights-best/{run}/model.safetensors",
        eval=lambda wc: TRELLIS_EVAL[wc.draw],
        script="trellis/scripts/report_card.py",
        lib="trellis/scripts/card.py",
    output:
        "trellis/data/cards-best/{draw}/{run}.json",
    resources:
        gpu=1,
    log:
        "logs/trellis/card-best/{draw}/{run}.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p "$(dirname {log})"
        {TRELLIS_GPU} {TRELLIS_MANIFOLD_PY} {input.script} --ckpt "$(dirname {input.weights})" --eval {input.eval} \
            --name {wildcards.run} --out {output} > {log} 2>&1
        """


rule trellis_cards:
    """The lattice sweep: every arm's card on each of its draws (A/B/C; scaling arms carry none). GPU host, e.g. on
    8 GPUs with 2 arms each: `NGPU=8 GPU_SLOTS=2 snakemake trellis_cards --resources gpu=16 -j 16`."""
    input:
        [f"trellis/data/cards/{d}/{r}.json" for r, a in TRELLIS_ARMS.items() for d in _trellis_arm_draws(a)],


rule trellis_scaling:
    """The scaling sweep (exp L; GPU host with trellis.train_exps: [L]): every scaling arm trained and its final
    weights exported (which also strips the checkpoints' optimizer state), and every scaling fine-tune carded at its
    best-validation checkpoint on scaling.best_draws. With retrain=false only the best cards, from the pinned
    best-validation weights."""
    input:
        [f"trellis/data/cards-best/{d}/{r}.json" for r in TRELLIS_SCALING_FT for d in TRELLIS_BEST_DRAWS],
        [f"trellis/data/{f}" for r, a in TRELLIS_ARMS.items() if a["exp"] == "L" and r in TRELLIS_TRAINED
         for f in (f"weights/{r}/model.safetensors", f"runs/{r}/card_curve.jsonl")],


# ---- the climb figure: the model along lineages, step by step (CPU) ---------------------------------------

if TRELLIS_CLIMB:

    rule trellis_build_climb:
        """The climb eval set (scripts/build_climb_set.py; prep env, CPU, ~4 h on 60 cores from scratch, minutes
        with the folds cached): each held-out ligand matched by a training ligand of the same family and Ne,
        `climb.per_step` rows per ligand and step on every arm (held-out clade branches, held-out walks,
        held-out-ligand walks), every candidate folded. Content-pinned in source-data/derived-climb.sha256 (a param:
        recorded on the first build, then verified)."""
        input:
            stamp=rules.trellis_fetch_upstream.output.stamp,
            oodval=rules.trellis_fetch_oodval.output.stamp,
            script="trellis/scripts/build_climb_set.py",
            lib="trellis/scripts/lattice.py",
        output:
            TRELLIS_CLIMB_EVAL,
        params:
            per_step=TRELLIS_CLIMB.get("per_step", 8),
            seed=TRELLIS_CLIMB.get("seed", 0),
            splits=",".join(TRELLIS_CLIMB.get("heldout_splits", ["ood_test", "ood_val"])),
            folds=TRELLIS_CLIMB_FOLDS,
            pin=TRELLIS_CLIMB_PIN,
        threads: TRELLIS_CORES
        log:
            "logs/trellis/build_climb.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/trellis
            ( nice -n 10 {TRELLIS_PREP_PY} {input.script} --upstream {TRELLIS_UPSTREAM} --out {output} \
                --folds {params.folds} --heldout-splits {params.splits} --per-step {params.per_step} \
                --seed {params.seed} --cores {threads} && \
              {TRELLIS_PREP_PY} trellis/scripts/pin_derived.py {params.pin} trellis/data eval/climb.npz ) 2>&1 | tee {log}
            """

    rule trellis_climb_score:
        """One model scored on the climb set per keyframe and candidate (scripts/climb_score.py; manifold env, on
        CPU: one forward per keyframe), with its own κ from its committed trained-draw card."""
        wildcard_constraints:
            run="|".join(TRELLIS_CLIMB_MODELS),
        input:
            weights="trellis/data/weights/{run}/model.safetensors",
            card="trellis/source-data/cards/trained/{run}.json",
            eval=TRELLIS_CLIMB_EVAL,
            script="trellis/scripts/climb_score.py",
            lib="trellis/scripts/card.py",
        output:
            "trellis/data/climb/scores/{run}.npz",
        threads: max(1, TRELLIS_CORES // 3)
        log:
            "logs/trellis/climb_score/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS={threads} {TRELLIS_MANIFOLD_PY} {input.script} \
                --ckpt "$(dirname {input.weights})" --card {input.card} --eval {input.eval} --out {output} \
                --device cpu --threads {threads} > {log} 2>&1
            """

    rule trellis_climb_summary:
        """Per arm and step: truth vs model (mean and median over lineages, γ and information gain over each
        lineage's next substitution; the model's mean ± sd over seeds) and the step's counts
        (scripts/climb_summary.py). Promoted by hand to source-data/climb-summary.json, the seam."""
        input:
            eval=TRELLIS_CLIMB_EVAL,
            scores=[f"trellis/data/climb/scores/{r}.npz" for r in TRELLIS_CLIMB_MODELS],
            script="trellis/scripts/climb_summary.py",
        output:
            "trellis/data/climb/summary.json",
        log:
            "logs/trellis/climb_summary.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/trellis
            {TRELLIS_PREP_PY} {input.script} --eval {input.eval} --scores {input.scores} --out {output} 2>&1 | tee {log}
            """

    rule trellis_climb:
        """The climb figure's host target (CPU only). Run with `--config retrain=false`, so the scored models'
        weights take the fetch path (pinned on S3, or already on the host)."""
        input:
            "trellis/data/climb/summary.json",


# ---- the entrenchment figure: substitutions followed along the climb set's walks (laptop CPU) -------------------

if TRELLIS_ENTRENCH and TRELLIS_CLIMB:

    rule trellis_entrenchment_folds:
        """Fold what the entrenchment analysis reads beyond the climb set (scripts/entrenchment.py folds; prep env):
        every distinct walk protein, every mutant it reads that is not a one-nucleotide neighbour of its frame, and
        a seeded sample of neighbours as a check on the climb set's dg. ~175k proteins, ~15 min on 8 laptop cores;
        a per-ligand cache makes it resumable."""
        input:
            eval=TRELLIS_CLIMB_EVAL,
            manifest=f"{TRELLIS_UPSTREAM}/parameters.json",
            script="trellis/scripts/entrenchment.py",
            lib="trellis/scripts/lattice.py",
        output:
            f"{TRELLIS_ENTRENCH_DIR}/folds.npz",
        params:
            plateau_from=TRELLIS_ENTRENCH.get("plateau_from", 31),
            seed=TRELLIS_ENTRENCH.get("seed", 0),
        threads: TRELLIS_CORES
        log:
            "logs/trellis/entrenchment_folds.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/trellis
            nice -n 10 {TRELLIS_PREP_PY} {input.script} folds --eval {input.eval} --upstream {TRELLIS_UPSTREAM} \
                --out {output} --cache {TRELLIS_ENTRENCH_DIR}/fold-cache --cores {threads} \
                --plateau-from {params.plateau_from} --seed {params.seed} 2>&1 | tee {log}
            """

    rule trellis_entrenchment_score:
        """One climb model's full log-softmax (18 x 20) and mu-head u at every walk frame (scripts/entrenchment.py
        score; manifold env, CPU, ~1 min), with its kappa from its committed trained-draw card."""
        wildcard_constraints:
            run="|".join(TRELLIS_CLIMB_MODELS),
        input:
            weights="trellis/data/weights/{run}/model.safetensors",
            card="trellis/source-data/cards/trained/{run}.json",
            eval=TRELLIS_CLIMB_EVAL,
            script="trellis/scripts/entrenchment.py",
            lib="trellis/scripts/card.py",
        output:
            f"{TRELLIS_ENTRENCH_DIR}/scores/{{run}}.npz",
        threads: max(1, TRELLIS_CORES // 3)
        log:
            "logs/trellis/entrenchment_score/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS={threads} {TRELLIS_MANIFOLD_PY} {input.script} score \
                --eval {input.eval} --ckpt "$(dirname {input.weights})" --card {input.card} --out {output} \
                --device cpu --threads {threads} > {log} 2>&1
            """

    rule trellis_entrenchment:
        """The entrenchment summary (scripts/entrenchment.py run; numpy): oracle vs model rates around every
        nonsynonymous walk step (median over substitutions), the reversion share of the next change (current vs
        frozen at arrival), forward vs reverse gamma, by phase (climb / plateau) and arm, with ligand-cluster
        intervals. Anchored to the climb scores (same gamma and information gain) and the oracle chain. Promoted by
        hand to source-data/entrenchment.json, the seam."""
        input:
            eval=TRELLIS_CLIMB_EVAL,
            folds=f"{TRELLIS_ENTRENCH_DIR}/folds.npz",
            scores=[f"{TRELLIS_ENTRENCH_DIR}/scores/{r}.npz" for r in TRELLIS_CLIMB_MODELS],
            climb_scores=[f"trellis/data/climb/scores/{r}.npz" for r in TRELLIS_CLIMB_MODELS],
            script="trellis/scripts/entrenchment.py",
            lib=["trellis/scripts/climb_summary.py", "scripts/entrenchment_stats.py"],
        output:
            f"{TRELLIS_ENTRENCH_DIR}/summary.json",
        params:
            plateau_from=TRELLIS_ENTRENCH.get("plateau_from", 31),
            boot=TRELLIS_ENTRENCH.get("boot", 1000),
            seed=TRELLIS_ENTRENCH.get("seed", 0),
        log:
            "logs/trellis/entrenchment.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/trellis
            {TRELLIS_PREP_PY} {input.script} run --eval {input.eval} --folds {input.folds} --scores {input.scores} \
                --climb-scores {input.climb_scores} --out {output} --plateau-from {params.plateau_from} \
                --boot {params.boot} --seed {params.seed} 2>&1 | tee {log}
            """


if TRELLIS_ENTRENCH:

    rule trellis_entrenchment_fig:
        """The trellis entrenchment figure data (viz/entrenchment/data/trellis.json + upsert of the component's
        meta.json) from the committed seam alone."""
        input:
            script="scripts/build_entrenchment_figure.py",
            palette="scripts/palette.py",
            seam=TRELLIS_ENTRENCH_SEAM,
        output:
            TRELLIS_ENTRENCH_FIG,
        log:
            "logs/trellis/entrenchment_fig.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p logs/trellis
            python {input.script} --entrenchment {input.seam} --dataset trellis --out-dir viz/entrenchment/data \
                2>&1 | tee {log}
            """


rule trellis_publish_weights:
    """Upload the published weights to S3 and regenerate model.pin.yaml: TRELLIS_PUBLISH from data/weights/ to
    <s3>/<run>/, TRELLIS_PUBLISH_BEST from data/weights-best/ to <s3>/best/<run>/. Laptop (creds), after the GPU
    outputs are synced back: `snakemake trellis_publish_weights --config retrain=false` (weights already present are
    kept, so nothing is fetched or retrained). Weights S3 already holds are not re-uploaded."""
    input:
        weights=[f"trellis/data/weights/{r}/model.safetensors" for r in TRELLIS_PUBLISH],
        best=[f"trellis/data/weights-best/{r}/model.safetensors" for r in TRELLIS_PUBLISH_BEST],
        script="trellis/scripts/publish_weights.py",
    output:
        "trellis/data/weights/.published",
    params:
        s3=TRELLIS["weights_s3"], pin=TRELLIS["model_pin"],
        runs=" ".join(TRELLIS_PUBLISH), best=" ".join(TRELLIS_PUBLISH_BEST),
    log:
        "logs/trellis/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( python {input.script} --weights trellis/data/weights --s3 {params.s3} --pin {params.pin} \
            --runs {params.runs} {TRELLIS_AWS_FLAG} &&
          python {input.script} --weights trellis/data/weights-best --s3 {params.s3}/best --prefix best \
            --pin {params.pin} --runs {params.best} {TRELLIS_AWS_FLAG} && touch {output} ) 2>&1 | tee {log}
        """
