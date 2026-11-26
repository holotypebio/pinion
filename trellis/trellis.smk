# Trellis analysis: lattice-protein (trellis-v2) next-substitution modeling through manifold's kind=small
# train-card path. The three lattice figures (#fig:thinning, #fig:lambda, #fig:interaction; exps A/B/C), the scaling
# figure (#fig:scaling; exp L) and the climb figure (#fig:climb).
#
# Data prep (CPU; trellis package; the fetch is from the public bucket): fetch the pinned trellis-v2 objects -> build
# the 950-ligand mixed substitution corpus (each ligand's tree plus its first 100 whole walks) + the full / thinned
# MLM streams -> build the report-card eval sets (folded Δg + exact ceiling: `trained`, the 100 eval ligands + every
# ood_test ligand; `oodval`, every ood_val ligand; `core50`, derived from both) -> the scaling sweep's
# training-ligand subsets. GPU host: per sweep arm, manifold train-card (a fine-tune arm starts from its MLM base's
# trunk) -> export the final checkpoint and the best-validation one (best_checkpoint.py) -> card the best-validation
# checkpoint on the arm's draws (report_card.py). Cards are promoted by hand (scripts/promote_cards.sh) into
# source-data/cards/<draw>/, the committed seam (no producing rule), from which the laptop builds the figure data
# (Snakefile: metrics_data). See trellis/README.md and notes/2026-11-25-trellis-instability.md.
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
# --no-sign-request for the public bucket: the top-level `aws_no_sign_request` (settable with --config), or the
# same key in the trellis block.
TRELLIS_AWS_FLAG = ("--no-sign-request" if any(str(v).lower() in ("true", "1", "yes") for v in (
    config.get("aws_no_sign_request", False), TRELLIS.get("aws_no_sign_request", False))) else "")
TRELLIS_GPU = f"bash {os.path.abspath('trellis/scripts/with_gpu.sh')}"  # a command on a free GPU slot (NGPU x GPU_SLOTS)
TRELLIS_GPU_WHOLE = f"bash {os.path.abspath('trellis/scripts/with_gpu_whole.sh')}"  # ... holding every slot of one GPU

with open(TRELLIS["sweep"]) as _fh:
    _TRELLIS_SWEEP = yaml.safe_load(_fh)
TRELLIS_ARMS = {a["id"]: a for a in _TRELLIS_SWEEP["arms"]}
# Fine-tune arms carry `init` (the MLM base they start from). retrain=true trains every arm (bases first); with
# trellis.train_exps (e.g. [B, C] or [L]) only those experiments' arms train, and every other arm's weights must
# already be on the host (copied in), or be published: the runs in sweep.yaml `publish` (model.pin.yaml) are fetched
# from S3 when not trained here (trellis_fetch_best_weights).
TRELLIS_TRAINED = sorted(r for r, a in TRELLIS_ARMS.items() if TRELLIS_RETRAIN and
                         (TRELLIS_TRAIN_EXPS is None or str(a["exp"]) in TRELLIS_TRAIN_EXPS))
TRELLIS_PUBLISHED = list(_TRELLIS_SWEEP.get("publish") or {})
TRELLIS_FETCHED = sorted(set(TRELLIS_PUBLISHED) - set(TRELLIS_TRAINED))
# Arms whose trunk needs a whole GPU (`whole_gpu_sizes`: m26 peaks at ~26-28 GiB on a 40 GB A100) train through
# trellis_train_whole (scripts/with_gpu_whole.sh; GPU_SLOTS against --resources gpu); the rest one slot each.
TRELLIS_WHOLE = sorted(r for r in TRELLIS_TRAINED
                       if TRELLIS_ARMS[r].get("size") in (_TRELLIS_SWEEP.get("whole_gpu_sizes") or []))
TRELLIS_SLOT = sorted(set(TRELLIS_TRAINED) - set(TRELLIS_WHOLE))
# Eval draws: built ones (trellis_build_eval) and derived ones (a ligand subset of a built draw). Every arm is carded
# at its best-validation checkpoint on its own `draws` (A/B/C: trained; the scaling fine-tunes: core50; the scaling
# bases: none).
TRELLIS_DRAWS = list(_TRELLIS_SWEEP["draws"])
TRELLIS_DERIVED_DRAWS = dict(_TRELLIS_SWEEP.get("derived_draws") or {})
TRELLIS_ALL_DRAWS = TRELLIS_DRAWS + list(TRELLIS_DERIVED_DRAWS)
TRELLIS_CARDED = sorted(r for r, a in TRELLIS_ARMS.items() if a.get("draws"))
# Scaling (exp L): per-size trunk geometry, and nested training-ligand subsets (`n`) whose corpus / MLM stream are
# ligand filters of the full ones (rule trellis_scaling_data).
TRELLIS_SCALING = dict(_TRELLIS_SWEEP.get("scaling") or {})
TRELLIS_SIZES = dict(TRELLIS_SCALING.get("sizes") or {})
TRELLIS_SUBSETS = {int(n): f"trellis/{p}" for n, p in (TRELLIS_SCALING.get("ligand_sets") or {}).items()
                   if p != _TRELLIS_SWEEP["ligands"]}              # the full ligand list uses the full corpus
# A fine-tune's base checkpoint: the final one (data/weights/; the lattice fine-tunes) or, with `init_select: best`,
# the best-validation one (data/weights-best/; the scaling fine-tunes, whose small subsets overfit).
_trellis_init_dir = lambda a: "weights-best" if a.get("init_select") == "best" else "weights"  # noqa: E731
TRELLIS_BEST_BASES = sorted({a["init"] for a in TRELLIS_ARMS.values() if a.get("init_select") == "best"})
TRELLIS_BEST_WEIGHTS = sorted(set(TRELLIS_CARDED) | set(TRELLIS_BEST_BASES))
# The climb figure (sweep.yaml `climb`; no training): `climb.models` scored per candidate along lineages. The fold
# cache is a host-overlay key (trellis.climb_folds) so every checkout on a host shares one.
TRELLIS_CLIMB = dict(_TRELLIS_SWEEP.get("climb") or {})
TRELLIS_CLIMB_MODELS = list(TRELLIS_CLIMB.get("models") or [])
TRELLIS_CLIMB_EVAL = "trellis/data/eval/climb.npz"
TRELLIS_CLIMB_PIN = "trellis/source-data/derived-climb.sha256"
TRELLIS_CLIMB_FOLDS = TRELLIS.get("climb_folds", "trellis/data/eval/folds-climb")
TRELLIS_REF_MU = _TRELLIS_SWEEP["reference_mu_arm"]
TRELLIS_LEVELS = list(_TRELLIS_SWEEP["levels"])                 # full + the thinned identities
TRELLIS_LIGANDS = f"trellis/{_TRELLIS_SWEEP['ligands']}"
TRELLIS_EVAL_LIGANDS = f"trellis/{_TRELLIS_SWEEP['eval_ligands']}"
TRELLIS_CONFIG = f"trellis/{_TRELLIS_SWEEP['base_config']}"

TRELLIS_UPSTREAM = "trellis/data/upstream"
TRELLIS_UPSTREAM_S3 = TRELLIS["upstream_s3"]                     # the public trellis-v2 release
TRELLIS_UPSTREAM_PIN = "trellis/source-data/upstream.sha256"
TRELLIS_DERIVED_PIN = "trellis/source-data/derived.sha256"      # corpus + MLM streams (training)
TRELLIS_EVAL_PIN = "trellis/source-data/derived-eval.sha256"    # built eval draws (cards)
TRELLIS_CORPUS = "trellis/data/corpus/substitutions.jsonl.zst"
TRELLIS_MLM = {lv: f"trellis/data/mlm/{lv}.faa.zst" for lv in TRELLIS_LEVELS}
TRELLIS_EVAL = {d: f"trellis/data/eval/{d}.npz" for d in TRELLIS_ALL_DRAWS}

wildcard_constraints:
    run="|".join(sorted(TRELLIS_ARMS)),
    draw="|".join(TRELLIS_ALL_DRAWS),


rule all_trellis:
    """Laptop seam: the lattice figure data, from the committed cards (no GPU, no fetch)."""
    input:
        "manuscript/viz/metrics/data/thinning.json",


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
        ( {TRELLIS_PREP_PY} trellis/scripts/fetch_upstream.py --s3 {TRELLIS_UPSTREAM_S3} {TRELLIS_AWS_FLAG} \
            --ligands {input.ligands} --root {TRELLIS_UPSTREAM} --pin {input.pin} \
            && touch {output.stamp} ) 2>&1 | tee {log}
        """


rule trellis_build_corpus:
    """The 950-ligand mixed substitution corpus (manifold compact schema: each ligand's tree branches and its first
    `n_walks` walks, whole) + the full / thinned MLM streams + the per-ligand tables."""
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
    params:
        n_walks=_TRELLIS_SWEEP["n_walks"],
    log:
        "logs/trellis/build_corpus.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} {input.script} --upstream {TRELLIS_UPSTREAM} --ligands {input.ligands} \
            --out-dir trellis/data --n-walks {params.n_walks} --n-max all 2>&1 | tee {log}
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
    """Content digests of the corpus and MLM streams (recorded on first build, then verified — e.g. after copying
    them to a GPU host): what training reads, so training never waits on the eval set's folding."""
    input:
        corpus=TRELLIS_CORPUS,
        mlm=list(TRELLIS_MLM.values()),
    output:
        touch("trellis/data/.derived-verified"),
    params:
        rel=lambda wc, input: " ".join(p.removeprefix("trellis/data/") for p in [input.corpus, *input.mlm]),
    log:
        "logs/trellis/verify_derived.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} trellis/scripts/pin_derived.py {TRELLIS_DERIVED_PIN} trellis/data {params.rel} 2>&1 | tee {log}
        """


rule trellis_verify_eval:
    """Content digests of the built eval draws, in their own pin (pin_derived.py refuses paths an existing pin
    lacks): what the cards read."""
    input:
        evals=[TRELLIS_EVAL[d] for d in TRELLIS_DRAWS],
    output:
        touch("trellis/data/.eval-verified"),
    params:
        rel=lambda wc, input: " ".join(p.removeprefix("trellis/data/") for p in input.evals),
    log:
        "logs/trellis/verify_eval.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        {TRELLIS_PREP_PY} trellis/scripts/pin_derived.py {TRELLIS_EVAL_PIN} trellis/data {params.rel} 2>&1 | tee {log}
        """


# ---- the extra held-out ligands: every ood_val ligand, for core50's held-out-ligand arm (CPU) -------------
# A chain of its own (own upstream pin, own content pin), so the built draws and the training inputs never depend
# on it.
TRELLIS_OODVAL_PIN = "trellis/source-data/upstream-oodval.sha256"
TRELLIS_OODVAL_DERIVED_PIN = "trellis/source-data/derived-oodval.sha256"


rule trellis_fetch_oodval:
    """Mirror every ood_val ligand's indep test shard (+ parameters.json) and verify them against their own pin
    (laptop; on a GPU host the copied-in shards are only verified)."""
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
        ( {TRELLIS_PREP_PY} trellis/scripts/fetch_upstream.py --s3 {TRELLIS_UPSTREAM_S3} {TRELLIS_AWS_FLAG} \
            --split ood_val --root {TRELLIS_UPSTREAM} --pin {input.pin} \
            && touch {output.stamp} ) 2>&1 | tee {log}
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
            verified="trellis/data/.eval-verified",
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


# ---- training (GPU host) ------------------------------------------------------------------------------------

def _trellis_data(a):
    """An arm's (corpus, MLM stream), relative to trellis/: its training-ligand subset's, or the full ones."""
    n = a.get("n")
    if n is not None and int(n) in TRELLIS_SUBSETS:
        return f"data/scaling/n{n}/substitutions.jsonl.zst", f"data/scaling/n{n}/{a['level']}.faa.zst"
    return TRELLIS_CORPUS.removeprefix("trellis/"), TRELLIS_MLM[a["level"]].removeprefix("trellis/")


def _trellis_overrides(wc):
    """An arm's train-card overrides of configs/trellis.yaml: its run, seed, λ, μ head (QK-LayerNorm in a contextual
    head's attention too), MLM stream and base; its training-ligand subset; its trunk size and learning rate; and
    its step budget (every 1,000-step checkpoint kept for best-validation selection)."""
    a = TRELLIS_ARMS[wc.run]
    corpus, mlm = _trellis_data(a)
    init = f" model.init_from=data/{_trellis_init_dir(a)}/{a['init']}" if a.get("init") else ""
    o = (f"train.run_name={wc.run} train.seed={a['seed']} loss.lambda_subst={a['lambda']} "
         f"model.mu_head={a['mu_head']} data.mlm_data={mlm}{init}")
    if a["mu_head"] == "contextual":
        o += " model.mu_qk_norm=true"
    if corpus != TRELLIS_CORPUS.removeprefix("trellis/"):
        o += f" data.corpus={corpus}"
    z = TRELLIS_SIZES[a["size"]]
    o += (f" model.d_model={z['d_model']} model.n_layers={z['n_layers']} model.n_heads={z['n_heads']}"
          f" optim.lr={a['lr']} optim.backbone_lr={a['lr']}")
    o += f" train.steps={a['steps']} train.save_limit={int(a['steps']) // 1000 + 2}"
    return o


def _trellis_init(wc):
    """A fine-tune's MLM base weights: the final checkpoint, or with `init_select: best` its best-validation one
    (ancient: a re-exported base never re-triggers its fine-tunes)."""
    a = TRELLIS_ARMS[wc.run]
    return [ancient(f"trellis/data/{_trellis_init_dir(a)}/{a['init']}/model.safetensors")] if a.get("init") else []


if TRELLIS_SLOT:

    rule trellis_train:
        """manifold train-card for one sweep arm (kind=small) on one GPU slot. `--resources gpu=N` caps concurrent
        arms; with_gpu.sh pins each to a single device (HF Trainer would otherwise DataParallel). A fine-tune arm
        starts its trunk from its base's weights (model.init_from)."""
        wildcard_constraints:
            run="|".join(TRELLIS_SLOT),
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

if TRELLIS_WHOLE:

    rule trellis_train_whole:
        """trellis_train for an arm that needs a whole GPU: the same command, holding every slot of one device."""
        wildcard_constraints:
            run="|".join(TRELLIS_WHOLE),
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
            gpu=int(os.environ.get("GPU_SLOTS", "1")),
        log:
            "logs/trellis/train/{run}.txt",
        shell:
            """
            set -euo pipefail
            mkdir -p "$(dirname {log})"
            ( cd trellis && WANDB_MODE=offline {TRELLIS_GPU_WHOLE} {TRELLIS_MANIFOLD} train-card \
                --config {params.config} {params.overrides} ) > {log} 2>&1
            """

if TRELLIS_TRAINED:

    rule trellis_weights:
        """Export the final checkpoint to data/weights/<run>/ (the base a lattice fine-tune starts from).
        Intermediate checkpoints' weights are kept (optimizer / scheduler state dropped) for trellis_best_weights."""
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
        """A run's best-validation checkpoint (scripts/best_checkpoint.py; the highest card_curve `test_nonsyn_ig`
        among its saved checkpoints) -> data/weights-best/<run>/, with select.json (the step and its validation
        value): the model every card scores, and the base an `init_select: best` fine-tune starts from. Needs the
        run's checkpoints, so it runs where the arm trained."""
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

    rule trellis_fetch_best_weights:
        """Download a published run's best-validation checkpoint (model.safetensors, config.json, select.json) from S3
        and verify its sha against model.pin.yaml (retrain=false, or a run outside trellis.train_exps). Weights
        already present (e.g. copied onto a host) are kept."""
        wildcard_constraints:
            run="|".join(TRELLIS_FETCHED),
        output:
            weights="trellis/data/weights-best/{run}/model.safetensors",
            config="trellis/data/weights-best/{run}/config.json",
            select="trellis/data/weights-best/{run}/select.json",
        params:
            prefix=lambda wc: f"{TRELLIS['weights_s3']}/{wc.run}",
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
              python scripts/verify_pin.py {params.pin} {wildcards.run} {output.weights}
            ) > {log} 2>&1
            """


# ---- report cards (GPU host) --------------------------------------------------------------------------------

def _trellis_mu_from(wc):
    """λ = 0 arms never train a μ head: score them with the reference arm's (its best-validation checkpoint)."""
    if float(TRELLIS_ARMS[wc.run]["lambda"]) != 0:
        return []
    return [f"trellis/data/weights-best/{TRELLIS_REF_MU}/model.safetensors"]


rule trellis_card:
    """An arm's best-validation checkpoint carded on one of its draws (manifold env, on a GPU slot)."""
    wildcard_constraints:
        run="|".join(TRELLIS_CARDED),
    input:
        verified="trellis/data/.eval-verified",
        weights="trellis/data/weights-best/{run}/model.safetensors",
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
    """The sweep on a GPU host (retrain=true; trellis.train_exps narrows it): every arm trained and its final
    weights exported (which also strips the checkpoints' optimizer state), and every carded arm's best-validation
    checkpoint carded on its draws. Needs the data prep (or a copy adopted with scripts/adopt_prepared.sh). E.g. on 8
    GPUs with 2 arms each: `NGPU=8 GPU_SLOTS=2 snakemake trellis_cards --resources gpu=16 -j 17` (with_gpu.sh gives
    report cards a slot of their own)."""
    input:
        [f"trellis/data/{f}" for r in TRELLIS_TRAINED
         for f in (f"weights/{r}/model.safetensors", f"runs/{r}/card_curve.jsonl")],
        [f"trellis/data/cards/{d}/{r}.json" for r in TRELLIS_CARDED if r in TRELLIS_TRAINED
         for d in TRELLIS_ARMS[r]["draws"]],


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
        CPU: one forward per keyframe), at its best-validation checkpoint with the κ of its committed trained-draw
        card."""
        wildcard_constraints:
            run="|".join(TRELLIS_CLIMB_MODELS),
        input:
            weights="trellis/data/weights-best/{run}/model.safetensors",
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
        lineage's next substitution, and the model's per-keyframe Spearman with the truth; the model's mean ± sd over
        seeds) and the step's counts (scripts/climb_summary.py). Promoted by hand to source-data/climb-summary.json,
        the seam."""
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
        best-validation weights take the fetch path (published on S3, or already on the host)."""
        input:
            "trellis/data/climb/summary.json",


rule trellis_publish_weights:
    """Upload the published runs (sweep.yaml `publish`) to S3 and regenerate model.pin.yaml: each run's
    best-validation checkpoint (model.safetensors, config.json, select.json) and its card_curve.jsonl at <s3>/<run>/
    (scripts/publish_weights.py; objects S3 already holds unchanged are skipped). Laptop (creds), after the GPU
    outputs are synced back: `snakemake trellis_publish_weights --config retrain=false`."""
    input:
        weights=[f"trellis/data/weights-best/{r}/model.safetensors" for r in TRELLIS_PUBLISHED],
        curves=[f"trellis/data/runs/{r}/card_curve.jsonl" for r in TRELLIS_PUBLISHED],
        sweep=TRELLIS["sweep"],
        script="trellis/scripts/publish_weights.py",
    output:
        "trellis/data/weights-best/.published",
    params:
        s3=TRELLIS["weights_s3"], pin=TRELLIS["model_pin"],
    log:
        "logs/trellis/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/trellis
        ( python {input.script} --weights trellis/data/weights-best --runs-dir trellis/data/runs --s3 {params.s3} \
            --pin {params.pin} --sweep {input.sweep} {TRELLIS_AWS_FLAG} && touch {output} ) 2>&1 | tee {log}
        """
