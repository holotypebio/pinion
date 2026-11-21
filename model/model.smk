# The model stage, shared by every protein: pinned upstream trees -> one pooled training corpus and narrow MLM
# corpus (laptop) -> train-card -> select-ckpt -> export -> eval-card, score-gamma, dump-logp (GPU host) -> the
# weights pin and the eval seam. A protein's own .smk (s9/s9.smk, rubisco/rubisco.smk) starts from these outputs
# and never runs manifold. See model/README.md.
#
# A protein is a top-level dir named under `proteins:` in config.yaml, which lists its sources (upstream trees,
# pooled in that order) and the subset it scores. Everything else is by convention:
#   {protein}/configs/{protein}.yaml        the manifold recipe; data.group is the one kappa tag of the pool
#   {protein}/source-data/corpus.pin.yaml   corpus_{src} + auspice_{src} (with its analysis) per source, mlm_narrow
#   {protein}/source-data/model.pin.yaml    the trained weights on S3, keyed by {protein}; optionally logp_{src},
#                                           a scored tree's per-node dump from those weights
#
# The laptop/GPU separation:
#   - The GPU rules exist only under `--config gpu=true` (the GPU host). On the laptop their outputs, synced back
#     from the host, are plain inputs, so a laptop build can never schedule a GPU job (or delete its output).
#   - Freshly trained weights are exported locally on the host and pinned + uploaded to S3 by a laptop rule
#     ({protein}_publish_weights), so the GPU host needs no AWS sign-in.
#   - The eval seam ({protein}/source-data/fitness-effects/) has no producing rule: the GPU outputs land in the
#     gitignored {protein}/data/bundle/ and are promoted by hand.
#   - A per-node dump (logp.{src}.npz, ~1 GB) is too large to commit. When the model pin has logp_{src}, it is a
#     pinned S3 artifact like the weights: a laptop fetches it (model_fetch_logp, defined only without gpu=true),
#     and {protein}_publish_weights publishes it with the weights it came from.
#
# Included .smk files share one Python namespace, so module-level names here carry a MODEL_ / _MODEL_ prefix.
import yaml


def _model_flag(key, default):
    return str(config.get(key, default)).lower() in ("true", "1", "yes")


MODEL_GPU = _model_flag("gpu", False)          # the GPU host passes --config gpu=true
MODEL_RETRAIN = _model_flag("retrain", True)   # false: the host scores the pinned weights instead of training
MODEL_AWS_FLAG = "--no-sign-request" if _model_flag("aws_no_sign_request", False) else ""
_MODEL_RESERVED = {"substitutions", "scoring"}  # data/{src}.jsonl.zst must not shadow the two pooled corpora


def _model_protein(name, entry):
    """One protein's model-stage settings, checked against the conventions above at parse time."""
    recipe_path = f"{name}/configs/{name}.yaml"
    with open(recipe_path) as fh:
        recipe = yaml.safe_load(fh)
    expect = {("train", "run_name"): name, ("train", "out_dir"): "data/runs",
              ("data", "corpus"): "data/substitutions.jsonl.zst", ("data", "mlm_data"): "data/mlm/narrow.faa.zst"}
    for (section, key), want in expect.items():
        got = (recipe.get(section) or {}).get(key)
        if got != want:
            raise ValueError(f"{recipe_path}: {section}.{key} is {got!r}; the model stage expects {want!r}")
    pin_path = f"{name}/source-data/corpus.pin.yaml"
    with open(pin_path) as fh:
        assets = yaml.safe_load(fh)["assets"]
    with open(f"{name}/source-data/model.pin.yaml") as fh:
        model_assets = yaml.safe_load(fh)["assets"]
    weights_s3 = model_assets[name]["s3"]
    sources = list(entry["sources"])
    scored = list(entry.get("scored", sources))
    # A scored tree's per-node dump may be pinned too (logp_{src}): the laptop then fetches it instead of needing it
    # synced back from the GPU host.
    logp = {k[len("logp_"):]: v for k, v in model_assets.items() if k.startswith("logp_")}
    if not set(logp) <= set(scored):
        raise ValueError(f"{name}/source-data/model.pin.yaml: pinned dumps {sorted(logp)} must be of scored trees "
                         f"{scored}")
    for src in sources:
        if src in _MODEL_RESERVED:
            raise ValueError(f"proteins.{name}: source name {src!r} is reserved")
        for asset in (f"corpus_{src}", f"auspice_{src}"):
            if asset not in assets:
                raise ValueError(f"{pin_path}: no asset {asset!r} for source {src!r}")
        if "analysis" not in assets[f"auspice_{src}"]:
            raise ValueError(f"{pin_path}: auspice_{src} needs `analysis` (the tree's node_id namespace)")
    if not set(scored) <= set(sources):
        raise ValueError(f"proteins.{name}: scored {scored} must be a subset of sources {sources}")
    return {"group": recipe["data"]["group"], "sources": sources, "scored": scored, "assets": assets,
            "corpus_pin": pin_path, "model_pin": f"{name}/source-data/model.pin.yaml", "weights_s3": weights_s3,
            "logp": logp}


PROTEINS = {name: _model_protein(name, entry) for name, entry in config["proteins"].items()}

# Scored trees whose per-node dump is pinned in the model pin (logp_{src}), keyed by (protein, src).
MODEL_LOGP = {(p, s): a for p, c in PROTEINS.items() for s, a in c["logp"].items()}
_MODEL_LOGP_PROTEIN_RE = "|".join(sorted({p for p, _ in MODEL_LOGP})) or "NOMATCH"
_MODEL_LOGP_SRC_RE = "|".join(sorted({s for _, s in MODEL_LOGP})) or "NOMATCH"


def _model_logp(w):
    if (w.protein, w.src) not in MODEL_LOGP:
        raise ValueError(f"{w.protein}/source-data/model.pin.yaml pins no dump logp_{w.src}")
    return MODEL_LOGP[(w.protein, w.src)]


wildcard_constraints:
    protein="|".join(PROTEINS),
    src="|".join(sorted({s for p in PROTEINS.values() for s in p["sources"]})),


def _model_sources(w, pattern, key="sources"):
    """`pattern` expanded over a protein's sources (or its scored trees), in config order."""
    return [pattern.format(protein=w.protein, src=s) for s in PROTEINS[w.protein][key]]


def _model_host_inputs(p):
    """Every file the GPU host needs: the GPU rules' inputs and every input of the prep chain behind them, so a
    host staged with these (plus `git ls-files`) schedules only GPU jobs. Under retrain=false, the pinned weights."""
    srcs, scored = PROTEINS[p]["sources"], PROTEINS[p]["scored"]
    files = [f"{p}/data/{s}.jsonl.zst" for s in srcs] + [f"{p}/data/auspice/{s}.auspice.json" for s in srcs]
    files += [f"{p}/data/substitutions.jsonl.zst", f"{p}/data/mlm/narrow.faa.zst"]
    for s in scored:
        files += [f"{p}/data/auspice/{s}.scoring.jsonl.zst", f"{p}/data/auspice/{s}.scoring.stats.json"]
    files.append(f"{p}/data/scoring.jsonl.zst")
    if not MODEL_RETRAIN:
        files += [f"{p}/data/weights/{p}.safetensors", f"{p}/data/runs/{p}/card_curve.jsonl"]
    return files


def _model_gpu_outputs(p):
    bundle = [f"{p}/data/bundle/{f}" for f in ("strat.json", "dfe.json", "card_curve.jsonl", "branch_fitness.json")]
    return bundle + [f"{p}/data/bundle/logp.{s}.npz" for s in PROTEINS[p]["scored"]]


# ---- Per-protein targets ------------------------------------------------------------------------------------
#   {protein}_inputs           laptop: fetch + build everything the host needs; lists it in data/host-inputs.txt
#   {protein}_gpu              host (--config gpu=true): eval bundle, branch fitness, per-node log-probs
#   {protein}_publish_weights  laptop: pin + upload freshly trained weights
#   {protein}_auspice_fitness  laptop: the scored trees annotated from the committed branch_fitness seam

for _p in PROTEINS:

    rule:
        name: f"{_p}_inputs"
        input: f"{_p}/data/host-inputs.txt"

    rule:
        name: f"{_p}_publish_weights"
        input: [f"{_p}/data/weights/{_p}.s3.txt"] + [f"{_p}/data/bundle/logp.{s}.s3.txt" for s in PROTEINS[_p]["logp"]]

    rule:
        name: f"{_p}_auspice_fitness"
        input: [f"{_p}/data/auspice/{s}.fitness.auspice.json" for s in PROTEINS[_p]["scored"]]

    if MODEL_GPU:

        rule:
            name: f"{_p}_gpu"
            input: _model_gpu_outputs(_p)


rule model_host_inputs:
    """List what to rsync to the GPU host beside `git ls-files` (model/README.md, step 3), building it on the way."""
    input:
        lambda w: _model_host_inputs(w.protein),
    output:
        "{protein}/data/host-inputs.txt",
    shell:
        "printf '%s\\n' {input} > {output}"


# ---- Data prep (laptop: aws CLI + python, no manifold) ------------------------------------------------------

rule model_fetch_corpus:
    """Fetch one source's pinned substitutions corpus from S3 and verify its sha256 against the corpus pin."""
    output:
        "{protein}/data/{src}.jsonl.zst",
    params:
        url=lambda w: PROTEINS[w.protein]["assets"][f"corpus_{w.src}"]["s3"],
        pin=lambda w: PROTEINS[w.protein]["corpus_pin"],
        flag=MODEL_AWS_FLAG,
    log:
        "logs/{protein}/fetch_corpus_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} corpus_{wildcards.src} {output}
        ) 2>&1 | tee {log}
        """


rule model_fetch_auspice:
    """Fetch one source's pinned Auspice tree from S3 and verify its sha256 against the corpus pin."""
    output:
        "{protein}/data/auspice/{src}.auspice.json",
    params:
        url=lambda w: PROTEINS[w.protein]["assets"][f"auspice_{w.src}"]["s3"],
        pin=lambda w: PROTEINS[w.protein]["corpus_pin"],
        flag=MODEL_AWS_FLAG,
    log:
        "logs/{protein}/fetch_auspice_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py {params.pin} auspice_{wildcards.src} {output}
        ) 2>&1 | tee {log}
        """


rule model_pool_corpus:
    """Pool the sources' corpora, in config order, into the one corpus train-card reads, every record tagged
    with the recipe's data.group so the pool trains under one shared kappa. Records that already carry the tag
    pass through byte for byte, so a single source tagged data.group upstream pools to its own records."""
    input:
        script="scripts/relabel_group.py",
        corpora=lambda w: _model_sources(w, "{protein}/data/{src}.jsonl.zst"),
    output:
        "{protein}/data/substitutions.jsonl.zst",
    params:
        group=lambda w: PROTEINS[w.protein]["group"],
    log:
        "logs/{protein}/pool_corpus.txt",
    shell:
        """
        set -euo pipefail
        ( for f in {input.corpora}; do zstd -dc "$f"; done \
            | python {input.script} {params.group:q} \
            | zstd -q -c > {output} ) 2> {log}
        """


rule model_narrow_mlm_corpus:
    """Build the narrow MLM rehearsal stream (every train node of every source tree: reconstructed ancestors and
    observed leaves, deduped in source order), then check it against the pin (mlm_narrow; trust-on-first-use)."""
    input:
        script="scripts/build_narrow_mlm_corpus.py",
        builder="scripts/vendor/build_substitutions.py",
        helpers=["scripts/vendor/genetic_code.py", "scripts/vendor/provenance.py"],
        auspice=lambda w: _model_sources(w, "{protein}/data/auspice/{src}.auspice.json"),
    output:
        "{protein}/data/mlm/narrow.faa.zst",
    params:
        pin=lambda w: PROTEINS[w.protein]["corpus_pin"],
    log:
        "logs/{protein}/narrow_mlm_corpus.txt",
    shell:
        """
        set -euo pipefail
        (
          python scripts/build_narrow_mlm_corpus.py --auspice {input.auspice} --out {output}
          python scripts/verify_pin.py {params.pin} mlm_narrow {output}
        ) 2>&1 | tee {log}
        """


rule model_scoring_corpus:
    """Rebuild an UNCAPPED per-branch corpus from one scored tree, so every branch can be scored (the training
    corpus drops branches over max_subs=10). Runs the vendored builder with --max-subs lifted; --analysis is the
    tree's node_id namespace (pinned beside it), so each record's child_id equals its tree node_id."""
    input:
        script="scripts/vendor/build_substitutions.py",
        helpers=["scripts/vendor/genetic_code.py", "scripts/vendor/provenance.py"],
        auspice="{protein}/data/auspice/{src}.auspice.json",
    output:
        corpus="{protein}/data/auspice/{src}.scoring.jsonl.zst",
        stats="{protein}/data/auspice/{src}.scoring.stats.json",
    params:
        analysis=lambda w: PROTEINS[w.protein]["assets"][f"auspice_{w.src}"]["analysis"],
        group=lambda w: PROTEINS[w.protein]["group"],
    log:
        "logs/{protein}/scoring_corpus_{src}.txt",
    shell:
        # --max-subs 100000000 effectively disables the long-branch cap (keeps every branch's substitutions).
        """
        set -euo pipefail
        python scripts/vendor/build_substitutions.py \
            --auspice {input.auspice} --analysis {params.analysis:q} --group {params.group:q} \
            --max-subs 100000000 --output {output.corpus} --stats {output.stats} 2>&1 | tee {log}
        """


rule model_pool_scoring_corpus:
    """Pool the scored trees' uncapped corpora into the one corpus score_gamma scores. They already carry
    data.group, and node_ids are namespaced by analysis, so branches from different trees never collide."""
    input:
        lambda w: _model_sources(w, "{protein}/data/auspice/{src}.scoring.jsonl.zst", key="scored"),
    output:
        "{protein}/data/scoring.jsonl.zst",
    log:
        "logs/{protein}/pool_scoring_corpus.txt",
    shell:
        """
        set -euo pipefail
        ( for f in {input}; do zstd -dc "$f"; done | zstd -q -c > {output} ) 2> {log}
        """


# ---- Model weights ------------------------------------------------------------------------------------------
#
# On the GPU host with retrain=true: train-card -> select-ckpt -> export the selected weights (a local copy, no
# network); {protein}_publish_weights then pins and uploads them from the laptop. Everywhere else the weights are
# the pinned ones, downloaded from S3 and sha-verified, or kept when already present: staged onto a GPU host that
# is not signed in to AWS, or synced back to the laptop after a retrain (before publishing).

if MODEL_GPU and MODEL_RETRAIN:

    rule model_train_card:
        """Co-train the protein's substitution predictor (manifold train-card). GPU host only."""
        input:
            corpus="{protein}/data/substitutions.jsonl.zst",
            rehearsal="{protein}/data/mlm/narrow.faa.zst",
            recipe="{protein}/configs/{protein}.yaml",
        output:
            "{protein}/data/runs/{protein}/card_curve.jsonl",
        log:
            "logs/{protein}/train_card.txt",
        shell:
            # cd into the protein dir so the recipe's relative paths (data/, data/runs/) resolve.
            """
            set -euo pipefail
            ( cd {wildcards.protein} && WANDB_MODE=offline \
                manifold train-card --config configs/{wildcards.protein}.yaml ) 2>&1 | tee {log}
            """

    rule model_select_ckpt:
        """Pick the best checkpoint by held-out test_nonsyn_ig, restricted to steps saved on disk."""
        input:
            "{protein}/data/runs/{protein}/card_curve.jsonl",
        output:
            "{protein}/data/runs/{protein}/best_ckpt.txt",
        log:
            "logs/{protein}/select_ckpt.txt",
        shell:
            """
            set -euo pipefail
            python scripts/select_ckpt.py {input} --run-dir {wildcards.protein}/data/runs/{wildcards.protein} \
                --out {output} 2>&1 | tee {log}
            """

    rule model_export_weights:
        """Export the selected checkpoint's weights (model.safetensors only, ~2.3 GB). Local copy, no network."""
        input:
            "{protein}/data/runs/{protein}/best_ckpt.txt",
        output:
            "{protein}/data/weights/{protein}.safetensors",
        log:
            "logs/{protein}/export_weights.txt",
        shell:
            """
            set -euo pipefail
            cp {wildcards.protein}/data/runs/{wildcards.protein}/$(cat {input})/model.safetensors {output} \
                2>&1 | tee {log}
            """

else:

    rule model_fetch_weights:
        """Download the pinned weights from S3 and verify their sha256 against model.pin.yaml."""
        output:
            "{protein}/data/weights/{protein}.safetensors",
        params:
            s3=lambda w: PROTEINS[w.protein]["weights_s3"],
            pin=lambda w: PROTEINS[w.protein]["model_pin"],
            flag=MODEL_AWS_FLAG,
        log:
            "logs/{protein}/fetch_weights.txt",
        shell:
            """
            set -euo pipefail
            (
              aws s3 cp {params.flag} {params.s3} {output}
              python scripts/verify_pin.py {params.pin} {wildcards.protein} {output}
            ) 2>&1 | tee {log}
            """

    rule model_fetch_card_curve:
        """Download the pinned weights' training card curve (eval-card copies it into the bundle). A rule of its
        own, so a missing curve never re-downloads, and overwrites, weights that are already present."""
        output:
            "{protein}/data/runs/{protein}/card_curve.jsonl",
        params:
            prefix=lambda w: PROTEINS[w.protein]["weights_s3"].rsplit("/", 1)[0],
            flag=MODEL_AWS_FLAG,
        log:
            "logs/{protein}/fetch_card_curve.txt",
        shell:
            """
            set -euo pipefail
            aws s3 cp {params.flag} {params.prefix}/card_curve.jsonl {output} 2>&1 | tee {log}
            """


rule model_publish_weights:
    """Record freshly trained weights' sha256 in model.pin.yaml and upload them (+ card_curve.jsonl) beside the
    pinned S3 key. Laptop (signed in to AWS), after the host's weights and card curve are synced back. --record
    forces the pin to the fresh weights; the receipt (data/weights/{protein}.s3.txt) marks the upload done."""
    input:
        weights="{protein}/data/weights/{protein}.safetensors",
        card="{protein}/data/runs/{protein}/card_curve.jsonl",
    output:
        "{protein}/data/weights/{protein}.s3.txt",
    params:
        s3=lambda w: PROTEINS[w.protein]["weights_s3"],
        prefix=lambda w: PROTEINS[w.protein]["weights_s3"].rsplit("/", 1)[0],
        pin=lambda w: PROTEINS[w.protein]["model_pin"],
        flag=MODEL_AWS_FLAG,
    log:
        "logs/{protein}/publish_weights.txt",
    shell:
        """
        set -euo pipefail
        (
          python scripts/verify_pin.py --record {params.pin} {wildcards.protein} {input.weights}
          aws s3 cp {params.flag} {input.weights} {params.s3}
          aws s3 cp {params.flag} {input.card} {params.prefix}/card_curve.jsonl
          echo "{params.s3} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > {output}
        ) 2>&1 | tee {log}
        """


rule model_publish_logp:
    """Record a scored tree's per-node dump in model.pin.yaml and upload it to its pinned URL (laptop, signed in to
    AWS), after the host's dump is synced back. Part of {protein}_publish_weights, and it runs after the weights'
    upload: check_logp_weights.py refuses a dump that was not made from the pinned weights. Only trees whose dump is
    pinned (logp_{src} in the model pin) are published."""
    wildcard_constraints:
        protein=_MODEL_LOGP_PROTEIN_RE,
        src=_MODEL_LOGP_SRC_RE,
    input:
        dump="{protein}/data/bundle/logp.{src}.npz",
        weights_receipt="{protein}/data/weights/{protein}.s3.txt",
        script="scripts/check_logp_weights.py",
    output:
        "{protein}/data/bundle/logp.{src}.s3.txt",
    params:
        s3=lambda w: _model_logp(w)["s3"],
        pin=lambda w: PROTEINS[w.protein]["model_pin"],
        flag=MODEL_AWS_FLAG,
    log:
        "logs/{protein}/publish_logp_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python scripts/check_logp_weights.py {input.dump} {params.pin} {wildcards.protein}
          python scripts/verify_pin.py --record {params.pin} logp_{wildcards.src} {input.dump}
          sha=$(shasum -a 256 {input.dump} | cut -d' ' -f1)
          aws s3 cp {params.flag} {input.dump} {params.s3} --metadata sha256=$sha --checksum-algorithm SHA256
          echo "{params.s3} $sha $(date -u +%Y-%m-%dT%H:%M:%SZ)" > {output}
        ) 2>&1 | tee {log}
        """


# ---- GPU host: eval bundle, branch fitness, per-node log-probs (defined only under --config gpu=true) ---------
#
# Run in the manifold env, with its `manifold` and `python` first on PATH. The outputs land in the gitignored
# {protein}/data/bundle/; the laptop syncs them back and promotes the seam by hand.

if MODEL_GPU:

    rule model_eval_card:
        """Score the weights into the eval bundle (manifold eval-card): strat.json + dfe.json + card_curve.jsonl.
        No site.json: the compact substitutions schema carries no per-candidate alignment columns."""
        input:
            weights="{protein}/data/weights/{protein}.safetensors",
            card_curve="{protein}/data/runs/{protein}/card_curve.jsonl",
            corpus="{protein}/data/substitutions.jsonl.zst",
            recipe="{protein}/configs/{protein}.yaml",
        output:
            "{protein}/data/bundle/strat.json",
            "{protein}/data/bundle/dfe.json",
            "{protein}/data/bundle/card_curve.jsonl",
        log:
            "logs/{protein}/eval_card.txt",
        shell:
            """
            set -euo pipefail
            ( cd {wildcards.protein} && manifold eval-card --config configs/{wildcards.protein}.yaml \
                --ckpt data/weights/{wildcards.protein}.safetensors --out-dir data/bundle ) 2>&1 | tee {log}
            """

    rule model_score_gamma:
        """Score every substitution of the pooled scoring corpus (gamma = kappa*ell) and sum it per branch ->
        branch_fitness.json, for the Auspice fitness annotation."""
        input:
            weights="{protein}/data/weights/{protein}.safetensors",
            corpus="{protein}/data/scoring.jsonl.zst",
            script="scripts/score_gamma.py",
        output:
            "{protein}/data/bundle/branch_fitness.json",
        params:
            group=lambda w: PROTEINS[w.protein]["group"],
        log:
            "logs/{protein}/score_gamma.txt",
        shell:
            """
            set -euo pipefail
            python scripts/score_gamma.py --corpus {input.corpus} --ckpt {input.weights} \
                --group {params.group:q} --out {output} 2>&1 | tee {log}
            """

    rule model_dump_logp:
        """Forward the frozen model over EVERY node of one scored tree and dump its per-site 20-AA log-probs ->
        logp.{src}.npz (gitignored; ~1 GB for rbcL). One dump per tree, because each tree has its own alignment
        columns. Deduped forward by ORF-aa string; alignment columns kept per node."""
        input:
            weights="{protein}/data/weights/{protein}.safetensors",
            auspice="{protein}/data/auspice/{src}.auspice.json",
            corpus="{protein}/data/substitutions.jsonl.zst",
            script="scripts/dump_logp.py",
        output:
            "{protein}/data/bundle/logp.{src}.npz",
        params:
            group=lambda w: PROTEINS[w.protein]["group"],
        log:
            "logs/{protein}/dump_logp_{src}.txt",
        shell:
            """
            set -euo pipefail
            python scripts/dump_logp.py --auspice {input.auspice} --ckpt {input.weights} --corpus {input.corpus} \
                --group {params.group:q} --out {output} 2>&1 | tee {log}
            """

else:

    rule model_fetch_logp:
        """Laptop: download a scored tree's pinned per-node dump from S3 and check it strictly against model.pin.yaml
        (on the GPU host, model_dump_logp writes it instead). Only trees whose dump is pinned (logp_{src}) can be
        fetched; any other dump must be synced back from the host."""
        wildcard_constraints:
            protein=_MODEL_LOGP_PROTEIN_RE,
            src=_MODEL_LOGP_SRC_RE,
        output:
            "{protein}/data/bundle/logp.{src}.npz",
        params:
            s3=lambda w: _model_logp(w)["s3"],
            pin=lambda w: PROTEINS[w.protein]["model_pin"],
            flag=MODEL_AWS_FLAG,
        log:
            "logs/{protein}/fetch_logp_{src}.txt",
        shell:
            """
            set -euo pipefail
            (
              aws s3 cp {params.flag} {params.s3} {output}
              python scripts/verify_pin.py --strict {params.pin} logp_{wildcards.src} {output}
            ) 2>&1 | tee {log}
            """


# ---- Auspice fitness annotation (laptop) ----------------------------------------------------------------------

rule model_annotate_auspice:
    """Annotate one scored tree with per-node branch_fitness + cumulative_fitness from the committed seam (every
    non-root node; absent branches get 0). The annotated tree stays in gitignored data/."""
    input:
        script="scripts/annotate_auspice_fitness.py",
        auspice="{protein}/data/auspice/{src}.auspice.json",
        fitness="{protein}/source-data/fitness-effects/branch_fitness.json",
    output:
        "{protein}/data/auspice/{src}.fitness.auspice.json",
    log:
        "logs/{protein}/annotate_auspice_{src}.txt",
    shell:
        """
        set -euo pipefail
        python scripts/annotate_auspice_fitness.py \
            --auspice {input.auspice} --fitness {input.fitness} --out {output} 2>&1 | tee {log}
        """
