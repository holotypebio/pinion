# Rubisco analysis: green-plant rbcL (Rubisco large subunit) — the S9 primary recipe (narrow MLM co-train, λ=0.5,
# ~1 epoch, contextual mu, one kappa) applied to one rbcL phylogeny.
#
# The model is built by the shared model stage (model/model.smk; `proteins.rubisco` in config.yaml): fetch and pool
# the one source (rbcL), build the narrow MLM and scoring corpora, train/eval/score/dump on the GPU host, publish the
# weights. This file holds what is rubisco's own: the context analyses (laptop/CPU, from the model stage's weights,
# tree and per-node log-prob dump), the ablation builds and the figure data. Their results are committed seams in
# rubisco/source-data/ with no producing rule: each analysis writes the gitignored rubisco/data/ and is promoted by
# hand. See rubisco/README.md.
#
# Included .smk files share one Python namespace, so every module-level name here carries a RUBISCO_ / _RUBISCO_
# prefix.
import yaml

# The model stage's files the analyses read. rbcL is the one source and the one scored tree.
RUBISCO_CORPUS = "rubisco/data/substitutions.jsonl.zst"                 # the training corpus (the pool of rbcL)
RUBISCO_AUSPICE = "rubisco/data/auspice/rbcL.auspice.json"              # the pinned tree
RUBISCO_SCORING_CORPUS = "rubisco/data/auspice/rbcL.scoring.jsonl.zst"  # its uncapped per-branch corpus
RUBISCO_AUSPICE_OUT = "rubisco/data/auspice/rbcL.fitness.auspice.json"  # the tree annotated from branch_fitness.json
RUBISCO_WEIGHTS = "rubisco/data/weights/rubisco.safetensors"
RUBISCO_LOGP = "rubisco/data/bundle/logp.rbcL.npz"                      # the GPU dump, synced back (gitignored)
RUBISCO_CORPUS_PIN = "rubisco/source-data/corpus.pin.yaml"
with open(RUBISCO_CORPUS_PIN) as _rubisco_fh:
    _RUBISCO_PIN = yaml.safe_load(_rubisco_fh)

# The committed eval seam, promoted by hand from the model stage's rubisco/data/bundle/.
RUBISCO_SEAM = [
    "rubisco/source-data/fitness-effects/strat.json",
    "rubisco/source-data/fitness-effects/dfe.json",
    "rubisco/source-data/fitness-effects/card_curve.jsonl",
]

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

# Preference-profile embedding (Analysis 2): the model stage's GPU dump of every node's per-site 20-AA log-probs
# (logp.rbcL.npz, gitignored, ~1 GB) -> laptop PCA/UMAP of the within-site-centered preference profiles + accessible
# positive-selection counts -> preference_embedding.json -> pushed onto the fitness tree as PC1/PC2/UMAP/count
# node attrs (Auspice scatterplot). preference_embedding.json is the committed seam (promoted by hand from
# rubisco/data/context/, like the eval bundle); logp.rbcL.npz and the annotated tree stay gitignored in data/.
RUBISCO_EMBEDDING = "rubisco/source-data/context/preference_embedding.json"
RUBISCO_EMBEDDING_OUT = "rubisco/data/context/preference_embedding.json"
RUBISCO_EMBED_AUSPICE_OUT = "rubisco/data/auspice/rbcL.embedding.auspice.json"

# Effect shifts (Analysis 3): which substitutions reshape other sites' effects, and do the reshapings predict later
# evolution? Laptop/CPU from the same logp.rbcL.npz dump + the pinned 8RUC structure (residue-pair 3D distances).
# effect_shifts.{json,branches.tsv} is the committed seam (promoted by hand from rubisco/data/context/). The paper's
# context figure (viz/context-dependence) combines it with the Analysis 2 embedding seam.
RUBISCO_STRUCT_CIF = "rubisco/data/structure/8RUC-assembly1.cif"
RUBISCO_STRUCT_DIST = "rubisco/data/structure/8ruc_min_dist.npz"
RUBISCO_SHIFTS = "rubisco/source-data/context/effect_shifts.json"
RUBISCO_SHIFTS_OUT = ["rubisco/data/context/effect_shifts.json", "rubisco/data/context/effect_shifts.branches.tsv"]
RUBISCO_CONTEXT_FIG = "viz/context-dependence/data/rubisco.json"
# Entrenchment: what happens to a substitution after it fixes (rates of reverting / moving on along descendants, of
# the substitution itself in ancestors, the reversion share of the next change, forward vs reverse gamma). Laptop
# from the same logp.rbcL.npz dump, the tree and the MuHead; entrenchment.json is the committed seam (promoted by
# hand). The figure (viz/entrenchment) is shared with the trellis lattice walks (trellis/trellis.smk).
RUBISCO_ENTRENCH = "rubisco/source-data/context/entrenchment.json"
RUBISCO_ENTRENCH_OUT = "rubisco/data/context/entrenchment.json"
RUBISCO_ENTRENCH_FIG = "viz/entrenchment/data/rubisco.json"
# C3->C4 landscape convergence: do independent origins shift the full selective-effect profile the same way?
# Laptop/CPU from the same logp.rbcL.npz dump + the tree; c4_convergence.json is the committed seam (promoted by hand).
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
        RUBISCO_ENTRENCH_FIG,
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


# ---- Preference-profile embedding (Analysis 2) ------------------------------------------------

rule rubisco_preference_profiles:
    """Embed each node's mutational-preference profile (PCA then UMAP of the within-site-centered 20-AA effects
    over confident sites) and count its nucleotide-accessible positively-selected swaps (full model vs the
    additive baseline). Laptop/CPU: reads the GPU logp.rbcL.npz dump + the committed additive beta/kappa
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
    (scripts/color_auspice.py), as meta.colorings[].scale. Reads the committed context seams; chained after the
    model stage's fitness annotation (model_annotate_auspice). Laptop-runnable."""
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
        pin=RUBISCO_CORPUS_PIN,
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


rule rubisco_entrenchment:
    """Entrenchment, contingency and reversion around every internal-branch substitution (rubisco/scripts/
    entrenchment.py): the model's rates along descendants that keep the new residue and ancestors that still carry
    the old one (median over substitutions), the observed reversion share of the next change against the current,
    frozen-at-arrival and context-free expectations, and forward vs reverse gamma. Laptop (the MuHead on MPS when
    available, ~2.5 min); writes to gitignored rubisco/data/context/, promote to the committed seam by hand."""
    input:
        script="rubisco/scripts/entrenchment.py",
        lib=["rubisco/scripts/context_gain.py", "rubisco/scripts/preference_profiles.py",
             "rubisco/scripts/effect_shifts.py", "scripts/entrenchment_stats.py"],
        dump=RUBISCO_LOGP,
        weights=RUBISCO_WEIGHTS,
        auspice=RUBISCO_AUSPICE,
        context_gain=RUBISCO_CONTEXT,
        mu="rubisco/data/bundle/mu.json",
    output:
        RUBISCO_ENTRENCH_OUT,
    threads: 8
    log:
        "logs/rubisco/entrenchment.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco rubisco/data/context
        python rubisco/scripts/entrenchment.py run --dump {input.dump} --auspice {input.auspice} \
            --weights {input.weights} --context-gain {input.context_gain} --mu-json {input.mu} \
            --out {output} 2>&1 | tee {log}
        """


rule rubisco_entrenchment_fig:
    """The rubisco entrenchment figure data (viz/entrenchment/data/rubisco.json + upsert of the component's
    meta.json) from the committed seam alone."""
    input:
        script="scripts/build_entrenchment_figure.py",
        palette="scripts/palette.py",
        seam=RUBISCO_ENTRENCH,
    output:
        RUBISCO_ENTRENCH_FIG,
    log:
        "logs/rubisco/entrenchment_fig.txt",
    shell:
        """
        set -euo pipefail
        mkdir -p logs/rubisco
        python {input.script} --entrenchment {input.seam} --dataset rubisco --out-dir viz/entrenchment/data \
            2>&1 | tee {log}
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
