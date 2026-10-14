# Rubisco: rbcL substitution analysis

Co-train an ESM-C substitution predictor on realized substitutions in green-plant **rbcL** (the Rubisco large
subunit; one codon-aware full-CDS phylogeny across Viridiplantae, upstream analysis `rubisco-nt-full-rbcL`),
against a narrow rbcL-specific MLM rehearsal corpus. Then score it with the held-out report card and carry
per-branch fitness back onto the tree. This is the [S9 primary](../s9/README.md) recipe applied unchanged: λ=0.5,
~1 epoch, contextual μ, one κ, block dropout off, mask-only MLM. The heavy co-train and scoring run with
[`manifold`](https://github.com/pegasus-research/manifold) on a CUDA GPU host.

## Layout

```
configs/
  rubisco.yaml            # manifold recipe = s9/configs/s9_crossphylum.yaml with only group/run_name/project changed
source-data/              # VERSIONED
  corpus.pin.yaml         # S3 corpus + auspice tree (sha256 from upstream meta.json) + the narrow MLM corpus sha
  model.pin.yaml          # trained weights on S3, keyed by run_name: sha256 (the model pin)
  fitness-effects/        # committed eval seam: strat.json, dfe.json, card_curve.jsonl, branch_fitness.json,
                          #   substitution_gamma.json (per-record γ), priming.json (pathway-transition priming),
                          #   selection.json (mutation-selection departures after C4 / CAM origins)
scripts/
  pathway_transition.py   # fitness effects around C3→C4 / C3→CAM / C3→C3-C4 origins (see below)
  selection_shift.py      # adaptation vs relaxed constraint: shape / rate / convergent-state tests (see below)
data/                     # GITIGNORED: fetched corpus + tree, narrow MLM + scoring corpora, runs, weights, bundle
```

The helpers (`verify_pin.py`, `select_ckpt.py`, `build_narrow_mlm_corpus.py`, `score_gamma.py`,
`annotate_auspice_fitness.py`, `vendor/build_substitutions.py`) are shared with S9 and live in the top-level
[`scripts/`](../scripts/). As for S9, the reproducibility seam is `source-data/fitness-effects/`, which has no
producing rule. The bundle has no `site.json`, because the compact substitutions schema has no per-candidate
alignment columns.

## How it differs from S9

- **One analysis, no pooling.** The fetched corpus is used as-is. Its records already carry the single group
  `rubisco-nt-full-rbcL` (one κ), so there is no pool/relabel step and no broad atlas rehearsal.
- **Inputs:** 166,006 records (155,173 train / 10,833 test; 63,693 nonsynonymous) from a 53,934-tip tree
  (61,193 before `max_per_parent=4` tip dereplication; 91,638 nodes). The tree is rooted upstream
  (Chlorophyta/Streptophyta), so there is no reroot or outlier pruning.
- **Steps:** one epoch is 9,698 steps at batch 16. The recipe keeps S9's 10,000 (= 1.03 epochs), so the cosine
  schedule and the 500-step card-eval cadence match. Card evals fire only on multiples of `card_eval_steps`, and
  `select_ckpt` needs one at the saved step.
- **Sequence length:** rbcL is ~475 aa vs S9's ~130, so training costs several times more per step.
- **Upstream build:** the tree comes from the curated build in the `rubisco` repo (reviewed exclusions, IQ-TREE
  inside literature backbone constraints; every node carries a `pathway` C3/C4/CAM/C3-C4 label). The corpus is
  substitutions commit `3f153eb` (clean). This is pin tag `-v2`; v1 (commit `ecc1dc0`, built dirty, tree of
  2026-10-11) is superseded and remains in the S3 version history.
- **Weights publishing:** under `retrain=true`, `rubisco_model_weights` only exports the selected checkpoint's
  `model.safetensors` locally. Recording its sha256 in `model.pin.yaml` and uploading it to
  `s3://pegasus-model-weights/next-step-prediction/rubisco/` is a separate rule, `rubisco_publish_weights`, run
  on a machine with AWS credentials. This lets a GPU host without credentials run the whole GPU chain. S9 does
  both in one rule.

## Reproduce

### Laptop (no GPU): fetch and build the inputs

```
pip install -r ../requirements.txt     # snakemake, pyyaml, numpy, biopython, zstandard; aws CLI on PATH
source environment_pegasus.sh          # S3 credentials (until the bucket is public)

# Fetch + sha-verify the corpus and tree, build the narrow MLM corpus (every train node of the tree;
# trust-on-first-use sha in corpus.pin.yaml) and the uncapped scoring corpus:
snakemake --cores 1 rubisco/data/substitutions.jsonl.zst rubisco/data/mlm/narrow.faa.zst \
    rubisco/data/auspice/rbcL.scoring.jsonl.zst
```

### CUDA GPU host: train, score, annotate

Install manifold at the ref pinned in `../config.yaml` (see the S9 README for the install line).
`../config.yaml`'s `retrain` flag picks how the weights are obtained:

```
# retrain=true (default): train-card -> select-ckpt -> export weights -> eval-card, and score every branch.
snakemake --cores 1 rubisco_eval_card rubisco_score_gamma

# retrain=false: download the pinned weights (sha-verified) and score; no training.
snakemake --cores 1 rubisco_eval_card rubisco_score_gamma --config retrain=false
```

After a retrain, sync `data/weights/rubisco.safetensors`, `data/runs/rubisco/{card_curve.jsonl,best_ckpt.txt}` and
`data/bundle/` back to a credentialed machine. Then pin and upload the weights:

```
snakemake --cores 1 rubisco_publish_weights    # verify_pin --record into model.pin.yaml + aws s3 cp
```

### Promote the seam, then build the figure data and annotated tree (laptop)

```
cp rubisco/data/bundle/{strat.json,dfe.json,card_curve.jsonl,branch_fitness.json} rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco                   # -> viz/fitness-effects/data/rubisco.json (?dataset=rubisco)
snakemake --cores 1 rubisco_auspice_fitness   # -> rubisco/data/auspice/rbcL.fitness.auspice.json for auspice.us
git add rubisco/source-data && git commit
```

The fitness annotation works as for S9. It scores an uncapped per-branch corpus rebuilt from the tree by the
vendored builder, so branches with more than `max_subs`=10 substitutions are scored too. It writes
`branch_fitness` (Σγ on the incoming branch) and `cumulative_fitness` (root→node sum) on every non-root node.

## Pathway transitions: does Rubisco adaptation precede or follow C4?

`scripts/pathway_transition.py` asks how the fitness effects of fixed rbcL substitutions change around every
independent origin of a CO2-concentrating pathway. An origin is a node in the target state whose parent is in a
source state: C3→C4, C3→CAM or C3→C3-C4. The analysis uses the `pathway` label that the curated tree carries on
every node.

**Ranks.** Ranks are over nonsynonymous substitutions:
- x_0 is the transition branch.
- x_-k counts substitutions rootward from it.
- x_+k counts down each path from the first target node to each target tip. The paths stay in the target
  state, so they stop at reversions.

Within-branch order is unknown. A branch with n substitutions therefore spans n ranks, and each of its
substitutions gets weight 1/n at each rank. Each origin carries total weight 1 per rank.

**Primary analysis.** It uses internal branches only, because terminal branches score about 5 γ lower than
internal ones and make up half of the post side.
- **Statistics:** three pre-specified bins (x_-5…-1, x_0, x_+1…+5). Each is the origin-weighted median γ minus a
  matched placebo.
- **Placebo:** pure-C3 internal nodes, matched on family → order → clade, tip count, divergence,
  transition-branch length and substitution count, and terminal fraction. Matched nodes may not be nested in
  one another.
- **Inference:** CIs and p-values come from a hierarchical bootstrap that resamples families, then origins.
- **Sister contrast:** each target subtree against its C3 sister clade.
- **Sensitivity checks:**
  - all branches;
  - C3-adjusted γ, candidate percentile and log recurrence in place of γ;
  - the pivot moved one branch up or down;
  - unique pre-paths;
  - all origins;
  - event weighting;
  - a placebo self-test.

**Model-free checks.** The model is pathway-blind and C3-calibrated, so γ alone cannot separate adaptation from
relaxed constraint. These checks don't use the model:
- **Nonsyn/syn ratio** per window. The windows are defined by branches, not by substitution counts.
- **Convergence.** These are (site, derived aa) states gained in independent origins more often than in matched
  placebos. They are defined leave-one-origin-out, from the tree's codon-level amino-acid mutations. Alignment
  columns equal spinach numbering through column 468.
- **Timing test.** For each origin and convergent or literature state (101I, 143A, 281S, 309I, 328S), it finds
  where the state first appears: pre, x_0, post, ancestral or never. It then compares the counts with the
  matched placebos. It also reports how often each state occurs in the target tips and in the C3 sister tips.
- **Priming.** This reads the model's γ for the convergent states at the ancestors above each pivot. It needs the
  per-parent candidate dump.

```
# GPU host (with the pinned weights): per-record gamma + candidate percentile + per-parent candidate dump, then
# priming from the dump (CPU). Keep both on the GPU-side chain: a laptop target that depends on the bundle pulls in
# the GPU rule whenever scripts/score_gamma.py is newer than the bundle (and deletes its outputs first).
snakemake --cores 1 rubisco_score_gamma rubisco_extract_priming --config retrain=false
# laptop, after syncing data/bundle/ back: promote both seam files
cp rubisco/data/bundle/{substitution_gamma.json,priming.json} rubisco/source-data/fitness-effects/
# figure data for the three transitions -> viz/pathway-transition/data/rubisco-{c4,cam,c2}.json
snakemake --cores 1 rubisco_pathway_transition
```

`substitution_gamma.json` holds γ for every record of the uncapped scoring corpus, in file order, and is joined to
the corpus by line index. Its `_meta.corpus_sha256` identifies the corpus. View the figure at
`viz/pathway-transition/index.html?dataset=rubisco-c4`; add `&panels=supp` for the supplementary panels (timing
table, nonsyn/syn, priming).

## Adaptation or relaxed constraint after a C4 origin?

γ only says *which* substitution fixes, given that one fixes, so a flat γ around the pivot cannot separate
adaptation from relaxed constraint. The model is unconditioned: its γ depends on the parent sequence alone, and just
after an origin rbcL still has a C3 sequence. So γ cannot register the new selective environment.
`scripts/selection_shift.py` instead treats the model's landscape as the C3 null. The model's training objective is
a mutation-selection softmax over every single-nt candidate, with logit log μ + log φ(κℓ), and synonymous
candidates anchor the neutral rate. The script asks how C4 lineages depart from that null, against matched C3
placebos.

Codons hit twice on a branch are dropped, and terminal branches have their end codons masked. μ is the model's own
MuHead spectrum (`scripts/dump_mu.py`).

Branch length matters for which parts use which branches:
- **Shape** uses only branches with ≤10 substitutions (the training cap), where the parent's landscape can be held
  fixed.
- **Rate and the convergent-state tests** also keep the long branches. Much of the early post-origin change sits on
  long branches: Poaceae C4 internal branches with >10 substitutions have nonsyn/syn 0.91, against 0.41 for C3.
- **Short branches run the other way:** on them, C4 and CAM lineages have *lower* nonsyn/syn than their C3
  relatives in the same family.

Every rate is therefore reported on short branches and on all branches. It is also reported against two controls:
the matched placebo pool, and the C3 internal branches of each origin's own family. The family control matters
because the largest C4 grass clades have no C3 node of matching size in their family.

1. **Shape (the Kimura-curve comparison).** Conditional on each branch's nonsynonymous count, a nonsynonymous
   candidate c fixes with probability ∝ μ_c·g(γ_c), where g = (1−ε)·φ(kγ) + ε.
   - The fit is per site class: (i) active site (residues within 10 Å of CABP in 8RUC, loop 6 and the C-terminal
     tail) and (ii) the rest. A rate r_site for class (i) is also fitted.
   - k < 1 flattens the curve (weaker purifying selection), and ε is a flat floor.
   - Lower Ne or linked selection would flatten both classes. Losing a specificity function would hit class (i).
2. **Rate.** Under the reference landscape (fitted to C3 internal branches), the nonsynonymous/synonymous split of
   each branch gives A: observed over expected nonsynonymous fixations, an ω\*. It is reported per window (pre,
   x₀, post) and by synonymous time since the origin.
3. **Convergent states, γ-free.** These states are taken out of parts 1–2. For each state, gains and losses are
   counted per unit of neutral opportunity, Σ n_syn·μ(moves)/Σ μ(syn), so 1 = neutral.
   - Adaptation predicts ω_gain > 1 and ω_loss < 1. Relaxed constraint predicts both near 1.
   - Comparisons with placebos are state-standardized: observed events against the target's opportunity times
     each state's placebo rate. Placebos rarely carry the convergent states, so a pooled ω_loss would compare
     different state mixes.
   - State sets are leave-one-origin-out and leave-one-family-out, plus the literature states on families they
     were not derived from.
   - A single-state MK-style split asks whether losses concentrate on terminal branches.

Further checks:
- an α decomposition (S vs non-S candidates);
- a hitchhiking check (left-tail excess on branches that carry gains);
- a heterotroph positive control (*Cuscuta*, holoparasitic Orobanchaceae, *Corallorhiza*, *Neottia nidus-avis*,
  *Aneura mirabilis*);
- per-family estimates and the spread across C3 families;
- a placebo self-test;
- a power simulation on the real C4 branches.

Inference is C4 minus placebo, with the hierarchical bootstrap.

```
# where the candidate dump is (GPU host, or a laptop holding a synced data/bundle/), ~1 h CPU:
snakemake --cores 1 rubisco_dump_mu rubisco_selection_shift --config retrain=false   # GPU-side chain
cp rubisco/data/bundle/selection.json rubisco/source-data/fitness-effects/
snakemake --cores 1 rubisco_pathway_transition        # embeds it; view with &panels=selection
```
