# Vendored reconstruction scripts

Two upstreams are vendored here. The reconstruction scripts come from the `substitutions` data-prep repo; the
scoring primitives (`candidates.py`, `mu_head.py`) come from `manifold`. Keep them straight when re-vendoring.

## From `manifold` (the scoring tool)

Copies from `github.com/holotypebio/manifold`, taken at `65c6db7`, the commit the S9 and Rubisco models were
trained at, before manifold's public release (`manifold.ref` in `../../config.yaml`, now `v1.0.0`). They are
used by the laptop-side context-dependence analysis
(`rubisco/scripts/context_gain.py`) so it reproduces the frozen model's candidate pools and mutation supply
WITHOUT importing manifold or loading the ESMC trunk:

- **`candidates.py`** = `src/manifold/data/genetic_code.py` — `enumerate_nt_candidates` (the 3L single-nt moves
  off a parent ORF, with `role` and `mu_type`), the standard code, and `MUT_ORDER`. Must stay byte-identical to
  manifold's copy so the laptop candidate pools, observed index, role and mu_type match training exactly
  (verified against the published corpus: observed index + role reproduce on every record).
- **`mu_head.py`** = `src/manifold/models/mu_head.py` — the DNA-only `MuHead` (no ESMC). Loaded with the
  `mu_head.*` tensors from the trained checkpoint, its CPU forward reproduces the contextual mutation supply μ
  = `exp(u − mean(u))` (validated to ~1e-4 against the GPU `dump_mu.py` output).

At `v1.0.0`, `candidates.py` is byte-identical to manifold's `genetic_code.py`. Manifold's `mu_head.py` has since
gained an optional QK-LayerNorm layer (`qk_norm`, off unless set), which the copy here does not have.

If `manifold.ref` is bumped, re-check `git diff <old> <new> -- src/manifold/data/genetic_code.py
src/manifold/models/mu_head.py` is empty before trusting these, and re-run `context_gain.py self-test`.

## From the `substitutions` data-prep repo

These three files are **verbatim copies** from the `substitutions` data-prep repo
(`github.com/holotypebio/substitutions`, `scripts/`), shared by every analysis here:

- **source commit:** `b82d238b73be90b5188a270ed1801a3569c88460` (the commit these files were vendored from).
  The three files are byte-identical (`git diff` empty) through both pinned data-prep commits:
  - `5ecb09d…`: `s9/source-data/corpus.pin.yaml` (the 5-phylum rerooted S9 rebuild)
  - `3f153eb`: `rubisco/source-data/corpus.pin.yaml` (the rbcL build)

  So one copy reconstructs both. If an analysis re-pins to a newer data-prep commit, re-check that
  `git diff b82d238 <commit> -- scripts/{build_substitutions,genetic_code,provenance}.py` is still empty before
  trusting it (and re-vendor + re-run every analysis's gate if not).
- files: `build_substitutions.py`, `genetic_code.py`, `provenance.py`
- **In-repo copy:** `substitutions/scripts/` holds the same three files. That is the substitutions prep stage,
  which rebuilds the rubisco corpus. Its gate (`substitutions/gate.py`) fails if they ever differ from these
  copies. These copies stay here because seven scripts and two model-stage rules load them from this directory.

## Why vendored

The published `substitutions.jsonl.zst` corpus drops branches with more than `max_subs` (=10) substitutions.
To score **every** branch of the Auspice tree for fitness annotation, each analysis's `*_scoring_corpus` rule
re-runs `build_substitutions.py` on the fetched `auspice.json` with the cap lifted (`--max-subs` large).
Vendoring the exact upstream code guarantees the reconstructed `orf_nt`/`sub_nt` match the training corpus
bit-for-bit (the subtle rule: build in nucleotide space, drop any codon with a non-ACGT base, strip one
terminal stop, reject internal stops) — a from-scratch reimplementation would risk diverging. It also makes
this repo self-contained and reproducible even though the upstream commit was not pushed/tagged at vendor time.
`scripts/build_narrow_mlm_corpus.py` reuses the same `parent_orf_and_map` so the narrow MLM sequences match the
corpus's `orf_aa`.

The scoring-corpus rules run `python scripts/vendor/build_substitutions.py`; Python puts this directory on
`sys.path[0]`, so its bare `import genetic_code` / `import provenance` resolve here. Deps: `biopython`
(`Bio.Data.CodonTable`, via `genetic_code.py`) and `zstandard` (see `requirements.txt`).

## Correctness gate (per analysis)

Running the vendored builder with `--max-subs 10` and the default group (= `--analysis`) on an analysis's fetched
`auspice.json` must reproduce its published `substitutions.jsonl.zst` (same decompressed records) — a one-time
check that the vendored code + invocation match upstream before trusting the uncapped (`--max-subs` large)
scoring run. Passed for the S9 actino tree and for the rubisco rbcL tree.

## Updating

If upstream changes the reconstruction, re-copy all three files, bump `data_prep_commit` in the affected
`corpus.pin.yaml`, and re-run the correctness gate for every analysis. Do not edit these files in place.
