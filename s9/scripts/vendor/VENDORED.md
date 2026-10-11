# Vendored reconstruction scripts

These three files are **verbatim copies** from the `substitutions` data-prep repo
(`github.com/pegasus-research/substitutions`, `scripts/`), pinned to the exact commit that produced the S3
corpora this analysis trains on:

- **source commit:** `b82d238b73be90b5188a270ed1801a3569c88460` (the commit these files were vendored from).
  NOTE: `s9/source-data/corpus.pin.yaml` `data_prep_commit` has since advanced to `5ecb09d…` (the 5-phylum
  rerooted rebuild), so it no longer matches this vendored copy. Re-run the correctness gate below against the
  current per-phylum corpora — and re-vendor at the newer commit if it fails — before trusting a fresh uncapped
  scoring-corpus rebuild.
- files: `build_substitutions.py`, `genetic_code.py`, `provenance.py`

## Why vendored

The published `substitutions.jsonl.zst` corpus drops branches with more than `max_subs` (=10) substitutions.
To score **every** branch of the Auspice tree for fitness annotation, the `s9_scoring_corpus` rule re-runs
`build_substitutions.py` on the fetched `auspice.json` with the cap lifted (`--max-subs` large). Vendoring the
exact upstream code guarantees the reconstructed `orf_nt`/`sub_nt` match the training corpus bit-for-bit (the
subtle rule: build in nucleotide space, drop any codon with a non-ACGT base, strip one terminal stop, reject
internal stops) — a from-scratch reimplementation would risk diverging. It also makes this repo self-contained
and reproducible even though the upstream commit was not pushed/tagged at vendor time.

The `s9_scoring_corpus` rule runs `python s9/scripts/vendor/build_substitutions.py`; Python puts this directory
on `sys.path[0]`, so its bare `import genetic_code` / `import provenance` resolve here. Deps: `biopython`
(`Bio.Data.CodonTable`, via `genetic_code.py`) and `zstandard` (see `requirements.txt`).

## Correctness gate

Running the vendored builder with `--max-subs 10` and the default group on the fetched `auspice.json` must
reproduce the published `substitutions.jsonl.zst` (same record set) — a one-time check that the vendored code +
invocation match upstream before trusting the uncapped (`--max-subs` large) scoring run.

## Updating

If upstream changes the reconstruction, re-copy all three files, bump `data_prep_commit` in
`corpus.pin.yaml`, and re-run the correctness gate. Do not edit these files in place.
