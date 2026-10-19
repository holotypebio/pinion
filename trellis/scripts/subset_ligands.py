#!/usr/bin/env python3
"""A training-ligand subset's corpus and MLM stream: ligand filters of the full ones (scaling sweep, exp L).

Usage:
    subset_ligands.py --ligands <ligands-n<n>.txt> --corpus <substitutions.jsonl.zst> --mlm <idXX.faa.zst> \
        --out-dir <trellis/data/scaling/n<n>>

Keeps, in order, every corpus record whose `ligand` is listed (all splits: train, the `test` validation rows behind
the along-run card curve, val) and every MLM record whose header `>q<id>|…` names a listed ligand. The MLM streams
are dereplicated per ligand (lattice.clustered_stream), so the filtered stream is exactly the thinned stream of the
subset. Writes substitutions.jsonl.zst, <mlm name>.faa.zst and summary.json (record counts) to --out-dir, and asserts
every listed ligand has corpus and MLM records.
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import zstandard as zstd


def lines(path):
    with open(path, "rb") as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--mlm", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    keep = {ln.strip() for ln in Path(args.ligands).read_text().splitlines() if ln.strip()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=10, threads=-1)

    seen, kept, splits = Counter(), Counter(), Counter()             # corpus: per ligand (all / kept), kept per split
    with open(out / "substitutions.jsonl.zst", "wb") as fh, cctx.stream_writer(fh) as w:
        for ln in lines(args.corpus):
            rec = json.loads(ln)
            lig = rec["ligand"]
            seen[lig] += 1
            if lig in keep:
                kept[lig] += 1
                splits[rec.get("split", "train")] += 1
                w.write(ln.encode())
    assert set(kept) == keep, f"ligands with no corpus records: {sorted(keep - set(kept))[:5]}"

    mlm_name = Path(args.mlm).name
    m_seen, m_kept = Counter(), Counter()
    with open(out / mlm_name, "wb") as fh, cctx.stream_writer(fh) as w:
        it = lines(args.mlm)
        for head in it:
            seq = next(it)
            assert head.startswith(">"), f"bad FASTA header {head[:40]!r}"
            lig = head[1:].split("|", 1)[0]
            m_seen[lig] += 1
            if lig in keep:
                m_kept[lig] += 1
                w.write((head + seq).encode())
    assert set(m_kept) == keep, f"ligands with no MLM records: {sorted(keep - set(m_kept))[:5]}"

    summary = {"ligands": len(keep), "corpus": dict(splits), "corpus_total": sum(kept.values()),
               "mlm": mlm_name, "mlm_records": sum(m_kept.values()),
               "full": {"corpus_total": sum(seen.values()), "mlm_records": sum(m_seen.values())}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
