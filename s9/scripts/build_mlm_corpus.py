#!/usr/bin/env python3
"""Assemble the `mixed` MLM rehearsal corpus: a prebuilt narrow FASTA + an equal-count atlas subsample (50/50).

The analysis-specific corpora (narrow = tree internal nodes, tips = tree leaves, all = both) are built from the
Auspice trees by build_tip_corpus.py. `mixed` is the one that combines the narrow set with the broad flagship
rehearsal (atlas) in equal measure, to test a half-broad / half-analysis corpus.

    build_mlm_corpus.py --narrow data/mlm/narrow.faa.zst --atlas data/atlas-500k.faa.zst \
                        --out data/mlm/mixed.faa.zst --seed 0

Stdlib + zstandard. Run with `python -I`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import random
import sys

import zstandard as zstd


def _open_text_zst(path: str):
    raw = open(path, "rb")
    if path.endswith(".zst"):
        return io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
    return io.TextIOWrapper(raw, encoding="utf-8")


def read_fasta(path: str) -> list[str]:
    seqs, cur = [], []
    with _open_text_zst(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def write_fasta_zst(seqs: list[str], out: str) -> tuple[str, int]:
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zstd.ZstdCompressor(level=19).stream_writer(buf, closefd=False) as w:
        tw = io.TextIOWrapper(w, encoding="utf-8")
        for i, s in enumerate(seqs):
            tw.write(f">p{i}\n{s}\n")
        tw.flush(); tw.detach()
    data = buf.getvalue()
    pathlib.Path(out).write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--narrow", required=True, help="prebuilt narrow .faa.zst (tree internal nodes)")
    ap.add_argument("--atlas", required=True, help="broad MLM FASTA(.zst)")
    ap.add_argument("--out", required=True, help="output mixed .faa.zst")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for the atlas subsample")
    args = ap.parse_args(argv)

    narrow = read_fasta(args.narrow)
    atlas = read_fasta(args.atlas)
    rng = random.Random(args.seed)
    k = min(len(narrow), len(atlas))
    pick = sorted(rng.sample(range(len(atlas)), k))
    seqs = narrow + [atlas[i] for i in pick]
    print(f"mixed: {len(narrow)} narrow + {len(pick)} atlas (seed {args.seed}) = {len(seqs)} "
          f"({100 * len(narrow) / len(seqs):.1f}% narrow)", file=sys.stderr)
    sha, nbytes = write_fasta_zst(seqs, args.out)
    print(f"wrote {args.out}  n_seq={len(seqs)}  sha256={sha}  bytes={nbytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
