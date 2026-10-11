#!/usr/bin/env python3
"""Build the `narrow` MLM corpus: every TRAIN node's ORF-aa, straight from the Auspice tree(s).

"narrow" is the analysis-specific MLM rehearsal stream (the counterpart to the broad atlas-500k): the
union of all train nodes on the phylogeny — reconstructed internal ancestors AND observed leaves (tips). We
walk each Auspice JSON directly (one per phylum for S9, one for rubisco), reconstructing the running nucleotide sequence down the tree exactly
as the vendored build_substitutions does, and emit every train node's ORF-aa (via the same parent_orf_and_map,
so the sequences match the corpus's orf_aa format). Pools across the given trees and dedupes.

Building from the tree (rather than from the substitutions corpus) is what makes this complete: the subs
corpus only carries branches that HAD >=1 substitution, so it misses every zero-change leaf and undercounts.

    build_narrow_mlm_corpus.py --auspice actino.json bacillota.json … --split train --out data/mlm/narrow.faa.zst

Reuses the pinned vendored builder (scripts/vendor/build_substitutions.py); stdlib + zstandard.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import sys

import zstandard as zstd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "vendor"))
from build_substitutions import parent_orf_and_map  # noqa: E402  (pinned vendored helper)


def tree_nodes(auspice: dict, split_want: str, trim_begin=None, trim_end=None):
    """Yield the ORF-aa of every node labeled `split_want` (internal ancestors AND leaves), reconstructing
    sequences down the tree. At each node buf holds that node's own nucleotide sequence (its branch mutations
    applied), so the ORF-aa is built the same way the corpus builds a parent's orf_aa.
    """
    root_seq = (auspice.get("root_sequence") or {}).get("nuc")
    if not root_seq:
        raise ValueError("no root_sequence.nuc in auspice JSON")
    buf = list(root_seq.upper())
    lo = (trim_begin - 1) if trim_begin else 0
    hi = trim_end if trim_end else len(buf)
    n_leaf = n_internal = n_emit = n_unscoreable = 0

    stack = [("descend", auspice["tree"], True)]
    while stack:
        kind, *payload = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload[0]):
                buf[site] = old
            continue
        node, is_root = payload
        undo = []
        if not is_root:                                     # root keeps the root sequence
            for m in node.get("branch_attrs", {}).get("mutations", {}).get("nuc", []):
                site = int(m[1:-1]) - 1
                undo.append((site, buf[site]))
                buf[site] = m[-1].upper()
        children = node.get("children") or []
        is_leaf = not children
        n_leaf += is_leaf
        n_internal += (not is_leaf)
        split = node.get("node_attrs", {}).get("train_test", {}).get("value")
        if split == split_want:                             # every train node: internal ancestors ∪ leaves
            orf = parent_orf_and_map("".join(buf[lo:hi]))
            if orf is None:
                n_unscoreable += 1
            else:
                n_emit += 1
                yield orf[1]                                # orf_aa
        if is_leaf:
            for site, old in reversed(undo):                # leaf has no children — undo inline
                buf[site] = old
        else:
            stack.append(("ascend", undo))
            for child in reversed(children):
                stack.append(("descend", child, False))
    print(f"    leaves={n_leaf} internal={n_internal}  emitted({split_want})={n_emit}  "
          f"unscoreable={n_unscoreable}", file=sys.stderr)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auspice", nargs="+", required=True, help="one or more labeled auspice.json (pooled in the order given)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--trim-begin", type=int, default=None)
    ap.add_argument("--trim-end", type=int, default=None)
    ap.add_argument("--out", required=True, help="output .faa.zst")
    args = ap.parse_args(argv)

    seen: dict[str, None] = {}
    total = 0
    for path in args.auspice:
        print(f"  {path}", file=sys.stderr)
        with open(path) as fh:
            auspice = json.load(fh)
        for aa in tree_nodes(auspice, args.split, args.trim_begin, args.trim_end):
            total += 1
            seen.setdefault(aa, None)

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zstd.ZstdCompressor(level=19).stream_writer(buf, closefd=False) as w:
        tw = io.TextIOWrapper(w, encoding="utf-8")
        for i, s in enumerate(seen):
            tw.write(f">p{i}\n{s}\n")
        tw.flush(); tw.detach()
    data = buf.getvalue()
    pathlib.Path(args.out).write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    print(f"wrote {args.out}  n_seq={len(seen)} unique of {total} {args.split} nodes  sha256={sha}  bytes={len(data)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
