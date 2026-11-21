#!/usr/bin/env python3
"""
Extract a clean list of observed substitutions from a labeled Auspice JSON tree.

For each branch (parent -> child), reconstruct the parent's in-frame ORF and emit one record
per observed single-nucleotide point substitution: the parent sequence, the substitution in
both nucleotide and amino-acid coordinates, its alignment column, whether it is synonymous, and
branch context. One record = one parent + one substitution.

Candidates are NOT stored: the 3L single-nucleotide moves of the parent are a deterministic
function of ``orf_nt`` and are regenerated downstream. Observed nonsense substitutions (a fixed
premature stop) are dropped, so a stored ``role`` is only ever synonymous / nonsynonymous.

Output is a zstd-compressed JSONL file (``substitutions.jsonl.zst``): the records are extremely
repetitive (the parent ORF repeats across every one of its substitutions), so zstd shrinks them
~80-130x. Read with ``zstd -dc substitutions.jsonl.zst`` or ``zstandard.open(path)``.

Record schema (substitutions-record/1), one JSON object per line (decompressed)::

    {"orf_nt": "<parent ungapped ORF nucleotides, length 3L>",
     "orf_aa": "<its translation, length L>",
     "sub_nt": "C7A",             # 1-based position in orf_nt
     "sub_aa": "P3T",             # 1-based position in orf_aa; alt == ref if synonymous
     "sub_aa_aln_pos": 4,         # 1-based aa-alignment column of the substituted residue
     "role": "nonsynonymous",     # or "synonymous"
     "parent_id": "<node_id>", "child_id": "<node_id>",
     "n_branch_subs": 2, "terminal": false,
     "split": "train", "group": "<tag>", "child_date": <year or null>}

The input is the labeled results/{analysis}/auspice.json: it carries branch mutations, the
``train_test`` split, a root sequence, and optional dates, and is self-contained. The tree is
reconstructed in a single iterative walk with one running sequence (apply on descent, undo on
ascent) -- the same walk scripts/build_meta.py uses, which handles the multi-million-node
UShER trees. The ORF window differs by source: UShER trees are already in gene coordinates
(no trim); Nextstrain trees are full-length, so --trim-begin/--trim-end slice the CDS out.

Ported from contour/scripts/build_card_substitutions.py (parent_orf_and_map / branch mapping),
dropping the stored candidate arrays and the contour/trellis dependencies.
"""

import argparse
import json

import zstandard as zstd

from genetic_code import codon_aa, translate
from provenance import node_id

ACGT = frozenset("ACGT")
# Which drop categories the accounting tracks (all expected in normal data except ref_mismatch).
DROP_KEYS = ("out_of_window", "indel", "unmapped", "ref_mismatch", "nonsense_obs")


def parent_orf_and_map(window):
    """``(orf_nt, orf_aa, codon_map)`` for a frame-0 window, or ``None`` if unscoreable.

    ``orf_nt`` is the ungapped ORF (all-ACGT codons of ``window`` concatenated, one terminal stop
    stripped). ``codon_map`` maps a window codon index ``c`` -> ungapped residue index ``k`` (kept
    codons only), used both to place a windowed substitution onto an ORF nucleotide and to recover
    its alignment column. An internal stop, or no ACGT codons, makes the parent unscoreable.
    """
    codon_map = {}
    orf = []
    k = 0
    for c in range(len(window) // 3):
        codon = window[3 * c:3 * c + 3]
        if codon[0] in ACGT and codon[1] in ACGT and codon[2] in ACGT:
            codon_map[c] = k
            orf.append((c, codon))
            k += 1
    if not orf:
        return None
    if codon_aa(orf[-1][1]) == "*":                 # strip one terminal stop
        c_last, _ = orf.pop()
        del codon_map[c_last]
    orf_nt = "".join(codon for _c, codon in orf)
    orf_aa = translate(orf_nt)
    if "*" in orf_aa:                               # internal stop -> unscoreable
        return None
    return orf_nt, orf_aa, codon_map


def branch_substitutions(orf, muts, lo, wlen, stats):
    """Observed point substitutions on one branch, as partial records (missing branch-level fields).

    ``orf`` is ``(orf_nt, orf_aa, codon_map)``. ``muts`` are the child's ``branch_attrs`` nuc tokens
    ``"<ref><1-based full pos><alt>"``; ``lo``/``wlen`` are the 0-based full-coordinate offset and
    length of the ORF window. Each token is mapped into the window, then onto an ORF nucleotide;
    indels, out-of-window positions, gap/stripped-stop codons, reference mismatches and observed
    nonsense are dropped with accounting. Several substitutions in one codon are each a
    single-nucleotide move off the parent.
    """
    orf_nt, orf_aa, codon_map = orf
    out = []
    for tok in muts:
        ref_b, alt_b = tok[0], tok[-1]
        if ref_b not in ACGT or alt_b not in ACGT:         # indel ('C742-') / ambiguous ('N')
            stats["drop_indel"] += 1
            continue
        ap = int(tok[1:-1]) - 1 - lo                       # 0-based position within the window
        if ap < 0 or ap >= wlen:                           # substitution outside the ORF window
            stats["drop_out_of_window"] += 1
            continue
        c, p = ap // 3, ap % 3
        k = codon_map.get(c)
        if k is None:                                      # parent gap-codon or stripped terminal stop
            stats["drop_unmapped"] += 1
            continue
        onuc = 3 * k + p
        if orf_nt[onuc] != ref_b:                          # tree inconsistency -- never invent
            stats["drop_ref_mismatch"] += 1
            continue
        codon = orf_nt[3 * k:3 * k + 3]
        alt_codon = codon[:p] + alt_b + codon[p + 1:]
        ref_aa, alt_aa = orf_aa[k], codon_aa(alt_codon)
        if alt_aa == "*":                                  # observed nonsense: dropped
            stats["drop_nonsense_obs"] += 1
            continue
        out.append({
            "sub_nt": f"{ref_b}{onuc + 1}{alt_b}",
            "sub_aa": f"{ref_aa}{k + 1}{alt_aa}",
            "sub_aa_aln_pos": c + 1,
            "role": "synonymous" if alt_aa == ref_aa else "nonsynonymous",
        })
    return out


def build_substitutions(auspice, analysis, group=None, max_subs=10,
                        trim_begin=None, trim_end=None):
    """Walk a labeled Auspice JSON dict and yield (records, stats).

    One running sequence is reconstructed down the tree; each parent's ORF is built once and reused
    for all its child branches. The window is ``[trim_begin, trim_end]`` (1-based inclusive) or the
    whole root sequence when unset. Tip dereplication now happens upstream in prune_tree (a
    tree-structure cap), so the branch set here matches auspice.json exactly.
    """
    group = group or analysis
    root_seq = (auspice.get("root_sequence") or {}).get("nuc")
    if not root_seq:
        raise ValueError(f"{analysis}: no root_sequence.nuc in auspice JSON")
    buf = list(root_seq.upper())
    lo = (trim_begin - 1) if trim_begin else 0
    hi = trim_end if trim_end else len(buf)
    wlen = hi - lo
    if wlen % 3:
        raise ValueError(f"{analysis}: ORF window length {wlen} is not a multiple of 3")

    def parent_orf():
        return parent_orf_and_map("".join(buf[lo:hi]))

    stats = {"branches": 0, "records": 0, "train": 0, "test": 0, "nonsynonymous": 0,
             "synonymous": 0, "parent_unscoreable": 0, "no_sub": 0, "drop_maxsubs": 0,
             "no_label": 0, **{f"drop_{k}": 0 for k in DROP_KEYS}}
    records = []

    root = auspice["tree"]
    # Stack entries: ("descend", node, parent_name, parent_orf, is_root) or ("ascend", undo).
    stack = [("descend", root, None, None, True)]
    while stack:
        kind, *payload = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload[0]):
                buf[site] = old
            continue
        node, parent_name, porf, is_root = payload
        muts = node.get("branch_attrs", {}).get("mutations", {}).get("nuc", [])

        if not is_root:
            stats["branches"] += 1
            if porf is None:
                stats["parent_unscoreable"] += 1
            else:
                obs = branch_substitutions(porf, muts, lo, wlen, stats)
                if not obs:
                    stats["no_sub"] += 1
                elif len(obs) > max_subs:                  # drop the saturated / long-branch tail whole
                    stats["drop_maxsubs"] += 1
                else:
                    split = node.get("node_attrs", {}).get("train_test", {}).get("value")
                    if split not in ("train", "test"):
                        stats["no_label"] += 1
                    else:
                        terminal = not node.get("children")
                        date = node.get("node_attrs", {}).get("num_date", {}).get("value")
                        base = {
                            "parent_id": node_id(analysis, parent_name),
                            "child_id": node_id(analysis, node["name"]),
                            "n_branch_subs": len(obs), "terminal": terminal,
                            "split": split, "group": group, "child_date": date,
                        }
                        for sub in obs:
                            records.append({"orf_nt": porf[0], "orf_aa": porf[1], **sub, **base})
                            stats["records"] += 1
                            stats[split] += 1
                            stats[sub["role"]] += 1

        # Only internal nodes need their sequence materialized (to be the parent of their children);
        # a leaf's own branch was already scored above, so it needs no apply/undo.
        children = node.get("children") or []
        if children:
            undo = []
            if not is_root:                                # root keeps the root sequence
                for m in muts:
                    site = int(m[1:-1]) - 1
                    undo.append((site, buf[site]))
                    buf[site] = m[-1].upper()
            stack.append(("ascend", undo))
            child_orf = parent_orf()                       # this node's ORF, reused by all its children
            for child in reversed(children):
                stack.append(("descend", child, node["name"], child_orf, False))

    return records, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auspice", required=True, help="Labeled results/{analysis}/auspice.json")
    ap.add_argument("--analysis", required=True, help="Analysis name (namespaces node_id; default group)")
    ap.add_argument("--group", default=None, help="Group tag written into every record (default: analysis)")
    ap.add_argument("--max-subs", type=int, default=10,
                    help="Drop branches with more than this many in-ORF point substitutions (default 10)")
    ap.add_argument("--trim-begin", type=int, default=None, help="ORF window start (1-based, inclusive)")
    ap.add_argument("--trim-end", type=int, default=None, help="ORF window end (1-based, inclusive)")
    ap.add_argument("--output", required=True, help="Output substitutions.jsonl.zst (zstd-compressed)")
    ap.add_argument("--level", type=int, default=10, help="zstd compression level (default 10)")
    ap.add_argument("--stats", default=None, help="Optional path to write the accounting as JSON")
    args = ap.parse_args()

    with open(args.auspice) as f:
        auspice = json.load(f)
    records, stats = build_substitutions(auspice, args.analysis, args.group, args.max_subs,
                                         args.trim_begin, args.trim_end)
    # Stream the records straight into a zstd frame so the (large, highly repetitive) raw JSONL is
    # never written to disk. Single-threaded for byte-deterministic output (stable sha for uploads).
    cctx = zstd.ZstdCompressor(level=args.level)
    with open(args.output, "wb") as fh, cctx.stream_writer(fh) as z:
        for rec in records:
            z.write((json.dumps(rec) + "\n").encode())
    if args.stats:
        with open(args.stats, "w") as f:
            json.dump(stats, f, indent=2)
    s = stats
    emitting = s["branches"] - s["no_sub"] - s["drop_maxsubs"] - s["parent_unscoreable"] - s["no_label"]
    print(f"{args.analysis}: {s['records']} substitutions from {s['branches']} branches "
          f"-> {args.output}")
    print(f"  {'split:':14}{s['train']} train, {s['test']} test")
    print(f"  {'consequence:':14}{s['nonsynonymous']} nonsynonymous, {s['synonymous']} synonymous")
    print(f"  {'branches:':14}{emitting} with substitutions, {s['no_sub']} with none, "
          f"{s['drop_maxsubs']} over max-subs ({args.max_subs}), "
          f"{s['parent_unscoreable']} unscoreable parent, {s['no_label']} unlabeled")
    print(f"  {'dropped subs:':14}{s['drop_out_of_window']} outside ORF window, "
          f"{s['drop_indel']} indel/ambiguous, {s['drop_unmapped']} in a gap codon, "
          f"{s['drop_ref_mismatch']} reference mismatch, {s['drop_nonsense_obs']} observed nonsense")
    if s["drop_ref_mismatch"]:
        print(f"  WARNING: the {s['drop_ref_mismatch']} reference mismatches mean this tree's mutations "
              f"are internally inconsistent (the ref base disagrees with the reconstructed parent)")


if __name__ == "__main__":
    main()
