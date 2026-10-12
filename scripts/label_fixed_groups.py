#!/usr/bin/env python3
"""Label each fixed (observed nonsynonymous) substitution of an eval bundle's DFE by a tree attribute.

manifold's ``eval.card.dfe`` writes ``dfe.json["foreground"]`` (fixed nonsyn γ) in corpus FILE ORDER, keeping only
records whose observed move is nonsynonymous. So foreground γ *i* is the *i*-th ``role == "nonsynonymous"`` record of
the corpus, and that record's ``child_id`` is the Auspice ``node_id`` of the branch's descendant node. This script
labels every foreground γ by an attribute of that child node (e.g. ``clade``) collapsed to two groups — a focal value
vs everything else — so the figure can split the fixed DFE (scripts/build_fitness_effects_data.py --fixed-groups).

The record-order assumption is checked, not trusted: the corpus's per-record ``n_branch_subs`` and ``terminal`` must
match ``dfe.json``'s ``foreground_nsub`` / ``foreground_terminal`` exactly, or the script exits non-zero.

    label_fixed_groups.py --corpus substitutions.jsonl.zst --auspice auspice.json --dfe dfe.json \
        --attr clade --focal angiosperms --focal-label angiosperms --other-label "other green plants" \
        --exclude unassigned --out fixed_groups.json

Output: ``{attr, focal, groups:[{key,label}], codes, n_by_group, excluded}`` where ``codes`` holds one character per
foreground γ: "f" focal, "o" other, "x" excluded (attribute value in --exclude, or child node not in the tree).
Stdlib + zstandard.
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys

import zstandard as zstd


def _value(a):
    return a.get("value") if isinstance(a, dict) else a


def node_attr(auspice: dict, attr: str) -> dict:
    """node_id -> value of `attr` for every node of the tree (tips and internal nodes)."""
    out = {}
    stack = [auspice["tree"]]
    while stack:
        n = stack.pop()
        na = n.get("node_attrs", {})
        nid = _value(na.get("node_id"))
        if nid is not None:
            out[nid] = _value(na.get(attr))
        stack.extend(n.get("children") or [])
    return out


def nonsyn_records(corpus: str):
    with open(corpus, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for line in text:
            if line.strip():
                r = json.loads(line)
                if r["role"] == "nonsynonymous":
                    yield r


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--auspice", required=True)
    ap.add_argument("--dfe", required=True, help="the bundle's dfe.json (for the alignment check)")
    ap.add_argument("--attr", default="clade")
    ap.add_argument("--focal", required=True, help="attribute value of the focal group")
    ap.add_argument("--focal-label", default=None)
    ap.add_argument("--other-label", default="other")
    ap.add_argument("--exclude", nargs="*", default=[], help="attribute values left out of both groups")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dfe = json.loads(pathlib.Path(args.dfe).read_text())
    with open(args.auspice) as fh:
        attr = node_attr(json.load(fh), args.attr)

    recs = list(nonsyn_records(args.corpus))
    n_fg = len(dfe["foreground"])
    if len(recs) != n_fg:
        sys.exit(f"label_fixed_groups: {len(recs)} nonsynonymous records != {n_fg} foreground γ in {args.dfe}")
    if ([r["n_branch_subs"] for r in recs] != dfe["foreground_nsub"]
            or [int(r["terminal"]) for r in recs] != [int(x) for x in dfe["foreground_terminal"]]):
        sys.exit("label_fixed_groups: corpus nonsynonymous records are not aligned with dfe.json's foreground "
                 "(n_branch_subs / terminal mismatch) — the foreground order assumption no longer holds")

    exclude = set(args.exclude)
    codes, missing = [], 0
    for r in recs:
        v = attr.get(r["child_id"])
        if v is None:
            missing += 1
            codes.append("x")
        elif v in exclude:
            codes.append("x")
        else:
            codes.append("f" if v == args.focal else "o")
    codes = "".join(codes)
    n_by = {"focal": codes.count("f"), "other": codes.count("o")}
    out = {
        "attr": args.attr, "focal": args.focal,
        "groups": [{"key": "focal", "label": args.focal_label or args.focal},
                   {"key": "other", "label": args.other_label}],
        "codes": codes, "n_by_group": n_by,
        "excluded": {"n": codes.count("x"), "values": sorted(exclude), "child_not_in_tree": missing},
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}: {n_fg} foreground γ aligned; {args.focal_label or args.focal}={n_by['focal']} "
          f"{args.other_label}={n_by['other']} excluded={out['excluded']['n']} (not in tree: {missing})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
