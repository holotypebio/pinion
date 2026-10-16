#!/usr/bin/env python3
"""Give an Auspice v2 tree's colorings the shared figure palette (scripts/palette.py), so the tree matches the figures.

Usage:
    color_auspice.py --auspice <tree.json> --out <tree.json> [--tree-order KEY ...] [--diverging KEY ...]

Writes ``meta.colorings[].scale`` only (honored by upstream Auspice / ``nextstrain view`` / auspice.us):
  * known categorical colorings, wherever present:
      clade       CLADE_COLORS (the figures' clades; any other clade takes the figures' "Other" grey)
      pathway     PATHWAY_COLORS (C3 blue-grey, C3-C4 yellow, C4 red, CAM green)
      train_test  train = the primary blue, test = the held-out yellow (as in fig:evaluation)
  * ``--tree-order KEY``: a large categorical (e.g. taxonomic order) sampled along the whole palette path in tree
    order, as the palette advises, so adjacent categories in the drawn tree get adjacent hues. Each value sits at
    the median pre-order rank of its tips (the JSON child order, which Auspice draws), robust to stray tips.
  * ``--diverging KEY``: a continuous coloring on the palette's blue <-> red ramp in its own orientation, symmetric
    about 0 (low / negative blue, high / positive red), saturating at the 99th percentile of |value| and clamped beyond it: Auspice interpolates its
    anchors without clamping, so extra anchors at the data min / max repeat the end colors.

Values absent from the tree get no scale entry. Stdlib only; laptop-runnable; safe to run in place (--out = --auspice).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys

from palette import CLADE_COLORS, DIVERGING_BLUE_RED, GRAY, PATHWAY_COLORS, ROLE, categorical_dense

# coloring key -> (value -> color, color for values not in the map)
KNOWN = {
    "clade": (CLADE_COLORS, CLADE_COLORS["other"]),
    "pathway": (PATHWAY_COLORS, GRAY["gray"]),
    "train_test": ({"train": ROLE["primary"], "test": ROLE["heldout"]}, GRAY["gray"]),
}
DIVERGING = DIVERGING_BLUE_RED         # the palette's orientation: low (blue) -> high (red)


def walk(tree, keys):
    """Pre-order over the drawn child order: per key, the categorical values' tip ranks and the numeric values."""
    ranks = {k: collections.defaultdict(list) for k in keys}
    nums = {k: [] for k in keys}
    tip = 0
    stack = [tree["tree"]]
    while stack:
        node = stack.pop()
        kids = node.get("children") or []
        attrs = node.get("node_attrs") or {}
        for k in keys:
            v = (attrs.get(k) or {}).get("value")
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                nums[k].append(float(v))
            else:
                ranks[k][v].append(tip)
        if not kids:
            tip += 1
        stack.extend(reversed(kids))
    return ranks, nums


def known_scale(key, present):
    mapping, fallback = KNOWN[key]
    order = [v for v in mapping if v in present] + sorted(v for v in present if v not in mapping)
    return [[v, mapping.get(v, fallback)] for v in order]


def tree_order_scale(ranks):
    order = sorted(ranks, key=lambda v: (statistics.median(ranks[v]), v))
    return [[v, c] for v, c in zip(order, categorical_dense(len(order)))]


def diverging_scale(values):
    a = sorted(abs(v) for v in values)
    m = round(a[int(0.99 * (len(a) - 1))], 2)
    lo, hi = min(values), max(values)
    stops = [[round(-m + 2 * m * k / (len(DIVERGING) - 1), 2), c] for k, c in enumerate(DIVERGING)]
    if lo < -m:
        stops.insert(0, [round(lo - 0.005, 2), DIVERGING[0]])
    if hi > m:
        stops.append([round(hi + 0.005, 2), DIVERGING[-1]])
    assert all(a[0] < b[0] for a, b in zip(stops, stops[1:])), stops
    return stops, m, lo, hi


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auspice", required=True, help="tree to color")
    ap.add_argument("--out", required=True, help="output tree (may be the same path)")
    ap.add_argument("--tree-order", nargs="*", default=[], metavar="KEY",
                    help="categorical colorings sampled along the palette path in tree order (e.g. order)")
    ap.add_argument("--diverging", nargs="*", default=[], metavar="KEY",
                    help="continuous colorings on the blue <-> red ramp about 0 (e.g. cumulative_fitness)")
    args = ap.parse_args(argv)

    with open(args.auspice) as fh:
        tree = json.load(fh)
    colorings = {c.get("key"): c for c in tree.get("meta", {}).get("colorings", [])}
    keys = [k for k in [*KNOWN, *args.tree_order, *args.diverging] if k in colorings]
    for k in [*args.tree_order, *args.diverging]:
        if k not in colorings:
            print(f"color_auspice: no coloring {k!r}; skipped", flush=True)
    ranks, nums = walk(tree, keys)

    for k in keys:
        if k in args.diverging:
            if not nums[k]:
                continue
            scale, m, lo, hi = diverging_scale(nums[k])
            note = f"{len(nums[k])} values in [{lo:.4g}, {hi:.4g}], saturating at ±{m:g} (p99 |value|)"
        elif k in args.tree_order:
            scale = tree_order_scale(ranks[k])
            note = f"{len(scale)} values in tree order along the palette path"
        else:
            scale = known_scale(k, ranks[k])
            note = ", ".join(f"{v} {c}" for v, c in scale)
        if scale:
            colorings[k]["scale"] = scale
            print(f"{k}: {note}", flush=True)

    with open(args.out, "w") as fh:
        json.dump(tree, fh)
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
