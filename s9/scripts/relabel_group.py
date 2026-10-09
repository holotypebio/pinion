#!/usr/bin/env python3
"""Relabel the `group` field of JSONL substitution records (stdin -> stdout).

Usage:
    relabel_group.py <group>

Reads one JSON object per line from stdin, sets record["group"] = <group>, and writes it back to stdout.
Used by the s9_pool_corpus rule to collapse the per-phylum corpora onto one shared group tag so the pooled
corpus trains under a single shared kappa (n_groups=1). Stdlib only; streams line-by-line.
"""
import json
import sys


def main(argv):
    if len(argv) != 1:
        sys.exit(__doc__)
    group = argv[0]
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        rec["group"] = group
        out.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
