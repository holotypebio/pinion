#!/usr/bin/env python3
"""Relabel the `group` field of JSONL substitution records (stdin -> stdout).

Usage:
    relabel_group.py <group>

Reads one JSON object per line from stdin, sets record["group"] = <group>, and writes it back to stdout. A record
that already carries <group> is written back unchanged, byte for byte (re-serializing it would change its bytes).
Used by the model stage's pool rule (model/model.smk) to put a protein's source corpora on one shared group tag,
so the pool trains under a single shared kappa (n_groups=1). Stdlib only; streams line-by-line.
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
        if rec.get("group") == group:
            out.write(line + "\n")
            continue
        rec["group"] = group
        out.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
