#!/usr/bin/env python3
"""Nested, family-balanced training-ligand subsets for the scaling sweep (sweep.yaml exp S).

Usage (repo root; the lists are committed — this script records, and reproduces, how they were drawn):
    python3 trellis/scripts/scaling_ligands.py --manifest <trellis-v2>/parameters.json \
        --pin trellis/source-data/upstream.sha256 --ligands trellis/source-data/ligands.txt \
        --eval-ligands trellis/source-data/eval-ligands.txt --sizes 50,200,476 --seed 0 --out-dir trellis/source-data

Every subset contains every smaller one, half from each family (simple / complex, from the pinned manifest):
- n < 100: a seeded draw of n/2 of each family's eval ligands (n = 50 is the eval core: the derived `core50` draw
  scores held-out clade / trajectory on exactly these landscapes, which every subset trains on);
- n = 100: eval-ligands.txt itself (not written);
- n > 100: the 100 eval ligands plus, per family, the first (n - 100)/2 of one seeded permutation of that family's
  other training ligands.
Writes ligands-n<n>.txt (sorted by ligand id, one key per line, like ligands.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

FAMILIES = ("simple", "complex")


def read_keys(path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="trellis-v2 parameters.json")
    ap.add_argument("--pin", required=True, help="upstream.sha256 (verifies the manifest)")
    ap.add_argument("--ligands", required=True)
    ap.add_argument("--eval-ligands", required=True)
    ap.add_argument("--sizes", required=True, help="comma-separated n (even; 100 = the eval ligands)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    raw = Path(args.manifest).read_bytes()
    want = {ln.split()[1]: ln.split()[0] for ln in Path(args.pin).read_text().splitlines() if ln.strip()}
    got = hashlib.sha256(raw).hexdigest()
    assert want.get("parameters.json") == got, f"parameters.json sha {got} != pinned {want.get('parameters.json')}"
    family = {f"q{e['id']}": e["family"] for e in json.loads(raw)}

    train, evl = read_keys(args.ligands), read_keys(args.eval_ligands)
    assert set(evl) <= set(train), "eval ligands must be training ligands"
    by_id = lambda keys: sorted(keys, key=lambda k: int(k[1:]))  # noqa: E731
    ev = {f: by_id(k for k in evl if family[k] == f) for f in FAMILIES}
    rest = {f: by_id(k for k in train if family[k] == f and k not in set(evl)) for f in FAMILIES}
    ev_perm = {f: random.Random(f"{args.seed}-{f}-eval").sample(ev[f], len(ev[f])) for f in FAMILIES}
    rest_perm = {f: random.Random(f"{args.seed}-{f}-rest").sample(rest[f], len(rest[f])) for f in FAMILIES}

    out = Path(args.out_dir)
    for n in sorted(int(x) for x in args.sizes.split(",")):
        assert n % 2 == 0 and n != len(evl), f"n={n}: must be even and not the eval size"
        half = n // 2
        if n < len(evl):
            keys = [k for f in FAMILIES for k in ev_perm[f][:half]]
            assert all(half <= len(ev[f]) for f in FAMILIES)
        else:
            extra = (n - len(evl)) // 2
            assert all(extra <= len(rest[f]) for f in FAMILIES), f"n={n}: not enough training ligands"
            keys = evl + [k for f in FAMILIES for k in rest_perm[f][:extra]]
        keys = by_id(keys)
        counts = {f: sum(family[k] == f for k in keys) for f in FAMILIES}
        assert len(set(keys)) == n and counts["simple"] == counts["complex"] == half, (n, counts)
        (out / f"ligands-n{n}.txt").write_text("\n".join(keys) + "\n")
        print(f"ligands-n{n}.txt: {n} ligands {counts}")


if __name__ == "__main__":
    main()
