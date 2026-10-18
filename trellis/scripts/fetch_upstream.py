#!/usr/bin/env python3
"""Fetch the trellis-v2 upstream objects the trellis/ analysis reads, and pin them (trust-on-first-use).

Usage:
    fetch_upstream.py --ligands <ligands.txt> --root <dir> --pin <upstream.sha256> [--jobs 16]
    fetch_upstream.py --split ood_val --root <dir> --pin <upstream-oodval.sha256>

Mirrors ``s3://$S3_BUCKET/trellis-trajectories-v2/`` into ``--root`` for exactly the ligands the analysis
needs, resolved from ``parameters.json``:

- the trained ligands (``ligands.txt``) and the faithful-draw seen ligands (contour's ``default_rng(0)`` pick of
  32 train-split ligands per family): ``<q>-indep/forwards-{train,test}-000.tar.zst`` + ``<q>-phylo/auspice.json``
- every ood_test ligand: ``<q>-indep/forwards-test-000.tar.zst`` (ood ligands have no train shard or tree)

``--split`` instead mirrors only that split's test shards (+ ``parameters.json``) against its own pin: the 15
ood_val ligands, which join the ood_test ligands in the scaling figure's held-out-ligand arm (25 + 25).

Every file's sha256 is checked against ``--pin`` (``shasum -a 256`` format, paths relative to ``--root``). A
missing pin is written on first fetch; afterwards any mismatch, or an unpinned file, fails. Needs the AWS CLI
(``$AWS_CLI``, default ``aws``) with credentials (``source environment_pegasus.sh``).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lattice as lt  # noqa: E402

PREFIX = "trellis-trajectories-v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def needed(man: dict, trained: list, seen: int, heldout: int, seed: int) -> list:
    picks = lt.pick_faithful(man, seen, heldout, seed)
    full = {lt.by_key(man, k).id for k in trained} | {i for f in picks.values() for i in f["seen"]}
    ood = set(lt.manifest_ids(man, split="ood_test"))
    rel = []
    for i in sorted(full):
        lp = man[i]
        rel += [f"{lp.dir_name('indep')}/forwards-train-000.tar.zst", f"{lp.dir_name('indep')}/forwards-test-000.tar.zst",
                f"{lp.dir_name('phylo')}/auspice.json"]
    for i in sorted(ood):
        rel.append(f"{man[i].dir_name('indep')}/forwards-test-000.tar.zst")
    return rel


def needed_split(man: dict, split: str) -> list:
    return [f"{man[i].dir_name('indep')}/forwards-test-000.tar.zst" for i in sorted(lt.manifest_ids(man, split=split))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ligands", help="the trained ligands (default mode)")
    ap.add_argument("--split", help="mirror only this split's test shards (e.g. ood_val)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--pin", required=True, help="committed sha256 list (written on first fetch)")
    ap.add_argument("--seen", type=int, default=32)
    ap.add_argument("--heldout", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    aws = os.environ.get("AWS_CLI", "aws")
    bucket = os.environ.get("S3_BUCKET", "pegasus-training-data")
    root = Path(args.root)

    def cp(rel: str) -> None:
        dest = root / rel
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        subprocess.run([aws, "s3", "cp", "--quiet", f"s3://{bucket}/{PREFIX}/{rel}", str(tmp)], check=True)
        tmp.rename(dest)

    cp("parameters.json")
    man = lt.load_manifest(root / "parameters.json")
    if args.split:
        rel = ["parameters.json"] + needed_split(man, args.split)
    else:
        if not args.ligands:
            ap.error("--ligands is required unless --split is given")
        trained = [l.strip() for l in Path(args.ligands).read_text().split() if l.strip()]
        rel = ["parameters.json"] + needed(man, trained, args.seen, args.heldout, args.seed)
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(cp, rel[1:]))

    got = {r: sha256(root / r) for r in rel}
    pin = Path(args.pin)
    if not pin.exists():
        pin.write_text("".join(f"{h}  {r}\n" for r, h in sorted(got.items())))
        print(f"recorded {len(got)} upstream shas -> {pin}")
        return
    want = {}
    for line in pin.read_text().splitlines():
        h, r = line.split(None, 1)
        want[r.strip()] = h
    bad = sorted(r for r in got if want.get(r) != got[r])
    if bad:
        sys.exit(f"fetch_upstream: {len(bad)} file(s) not matching {pin}: {bad[:5]}")
    print(f"verified {len(got)} upstream files against {pin}")


if __name__ == "__main__":
    main()
