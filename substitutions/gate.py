#!/usr/bin/env python3
"""Check a substitutions prep build against its references; write a receipt only if every check passes.

Usage:
    gate.py --dir <protein>/data/prep/<src> --src <src> --pin <corpus.pin.yaml>
            --digests <protein>/source-data/prep/<src>.sha256 --ref-meta <protein>/source-data/prep/<src>.meta.json
            --receipt <dir>/gate.txt

Checks, in order (the first failure exits non-zero):
  1. the scripts shared with scripts/vendor/ are byte-identical to those copies;
  2. content digests of the input tree, every intermediate and both outputs match the committed list
     (trellis/scripts/pin_derived.py; a .zst is digested by its decompressed content), so a mismatch names
     every file that differs;
  3. meta.json matches the committed reference except for `source` and `build`;
  4. the input tree, labeled tree and corpus match their pins byte for byte (scripts/verify_pin.py --strict).
If 2 passes but 4 fails on the corpus, the data is identical and only the zstd library differs.
"""
from __future__ import annotations

import argparse
import datetime
import filecmp
import hashlib
import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from build_info import git_state  # noqa: E402

# The files a prep build produces, in pipeline order (the input tree first). The digest list covers all of them.
FILES = ["auspice_unpruned.json", "auspice_pruned.json", "auspice_raw.json", "reroot.json", "branches_raw.tsv",
         "branches.tsv", "auspice.json", "substitutions.jsonl.zst", "substitutions.stats.json"]
SHARED = ["build_substitutions.py", "genetic_code.py", "provenance.py"]
# Pin asset prefix -> the build file it pins.
PINNED = {"tree": "auspice_unpruned.json", "auspice": "auspice.json", "corpus": "substitutions.jsonl.zst"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"gate: FAILED at {os.path.basename(cmd[1])} (see its message above)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--dir", "--src", "--pin", "--digests", "--ref-meta", "--receipt"):
        ap.add_argument(flag, required=True)
    args = ap.parse_args()

    # 1. shared scripts
    for name in SHARED:
        ours, vendored = os.path.join(HERE, "scripts", name), os.path.join("scripts", "vendor", name)
        if not filecmp.cmp(ours, vendored, shallow=False):
            sys.exit(f"gate: {ours} differs from {vendored}; the two copies must stay identical")
    print(f"gate: shared scripts identical to scripts/vendor/ ({', '.join(SHARED)})", flush=True)

    # 2. content digests (the list must already exist: pin_derived.py would otherwise record it)
    if not os.path.exists(args.digests):
        sys.exit(f"gate: missing digest list {args.digests}")
    run([sys.executable, "trellis/scripts/pin_derived.py", args.digests, args.dir, *FILES])

    # 3. meta.json
    with open(os.path.join(args.dir, "meta.json")) as fh:
        built = json.load(fh)
    with open(args.ref_meta) as fh:
        reference = json.load(fh)
    build = built.pop("build", None)
    source = built.pop("source", None)
    if built != reference:
        keys = sorted(k for k in set(built) | set(reference) if built.get(k) != reference.get(k))
        sys.exit(f"gate: meta.json differs from {args.ref_meta} in: {keys}")
    print("gate: meta.json matches the reference (source and build excluded)", flush=True)

    # 4. raw bytes against the pin
    for prefix, name in PINNED.items():
        run([sys.executable, "scripts/verify_pin.py", "--strict", args.pin, f"{prefix}_{args.src}",
             os.path.join(args.dir, name)])

    import zstandard
    commit, dirty = git_state()
    receipt = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit,
        "dirty": dirty,
        "meta_build": build,
        "source": source,
        "sha256": {name: sha256(os.path.join(args.dir, name)) for name in PINNED.values()},
        "python": platform.python_version(),
        "zstandard": zstandard.__version__,
        "libzstd": ".".join(map(str, zstandard.ZSTD_VERSION)),
    }
    with open(args.receipt, "w") as fh:
        fh.write(json.dumps(receipt, indent=2) + "\n")
    print(f"gate: PASS -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
