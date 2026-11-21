#!/usr/bin/env python3
"""Verify a fetched asset against the corpus pin (trust-on-first-use).

Usage:
    verify_pin.py [--record | --strict] <pin.yaml> <asset-name> <file>

Computes the sha256 and byte size of <file> and compares them to the pin entry
`assets[<asset-name>]`. If the pin entry is still a placeholder (first fetch), or `--record` is given,
the computed values are recorded back into the pin in place (comments preserved) and the script exits 0
(pass --record when an artifact is intentionally regenerated, e.g. retrained model weights). Otherwise a
mismatch exits non-zero so the rule fails loudly.

--strict never records: a placeholder pin is an error, and the byte size must match too. Use it where the
pin is the reference a rebuild must reproduce (the substitutions prep gate).

Depends only on the standard library + PyYAML.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

import yaml

_PLACEHOLDER_SHA = {"", "<recorded on first fetch>"}


def sha256_and_size(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def is_unset(sha) -> bool:
    return not isinstance(sha, str) or sha in _PLACEHOLDER_SHA


def record(pin_path: str, asset: str, sha: str, size: int) -> None:
    """Write sha256/bytes into the pin for <asset>, editing only those two lines (keeps comments)."""
    with open(pin_path) as fh:
        lines = fh.readlines()
    in_asset = False
    wrote_sha = wrote_bytes = False
    for i, line in enumerate(lines):
        m = re.match(r"^  (\S+):\s*$", line)  # a 2-space-indented asset header, e.g. "  corpus:"
        if m:
            in_asset = m.group(1) == asset
            continue
        if in_asset and re.match(r"^    sha256:", line):
            lines[i] = f'    sha256: "{sha}"\n'
            wrote_sha = True
        elif in_asset and re.match(r"^    bytes:", line):
            lines[i] = f"    bytes: {size}\n"
            wrote_bytes = True
    if not (wrote_sha and wrote_bytes):
        sys.exit(f"verify_pin: could not locate sha256/bytes lines for asset '{asset}' in {pin_path}")
    with open(pin_path, "w") as fh:
        fh.writelines(lines)


def main(argv: list[str]) -> int:
    force = "--record" in argv
    strict = "--strict" in argv
    argv = [a for a in argv if a not in ("--record", "--strict")]
    if len(argv) != 3 or (force and strict):
        sys.exit(__doc__)
    pin_path, asset, file_path = argv

    with open(pin_path) as fh:
        pin = yaml.safe_load(fh)
    try:
        entry = pin["assets"][asset]
    except (KeyError, TypeError):
        sys.exit(f"verify_pin: no asset '{asset}' in {pin_path}")

    sha, size = sha256_and_size(file_path)
    name = os.path.basename(file_path)

    if strict:
        if is_unset(entry.get("sha256")):
            sys.exit(f"verify_pin: {asset} has no pinned sha256 in {pin_path} (--strict never records)")
        if entry.get("bytes") is not None and entry["bytes"] != size:
            sys.exit(
                f"verify_pin: byte size MISMATCH for {asset} ({name})\n"
                f"  pinned:   {entry['bytes']}\n"
                f"  computed: {size}"
            )
    elif force or is_unset(entry.get("sha256")):
        record(pin_path, asset, sha, size)
        print(f"verify_pin: recorded {asset} {name} sha256={sha} bytes={size}")
        return 0

    if entry["sha256"] != sha:
        sys.exit(
            f"verify_pin: sha256 MISMATCH for {asset} ({name})\n"
            f"  pinned:   {entry['sha256']}\n"
            f"  computed: {sha}"
        )
    print(f"verify_pin: OK {asset} {name} sha256={sha} bytes={size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
