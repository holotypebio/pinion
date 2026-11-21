#!/usr/bin/env python3
"""Check that a per-node log-prob dump (logp.<src>.npz) was made from the weights pinned in model.pin.yaml.

Usage:
    check_logp_weights.py <dump.npz> <model.pin.yaml> <protein>

model_dump_logp records the first 16 hex digits of the weights' sha256 in the dump's `meta` (`ckpt_sha16`). This
compares them with the pinned weights' sha256, so a dump is never published beside weights it did not come from.
Only the small `meta` member is read, not the arrays.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import yaml


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.exit(__doc__)
    dump, pin, protein = argv
    meta = json.loads(str(np.load(dump)["meta"]))
    with open(pin) as fh:
        pinned = yaml.safe_load(fh)["assets"][protein]["sha256"]
    got = meta.get("ckpt_sha16")
    if not got or not pinned.startswith(got):
        sys.exit(f"check_logp_weights: {dump} was dumped from weights {got}..., but {pin} pins {pinned[:16]}...")
    print(f"check_logp_weights: {dump} was dumped from the pinned weights ({got}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
