#!/usr/bin/env python3
"""Content digests for the trellis/ derived data, recorded on first build and verified afterwards.

Usage:
    pin_derived.py <pin file> <root> <relpath>...

Byte hashes are not reproducible here (``.npz`` zip members carry timestamps; ``.zst`` frames depend on the
zstd library), so each file is digested by CONTENT: ``.zst`` -> sha256 of the decompressed bytes; ``.npz`` ->
sha256 over its arrays (sorted keys, dtype, shape, bytes); anything else -> sha256 of the bytes. A missing
pin file is written (trust-on-first-use); otherwise every listed path must match its pinned digest.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix == ".zst":
        import zstandard as zstd
        with open(path, "rb") as fh:
            r = zstd.ZstdDecompressor().stream_reader(fh)
            for chunk in iter(lambda: r.read(1 << 20), b""):
                h.update(chunk)
    elif path.suffix == ".npz":
        import numpy as np
        z = np.load(path)
        for k in sorted(z.files):
            a = z[k]
            h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode())
            h.update(np.ascontiguousarray(a).tobytes())
    else:
        h.update(path.read_bytes())
    return h.hexdigest()


def main():
    pin, root, rels = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    got = {r: digest(root / r) for r in rels}
    if not pin.exists():
        pin.write_text("".join(f"{d}  {r}\n" for r, d in sorted(got.items())))
        print(f"recorded {len(got)} derived digests -> {pin}")
        return
    want = dict(reversed(line.split(None, 1)) for line in pin.read_text().splitlines() if line.strip())
    want = {k.strip(): v for k, v in want.items()}
    bad = [r for r in rels if want.get(r) != got[r]]
    if bad:
        sys.exit(f"pin_derived: {len(bad)} file(s) differ from {pin}: {bad}")
    print(f"verified {len(got)} derived files against {pin}")


if __name__ == "__main__":
    main()
