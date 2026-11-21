#!/usr/bin/env python3
"""Upload a gated substitutions prep build to its public S3 prefix (laptop, signed in to AWS).

Usage:
    publish.py --dir <protein>/data/prep/<src> --prefix s3://<bucket>/<protein>/prep/<src> --receipt <file>
               <file> [<file> ...]

Refuses a build whose meta.json records a dirty or unknown git commit, so published provenance always names a
commit. Each file is uploaded with its sha256 as object metadata (x-amz-meta-sha256) and an S3 SHA256 checksum.
A key that already exists is skipped when its recorded sha256 matches and refused when it differs or is
unrecorded: published objects are never overwritten. Pass meta.json last, so it marks a complete upload.
Uses the aws CLI with the caller's credentials; never --no-sign-request.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def remote_sha(bucket: str, key: str) -> str | None:
    """The sha256 recorded on an existing object, "" if it has none, or None if the key doesn't exist."""
    res = subprocess.run(["aws", "s3api", "head-object", "--bucket", bucket, "--key", key, "--output", "json"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        if "Not Found" in res.stderr or "404" in res.stderr:
            return None
        sys.exit(f"publish: head-object s3://{bucket}/{key} failed:\n{res.stderr}")
    return json.loads(res.stdout).get("Metadata", {}).get("sha256", "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", required=True, help="s3://<bucket>/<key prefix>")
    ap.add_argument("--receipt", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    with open(os.path.join(args.dir, "meta.json")) as fh:
        build = json.load(fh).get("build", {})
    if build.get("dirty") is not False or not build.get("git_commit"):
        sys.exit(f"publish: meta.json build is {build}; rebuild from a clean checkout before publishing")

    if not args.prefix.startswith("s3://"):
        sys.exit(f"publish: --prefix must be an s3:// URL, got {args.prefix}")
    bucket, _, key_prefix = args.prefix[len("s3://"):].partition("/")

    lines = []
    for name in args.files:
        path = os.path.join(args.dir, name)
        digest, size = sha256(path), os.path.getsize(path)
        key = f"{key_prefix.rstrip('/')}/{name}"
        url = f"s3://{bucket}/{key}"
        existing = remote_sha(bucket, key)
        if existing is None:
            subprocess.run(["aws", "s3", "cp", path, url, "--metadata", f"sha256={digest}",
                            "--checksum-algorithm", "SHA256", "--only-show-errors"], check=True)
            status = "uploaded"
        elif existing == digest:
            status = "unchanged"
        else:
            sys.exit(f"publish: {url} already exists with sha256 {existing or '(unrecorded)'}, not {digest}; "
                     f"refusing to overwrite a published object")
        print(f"publish: {status} {url} sha256={digest} bytes={size}", flush=True)
        lines.append(f"{url}\t{digest}\t{size}\t{status}")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(args.receipt, "w") as fh:
        fh.write(f"# published {stamp} from git {build['git_commit']}\n" + "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
