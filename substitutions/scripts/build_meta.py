#!/usr/bin/env python3
"""
Write results/{analysis}/meta.json: how one labeled Auspice JSON was built, and what it holds.

One small record per analysis, uploaded next to its auspice.json, replaces a shared
summary file (a partial workflow run could leave that out of date).
scripts/summarize_substitutions.py sweeps these into a top-level summary.

Schema (substitutions-meta/1):
  analysis
  source:   type (nextstrain | local | usher), url, tree_updated (the source JSON's
            meta.updated), sha256 + bytes of the downloaded source file
  build:    git_commit, dirty, built_at (UTC)
  settings: the prune / train-test split / trim / cds settings the rules used
  tree:     node and tip counts before and after pruning, train/test node and tip counts,
            root_sequence lengths, genome_annotations keys, nuc mutation counts, and
            nuc_ref_mismatches (mutations whose ref disagrees with the reconstructed parent)
  substitutions:  build_substitutions accounting (records, train/test, nonsyn/syn, drops), when present
  reroot:   what reroot_tree did (method, root edge, basal/crown/misplaced tips, flipped edges), when present
  outputs:  sha256 + bytes of auspice.json (and substitutions.jsonl.zst, when present)
"""

import argparse
import datetime
import hashlib
import json
import os

from build_info import git_state

SCHEMA = "substitutions-meta/1"


def file_digest(path):
    """sha256 and size of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": os.path.getsize(path)}


def count_nodes(tree):
    """(nodes, tips) of an Auspice tree dict, iteratively."""
    nodes = tips = 0
    stack = [tree]
    while stack:
        node = stack.pop()
        nodes += 1
        children = node.get("children", [])
        if not children:
            tips += 1
        stack.extend(children)
    return nodes, tips


def tree_stats(auspice):
    """Counts over a labeled Auspice JSON (tree + root_sequence + meta)."""
    root_seq = (auspice.get("root_sequence") or {}).get("nuc")
    buf = list(root_seq.upper()) if root_seq else None
    stats = {"nodes": 0, "tips": 0, "train_nodes": 0, "test_nodes": 0, "train_tips": 0,
             "test_tips": 0, "branches_with_nuc_mutations": 0, "nuc_mutations": 0,
             "nuc_ref_mismatches": 0 if buf is not None else None}
    # One running sequence, applied on descent and undone on ascent (as in branches.py).
    stack = [("descend", auspice["tree"], True)]
    while stack:
        kind, payload, is_root = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload):
                buf[site] = old
            continue
        node = payload
        children = node.get("children", [])
        label = node.get("node_attrs", {}).get("train_test", {}).get("value")
        stats["nodes"] += 1
        if label in ("train", "test"):
            stats[f"{label}_nodes"] += 1
        if not children:
            stats["tips"] += 1
            if label in ("train", "test"):
                stats[f"{label}_tips"] += 1
        muts = node.get("branch_attrs", {}).get("mutations", {}).get("nuc", [])
        if muts:
            stats["branches_with_nuc_mutations"] += 1
            stats["nuc_mutations"] += len(muts)
        undo = []
        if buf is not None and not is_root:
            for m in muts:
                site = int(m[1:-1]) - 1
                if buf[site] != m[0].upper():
                    stats["nuc_ref_mismatches"] += 1
                undo.append((site, buf[site]))
                buf[site] = m[-1].upper()
        stack.append(("ascend", undo, False))
        for child in reversed(children):
            stack.append(("descend", child, False))
    stats["root_sequence"] = {k: len(v) for k, v in (auspice.get("root_sequence") or {}).items()}
    stats["genome_annotations"] = sorted((auspice.get("meta") or {}).get("genome_annotations") or {})
    return stats


def build_meta(analysis, auspice_path, unpruned_path, source_path, source_type, source_url,
               settings, substitutions_path=None, substitutions_stats_path=None, built_at=None,
               reroot_path=None):
    # Load one tree at a time: these can be several GB in memory.
    with open(unpruned_path) as f:
        unpruned = json.load(f)
    tree_updated = (unpruned.get("meta") or {}).get("updated")
    pre_nodes, pre_tips = count_nodes(unpruned["tree"])
    del unpruned

    with open(auspice_path) as f:
        auspice = json.load(f)
    tree = tree_stats(auspice)
    del auspice
    tree = {"unpruned_nodes": pre_nodes, "unpruned_tips": pre_tips, **tree}

    commit, dirty = git_state()
    outputs = {"auspice.json": file_digest(auspice_path)}
    meta = {
        "schema": SCHEMA,
        "analysis": analysis,
        "source": {"type": source_type, "url": source_url, "tree_updated": tree_updated,
                   **file_digest(source_path)},
        "build": {"git_commit": commit, "dirty": dirty,
                  "built_at": built_at or datetime.datetime.now(datetime.timezone.utc)
                  .strftime("%Y-%m-%dT%H:%M:%SZ")},
        "settings": settings,
        "tree": tree,
        "outputs": outputs,
    }
    if substitutions_path:
        outputs[os.path.basename(substitutions_path)] = file_digest(substitutions_path)
    if substitutions_stats_path:
        with open(substitutions_stats_path) as f:
            meta["substitutions"] = json.load(f)
    if reroot_path:
        with open(reroot_path) as f:
            meta["reroot"] = json.load(f)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--auspice", required=True, help="Labeled results/{analysis}/auspice.json")
    parser.add_argument("--unpruned", required=True,
                        help="data/{analysis}/auspice_unpruned.json (before pruning)")
    parser.add_argument("--source", required=True,
                        help="Downloaded source file to fingerprint (auspice_unpruned.json, or tree.pb.gz for UShER)")
    parser.add_argument("--source-type", required=True, choices=["nextstrain", "local", "usher"])
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--settings", required=True, help="JSON object of the settings the rules used")
    parser.add_argument("--substitutions", default=None,
                        help="results/{analysis}/substitutions.jsonl.zst to fingerprint")
    parser.add_argument("--substitutions-stats", default=None,
                        help="substitutions.stats.json whose accounting becomes meta.substitutions")
    parser.add_argument("--reroot", default=None,
                        help="data/{analysis}/reroot.json (reroot_tree's record) that becomes meta.reroot")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    meta = build_meta(args.analysis, args.auspice, args.unpruned, args.source, args.source_type,
                      args.source_url, json.loads(args.settings),
                      args.substitutions, args.substitutions_stats, reroot_path=args.reroot)
    with open(args.output, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    t = meta["tree"]
    print(f"{args.analysis}: {t['nodes']} nodes ({t['train_nodes']} train / {t['test_nodes']} test), "
          f"git {meta['build']['git_commit']}{' (dirty)' if meta['build']['dirty'] else ''}")
    if t["nuc_ref_mismatches"]:
        print(f"WARNING: {t['nuc_ref_mismatches']} nuc mutations disagree with the reconstructed parent base")


if __name__ == "__main__":
    main()
