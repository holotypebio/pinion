#!/usr/bin/env python3
"""
Add train/test labels from branches.tsv to Auspice JSON for visualization.

This script reads an Auspice JSON and a branches.tsv file (with train_test column),
and adds the train_test labels to each node in the JSON for visualization in Auspice.
"""

import argparse
import sys
sys.setrecursionlimit(100000)
import json

from provenance import node_id


def load_train_test_labels(branches_path):
    """Load train/test labels from branches.tsv.

    Column order varies: older branches.tsv are
    parent, child, hamming, train_test (4 cols); newer ones (e.g. mammalia
    nt-full) insert a div column: parent, child, hamming, div, train_test.
    Resolve the columns by header name so both formats work.
    """
    labels = {}
    with open(branches_path, 'r') as f:
        header = f.readline().rstrip('\n').split('\t')
        try:
            child_idx = header.index('child')
            tt_idx = header.index('train_test')
        except ValueError:
            # Fall back to legacy positional layout
            child_idx, tt_idx = 1, 3
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) > max(child_idx, tt_idx):
                labels[parts[child_idx]] = parts[tt_idx]
    return labels


def annotate_nodes_train_test(tree_dict, labels):
    """Set node_attrs.train_test.value for all nodes based on labels dict."""
    def traverse(node):
        name = node.get("name")
        if name:
            if "node_attrs" not in node:
                node["node_attrs"] = {}
            # Use label from branches.tsv, default to "train" if not found
            value = labels.get(name, "train")
            node["node_attrs"]["train_test"] = {"value": value}

        for child in node.get("children", []):
            traverse(child)

    traverse(tree_dict)


def annotate_nodes_node_id(tree_dict, analysis):
    """Stamp the opaque provenance id on every node.

    No coloring is added: the value is per-node-unique (useless to color by) but shows in
    the Auspice node-info panel and lets any derived record join back to this node.
    """
    def traverse(node):
        name = node.get("name")
        if name:
            node.setdefault("node_attrs", {})["node_id"] = {"value": node_id(analysis, name)}
        for child in node.get("children", []):
            traverse(child)

    traverse(tree_dict)


def add_train_test_coloring(auspice_json):
    """Add train_test to meta.colorings with categorical scale."""
    if "meta" not in auspice_json:
        auspice_json["meta"] = {}
    if "colorings" not in auspice_json["meta"]:
        auspice_json["meta"]["colorings"] = []

    # Check if train_test coloring already exists
    for coloring in auspice_json["meta"]["colorings"]:
        if coloring.get("key") == "train_test":
            # Update existing
            coloring["title"] = "Train/Test Split"
            coloring["type"] = "categorical"
            coloring["scale"] = [["train", "#4C78A8"], ["test", "#E45756"]]
            return

    # Add new coloring
    train_test_coloring = {
        "key": "train_test",
        "title": "Train/Test Split",
        "type": "categorical",
        "scale": [["train", "#4C78A8"], ["test", "#E45756"]]
    }
    auspice_json["meta"]["colorings"].append(train_test_coloring)


def inline_root_sequence(auspice_json, root_sequence_path):
    """Inline a sidecar root-sequence JSON as top-level ``root_sequence``.

    Some Nextstrain datasets ship the root sequence as a separate
    ``*_root-sequence.json`` sidecar instead of inline. Only ``auspice.json`` is
    uploaded, so without inlining the labeled tree loses its root sequence. An
    existing inline ``root_sequence`` always wins. Returns True if inlined.
    """
    if "root_sequence" in auspice_json:
        return False
    with open(root_sequence_path, 'r') as f:
        auspice_json["root_sequence"] = json.load(f)
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--json", required=True,
        help="Input Auspice JSON file (without train/test labels)"
    )
    parser.add_argument(
        "--branches", required=True,
        help="Input branches.tsv file (with train_test column)"
    )
    parser.add_argument(
        "--output", required=True,
        help="Output Auspice JSON file (with train/test labels)"
    )
    parser.add_argument(
        "--analysis", required=True,
        help="Analysis/dataset name that namespaces node ids (e.g. trellis-18aa-KEVT-phylo)"
    )
    parser.add_argument(
        "--root-sequence",
        help="Optional sidecar root-sequence JSON to inline when --json has no root_sequence"
    )

    args = parser.parse_args()

    # Load train/test labels from branches.tsv
    print(f"Loading train/test labels from {args.branches}...")
    labels = load_train_test_labels(args.branches)
    print(f"  Found labels for {len(labels)} nodes")

    # Count train vs test
    train_count = sum(1 for v in labels.values() if v == "train")
    test_count = sum(1 for v in labels.values() if v == "test")
    print(f"  Train: {train_count}, Test: {test_count}")

    # Load Auspice JSON
    print(f"Loading Auspice JSON from {args.json}...")
    with open(args.json, 'r') as f:
        auspice_data = json.load(f)

    tree_dict = auspice_data.get("tree")
    if not tree_dict:
        raise ValueError("No 'tree' key found in Auspice JSON")

    # Some datasets (e.g. bac120-nt-full) ship an unnamed root; name it so it gets a
    # train_test label + node_id like every other node (consistent with the other scripts).
    if tree_dict.get("name") is None:
        tree_dict["name"] = "NODE_0000000"

    # Annotate nodes with train/test labels
    print("Annotating nodes with train/test labels...")
    annotate_nodes_train_test(tree_dict, labels)

    # Stamp per-node provenance ids (no coloring)
    print("Stamping per-node provenance ids...")
    annotate_nodes_node_id(tree_dict, args.analysis)

    # Add coloring metadata
    add_train_test_coloring(auspice_data)

    if args.root_sequence:
        if inline_root_sequence(auspice_data, args.root_sequence):
            print(f"Inlined root sequence from {args.root_sequence}")
        else:
            print(f"Kept existing inline root_sequence (ignoring {args.root_sequence})")

    # Write output
    print(f"Writing labeled JSON to {args.output}...")
    with open(args.output, 'w') as f:
        json.dump(auspice_data, f, separators=(',', ':'))

    print("Done!")


if __name__ == "__main__":
    main()
