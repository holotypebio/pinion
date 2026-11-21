#!/usr/bin/env python3
"""
Extract parent-child relationships from an Auspice JSON tree with Hamming distances.
Creates TSV file with columns: parent, child, hamming, div

Hamming is computed from the tree in one pass with a single running sequence (root
sequence + mutations): per branch, the touched sites inside the optional trim window where
the parent and child bases differ and neither is '-' or 'N'. That is exactly the
gap/N-ignoring distance between the reconstructed parent and child sequences
(alignment.py), without building an alignment.

Train/test labels are added by a separate train_test_split step.
"""

import argparse
import json
import os
import sys

sys.setrecursionlimit(100000)
import Bio.Phylo
from tqdm import tqdm

def json_to_tree(json_dict, root=True):
    """Returns a Bio.Phylo tree corresponding to the given JSON dictionary."""
    # Check for v2 JSON which has combined metadata and tree data
    if root and "meta" in json_dict and "tree" in json_dict:
        json_dict = json_dict["tree"]

    node = Bio.Phylo.Newick.Clade()

    # v1 and v2 JSONs use different keys for strain names
    if "name" in json_dict:
        node.name = json_dict["name"]
    else:
        node.name = json_dict["strain"]

    if "children" in json_dict:
        # Recursively add children to the current node
        node.clades = [json_to_tree(child, root=False) for child in json_dict["children"]]

    # Assign all non-children attributes
    for attr, value in json_dict.items():
        if attr != "children":
            setattr(node, attr, value)

    # Only v1 JSONs support a single `attr` attribute
    if hasattr(node, "attr"):
        node.numdate = node.attr.get("num_date")
        node.branch_length = node.attr.get("div")

        if "translations" in node.attr:
            node.translations = node.attr["translations"]
    elif hasattr(node, "node_attrs"):
        node.branch_length = node.node_attrs.get("div")

    if root:
        node = annotate_parents_for_tree(node)

    return node

def annotate_parents_for_tree(tree):
    """Annotate each node in the given tree with its parent."""
    tree.root.parent = None
    for node in tree.find_clades(order="level"):
        for child in node.clades:
            child.parent = node
    return tree

def load_root_sequence(json_path, auspice_json, gene="nuc"):
    """Root sequence, found the way alignment.py finds it.

    A ``<json>_root-sequence.json`` side file next to the input wins; otherwise
    the JSON's inline ``root_sequence``.
    """
    sidecar = os.path.join(os.path.dirname(json_path),
                           os.path.basename(json_path).replace(".json", "") + "_root-sequence.json")
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            root_seq = json.load(f).get(gene)
        if not root_seq:
            raise ValueError(f"Root sequence for gene '{gene}' not found in {sidecar}")
        return root_seq
    root_seq = auspice_json.get("root_sequence", {}).get(gene)
    if not root_seq:
        raise ValueError(f"No '{gene}' root sequence: expected {sidecar} or an inline root_sequence")
    return root_seq


def branch_hammings(tree, root_seq, trim_begin=None, trim_end=None):
    """Per-branch Hamming distances, walking the tree once with one running sequence.

    Descending into a node applies its nuc mutations to the running (parent) sequence;
    ascending undoes them, as alignment.py's reconstruct_all_sequences does. A branch's
    Hamming distance is the number of sites it touches, inside the optional 1-based
    inclusive trim window, where the parent and child bases differ and neither is '-'
    or 'N'. That is the gap/N-ignoring distance between the reconstructed parent and
    child sequences, without materializing any sequence but the root.

    Also counts mutations whose ref allele disagrees with the running parent base, i.e.
    trees whose mutations are internally inconsistent (these still follow the
    reconstruction: the alt base is applied regardless).

    Returns ({clade: hamming}, ref_mismatches).
    """
    buf = list(root_seq.upper())
    lo = (trim_begin - 1) if trim_begin else 0
    hi = trim_end if trim_end else len(buf)
    hamming_of, mismatches = {}, 0
    stack = [("descend", child) for child in reversed(tree.root.clades)]
    while stack:
        kind, payload = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload):
                buf[site] = old
            continue
        node = payload
        branch_attrs = getattr(node, "branch_attrs", None) or {}
        muts = branch_attrs.get("mutations", {}).get("nuc", [])
        undo, parent_base = [], {}
        for m in muts:
            site = int(m[1:-1]) - 1
            if site not in parent_base:
                parent_base[site] = buf[site]
            if buf[site] != m[0].upper():
                mismatches += 1
            undo.append((site, buf[site]))
            buf[site] = m[-1].upper()
        hamming_of[node] = sum(
            1 for site, p in parent_base.items()
            if lo <= site < hi and p != buf[site] and p not in "-N" and buf[site] not in "-N"
        )
        stack.append(("ascend", undo))
        for child in reversed(node.clades):
            stack.append(("descend", child))
    return hamming_of, mismatches


def extract_branches_with_hamming(tree, root_seq, trim_begin=None, trim_end=None):
    """
    Extract parent-child relationships with Hamming distances and divergence.

    Args:
        tree: Bio.Phylo tree built by json_to_tree (nodes carry branch_attrs/node_attrs)
        root_seq: the root's nucleotide sequence (see load_root_sequence)
        trim_begin, trim_end: optional 1-based inclusive nucleotide window

    Returns:
        (branches, ref_mismatches): branches is a list of (parent, child, hamming, div)
        tuples in postorder, where hamming is from branch_hammings and div is the
        per-branch divergence (child_div - parent_div from node_attrs.div).
    """
    hamming_of, mismatches = branch_hammings(tree, root_seq, trim_begin, trim_end)
    branches = []

    # Get all nodes
    nodes = list(tree.find_clades(order="postorder"))

    for node in tqdm(nodes, desc="Processing nodes"):
        if node.parent is not None:
            child_name = node.name
            parent_name = node.parent.name

            # Per-branch divergence: child_div - parent_div
            child_attrs = getattr(node, 'node_attrs', None) or {}
            parent_attrs = getattr(node.parent, 'node_attrs', None) or {}
            child_div = child_attrs.get("div")
            parent_div = parent_attrs.get("div")
            if child_div is not None and parent_div is not None:
                div = child_div - parent_div
            else:
                div = None

            branches.append((parent_name, child_name, hamming_of[node], div))

    return branches, mismatches

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True,
                       help="Path to the auspice.json file")
    parser.add_argument("--gene", default="nuc",
                       help="Sequence the Hamming distance is over; only 'nuc' is supported")
    parser.add_argument("--trim-begin", type=int, default=None,
                       help="Count only mutations at or after this position (1-indexed, inclusive)")
    parser.add_argument("--trim-end", type=int, default=None,
                       help="Count only mutations at or before this position (1-indexed, inclusive)")
    parser.add_argument("--output", default="branches.tsv",
                       help="Output TSV file")

    args = parser.parse_args()
    if args.gene != "nuc":
        parser.error(f"--gene {args.gene}: branch Hamming is counted from nucleotide mutations only")

    # Load auspice JSON file
    print("Loading tree from JSON...")
    with open(args.json, 'r') as f:
        tree_json = json.load(f)
    tree = json_to_tree(tree_json)
    # Some datasets (e.g. bac120-nt-full) ship an unnamed root; name it so its children's
    # parent_name resolves (and matches label_auspice_json's naming).
    if tree.name is None:
        tree.name = "NODE_0000000"

    # Extract branches with Hamming distances
    print("Extracting branches and computing Hamming distances...")
    root_seq = load_root_sequence(args.json, tree_json)
    branches, mismatches = extract_branches_with_hamming(tree, root_seq, args.trim_begin, args.trim_end)
    if mismatches:
        print(f"WARNING: {mismatches} branch mutations name a ref base the reconstructed parent "
              f"does not have (the tree's mutations are internally inconsistent). Hamming follows "
              f"the reconstructed sequences, as alignment.py would.")

    print(f"Found {len(branches)} total branches")

    # Write output
    print(f"Writing to {args.output}...")
    with open(args.output, 'w') as f:
        # Write header (no train_test - that's added by train_test_split)
        f.write("parent\tchild\thamming\tdiv\n")

        # Write branches
        for parent, child, hamming, div in branches:
            div_str = '' if div is None else str(div)
            f.write(f"{parent}\t{child}\t{hamming}\t{div_str}\n")

    # Print statistics
    if branches:
        hamming_values = [h for _, _, h, _ in branches]
        print(f"\nHamming distance statistics:")
        print(f"  Mean: {sum(hamming_values)/len(hamming_values):.1f}")
        print(f"  Min: {min(hamming_values)}")
        print(f"  Max: {max(hamming_values)}")

        if hamming_values:
            print(f"\nDistance distribution:")
            bins = [0, 1, 5, 10, 20, 50, 100, 200, 500, 1000]
            for i in range(len(bins)-1):
                count = sum(1 for h in hamming_values if bins[i] <= h < bins[i+1])
                if count > 0:
                    pct = 100.0 * count / len(hamming_values)
                    print(f"  [{bins[i]:4d}-{bins[i+1]:4d}): {count:5d} ({pct:5.1f}%)")

if __name__ == "__main__":
    main()