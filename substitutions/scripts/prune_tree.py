#!/usr/bin/env python3
"""Prune small outlier tips/clades hanging off over-long branches from an Auspice JSON tree.

Isolated outliers (misassembly, paralog, contamination) sit on anomalously long branches and inject
spurious large jumps into training trajectories. For each edge parent->child, the per-branch divergence
is ``child.node_attrs.div - parent.node_attrs.div`` (bare cumulative-from-root floats). A child is cut
(its whole subtree removed) when that divergence exceeds ``--max-branch-divergence`` AND the subtree
beyond it has at most ``--max-subtree-tips`` tips. The size guard keeps genuinely large divergent
lineages (likely real biology / paralog families, not misassembly) while still removing the isolated
outliers; small outliers nested inside a kept large clade are still pruned (the walk recurses into it).
Internal nodes left with no surviving children cascade out; single-child nodes are kept; the root is
never removed; ``meta`` and any embedded ``root_sequence`` pass through unchanged.

A second, independent dereplication caps redundant tips: with ``--max-per-parent N`` each parent
keeps at most N of its *leaf* children (chosen deterministically by node name), while every internal
child is always kept -- large internal polytomies are preserved, only bushes of near-identical tips
are thinned. It runs on tree structure (node id), not sequence, so a dropped tip vanishes from the
alignment, branches, split, metadata AND auspice.json together; because every downstream artifact
(incl. substitutions.jsonl) derives from this pruned tree, their branch sets stay consistent.

A third cut catches saturated / misassembled branches that divergence misses: with
``--max-branch-substitution-fraction F`` a branch is cut when its in-ORF point-substitution count
(ACGT->ACGT tokens in ``branch_attrs.mutations.nuc``, indels excluded) divided by the gene length
exceeds F. Gene length is the ungapped root sequence (count of ACGT in ``root_sequence.nuc``), not
the padded alignment width, so the threshold means "fraction of the gene mutated on this branch."
It shares the ``--max-subtree-tips`` size guard with the divergence cut, so it removes isolated bad
tips/small clades without amputating large lineages. Some datasets (e.g. bad gene calls) dump a swarm
of spurious nucleotide differences onto one terminal branch whose corrected ``div`` stays small; this
cut removes them where ``--max-branch-divergence`` cannot.

Applied before alignment/branches, so pruned tips vanish from the alignment, branches, trajectories,
metadata AND the labeled auspice.json alike. With none of ``--max-branch-divergence``,
``--max-per-parent`` or ``--max-branch-substitution-fraction`` the tree is copied through unchanged
(opt-in; global no-op otherwise). Without ``--max-subtree-tips`` there is no size guard (a long branch,
or an over-mutated one, is cut regardless of how large the subtree beyond it is).
"""
import argparse
import json
import os
import sys
import tempfile

sys.setrecursionlimit(1_000_000)  # trees can be deep; matches label_auspice_json.py


def _write_json_atomic(data, path):
    """Write JSON atomically (temp file + fsync, then rename), so an interrupted/killed
    write never leaves a truncated output that a later run treats as complete."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)  # mkstemp makes 0600; match the usual data-file perms
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _div(node):
    return (node.get("node_attrs") or {}).get("div")


def _point_subs(node):
    """Count ACGT->ACGT point substitutions on the branch into this node (indels/ambiguous excluded)."""
    muts = (node.get("branch_attrs") or {}).get("mutations", {}).get("nuc", [])
    return sum(1 for m in muts if m and m[0] in "ACGT" and m[-1] in "ACGT")


def _subtree_sizes(root):
    """id(node) -> number of tips in its subtree, via an iterative post-order (depth-safe)."""
    sizes = {}
    stack = [(root, False)]
    while stack:
        node, processed = stack.pop()
        if processed:
            kids = node.get("children")
            sizes[id(node)] = 1 if not kids else sum(sizes[id(c)] for c in kids)
        else:
            stack.append((node, True))
            for c in node.get("children", []):
                stack.append((c, False))
    return sizes


def _prune(node, max_div, max_subtree, max_sub_frac, gene_len, max_per_parent, sizes, stats):
    """Prune node's subtree in place. Returns the node, or None if it should be removed."""
    node_div = _div(node)
    children = node.get("children")
    if not children:
        return node

    kept = []
    for child in children:
        child_div = _div(child)
        is_long = (max_div is not None and node_div is not None and child_div is not None
                   and (child_div - node_div) > max_div)
        sub_high = (max_sub_frac is not None and gene_len
                    and _point_subs(child) / gene_len > max_sub_frac)
        if (is_long or sub_high) and (max_subtree is None or sizes[id(child)] <= max_subtree):
            # Small clade off a long branch (divergence outlier) OR a branch with an implausible
            # substitution load (saturated / bad gene call) -> drop the whole subtree.
            if is_long:
                stats["dropped_edges"] += 1
                stats["dropped_tips"] += sizes[id(child)]
            else:
                stats["dropped_subfrac_edges"] += 1
                stats["dropped_subfrac_tips"] += sizes[id(child)]
            continue
        # Normal branch, OR a long branch subtending a large divergent lineage (kept) -> recurse,
        # so any small outliers nested inside it are still pruned.
        pruned = _prune(child, max_div, max_subtree, max_sub_frac, gene_len, max_per_parent, sizes, stats)
        if pruned is None:
            continue
        kept.append(pruned)

    # Tip dereplication: keep every internal child, but at most max_per_parent leaf children
    # (deterministic by name). Only bushes of redundant tips are thinned; internal polytomies stay.
    if max_per_parent and kept:
        tips = [c for c in kept if not c.get("children")]
        if len(tips) > max_per_parent:
            keep_ids = {id(c) for c in sorted(tips, key=lambda c: c.get("name") or "")[:max_per_parent]}
            thinned = []
            for c in kept:
                if not c.get("children") and id(c) not in keep_ids:
                    stats["dropped_perparent_tips"] += 1
                    continue
                thinned.append(c)
            kept = thinned

    node["children"] = kept
    if not kept:
        return None  # was internal, now childless -> signal the parent to remove it
    return node


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Input auspice JSON")
    ap.add_argument("--output", required=True, help="Output auspice JSON (pruned)")
    ap.add_argument("--max-branch-divergence", type=float, default=None,
                    help="Cut a branch whose per-branch divergence exceeds this. Unset -> passthrough.")
    ap.add_argument("--max-subtree-tips", type=int, default=None,
                    help="Only cut a long branch if the subtree beyond it has <= this many tips, so "
                         "large divergent lineages are kept. Unset -> cut regardless of subtree size.")
    ap.add_argument("--max-per-parent", type=int, default=0,
                    help="Keep at most this many leaf children per parent (internal children always "
                         "kept), dereplicating bushes of redundant tips. 0 = no cap.")
    ap.add_argument("--max-branch-substitution-fraction", type=float, default=None,
                    help="Cut a branch whose point substitutions / gene length exceeds this (shares the "
                         "--max-subtree-tips guard). Needs an inline root_sequence. Unset -> no cut.")
    args = ap.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    if data.get("tree") is None or (args.max_branch_divergence is None and not args.max_per_parent
                                    and args.max_branch_substitution_fraction is None):
        _write_json_atomic(data, args.output)
        print("prune_tree: no --max-branch-divergence / --max-per-parent / "
              "--max-branch-substitution-fraction (or no tree); passthrough, unchanged")
        return

    tree = data["tree"]
    gene_len = None
    if args.max_branch_substitution_fraction is not None:
        root_nuc = (data.get("root_sequence") or {}).get("nuc")
        gene_len = sum(1 for c in root_nuc if c in "ACGTacgt") if root_nuc else 0
        if not gene_len:
            raise ValueError(
                "--max-branch-substitution-fraction needs an inline root_sequence.nuc to measure the "
                "gene length, but this dataset has none (sidecar-only root sequences are unsupported)."
            )
    sizes = _subtree_sizes(tree)      # original subtree sizes drive the outlier decision
    before = sizes[id(tree)]
    stats = {"dropped_edges": 0, "dropped_tips": 0, "dropped_perparent_tips": 0,
             "dropped_subfrac_edges": 0, "dropped_subfrac_tips": 0}
    _prune(tree, args.max_branch_divergence, args.max_subtree_tips,
           args.max_branch_substitution_fraction, gene_len, args.max_per_parent, sizes, stats)
    after = _subtree_sizes(tree)[id(tree)]

    _write_json_atomic(data, args.output)
    div = args.max_branch_divergence if args.max_branch_divergence is not None else "off"
    guard = f", subtree<={args.max_subtree_tips} tips" if args.max_subtree_tips is not None else ""
    cap = f", <={args.max_per_parent} tips/parent" if args.max_per_parent else ""
    sf = (f", subs/gene>{args.max_branch_substitution_fraction} (n={gene_len})"
          if args.max_branch_substitution_fraction is not None else "")
    print(f"prune_tree: X={div}{guard}{cap}{sf}  cut {stats['dropped_edges']} branch(es), dropped "
          f"{stats['dropped_tips']} outlier + {stats['dropped_subfrac_tips']} saturated + "
          f"{stats['dropped_perparent_tips']} derep tips  ({before} -> {after} tips)")


if __name__ == "__main__":
    main()
