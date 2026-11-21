#!/usr/bin/env python3
"""Reroot an Auspice JSON tree, transforming its mutations, root sequence, div and branch support.

Trees built without a root (e.g. bac120-nt-full: VeryFastTree output, `augur refine` without
``--root``) keep an arbitrary root, so every branch between it and the true root carries its
substitutions in the wrong direction. This step moves the root onto one edge and rewrites the tree
so that every existing node's reconstructed sequence is unchanged:

- each edge on the path from the old root to the new one is reversed, and its mutations are rebuilt
  as the diff between the reconstructed child and parent sequences (``A5G`` becomes ``G5A``), for
  ``nuc`` and every CDS in ``root_sequence``; ``node_attrs.confidence`` (branch support) moves with
  its bipartition, and other ``branch_attrs`` (e.g. clade labels) are dropped on reversed edges;
- a new root ``NODE_ROOT`` is inserted on the chosen edge. It takes the sequence of the endpoint on
  the crown side, so the branch to that endpoint is empty (length 0) and the branch to the other
  endpoint carries the edge's mutations and length. Without an outgroup sequence the root edge's own
  mutations cannot be polarized; this convention keeps them on the basal stem;
- an old root left with a single child (a bifurcating source root) is spliced out, its two edges
  composed (a back-mutation cancels);
- ``root_sequence`` becomes the new root's sequences and ``div`` is recomputed from the branch lengths.
Every pre-existing node's reconstructed sequence is checked against the input before writing.

The root edge is chosen as the one that best separates a set of basal tips from the crown tips
(fewest misplaced tips). The basal set comes from one of two methods:

``--method gtdb`` roots the tree where the GTDB species tree roots ``--taxon`` (e.g.
``p__Actinomycetota``). Tips are mapped by genome accession (``GCF_`` / ``GCA_``, version-insensitive)
to their GTDB species representative. Walking down from the taxon node, the child holding the most
mapped tips is the crown and its siblings join the basal set, until the basal set holds at least
``--min-basal-tips`` tips (basal lineages missing from the gene tree are skipped this way). Tips that
do not map, or whose representative falls outside the taxon, do not vote.

``--method tips`` takes the basal set from ``--basal-tips``.

Without ``--method`` the input is copied through byte-identically.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

from prune_tree import _write_json_atomic

NEW_ROOT = "NODE_ROOT"
OLD_ROOT_NAME = "NODE_0000000"  # what branches.py / label_auspice_json.py call an unnamed root
ACCESSION = re.compile(r"(GC[AF])_(\d+)")
MISPLACED_WARN_FRACTION = 0.25


# --- GTDB species tree ------------------------------------------------------------------

def read_newick(text):
    """Parse Newick iteratively into (parent, children, label) lists indexed by node (0 = root).

    Quoted labels (GTDB's ``'100:p__Bacteroidota; c__Bacteroidia'``) are unquoted; branch lengths are
    skipped. Iterative, so the ~273k-node GTDB tree parses in seconds.
    """
    text = text.strip()
    parent, children, label = [-1], [[]], [""]
    cur, i, n = 0, 0, len(text)
    unquoted = re.compile(r"[^,():;]*")
    length = re.compile(r":[^,();]*")

    def new_child(p):
        parent.append(p)
        children.append([])
        label.append("")
        children[p].append(len(parent) - 1)
        return len(parent) - 1

    while i < n:
        c = text[i]
        if c == "(":
            cur = new_child(cur)
            i += 1
        elif c == ",":
            cur = new_child(parent[cur])
            i += 1
        elif c == ")":
            cur = parent[cur]
            i += 1
        elif c == ";":
            break
        elif c == ":":
            i = length.match(text, i).end()
        elif c.isspace():
            i += 1
        else:
            if c == "'":
                j = text.index("'", i + 1)
                label[cur] = text[i + 1:j]
                i = j + 1
            else:
                m = unquoted.match(text, i)
                label[cur] = m.group(0).strip()
                i = m.end()
    return parent, children, label


def accession_key(name):
    """``GCF_000005845`` from any name holding an assembly accession (prefix and version ignored)."""
    m = ACCESSION.search(name or "")
    return f"{m.group(1)}_{m.group(2)}" if m else None


def load_gtdb_taxonomy(path):
    """GTDB taxonomy TSV (``RS_GCF_000005845.2<TAB>d__Bacteria;...``) -> {accession key: taxonomy}."""
    opener = gzip.open if path.endswith(".gz") else open
    taxonomy = {}
    with opener(path, "rt") as f:
        for line in f:
            acc, _, tax = line.rstrip("\n").partition("\t")
            key = accession_key(acc)
            if key:
                taxonomy[key] = tax
    return taxonomy


def _lookup(taxonomy, name):
    """Taxonomy for a tip name, trying the paired GenBank/RefSeq accession if the first misses."""
    key = accession_key(name)
    if key is None:
        return None
    if key in taxonomy:
        return taxonomy[key]
    paired = ("GCA" if key.startswith("GCF") else "GCF") + key[3:]
    return taxonomy.get(paired)


def _rank(taxonomy_string, prefix):
    """The ``prefix__...`` entry of a ``;``-separated taxonomy string, or None."""
    for part in (taxonomy_string or "").split(";"):
        part = part.strip()
        if part.startswith(prefix + "__"):
            return part
    return None


def _label_taxa(label):
    """Taxa named in a GTDB internal label: ``'100:p__X; c__Y'`` -> ``['p__X', 'c__Y']``."""
    if ":" in label:
        label = label.split(":", 1)[1]
    return [part.strip() for part in label.split(";") if "__" in part]


def gtdb_basal_split(newick_text, taxonomy, taxon, gene_tips, min_basal_tips):
    """Split gene-tree tips into (basal, crown) where the GTDB species tree roots ``taxon``.

    Returns ``(basal, crown, info)``: two sets of gene-tip names, and counts for the stats.
    """
    if min_basal_tips < 1:
        raise ValueError(f"min_basal_tips must be at least 1, not {min_basal_tips}")
    parent, children, label = read_newick(newick_text)
    tops = [k for k, lab in enumerate(label) if children[k] and taxon in _label_taxa(lab)]
    if len(tops) != 1:
        raise ValueError(f"taxon {taxon!r} labels {len(tops)} nodes of the GTDB tree (expected 1)")
    top = tops[0]

    in_taxon, stack = set(), [top]
    while stack:
        k = stack.pop()
        in_taxon.add(k)
        stack.extend(children[k])

    species_rep = {}
    for k, lab in enumerate(label):
        if not children[k]:
            species = _rank(taxonomy.get(accession_key(lab)), "s")
            if species:
                species_rep[species] = k

    rep_of, unmapped, foreign = {}, 0, 0
    for tip in gene_tips:
        rep = species_rep.get(_rank(_lookup(taxonomy, tip), "s"))
        if rep is None:
            unmapped += 1
        elif rep not in in_taxon:
            foreign += 1
        else:
            rep_of[tip] = rep

    # Mapped gene tips under each GTDB node of the taxon (post-order over the subtree).
    under = {}
    order, stack = [], [top]
    while stack:
        k = stack.pop()
        order.append(k)
        stack.extend(children[k])
    per_rep = {}
    for rep in rep_of.values():
        per_rep[rep] = per_rep.get(rep, 0) + 1
    for k in reversed(order):
        under[k] = per_rep.get(k, 0) + sum(under[c] for c in children[k])

    # Spine walk: the child with the most mapped tips is the crown; its siblings are basal.
    node, levels = top, 0
    while under[top] - under[node] < min_basal_tips:
        if not children[node]:
            raise ValueError(f"{taxon}: fewer than {min_basal_tips} mapped gene tips outside the "
                             f"GTDB crown at any depth ({under[top]} mapped in all)")
        node = max(children[node], key=lambda c: (under[c], -c))
        levels += 1
    if under[node] == 0:
        raise ValueError(f"{taxon}: no mapped gene tips on the crown side of the GTDB split")

    crown_nodes, stack = set(), [node]
    while stack:
        k = stack.pop()
        crown_nodes.add(k)
        stack.extend(children[k])
    basal = {tip for tip, rep in rep_of.items() if rep not in crown_nodes}
    crown = {tip for tip, rep in rep_of.items() if rep in crown_nodes}
    info = {"levels": levels, "crown_label": label[node], "unmapped_tips": unmapped,
            "foreign_tips": foreign}
    return basal, crown, info


# --- Root edge ----------------------------------------------------------------------------

def _preorder(tree):
    order, stack = [], [tree]
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(reversed(node.get("children") or []))
    return order


def best_split_edge(tree, basal, crown):
    """The edge that best separates ``basal`` from ``crown`` tips.

    Returns ``(child name, misplaced, below)``: the edge is the one above that child, ``misplaced`` is
    the number of labelled tips on the wrong side, and ``below`` says which set the child's subtree
    holds (``"basal"`` or ``"crown"``). Ties go to the edge that keeps more basal tips on the basal
    side (a small basal set is the signal), then to the fewest tips on the basal side (tight around
    the labelled basal tips when unlabelled tips sit between candidate edges), then to the name.
    """
    n_basal, n_crown = len(basal), len(crown)
    order = _preorder(tree)
    total = sum(1 for node in order if not node.get("children"))
    counts = {}
    best = None
    for node in reversed(order):
        kids = node.get("children") or []
        if kids:
            b = sum(counts[id(c)][0] for c in kids)
            k = sum(counts[id(c)][1] for c in kids)
            t = sum(counts[id(c)][2] for c in kids)
        else:
            name = node.get("name")
            b, k, t = int(name in basal), int(name in crown), 1
        counts[id(node)] = (b, k, t)
        if node is tree:
            continue
        for below, basal_out, crown_in, basal_side in (("basal", n_basal - b, k, t),
                                                       ("crown", b, n_crown - k, total - t)):
            misplaced = basal_out + crown_in
            key = (misplaced, basal_out, basal_side, node.get("name") or "")
            if best is None or key < best[0]:
                best = (key, node.get("name"), misplaced, below)
    if best is None:
        raise ValueError("tree has no edges to root on")
    return best[1], best[2], best[3]


# --- Tree surgery ------------------------------------------------------------------------------

def _mutations(node):
    return (node.get("branch_attrs") or {}).get("mutations") or {}


def _apply(seqs, node):
    """Apply a node's branch mutations to running sequences (alt base regardless of ref)."""
    for key, tokens in _mutations(node).items():
        buf = seqs[key]
        for tok in tokens:
            buf[int(tok[1:-1]) - 1] = tok[-1]


def _sites(node):
    return {key: {int(tok[1:-1]) - 1 for tok in tokens} for key, tokens in _mutations(node).items()}


def _diff(src, dst, sites):
    """Mutation tokens turning ``src`` into ``dst`` at ``sites`` ({key: set of 0-based sites})."""
    out = {}
    for key, ss in sites.items():
        a, b = src[key], dst[key]
        tokens = [f"{a[s]}{s + 1}{b[s]}" for s in sorted(ss) if a[s] != b[s]]
        if tokens:
            out[key] = tokens
    return out


def _union(*site_maps):
    out = {}
    for sites in site_maps:
        for key, ss in sites.items():
            out.setdefault(key, set()).update(ss)
    return out


def _set_branch(node, mutations):
    node["branch_attrs"] = {"mutations": mutations} if mutations else {}


def _set_confidence(node, value):
    attrs = node.setdefault("node_attrs", {})
    if value is None:
        attrs.pop("confidence", None)
    else:
        attrs["confidence"] = value


def node_digests(data):
    """{node name: digest of its reconstructed sequences} for every node (root mutations ignored)."""
    keys = sorted(data["root_sequence"])
    seqs = {key: list(data["root_sequence"][key]) for key in keys}
    digests = {}
    stack = [("descend", data["tree"], True)]
    while stack:
        kind, payload, is_root = stack.pop()
        if kind == "ascend":
            for key, site, old in reversed(payload):
                seqs[key][site] = old
            continue
        node, undo = payload, []
        if not is_root:
            for key, tokens in _mutations(node).items():
                for tok in tokens:
                    site = int(tok[1:-1]) - 1
                    undo.append((key, site, seqs[key][site]))
                    seqs[key][site] = tok[-1]
        h = hashlib.blake2b(digest_size=16)
        for key in keys:
            h.update("".join(seqs[key]).encode())
            h.update(b"\0")
        digests[node.get("name")] = h.digest()
        stack.append(("ascend", undo, False))
        for child in reversed(node.get("children") or []):
            stack.append(("descend", child, False))
    return digests


def reroot(data, child_name, inherits):
    """Move the root of ``data`` onto the edge above ``child_name``, in place.

    ``inherits`` is the endpoint (``"parent"`` or ``"child"``) whose sequence the new root takes;
    the branch to it is empty and the branch to the other endpoint carries the edge's mutations.
    Returns stats about the change.
    """
    if inherits not in ("parent", "child"):
        raise ValueError(f"inherits must be 'parent' or 'child', not {inherits!r}")
    tree = data["tree"]
    if tree.get("name") is None:
        tree["name"] = OLD_ROOT_NAME
    root_seq = data.get("root_sequence") or {}
    if not root_seq.get("nuc"):
        raise ValueError("rerooting needs an inline root_sequence.nuc to rebuild the flipped mutations")

    parent_of, by_name, order = {}, {}, _preorder(tree)
    for node in order:
        name = node.get("name")
        if name is None or name in by_name:
            raise ValueError(f"rerooting needs unique node names (got {name!r} twice or unnamed)")
        by_name[name] = node
        for c in node.get("children") or []:
            parent_of[id(c)] = node
        for key in _mutations(node):
            if key not in root_seq:
                raise ValueError(f"node {name}: mutations under {key!r} but no root_sequence[{key!r}]")
    if NEW_ROOT in by_name:
        raise ValueError(f"tree already has a node named {NEW_ROOT}")
    if child_name not in by_name or by_name[child_name] is tree:
        raise ValueError(f"no edge above {child_name!r} to root on")

    # Branch lengths from div (all nodes or none).
    divs = [(node.get("node_attrs") or {}).get("div") for node in order]
    has_div = all(d is not None for d in divs)
    if not has_div and any(d is not None for d in divs):
        raise ValueError("div is set on some nodes but not all; cannot recompute it after rerooting")
    length = {}
    if has_div:
        for node in order:
            p = parent_of.get(id(node))
            length[id(node)] = node["node_attrs"]["div"] - p["node_attrs"]["div"] if p else 0.0

    before = node_digests(data)

    c = by_name[child_name]
    p = parent_of[id(c)]
    path = [p]                      # old root ... p
    while id(path[-1]) in parent_of:
        path.append(parent_of[id(path[-1])])
    path.reverse()
    old_root = path[0]

    # Reconstructed sequences of the path nodes and c.
    seqs = {}
    running = {key: list(seq) for key, seq in root_seq.items()}
    seqs[id(old_root)] = {key: buf[:] for key, buf in running.items()}
    for node in path[1:] + [c]:
        _apply(running, node)
        seqs[id(node)] = {key: buf[:] for key, buf in running.items()}

    sites = {id(node): _sites(node) for node in path[1:] + [c]}
    conf = {id(node): (node.get("node_attrs") or {}).get("confidence") for node in path + [c]}
    edge_length = dict(length)      # original lengths; `length` is rewritten as edges move
    root_attrs = {k: v for k, v in (old_root.get("node_attrs") or {}).items()
                  if k not in ("div", "confidence")}
    root_edge_nuc = len(_mutations(c).get("nuc", []))

    # Detach c and reverse the path: path[i-1] becomes a child of path[i].
    p["children"] = [x for x in p["children"] if x is not c]
    flipped_nuc = 0
    for i in range(len(path) - 1, 0, -1):
        upper, lower = path[i - 1], path[i]
        upper["children"] = [x for x in upper["children"] if x is not lower]
        lower.setdefault("children", []).append(upper)
        muts = _diff(seqs[id(lower)], seqs[id(upper)], sites[id(lower)])
        flipped_nuc += len(muts.get("nuc", []))
        _set_branch(upper, muts)
        _set_confidence(upper, conf[id(lower)])
        if has_div:
            length[id(upper)] = edge_length[id(lower)]

    # The new root on edge (p, c).
    if inherits == "parent":
        new_seq = seqs[id(p)]
        _set_branch(p, {})
        if has_div:
            length[id(p)] = 0.0
        # c keeps its branch (mutations, length) unchanged
    else:
        new_seq = seqs[id(c)]
        _set_branch(p, _diff(seqs[id(c)], seqs[id(p)], sites[id(c)]))
        _set_branch(c, {})
        if has_div:
            length[id(p)] = length[id(c)]
            length[id(c)] = 0.0
    _set_confidence(p, conf[id(c)])
    new_root = {"name": NEW_ROOT, "node_attrs": dict(root_attrs), "branch_attrs": {},
                "children": [c, p]}
    data["tree"] = new_root

    # Splice out an old root left with one child, composing its two edges.
    collapsed = False
    if len(old_root.get("children") or []) == 1:
        w = old_root["children"][0]
        above = path[1] if len(path) > 1 else new_root
        seq_above = seqs[id(path[1])] if len(path) > 1 else new_seq
        seq_w = {key: buf[:] for key, buf in seqs[id(old_root)].items()}
        _apply(seq_w, w)
        merged = _diff(seq_above, seq_w, _union(_sites(old_root), _sites(w)))
        w_conf = (w.get("node_attrs") or {}).get("confidence")
        root_conf = (old_root.get("node_attrs") or {}).get("confidence")
        above["children"] = [w if x is old_root else x for x in above["children"]]
        _set_branch(w, merged)
        _set_confidence(w, w_conf if w_conf is not None else root_conf)
        if has_div:
            length[id(w)] = length[id(old_root)] + length[id(w)]
        collapsed = True

    data["root_sequence"] = {key: "".join(buf) for key, buf in new_seq.items()}

    if has_div:
        new_root["node_attrs"]["div"] = 0
        stack = [new_root]
        while stack:
            node = stack.pop()
            for child in node.get("children") or []:
                child["node_attrs"]["div"] = round(node["node_attrs"]["div"] + length[id(child)], 10)
                stack.append(child)

    after = node_digests(data)
    changed = [name for name, digest in before.items()
               if not (collapsed and name == old_root["name"]) and after.get(name) != digest]
    if changed:
        raise RuntimeError(f"rerooting changed the reconstructed sequence of {len(changed)} node(s), "
                           f"e.g. {changed[:5]}")

    return {"root_edge": child_name, "inherits": inherits, "flipped_edges": len(path) - 1,
            "flipped_nuc_mutations": flipped_nuc, "root_edge_nuc_mutations": root_edge_nuc,
            "old_root_collapsed": collapsed}


# --- CLI -----------------------------------------------------------------------------------

def _copy_atomic(src, dst):
    directory = os.path.dirname(os.path.abspath(dst))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_stats(stats, path):
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Input auspice JSON (pruned)")
    ap.add_argument("--output", required=True, help="Output auspice JSON (rerooted)")
    ap.add_argument("--stats", required=True, help="Output JSON describing the rerooting")
    ap.add_argument("--method", choices=["gtdb", "tips"], default=None,
                    help="How to choose the root. Unset -> byte-identical passthrough.")
    ap.add_argument("--gtdb-tree", help="GTDB bac120 Newick tree (method gtdb)")
    ap.add_argument("--gtdb-taxonomy", help="GTDB bac120 taxonomy TSV(.gz) (method gtdb)")
    ap.add_argument("--gtdb-release", default=None, help="GTDB release label, recorded in the stats")
    ap.add_argument("--taxon", help="GTDB taxon whose root to transfer, e.g. p__Actinomycetota (method gtdb)")
    ap.add_argument("--min-basal-tips", type=int, default=10,
                    help="Walk down the GTDB tree until at least this many mapped tips are basal (default 10)")
    ap.add_argument("--basal-tips", nargs="+", default=None, help="Basal tip names (method tips)")
    args = ap.parse_args()

    if args.method is None:
        _copy_atomic(args.input, args.output)
        _write_stats({"method": None}, args.stats)
        print("reroot_tree: no --method; passthrough, unchanged")
        return

    with open(args.input) as f:
        data = json.load(f)
    tips = {node.get("name") for node in _preorder(data["tree"]) if not node.get("children")}

    stats = {"method": args.method}
    if args.method == "gtdb":
        if not (args.gtdb_tree and args.gtdb_taxonomy and args.taxon):
            ap.error("--method gtdb needs --gtdb-tree, --gtdb-taxonomy and --taxon")
        with open(args.gtdb_tree) as f:
            newick = f.read()
        basal, crown, info = gtdb_basal_split(newick, load_gtdb_taxonomy(args.gtdb_taxonomy),
                                              args.taxon, tips, args.min_basal_tips)
        stats.update({"taxon": args.taxon, "gtdb_release": args.gtdb_release,
                      "min_basal_tips": args.min_basal_tips, **info})
    else:
        if not args.basal_tips:
            ap.error("--method tips needs --basal-tips")
        basal = set(args.basal_tips) & tips
        missing = sorted(set(args.basal_tips) - tips)
        if not basal:
            raise ValueError(f"none of --basal-tips are tips of this tree: {missing[:5]}")
        crown = tips - basal
        stats["missing_basal_tips"] = missing

    child, misplaced, below = best_split_edge(data["tree"], basal, crown)
    stats.update({"basal_tips": len(basal), "crown_tips": len(crown), "misplaced_tips": misplaced})
    # The new root takes the crown-side endpoint's sequence.
    stats.update(reroot(data, child, "parent" if below == "basal" else "child"))

    _write_json_atomic(data, args.output)
    _write_stats(stats, args.stats)
    print(f"reroot_tree: {args.method} root above {child} ({stats['basal_tips']} basal / "
          f"{stats['crown_tips']} crown tips, {misplaced} misplaced); flipped {stats['flipped_edges']} "
          f"edges, {stats['flipped_nuc_mutations']} nuc mutations")
    if misplaced > MISPLACED_WARN_FRACTION * len(basal):
        print(f"WARNING: {misplaced} misplaced tips exceed {MISPLACED_WARN_FRACTION:.0%} of the "
              f"{len(basal)} basal tips; this tree's root is poorly supported")


if __name__ == "__main__":
    main()
