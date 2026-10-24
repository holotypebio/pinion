#!/usr/bin/env python3
"""Build antiGen's training data from an analysis's corpus and trees: one examples_cutoff_0.txt per frame.

Shared by the S9 and rubisco antiGen benchmarks.

antiGen takes a bespoke line-oriented text format (antiGen/load.py:load_examples): per example, an ancestral
amino-acid sequence on a FIXED aligned coordinate frame, a TRAINING/TESTING flag, and the amino-acid changes
observed on that node's child branches as the training target. We write it ourselves rather than running
their antiGen-data generator, which wants node_attrs.num_date (our bacterial trees carry divergence, not
dates), splits on a time cutoff rather than on clades, and takes its dataset type from a closed enum.

A "frame" is one aligned amino-acid coordinate frame, i.e. one tree's alignment: S9 has five (one per
phylum, each a different width), rubisco has one (rbcL, 492 columns). antiGen's positional encoding is a
fixed (1, seq_len, d_model) parameter, so there is one file — and one model — per frame.
Each node's aligned nucleotide window is reconstructed from the tree (root_sequence.nuc plus the nuc
mutations down each branch) and handed to the vendored builder's ``parent_orf_and_map``, which is the same
function that produced the corpus. That gives three things at once, all asserted against the corpus: the
parent's ungapped ORF (``orf_nt`` / ``orf_aa``), and ``codon_map``, the alignment column of every ORF
residue. The column map is what lets antiGen be scored on exactly our 19*L amino-acid candidate pool, so its
ig_aa / rq_aa are comparable to the committed ablation numbers rather than merely similar.

Also writes, per frame, ``pssms/root.csv`` for antiGen's own zero-parameter PSSM baseline. Their C++
``update_pssm`` adds, for each node, its number of descendant leaves within the time cutoff to the cell of
the residue that node carries; we port it with the time cutoff replaced by the train/test label, so the
profile is built from TRAINING leaves only and the baseline never sees a held-out clade.

Laptop-only: zstandard + pyyaml; no GPU, no torch, no antiGen. Usage (via rule benchmark_examples):
    python benchmark/scripts/build_examples.py --manifest benchmark/source-data/s9/benchmark.yaml \
        --corpus s9/data/substitutions.jsonl.zst \
        --trees s9/data/auspice/{actino,bacillota,bacter,cyano,pseudo}.auspice.json \
        --out-dir benchmark/data/s9/examples
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "vendor"))
from build_substitutions import ACGT, parent_orf_and_map              # noqa: E402  the corpus's own builder
from genetic_code import codon_aa                                     # noqa: E402

ALPHABET = "ACDEFGHIKLMNPQRSTVWY*-"           # antiGen's fixed 22-token alphabet (antiGen/config.py)
GAP = "-"


def _attr(node_attrs: dict, key: str):
    v = (node_attrs or {}).get(key)
    return v.get("value") if isinstance(v, dict) else v


# ----------------------------------------------------------------------------------------------------
# the corpus side
# ----------------------------------------------------------------------------------------------------

def read_corpus(path: str, pin: dict) -> tuple[dict, list[dict], dict]:
    """Stream the pinned corpus once, sha-checked, and return what the examples need.

    ``targets[(parent_id, split)]`` -> Counter of (alignment column, alt residue) amino-acid changes on that
    node's child branches within that split; ``rows`` -> one entry per held-out NONSYNONYMOUS fixation, in
    test-split corpus order and stamped with ``rec`` (the held-out corpus join key); ``parents`` ->
    the corpus's own orf_nt / orf_aa per parent, which the tree reconstruction must reproduce exactly.
    """
    import zstandard as zstd

    with open(path, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8").read()
    n, sha = text.count("\n"), hashlib.sha256(text.encode()).hexdigest()
    if n != pin["records"] or sha != pin["decompressed_sha256"]:
        raise SystemExit(f"corpus {path}: {n} records sha {sha[:16]}… != pin "
                         f"{pin['records']} / {pin['decompressed_sha256'][:16]}…")

    targets: dict = collections.defaultdict(collections.Counter)
    rows: list[dict] = []
    parents: dict = {}
    rec = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid, split = r["parent_id"], r["split"]
        if pid not in parents:
            parents[pid] = {"orf_nt": r["orf_nt"], "orf_aa": r["orf_aa"]}
        if r["role"] == "nonsynonymous":
            col = int(r["sub_aa_aln_pos"]) - 1                   # antiGen positions are 0-based
            alt = r["sub_aa"][-1]
            targets[(pid, split)][(col, alt)] += 1
            if split == "test":
                rows.append({"rec": rec, "parent_id": pid, "child_id": r["child_id"],
                             "k": int(r["sub_aa"][1:-1]) - 1, "ref": r["sub_aa"][0], "alt": alt,
                             "col": col, "grid": 19 * (len(r["orf_nt"]) // 3)})
        if split == "test":
            rec += 1
    return targets, rows, parents


def heldout_clades(tree_paths: list[str]) -> dict:
    """node_id -> held-out clade id. A held-out clade is a maximal connected block of test nodes; its root is
    a test node whose parent is not test. Identical to scripts/build_ablation_scores.py:heldout_clades, so
    the bootstrap resamples the same units as the ablation table."""
    clade_of: dict[str, str] = {}
    for path in tree_paths:
        tree = json.loads(pathlib.Path(path).read_text())
        stack = [(tree["tree"], None)]
        while stack:
            node, parent_clade = stack.pop()
            na = node.get("node_attrs", {})
            nid, split = _attr(na, "node_id"), _attr(na, "train_test")
            clade = None
            if split == "test" and nid is not None:
                clade = parent_clade or nid
                clade_of[nid] = clade
            for child in node.get("children") or []:
                stack.append((child, clade))
    return clade_of


# ----------------------------------------------------------------------------------------------------
# the tree side
# ----------------------------------------------------------------------------------------------------

def aligned_translation(window: str) -> str:
    """The aligned amino-acid sequence antiGen is fed: one character per codon of the window, with a gap
    wherever the codon is not all-ACGT. Every character is in antiGen's alphabet, which has no 'X' and
    raises on one — so an ambiguous codon becomes a gap rather than an unknown residue."""
    out = []
    for c in range(len(window) // 3):
        codon = window[3 * c:3 * c + 3]
        ok = codon[0] in ACGT and codon[1] in ACGT and codon[2] in ACGT
        out.append(codon_aa(codon) if ok else GAP)
    return "".join(out)


def walk_tree(path: str, wanted: set[str]) -> tuple[dict, list[int], int]:
    """One tree, in one pass each for counts and sequences.

    Returns ``(nodes, profile, width)``: ``nodes[node_id]`` for every wanted node, carrying its aligned
    amino-acid sequence and the ORF-residue -> alignment-column list; ``profile`` the flat (width x 22)
    training-leaf residue occupancy for antiGen's PSSM baseline; ``width`` the alignment width in codons.
    """
    tree = json.loads(pathlib.Path(path).read_text())
    nuc0 = tree["root_sequence"]["nuc"]
    cds = [k for k in tree["root_sequence"] if k != "nuc"]
    if len(cds) != 1:
        raise SystemExit(f"{path}: expected exactly one CDS beside 'nuc', found {cds}")
    if len(nuc0) % 3:
        raise SystemExit(f"{path}: nuc window {len(nuc0)} is not a whole number of codons")
    width = len(nuc0) // 3

    # --- descendant TRAINING-leaf count per node (topology + train_test only; antiGen's multiplicity) ---
    order, stack = [], [tree["tree"]]
    while stack:
        node = stack.pop()
        order.append(node)
        for child in node.get("children") or []:
            stack.append(child)
    n_train_leaf: dict[int, int] = {}
    for node in reversed(order):                                  # children before parents
        kids = node.get("children") or []
        if kids:
            n_train_leaf[id(node)] = sum(n_train_leaf[id(k)] for k in kids)
        else:
            n_train_leaf[id(node)] = int(_attr(node.get("node_attrs"), "train_test") == "train")

    # --- sequences: DFS carrying the aligned nucleotide window down each branch ---
    E = len(ALPHABET)
    aa_index = {c: i for i, c in enumerate(ALPHABET)}
    profile = [0] * (width * E)
    nodes: dict[str, dict] = {}
    stack = [(tree["tree"], nuc0)]
    while stack:
        node, nuc = stack.pop()
        for m in (node.get("branch_attrs") or {}).get("mutations", {}).get("nuc") or []:
            p = int(m[1:-1])
            if nuc[p - 1] != m[0]:
                raise SystemExit(f"{path}: nuc mutation {m} expected {m[0]}, window has {nuc[p - 1]}")
            nuc = nuc[:p - 1] + m[-1] + nuc[p:]
        aa_aln = aligned_translation(nuc)
        mult = n_train_leaf[id(node)]
        if mult:                                                  # antiGen's update_pssm, training leaves only
            for c, ch in enumerate(aa_aln):
                profile[c * E + aa_index[ch]] += mult
        nid = _attr(node.get("node_attrs"), "node_id")
        if nid in wanted:
            got = parent_orf_and_map(nuc)
            if got is None:
                raise SystemExit(f"{path}: node {nid} is a corpus parent but unscoreable")
            orf_nt, orf_aa, codon_map = got
            cols = [None] * len(orf_aa)
            for c, k in codon_map.items():
                cols[k] = c
            if any(c is None for c in cols):
                raise SystemExit(f"{path}: node {nid} has an ORF residue with no alignment column")
            nodes[nid] = {"aa_aln": aa_aln, "cols": cols, "orf_nt": orf_nt, "orf_aa": orf_aa}
        for child in node.get("children") or []:
            stack.append((child, nuc))
    return nodes, profile, width


# ----------------------------------------------------------------------------------------------------
# writing
# ----------------------------------------------------------------------------------------------------

def write_examples(dest: pathlib.Path, items: list[tuple]) -> dict:
    """Write one examples_cutoff_*.txt. ``items`` is (key, split, sequence, [(col, alt, count)…]) per
    example, in the order written; the returned ``example_ids`` gives each example's EXAMPLE_ID by its key."""
    lines, ids, n_mut = [], {}, 0
    for i, (key, split, seq, muts) in enumerate(items):
        lines += [f"EXAMPLE_ID: {i}",
                  "PARENT_EXAMPLE_ID: None",                      # unused by antiGen's training and eval
                  "MUTATION_FROM_PARENT:",
                  "None",
                  "TRAINING" if split == "train" else "TESTING",
                  "IS_DESCENDED_FROM_VARIANT:",                   # no variants: load_examples takes zero rows
                  "IS_VARIANT_ROOT:",
                  seq,
                  "MUTATIONS_TO_CHILDREN:"]
        for col, alt, count in muts:
            lines += [f"{col},{alt}"] * count
            n_mut += count
        lines.append("")                                          # the blank line terminates a record
        ids[key] = i
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")
    return {"example_ids": ids, "n_mutations": n_mut}


def write_root_pssm(dest: pathlib.Path, profile: list[int], width: int) -> None:
    """antiGen's pssms/root.csv: header ``pos,A,C,…,*,-`` then one row per alignment column. Read back by
    antiGen/models/pssm_fitness_predictor.py as log1p(counts), skipping the header and column 0."""
    E = len(ALPHABET)
    out = ["pos," + ",".join(ALPHABET)]
    for c in range(width):
        out.append(str(c) + "," + ",".join(str(profile[c * E + a]) for a in range(E)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n")


# ----------------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------------

def run(args) -> None:
    man = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    targets, rows, parents = read_corpus(args.corpus, man["corpus"])
    clade_of = heldout_clades(args.trees)
    print(f"corpus OK: {man['corpus']['records']:,} records, {len(parents):,} parent nodes, "
          f"{len(rows):,} held-out nonsynonymous fixations", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    wanted = set(parents)
    found, per_frame = {}, {}
    for path in args.trees:
        frame = pathlib.Path(path).name.split(".")[0]
        if frame not in man["frames"]:
            raise SystemExit(f"tree {path}: frame {frame!r} is not in the manifest")
        nodes, profile, width = walk_tree(path, wanted)
        if width != man["frames"][frame]["width"]:
            raise SystemExit(f"{frame}: alignment width {width} != manifest "
                             f"{man['frames'][frame]['width']}")
        # the reconstruction must BE the corpus, not merely agree with it
        for nid, node in nodes.items():
            if node["orf_nt"] != parents[nid]["orf_nt"] or node["orf_aa"] != parents[nid]["orf_aa"]:
                raise SystemExit(f"{frame}: node {nid} ORF differs from the corpus record")
            for k, c in enumerate(node["cols"]):
                if node["aa_aln"][c] != node["orf_aa"][k]:
                    raise SystemExit(f"{frame}: node {nid} column {c} is {node['aa_aln'][c]!r}, "
                                     f"ORF residue {k} is {node['orf_aa'][k]!r}")
            found[nid] = frame
        per_frame[frame] = {"nodes": nodes, "profile": profile, "width": width}
        print(f"  {frame:10s} width {width:4d}  {len(nodes):6,} corpus parents", flush=True)

    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"{len(missing)} corpus parents are in no tree, e.g. {sorted(missing)[:3]}")

    # one example per (parent, split) bucket that carries at least one amino-acid change
    index = {"_meta": {"generated_by": "benchmark/scripts/build_examples.py",
                       "antigen_ref": man["antigen_ref"], "alphabet": ALPHABET,
                       "cutoff": man["examples"]["cutoff"]},
             "parents": {}, "rows": []}
    cutoff = man["examples"]["cutoff"]
    totals = collections.Counter()
    for frame, blob in sorted(per_frame.items()):
        items = []
        for (pid, split), counts in sorted(targets.items()):
            if found[pid] != frame or not counts:
                continue
            node = blob["nodes"][pid]
            muts = [(col, alt, n) for (col, alt), n in sorted(counts.items())]
            items.append(((pid, split), split, node["aa_aln"], muts))
        dest = out_dir / frame / f"examples_cutoff_{cutoff}.txt"
        info = write_examples(dest, items)
        write_root_pssm(out_dir / frame / "pssms" / "root.csv", blob["profile"], blob["width"])
        n_tr = sum(1 for it in items if it[1] == "train")
        totals["train"] += n_tr
        totals["test"] += len(items) - n_tr
        totals["mutations"] += info["n_mutations"]
        print(f"  {frame:10s} {len(items):6,} examples ({n_tr:,} TRAINING / {len(items) - n_tr:,} TESTING)"
              f"  {info['n_mutations']:,} child mutations -> {dest}", flush=True)
        for pid, fr in found.items():
            if fr != frame or (pid, "test") not in info["example_ids"]:
                continue
            node = blob["nodes"][pid]
            index["parents"][pid] = {"frame": frame, "width": blob["width"],
                                     "example_id": info["example_ids"][(pid, "test")],
                                     "cols": node["cols"], "wt": node["orf_aa"]}

    for r in rows:
        pid = r["parent_id"]
        p = index["parents"].get(pid)
        if p is None:
            raise SystemExit(f"held-out row rec={r['rec']} has no TESTING example for parent {pid}")
        if p["cols"][r["k"]] != r["col"] or p["wt"][r["k"]] != r["ref"]:
            raise SystemExit(f"rec={r['rec']}: column/residue map disagrees with the corpus record")
        if r["grid"] != 19 * len(p["wt"]):
            raise SystemExit(f"rec={r['rec']}: grid {r['grid']} != 19*{len(p['wt'])}")
        clade = clade_of.get(r["child_id"])
        if clade is None:
            raise SystemExit(f"rec={r['rec']}: branch {r['child_id']} is not a held-out node")
        index["rows"].append({"rec": r["rec"], "parent_id": pid, "frame": p["frame"],
                              "k": r["k"], "alt": r["alt"], "grid": r["grid"], "clade": clade})

    index["_meta"].update(n_rows=len(index["rows"]), n_parents=len(index["parents"]),
                          n_clades=len({r["clade"] for r in index["rows"]}),
                          examples=dict(totals))
    dest = out_dir / "rows.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as fh:
        json.dump(index, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {dest}", flush=True)
    print(f"  {totals['train']:,} TRAINING + {totals['test']:,} TESTING examples, "
          f"{totals['mutations']:,} child amino-acid changes", flush=True)
    print(f"  {len(index['rows']):,} held-out rows in {index['_meta']['n_clades']} clades "
          f"over {len(index['parents']):,} parents", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="benchmark/source-data/<analysis>/benchmark.yaml")
    ap.add_argument("--corpus", required=True, help="the pinned pooled corpus, .jsonl.zst")
    ap.add_argument("--trees", required=True, nargs="+",
                    help="<analysis>/data/auspice/<frame>.auspice.json, one per frame")
    ap.add_argument("--out-dir", required=True, help="benchmark/data/<analysis>/examples (gitignored)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
