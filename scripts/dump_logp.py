#!/usr/bin/env python3
"""Dump the frozen model's per-node, per-site 20-AA log-probabilities over the whole rbcL tree.

For EVERY node of the Auspice tree (reconstructed internal ancestors AND observed leaves) this forwards
the node's own ORF-aa through the ESM-C trunk and keeps the per-residue log-prob distribution over the 20
amino acids p_i(a | node sequence). That tensor is the raw material for the mutational-preference-profile
embedding (spec analysis 2): the scaled effect of any swap is gamma_{i,v} = kappa*(logp_i(v) - logp_i(r_i)),
and the per-site-centered profile feeds PCA/UMAP; the nucleotide-accessible subset gives the per-node
positive-selection count. Downstream work is laptop/CPU (``rubisco/scripts/preference_profiles.py``).

This is the ``score_gamma.py`` forward (``logp = log_softmax(trunk(...))``, same model construction, same one
shared fixation-regime kappa) but keeping the FULL 20-AA distribution at every residue instead of gathering
candidate columns, and ranging over all tree nodes (via the Auspice walk, like
``build_narrow_mlm_corpus.tree_nodes``) rather than corpus parents. The ESM-C forward depends only on the
gap-stripped ORF-aa *string*, so identical sequences are forwarded once (deduped); the alignment-column
placement is kept per node, because the same string can occupy different columns under different gap
patterns. Runs on a CUDA GPU host in the manifold env (imports manifold + torch); not laptop-runnable.

Usage:
    dump_logp.py --auspice <rbcL.auspice.json> --ckpt <model.safetensors> --corpus <substitutions.jsonl.zst> \
        --group rubisco-nt-full-rbcL [--bs 24] [--esmc-name esmc_600m] [--limit N] --out <logp.npz>
    dump_logp.py --orfs <slice.tsv> ...          # same, over a TSV of (id, protein sequence) instead of a tree

With ``--orfs`` the output keeps aa_logp / aa_off / aa_ref / meta and replaces the node arrays with ``orf_id``
(N,) and ``orf_aa`` (N,) i4, each id's index into the unique table.

Output ``logp.npz`` (uncompressed, ~1.8 GB fp16; gitignored under data/):
    aa_logp (sum_u Lr, 20) f2   per-unique-sequence residue log-probs over "ACDEFGHIKLMNPQRSTVWY"
    aa_off  (U+1,)         i8   residue offsets into aa_logp / aa_ref per unique sequence
    aa_ref  (sum_u Lr,)    U1   the unique ORF-aa residues (= ref residue r_i per position)
    node_id (N,)           U20  join key (== Auspice node_attrs.node_id.value)
    node_aa (N,)           i4   index of each node's sequence into the unique table
    node_col (sum_N Lr,)   i2   0-based alignment column (0..491) of each node residue
    node_nt  (sum_N 3Lr,)  S1   each node's ORF nucleotides (for accessible-swap enumeration)
    node_off (N+1,)        i8   residue offsets into node_col (nt offsets are 3x these)
    meta                   U    json: kappa, aa_order, esmc_name, ckpt_sha, n_nodes, n_unique, n_sites
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

from manifold.eval.card import group_map, load_model

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "vendor"))
from build_substitutions import parent_orf_and_map  # noqa: E402  (pinned vendored helper)

AA = "ACDEFGHIKLMNPQRSTVWY"


def walk_all_nodes(auspice):
    """Yield (node_id, orf_nt, orf_aa, aln_col) for every scoreable node (internal ancestors AND leaves),
    reconstructing the running nucleotide sequence down the tree exactly as build_substitutions does. The
    full sequence at a node (its branch mutations applied) is turned into (orf_nt, orf_aa, codon_map) by the
    vendored parent_orf_and_map; codon_map {window-codon c -> residue k} is inverted to a per-residue 0-based
    alignment column."""
    root_seq = (auspice.get("root_sequence") or {}).get("nuc")
    if not root_seq:
        raise ValueError("no root_sequence.nuc in auspice JSON")
    buf = list(root_seq.upper())
    n_leaf = n_internal = n_emit = n_unscoreable = n_noid = 0

    stack = [("descend", auspice["tree"], True)]
    while stack:
        kind, *payload = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload[0]):
                buf[site] = old
            continue
        node, is_root = payload
        undo = []
        if not is_root:
            for m in node.get("branch_attrs", {}).get("mutations", {}).get("nuc", []):
                site = int(m[1:-1]) - 1
                undo.append((site, buf[site]))
                buf[site] = m[-1].upper()
        children = node.get("children") or []
        is_leaf = not children
        n_leaf += is_leaf
        n_internal += (not is_leaf)
        nid = (node.get("node_attrs", {}).get("node_id") or {}).get("value")
        orf = parent_orf_and_map("".join(buf))
        if orf is None:
            n_unscoreable += 1
        elif nid is None:
            n_noid += 1
        else:
            orf_nt, orf_aa, codon_map = orf
            aln_col = [0] * len(orf_aa)
            for c, k in codon_map.items():
                aln_col[k] = c
            n_emit += 1
            yield nid, orf_nt, orf_aa, aln_col
        if is_leaf:
            for site, old in reversed(undo):
                buf[site] = old
        else:
            stack.append(("ascend", undo))
            for child in reversed(children):
                stack.append(("descend", child, False))
    print(f"    leaves={n_leaf} internal={n_internal}  emitted={n_emit}  "
          f"unscoreable={n_unscoreable} no_node_id={n_noid}", file=sys.stderr, flush=True)


@torch.no_grad()
def forward_unique(model, kappa, seqs, aa_ids, bs, dev):
    """Per-unique-sequence (Lr, 20) fp16 log-probs. Forwards shortest-first so each padded batch is near
    uniform length (the trunk forward ignores attention_mask, so minimal padding keeps logp faithful); strips
    special tokens PER sequence (BOS/EOS/PAD) so ragged lengths are handled correctly."""
    tok = model.trunk.tokenizer
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    done = 0
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        batch = [seqs[i] for i in idx]
        input_ids = tok(batch, return_tensors="pt", padding=True)["input_ids"].to(dev)
        logp = torch.log_softmax(model.trunk(input_ids, None, None).float(), dim=-1)  # (B, T, V)
        for bi, i in enumerate(idx):
            ids = input_ids[bi].tolist()
            special = tok.get_special_tokens_mask(ids, already_has_special_tokens=True)
            keep = torch.tensor([x == 0 for x in special], device=dev, dtype=torch.bool)
            rows = logp[bi][keep][:, aa_ids]                      # (Lr, 20) over AA order
            if rows.shape[0] != len(seqs[i]):
                sys.exit(f"dump_logp: residue count {rows.shape[0]} != len(seq) {len(seqs[i])} "
                         f"(special-token stripping misaligned)")
            out[i] = rows.half().cpu().numpy()
        done += len(idx)
        if s // bs % 50 == 0:
            print(f"    forwarded {done}/{len(seqs)} unique sequences", flush=True)
    return out


def load(ckpt, corpus, *, group, esmc_name, mu_head, z_source):
    """The frozen model, its one fixation-regime kappa and the AA token ids."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gm = group_map(corpus, group)
    model = load_model(ckpt, esmc_name=esmc_name, n_groups=max(1, len(gm)), mu_head=mu_head, z_source=z_source)
    # ONE fixation-regime kappa, selected exactly as card.dfe()/score_gamma: the ``*_internal`` stratum if
    # present, else the single group. For single-group rubisco this is the one shared kappa (== 0.8933).
    kappa_arr = model.readout.kappa().flatten().detach().cpu().numpy()
    kgroup = next((g for g in gm if g.endswith("_internal")), None) or next(iter(gm))
    kappa = float(kappa_arr[gm[kgroup]])
    aa_ids = [model.trunk.aa_to_id[a] for a in AA]
    print(f"group_map={gm} kappa_group={kgroup} kappa={kappa:.6f}  dev={dev}", flush=True)
    return model, kappa, kgroup, aa_ids, dev


def ckpt_sha16(ckpt):
    return hashlib.sha256(pathlib.Path(ckpt).read_bytes()).hexdigest()[:16] \
        if ckpt.endswith(".safetensors") and pathlib.Path(ckpt).exists() else ckpt


def dump_orfs(orfs_path, ckpt, corpus, *, group, bs, esmc_name, mu_head, z_source, limit, out):
    """``--orfs`` mode: forward a TSV of (id, protein sequence) instead of a tree's nodes, for sequences that are
    not on the tree (the neutral-network slices). Same forward and arrays, keyed by id instead of node."""
    model, kappa, kgroup, aa_ids, dev = load(ckpt, corpus, group=group, esmc_name=esmc_name, mu_head=mu_head,
                                             z_source=z_source)
    ids, seqs = [], []
    with open(orfs_path) as fh:
        for line in fh:
            if line.strip():
                i, s = line.rstrip("\n").split("\t")
                ids.append(i)
                seqs.append(s)
    if limit:
        ids, seqs = ids[:limit], seqs[:limit]
    uniq_idx: dict[str, int] = {}
    uniq_aa: list[str] = []
    orf_aa = []
    for s in seqs:
        ui = uniq_idx.setdefault(s, len(uniq_aa))
        if ui == len(uniq_aa):
            uniq_aa.append(s)
        orf_aa.append(ui)
    print(f"orfs={len(ids)} unique={len(uniq_aa)}", flush=True)
    logp_parts = forward_unique(model, kappa, uniq_aa, aa_ids, bs, dev)
    aa_off = np.zeros(len(uniq_aa) + 1, dtype=np.int64)
    for i, s in enumerate(uniq_aa):
        aa_off[i + 1] = aa_off[i] + len(s)
    aa_logp = np.concatenate(logp_parts, axis=0).astype(np.float16)
    aa_ref = np.frombuffer("".join(uniq_aa).encode("ascii"), dtype="S1").astype("U1")
    meta = {"kappa": kappa, "kappa_group": kgroup, "aa_order": AA, "esmc_name": esmc_name,
            "mu_head": mu_head, "z_source": z_source, "ckpt_sha16": ckpt_sha16(ckpt),
            "n_orfs": len(ids), "n_unique": len(uniq_aa), "orfs": str(orfs_path)}
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, aa_logp=aa_logp, aa_off=aa_off, aa_ref=aa_ref,
             orf_id=np.asarray(ids), orf_aa=np.asarray(orf_aa, dtype=np.int32), meta=np.asarray(json.dumps(meta)))
    print(f"WROTE {out}  orfs={len(ids)} unique={len(uniq_aa)} residues={aa_off[-1]} kappa={kappa:.6f}  "
          f"~{aa_logp.nbytes / 1e9:.2f} GB", flush=True)


def dump(auspice_path, ckpt, corpus, *, group, bs, esmc_name, mu_head, z_source, limit, out):
    model, kappa, kgroup, aa_ids, dev = load(ckpt, corpus, group=group, esmc_name=esmc_name, mu_head=mu_head,
                                             z_source=z_source)

    with open(auspice_path) as fh:
        auspice = json.load(fh)
    n_sites = len((auspice.get("root_sequence") or {}).get("nuc", "")) // 3
    nodes = list(walk_all_nodes(auspice))
    if limit:
        nodes = nodes[:limit]
    print(f"nodes={len(nodes)}", flush=True)

    # Dedup the forward by ORF-aa string (the only thing the trunk sees). Keep orf_nt + aln_col per node.
    uniq_idx: dict[str, int] = {}
    uniq_aa: list[str] = []
    node_id, node_aa = [], []
    node_col_parts, node_nt_parts = [], []
    for nid, orf_nt, orf_aa, aln_col in nodes:
        ui = uniq_idx.get(orf_aa)
        if ui is None:
            ui = len(uniq_aa)
            uniq_idx[orf_aa] = ui
            uniq_aa.append(orf_aa)
        node_id.append(nid)
        node_aa.append(ui)
        node_col_parts.append(np.asarray(aln_col, dtype=np.int16))
        node_nt_parts.append(np.frombuffer(orf_nt.encode("ascii"), dtype="S1"))
    print(f"unique sequences={len(uniq_aa)} (of {len(nodes)} nodes)", flush=True)

    logp_parts = forward_unique(model, kappa, uniq_aa, aa_ids, bs, dev)

    aa_off = np.zeros(len(uniq_aa) + 1, dtype=np.int64)
    for i, s in enumerate(uniq_aa):
        aa_off[i + 1] = aa_off[i] + len(s)
    aa_logp = np.concatenate(logp_parts, axis=0).astype(np.float16)
    aa_ref = np.frombuffer("".join(uniq_aa).encode("ascii"), dtype="S1").astype("U1")

    node_off = np.zeros(len(nodes) + 1, dtype=np.int64)
    for i, p in enumerate(node_col_parts):
        node_off[i + 1] = node_off[i] + p.size
    node_col = np.concatenate(node_col_parts) if node_col_parts else np.zeros(0, np.int16)
    node_nt = np.concatenate(node_nt_parts) if node_nt_parts else np.zeros(0, "S1")

    meta = {"kappa": kappa, "kappa_group": kgroup, "aa_order": AA, "esmc_name": esmc_name,
            "mu_head": mu_head, "z_source": z_source, "ckpt_sha16": ckpt_sha16(ckpt),
            "n_nodes": len(nodes), "n_unique": len(uniq_aa), "n_sites": n_sites}

    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             aa_logp=aa_logp, aa_off=aa_off, aa_ref=aa_ref,
             node_id=np.asarray(node_id, dtype="<U20"), node_aa=np.asarray(node_aa, dtype=np.int32),
             node_col=node_col, node_nt=node_nt, node_off=node_off,
             meta=np.asarray(json.dumps(meta)))
    gb = (aa_logp.nbytes + node_col.nbytes + node_nt.nbytes) / 1e9
    print(f"WROTE {out}  nodes={len(nodes)} unique={len(uniq_aa)} residues={aa_off[-1]} "
          f"kappa={kappa:.6f}  ~{gb:.2f} GB", flush=True)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--auspice", help="Auspice v2 JSON (root_sequence + per-branch nuc mutations): every node")
    src.add_argument("--orfs", help="TSV of id + protein sequence: sequences off the tree (neutral-network slices)")
    ap.add_argument("--ckpt", required=True, help="model.safetensors (frozen v2 weights)")
    ap.add_argument("--corpus", required=True, help="substitutions.jsonl.zst (for the group_map / kappa index)")
    ap.add_argument("--group", default="rubisco-nt-full-rbcL")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--esmc-name", default="esmc_600m")
    ap.add_argument("--mu-head", default="contextual")
    ap.add_argument("--z-source", default="none")
    ap.add_argument("--limit", type=int, default=0, help="forward only the first N nodes (smoke test)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    fn, src = (dump, args.auspice) if args.auspice else (dump_orfs, args.orfs)
    fn(src, args.ckpt, args.corpus, group=args.group, bs=args.bs, esmc_name=args.esmc_name,
       mu_head=args.mu_head, z_source=args.z_source, limit=args.limit, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
