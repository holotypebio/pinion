#!/usr/bin/env python3
"""Residue-pair 3D distances in spinach Rubisco (8RUC, L8S8), indexed by rbcL alignment column.

Reads the pinned RCSB biological assembly ``8RUC-assembly1.cif`` (activated spinach Rubisco with the
transition-state analog CABP; 8 large + 8 small subunits) and computes, for every pair of large-subunit
residues, the **minimum heavy-atom distance over all large-subunit chain pairs** — so a residue's contacts
across the L2 dimer interface and between dimers count, not only those within one chain. The large-subunit
chains are picked by entity (the polymer entity whose chains are longest), never by hard-coded chain id.

Author residue numbers are spinach rbcL numbering. They are mapped to 0-based alignment columns through the
spinach tip's own column map in the logp dump (``Spinacia oleracea``; residue k of its ORF sits at column
``node_col[k]``), because the spinach residue number equals the column only up to 468. The mapping is
checked: the 8RUC residue identity must match the spinach tip at >= 99% of resolved residues, else exit.

Output ``8ruc_min_dist.npz``: ``dist`` (492, 492) float32, NaN where either column has no resolved
spinach residue; ``resolved`` (492,) bool; ``meta`` json (pdb id, assembly, chains, identity, cif sha256).
Laptop-runnable (Biopython + numpy); used by ``effect_shifts.py`` (Analysis 3).

    structure_distances.py --cif data/structure/8RUC-assembly1.cif --dump data/bundle/logp.rbcL.npz \
        --spinach 658706e6c9a1f5958b82 --out data/structure/8ruc_min_dist.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import warnings

import numpy as np

N_SITES = 492


def large_subunit_chains(cif_path):
    """(structure model, [chain ids], polymer map) for the large subunit: the polymer entity with the longest
    chains. The polymer map {(chain, author residue number): (comp id, one-letter)} comes from
    ``_pdbx_poly_seq_scheme`` + the entity's canonical sequence, so modified polymer residues are kept with
    their parent letter (8RUC's carbamylated active-site Lys201 is the HETATM KCX -> K) and ligands are not."""
    from Bio.PDB import MMCIFParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict

    d = MMCIF2Dict(cif_path)

    def col(key):
        v = d[key]
        return [v] if isinstance(v, str) else v

    can = {e: "".join(c.split()) for e, c in zip(col("_entity_poly.entity_id"),
                                                 col("_entity_poly.pdbx_seq_one_letter_code_can"))}
    polymap = {}
    for ent, seq_id, strand, auth, mon in zip(col("_pdbx_poly_seq_scheme.entity_id"),
                                              col("_pdbx_poly_seq_scheme.seq_id"),
                                              col("_pdbx_poly_seq_scheme.pdb_strand_id"),
                                              col("_pdbx_poly_seq_scheme.auth_seq_num"),
                                              col("_pdbx_poly_seq_scheme.mon_id")):
        if auth not in ("?", "."):
            polymap[(strand, int(auth))] = (mon, can[ent][int(seq_id) - 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MMCIFParser(QUIET=True).get_structure("8ruc", cif_path)[0]

    def n_res(cid):
        return sum(1 for r in model[cid] if (cid, r.id[1]) in polymap)

    strands = zip(col("_entity_poly.entity_id"), col("_entity_poly.pdbx_strand_id"))
    best = max(strands, key=lambda es: max(n_res(c) for c in es[1].split(",")))
    return model, best[1].split(","), polymap


def spinach_columns(dump_path, spinach_id):
    """Spinach tip's ORF residues and their 0-based alignment columns from the logp dump."""
    z = np.load(dump_path, allow_pickle=False)
    node_id = z["node_id"].astype("U20")
    hit = np.where(node_id == spinach_id)[0]
    if hit.size != 1:
        sys.exit(f"structure_distances: spinach node {spinach_id} not found in {dump_path}")
    i = int(hit[0])
    a = int(z["node_aa"][i])
    seq = "".join(z["aa_ref"][z["aa_off"][a]:z["aa_off"][a + 1]].astype("U1"))
    cols = z["node_col"][z["node_off"][i]:z["node_off"][i + 1]].astype(np.int64)
    return seq, cols


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif", required=True, help="pinned 8RUC-assembly1.cif")
    ap.add_argument("--dump", required=True, help="logp.npz (for the spinach tip's column map)")
    ap.add_argument("--spinach", default="658706e6c9a1f5958b82", help="node_id of the Spinacia oleracea tip")
    ap.add_argument("--min-identity", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    model, chains, polymap = large_subunit_chains(args.cif)
    seq, cols = spinach_columns(args.dump, args.spinach)

    # residue number n (spinach numbering, 1-based) -> column of spinach ORF residue n-1; check identity
    per_chain = []                                                    # per chain: (cols, heavy-atom coords, owner)
    match = total = 0
    resolved = np.zeros(N_SITES, dtype=bool)
    for cid in chains:
        rcol, coords, owner = [], [], []
        for r in model[cid]:
            n = r.id[1]
            mon, one = polymap.get((cid, n), (None, None))
            if mon != r.get_resname() or not 1 <= n <= len(seq):     # ligand / water / off the spinach ORF
                continue
            total += 1
            match += one == seq[n - 1]
            c = int(cols[n - 1])
            heavy = [a.coord for a in r if a.element != "H"]
            if not heavy:
                continue
            resolved[c] = True
            rcol.append(c)
            owner.extend([len(rcol) - 1] * len(heavy))
            coords.extend(heavy)
        per_chain.append((np.asarray(rcol), np.asarray(coords, dtype=np.float32), np.asarray(owner)))
    identity = match / max(total, 1)
    print(f"8RUC large-subunit chains: {chains}  residue identity vs spinach tip: {identity:.4f} "
          f"({match}/{total})", flush=True)
    if identity < args.min_identity:
        sys.exit(f"structure_distances: identity {identity:.4f} < {args.min_identity}; column mapping is wrong")

    # min heavy-atom distance between every residue pair, minimized over all (chain, chain) pairs
    from scipy.spatial import cKDTree
    dist = np.full((N_SITES, N_SITES), np.inf, dtype=np.float32)
    trees = [cKDTree(xyz) for _, xyz, _ in per_chain]
    cutoff = 40.0                                                     # beyond this the exact value is irrelevant
    for a, (cola, xyza, owna) in enumerate(per_chain):
        for b, (colb, xyzb, ownb) in enumerate(per_chain):
            if b < a:
                continue
            sdm = trees[a].sparse_distance_matrix(trees[b], cutoff, output_type="coo_matrix")
            ra = cola[owna[sdm.row]]
            rb = colb[ownb[sdm.col]]
            d = sdm.data.astype(np.float32)
            # an exact 0 (same atom) is dropped by the sparse matrix; same-residue pairs are 0 by definition
            np.minimum.at(dist, (ra, rb), d)
            np.minimum.at(dist, (rb, ra), d)
    idx = np.where(resolved)[0]
    dist[idx, idx] = 0.0
    dist[np.isinf(dist)] = cutoff                                     # resolved but > cutoff apart: clamp
    dist[~resolved, :] = np.nan
    dist[:, ~resolved] = np.nan

    sha = hashlib.sha256(pathlib.Path(args.cif).read_bytes()).hexdigest()
    meta = {"pdb": "8RUC", "assembly": 1, "large_chains": chains, "identity_vs_spinach": round(identity, 4),
            "n_resolved_columns": int(resolved.sum()), "distance": "min heavy-atom, min over L-chain pairs",
            "clamp_A": cutoff, "spinach_node": args.spinach, "cif_sha256": sha}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, dist=dist, resolved=resolved, meta=np.asarray(json.dumps(meta)))
    off = dist[np.triu_indices(N_SITES, 1)]
    off = off[np.isfinite(off)]
    print(f"WROTE {args.out}  resolved columns={int(resolved.sum())}  "
          f"pairs <5 A: {int((off < 5).sum())}  <8 A: {int((off < 8).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
