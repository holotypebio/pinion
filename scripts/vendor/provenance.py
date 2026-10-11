"""Deterministic per-node provenance ids.

A node's id is a hash of (analysis, node name) so that any derived artifact — a FASTA
header, a training/eval JSONL record — can be joined back to its node in the canonical
labeled Auspice tree (which carries ligand, train/test split, sequence, ancestry).

The id is:
  - DETERMINISTIC: recomputable anywhere (analysis, name) is known, so the reverse map
    id -> node metadata is rebuilt from the trees; no registry needed.
  - OPAQUE: reveals neither the analysis nor the ligand, so it is safe to embed in the
    training JSONL without leaking information the model must not see.
  - NAMESPACED by analysis, so node names that repeat across trees (every tree has a
    NODE_0000) do not collide.

CROSS-REPO CONTRACT: this exact spec (separator "|", sha256, 20 hex chars) must match the
consumer (pinocchio). tests/test_provenance.py pins a fixed vector; keep the two in sync.
"""

import hashlib

_HEX = 20  # 80 bits — collision-free at ~1e8 nodes


def node_id(analysis: str, name: str) -> str:
    """Stable opaque id for a node ``name`` within dataset ``analysis``."""
    return hashlib.sha256(f"{analysis}|{name}".encode()).hexdigest()[:_HEX]
