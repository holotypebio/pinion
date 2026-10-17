"""Trellis-v2 lattice primitives for the trellis/ analysis (numpy + the ``trellis`` package; no torch).

A faithful port of the contour code paths that produced the committed lattice report cards (contour
``5e98948``: ``contour/{manifest_v2,data,phylo,genealogy,substitution,mlm_stream,cluster,readout}.py`` and the
keyframe sampling + fold of ``scripts/report_card_v2.py`` / ``scripts/fit_readout.py``), so this repo rebuilds
the training corpus, the thinned MLM corpora and the eval sets without the contour research repo. Every RNG
call, iteration order and tie-break is kept as contour has it; ``check_against_contour.py`` asserts the outputs
equal contour's caches.

Inputs are a local mirror of ``s3://pegasus-training-data/trellis-trajectories-v2/`` (``parameters.json`` plus
``<dir_name>/{auspice.json, forwards-{train,test}-000.tar.zst}``), fetched by ``fetch_upstream.py``.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

L_AA = 18                     # residues per protein
L_NT = 3 * L_AA               # 54 nt
NC = 3 * L_NT                 # 162 single-nt candidates
NUCLEOTIDES = "ACGT"
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"           # contour/manifold token order (trellis AA_INDEX)
AA_TO_ID = {a: i for i, a in enumerate(AA_ORDER)}
MUT_ORDER = ("AC", "AG", "AT", "CA", "CG", "CT", "GA", "GC", "GT", "TA", "TC", "TG")
_MUT_INDEX = {m: i for i, m in enumerate(MUT_ORDER)}
NONSENSE, SYNONYMOUS, NONSYN = -2, -1, 0    # candidate role classes
TEMPERATURE = 1.0
V2_PREFIX = "trellis-trajectories-v2"
FAMILIES = ("simple", "complex")
SEEN_ARMS = ("train_indep", "train_phylo", "clade", "trajectory")
ARMS = SEEN_ARMS + ("ligand",)


# --- trellis (genetic code + the fold oracle) -------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _trellis():
    try:
        import trellis
        return trellis
    except ImportError:
        repo = os.environ.get("TRELLIS_REPO")
        if repo and repo not in sys.path:
            sys.path.insert(0, repo)
        import trellis
        return trellis


@functools.lru_cache(maxsize=None)
def translate(dna: str) -> str:
    _trellis()
    from trellis.genetic_code import translate as _t
    return _t(dna)


def candidates(dna: str):
    """The 162 ``(mutant_dna, pos, ref, alt)`` in trellis order (position-major, then ACGT alt)."""
    _trellis()
    from trellis.genetic_code import single_nt_mutations
    return single_nt_mutations(dna)


def target_index(dna: str, child: str) -> int:
    """Index of the single-nt ``child`` among the 162 candidates off ``dna`` (trellis order)."""
    diff = [i for i, (a, b) in enumerate(zip(dna, child)) if a != b]
    if len(diff) != 1 or len(dna) != len(child):
        raise ValueError("child is not a single-nucleotide neighbour of dna")
    i = diff[0]
    return 3 * i + [b for b in NUCLEOTIDES if b != dna[i]].index(child[i])


@dataclass(frozen=True)
class CandidateStructure:
    parent: str
    unique_sense: list          # [parent, distinct nonsyn sense mutants...] (contour readout.candidate_structure)
    sense_index: np.ndarray     # (162,) index into unique_sense, or NONSENSE / SYNONYMOUS
    mut_idx: np.ndarray         # (162,) int8 index into MUT_ORDER

    @property
    def roles(self) -> np.ndarray:
        """(162,) role class: NONSENSE / SYNONYMOUS / NONSYN (0)."""
        return np.where(self.sense_index >= 0, NONSYN, self.sense_index).astype(np.int8)


@functools.lru_cache(maxsize=200_000)
def candidate_structure(dna: str) -> CandidateStructure:
    parent = translate(dna)
    unique, index_of = [parent], {parent: 0}
    si = np.empty(NC, np.int64)
    mi = np.empty(NC, np.int8)
    for i, (mut, _, ref, alt) in enumerate(candidates(dna)):
        mi[i] = _MUT_INDEX[ref + alt]
        a2 = translate(mut)
        if "*" in a2:
            si[i] = NONSENSE
        elif a2 == parent:
            si[i] = SYNONYMOUS
        else:
            if a2 not in index_of:
                index_of[a2] = len(unique)
                unique.append(a2)
            si[i] = index_of[a2]
    return CandidateStructure(parent, unique, si, mi)


def cand_index(dna: str) -> tuple[np.ndarray, np.ndarray]:
    """(cand_p, cand_v): the AA position of each candidate's protein move (or SYNONYMOUS / NONSENSE) and its
    variant AA id (0 where cand_p < 0) — contour ``mlm.cand_index``."""
    parent = translate(dna)
    cp = np.empty(NC, np.int64)
    cv = np.zeros(NC, np.int64)
    for i, (mut, _, _, _) in enumerate(candidates(dna)):
        a2 = translate(mut)
        if "*" in a2:
            cp[i] = NONSENSE
        elif a2 == parent:
            cp[i] = SYNONYMOUS
        else:
            p = next(k for k, (u, w) in enumerate(zip(parent, a2)) if u != w)
            cp[i], cv[i] = p, AA_TO_ID[a2[p]]
    return cp, cv


# --- the v2 manifest ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ligand:
    id: int
    sequence: str
    family: str
    shape: str
    positions: tuple
    ne: int
    split: str
    q_by_name: dict

    @property
    def key(self) -> str:
        return f"q{self.id}"

    def dir_name(self, source: str) -> str:
        return f"trellis-18aa-{self.sequence}-{self.shape}-ne{self.ne}-q{self.id}-{source}"

    @property
    def q_vector(self) -> np.ndarray:
        return np.array([self.q_by_name[m] for m in MUT_ORDER], dtype=np.float64)


def load_manifest(path) -> dict:
    """``parameters.json`` -> {id: Ligand}; mutation rates read BY NAME into MUT_ORDER."""
    out = {}
    for e in json.loads(Path(path).read_text()):
        rates = e["mutation_rates"]
        assert set(rates) == set(MUT_ORDER), f"ligand {e['id']}: bad mutation_rates keys"
        lp = Ligand(id=int(e["id"]), sequence=e["sequence"], family=e["family"], shape=e["shape"],
                    positions=tuple((int(x), int(y)) for x, y in e["positions"]), ne=int(e["ne"]),
                    split=e["split"], q_by_name={m: float(rates[m]) for m in MUT_ORDER})
        assert lp.id not in out, f"duplicate ligand id {lp.id}"
        out[lp.id] = lp
    return out


def manifest_ids(man: dict, *, split=None, family=None) -> list:
    return [i for i in sorted(man) if (split is None or man[i].split == split)
            and (family is None or man[i].family == family)]


def by_key(man: dict, key: str) -> Ligand:
    return man[int(key[1:])]


# --- upstream files ----------------------------------------------------------------------------------------

def upstream_file(root, lp: Ligand, source: str, name: str) -> Path:
    return Path(root) / lp.dir_name(source) / name


def _parse_fasta_frames(text: str) -> list:
    frames, seq, started = [], [], False
    for line in text.splitlines():
        if line.startswith(">"):
            if started:
                frames.append("".join(seq))
                seq = []
            started = True
        elif line.strip():
            seq.append(line.strip())
    if started:
        frames.append("".join(seq))
    return frames


def indep_trajectories(root, lp: Ligand, split: str) -> list:
    """Every indep trajectory's DNA frames for a within-ligand shard split, in contour's member order
    (sorted shard paths, then sorted tar member names)."""
    import zstandard as zstd

    d = Path(root) / lp.dir_name("indep")
    paths = sorted(d.glob(f"forwards-{split}-*.tar.zst"))
    if not paths:
        raise FileNotFoundError(f"no indep {split} shard under {d}")
    out = []
    for p in paths:
        with open(p, "rb") as fh:
            raw = zstd.ZstdDecompressor().stream_reader(fh).read()
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            for member in sorted(tar.getnames()):
                if member.endswith(".fasta"):
                    out.append(_parse_fasta_frames(tar.extractfile(member).read().decode()))
    return out


def load_auspice(root, lp: Ligand) -> dict:
    with open(upstream_file(root, lp, "phylo", "auspice.json")) as fh:
        return json.load(fh)


# --- phylo transitions + genealogy (contour phylo.py / genealogy.py) ----------------------------------------

def _apply(seq: str, muts) -> str:
    s = list(seq)
    for m in muts:                       # "G49C": ref, 1-based position, alt
        s[int(m[1:-1]) - 1] = m[-1]
    return "".join(s)


def _nuc(node) -> list:
    return node.get("branch_attrs", {}).get("mutations", {}).get("nuc", [])


def _label(node):
    return node.get("node_attrs", {}).get("train_test", {}).get("value")


def phylo_transitions(auspice: dict, split=None) -> list:
    """Single-nt branch transitions ``(parent_dna, child_dna)``, keeping branches whose CHILD carries
    ``split`` (all if None), in contour's stack-DFS order."""
    tree = auspice["tree"]
    root_seq = _apply(auspice["root_sequence"]["nuc"], _nuc(tree))
    out, stack = [], [(tree, root_seq)]
    while stack:
        node, pseq = stack.pop()
        for child in node.get("children") or []:
            cseq = _apply(pseq, _nuc(child))
            single = len(cseq) == len(pseq) and sum(a != b for a, b in zip(pseq, cseq)) == 1
            if single and (split is None or _label(child) == split):
                out.append((pseq, cseq))
            stack.append((child, cseq))
    return out


@dataclass(frozen=True)
class Genealogy:
    parent: np.ndarray       # (N,) int32, -1 at root
    tin: np.ndarray
    tout: np.ndarray
    is_test: np.ndarray
    has_event: np.ndarray
    seq_dna: list

    @property
    def n(self) -> int:
        return len(self.parent)


def build_genealogy(auspice: dict) -> Genealogy:
    """The node index of contour ``genealogy.build_index`` (preorder via a stack with reversed children; one nuc
    mutation per non-root branch; clade contiguity), restricted to the fields the substitution table needs."""
    tree = auspice["tree"]
    root_dna = _apply(auspice["root_sequence"]["nuc"], _nuc(tree))
    parent, tin, tout, labels, seqs = [], [], [], [], []
    clock = 0
    stack = [(tree, root_dna, -1, False)]
    while stack:
        node, dna, par, closing = stack.pop()
        if closing:
            tout[node] = clock
            continue
        i = len(parent)
        tin.append(clock); tout.append(-1); clock += 1
        if par >= 0 and len(_nuc(node)) != 1:
            raise ValueError(f"branch into {node.get('name')!r} has {len(_nuc(node))} nuc mutations")
        label = (node.get("node_attrs", {}).get("train_test") or {}).get("value") or "train"
        if par >= 0 and labels[par] == "test" and label != "test":
            raise ValueError(f"held-out -> seen edge into {node.get('name')!r}")
        parent.append(par); labels.append(label); seqs.append(dna)
        stack.append((i, dna, par, True))
        for c in reversed(node.get("children") or []):
            stack.append((c, _apply(dna, _nuc(c)), i, False))
    parent = np.array(parent, np.int32)
    return Genealogy(parent=parent, tin=np.array(tin, np.int32), tout=np.array(tout, np.int32),
                     is_test=np.array([s == "test" for s in labels]), has_event=parent >= 0, seq_dna=seqs)


def val_clade_mask(g: Genealogy, *, frac: float = 0.1, seed: int = 0, min_size: int = 20,
                   max_size=None) -> np.ndarray:
    """Seeded, disjoint validation sub-clades of the seen region (contour ``substitution.val_clade_mask``)."""
    train_node = ~g.is_test & g.has_event
    tt = np.sort(g.tin[train_node])
    sub_cnt = np.searchsorted(tt, g.tout) - np.searchsorted(tt, g.tin)
    target = int(frac * int(train_node.sum()))
    if max_size is None:
        max_size = max(4 * min_size, target // 4)
    ok = (sub_cnt >= min_size) & (sub_cnt <= max_size) & (~g.is_test)
    cand = np.flatnonzero(ok)
    np.random.default_rng(seed).shuffle(cand)
    val = np.zeros(g.n, bool)
    covered = np.zeros(g.n, bool)
    got = 0
    for a in cand:
        if covered[a]:
            continue
        m = (g.tin >= g.tin[a]) & (g.tin < g.tout[a])
        if (m & covered).any():
            continue
        val |= m & train_node
        covered |= m
        got += int((m & train_node).sum())
        if got >= target:
            break
    return val


# --- substitution tables (contour substitution.py) --------------------------------------------------------

@dataclass(frozen=True)
class Table:
    """One ligand's substitution instances: parent keyframes + per-instance realized candidate and split."""

    ligand: str
    kf_dna: list            # (K,) parent DNA keyframes
    kf_ptr: np.ndarray      # (I,) instance -> keyframe row
    child: list             # (I,) child DNA
    m0: np.ndarray          # (I,) realized candidate index (trellis order)
    is_test: np.ndarray
    is_val: np.ndarray
    sister: np.ndarray      # train branch sharing a keyframe with a test branch (the leak contour drops)
    source: np.ndarray      # (I,) "phylo" | "indep"

    @property
    def n(self) -> int:
        return len(self.kf_ptr)

    def train_mask(self) -> np.ndarray:
        return ~self.is_test & ~self.is_val & ~self.sister

    def val_mask(self) -> np.ndarray:
        return self.is_val & ~self.sister


def phylo_table(g: Genealogy, key: str, *, val_frac: float = 0.1, seed: int = 0) -> Table:
    pairs = sorted((int(g.parent[j]), j) for j in range(g.n) if g.has_event[j])
    x0s = sorted({x0 for x0, _ in pairs})
    row_of = {x0: r for r, x0 in enumerate(x0s)}
    val_node = val_clade_mask(g, frac=val_frac, seed=seed)
    x0_has_test = {x0: False for x0 in x0s}
    for x0, c in pairs:
        if g.is_test[c]:
            x0_has_test[x0] = True
    child = np.array([c for _, c in pairs], np.int64)
    return Table(
        ligand=key, kf_dna=[g.seq_dna[x0] for x0 in x0s],
        kf_ptr=np.array([row_of[x0] for x0, _ in pairs], np.int32),
        child=[g.seq_dna[c] for _, c in pairs],
        m0=np.array([target_index(g.seq_dna[x0], g.seq_dna[c]) for x0, c in pairs], np.int16),
        is_test=g.is_test[child], is_val=val_node[child],
        sister=np.array([(not g.is_test[c]) and x0_has_test[x0] for x0, c in pairs], bool),
        source=np.full(len(pairs), "phylo"))


def indep_table(trajs: list, key: str, *, n_max=2000, val_frac: float = 0.1, seed: int = 0) -> Table:
    """contour ``substitution._indep_table_from_trajs``: val holds out whole trajectories; ``n_max`` transitions
    are subsampled (sorted) with the same generator, after the val draw."""
    rng = np.random.default_rng(seed)
    val_traj = set(rng.choice(len(trajs), size=max(1, int(val_frac * len(trajs))), replace=False))
    trans = [(ti, j) for ti, t in enumerate(trajs) for j in range(len(t) - 1)]
    if n_max is not None and len(trans) > n_max:
        trans = [trans[i] for i in sorted(rng.choice(len(trans), size=n_max, replace=False))]
    frames, frame_of, kf_ptr, child, m0, is_val = [], {}, [], [], [], []
    for ti, j in trans:
        par, ch = trajs[ti][j], trajs[ti][j + 1]
        if par not in frame_of:
            frame_of[par] = len(frames)
            frames.append(par)
        kf_ptr.append(frame_of[par]); child.append(ch)
        m0.append(target_index(par, ch)); is_val.append(ti in val_traj)
    z = np.zeros(len(kf_ptr), bool)
    return Table(ligand=key, kf_dna=frames, kf_ptr=np.array(kf_ptr, np.int32), child=child,
                 m0=np.array(m0, np.int16), is_test=z.copy(), is_val=np.array(is_val, bool), sister=z.copy(),
                 source=np.full(len(kf_ptr), "indep"))


def concat_tables(parts: list) -> Table:
    off, kf_ptr = 0, []
    for p in parts:
        kf_ptr.append(p.kf_ptr + off)
        off += len(p.kf_dna)
    return Table(ligand=parts[0].ligand, kf_dna=[k for p in parts for k in p.kf_dna],
                 kf_ptr=np.concatenate(kf_ptr).astype(np.int32), child=[c for p in parts for c in p.child],
                 m0=np.concatenate([p.m0 for p in parts]), is_test=np.concatenate([p.is_test for p in parts]),
                 is_val=np.concatenate([p.is_val for p in parts]), sister=np.concatenate([p.sister for p in parts]),
                 source=np.concatenate([p.source for p in parts]))


def mixed_table(root, lp: Ligand, *, n_max=2000, val_frac: float = 0.1, seed: int = 0) -> Table:
    """contour ``--corpus mixed``: the phylo table then the indep (train shard) table, concatenated."""
    ph = phylo_table(build_genealogy(load_auspice(root, lp)), lp.key, val_frac=val_frac, seed=seed)
    ind = indep_table(indep_trajectories(root, lp, "train"), lp.key, n_max=n_max, val_frac=val_frac, seed=seed)
    return concat_tables([ph, ind])


# --- MLM streams + dereplication (contour mlm_stream.py / cluster.py) --------------------------------------

def encode_protein(protein: str) -> list:
    return [AA_TO_ID[a] for a in protein]


def full_stream(tables: dict, names: list) -> tuple[np.ndarray, list]:
    """Every training keyframe, instance-weighted: (tokens (N,18) uint8, ligand key per row). ``names`` in
    contour's order (``sorted(tables)``)."""
    toks, ligs = [], []
    for name in names:
        t = tables[name]
        rows = np.flatnonzero(t.train_mask())
        kf_tok = np.array([encode_protein(translate(k)) for k in t.kf_dna], np.uint8)
        toks.append(kf_tok[t.kf_ptr[rows]])
        ligs.extend([name] * len(rows))
    return np.concatenate(toks), ligs


def dereplicate(tokens: np.ndarray, d: int, counts=None) -> np.ndarray:
    n = len(tokens)
    if n == 0:
        return np.zeros(0, np.int64)
    if d <= 0:
        return np.arange(n, dtype=np.int64)
    order = np.arange(n) if counts is None else np.argsort(-np.asarray(counts), kind="stable")
    assigned = np.zeros(n, bool)
    reps = []
    for i in order:
        if assigned[i]:
            continue
        assigned[i] = True
        reps.append(int(i))
        rest = np.flatnonzero(~assigned)
        if rest.size:
            close = rest[(tokens[rest] != tokens[i]).sum(1) <= d]
            assigned[close] = True
    return np.sort(np.array(reps, np.int64))


def unique_reps(tokens: np.ndarray, d: int) -> np.ndarray:
    if len(tokens) == 0:
        return tokens[:0]
    uniq, cnt = np.unique(tokens, axis=0, return_counts=True)
    return uniq[dereplicate(uniq, d, counts=cnt)]


def clustered_stream(tokens: np.ndarray, ligs: list, d: int, lig_order: list) -> tuple[np.ndarray, list]:
    """Per-ligand greedy Hamming-``d`` dereplication of the full stream, one representative per cluster.
    ``lig_order`` is contour's dense conditioner order (the ligand-file order)."""
    ligs = np.asarray(ligs)
    toks, out = [], []
    for key in lig_order:
        reps = unique_reps(tokens[ligs == key], d)
        toks.append(reps)
        out.extend([key] * len(reps))
    return np.concatenate(toks), out


def identity_to_d(theta: float) -> int:
    return round((1.0 - theta) * L_AA)


# --- eval keyframe sampling (contour scripts/report_card_v2.py) --------------------------------------------

def sense(pairs: list) -> list:
    return [(p, c) for p, c in pairs if "*" not in translate(p)]


def sample(pairs: list, n: int, seed: int) -> list:
    if n and len(pairs) > n:
        idx = np.random.default_rng(seed).choice(len(pairs), n, replace=False)
        pairs = [pairs[i] for i in idx]
    return pairs


def indep_pairs(root, lp: Ligand, split: str) -> list:
    return [(t[j], t[j + 1]) for t in indep_trajectories(root, lp, split) for j in range(len(t) - 1)
            if sum(a != b for a, b in zip(t[j], t[j + 1])) == 1]


ARM_SEED_OFFSET = {"train_indep": 1, "train_phylo": 1, "clade": 2, "trajectory": 3, "ligand": 5}


def faithful_arm_pairs(root, lp: Ligand, arm: str, n: int, seed: int) -> list:
    """contour ``_arm_pairs_v2``: the train/clade/trajectory arms read the ligand's shards/tree directly."""
    s = seed + ARM_SEED_OFFSET[arm]
    if arm == "train_indep":
        return sample(sense(indep_pairs(root, lp, "train")), n, s)
    if arm == "train_phylo":
        return sample(sense(phylo_transitions(load_auspice(root, lp), "train")), n, s)
    if arm == "clade":
        return sample(sense(phylo_transitions(load_auspice(root, lp), "test")), n, s)
    if arm in ("trajectory", "ligand"):
        return sample(sense(indep_pairs(root, lp, "test")), n, s)
    raise ValueError(arm)


def trained_arm_pairs(root, lp: Ligand, table: Table, arm: str, n: int, seed: int) -> list:
    """The in-sample definition for the trained-ligand draw: the train arms sample the instances the model
    actually trained on (``table.train_mask()`` rows of that source); the held-out arms are contour's."""
    s = seed + ARM_SEED_OFFSET[arm]
    if arm in ("train_indep", "train_phylo"):
        src = "indep" if arm == "train_indep" else "phylo"
        rows = np.flatnonzero(table.train_mask() & (table.source == src))
        pairs = [(table.kf_dna[table.kf_ptr[r]], table.child[r]) for r in rows]
        return sample(sense(pairs), n, s)
    return faithful_arm_pairs(root, lp, arm, n, seed)


def pick_faithful(man: dict, seen: int, heldout: int, seed: int = 0) -> dict:
    """contour's ligand draw: ONE ``default_rng(seed)`` over (simple seen, simple ood, complex seen, complex
    ood), each from the manifest's full train / ood_test split (NOT the trained subset)."""
    rng = np.random.default_rng(seed)

    def pick(fam, split, k):
        ids = manifest_ids(man, split=split, family=fam)
        return [ids[i] for i in sorted(rng.choice(len(ids), min(k, len(ids)), replace=False))]

    return {fam: {"seen": pick(fam, "train", seen), "ood": pick(fam, "ood_test", heldout)} for fam in FAMILIES}


def keyframe_hash(kfs: list) -> str:
    """contour's fold-cache key: sha1 of the concatenated keyframes, first 16 hex."""
    return hashlib.sha1("".join(kfs).encode()).hexdigest()[:16]


# --- the fold oracle + exact ceiling ------------------------------------------------------------------------

_LIG_GEOM: dict = {}


def register(lp: Ligand) -> None:
    _LIG_GEOM[lp.key] = (lp.sequence, lp.positions)


@functools.lru_cache(maxsize=None)
def _ligand(key: str):
    _trellis()
    from trellis.ligand import create_ligand_from_positions
    seq, pos = _LIG_GEOM[key]
    return create_ligand_from_positions(seq, pos)


@functools.lru_cache(maxsize=1)
def _mj():
    _trellis()
    from trellis.energy import load_mj_matrix
    return load_mj_matrix()


@functools.lru_cache(maxsize=4)
def _db(key: str):
    _trellis()
    from trellis.fold_enum import enumerate_conformations
    return enumerate_conformations(L_AA, _ligand(key))


def selection_coefficients(dna: str, key: str) -> np.ndarray:
    """Δg per candidate (162,) float32: -inf nonsense, 0 synonymous, g(mutant) - g(parent) otherwise."""
    _trellis()
    from trellis.fitness import compute_fitness_batch
    st = candidate_structure(dna)
    res = compute_fitness_batch(list(st.unique_sense), _ligand(key), _mj(), TEMPERATURE, db=_db(key))
    scores = np.array([r.fitness for r in res], float)
    dg = np.where(st.sense_index == NONSENSE, -np.inf,
                  np.where(st.sense_index == SYNONYMOUS, 0.0, scores[np.maximum(st.sense_index, 0)] - scores[0]))
    return dg.astype(np.float32)


def _fold_one(task):
    dna, key = task
    return selection_coefficients(dna, key)


def fold_dg(kfs: list, key: str, cores: int) -> np.ndarray:
    """(K,162) Δg, fork-pooled like contour ``fit_readout._true_dg`` (the ligand DB is warmed before forking)."""
    tasks = [(k, key) for k in kfs]
    if cores > 1 and len(tasks) > 1:
        import multiprocessing as mp
        _db(key); _mj()
        with mp.get_context("fork").Pool(cores) as pool:
            return np.stack(pool.map(_fold_one, tasks, chunksize=max(1, len(tasks) // (cores * 8))))
    return np.stack([_fold_one(t) for t in tasks])


def p_true(lp: Ligand, kf: str, dg: np.ndarray) -> np.ndarray:
    """The exact v2 next-substitution distribution: μ = the ligand's drawn q by mutation type, the continuous
    haploid fixation law at the ligand's Ne, nonsense at 0 (contour ``_exact_p_true``)."""
    _trellis()
    from trellis.sswm import fixation_probability_haploid
    st = candidate_structure(kf)
    pfix = np.array([0.0 if st.sense_index[i] == NONSENSE else fixation_probability_haploid(float(dg[i]), float(lp.ne))
                     for i in range(NC)])
    pfix = pfix * lp.q_vector[st.mut_idx]
    total = pfix.sum()
    return pfix / total if total > 0 else pfix
