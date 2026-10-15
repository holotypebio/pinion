#!/usr/bin/env python3
"""How much does sequence *context* determine the next rbcL substitution?

Fit a context-free **site-specific additive baseline** and compare its held-out next-substitution
prediction against the frozen contextual model (the committed eval bundle) and a shared mutation-only
(gamma=0) null, all over the identical candidate pools with the identical mutation supply mu.

    F_add(x) = sum_i beta_i(x_i),   gamma_add(i: r->v) = beta_i(v) - beta_i(r)
    P(m | x) = mu(m) * phi(gamma(m)) / sum_m' mu(m') * phi(gamma(m')),   phi(g) = g / (1 - e^-g)

The additive model keeps per-site residue preferences and the exact same mu and phi as the contextual
model, but cannot let one residue change another's score; the paired information gain Delta I =
I_full - I_add is the extra predictive information the sequence background buys beyond fixed site
preferences. See notes/2026-10-14-rubisco-context-dependence-spec.md, Analysis 1.

Everything here runs on a laptop CPU. The ONLY model-derived input is the contextual mutation supply
mu, which is the frozen model's DNA-only MuHead (vendored, no ESM-C trunk) evaluated per parent ORF;
the frozen contextual model's held-out numbers are read from the committed bundle
(``rubisco/source-data/fitness-effects/{strat,dfe}.json``), which already reproduces +2.40 nats.

Usage:
    context_gain.py run --corpus data/substitutions.jsonl.zst --auspice data/auspice/rbcL.auspice.json \
        --weights data/weights/rubisco.safetensors --full-bundle source-data/fitness-effects \
        --out-context source-data/context --out-bundle source-data/fitness-effects [--seed 0]
    context_gain.py self-test

Dependencies: numpy, torch (CPU, for the MuHead forward + the beta fit), safetensors; ``zstandard`` is
imported lazily inside the corpus reader. Vendored primitives live in ``scripts/vendor/`` (candidate
enumeration, the MuHead, the parent ORF/alignment-column map).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

# Vendored, pinned copies of the upstream primitives (see scripts/vendor/VENDORED.md). The repo root is
# two levels up from this file (rubisco/scripts/context_gain.py).
_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "scripts" / "vendor"))
from candidates import enumerate_nt_candidates                       # noqa: E402  3L single-nt moves + role + mu_type
from build_substitutions import parent_orf_and_map                   # noqa: E402  (orf_nt, orf_aa, codon_map)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA20)}
N_AA = 20
DNA_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
DNA_PAD = 4
N_WINDOW_CODONS = 492                                                # rbcL aa-alignment window (root_sequence = 1476 nt)


# ----------------------------------------------------------------------------------------------------
# math: the Kimura fixation weight and the per-event metrics, matching manifold exactly
# ----------------------------------------------------------------------------------------------------

def log_phi(gamma: np.ndarray) -> np.ndarray:
    """log phi(gamma), phi(g) = g/(1 - e^-g), phi(0) = 1 — numpy port of manifold.losses.readout.log_phi.

    For a = |g|, log phi = log(a) - log(1 - e^-a) + min(g, 0); near 0 the analytic series (d/dg = 1/2 at 0).
    """
    g = np.asarray(gamma, dtype=np.float64)
    ag = np.abs(g)
    a = np.clip(ag, 0.01, None)
    ordinary = np.log(a) - np.log(-np.expm1(-a)) + np.minimum(g, 0.0)
    s = np.clip(g, -0.01, 0.01)
    series = s / 2 - s**2 / 24 + s**4 / 2880
    return np.where(ag < 0.01, series, ordinary)


def info_gain(p: np.ndarray, target: int) -> float:
    """log P(target) - log(1/C) in nats (manifold.eval.metrics.info_gain)."""
    p = np.asarray(p, dtype=float)
    return float(np.log(max(p[target], 1e-30)) - np.log(1.0 / len(p)))


def rank_quantile(p: np.ndarray, target: int) -> float:
    """Midrank of the observed candidate / C (manifold.eval.metrics.rank_quantile)."""
    p = np.asarray(p, dtype=float)
    po = p[target]
    rank = float((p > po).sum()) + (float((p == po).sum()) + 1.0) / 2.0
    return rank / len(p)


def _f(x, nd=6):
    """Round for compact JSON; pass through None/non-finite as None."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


# ----------------------------------------------------------------------------------------------------
# the contextual mutation supply mu: the frozen model's DNA-only MuHead, on the laptop (MPS, else CPU)
# ----------------------------------------------------------------------------------------------------

def load_mu_head(weights_path: str):
    """Instantiate the vendored MuHead, load its weights out of the full checkpoint, and read kappa.

    Returns ``(mu_head, kappa)``. The MuHead is DNA-only (no ESM-C trunk), so this runs on a CPU; it
    reproduces the frozen model's mu (validated to ~1e-4 against the GPU dump)."""
    import torch
    from safetensors.torch import load_file
    from mu_head import MuHead

    sd_all = load_file(weights_path)
    sd = {k[len("mu_head."):]: v for k, v in sd_all.items() if k.startswith("mu_head.")}
    head = MuHead()
    missing, unexpected = head.load_state_dict(sd, strict=False)
    if missing or unexpected:
        sys.exit(f"context_gain: MuHead state mismatch missing={missing} unexpected={unexpected}")
    head.eval().float()
    kappa = float(np.exp(sd_all["readout.log_kappa"].item()))
    return head, kappa


def torch_device():
    """Device for the MuHead forward: CUDA if present, else the Apple-silicon GPU (MPS), else CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def compute_mu(head, orfs: dict[str, str], bs: int = 16, device=None) -> dict[str, np.ndarray]:
    """Per-parent mutation spectrum w = exp(u - mean(u)) (12-vector, MUT_ORDER), keyed by parent id.

    ``orfs`` maps parent id -> ungapped ORF nucleotides. Matches KappaReadout.mu_from_spectrum; a candidate's
    mu is then ``w[mu_type]``. Runs on ``device`` (default ``torch_device()``); results come back on the CPU.

    Keep ``bs`` small: the attention scores are materialized (bs x heads x L^2 at L ~1,425 nt), so memory is
    linear in bs (~2.6 GB CPU / ~4 GB MPS at 16, ~9 / ~13 GB at 64); bs=256 swapped a 32 GB laptop to a halt.
    16 is also the fastest on MPS (~100 ORF/s vs ~34 CPU; agreement ~1e-6 relative)."""
    import torch

    dev = device if device is not None else torch_device()
    head = head.to(dev)
    pids = list(orfs)
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for s in range(0, len(pids), bs):
            chunk = pids[s:s + bs]
            L = max(len(orfs[p]) for p in chunk)
            ids = torch.full((len(chunk), L), DNA_PAD, dtype=torch.long)
            mask = torch.zeros(len(chunk), L, dtype=torch.bool)
            for b, p in enumerate(chunk):
                x = torch.tensor([DNA_MAP.get(c, DNA_PAD) for c in orfs[p]], dtype=torch.long)
                ids[b, :x.numel()] = x
                mask[b, :x.numel()] = x != DNA_PAD
            u = head(ids.to(dev), mask.to(dev)).float().cpu()
            w = (u - u.mean(-1, keepdim=True)).exp().numpy()
            for p, row in zip(chunk, w):
                out[p] = row.astype(np.float64)
    return out


# ----------------------------------------------------------------------------------------------------
# the tree: per-parent residue -> alignment-column map, and per-child clade/split metadata
# ----------------------------------------------------------------------------------------------------

def _attr(node_attrs: dict, key: str):
    v = node_attrs.get(key)
    return v.get("value") if isinstance(v, dict) else v


def walk_tree(auspice: dict):
    """One descent of the labeled Auspice tree (the build_substitutions walk), collecting:

      * ``res2col[parent_id]`` — int array, ungapped residue index k -> 0-based alignment column
      * ``child_meta[child_id]`` — {split, family, clade, pathway} off the child node's node_attrs

    Node ids are read straight off ``node_attrs.node_id.value`` (= corpus parent_id/child_id), so no
    hashing is needed. Only internal nodes get a res2col (a leaf is never a parent).
    """
    root_seq = (auspice.get("root_sequence") or {}).get("nuc")
    if not root_seq:
        raise ValueError("no root_sequence.nuc in auspice JSON")
    buf = list(root_seq.upper())
    hi = len(buf)
    if hi % 3:
        raise ValueError(f"root sequence length {hi} is not a multiple of 3")

    res2col: dict[str, np.ndarray] = {}
    child_meta: dict[str, dict] = {}

    def res2col_here():
        parsed = parent_orf_and_map("".join(buf[:hi]))
        if parsed is None:
            return None
        _orf_nt, _orf_aa, codon_map = parsed                         # codon_map: window codon c -> residue k
        k2c = np.full(len(codon_map), -1, dtype=np.int32)
        for c, k in codon_map.items():
            k2c[k] = c                                               # residue k -> 0-based alignment column
        return k2c

    root = auspice["tree"]
    stack = [("descend", root, True)]
    while stack:
        kind, *payload = stack.pop()
        if kind == "ascend":
            for site, old in reversed(payload[0]):
                buf[site] = old
            continue
        node, is_root = payload
        na = node.get("node_attrs", {})
        nid = _attr(na, "node_id")
        if not is_root and nid is not None:
            child_meta[nid] = {"split": _attr(na, "train_test"), "family": _attr(na, "family"),
                               "clade": _attr(na, "clade"), "pathway": _attr(na, "pathway")}
        muts = node.get("branch_attrs", {}).get("mutations", {}).get("nuc", [])
        children = node.get("children") or []
        if children:
            undo = []
            if not is_root:
                for m in muts:
                    site = int(m[1:-1]) - 1
                    undo.append((site, buf[site]))
                    buf[site] = m[-1].upper()
            stack.append(("ascend", undo))
            if nid is not None:
                k2c = res2col_here()                                 # this node's residue->column map (it is a parent)
                if k2c is not None:
                    res2col[nid] = k2c
            for child in reversed(children):
                stack.append(("descend", child, False))
    return res2col, child_meta


# ----------------------------------------------------------------------------------------------------
# candidate pools: per unique parent, with mu and alignment-column sites attached
# ----------------------------------------------------------------------------------------------------

class Pools:
    """Candidate pools for every corpus event, grouped by unique parent ORF.

    Per unique parent (index pi) the valid pool is every single-nt move with role != -2 (nonsense excluded,
    matching the readout mask): synonymous (gamma == 0 always) and nonsynonymous. Arrays are flat over all
    parents' valid candidates, segmented by ``cand_parent``; ``nonsyn`` marks role==0. Each event (record)
    stores its parent index, the observed candidate's position within that parent's valid pool, split, and
    the child's clade metadata.
    """

    def __init__(self, corpus_path: str, res2col: dict, child_meta: dict, mu_by_parent: dict):
        import zstandard

        # 1. gather unique parents (parent_id -> orf_nt/orf_aa), and the event list in file order
        parent_orf: dict[str, tuple[str, str]] = {}
        events = []                                                  # (parent_id, sub_nt, split, child_id)
        dctx = zstandard.ZstdDecompressor()
        with open(corpus_path, "rb") as fh:
            import io
            for line in io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                pid = r["parent_id"]
                parent_orf.setdefault(pid, (r["orf_nt"], r["orf_aa"]))
                events.append((pid, r["sub_nt"], r["split"], r["child_id"]))

        self.parent_ids = list(parent_orf)
        self.parent_index = {p: i for i, p in enumerate(self.parent_ids)}

        # 2. per-parent valid pools (flat, segmented)
        site_l, ref_l, var_l, mu_l, nonsyn_l, pidx_l = [], [], [], [], [], []
        parent_slice = []                                            # (start, stop) into the flat arrays
        parent_obsmap = []                                           # per parent: full-enumerate index -> valid-pool offset
        parent_keymap = []                                           # per parent: keymap (onuc, alt) -> full-enumerate index
        for pi, pid in enumerate(self.parent_ids):
            orf_nt, orf_aa = parent_orf[pid]
            cand_pos, cand_alt, mu_type, role, keymap = enumerate_nt_candidates(orf_nt)
            k2c = res2col.get(pid)
            w = mu_by_parent.get(pid)
            if k2c is None or w is None:
                sys.exit(f"context_gain: parent {pid} missing {'res2col' if k2c is None else 'mu'}")
            start = len(site_l)
            obsmap = np.full(len(cand_pos), -1, dtype=np.int64)
            for c in range(len(cand_pos)):
                if role[c] == -2:                                    # nonsense: excluded from the valid pool
                    continue
                k = cand_pos[c]
                col = int(k2c[k]) if k < len(k2c) else -1
                if col < 0:                                          # residue in a gap codon (no column) — skip
                    continue
                obsmap[c] = len(site_l)
                site_l.append(col)
                ref_l.append(AA_IDX[orf_aa[k]])
                var_l.append(AA_IDX[cand_alt[c]])                    # syn: var == ref
                mu_l.append(w[mu_type[c]])
                nonsyn_l.append(1 if role[c] == 0 else 0)
                pidx_l.append(pi)
            parent_slice.append((start, len(site_l)))
            parent_obsmap.append(obsmap)
            parent_keymap.append(keymap)

        self.site = np.asarray(site_l, dtype=np.int64)
        self.ref = np.asarray(ref_l, dtype=np.int64)
        self.var = np.asarray(var_l, dtype=np.int64)
        self.mu = np.asarray(mu_l, dtype=np.float64)
        self.nonsyn = np.asarray(nonsyn_l, dtype=bool)
        self.cand_parent = np.asarray(pidx_l, dtype=np.int64)
        self.parent_slice = parent_slice
        self.n_sites = N_WINDOW_CODONS

        # 3. resolve each event's observed candidate to a valid-pool index
        ev_parent, ev_obs, ev_split, ev_child = [], [], [], []
        for pid, sub_nt, split, child_id in events:
            pi = self.parent_index[pid]
            onuc = int(sub_nt[1:-1]) - 1
            alt_b = sub_nt[-1]
            full_c = parent_keymap[pi].get((onuc, alt_b))
            if full_c is None:
                sys.exit(f"context_gain: observed sub {sub_nt} not a single-nt move off parent {pid}")
            vo = int(parent_obsmap[pi][full_c])
            if vo < 0:
                sys.exit(f"context_gain: observed sub {sub_nt} fell in an excluded candidate (parent {pid})")
            ev_parent.append(pi)
            ev_obs.append(vo)
            ev_split.append(split)
            ev_child.append(child_id)
        self.ev_parent = np.asarray(ev_parent, dtype=np.int64)
        self.ev_obs = np.asarray(ev_obs, dtype=np.int64)            # index into the flat valid arrays
        self.ev_split = np.asarray(ev_split, dtype=object)
        self.ev_child = ev_child
        self.child_meta = child_meta

    def event_group(self, i: int) -> str:
        """Clade key for bootstrap/validation: the child's family (fallback clade, then 'NA')."""
        m = self.child_meta.get(self.ev_child[i]) or {}
        return m.get("family") or m.get("clade") or "NA"

    def event_pathway(self, i: int) -> str:
        m = self.child_meta.get(self.ev_child[i]) or {}
        return m.get("pathway") or "NA"


# ----------------------------------------------------------------------------------------------------
# the additive baseline: fit beta by the next-substitution NLL (torch, CPU)
# ----------------------------------------------------------------------------------------------------

def _torch_log_phi(gamma):
    import torch
    ag = gamma.abs()
    a = ag.clamp_min(0.01)
    ordinary = a.log() - torch.log(-torch.expm1(-a)) + gamma.clamp_max(0.0)
    s = gamma.clamp(-0.01, 0.01)
    series = s / 2 - s.square() / 24 + s.pow(4) / 2880
    return torch.where(ag < 0.01, series, ordinary)


def fit_beta(pools: Pools, fit_mask: np.ndarray, lam: float, steps: int = 60):
    """Minimize the next-substitution NLL over the fit events, returning centered beta (n_sites x 20).

    P(m|x) over each parent's valid pool (syn + nonsyn), gamma_add = beta_i(v) - beta_i(r) for nonsyn
    (0 for syn), mu fixed to the contextual supply, phi the Kimura law. L2 on the centered beta."""
    import torch

    ref = torch.from_numpy(pools.ref)
    var = torch.from_numpy(pools.var)
    site = torch.from_numpy(pools.site)
    logmu = torch.from_numpy(np.log(np.clip(pools.mu, 1e-30, None)).astype(np.float32))
    cand_parent = torch.from_numpy(pools.cand_parent)
    ns_idx = torch.from_numpy(np.where(pools.nonsyn)[0])
    site_ns, ref_ns, var_ns = site[ns_idx], ref[ns_idx], var[ns_idx]
    P = len(pools.parent_ids)
    ev_obs = torch.from_numpy(pools.ev_obs[fit_mask])
    ev_par = torch.from_numpy(pools.ev_parent[fit_mask])

    beta = torch.zeros(pools.n_sites, N_AA, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([beta], max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        bc = beta - beta.mean(dim=1, keepdim=True)
        gns = bc[site_ns, var_ns] - bc[site_ns, ref_ns]
        logw = logmu.clone()
        logw = logw.index_add(0, ns_idx, _torch_log_phi(gns))
        pmax = torch.full((P,), float("-inf"), dtype=torch.float32)
        pmax = pmax.scatter_reduce(0, cand_parent, logw.detach(), reduce="amax", include_self=True)
        z = torch.zeros(P, dtype=torch.float32).index_add(0, cand_parent, torch.exp(logw - pmax[cand_parent]))
        logZ = pmax + torch.log(z)
        nll = (logZ[ev_par] - logw[ev_obs]).mean()
        loss = nll + lam * (bc * bc).mean()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        bc = (beta - beta.mean(dim=1, keepdim=True)).numpy()
    return bc


def gamma_additive(pools: Pools, bc: np.ndarray) -> np.ndarray:
    """Per-candidate gamma_add over the flat valid pool (0 for synonymous)."""
    g = np.zeros(len(pools.site), dtype=np.float64)
    ns = pools.nonsyn
    g[ns] = bc[pools.site[ns], pools.var[ns]] - bc[pools.site[ns], pools.ref[ns]]
    return g


# ----------------------------------------------------------------------------------------------------
# scoring: per-event P over the full and nonsyn pools, under a given candidate gamma (numpy)
# ----------------------------------------------------------------------------------------------------

def score_events(pools: Pools, gamma: np.ndarray):
    """Per-event (ig, ig_ns, rq, rq_ns) over every corpus event, for a fixed per-candidate gamma.

    ``ig``/``rq`` use the full valid pool (syn + nonsyn); ``ig_ns``/``rq_ns`` renormalize over the
    nonsyn-only pool and are None unless the observed candidate is nonsynonymous (the honest denominator,
    matching manifold.eval.card.strat_card)."""
    logw = np.log(np.clip(pools.mu, 1e-30, None)) + log_phi(gamma)
    per_parent_full = {}                                             # pi -> P over the valid pool
    per_parent_ns = {}                                              # pi -> (ns_positions, P_ns)
    out = []
    for i in range(len(pools.ev_parent)):
        pi = int(pools.ev_parent[i])
        start, stop = pools.parent_slice[pi]
        if pi not in per_parent_full:
            lw = logw[start:stop]
            lw = lw - lw.max()
            p = np.exp(lw); p /= p.sum()
            per_parent_full[pi] = p
            ns = np.where(pools.nonsyn[start:stop])[0]
            if ns.size:
                lwn = logw[start:stop][ns]
                lwn = lwn - lwn.max()
                pn = np.exp(lwn); pn /= pn.sum()
                per_parent_ns[pi] = (ns, pn)
            else:
                per_parent_ns[pi] = (ns, None)
        p = per_parent_full[pi]
        obs_local = int(pools.ev_obs[i] - start)
        ig = info_gain(p, obs_local)
        rq = rank_quantile(p, obs_local)
        ns, pn = per_parent_ns[pi]
        ig_ns = rq_ns = None
        if pn is not None:
            where = np.where(ns == obs_local)[0]
            if where.size:                                           # observed is nonsynonymous
                t = int(where[0])
                ig_ns = info_gain(pn, t)
                rq_ns = rank_quantile(pn, t)
        out.append((ig, ig_ns, rq, rq_ns))
    return out


def _parent_logZ(pools: Pools, logw: np.ndarray) -> np.ndarray:
    """Per-parent log-sum-exp of logw, vectorized over the contiguous per-parent candidate segments."""
    starts = np.array([s for (s, _) in pools.parent_slice])
    lengths = np.array([stop - s for (s, stop) in pools.parent_slice])
    pmax = np.maximum.reduceat(logw, starts)
    z = np.add.reduceat(np.exp(logw - np.repeat(pmax, lengths)), starts)
    return pmax + np.log(z)


def eval_nll(pools: Pools, bc: np.ndarray, mask: np.ndarray) -> float:
    """Mean next-substitution NLL over the masked events, for a fixed centered beta (numpy)."""
    logw = np.log(np.clip(pools.mu, 1e-30, None)) + log_phi(gamma_additive(pools, bc))
    logZ = _parent_logZ(pools, logw)
    ev = np.where(mask)[0]
    nll = logZ[pools.ev_parent[ev]] - logw[pools.ev_obs[ev]]
    return float(nll.mean())


# ----------------------------------------------------------------------------------------------------
# validation carve (whole clades) and the clade bootstrap
# ----------------------------------------------------------------------------------------------------

def carve_validation(pools: Pools, frac: float, seed: int):
    """Split the TRAIN events into fit vs validation by holding out whole families (clades), ~frac of
    train events to validation. Returns (fit_mask, val_mask, held_families)."""
    train = pools.ev_split == "train"
    groups = np.array([pools.event_group(i) if train[i] else "" for i in range(len(train))], dtype=object)
    fams = sorted({g for i, g in enumerate(groups) if train[i] and g != "NA"})
    rng = np.random.default_rng(seed)
    rng.shuffle(fams)
    n_train = int(train.sum())
    held, got = set(), 0
    counts = {f: int(((groups == f) & train).sum()) for f in fams}
    # Skip any single group that alone exceeds the target fraction (e.g. a coarse "angiosperms" clade label):
    # it would swamp the validation set and mix granularities. Accumulate normal-sized families to ~frac.
    cap = frac * n_train
    for f in fams:
        if got >= cap or counts[f] > cap:
            if got >= cap:
                break
            continue
        held.add(f); got += counts[f]
    val_mask = np.array([train[i] and groups[i] in held for i in range(len(train))])
    fit_mask = np.array([train[i] and not val_mask[i] for i in range(len(train))])
    return fit_mask, val_mask, sorted(held)


def bootstrap_delta(diffs: np.ndarray, groups: np.ndarray, B: int, seed: int):
    """Percentile 95% CI for the family-resampled mean of paired per-event diffs (clade bootstrap)."""
    uniq = np.array(sorted(set(groups.tolist())), dtype=object)
    by = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for b in range(B):
        pick = uniq[rng.integers(0, len(uniq), len(uniq))]
        idx = np.concatenate([by[g] for g in pick])
        means[b] = diffs[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------

def _strat_rows(scores, splits):
    """Figure-input strat rows (ig/ig_ns/rq/rq_ns) for the given events, matching build_fitness_effects_data."""
    rows = []
    for (ig, ig_ns, rq, rq_ns), sp in zip(scores, splits):
        rows.append({"ig": _f(ig), "ig_ns": _f(ig_ns), "rq": _f(rq), "rq_ns": _f(rq_ns), "split": sp})
    return rows


def run(args):
    root = pathlib.Path(".")
    print("walking tree ...", flush=True)
    auspice = json.loads(pathlib.Path(args.auspice).read_text())
    res2col, child_meta = walk_tree(auspice)
    print(f"  parents with maps={len(res2col)}  children with metadata={len(child_meta)}", flush=True)

    print(f"computing contextual mu (MuHead, {torch_device().type}) ...", flush=True)
    import io, zstandard
    orfs = {}
    dctx = zstandard.ZstdDecompressor()
    with open(args.corpus, "rb") as fh:
        for line in io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8"):
            line = line.strip()
            if line:
                r = json.loads(line)
                orfs.setdefault(r["parent_id"], r["orf_nt"])
    head, kappa = load_mu_head(args.weights)
    mu_by_parent = compute_mu(head, orfs)
    print(f"  mu parents={len(mu_by_parent)}  kappa={kappa:.4f}", flush=True)

    print("building candidate pools ...", flush=True)
    pools = Pools(args.corpus, res2col, child_meta, mu_by_parent)
    print(f"  events={len(pools.ev_parent)}  unique_parents={len(pools.parent_ids)}  "
          f"candidates={len(pools.site)}  nonsyn_candidates={int(pools.nonsyn.sum())}", flush=True)

    # tune lambda on a held-out-clade validation split, then refit on all train
    fit_mask, val_mask, held = carve_validation(pools, args.val_frac, args.seed)
    print(f"validation: {int(val_mask.sum())} events in {len(held)} held families; "
          f"fit on {int(fit_mask.sum())} events", flush=True)
    grid = [float(x) for x in args.lam_grid.split(",")]
    best_lam, best_nll = None, math.inf
    for lam in grid:
        bc = fit_beta(pools, fit_mask, lam, steps=args.steps)
        v = eval_nll(pools, bc, val_mask)
        print(f"  lambda={lam:<8g} val_nll={v:.5f}", flush=True)
        if v < best_nll:
            best_nll, best_lam = v, lam
    print(f"chosen lambda={best_lam} (val_nll={best_nll:.5f}); refitting on all train", flush=True)
    train_mask = pools.ev_split == "train"
    bc = fit_beta(pools, train_mask, best_lam, steps=args.steps)

    # score every event under the additive model and the mutation-only null
    print("scoring events (additive, mutation-only) ...", flush=True)
    gamma_add = gamma_additive(pools, bc)
    add_scores = score_events(pools, gamma_add)
    mu_scores = score_events(pools, np.zeros_like(gamma_add))

    # align the frozen contextual model's held-out numbers from the committed bundle (test file order)
    strat_full = json.loads((pathlib.Path(args.full_bundle) / "strat.json").read_text())
    full_rows = strat_full["rows"]
    test_idx = [i for i in range(len(pools.ev_parent)) if pools.ev_split[i] == "test"]
    if len(full_rows) != len(test_idx):
        sys.exit(f"context_gain: full-bundle rows ({len(full_rows)}) != corpus test events ({len(test_idx)}); "
                 f"the bundle and corpus are out of sync")
    full_ns = np.array([r["ig_ns"] for r in full_rows if r.get("ig_ns") is not None], float)
    anchor = float(full_ns.mean())
    print(f"anchor check: full nonsyn IG mean={anchor:+.4f} over {full_ns.size} test nonsyn events", flush=True)

    # paired per-test-nonsyn-event: full vs additive vs mutation-only
    ev_ig_full, ev_ig_add, ev_ig_mu, ev_rq_add, ev_rq_mu, ev_fam, ev_path = [], [], [], [], [], [], []
    for j, i in enumerate(test_idx):
        igf = full_rows[j].get("ig_ns")
        iga = add_scores[i][1]
        if igf is None or iga is None:                               # keep only nonsyn-observed test events
            continue
        ev_ig_full.append(igf); ev_ig_add.append(iga); ev_ig_mu.append(mu_scores[i][1])
        ev_rq_add.append(add_scores[i][3]); ev_rq_mu.append(mu_scores[i][3])
        ev_fam.append(pools.event_group(i)); ev_path.append(pools.event_pathway(i))
    ev_ig_full = np.array(ev_ig_full); ev_ig_add = np.array(ev_ig_add); ev_ig_mu = np.array(ev_ig_mu)
    ev_rq_add = np.array(ev_rq_add); ev_rq_mu = np.array(ev_rq_mu)
    ev_fam = np.array(ev_fam, dtype=object); ev_path = np.array(ev_path, dtype=object)
    diffs = ev_ig_full - ev_ig_add
    ci_lo, ci_hi = bootstrap_delta(diffs, ev_fam, args.boot, args.seed)

    def cap10(rq):
        return float((rq <= 0.1).mean()) if len(rq) else None
    # capture@10% for the full model from the committed rows
    full_rq = np.array([r["rq_ns"] for r in full_rows if r.get("rq_ns") is not None], float)

    table = {
        "mutation_only": {"nonsyn_ig": _f(ev_ig_mu.mean()), "capture_at_10pct": _f(cap10(ev_rq_mu))},
        "additive":      {"nonsyn_ig": _f(ev_ig_add.mean()), "capture_at_10pct": _f(cap10(ev_rq_add))},
        "full":          {"nonsyn_ig": _f(ev_ig_full.mean()), "capture_at_10pct": _f(cap10(full_rq))},
    }
    delta = {"mean": _f(diffs.mean()), "exp": _f(math.exp(diffs.mean())),
             "ci95_lo": _f(ci_lo), "ci95_hi": _f(ci_hi),
             "n_events": int(diffs.size), "n_families": int(len(set(ev_fam.tolist())))}
    print(f"Delta I (full - additive) = {diffs.mean():+.4f} nats  [{ci_lo:+.4f}, {ci_hi:+.4f}]  "
          f"e^DeltaI={math.exp(diffs.mean()):.2f}x", flush=True)
    print(f"  nonsyn IG: mutation-only {ev_ig_mu.mean():+.3f} / additive {ev_ig_add.mean():+.3f} / "
          f"full {ev_ig_full.mean():+.3f}", flush=True)

    def strata(keys):
        out = {}
        for k in sorted(set(keys.tolist())):
            m = keys == k
            if m.sum() >= 20:
                out[str(k)] = {"n": int(m.sum()), "delta_i": _f(diffs[m].mean()),
                               "additive_ig": _f(ev_ig_add[m].mean()), "full_ig": _f(ev_ig_full[m].mean())}
        return out

    # emit the context seam
    out_ctx = pathlib.Path(args.out_context); out_ctx.mkdir(parents=True, exist_ok=True)
    beta_json = {str(s): [_f(v, 5) for v in bc[s]] for s in range(pools.n_sites) if np.any(bc[s] != 0)}
    context = {
        "_meta": {"kappa": _f(kappa), "n_sites": pools.n_sites, "seed": args.seed, "lambda": best_lam,
                  "lambda_grid": grid, "val_nll": _f(best_nll), "val_families": held,
                  "n_fit_events": int(fit_mask.sum()), "n_train_events": int(train_mask.sum()),
                  "anchor_full_ig": _f(anchor), "corpus": args.corpus, "weights": args.weights},
        "table": table, "delta_i": delta,
        "strata": {"pathway": strata(ev_path), "clade": strata(ev_fam)},
        "beta": beta_json,
    }
    (out_ctx / "context_gain.json").write_text(json.dumps(context, separators=(",", ":"), allow_nan=False))
    print(f"WROTE {out_ctx/'context_gain.json'}", flush=True)

    # emit the figure-input additive bundle (same schema as the frozen bundle)
    out_bundle = pathlib.Path(args.out_bundle); out_bundle.mkdir(parents=True, exist_ok=True)
    test_splits = [pools.ev_split[i] for i in test_idx]
    strat_add = {"group": strat_full.get("group"), "kappa": _f(kappa), "model": "additive-context-free",
                 "rows": _strat_rows([add_scores[i] for i in test_idx], test_splits)}
    (out_bundle / "strat.additive.json").write_text(json.dumps(strat_add, separators=(",", ":"), allow_nan=False))

    # additive DFE over the whole corpus (available-nonsyn background, fixed-nonsyn foreground)
    bg = gamma_add[pools.nonsyn]
    rng = np.random.default_rng(0)
    bg_save = rng.choice(bg, 200000, replace=False) if bg.size > 200000 else bg
    obs_is_ns = pools.nonsyn[pools.ev_obs]
    fg = gamma_add[pools.ev_obs[obs_is_ns]]
    dfe_add = {"kappa": _f(kappa), "model": "additive-context-free",
               "background": [round(float(x), 5) for x in bg_save],
               "foreground": [round(float(x), 5) for x in fg],
               "n_background_full": int(bg.size), "n_foreground": int(fg.size)}
    (out_bundle / "dfe.additive.json").write_text(json.dumps(dfe_add, separators=(",", ":"), allow_nan=False))
    print(f"WROTE {out_bundle/'strat.additive.json'} and {out_bundle/'dfe.additive.json'}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------
# self-test: recover a planted additive landscape on a synthetic pool
# ----------------------------------------------------------------------------------------------------

def self_test():
    rng = np.random.default_rng(0)

    class Toy:
        pass

    n_sites, n_parents, n_draw = 12, 1200, 8
    true_beta = rng.normal(0, 1.2, (n_sites, N_AA))
    true_beta -= true_beta.mean(1, keepdims=True)
    site_l, ref_l, var_l, mu_l, ns_l, pidx_l, slices = [], [], [], [], [], [], []
    ev_par, ev_obs, ev_split = [], [], []
    for pi in range(n_parents):
        start = len(site_l)
        refs = rng.integers(0, N_AA, n_sites)
        for s in range(n_sites):
            r = int(refs[s])
            # one synonymous "stay" candidate (gamma 0) plus a few nonsyn moves
            site_l.append(s); ref_l.append(r); var_l.append(r); mu_l.append(1.0); ns_l.append(0); pidx_l.append(pi)
            for v in rng.choice([a for a in range(N_AA) if a != r], 3, replace=False):
                site_l.append(s); ref_l.append(r); var_l.append(int(v)); mu_l.append(float(rng.uniform(0.5, 2)))
                ns_l.append(1); pidx_l.append(pi)
        stop = len(site_l); slices.append((start, stop))
        # draw several observed candidates from the TRUE additive model (events sharing this pool)
        site_a = np.array(site_l[start:stop]); ref_a = np.array(ref_l[start:stop]); var_a = np.array(var_l[start:stop])
        mu_a = np.array(mu_l[start:stop]); ns_a = np.array(ns_l[start:stop], bool)
        g = np.zeros(stop - start); g[ns_a] = true_beta[site_a[ns_a], var_a[ns_a]] - true_beta[site_a[ns_a], ref_a[ns_a]]
        p = np.exp(np.log(mu_a) + log_phi(g)); p /= p.sum()
        for obs in rng.choice(stop - start, size=n_draw, p=p):
            ev_par.append(pi); ev_obs.append(start + int(obs)); ev_split.append("train")

    t = Toy()
    t.site = np.array(site_l); t.ref = np.array(ref_l); t.var = np.array(var_l)
    t.mu = np.array(mu_l); t.nonsyn = np.array(ns_l, bool); t.cand_parent = np.array(pidx_l)
    t.parent_slice = slices; t.n_sites = n_sites; t.parent_ids = list(range(n_parents))
    t.ev_parent = np.array(ev_par); t.ev_obs = np.array(ev_obs); t.ev_split = np.array(ev_split, dtype=object)

    bc = fit_beta(t, t.ev_split == "train", lam=1e-3, steps=80)
    # compare recovered vs true gamma on nonsyn candidates (centering/offset-free via gamma)
    ns = t.nonsyn
    g_true = true_beta[t.site[ns], t.var[ns]] - true_beta[t.site[ns], t.ref[ns]]
    g_hat = bc[t.site[ns], t.var[ns]] - bc[t.site[ns], t.ref[ns]]
    corr = float(np.corrcoef(g_true, g_hat)[0, 1])
    assert corr > 0.9, f"self-test: recovered gamma corr {corr:.3f} <= 0.9"
    print(f"self-test OK: recovered additive gamma corr={corr:.3f} on {ns.sum()} nonsyn candidates")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="fit the additive baseline and emit the comparison + figure bundle")
    r.add_argument("--corpus", required=True)
    r.add_argument("--auspice", required=True)
    r.add_argument("--weights", required=True, help="model.safetensors (for the MuHead + kappa)")
    r.add_argument("--full-bundle", required=True, help="dir with the frozen model's strat.json/dfe.json")
    r.add_argument("--out-context", required=True, help="dir for context_gain.json")
    r.add_argument("--out-bundle", required=True, help="dir for strat.additive.json / dfe.additive.json")
    r.add_argument("--val-frac", type=float, default=0.15)
    r.add_argument("--lam-grid", default="0.0001,0.001,0.01,0.1,1")
    r.add_argument("--steps", type=int, default=60)
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("self-test", help="recover a planted additive landscape on synthetic data")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
