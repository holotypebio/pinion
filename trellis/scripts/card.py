"""The lattice report card for a manifold ``kind: small`` checkpoint (torch; runs in the manifold env).

Scores a trained trunk on a prebuilt eval set (``build_eval_sets.py``: keyframes + candidate structure +
folded Δg + the exact v2 ceiling, so no trellis import is needed here) exactly as contour
``scripts/report_card_v2.py`` (5e98948) scores a pin-z trunk:

    ℓ   = wildtype-marginal log-odds from one unmasked forward (z = 0)
    μ   = q_ψ(kf_dna) gathered by mutation type (``exp(u - mean u)``), the trunk's own μ head or a fixed
          external one (``--mu-head-from``, the λ=0 arms), else flat
    κ   = one global κ refit by golden-section NLL on the train rung (train_indep + train_phylo keyframes)
    P   ∝ μ·φ(κℓ) over the 162 candidates, synonymous at γ=0, nonsense at 0

Per family × arm it reports, as mean ± sd over ligands: info gain over the uniform 1/162 null, the median
rank quantile of the observed candidate, and the nonsynonymous Spearman(γ, Δg) pooled over the ligand's
keyframes (contour's three; ported verbatim, including the argsort-of-argsort Spearman, so a converted contour
checkpoint reproduces its committed card) — plus the S9 / rubisco capture-curve metrics: recall@10% (fraction of
observed fixations in the model's top 10% of candidates) and, for nonsynonymous fixations scored within the
nonsynonymous-only pool, info gain and recall@10% (``*_ns``). The same metrics are reported for the exact oracle
P_true, with the μ recovery gate.
"""
from __future__ import annotations

import math

import numpy as np
import torch

NONSENSE, SYNONYMOUS = -2, -1
NC = 162
_NULL_LOG = math.log(1.0 / NC)
_FLOOR = 1e-30
_PHI_SERIES_CUTOFF = 5e-4
FAMILIES = ("simple", "complex")
SEEN_ARMS = ("train_indep", "train_phylo", "clade", "trajectory")
ARMS = SEEN_ARMS + ("ligand",)


# --- the γ readout (contour torch_readout.py / kappa_readout.py) --------------------------------------------

def torch_phi(gamma: torch.Tensor) -> torch.Tensor:
    neginf = torch.isneginf(gamma)
    small = gamma.abs() < _PHI_SERIES_CUTOFF
    gs = torch.where(small, gamma, torch.zeros_like(gamma))
    safe = torch.where(small | neginf, torch.ones_like(gamma), gamma)
    pos = torch.where(safe > 0, safe, torch.ones_like(safe))
    neg = torch.where(safe > 0, -torch.ones_like(safe), safe)
    series = 1.0 + gs / 2.0 + gs * gs / 12.0
    general = torch.where(safe > 0, pos / -torch.expm1(-pos), neg * torch.exp(neg) / torch.expm1(neg))
    out = torch.where(small, series, general)
    return torch.where(neginf, torch.zeros_like(out), out)


def torch_log_phi(gamma: torch.Tensor) -> torch.Tensor:
    neginf = torch.isneginf(gamma)
    small = gamma.abs() < _PHI_SERIES_CUTOFF
    big = gamma > 30.0
    gs = torch.where(small, gamma, torch.zeros_like(gamma))
    safe = torch.where(small | neginf, torch.ones_like(gamma), gamma)
    mod = torch.where(big, -torch.ones_like(safe), safe)
    moderate = mod.abs().log() + mod - torch.expm1(mod).abs().log()
    positive = safe.abs().log() - torch.log1p(-torch.exp(-safe.abs()))
    out = torch.where(big, positive, moderate)
    out = torch.where(small, torch.log1p(gs / 2.0 + gs * gs / 12.0), out)
    return torch.where(neginf, torch.full_like(out, -math.inf), out)


def p_from_gamma(gamma: torch.Tensor, roles: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    g = torch.where(roles == SYNONYMOUS, torch.zeros_like(gamma), gamma)
    w = mu * torch_phi(g)
    w = torch.where(roles == NONSENSE, torch.zeros_like(w), w)
    return w / w.sum(dim=-1, keepdim=True)


def mu_from_spectrum(mut_idx: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    qn = torch.exp(u - u.mean(dim=-1, keepdim=True))
    return torch.gather(qn, 1, mut_idx.long())


def _log_prob(gamma, roles, mu, target):
    g = torch.where(roles == SYNONYMOUS, torch.zeros_like(gamma), gamma)
    logw = torch.log(mu) + torch_log_phi(g)
    logw = torch.where(roles == NONSENSE, torch.full_like(logw, -math.inf), logw)
    return logw.gather(-1, target.view(-1, 1)).squeeze(-1) - torch.logsumexp(logw, dim=-1)


def _golden(f, a, b, tol=1e-4, max_iter=80):
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(max_iter):
        if b - a < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = f(d)
    return (a + b) / 2.0


@torch.no_grad()
def fit_kappa(ell, roles, target, mu, lo=1e-4, hi=1e4, grid=33) -> float:
    """contour ``kappa_readout.fit_kappa``: a 33-point log-grid bracket, then golden section on log κ."""
    ellc = torch.nan_to_num(ell, nan=0.0, posinf=0.0, neginf=0.0)

    def nll(log_k):
        return float(-_log_prob(math.exp(log_k) * ellc, roles, mu, target).mean())

    xs = np.linspace(math.log(lo), math.log(hi), grid)
    j = int(np.argmin([nll(float(x)) for x in xs]))
    a, b = float(xs[max(j - 1, 0)]), float(xs[min(j + 1, len(xs) - 1)])
    return math.exp(_golden(nll, a, b))


# --- metrics (contour metrics.py + report_card.nonsyn_spearman) ---------------------------------------------

def info_gain(p, t) -> float:
    return float(np.log(max(float(p[t]), _FLOOR)) - _NULL_LOG)


def rank_quantile(p, t) -> float:
    p = np.asarray(p, dtype=float)
    po = p[t]
    return (float((p > po).sum()) + (float((p == po).sum()) + 1.0) / 2.0) / len(p)


def _pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def _spearman(a, b):
    return _pearson(np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float))


def nonsyn_spearman(score, dg) -> float:
    d, g = np.asarray(score).ravel(), np.asarray(dg).ravel()
    m = np.isfinite(d) & np.isfinite(g) & (g != 0.0)
    return _spearman(d[m], g[m]) if m.sum() > 2 else float("nan")


RECALL_Q = 0.1                       # top-10% capture, as in the S9 / rubisco capture curves
CARD_METRICS = ("info_gain", "rank_q", "spearman", "recall10", "info_gain_ns", "recall10_ns")


def segment_metrics(pm, score, tix, dg, roles) -> dict:
    """contour's three metrics plus the S9 capture-curve pair. ``recall10`` = fraction of observed fixations
    with rank quantile <= 0.1 among all candidates; ``*_ns`` = nonsynonymous fixations scored within the
    nonsynonymous-only candidate pool (P renormalized over it), as eval-card's nonsyn arm and the S9 / rubisco
    "top 10% captures X% of realized nonsynonymous substitutions" do."""
    n = len(tix)
    rq = np.array([rank_quantile(pm[i], int(tix[i])) for i in range(n)])
    ig_ns, rq_ns = [], []
    for i in range(n):
        t = int(tix[i])
        nm = roles[i] == 0
        if not nm[t] or nm.sum() < 1:
            continue
        sub = pm[i][nm]
        tpos = int(nm[:t].sum())
        sub = sub / max(float(sub.sum()), _FLOOR)
        ig_ns.append(float(np.log(max(float(sub[tpos]), _FLOOR)) - np.log(1.0 / len(sub))))
        rq_ns.append(rank_quantile(sub, tpos))
    nan = float("nan")
    return {"info_gain": float(np.mean([info_gain(pm[i], int(tix[i])) for i in range(n)])),
            "rank_q": float(np.median(rq)), "spearman": float(nonsyn_spearman(score, dg)),
            "recall10": float((rq <= RECALL_Q).mean()),
            "info_gain_ns": float(np.mean(ig_ns)) if ig_ns else nan,
            "recall10_ns": float((np.array(rq_ns) <= RECALL_Q).mean()) if rq_ns else nan,
            "n": n, "n_ns": len(rq_ns)}


def agg(rows: list):
    if not rows:
        return None
    out = {}
    for k in CARD_METRICS:
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = {"mean": float(v.mean()), "sd": float(v.std())} if len(v) else None
    out["n_ligands"] = len(rows)
    return out


def _corr_log(q, q_true):
    lq = np.log(np.asarray(q_true)); lq -= lq.mean()
    rq = np.log(np.asarray(q)); rq -= rq.mean()
    return float(np.corrcoef(lq, rq)[0, 1])


# --- model adapter ------------------------------------------------------------------------------------------

class Scorer:
    """ℓ and μ for a manifold card model (``eval.card.load_card_model``), on ``device`` in fp32."""

    def __init__(self, model, device, mu_head=None, flat_mu: bool = False):
        self.model = model.to(device).float().eval()
        self.device = device
        mh = mu_head if mu_head is not None else getattr(model, "mu_head", None)
        self.mu_head = None if flat_mu else (mh.to(device).float().eval() if mh is not None else None)

    @torch.no_grad()
    def ell(self, tokens, cand_p, cand_v) -> torch.Tensor:
        """(K,162) float32 wildtype-marginal log-odds; nan on synonymous / nonsense candidates."""
        tok = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        logp = torch.log_softmax(self.model.trunk(tok, None, None).float(), dim=-1)   # (K,18,20)
        flat = logp.reshape(logp.shape[0], -1)
        cp = torch.as_tensor(cand_p, dtype=torch.long, device=self.device)
        cv = torch.as_tensor(cand_v, dtype=torch.long, device=self.device)
        live = cp >= 0
        p = cp.clamp(min=0)
        var = p * 20 + cv
        ref = p * 20 + tok.gather(1, p)
        out = flat.gather(1, var) - flat.gather(1, ref)
        return torch.where(live, out, torch.full_like(out, float("nan")))

    @torch.no_grad()
    def u(self, kf_nt) -> torch.Tensor | None:
        if self.mu_head is None:
            return None
        ids = torch.as_tensor(kf_nt, dtype=torch.long, device=self.device)
        return self.mu_head(ids, torch.ones_like(ids, dtype=torch.bool)).float()

    def mu(self, u, mut_idx, roles) -> torch.Tensor:
        if u is None:
            return torch.ones(roles.shape, dtype=torch.float32, device=self.device)   # v2 flat: zero_dg_weight 1
        return mu_from_spectrum(torch.as_tensor(mut_idx, dtype=torch.long, device=self.device), u)


def _seg_tensors(ev, s, device):
    a, b = int(ev["seg_start"][s]), int(ev["seg_stop"][s])
    roles = torch.as_tensor(ev["roles"][a:b], dtype=torch.long, device=device)
    return a, b, roles


@torch.no_grad()
def score(scorer: Scorer, ev: dict, *, kappa=None, model_name="", lam=None, chunk=4096) -> dict:
    """The card over one eval set ``ev`` (an npz dict from ``build_eval_sets.py``)."""
    dev = scorer.device
    nseg = len(ev["seg_family"])
    # per-keyframe ℓ and u, in chunks (the eval set is ~20-30k keyframes)
    K = len(ev["tix"])
    ell = torch.empty(K, NC, dtype=torch.float32, device=dev)
    u = None if scorer.mu_head is None else torch.empty(K, 12, dtype=torch.float32, device=dev)
    for a in range(0, K, chunk):
        b = min(a + chunk, K)
        ell[a:b] = scorer.ell(ev["tokens"][a:b], ev["cand_p"][a:b], ev["cand_v"][a:b])
        if u is not None:
            u[a:b] = scorer.u(ev["kf_nt"][a:b])

    # A diverged model must not yield a plausible card. ℓ is NaN by construction on synonymous / nonsense candidates
    # only, so any non-finite ℓ on a nonsynonymous candidate (or any non-finite u) means the weights are broken: the
    # card says so, with null metrics and no κ fit (which would otherwise collapse to the bottom of its grid).
    roles_all = torch.as_tensor(ev["roles"], dtype=torch.long, device=dev)
    live = (roles_all != SYNONYMOUS) & (roles_all != NONSENSE)
    bad_ell = int((~torch.isfinite(ell[live])).sum())
    bad_u = 0 if u is None else int((~torch.isfinite(u)).sum())
    if bad_ell or bad_u:
        return {"model": model_name, "kappa": None, "lambda": lam,
                "diverged": {"ell_nonfinite": bad_ell, "ell_live": int(live.sum()), "u_nonfinite": bad_u},
                "arms": {fam: {arm: None for arm in ARMS} for fam in FAMILIES}, "oracle": {},
                "recovery_gate": {fam: {a: None for a in ("clade", "ligand")} for fam in FAMILIES}}

    if kappa is None:                                           # one global κ on the train rung (§3 protocol)
        rung = [s for s in range(nseg) if str(ev["seg_arm"][s]) in ("train_indep", "train_phylo")
                and bool(ev["seg_kappa_rung"][s])]
        idx = np.concatenate([np.arange(int(ev["seg_start"][s]), int(ev["seg_stop"][s])) for s in rung])
        it = torch.as_tensor(idx, device=dev)
        roles = torch.as_tensor(ev["roles"][idx], dtype=torch.long, device=dev)
        mu = scorer.mu(None if u is None else u[it], ev["mut_idx"][idx], roles)
        kappa = fit_kappa(ell[it], roles, torch.as_tensor(ev["tix"][idx], dtype=torch.long, device=dev), mu)

    by = {(f, a): [] for f in FAMILIES for a in ARMS}
    by_or = {(f, a): [] for f in FAMILIES for a in ARMS}
    recov = {(f, a): [] for f in FAMILIES for a in ("clade", "ligand")}
    q_true = ev["seg_q_true"]
    for s in range(nseg):
        fam, arm = str(ev["seg_family"][s]), str(ev["seg_arm"][s])
        a, b, roles = _seg_tensors(ev, s, dev)
        tix = ev["tix"][a:b]
        dg = ev["dg"][a:b]
        gam = kappa * torch.nan_to_num(ell[a:b], nan=0.0)
        us = None if u is None else u[a:b]
        pm = p_from_gamma(gam, roles, scorer.mu(us, ev["mut_idx"][a:b], roles)).cpu().numpy()
        rl = ev["roles"][a:b]
        by[(fam, arm)].append(segment_metrics(pm, gam.cpu().numpy(), tix, dg, rl))
        by_or[(fam, arm)].append(segment_metrics(ev["p_true"][a:b], dg, tix, dg, rl))
        if us is not None and arm in ("clade", "ligand"):
            qk = torch.exp(us - us.mean(-1, keepdim=True)).mean(0).cpu().numpy()
            recov[(fam, arm)].append(_corr_log(qk, q_true[s]))

    card = {"model": model_name, "kappa": float(kappa), "lambda": lam, "arms": {}, "oracle": {},
            "recovery_gate": {}}
    for fam in FAMILIES:
        for arm in ARMS:
            card["arms"].setdefault(fam, {})[arm] = agg(by[(fam, arm)])
            card["oracle"].setdefault(fam, {})[arm] = agg(by_or[(fam, arm)])
        card["recovery_gate"][fam] = {a: (round(float(np.mean(recov[(fam, a)])), 3) if recov[(fam, a)] else None)
                                      for a in ("clade", "ligand")}
    return card
