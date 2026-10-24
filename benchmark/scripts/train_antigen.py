#!/usr/bin/env python3
"""Train one antiGen arm on one coordinate frame and score it in our amino-acid-space pool.

Shared by the S9 and rubisco antiGen benchmarks. A "frame" is one tree's amino-acid alignment:
S9 has five (one per phylum), rubisco has one (rbcL). antiGen's positional encoding is a fixed
(1, seq_len, d_model) parameter, so each frame needs its own model.

antiGen's model, loss and data pipeline are used unchanged — ``create_model`` (their FitnessPredictor or
their zero-parameter PSSMFitnessPredictor), ``load_examples``, ``MutationDataset``, ``compute_probs`` and
``compute_loss_batch``, with their Adam and grad-norm clip of 1.0. Only the driver and the eval are ours,
because antiGen's own ``antiGen-train`` has no hook for a per-epoch held-out metric and no way to resume, so
choosing a checkpoint by held-out info gain needs the loop in hand.

THE EVAL. For each held-out fixation, the candidate pool is the 19*L single amino-acid changes of the
parent's ORF — the identical pool the committed ablation scored, reached through the ORF-residue ->
alignment-column map in rows.json. We gather antiGen's logits at exactly those cells and softmax over them,
which is their own whole-map distribution conditioned on our pool (renormalizing a softmax over a subset is
the softmax of that subset's logits), so no re-normalization antiGen was not trained under is involved.

What is written out is what the model produced, not the metric: per row the observed cell's probability and
how many pool cells score above it and tie with it. The laptop join turns those into
ig_aa = log(p_obs * 19L) and rq_aa = (n_above + (n_eq+1)/2) / 19L, so the headline numbers are reproducible
from the committed seam with no GPU and no antiGen install.

If the arm declares ``report_epochs``, a per-row block is saved for EACH listed epoch budget, each holding
the best epoch at or below it under the selection rule. One training pass then yields antiGen's published
32-epoch budget and any longer budget together, with full per-row data for both.

Runs on a GPU host (or any CPU) in an env with torch + antiGen on PYTHONPATH; not laptop-workflow code.
Usage (via benchmark/scripts/run_benchmark.sh <analysis>):
    PYTHONPATH=$ANTIGEN_SRC python benchmark/scripts/train_antigen.py \
        --manifest benchmark/source-data/s9/benchmark.yaml --arm antigen --frame actino \
        --examples-dir benchmark/data/s9/examples --out-dir benchmark/data/s9/runs/antigen/actino
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import subprocess
import json
import pathlib
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from antiGen.config import AlphabetConfig, ModelConfig, ModelType, PSSMConfig, TransformerConfig
from antiGen.eval_utils import compute_loss_batch, compute_probs
from antiGen.load import load_examples
from antiGen.models.factory import create_model
from antiGen.train import MutationDataset

AA = "ACDEFGHIKLMNPQRSTVWY"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY*-"
RECALL_Q = 0.1                       # "top-10% recall" = antiGen's hit@10, as in build_ablation_table.py


def check_source(expected: str) -> None:
    """Verify the code that Python imported, not just the caller's checkout path."""
    package = pathlib.Path(inspect.getfile(AlphabetConfig)).resolve().parent
    def git(*args):
        return subprocess.check_output(["git", "-C", str(package), *args], text=True).strip()
    root = pathlib.Path(git("rev-parse", "--show-toplevel"))
    relative = package.relative_to(root).as_posix()
    if git("rev-parse", "HEAD") != expected or git("diff", "--name-only", expected, "--", relative):
        raise SystemExit("imported antiGen source does not match the pinned revision")
    if git("ls-files", "--others", "--exclude-standard", "--", relative):
        raise SystemExit("imported antiGen package contains untracked source files")


def build_model(arm: dict, width: int, pssm_path: pathlib.Path, device: str):
    """antiGen's own factory, with the arm's flags. nhead and dim_feedforward follow their train.py."""
    f = arm.get("flags") or {}
    alphabet = AlphabetConfig(amino_acids=ALPHABET)
    if arm["model_type"] == "pssm":
        cfg = ModelConfig(model_type=ModelType.PSSM, seq_len=width, alphabet=alphabet,
                          pssm=PSSMConfig(path=str(pssm_path)))
    elif arm["model_type"] == "transformer":
        d_model = int(f["d_model"])
        cfg = ModelConfig(model_type=ModelType.FITNESS_PREDICTOR, seq_len=width, alphabet=alphabet,
                          transformer=TransformerConfig(d_model=d_model, nhead=int(f.get("nhead", 4)),
                                                        dim_feedforward=int(f.get("dim_feedforward",
                                                                                 4 * d_model)),
                                                        num_layers=int(f["num_layers"]),
                                                        dropout=float(f.get("dropout", 0.1))))
    else:
        raise SystemExit(f"arm {arm['id']}: unsupported model_type {arm['model_type']!r}")
    return create_model(cfg, device)


def pool_index(cols: list[int], wt: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The 19*L pool as index tensors into a (width, 22) logit map: ``col`` and ``aa`` per cell.

    Position-major, alts in AA order with the wild-type residue skipped — so cell (k, alt) sits at
    k*19 + AA.index(alt) adjusted for the skip, which is what ``target_flat`` computes.
    """
    L = len(wt)
    aa20 = torch.tensor([ALPHABET.index(c) for c in AA], dtype=torch.long)       # (20,)
    keep = torch.ones(L, len(AA), dtype=torch.bool)
    wt_pos = torch.tensor([AA.index(c) for c in wt], dtype=torch.long)           # (L,)
    keep.scatter_(1, wt_pos.unsqueeze(1), False)
    aa = aa20.unsqueeze(0).expand(L, -1)[keep].reshape(L, len(AA) - 1)           # (L, 19)
    col = torch.tensor(cols, dtype=torch.long).unsqueeze(1).expand(L, len(AA) - 1)
    return col.reshape(-1), aa.reshape(-1)


def target_flat(k: int, alt: str, wt: str) -> int:
    """Flat index of the observed (position, residue) cell in the position-major 19*L pool."""
    a, w = AA.index(alt), AA.index(wt[k])
    if a == w:
        raise SystemExit(f"observed change at {k} is to the wild-type residue {alt}")
    return k * (len(AA) - 1) + (a - 1 if a > w else a)


@torch.no_grad()
def score(model, examples, parents: dict, rows: list[dict], device: str) -> dict:
    """Per-row p_obs / n_above / n_eq over the 19*L pool, one forward pass per held-out parent."""
    model.eval()
    by_parent: dict[str, list[dict]] = {}
    for r in rows:
        by_parent.setdefault(r["parent_id"], []).append(r)
    out = {"rec": [], "p_obs": [], "n_above": [], "n_eq": [], "grid": []}
    for pid, rs in by_parent.items():
        p = parents[pid]
        ex = examples[p["example_id"]]
        logits = model(ex.aa_idx.unsqueeze(0).to(device)).float()[0]             # (width, 22)
        col, aa = pool_index(p["cols"], p["wt"])
        vals = logits[col.to(device), aa.to(device)]                             # (19L,)
        prob = torch.softmax(vals, dim=0).double().cpu()
        if len(prob) != 19 * len(p["wt"]):
            raise SystemExit(f"parent {pid}: pool {len(prob)} != 19*{len(p['wt'])}")
        for r in rs:
            t = target_flat(r["k"], r["alt"], p["wt"])
            po = prob[t]
            out["rec"].append(r["rec"])
            out["p_obs"].append(float(po))
            out["n_above"].append(int((prob > po).sum()))
            out["n_eq"].append(int((prob == po).sum()))
            out["grid"].append(int(r["grid"]))
    order = np.argsort(out["rec"])                                              # stable, rec-ordered
    return {k: [v[i] for i in order] for k, v in out.items()}


def summarize(block: dict) -> tuple[float, float]:
    """(mean ig_aa, top-10% recall) — the same two formulas the laptop join and the table use."""
    p = np.asarray(block["p_obs"], dtype=float)
    c = np.asarray(block["grid"], dtype=float)
    above = np.asarray(block["n_above"], dtype=float)
    eq = np.asarray(block["n_eq"], dtype=float)
    ig = np.log(np.maximum(p, 1e-30) * c)
    rq = (above + (eq + 1.0) / 2.0) / c
    return float(ig.mean()), float((rq <= RECALL_Q).mean())


def run(args) -> None:
    man = yaml.safe_load(pathlib.Path(args.manifest).read_text())
    arm = next((a for a in man["arms"] if a["id"] == args.arm), None)
    if arm is None:
        raise SystemExit(f"arm {args.arm!r} is not in {args.manifest}")
    check_source(man["antigen_ref"])
    ex_dir = pathlib.Path(args.examples_dir)
    index_bytes = (ex_dir / "rows.json").read_bytes()
    index = json.loads(index_bytes)
    rows = [r for r in index["rows"] if r["frame"] == args.frame]
    parents = {pid: p for pid, p in index["parents"].items() if p["frame"] == args.frame}
    if not rows:
        raise SystemExit(f"no held-out rows for frame {args.frame!r}")
    width = man["frames"][args.frame]["width"]
    for p in parents.values():
        if p["width"] != width:
            raise SystemExit(f"{args.frame}: parent width {p['width']} != manifest {width}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    flags = arm.get("flags") or {}
    seed = int(flags.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    path = ex_dir / args.frame / f"examples_cutoff_{man['examples']['cutoff']}.txt"
    examples = load_examples(str(path), ALPHABET, None)
    if {len(e.aa_idx) for e in examples} != {width}:
        raise SystemExit(f"{path}: sequence lengths are not all {width}")
    train_ex = [e for e in examples if e.is_training]
    model = build_model(arm, width, ex_dir / args.frame / "pssms" / "root.csv", device)
    n_par = model.get_num_parameters()
    print(f"{args.arm}/{args.frame}: device={device} width={width} params={n_par:,} "
          f"train_examples={len(train_ex):,} heldout_rows={len(rows):,}", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curve = []
    epochs = 0 if arm.get("train") is False else int(flags["epochs"])
    if args.epochs is not None:                 # SMOKE only: a short run that exercises the same path
        epochs = min(epochs, args.epochs)
    # One block per declared epoch budget, each holding the best epoch at or below it. The manifest's own
    # `epochs` is always a budget, and is the headline one.
    budgets = sorted({min(int(b), epochs) for b in (flags.get("report_epochs") or [])} | {epochs})
    best = {b: None for b in budgets}
    best_ig = {b: -float("inf") for b in budgets}

    def offer(epoch: int, block: dict, ig: float) -> None:
        """Let an epoch compete for every budget it is within."""
        for b in budgets:
            if epoch <= b and ig > best_ig[b]:
                best[b], best_ig[b] = {"epoch": epoch, **block}, ig
    t0 = time.time()

    block = score(model, examples, parents, rows, device)
    ig, recall = summarize(block)
    curve.append({"epoch": 0, "train_loss": None, "ig_aa": ig, "recall_aa": recall, "n": len(rows)})
    offer(0, block, ig)
    print(f"  epoch   0: ig_aa={ig:.4f} recall_aa={recall:.4f}", flush=True)

    if epochs:
        loader = DataLoader(MutationDataset(train_ex), batch_size=int(flags["batch_size"]), shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.Adam(model.parameters(), lr=float(flags["lr"]))
        for epoch in range(1, epochs + 1):
            model.train()
            tot, nb = 0.0, 0
            for aa_batch, tgt in loader:
                aa_batch, tgt = aa_batch.to(device), tgt.to(device)
                opt.zero_grad()
                loss = compute_loss_batch(compute_probs(model(aa_batch).float(), tgt, aa_batch), tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.item())
                nb += 1
            block = score(model, examples, parents, rows, device)
            ig, recall = summarize(block)
            curve.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "ig_aa": ig,
                          "recall_aa": recall, "n": len(rows)})
            offer(epoch, block, ig)              # maximum held-out AA-space information gain
            print(f"  epoch {epoch:3d}: loss={tot / max(nb, 1):.4f} ig_aa={ig:.4f} "
                  f"recall_aa={recall:.4f}", flush=True)

    with (out_dir / "curve.jsonl").open("w") as fh:
        for row in curve:
            fh.write(json.dumps(row) + "\n")
    final = {"epoch": curve[-1]["epoch"], **block}
    headline = best[epochs]
    out = {"arm": args.arm, "frame": args.frame, "antigen_ref": man["antigen_ref"],
           "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
           "flags": flags, "torch": str(torch.__version__),
           "width": width, "params": n_par, "device": device, "seed": seed,
           "epochs": epochs, "minutes": round((time.time() - t0) / 60.0, 2),
           "budgets": {str(b): best[b] for b in budgets},
           "selected": headline, "final": final}
    with (out_dir / "rows.json").open("w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False, sort_keys=False)
        fh.write("\n")
    print(f"wrote {out_dir}/rows.json", flush=True)
    for b in budgets:
        ig_b, rec_b = summarize(best[b])
        tag = "  (headline)" if b == epochs else ""
        print(f"  budget <={b:3d}: epoch {best[b]['epoch']:3d}  ig_aa={ig_b:.4f} "
              f"recall_aa={rec_b:.4f}{tag}", flush=True)
    fig, frec = summarize(final)
    print(f"  final epoch {final['epoch']}: ig_aa={fig:.4f} recall_aa={frec:.4f}   "
          f"({out['minutes']} min)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="benchmark/source-data/<analysis>/benchmark.yaml")
    ap.add_argument("--arm", required=True, help="an arm id from the manifest")
    ap.add_argument("--frame", required=True, help="a frame id from the manifest (a tree's alignment)")
    ap.add_argument("--examples-dir", required=True,
                    help="benchmark/data/<analysis>/examples (holds <frame>/ and rows.json)")
    ap.add_argument("--out-dir", required=True, help="benchmark/data/<analysis>/runs/<arm>/<frame>")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--epochs", type=int, default=None,
                    help="cap the manifest's epoch budget (SMOKE runs only; the real run omits it)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
