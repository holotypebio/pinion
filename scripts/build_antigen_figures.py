#!/usr/bin/env python
"""Build the antiGen head-to-head figures from the re-run workbook and lambda-sweep curves.

Emits four SVGs into manuscript/figures/:

    antigen_recall.svg             4 datasets x {hit@10, hit@20, hit@50}, ours vs every baseline
    antigen_precision.svg          4 datasets, PSSM precision q10
    antigen_lambda.svg             per-head accuracy vs the co-train weight lambda
    antigen_scaling_multitask.svg  lambda-ensemble size K, single-task and multi-task

"Ours" is the uniform lambda-ensemble with the mu prior (`C lam-ens+mu` in the workbook) --
ONE pre-specified configuration, not a per-cell best-of. Picking the best method per cell
would select on the test set; the ensemble is fixed before looking at any result.

Every mu in these figures is the TRAIN-SPLIT-ONLY prior. The shipped antiGen prior is tallied
over an alignment whose provenance is not visible in their code, and on Dengue-2 roughly all of
its apparent benefit fails to survive a leak-free rebuild, so it is not a number we report.

Baseline SDs are means +- 1 s.d. over 3 training seeds. BLOSUM / PSSM / Paper are single
published draws with no seed variance, drawn as open rings so they are never mistaken for
error-bar-free means.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from openpyxl import load_workbook

TEAL = "#087F83"          # sampled from the reference figure
BAND = "#F0F7F7"
GRAY = "#85888A"
INK, INK2, MUTED = "#1a1a1a", "#4d4d4d", "#8a8983"
RULE = "#d9d9d9"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 10, "axes.linewidth": 0.7, "svg.fonttype": "none",
})

OURS = "C lam-ens+μ"
OURS_LABEL = "Ours (λ-ens +μ)"
# drawn top-to-bottom; the three with no seed variance come last
SEEDED = ["tf-4L ×3", "tf-2L* ×3", "Gated ×3", "ESM-2 ×3"]
SINGLE = ["BLOSUM", "PSSM", "Paper"]
ROWS = [OURS_LABEL] + SEEDED + SINGLE

DATASETS = [("RSV-A", 3), ("Dengue-2", 13), ("Influenza H3N2", 23), ("SARS-CoV-2 / BA.2", 33)]
RECALL = [("Recall hit@10", 0), ("Recall hit@20", 2), ("Recall hit@50", 4)]
Q10_OFF = 6


def _range_excluding_outlier(vals, gap_frac=0.33):
    """(lo, hi) for the axis, dropping ONE far-low outlier if it would flatten everything else.

    BLOSUM62 scores 0.057 on SARS-CoV-2 hit@10 where every other method is above 0.73. Keeping it
    in range squeezes the entire comparison into the right-hand fifth of the panel and hides the
    differences the figure exists to show. If the lowest value sits more than `gap_frac` of the
    span below the next lowest, the axis starts at the second lowest and the outlier is drawn as a
    "<" at the edge WITH ITS VALUE -- clipped, never silently dropped.
    """
    if len(vals) < 3:
        return vals[0], vals[-1]
    span = vals[-1] - vals[0]
    if span > 0 and (vals[1] - vals[0]) / span > gap_frac:
        return vals[1], vals[-1]
    return vals[0], vals[-1]


def _widen_for_bars(d, lo, hi):
    """Extend (lo, hi) to contain the +-1 s.d. bars of every point already inside it.

    Without this, a panel whose span is small relative to the seed spread (dengue q10 spans 0.005
    while the baselines' s.d. is 0.002) draws bars running off both edges, which reads as a broken
    axis rather than as what it is -- methods that are statistically indistinguishable.
    """
    for v, sd in d.values():
        if v is None or sd is None or not (lo <= v <= hi):
            continue
        lo, hi = min(lo, v - sd), max(hi, v + sd)
    return lo, hi


def read_block(ws, cols, row):
    """-> {method: (value, sd or None)} for one dataset/metric row of the workbook."""
    out = {}
    for name in [OURS] + SEEDED + SINGLE:
        if name not in cols:
            continue
        v = ws.cell(row, cols[name]).value
        s = ws.cell(row + 1, cols[name]).value
        sd = None
        if isinstance(s, str) and s.startswith("±"):
            try:
                sd = float(s[1:].split("(")[0])
            except ValueError:
                sd = None
        out[OURS_LABEL if name == OURS else name] = (v, sd)
    return out


def forest(ax, data, xlim, title, xlabel=None, fmt="{:.4f}", letter=None):
    """One forest panel: ours highlighted on a band, seeded baselines with SD, singles as rings."""
    y = {name: len(ROWS) - 1 - i for i, name in enumerate(ROWS)}
    ax.axhspan(y[OURS_LABEL] - 0.45, y[OURS_LABEL] + 0.45, color=BAND, zorder=0)
    for name in ROWS:
        v, sd = data.get(name, (None, None))
        yy = y[name]
        if v is None:
            ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), yy, "n/a", va="center",
                    fontsize=8.0, color=MUTED, style="italic")
            continue
        if name == OURS_LABEL:
            if sd:
                ax.errorbar(v, yy, xerr=sd, fmt="none", ecolor=TEAL, elinewidth=1.0,
                            capsize=2, capthick=1.0, zorder=3)
            ax.plot([v], [yy], marker="D", ms=5.0, color=TEAL, zorder=4, clip_on=False)
            ax.text(xlim[1] - 0.02 * (xlim[1] - xlim[0]), yy + 0.42, fmt.format(v),
                    ha="right", va="bottom", fontsize=8.6, color=TEAL, fontweight="bold")
        elif sd is not None:
            ax.errorbar(v, yy, xerr=sd, fmt="none", ecolor=GRAY, elinewidth=0.9,
                        capsize=1.8, capthick=0.9, zorder=3)
            ax.plot([v], [yy], marker="o", ms=3.6, color=GRAY, zorder=4)
        elif v < xlim[0]:        # off-scale low (a far-outlying baseline); flagged, not hidden
            ax.plot([xlim[0]], [yy], marker="<", ms=4.2, mfc="white", mec=GRAY, mew=0.9,
                    zorder=5, clip_on=False)
            ax.text(xlim[0] + 0.015 * (xlim[1] - xlim[0]), yy, f"{v:.3g}", va="center",
                    ha="left", fontsize=7.2, color=MUTED)
        else:
            ax.plot([v], [yy], marker="o", ms=3.8, mfc="white", mec=GRAY, mew=0.9, zorder=4)

    ax.set_yticks([y[n] for n in ROWS])
    lab = ax.set_yticklabels(ROWS, fontsize=8.6)
    lab[0].set_color(TEAL)
    lab[0].set_fontweight("bold")
    ax.set_ylim(-0.7, len(ROWS) - 0.3)
    ax.set_xlim(*xlim)
    ax.grid(True, axis="x", color=RULE, lw=0.5, zorder=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="both", length=3, width=0.6, colors=INK2, labelsize=8.2)
    ax.set_title(title, fontsize=9.2, color=INK, loc="left", pad=4)
    if letter:
        ax.text(-0.02, 1.12, letter, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="top", ha="right", color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.0, color=INK2)


def legend(fig, y=0.945, loc="upper left", anchor=None):
    h = [Line2D([], [], marker="o", ls="none", ms=3.6, color=GRAY, label="Baselines"),
         Line2D([], [], marker="D", ls="none", ms=5.0, color=TEAL, label=OURS_LABEL),
         Line2D([], [], marker="o", ls="none", ms=3.8, mfc="white", mec=GRAY, mew=0.9,
                label="SD unavailable")]
    fig.legend(handles=h, loc=loc, bbox_to_anchor=(anchor or (0.012, y)), ncol=3,
               frameon=False, fontsize=9.2, handletextpad=0.5, columnspacing=2.0,
               labelcolor=INK2)


def fig_recall(ws, cols, out):
    fig, axes = plt.subplots(4, 3, figsize=(7.6, 9.1))
    fig.subplots_adjust(left=0.135, right=0.985, top=0.855, bottom=0.105,
                        hspace=0.56, wspace=0.30)
    letters = "abcdefghijkl"
    for i, (ds, r0) in enumerate(DATASETS):
        for j, (mname, off) in enumerate(RECALL):
            ax = axes[i, j]
            forest(ax, read_block(ws, cols, r0 + off), (0.0, 1.0), ds,
                   xlabel="Recall" if i == 3 else None, letter=letters[i * 3 + j])
            ax.set_xticks([0, .25, .50, .75, 1.0])
            ax.set_xticklabels(["0", ".25", ".50", ".75", "1.0"])
            if j:
                ax.set_yticklabels([])
    for j, (mname, _) in enumerate(RECALL):
        axes[0, j].text(0.5, 1.22, mname, transform=axes[0, j].transAxes, ha="center",
                        va="bottom", fontsize=8.4, fontweight="bold", color=INK)
    fig.text(0.012, 0.982, "Antigen recall", fontsize=11, fontweight="bold", color=INK)
    legend(fig, y=0.965)
    fig.text(0.012, 0.012,
             "Higher is better. Points are means over 3 training seeds; bars show ±1 s.d. "
             "Open rings are single published draws with no seed variance.\n"
             "“Ours” is one fixed configuration — the uniform λ-ensemble with the "
             "train-split-only μ prior — not a per-cell best-of.",
             fontsize=6.4, color=MUTED, linespacing=1.5)
    fig.savefig(out, bbox_inches="tight", dpi=200)   # format inferred from extension
    print(f"wrote {out}")


def fig_precision(ws, cols, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.815, bottom=0.155,
                        hspace=0.80, wspace=0.42)
    for i, (ds, r0) in enumerate(DATASETS):
        ax = axes[i // 2, i % 2]
        d = read_block(ws, cols, r0 + Q10_OFF)
        vals = [v for v, _ in d.values() if v is not None]
        lo, hi = min(vals), max(vals)
        pad = 0.14 * (hi - lo) if hi > lo else 0.01
        forest(ax, d, (lo - pad, hi + pad), ds,
               xlabel="PSSM precision (q10)", fmt="{:.4f}", letter="abcd"[i])
        if i % 2:
            ax.set_yticklabels([])
    fig.text(0.012, 0.978, "PSSM precision", fontsize=11, fontweight="bold", color=INK)
    legend(fig, y=0.952)
    fig.text(0.012, 0.008,
             "Higher is better. Axis ranges differ by dataset. Bars show ±1 s.d. over 3 seeds; "
             "n/a = not reported in the source table.\n"
             "Unlike recall, this metric is not a clean win: see the H3N2 and SARS-CoV-2 panels.",
             fontsize=6.4, color=MUTED, linespacing=1.5)
    fig.savefig(out, bbox_inches="tight", dpi=200)   # format inferred from extension
    print(f"wrote {out}")


def fig_combined(ws, cols, out):
    """Recall (3 cutoffs) and PSSM precision in one 4x4 grid: datasets down, metrics across.

    The two metric families get group labels (a) and (b) rather than per-panel letters, because
    they are not twelve independent results plus four more -- they are two questions asked of the
    same four proteins, and the figure should say so. Recall columns share a 0-1 axis so the four
    proteins are comparable; the precision column cannot, since q10 ranges from 0.05 to 0.68
    across datasets, so it carries its own per-row scale.
    """
    fig, axes = plt.subplots(4, 4, figsize=(12.0, 10.2))
    fig.subplots_adjust(left=0.115, right=0.988, top=0.885, bottom=0.085,
                        hspace=0.60, wspace=0.30)
    for i, (ds, r0) in enumerate(DATASETS):
        for j, (mname, off) in enumerate(RECALL):
            ax = axes[i, j]
            d = read_block(ws, cols, r0 + off)
            # Data-driven range, not 0-1: on a dot plot position encodes the value, so truncating
            # the axis is legitimate (it would NOT be on bars, where length from zero is the
            # encoding). At 0-1 the four neural baselines collapse into one blob and the
            # between-method differences the figure exists to show are invisible.
            vals = sorted(v for v, _ in d.values() if v is not None)
            lo, hi = _range_excluding_outlier(vals)
            lo, hi = _widen_for_bars(d, lo, hi)
            pad = 0.07 * (hi - lo) if hi > lo else 0.01
            forest(ax, d, (lo - pad, hi + pad * 1.6), ds,
                   xlabel="Recall" if i == 3 else None)
            if j:
                ax.set_yticklabels([])
        ax = axes[i, 3]                                   # precision: own scale per dataset
        d = read_block(ws, cols, r0 + Q10_OFF)
        vals = sorted(v for v, _ in d.values() if v is not None)
        lo, hi = _range_excluding_outlier(vals)
        lo, hi = _widen_for_bars(d, lo, hi)
        pad = 0.16 * (hi - lo) if hi > lo else 0.01
        forest(ax, d, (lo - pad, hi + pad), ds,
               xlabel="PSSM precision (q10)" if i == 3 else None)
        ax.set_yticklabels([])

    heads = [m for m, _ in RECALL] + ["PSSM precision (q10)"]
    for j, h in enumerate(heads):
        axes[0, j].text(0.5, 1.26, h, transform=axes[0, j].transAxes, ha="center",
                        va="bottom", fontsize=10.2, fontweight="bold", color=INK)
    # (a) over the middle recall column, (b) over the precision column
    axes[0, 1].text(0.5, 1.62, "a   Antigen recall", transform=axes[0, 1].transAxes,
                    ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    axes[0, 3].text(0.5, 1.62, "b   PSSM precision", transform=axes[0, 3].transAxes,
                    ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    legend(fig, loc="lower center", anchor=(0.5, 0.006))
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"wrote {out}")


def fig_bars(ws, cols, out, zero_based=True):
    """Bar-chart alternative to the dot plot, for comparison.

    Bars encode value as LENGTH FROM ZERO, so the axis must include zero -- truncating a bar axis
    makes a 3% difference look like a 3x one. That constraint is the whole trade-off: the dot plot
    can zoom to the data because position carries the value, bars cannot. `zero_based=False`
    renders the (incorrect) truncated version purely to show what the distortion looks like.
    """
    fig, axes = plt.subplots(4, 4, figsize=(10.2, 9.0))
    fig.subplots_adjust(left=0.105, right=0.988, top=0.855, bottom=0.095,
                        hspace=0.58, wspace=0.34)
    panels = [(j, m, off) for j, (m, off) in enumerate(RECALL)] + [(3, "PSSM precision (q10)", Q10_OFF)]
    for i, (ds, r0) in enumerate(DATASETS):
        for j, mname, off in panels:
            ax = axes[i, j]
            d = read_block(ws, cols, r0 + off)
            y = {name: len(ROWS) - 1 - k for k, name in enumerate(ROWS)}
            vals = [v for v, _ in d.values() if v is not None]
            if zero_based:
                lo, hi = 0.0, max(vals) * 1.18
            else:
                lo, hi = _widen_for_bars(d, *_range_excluding_outlier(sorted(vals)))
                pad = 0.07 * (hi - lo); lo, hi = lo - pad, hi + pad * 1.6
            for name in ROWS:
                v, sd = d.get(name, (None, None))
                if v is None:
                    continue
                c = TEAL if name == OURS_LABEL else GRAY
                # height 0.62 leaves a visible surface gap between adjacent bars
                ax.barh(y[name], v - lo, left=lo, height=0.62, color=c,
                        edgecolor="white", linewidth=0.6, zorder=3)
                if sd is not None:
                    ax.errorbar(v, y[name], xerr=sd, fmt="none", ecolor="#3f3f3f",
                                elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
                if name == OURS_LABEL:
                    ax.text(v + 0.012 * (hi - lo), y[name], f"{v:.3f}", va="center",
                            ha="left", fontsize=6.4, color=TEAL, fontweight="bold")
            ax.set_yticks([y[n] for n in ROWS])
            lab = ax.set_yticklabels(ROWS, fontsize=8.6)
            lab[0].set_color(TEAL); lab[0].set_fontweight("bold")
            ax.set_ylim(-0.7, len(ROWS) - 0.3)
            ax.set_xlim(lo, hi)
            ax.grid(True, axis="x", color=RULE, lw=0.5, zorder=1)
            ax.set_axisbelow(True)
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#bbbbbb")
            ax.tick_params(length=3, width=0.6, colors=INK2, labelsize=7)
            ax.set_title(ds, fontsize=7.6, color=INK, loc="left", pad=3)
            if i == 3:
                ax.set_xlabel("Recall" if j < 3 else "PSSM precision (q10)",
                              fontsize=7.5, color=INK2)
            if j:
                ax.set_yticklabels([])
    heads = [m for m, _ in RECALL] + ["PSSM precision (q10)"]
    for j, h in enumerate(heads):
        axes[0, j].text(0.5, 1.26, h, transform=axes[0, j].transAxes, ha="center",
                        va="bottom", fontsize=10.2, fontweight="bold", color=INK)
    axes[0, 1].text(0.5, 1.56, "a   Antigen recall", transform=axes[0, 1].transAxes,
                    ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    axes[0, 3].text(0.5, 1.56, "b   PSSM precision", transform=axes[0, 3].transAxes,
                    ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    note = ("Bars run from zero, as they must: bar length encodes the value, so a truncated bar "
            "axis would turn a 3% difference into an apparent 3-fold one.\nThe cost is that every "
            "method is compressed into the top of its range and the between-method differences "
            "are hard to read — compare the dot-plot version."
            if zero_based else
            "TRUNCATED BAR AXES — SHOWN AS A COUNTEREXAMPLE, DO NOT PUBLISH. Bar length no longer "
            "means anything: tiny gaps read as large ones.")
    fig.text(0.008, 0.016, note, fontsize=6.5, color=MUTED, linespacing=1.5)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"wrote {out}")


def fig_lambda(curves, out):
    """Per-head accuracy against lambda, with a binned trend over the heads that trained.

    Two different questions get separated here rather than averaged together:

      quality given success -- the trend line, over heads that trained
      probability of success -- the collapse count, annotated separately

    A head whose loss barely moved lands far below the bulk. Those collapses are NOT noise:
    they concentrate at high lambda, so averaging them into the trend would blend "how good is
    a working head" with "how often does training fail", and report neither. The trend uses
    surviving heads; the collapses are reported as a count with their lambda range.
    """
    panels = [("RSV-A  F", "conserved", "cu_lora100_ALL_orig.json", "#2a78d6"),
              ("Dengue-2  E", "intermediate", "cu_denv2_50_ALL_orig.json", "#c8a35a"),
              ("Influenza H3N2  HA", "antigenic drift", "cu_h3n2_51_ALL_orig.json", "#e34948"),
              ("SARS-CoV-2  spike", "positive selection", "cu_sc2_50_ALL_orig.json", "#1b9e77")]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.1))
    fig.subplots_adjust(left=0.072, right=0.99, top=0.775, bottom=0.195, wspace=0.33)
    for k, (name, tag, f, col) in enumerate(panels):
        ax = axes[k]
        c = json.load(open(os.path.join(curves, f)))
        lams, acc = np.array(c["lams"], float), np.array(c["single"], float)
        # a collapsed head sits far below the bulk; MAD is robust to exactly these outliers
        med = np.median(acc)
        mad = np.median(np.abs(acc - med)) or 1e-9
        ok = acc > med - 8 * mad
        nbad = int((~ok).sum())

        ax.scatter(lams[ok], acc[ok], s=24, facecolor=col, edgecolor="white",
                   linewidth=0.5, alpha=0.55, zorder=3)
        edges = np.linspace(lams[ok].min(), lams[ok].max(), 7)
        mids, mns = [], []
        for a_, b_ in zip(edges[:-1], edges[1:]):
            m = ok & (lams >= a_) & ((lams < b_) if b_ < edges[-1] else (lams <= b_))
            if m.sum():
                mids.append(lams[m].mean()); mns.append(acc[m].mean())
        ax.plot(mids, mns, "-s", color=col, lw=2.0, ms=5, zorder=4)
        peak = mids[int(np.argmax(mns))]
        ax.annotate(f"trend peak λ ≈ {peak:.2f}", xy=(0.5, 1.005), xycoords="axes fraction",
                    ha="center", va="bottom", fontsize=9.5, color=col, fontweight="bold")

        lo, hi = acc[ok].min(), acc[ok].max()
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        if nbad:                                     # collapses: counted, not silently dropped
            ax.scatter(lams[~ok], np.full(nbad, lo - pad * 0.72), s=26, marker="v",
                       facecolor="none", edgecolor=col, linewidth=0.9, zorder=5, clip_on=False)
        ax.set_title(f"{name}  ({tag})", fontsize=10.5, color=INK, loc="left", pad=16)
        ax.text(-0.02, 1.22, "abcd"[k], transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="top", ha="right", color=INK)
        ax.set_xlabel("λ", fontsize=10.5, color=INK2)
        if k == 0:
            ax.set_ylabel("test recall hit@10  (single head)", fontsize=10, color=INK2)
        ax.set_xlim(-0.03, 1.03)
        ax.grid(True, axis="y", color="#ececec", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
        ax.tick_params(colors=INK2, length=3, width=0.6, labelsize=9.5)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="/home/ubuntu/manifold_push/tmp_updated/"
                                      "antigen_rerun_full_trainonly.xlsx")
    ap.add_argument("--curves", default="/home/ubuntu/manifold_push/tmp_figs/audit_data")
    ap.add_argument("--out-dir", default="manuscript/figures")
    ap.add_argument("--ext", default="svg", help="svg for the manuscript, png to eyeball")
    ap.add_argument("--bars", action="store_true",
                    help="also render the bar-chart alternative (and a truncated counterexample)")
    ap.add_argument("--split", action="store_true",
                    help="also emit recall and precision as separate figures")
    a = ap.parse_args()
    ws = load_workbook(a.xlsx)["results"]
    cols = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1) if ws.cell(1, c).value}
    os.makedirs(a.out_dir, exist_ok=True)
    fig_combined(ws, cols, os.path.join(a.out_dir, f"antigen_benchmark.{a.ext}"))
    if a.bars:
        fig_bars(ws, cols, os.path.join(a.out_dir, f"antigen_benchmark_bars.{a.ext}"))
        fig_bars(ws, cols, os.path.join(a.out_dir, f"antigen_benchmark_bars_truncated.{a.ext}"),
                 zero_based=False)
    if a.split:
        fig_recall(ws, cols, os.path.join(a.out_dir, f"antigen_recall.{a.ext}"))
        fig_precision(ws, cols, os.path.join(a.out_dir, f"antigen_precision.{a.ext}"))
    fig_lambda(a.curves, os.path.join(a.out_dir, f"antigen_lambda.{a.ext}"))


if __name__ == "__main__":
    main()
