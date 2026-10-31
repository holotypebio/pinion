#!/usr/bin/env python3
"""
The next-substitution task (manuscript/figures/next_substitution_overview_task.svg, the main text's Model section).

An observed parent -> child transition on a tree, the parent's protein and coding sequence,
the nine single-nucleotide neighbors of one codon, and the whole candidate set the model
places P(m) over and is scored on.

Set at the shared canvas width and type scale, so it reads at column width, with fonts, text
measuring and the drawing primitives from scripts/svg_schematic.py. Byte-reproducible. Run by
the Snakefile's task_figure rule (`snakemake schematic_figures`), or directly:

    python3 scripts/build_task_figure.py [--out manuscript/figures/next_substitution_overview_task.svg]
"""
import argparse, math
from pathlib import Path

from svg_schematic import *   # palette, canvas, type scale, running example, primitives, emit


# ============================================================== THE TASK =====
def task():
    YA   = 100                                   # the flow axis
    CAPY = 168                                   # shared caption baseline

    # ---- 1  an observed branch on the tree ------------------------------------
    TX = -12                                     # the tree, nudged to the margin
    ty = [61 + 13 * i for i in range(7)]
    a_ = (86 + TX, (ty[0] + ty[1]) / 2)
    b_ = (72 + TX, (a_[1] + ty[2]) / 2)
    c_ = (86 + TX, (ty[3] + ty[4]) / 2)          # focal child
    d_ = (56 + TX, (c_[1] + ty[5]) / 2)          # focal parent x
    e_ = (42 + TX, (b_[1] + d_[1]) / 2)
    rt = (30 + TX, (e_[1] + ty[6]) / 2)
    TE = [t + TX for t in (114, 104, 118, 110, 116, 101, 117)]    # ragged tips

    def vl(x, y1, y2, col=TREELN, sw=1.0): line(x, y1, x, y2, stroke=col, sw=sw, cap="butt")
    def hl(y, x1, x2, col=TREELN, sw=1.0): line(x1, y, x2, y, stroke=col, sw=sw, cap="butt")

    vl(rt[0], e_[1], ty[6]); hl(e_[1], rt[0], e_[0]); hl(ty[6], rt[0], TE[6])
    vl(e_[0], b_[1], d_[1]); hl(b_[1], e_[0], b_[0]); hl(d_[1], e_[0], d_[0])
    vl(b_[0], a_[1], ty[2]); hl(a_[1], b_[0], a_[0]); hl(ty[2], b_[0], TE[2])
    vl(a_[0], ty[0], ty[1]); hl(ty[0], a_[0], TE[0]); hl(ty[1], a_[0], TE[1])
    vl(d_[0], c_[1], ty[5]); hl(ty[5], d_[0], TE[5])
    vl(c_[0], ty[3], ty[4]); hl(ty[3], c_[0], TE[3]); hl(ty[4], c_[0], TE[4])
    for k, te in enumerate(TE):
        circ(te, ty[k], 1.8, fill=TREELN, stroke=TREELN, sw=0)

    hl(c_[1], d_[0], c_[0], col=RED, sw=2.0)
    txt((d_[0] + c_[0]) / 2, c_[1] - 6, "*{m}*", size=F_SMALL, fill=RED, anchor="middle")
    circ(d_[0], c_[1], 3.0, fill=BLUE, stroke=BLUE)
    circ(c_[0], c_[1], 3.0, fill="#fff", stroke=RED, sw=1.4)
    txt(d_[0] - 6, c_[1] + 4, "*{x}", size=F_BODY, fill=BLUE, anchor="end")

    txt(ML, CAPY,      "an observed", size=F_BODY)
    txt(ML, CAPY + 14, "parent → child", size=F_BODY)

    arrow(110, YA, 124, YA)

    # ---- 2  the parent's protein and coding sequence ---------------------------
    rw, rg, rx0 = 20, 3, 140
    ry0, rh = 78, 24
    dy0, dh = 110, 19
    CODON = ["T", "A", "T"]
    fx0 = rx0 + FOC * (rw + rg)

    # the neighbor grid's geometry, needed first so the zoom wedge lies beneath it
    GW, GH, GG = 46, 26, 4
    GX0 = 300
    GY0 = YA - (3 * GH + 2 * GG) / 2
    GX1 = GX0 + 3 * GW + 2 * GG
    GY1 = GY0 + 3 * GH + 2 * GG

    add(f'<path d="M{fx0+rw:.1f},{dy0:.1f} L{GX0:.1f},{GY0:.1f} L{GX0:.1f},{GY1:.1f} '
        f'L{fx0+rw:.1f},{dy0+dh:.1f} Z" fill="{BLUEPALE}" stroke="none" opacity="0.8"/>')
    line(fx0 + rw, dy0, GX0, GY0, stroke=BLUEMID, sw=0.7, op="0.65")
    line(fx0 + rw, dy0 + dh, GX0, GY1, stroke=BLUEMID, sw=0.7, op="0.65")

    for i, aa in enumerate(RES):
        x = rx0 + i * (rw + rg)
        f = (i == FOC)
        rect(x, ry0, rw, rh, r=3, fill=BLUEFILL if f else OFFW,
             stroke=BLUE if f else BOXLN, sw=1.2 if f else 0.8)
        txt(x + rw / 2, ry0 + 16, aa, size=F_RES, fill=BLUE if f else INK,
            anchor="middle", weight="600", cls="mono")
        if f:
            rect(x, dy0, rw, dh, r=3, fill=BLUEPALE, stroke=BLUE, sw=1.1)
            for j, ch in enumerate(CODON):
                txt(x + 4 + j * 6, dy0 + 13, ch, size=F_SMALL, fill=BLUE,
                    weight="600", anchor="middle", cls="mono")
        else:
            for j in range(3):
                rect(x + j * 7.1, dy0, 5.8, dh, r=1.6, fill=CREAM, stroke=CREAMLN, sw=0.7)
    for yy, hh in ((ry0, rh), (dy0, dh)):
        txt(rx0 - 8, yy + hh / 2 + 4, "…", size=F_RES, fill=FAINT, anchor="middle")
        txt(rx0 + 5 * (rw + rg) + 5, yy + hh / 2 + 4, "…", size=F_RES, fill=FAINT, anchor="middle")

    line(fx0 + rw / 2, ry0 + rh, fx0 + rw / 2, dy0, stroke=BLUEMID, sw=0.8, dash="1.5 2")
    txt(fx0 + rw / 2, dy0 + 32, "codon *{i}", size=F_SMALL, fill=BLUE, anchor="middle")
    txt(132, CAPY,      "parent coding sequence *{x}", size=F_BODY)     # x DNA, a protein, as in the text
    txt(132, CAPY + 14, "and its protein *{a}", size=F_BODY)

    # ---- 3  the codon's nine single-nucleotide neighbors -----------------------
    GRID = [
        [("AAT", 0, "N", "ns"), ("CAT", 0, "H", "ns"), ("GAT", 0, "D", "ns")],
        [("TCT", 1, "S", "ns"), ("TGT", 1, "C", "ns"), ("TTT", 1, "F", "star")],
        [("TAA", 2, "*", "stop"), ("TAC", 2, "Y", "syn"), ("TAG", 2, "*", "stop")],
    ]
    # blue keeps the parent's bases, as in TAT beside it; the changed base and its amino acid are
    # gray for a candidate that didn't happen (the text gray, dark enough to read as content; gray
    # is the candidate pool in every figure) and red for the one that did (m*). Stops stay faint.
    for r, row in enumerate(GRID):
        y = GY0 + r * (GH + GG)
        txt(GX0 - 6, y + 17, f"nt {r + 1}", size=F_SMALL, fill=FAINT, anchor="end")
        for c, (codon, mpos, aa, kind) in enumerate(row):
            x = GX0 + c * (GW + GG)
            if kind == "star":
                rect(x, y, GW, GH, r=3, fill=REDFILL, stroke=RED, sw=1.3)
                hotcol, acol = RED, RED
            elif kind == "syn":
                rect(x, y, GW, GH, r=3, fill=CREAM, stroke=CREAMLN, sw=0.9)
                hotcol, acol = TEXT, TEXT
            elif kind == "stop":
                rect(x, y, GW, GH, r=3, fill="#fff", stroke=BOXLN, sw=0.8, dash="2 2")
                hotcol, acol = MUTED, FAINT
            else:
                rect(x, y, GW, GH, r=3, fill="#fff", stroke=BOXLN, sw=0.9)
                hotcol, acol = TEXT, TEXT
            for j, ch in enumerate(codon):
                hot = (j == mpos)
                txt(x + 6 + j * 6, y + 17, ch, size=F_SMALL, cls="mono",
                    fill=hotcol if hot else BLUE, weight="600" if hot else None)
            txt(x + 26, y + 17, "→", size=F_SMALL, fill=FAINT)
            txt(x + 35, y + 17, aa, size=F_RES if kind != "stop" else F_BODY, fill=acol, cls="mono",
                weight="600" if kind in ("ns", "star") else None)

    txt(GX0 - 28, GY0 - 9, "all nine neighbors of that codon", size=F_BODY)
    txt(GX0 - 28, CAPY, "each one a candidate", size=F_BODY)
    arrow(GX1 + 8, YA, GX1 + 22, YA)

    # ---- 4  the whole candidate set ---------------------------------------------
    AX = GX1 + 30
    txt(AX, GY0 + 9, "9*{L} candidates", size=F_CALL, fill=INK, weight="600")
    txt(AX, GY0 + 24, "nine per codon", size=F_SMALL, fill=TEXT)

    # the model's P(m) as bars over the candidates, gray as the candidate pool and red for m*: most are low
    # (most mutations are deleterious), a few moderate, and the realized m* the tallest
    PM = [3, 8, 2, 4, 12, 2, 3, 6, 2, 10, 3, 2, 5, 3, 26, 4, 2, 8, 3, 2, 13, 3, 5, 2]
    base, star_i, step = YA + 23, PM.index(max(PM)), 5.6     # even space above ("nine per codon") and below (caption)
    line(AX - 2, base + 0.5, AX + len(PM) * step - 1, base + 0.5, stroke=BOXLN, sw=0.8)
    for i, h in enumerate(PM):
        hot = (i == star_i)
        rect(AX + i * step, base - h, 3.0, h, r=1.0, fill=RED if hot else GREYLN,
             stroke=RED if hot else GREYLN, sw=0.5)
    txt(AX + len(PM) * step + 2, base - 3, "…", size=F_BODY, fill=FAINT)
    sx = AX + star_i * step + 1.5
    line(sx, base + 4, sx, base + 10, stroke=RED, sw=0.9)
    txt(sx, base + 23, "*{m}*", size=F_BODY, fill=RED, anchor="middle")

    txt(AX, CAPY,      "the model's P(*{m}) over all", size=F_BODY)
    txt(AX, CAPY + 14, "candidates, scored on !{*{m}*}", size=F_BODY)

    # ---- legend -----------------------------------------------------------------
    LY = 202
    leg = [("ns", "nonsynonymous"), ("syn", "synonymous, γ = 0"),
           ("stop", "stop"), ("star", "realized *{m}*")]
    lx = GX0 - 28
    for kind, label in leg:
        if kind == "star":   rect(lx, LY - 8, 9, 9, r=2, fill=REDFILL, stroke=RED, sw=1.2)
        elif kind == "syn":  rect(lx, LY - 8, 9, 9, r=2, fill=CREAM, stroke=CREAMLN, sw=0.9)
        elif kind == "stop": rect(lx, LY - 8, 9, 9, r=2, fill="#fff", stroke=BOXLN, sw=0.8, dash="2 2")
        else:                rect(lx, LY - 8, 9, 9, r=2, fill="#fff", stroke=BOXLN, sw=0.9)
        txt(lx + 13, LY, label, size=F_SMALL, fill=MUTED)
        lx = extents[-1][1] + 12


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "manuscript/figures/next_substitution_overview_task.svg")
    emit(ap.parse_args().out, W, 30, 185, task)
