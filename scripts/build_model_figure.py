#!/usr/bin/env python3
"""
The next-substitution model (manuscript/figures/next_substitution_overview_model.svg, the main text's Model section).

One shared protein language model, two objectives: masked conditionals (MLM) from a
sequence corpus, and wildtype-marginal log-odds of observed transitions read out through
Kimura fixation, weighted by the mutation spectrum and normalized into P(m). Details the
caption or text carry (the full loss formulas) are left out.

Set at the shared canvas width and type scale, so it reads at column width, with fonts, text
measuring and the drawing primitives from scripts/svg_schematic.py. Byte-reproducible. Run by
the Snakefile's model_figure rule (`snakemake schematic_figures`), or directly:

    python3 scripts/build_model_figure.py [--out manuscript/figures/next_substitution_overview_model.svg]
"""
import argparse, math
from pathlib import Path

from svg_schematic import *   # palette, canvas, type scale, running example, primitives, emit


# ============================================================= THE MODEL =====
def model():
    Y_MLM, Y_SUB = 304, 454

    # ---- 1  inputs --------------------------------------------------------------
    IX0, IW = ML, 162
    bw, bg = 20, 3
    bx0 = IX0 + 30

    def seq_card(Y, seq, head, cap, accent, masked=None):
        # bare residue tiles, as in the task figure: the heading and the focal residue carry the colour
        txt(IX0, Y - 20, head, size=F_HEAD, fill=accent, weight="600")
        for i, aa in enumerate(seq):
            x = bx0 + i * (bw + bg)
            m = (aa == masked)
            f = (i == FOC and masked is None)
            rect(x, Y - 10, bw, 20, r=3,
                 fill=CREAM if m else (BLUEFILL if f else OFFW),
                 stroke="#b9b3a2" if m else (BLUE if f else BOXLN), sw=1.1 if (m or f) else 0.8)
            txt(x + bw / 2, Y + 5, aa, size=F_RES, cls="mono",
                fill="#6b6454" if m else (BLUE if f else INK), anchor="middle", weight="600")
        txt(bx0 - 8, Y + 5, "…", size=F_RES, fill=FAINT, anchor="middle")
        txt(bx0 + 5 * (bw + bg) + 6, Y + 5, "…", size=F_RES, fill=FAINT, anchor="middle")
        txt(IX0 + 8, Y + 5, "*{%s}" % ("ã" if masked else "a"), size=F_BODY,     # the protein the pLM reads
            fill=TEXT if masked else BLUE)
        txt(IX0, Y + 27, cap, size=F_BODY)

    seq_card(Y_MLM, ["K", "L", "?", "G", "T"], "sequence corpus", "one site masked", TEXT, masked="?")
    seq_card(Y_SUB, RES, "observed transitions", "nothing masked", BLUE)

    # ---- 2  one shared encoder --------------------------------------------------
    EX0, EX1, EY0, EY1 = 194, 262, 272, 486
    # an outline only (nothing white to glow on the page), its layer rules above and below the label
    rect(EX0, EY0, EX1 - EX0, EY1 - EY0, r=6, fill="none", stroke=BOXLN, sw=1.0)
    for i in (0, 1, 4, 5):
        line(EX0 + 10, EY0 + 20 + i * 36, EX1 - 10, EY0 + 20 + i * 36, stroke=RULE, sw=0.8, op="0.8")
    ecx = (EX0 + EX1) / 2
    txt(ecx, EY0 + 91, "protein", size=F_HEAD, anchor="middle", weight="600")
    txt(ecx, EY0 + 105, "language", size=F_HEAD, anchor="middle", weight="600")
    txt(ecx, EY0 + 119, "model", size=F_HEAD, anchor="middle", weight="600")
    txt(ecx, EY0 + 134, "ESMC · θ", size=F_SMALL, fill=MUTED, anchor="middle")
    txt(ecx, EY1 + 15, "shared weights", size=F_SMALL, fill=MUTED, anchor="middle")

    arrow(IX0 + IW + 4, Y_MLM, EX0 - 4, Y_MLM)
    arrow(IX0 + IW + 4, Y_SUB, EX0 - 4, Y_SUB, stroke=BLUE, marker="ablue")

    # ---- 3a  MLM: masked conditionals, into the objective ----------------------
    HX = 284
    arrow(EX1 + 4, Y_MLM, HX - 6, Y_MLM)
    for i, (aa, v) in enumerate([("Y", 1.00), ("I", 0.52), ("D", 0.23)]):
        y = Y_MLM - 24 + i * 17
        txt(HX + 2, y + 10, aa, size=F_BODY, fill=INK, weight="600", cls="mono")
        rect(HX + 14, y, 62 * v, 12, r=3, fill=BLUEFILL, stroke=BLUE, sw=0.9)
    txt(HX, Y_MLM + 34, "masked conditionals", size=F_BODY)
    txt(HX, Y_MLM + 47, "p(*{a}_{i} | *{ã})", size=F_BODY)

    OX0, OH = 412, 66
    OY0, OW = Y_MLM - OH / 2, MR - 412
    arrow(HX + 84, Y_MLM, OX0 - 5, Y_MLM)
    txt((HX + 84 + OX0 - 5) / 2, Y_MLM - 6, "L_{MLM}", size=F_BODY, anchor="middle")
    rect(OX0, OY0, OW, OH, r=6, fill=BLUEPALE, stroke="#cddbea", sw=1.0)
    txt(OX0 + 11, OY0 + 18, "co-training objective", size=F_BODY, fill=BLUE, weight="600")
    txt(OX0 + 11, OY0 + 38, "L = (1 − λ) L_{MLM} + λ L_{subst}", size=F_RES, fill=INK)
    txt(OX0 + 11, OY0 + 55, "λ = 0 pure MLM · λ = 1 pure substitution", size=F_SMALL)

    # ---- 3b  substitutions: log-odds, fixation, the next-substitution law -------
    arrow(EX1 + 4, Y_SUB, HX - 6, Y_SUB, stroke=BLUE, marker="ablue")
    txt(HX, Y_SUB - 52, "wildtype log-odds ℓ", size=F_BODY)

    ZX, SCALE, RH = 330, 10.5, 12
    rows = [("Y", None), ("F", 1.46), ("C", 0.38), ("S", -0.23),
            ("N", -0.92), ("H", -1.85), ("D", -2.77)]
    r_y0 = Y_SUB - 39                                   # 7 rows centred on the lane axis
    AXL  = Y_SUB + 58                                   # shared axis-label baseline
    line(ZX, r_y0 - 6, ZX, r_y0 + 6 * RH + 12, stroke=BOXLN, sw=0.8)
    for i, (aa, l) in enumerate(rows):
        y = r_y0 + i * RH
        isf = (aa == ALT)
        txt(ZX - 34, y + 8, aa, size=F_BODY, fill=RED if isf else INK, weight="600",
            anchor="end", cls="mono")
        if l is None:
            circ(ZX, y + 4, 2.4, fill=BLUE, stroke=BLUE, sw=0.8)
            txt(ZX + 6, y + 7, "ref *{r}", size=F_SMALL, fill=MUTED)
            continue
        w = abs(l) * SCALE
        rect(ZX if l > 0 else ZX - w, y, w, 9, r=2,
             fill=REDFILL if isf else GREY, stroke=RED if isf else GREYLN, sw=1.1 if isf else 0.8)
        if isf:
            txt(ZX + w + 4, y + 7, "*{m}*", size=F_SMALL, fill=RED)
    txt(ZX, AXL, "0", size=F_SMALL, fill=MUTED, anchor="middle")
    txt(ZX + 22, AXL, "ℓ", size=F_BODY, anchor="middle")

    # Kimura fixation
    arrow(ZX + 42, Y_SUB, 386, Y_SUB, stroke=BLUE, marker="ablue")
    CX0, CX1 = 398, 488
    CY0, CY1 = Y_SUB - 43, Y_SUB + 43
    g_lo, g_hi, p_hi = -5.0, 3.6, 4.4
    def gx(g): return CX0 + (g - g_lo) / (g_hi - g_lo) * (CX1 - CX0)
    def py(p): return CY1 - p / p_hi * (CY1 - CY0)
    def phi(g): return 1.0 if abs(g) < 1e-9 else g / (1 - math.exp(-g))

    line(CX0 - 4, py(0), CX1 + 4, py(0), stroke=BOXLN, sw=0.8)
    line(CX0 - 4, CY1 + 3, CX0 - 4, CY0 - 5, stroke=BOXLN, sw=0.8)
    line(CX0 - 4, py(1), CX1 + 4, py(1), stroke="#c8c6c1", sw=0.8, dash="3 2")
    txt(CX0 + 1, py(1) - 6, "φ = 1", size=F_SMALL, fill=MUTED)
    pts, g = [], g_lo
    while g <= g_hi + 1e-9:
        pts.append(f"{gx(g):.1f},{py(phi(g)):.1f}"); g += 0.1
    path("M" + " L".join(pts), stroke=BLUE, sw=1.7)
    GAMMAS = [("F", 1.9), ("C", 0.5), ("Y", 0.0), ("S", -0.3),
              ("N", -1.2), ("H", -2.4), ("D", -3.6)]
    for aa, g in GAMMAS:
        s = (aa == ALT)
        circ(gx(g), py(phi(g)), 3.0 if s else 2.3, fill=RED if s else CREAM,
             stroke=RED if s else BLUE, sw=1.1 if s else 1.0)
    txt(CX0 + 1, CY0 + 9, "fixation φ", size=F_BODY)
    txt((CX0 + CX1) / 2, AXL, "γ = κ ℓ", size=F_BODY, anchor="middle")

    # weighted by the mutation spectrum and normalized into P(m)
    NX = CX1 + 10
    arrow(NX, Y_SUB, NX + 24, Y_SUB, stroke=BLUE, marker="ablue")
    txt(NX + 12, Y_SUB - 7, "× μ", size=F_SMALL, anchor="middle")

    PX = 534
    phis = [phi(g) for _, g in GAMMAS]
    tot  = sum(phis)
    pmax = phis[0] / tot
    for i, ((aa, g), ph) in enumerate(zip(GAMMAS, phis)):
        p = ph / tot
        y = Y_SUB - 39 + i * RH                         # same pitch and centre as the ℓ chart
        s = (aa == ALT)
        rect(PX, y, max(1.8, 62 * p / pmax), 9, r=2, fill=REDFILL if s else GREY,
             stroke=RED if s else GREYLN, sw=1.1 if s else 0.8)
        if s:         txt(PX + 67, y + 7, "*{m}*", size=F_SMALL, fill=RED, weight="600")
        if aa == REF: txt(PX + 30, y + 7, "synonymous", size=F_SMALL, fill=MUTED)
    txt(PX, AXL, "P(*{m}), normalized", size=F_BODY)

    # its loss feeds the objective
    LX = PX + 46
    arrow(LX, Y_SUB - 46, LX, OY0 + OH + 6, stroke=BLUE, marker="ablue")
    txt(LX - 5, Y_SUB - 60, "L_{subst}", size=F_BODY, fill=BLUE, anchor="end")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "manuscript/figures/next_substitution_overview_model.svg")
    emit(ap.parse_args().out, W, 258, 270, model)
