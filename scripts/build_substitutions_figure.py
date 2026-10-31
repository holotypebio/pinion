#!/usr/bin/env python3
"""
Why next-substitution training does not need an equilibrium corpus
(manuscript/figures/substitutions_recover_gamma.svg).

1  the climb   sequences sampled partway up a fixed landscape, on unrelated branches --
               jittered steps, one of them leftward past the peak. The rise of a step is s,
               so gamma = 2 Ne s is readable off the landscape.
2  ell         the model's wildtype-marginal scores for the candidates, gamma = kappa ell
3  phi         the Kimura tilt
4  P(m)        normalized over the candidate pool

Set at the shared canvas width and type scale, so it reads at column width like the other
schematics, with the shared running example (Y -> F) and fonts, text measuring and the drawing
primitives from scripts/svg_schematic.py. Byte-reproducible. Run by the Snakefile's substitutions_figure rule
(`snakemake schematic_figures`), or directly:

    python3 scripts/build_substitutions_figure.py [--out manuscript/figures/substitutions_recover_gamma.svg]
"""
import argparse, math
from pathlib import Path

from svg_schematic import *   # palette, canvas, type scale, running example, primitives, emit

FLOW = 104          # the horizontal axis every panel is built around
AXL  = 162          # shared baseline for the axis labels
CAPY = 190          # shared caption baseline

# the candidate pool, shared by panels 2-4 so they cannot drift:
# gamma = kappa * ell, sorted descending; the reference REF has gamma = 0, ALT is realized
CANDS = [(ALT, 1.9), ("C", 0.7), (REF, 0.0), ("S", -0.6),
         ("N", -1.2), ("H", -2.4), ("D", -3.6)]
RH    = 12
ROW0  = FLOW - 40.5

def phi(g): return 1.0 if abs(g) < 1e-9 else g / (1 - math.exp(-g))

def caption(cx, s):
    txt(cx, CAPY, s, size=F_BODY, anchor="middle")


def figure():
    # ============================================ 1. the climb ==================
    PX0, PX1 = 30, 170
    PY0, PY1 = 44, 164
    MU, TWOSIG2 = 0.72, 0.1352

    def fit(t):  return math.exp(-((MU - t) ** 2) / TWOSIG2)
    def lx(t):   return PX0 + t * (PX1 - PX0)
    def ly(f):   return PY1 - f * (PY1 - PY0)

    line(PX0 - 6, PY1, PX1 + 4, PY1, stroke=BOXLN, sw=0.8)
    line(PX0 - 6, PY1 + 3, PX0 - 6, PY0 - 4, stroke=BOXLN, sw=0.8)
    txt(PX0 - 2, PY0 + 2, "fitness *{f}", size=F_BODY)

    pts, t = [], 0.0
    while t <= 1.0001:
        pts.append(f"{lx(t):.1f},{ly(fit(t)):.1f}"); t += 0.01
    path("M" + " L".join(pts), stroke=LANDLN, sw=2.1)

    # steps from unrelated branches: uneven spacing, uneven length, and one
    # that runs leftward from beyond the peak
    STEPS   = [(0.07, 0.18), (0.30, 0.38), (0.45, 0.55), (0.94, 0.86)]
    BRACKET = 2

    for tp, tc in STEPS:
        xp, yp = lx(tp), ly(fit(tp))
        xc, yc = lx(tc), ly(fit(tc))
        dx, dy = xc - xp, yc - yp
        L = math.hypot(dx, dy)
        arrow(xp, yp, xc - dx / L * 5.5, yc - dy / L * 5.5, stroke=RED, sw=1.6, marker="ared")
        circ(xp, yp, 3.4, fill=BLUE, stroke=BLUE)
        circ(xc, yc, 3.4, fill="#fff", stroke=RED, sw=1.4)

    tp, tc = STEPS[BRACKET]
    xp, yp = lx(tp), ly(fit(tp))
    xc, yc = lx(tc), ly(fit(tc))
    BX = xc + 9
    line(xp + 4, yp, BX + 3, yp, stroke=BLUEMID, sw=0.8, dash="1.5 2")
    line(BX, yp, BX, yc, stroke=TEXT, sw=0.9, cap="butt")
    line(BX - 3, yp, BX + 3, yp, stroke=TEXT, sw=0.9, cap="butt")
    line(BX - 3, yc, BX + 3, yc, stroke=TEXT, sw=0.9, cap="butt")
    txt(BX + 7, (yp + yc) / 2 + 4, "*{s}", size=F_BODY)
    txt(BX + 7, yp + 15, "γ = 2*{N}_{e}*{s}", size=F_BODY)
    txt(xp - 6, yp - 6, REF, size=F_BODY, fill=INK, weight="600", anchor="end", cls="mono")
    txt(xc - 6, yc - 6, ALT, size=F_BODY, fill=INK, weight="600", anchor="end", cls="mono")

    caption((PX0 + PX1) / 2, "Sampled substitutions")
    arrow(178, FLOW, 196, FLOW)
    txt(187, FLOW - 10, "pLM", size=F_SMALL, anchor="middle")

    # ============================================ 2. wildtype-marginal gamma ====
    ZX, GSCALE = 262, 11.0
    line(ZX, ROW0 - 6, ZX, ROW0 + 6 * RH + 15, stroke=BOXLN, sw=0.8)
    for i, (aa, g) in enumerate(CANDS):
        y = ROW0 + i * RH
        isf = (aa == ALT)
        txt(ZX - 46, y + 8, aa, size=F_BODY, fill=INK, weight="600", anchor="end", cls="mono")
        if aa == REF:
            circ(ZX, y + 4.5, 2.6, fill=BLUE, stroke=BLUE, sw=0.8)
            txt(ZX + 7, y + 8, "reference *{r}", size=F_SMALL, fill=MUTED)
            continue
        w = abs(g) * GSCALE
        rect(ZX if g > 0 else ZX - w, y, w, 9, r=2,
             fill=REDFILL if isf else GREY, stroke=RED if isf else GREYLN, sw=1.1 if isf else 0.8)
        if isf:
            txt(ZX + w + 6, y + 8, "*{m}*", size=F_SMALL, fill=RED)
    txt(ZX, AXL, "0", size=F_SMALL, fill=MUTED, anchor="middle")
    txt(ZX + 34, AXL, "γ = κ ℓ", size=F_BODY, anchor="middle")

    caption(268, "Wildtype-marginal scores")
    arrow(326, FLOW, 346, FLOW)

    # ============================================ 3. the Kimura tilt ============
    CX0, CX1 = 358, 446
    CY0, CY1 = FLOW - 43, FLOW + 43
    G_LO, G_HI, P_HI = -5.0, 3.2, 4.4
    def gx(g): return CX0 + (g - G_LO) / (G_HI - G_LO) * (CX1 - CX0)
    def py(p): return CY1 - p / P_HI * (CY1 - CY0)

    line(CX0 - 4, py(0), CX1 + 5, py(0), stroke=BOXLN, sw=0.8)
    line(CX0 - 4, CY1 + 3, CX0 - 4, CY0 - 5, stroke=BOXLN, sw=0.8)
    line(CX0 - 4, py(1), CX1 + 5, py(1), stroke="#c8c6c1", sw=0.8, dash="3 2")
    txt(CX0 + 1, py(1) - 6, "φ = 1", size=F_SMALL, fill=MUTED)
    cpts, g = [], G_LO
    while g <= G_HI + 1e-9:
        cpts.append(f"{gx(g):.1f},{py(phi(g)):.1f}"); g += 0.05
    path("M" + " L".join(cpts), stroke=LANDLN, sw=1.7)

    for aa, g in CANDS:                       # the candidate pool
        if aa in (ALT, REF): continue
        circ(gx(g), py(phi(g)), 2.3, fill="#fff", stroke=GREYLN, sw=1.1)
    for aa, g in CANDS:                       # reference and realized, on top
        if aa == REF:
            circ(gx(g), py(phi(g)), 2.8, fill=BLUE, stroke=BLUE)
        elif aa == ALT:
            circ(gx(g), py(phi(g)), 3.0, fill="#fff", stroke=RED, sw=1.4)
    txt(CX0 + 1, CY0 + 11, "fixation weight φ", size=F_SMALL)
    txt((CX0 + CX1) / 2, AXL, "γ", size=F_BODY, anchor="middle")

    caption((CX0 + CX1) / 2, "Kimura tilt")

    NX = CX1 + 16
    arrow(NX, FLOW, NX + 28, FLOW)
    txt(NX + 14, FLOW - 10, "normalize", size=F_SMALL, anchor="middle")

    # ============================================ 4. P(m) =======================
    PMX, PMW = 500, 66
    phis = [phi(g) for _, g in CANDS]
    tot  = sum(phis)
    pmax = phis[0] / tot
    for i, ((aa, g), ph) in enumerate(zip(CANDS, phis)):
        p = ph / tot
        y = ROW0 + i * RH
        s_ = (aa == ALT)
        rect(PMX, y, max(1.8, PMW * p / pmax), 9, r=2,
             fill=REDFILL if s_ else GREY, stroke=RED if s_ else GREYLN, sw=1.1 if s_ else 0.8)
        if s_:        txt(PMX + PMW + 6, y + 8, "*{m}*", size=F_SMALL, fill=RED)
        if aa == REF: txt(PMX + 40, y + 8, "synonymous", size=F_SMALL, fill=MUTED)
    txt(PMX, AXL, "P(*{m})", size=F_BODY)

    caption(540, "Next-substitution P(*{m})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "manuscript/figures/substitutions_recover_gamma.svg")
    emit(ap.parse_args().out, W, 18, 192, figure, markers=(("agray", MUTED), ("ared", RED)), marker_size=5.4)
