// Learning scaled selection coefficients from realized substitutions (#fig:substitutions_recover_gamma, the
// supplement's next-substitution section): substitutions sampled along a fitness landscape, the wildtype-marginal
// scores of the candidates at one site, the Kimura tilt φ(γ), and the normalized next-substitution P(m) that scores the
// realized substitution.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) runs the four stages
// left to right with a caption under each. Narrow (320 units, phones) stacks them down a left column on one vertical
// axis and narrates each in a right-hand column, as the task figure does. The stages are drawn once, at their wide
// coordinates, and shifted into place for narrow.
//
// Color: blue is the reference (the parent residue Y, γ = 0); gray the candidate pool and the landscape; red the
// realized substitution m* (Y → F) and the steps up the landscape.
//
// Draws no data (the figure names no dataset=): the running example is ../lib/schematic.js's REF and ALT, and the
// figure's own part of it is below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_BODY, F_SMALL, INK, TEXT, MUTED, LANDLN, BLUE, BLUEMID, RED, REDFILL, BOXLN, GREY, GREYLN, REF,
    ALT, phi, mountSchematic,
} from "../lib/schematic.js";

// ---- the example ------------------------------------------------------------
// The candidate pool, shared by the scores, the tilt and P(m) so they cannot drift: γ = κ ℓ, sorted descending; the
// reference REF has γ = 0 and ALT is realized.
const CANDS = [[ALT, 1.9], ["C", 0.7], [REF, 0.0], ["S", -0.6], ["N", -1.2], ["H", -2.4], ["D", -3.6]];

// ---- wide geometry, shared by both compositions -----------------------------
// The four panels share one frame, each about 120 units wide and 110 tall around FLOW, so none dwarfs the others.
const FLOW = 104;                                // the horizontal axis every panel is built around
const AXL = 170;                                 // shared baseline for the axis labels
const CAPY = 196;                                // shared caption baseline
const RH = 14, ROW0 = FLOW - (6 * RH + 9) / 2;   // candidate rows, centred on FLOW
const HEAD = 5.4;                                // this figure's arrowheads, a little smaller

// ---- stages, at their wide coordinates ---------------------------------------

// Substitutions sampled on a fitness landscape, from unrelated branches: uneven spacing, uneven length, and one that
// runs leftward from beyond the peak. One step is bracketed by its selection coefficient. x 24-151, y 44-161.
function climb(p) {
    const { line, txt, path, arrow, circ } = p;
    const PX0 = 30, PX1 = 146, PY0 = 50, PY1 = 158;
    const MU = 0.72, TWOSIG2 = 0.1352;
    const fit = (t) => Math.exp(-((MU - t) ** 2) / TWOSIG2);
    const lx = (t) => PX0 + t * (PX1 - PX0);
    const ly = (f) => PY1 - f * (PY1 - PY0);

    line(PX0 - 6, PY1, PX1 + 4, PY1, { stroke: BOXLN, sw: 0.8 });
    line(PX0 - 6, PY1 + 3, PX0 - 6, PY0 - 4, { stroke: BOXLN, sw: 0.8 });
    txt(PX0 - 2, PY0 + 2, "fitness *{f}");

    const pts = [];
    for (let t = 0.0; t <= 1.0001; t += 0.01) pts.push(`${lx(t).toFixed(1)},${ly(fit(t)).toFixed(1)}`);
    path("M" + pts.join(" L"), { stroke: LANDLN, sw: 2.1 });

    const STEPS = [[0.07, 0.18], [0.30, 0.38], [0.45, 0.55], [0.94, 0.86]];
    for (const [tp, tc] of STEPS) {
        const xp = lx(tp), yp = ly(fit(tp)), xc = lx(tc), yc = ly(fit(tc));
        const dx = xc - xp, dy = yc - yp, L = Math.hypot(dx, dy);
        arrow(xp, yp, xc - (dx / L) * 5.5, yc - (dy / L) * 5.5, { stroke: RED, sw: 1.6, head: HEAD });
        circ(xp, yp, 3.4, { fill: BLUE, stroke: BLUE });
        circ(xc, yc, 3.4, { fill: "#fff", stroke: RED, sw: 1.4 });
    }

    const [tp, tc] = STEPS[2];
    const xp = lx(tp), yp = ly(fit(tp)), xc = lx(tc), yc = ly(fit(tc));
    const BX = xc + 9;
    line(xp + 4, yp, BX + 3, yp, { stroke: BLUEMID, sw: 0.8, dash: "1.5 2" });
    line(BX, yp, BX, yc, { stroke: TEXT, sw: 0.9, cap: "butt" });
    line(BX - 3, yp, BX + 3, yp, { stroke: TEXT, sw: 0.9, cap: "butt" });
    line(BX - 3, yc, BX + 3, yc, { stroke: TEXT, sw: 0.9, cap: "butt" });
    txt(BX + 7, (yp + yc) / 2 + 4, "*{s}");
    txt(BX + 7, yp + 15, "γ = 2*{N}_{e}*{s}");
    txt(xp - 6, yp - 6, REF, { fill: INK, weight: "600", anchor: "end", cls: "mono" });
    txt(xc - 6, yc - 6, ALT, { fill: INK, weight: "600", anchor: "end", cls: "mono" });
}

// The candidates' wildtype-marginal scores, γ = κ ℓ, around the reference: x 188-304, y 51-173.
const ZX = 248;                                  // the scores' zero line
function scores(p) {
    const { line, txt, circ, rect } = p;
    const GSCALE = 13.0;
    line(ZX, ROW0 - 6, ZX, ROW0 + 6 * RH + 15, { stroke: BOXLN, sw: 0.8 });
    CANDS.forEach(([aa, g], i) => {
        const y = ROW0 + i * RH, isf = aa === ALT;
        txt(ZX - 54, y + 8, aa, { fill: INK, weight: "600", anchor: "end", cls: "mono" });
        if (aa === REF) {
            circ(ZX, y + 4.5, 2.6, { fill: BLUE, stroke: BLUE, sw: 0.8 });
            txt(ZX + 7, y + 8, "reference *{r}", { size: F_SMALL, fill: MUTED });
            return;
        }
        const w = Math.abs(g) * GSCALE;
        rect(g > 0 ? ZX : ZX - w, y, w, 9, { r: 2, fill: isf ? REDFILL : GREY, stroke: isf ? RED : GREYLN,
            sw: isf ? 1.1 : 0.8 });
        if (isf) txt(ZX + w + 6, y + 8, "*{m}*", { size: F_SMALL, fill: RED });
    });
    txt(ZX, AXL, "0", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    txt(ZX + 34, AXL, "γ = κ ℓ", { anchor: "middle" });
}

// The Kimura tilt φ(γ), the candidate pool on it with the reference and the realized substitution on top:
// x 340-461, y 49-173.
const CX0 = 344, CX1 = 456;
function tilt(p) {
    const { line, txt, path, circ } = p;
    const CY0 = FLOW - 50, CY1 = FLOW + 50;
    const G_LO = -5.0, G_HI = 3.2, P_HI = 4.4;
    const gx = (g) => CX0 + ((g - G_LO) / (G_HI - G_LO)) * (CX1 - CX0);
    const py = (v) => CY1 - (v / P_HI) * (CY1 - CY0);

    line(CX0 - 4, py(0), CX1 + 5, py(0), { stroke: BOXLN, sw: 0.8 });
    line(CX0 - 4, CY1 + 3, CX0 - 4, CY0 - 5, { stroke: BOXLN, sw: 0.8 });
    line(CX0 - 4, py(1), CX1 + 5, py(1), { stroke: "#c8c6c1", sw: 0.8, dash: "3 2" });
    txt(CX0 + 1, py(1) - 6, "φ = 1", { size: F_SMALL, fill: MUTED });
    const pts = [];
    for (let g = G_LO; g <= G_HI + 1e-9; g += 0.05) pts.push(`${gx(g).toFixed(1)},${py(phi(g)).toFixed(1)}`);
    path("M" + pts.join(" L"), { stroke: LANDLN, sw: 1.7 });

    for (const [aa, g] of CANDS) {
        if (aa !== ALT && aa !== REF) circ(gx(g), py(phi(g)), 2.3, { fill: "#fff", stroke: GREYLN, sw: 1.1 });
    }
    for (const [aa, g] of CANDS) {
        if (aa === REF) circ(gx(g), py(phi(g)), 2.8, { fill: BLUE, stroke: BLUE });
        else if (aa === ALT) circ(gx(g), py(phi(g)), 3.0, { fill: "#fff", stroke: RED, sw: 1.4 });
    }
    txt(CX0 + 1, CY0 + 11, "fixation weight φ", { size: F_SMALL });
    txt((CX0 + CX1) / 2, AXL, "γ", { anchor: "middle" });
}

// The normalized next-substitution P(m), in the same rows as the scores: x 510-613, y 57-173.
const PMX = 510, PMW = 84;
function pm(p) {
    const { rect, txt } = p;
    const phis = CANDS.map(([, g]) => phi(g));
    const tot = phis.reduce((a, b) => a + b, 0), pmax = phis[0] / tot;
    CANDS.forEach(([aa], i) => {
        const y = ROW0 + i * RH, s = aa === ALT, w = Math.max(1.8, (PMW * phis[i]) / tot / pmax);
        rect(PMX, y, w, 9, { r: 2, fill: s ? REDFILL : GREY, stroke: s ? RED : GREYLN, sw: s ? 1.1 : 0.8 });
        if (s) txt(PMX + PMW + 6, y + 8, "*{m}*", { size: F_SMALL, fill: RED });
        if (aa === REF) txt(PMX + w + 9, y + 8, "synonymous", { size: F_SMALL, fill: MUTED });
    });
    txt(PMX, AXL, "P(*{m})");
}

const CAPTIONS = ["Sampled substitutions", "Wildtype-marginal scores", "Kimura tilt", "Next-substitution P(*{m})"];

// ---- wide: left to right, a caption under each stage -------------------------
function wide(p) {
    const { txt, arrow } = p;
    const caption = (cx, s) => txt(cx, CAPY, s, { anchor: "middle" });

    climb(p);
    caption(88, CAPTIONS[0]);
    arrow(158, FLOW, 178, FLOW, { head: HEAD });
    txt(168, FLOW - 10, "pLM", { size: F_SMALL, anchor: "middle" });

    scores(p);
    caption(ZX - 2, CAPTIONS[1]);
    arrow(312, FLOW, 332, FLOW, { head: HEAD });

    tilt(p);
    caption((CX0 + CX1) / 2, CAPTIONS[2]);
    arrow(469, FLOW, 501, FLOW, { head: HEAD });
    txt(485, FLOW - 10, "normalize", { size: F_SMALL, anchor: "middle" });

    pm(p);
    caption(561, CAPTIONS[3]);
}

// ---- narrow: stacked down one axis, narrated on the right ---------------------
// Each stage keeps its wide geometry, its centre (the scores' zero line) shifted onto the axis; the right column
// starts at NX, each caption level with its stage's middle.
const AXIS = 90, NX = 186;
const STAGES = [
    { draw: climb, shift: [AXIS - 88, -38], mid: 65 },
    { draw: scores, shift: [AXIS - ZX, 98], mid: 210 },
    { draw: tilt, shift: [AXIS - (CX0 + CX1) / 2, 248], mid: 359 },
    { draw: pm, shift: [AXIS - 561, 390], mid: 505 },
];
const ARROWS = [[129, "pLM"], [277, null], [427, "normalize"]];   // between the stages: top, and its label
const NARROW_H = 568;

function narrow(p) {
    const { txt, arrow } = p;
    STAGES.forEach(({ draw, shift, mid }, k) => {
        draw(p.at(...shift));
        txt(NX, mid + 4, CAPTIONS[k]);
    });
    for (const [y, label] of ARROWS) {
        arrow(AXIS, y, AXIS, y + 14, { head: HEAD });
        if (label) txt(AXIS + 7, y + 11, label, { size: F_SMALL });
    }
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: 24, h: 192, draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
