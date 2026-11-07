// The κ readout (#fig:kappa_calibration_kimura_readout, the supplement's converting log-odds to substitution
// probability): a language model's log-odds ℓ, on an arbitrary scale, map to γ = κ ℓ; the Kimura tilt φ(γ) weights each
// candidate, and normalizing gives the distribution P(m) over candidate substitutions.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) sets the readout plot
// beside its normalized bars. Narrow (320 units, phones) redraws the plot across the full width with the bars below.
// readout() draws the plot from its scale and origin, so each composition sizes it to fit; the text stays the size of
// the shared type scale. The wide composition keeps the hand-drawn figure's 680-unit layout, scaled onto the shared
// 640 canvas (s).
//
// Draws no data (the figure names no dataset=): the seven candidates are below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_SMALL, F_RES, INK, TEXT, MUTED, BLUE, BLUEFILL, CREAM, BOXLN, phi, mountSchematic,
} from "../lib/schematic.js";

const s = (v) => (v * 16) / 17;                  // the hand-drawn figure's 680 units onto the 640 canvas

// ---- the example ------------------------------------------------------------
// Seven candidates' γ, and the scale κ drawn between their log-odds and γ.
const GAMMAS = [-5, -3.2, -1.6, -0.9, 0, 1.2, 3.0];
const KAPPA = 2.5;
const G_MAX = 6;                                 // the plot runs over γ in [-G_MAX, G_MAX]

// ---- stages ----------------------------------------------------------------

// The readout: φ(γ) above, the log-odds axis below, a gray line from each candidate's ℓ up to its γ. `g0` is the x of
// γ = 0, `unit` the length of one γ, `axisY` the y of φ = 0 and `yUnit` the height of one φ; x0 is the φ axis and x1
// the γ axis's end. Text offsets are in canvas units, the same at every scale.
function readout(p, { x0, x1, g0, unit, axisY, yUnit }) {
    const { line, txt, path, circ } = p;
    const gx = (g) => g0 + g * unit, py = (v) => axisY - v * yUnit;
    const lx = (g) => g0 + (g * unit) / KAPPA;   // a candidate's log-odds, ℓ = γ / κ, at the same scale
    const lAxisY = axisY + 49, top = py(5.92);

    line(x0, top, x0, axisY, { stroke: BOXLN, sw: 0.8 });
    line(x0 - 4, axisY, x1, axisY, { stroke: BOXLN, sw: 0.8 });
    line(x0, py(1), x1 - 6, py(1), { stroke: "#c8c6c1", sw: 0.8, dash: "3 2" });
    txt(x0 + 8, top + 9, "fixation weight φ");
    txt(x0 + 8, py(1) - 7, "neutral φ = 1");
    txt(g0 + 5, axisY - 6, "0");
    txt(x1 + 6, axisY + 4, "γ");

    const pts = [];
    for (let g = -G_MAX; g <= G_MAX + 1e-9; g += 0.1) pts.push(`${gx(g).toFixed(1)},${py(phi(g)).toFixed(1)}`);
    path("M" + pts.join(" L"), { stroke: BLUE, sw: 1.7 });

    line(g0, py(1) + 5, g0, lAxisY - 3, { stroke: MUTED, sw: 0.6, dash: "3 2" });
    for (const g of GAMMAS) line(lx(g), lAxisY - 5, gx(g), axisY + 6, { stroke: MUTED, sw: 0.75, op: 0.4 });
    line(lx(GAMMAS[0]) - 11, lAxisY, lx(GAMMAS[GAMMAS.length - 1]) + 11, lAxisY, { stroke: BOXLN, sw: 0.8 });
    for (const g of GAMMAS) {
        circ(gx(g), py(phi(g)), 3.8, { fill: CREAM, stroke: TEXT, sw: 0.9 });
        circ(lx(g), lAxisY, 2.4, { fill: CREAM, stroke: TEXT, sw: 0.8 });
    }
    txt(g0, lAxisY + 20, "model log-odds ℓ — arbitrary scale", { anchor: "middle" });
    txt(g0 + 4.73 * unit, lAxisY - 19, "γ = κ ℓ", { size: F_RES, fill: INK, anchor: "middle" });
}

// The candidates' P(m), normalized, largest first, from (x, y): 141 × 132.
function normalized(p, x, y) {
    const phis = GAMMAS.map(phi).sort((a, b) => b - a);
    phis.forEach((v, i) => {
        const w = Math.max(1.8, (s(150) * v) / phis[0]);
        p.rect(x, y + i * s(21), w, 12, { r: w < 6 ? 1 : 3, fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
    });
}

const CAPTION = "P(*{m}) — 7 of 162 candidates";

// ---- wide: the readout beside its normalized bars ------------------------------
function wide(p) {
    readout(p, { x0: s(68), x1: s(406), g0: s(235), unit: s(27.5), axisY: s(200), yUnit: s(25) });
    p.arrow(s(408), s(124), s(440), s(124));
    p.txt(s(424), s(112), "normalize", { size: F_SMALL, anchor: "middle" });
    normalized(p, s(470), s(56));
    p.txt(s(545), s(218), CAPTION, { anchor: "middle" });
}

// ---- narrow: the readout across the width, the bars below ---------------------
const NARROW_H = 406;

function narrow(p) {
    readout(p, { x0: 22, x1: 300, g0: 161, unit: 22.5, axisY: 148, yUnit: s(25) });
    p.arrow(160, 230, 160, 246);
    p.txt(167, 242, "normalize", { size: F_SMALL });
    normalized(p, 160 - s(150) / 2, 252);
    p.txt(160, 399, CAPTION, { anchor: "middle" });
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: s(38), h: s(250), draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
