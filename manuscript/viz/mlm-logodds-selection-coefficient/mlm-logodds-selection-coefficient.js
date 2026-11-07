// Equilibrium residue frequencies encode fitness differences (#fig:mlm_logodds_selection_coefficient, the supplement's
// population genetics at equilibrium): sequences pile onto the peaks of a fitness landscape, the evolved sequences
// they leave, and the frequencies of the residues at one site among them.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) runs the three stages
// left to right with a caption under each. Narrow (320 units, phones) stacks them down a left column on one vertical
// axis with the captions beside, as the task figure does. The stages are drawn once, at their wide coordinates, and
// shifted into place for narrow. Those coordinates are the hand-drawn figure's 680-unit ones, scaled onto the shared
// 640 canvas (s), with its text on the shared type scale.
//
// Draws no data (the figure names no dataset=): the alignment extends ../lib/schematic.js's running example (K L Y G T)
// by a residue at each end, and its focal column is the site below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_RES, INK, TEXT, LANDLN, BLUE, BLUEFILL, mountSchematic,
} from "../lib/schematic.js";

const s = (v) => (v * 16) / 17;                  // the hand-drawn figure's 680 units onto the 640 canvas

// ---- the example ------------------------------------------------------------
// Sequences on the landscape (six piled on the peak, one in the valley); the evolved sequences, their focal column
// (index 3) highlighted; and the frequencies of the residues there, as bar lengths.
const DOTS = [[114, 72], [126, 67], [138, 70], [122, 80], [134, 79], [149, 85], [196, 165]];
const ALIGNMENT = ["AKLYGTD", "AKLYGTD", "ARLIGTD", "AKLYGSD", "AKLYGTD", "AKLDGTD"];
const SITE = 3;
const FREQS = [["Y", 130], ["I", 42], ["D", 10]];

// ---- wide geometry, shared by both compositions -----------------------------
const FLOW = s(130);                             // the arrows' axis
const CAPY = s(228);                             // shared caption baseline

// ---- stages, at their wide coordinates ---------------------------------------

// A fitness landscape, the sequences on it: x 42-205, y 59-188.
function landscape(p) {
    const pts = [[45, 200], [70, 200], [88, 78], [130, 78], [168, 78], [172, 172], [192, 172], [206, 172], [212, 148],
        [218, 142]].map(([x, y]) => `${s(x).toFixed(1)} ${s(y).toFixed(1)}`);
    p.path(`M${pts[0]} C ${pts.slice(1, 4).join(", ")} C ${pts.slice(4, 7).join(", ")} C ${pts.slice(7).join(", ")}`,
        { stroke: LANDLN, sw: 1.7 });
    for (const [x, y] of DOTS) p.circ(s(x), s(y), s(4), { fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
}

// The evolved sequences, their focal column on a blue band: x 249-384, y 55-185.
function alignment(p) {
    p.rect(s(326), s(58), s(20), s(138), { r: 4, fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
    ALIGNMENT.forEach((row, r) => {
        [...row].forEach((aa, c) => {
            const site = c === SITE;
            p.txt(s(270 + 22 * c), s(72 + 22 * r), aa, { size: F_RES, cls: "mono", anchor: "middle",
                fill: site ? INK : TEXT, weight: site ? "600" : null });
        });
    });
}

// The frequencies of the residues at that site: x 450-589, y 75-156.
function frequencies(p) {
    FREQS.forEach(([aa, w], i) => {
        const y = s(80 + 32 * i);
        p.txt(s(486), y + s(11) + 4, aa, { size: F_RES, fill: INK, weight: "600", anchor: "end", cls: "mono" });
        p.rect(s(496), y, s(w), s(22), { r: 3, fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
    });
}

const STAGES = [
    { draw: landscape, cx: s(130), caption: "Sequences pile onto peaks" },
    { draw: alignment, cx: s(336), caption: "Evolved sequences" },
    { draw: frequencies, cx: s(555), caption: "Residue frequencies" },
];

// ---- wide: left to right, a caption under each stage -------------------------
function wide(p) {
    for (const { draw, cx, caption } of STAGES) {
        draw(p);
        p.txt(cx, CAPY, caption, { anchor: "middle" });
    }
    p.arrow(s(226), FLOW, s(249), FLOW);
    p.arrow(s(441), FLOW, s(468), FLOW);
}

// ---- narrow: stacked down one axis, narrated on the right ---------------------
// Each stage's centre (the alignment's band) shifted onto the axis; captions level with each stage's middle.
const AXIS = 90, NX = 186;
const NARROW = [
    { shift: [AXIS - s(131.5), -53], mid: 70 },
    { shift: [AXIS - s(336), 105], mid: 225 },
    { shift: [AXIS - s(552), 240], mid: 355 },
];
const NARROW_H = 402;

function narrow(p) {
    STAGES.forEach(({ draw, caption }, k) => {
        draw(p.at(...NARROW[k].shift));
        p.txt(NX, NARROW[k].mid + 4, caption);
    });
    p.arrow(AXIS, 141, AXIS, 155);
    p.arrow(AXIS, 296, AXIS, 310);
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: s(50), h: s(190), draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
