// A masked model's site-conditional frequencies (#fig:plm_site_conditional_frequencies, the supplement's masked
// language modeling section): the parent with one site masked, a language model, and its probabilities for the residue
// at that site given the background, the reference among them.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) runs the three stages
// left to right with a caption under the parent and under the probabilities. Narrow (320 units, phones) stacks them
// down a left column on one vertical axis with the captions beside, as the task figure does. The stages are drawn
// once, at their wide coordinates, and shifted into place for narrow.
//
// Draws no data (the figure names no dataset=): the parent is ../lib/schematic.js's running example, masked at its
// focal site as in the model figure's sequence corpus, and the probabilities are below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_HEAD, F_SMALL, F_RES, INK, MUTED, BLUE, BLUEFILL, BOXLN, residueTiles, mountSchematic,
} from "../lib/schematic.js";

// ---- the example ------------------------------------------------------------
// The model's probabilities at the masked site, as bar lengths: the reference Y first.
const BARS = [["Y", 124], ["I", 66], ["D", 24]];

// ---- wide geometry, shared by both compositions -----------------------------
const FLOW = 90;                                 // the axis the stages are centred on
const TX0 = 83;                                  // the first tile; the masked tile is centred at TX0 + 56
const BOX = { x0: 250, x1: 390, y0: FLOW - 23.5, y1: FLOW + 23.5 };
const LX = 434, BX = 445, PITCH = 26, BH = 18;   // the probabilities: letters, bars, row pitch, bar height

// ---- stages, at their wide coordinates ---------------------------------------

// The parent, one site masked: x 70-209, y 80-100.
const parent = (p) => residueTiles(p, TX0, FLOW, { masked: true });

// The language model: x 250-390, y 66-114.
function model(p) {
    p.rect(BOX.x0, BOX.y0, BOX.x1 - BOX.x0, BOX.y1 - BOX.y0, { r: 6, stroke: BOXLN, sw: 1.0 });
    const cx = (BOX.x0 + BOX.x1) / 2;
    p.txt(cx, FLOW - 1, "language model", { size: F_HEAD, anchor: "middle", weight: "600" });
    p.txt(cx, FLOW + 14, "e.g. ESM", { size: F_SMALL, fill: MUTED, anchor: "middle" });
}

// The probabilities of each residue at the masked site, the reference's labelled: x 428-569, y 55-125.
function probabilities(p) {
    BARS.forEach(([aa, w], i) => {
        const yc = FLOW + (i - 1) * PITCH;
        p.txt(LX, yc + 4, aa, { size: F_RES, fill: INK, weight: "600", anchor: "middle", cls: "mono" });
        p.rect(BX, yc - BH / 2, w, BH, { r: 3, fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
        if (i === 0) p.txt(BX + w - 6, yc + 4, "reference", { size: F_SMALL, fill: BLUE, anchor: "end" });
    });
}

const CAPTIONS = ["parent, one site masked", "p(residue | background)"];

// ---- wide: left to right ------------------------------------------------------
function wide(p) {
    const { txt, arrow } = p;
    parent(p);
    txt(TX0 + 56, FLOW + 27, CAPTIONS[0], { anchor: "middle" });
    arrow(214, FLOW, 244, FLOW);
    model(p);
    arrow(394, FLOW, 420, FLOW);
    probabilities(p);
    txt(BX + BARS[0][1] / 2 - 6, FLOW + PITCH + BH / 2 + 16, CAPTIONS[1], { anchor: "middle" });
}

// ---- narrow: stacked down one axis, the captions beside -----------------------
const AXIS = 90, NX = 186;
const NARROW_H = 210;

function narrow(p) {
    const { txt, arrow } = p;
    parent(p.at(AXIS - (TX0 + 56), 30 - FLOW));
    txt(NX, 34, CAPTIONS[0]);
    arrow(AXIS, 46, AXIS, 60);
    model(p.at(AXIS - (BOX.x0 + BOX.x1) / 2, 64 - BOX.y0));
    arrow(AXIS, 115, AXIS, 129);
    probabilities(p.at(AXIS - (LX + BX + BARS[0][1]) / 2, 168 - FLOW));
    txt(NX, 172, CAPTIONS[1]);
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: 48, h: 100, draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
