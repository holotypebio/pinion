// The next-substitution task (#fig:next_substitution_task, the main text's Model section): an observed parent -> child
// transition on a tree, the parent's protein and coding sequence, the nine single-nucleotide neighbors of one codon,
// and the whole candidate set the model places P(m) over and is scored on.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) runs the four stages
// left to right with a caption under each. Narrow (320 units, phones) stacks them down a left column on one vertical
// axis, the zoom wedge fanning down from the codon to its neighbors, and narrates each stage in a right-hand column.
// The stages are drawn once, at their wide coordinates, and shifted into place for narrow.
//
// Color: blue is the parent (x, its residue Y and codon TAT, and the parent's bases in each neighbor); gray the
// candidates that didn't happen; red the realized substitution m*.
//
// Draws no data (the figure names no dataset=): the running example is ../lib/schematic.js's RES and FOC, and the
// figure's own part of it is below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_CALL, F_BODY, F_SMALL, F_RES, INK, TEXT, MUTED, FAINT, TREELN, BLUE, BLUEFILL, BLUEMID, BLUEPALE,
    RED, REDFILL, CREAM, CREAMLN, OFFW, BOXLN, GREYLN, RES, FOC, mountSchematic,
} from "../lib/schematic.js";

// ---- the example ------------------------------------------------------------
// Y's codon; its nine single-nucleotide neighbors, by changed position, as [codon, changed base, amino acid, kind]
// with kind ns | syn | stop | star (the realized m*); and illustrative P(m) bar heights, the tallest m*.
const CODON = "TAT";
const NEIGHBORS = [
    [["AAT", 0, "N", "ns"], ["CAT", 0, "H", "ns"], ["GAT", 0, "D", "ns"]],
    [["TCT", 1, "S", "ns"], ["TGT", 1, "C", "ns"], ["TTT", 1, "F", "star"]],
    [["TAA", 2, "*", "stop"], ["TAC", 2, "Y", "syn"], ["TAG", 2, "*", "stop"]],
];
const PM = [3, 8, 2, 4, 12, 2, 3, 6, 2, 10, 3, 2, 5, 3, 26, 4, 2, 8, 3, 2, 13, 3, 5, 2];

// ---- wide geometry, shared by both compositions -----------------------------
const YA = 100;                                  // the flow axis
const CAPY = 168;                                // shared caption baseline
const ML = 14;

// the parent's protein and coding sequence
const RW = 20, RG = 3, RX0 = 140;
const RY0 = 78, RH = 24;
const DY0 = 110, DH = 19;

// the neighbor grid
const GW = 46, GH = 26, GG = 4;
const GX0 = 300;
const GY0 = YA - (3 * GH + 2 * GG) / 2;
const GX1 = GX0 + 3 * GW + 2 * GG;
const GY1 = GY0 + 3 * GH + 2 * GG;

// the candidate set
const AX = GX1 + 30;
const BASE = YA + 23;                            // even space above ("nine per codon") and below (caption)
const STEP = 5.6;

// ---- stages, at their wide coordinates ---------------------------------------

// An observed branch on the tree: x 18-107, y 59-141.
function tree(p) {
    const { line, circ, txt } = p;
    const TX = -12;                              // the tree, nudged to the margin
    const ty = Array.from({ length: 7 }, (_, i) => 61 + 13 * i);
    const a = [86 + TX, (ty[0] + ty[1]) / 2];
    const b = [72 + TX, (a[1] + ty[2]) / 2];
    const c = [86 + TX, (ty[3] + ty[4]) / 2];    // focal child
    const d = [56 + TX, (c[1] + ty[5]) / 2];     // focal parent x
    const e = [42 + TX, (b[1] + d[1]) / 2];
    const rt = [30 + TX, (e[1] + ty[6]) / 2];
    const TE = [114, 104, 118, 110, 116, 101, 117].map((t) => t + TX);   // ragged tips

    const vl = (x, y1, y2) => line(x, y1, x, y2, { stroke: TREELN, sw: 1.0, cap: "butt" });
    const hl = (y, x1, x2, stroke = TREELN, sw = 1.0) => line(x1, y, x2, y, { stroke, sw, cap: "butt" });

    vl(rt[0], e[1], ty[6]); hl(e[1], rt[0], e[0]); hl(ty[6], rt[0], TE[6]);
    vl(e[0], b[1], d[1]); hl(b[1], e[0], b[0]); hl(d[1], e[0], d[0]);
    vl(b[0], a[1], ty[2]); hl(a[1], b[0], a[0]); hl(ty[2], b[0], TE[2]);
    vl(a[0], ty[0], ty[1]); hl(ty[0], a[0], TE[0]); hl(ty[1], a[0], TE[1]);
    vl(d[0], c[1], ty[5]); hl(ty[5], d[0], TE[5]);
    vl(c[0], ty[3], ty[4]); hl(ty[3], c[0], TE[3]); hl(ty[4], c[0], TE[4]);
    TE.forEach((te, k) => circ(te, ty[k], 1.8, { fill: TREELN, stroke: TREELN, sw: 0 }));

    hl(c[1], d[0], c[0], RED, 2.0);
    txt((d[0] + c[0]) / 2, c[1] - 6, "*{m}*", { size: F_SMALL, fill: RED, anchor: "middle" });
    circ(d[0], c[1], 3.0, { fill: BLUE, stroke: BLUE });
    circ(c[0], c[1], 3.0, { fill: "#fff", stroke: RED, sw: 1.4 });
    txt(d[0] - 6, c[1] + 4, "*{x}", { fill: BLUE, anchor: "end" });
}

// The focal codon's box, in wide coordinates.
const CB = { x0: RX0 + FOC * (RW + RG), x1: RX0 + FOC * (RW + RG) + RW, y0: DY0, y1: DY0 + DH };

// The parent's protein over its coding sequence, the focal codon spelled out: x 127-265, y 78-129.
function sequence(p) {
    const { rect, txt, line } = p;
    RES.forEach((aa, i) => {
        const x = RX0 + i * (RW + RG), f = i === FOC;
        rect(x, RY0, RW, RH, { r: 3, fill: f ? BLUEFILL : OFFW, stroke: f ? BLUE : BOXLN, sw: f ? 1.2 : 0.8 });
        txt(x + RW / 2, RY0 + 16, aa, { size: F_RES, fill: f ? BLUE : INK, anchor: "middle", weight: "600", cls: "mono" });
        if (f) {
            rect(x, DY0, RW, DH, { r: 3, fill: BLUEPALE, stroke: BLUE, sw: 1.1 });
            [...CODON].forEach((ch, j) =>
                txt(x + 4 + j * 6, DY0 + 13, ch, { size: F_SMALL, fill: BLUE, weight: "600", anchor: "middle", cls: "mono" }));
        } else {
            for (let j = 0; j < 3; j++) rect(x + j * 7.1, DY0, 5.8, DH, { r: 1.6, fill: CREAM, stroke: CREAMLN, sw: 0.7 });
        }
    });
    for (const [yy, hh] of [[RY0, RH], [DY0, DH]]) {
        txt(RX0 - 8, yy + hh / 2 + 4, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
        txt(RX0 + RES.length * (RW + RG) + 5, yy + hh / 2 + 4, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
    }
    line(CB.x0 + RW / 2, RY0 + RH, CB.x0 + RW / 2, DY0, { stroke: BLUEMID, sw: 0.8, dash: "1.5 2" });
}

// The zoom from the focal codon to its neighbors: a pale quad between two edges [x1, y1, x2, y2], drawn beneath both.
function wedge(p, [ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2]) {
    p.path(`M${ax1},${ay1} L${bx1},${by1} L${bx2},${by2} L${ax2},${ay2} Z`, { fill: BLUEPALE, stroke: "none", op: 0.8 });
    p.line(ax1, ay1, bx1, by1, { stroke: BLUEMID, sw: 0.7, op: 0.65 });
    p.line(ax2, ay2, bx2, by2, { stroke: BLUEMID, sw: 0.7, op: 0.65 });
}

// Swatch styles, shared by the grid cells and the legend.
const CELL = {
    star: { fill: REDFILL, stroke: RED, sw: 1.3 },
    syn: { fill: CREAM, stroke: CREAMLN, sw: 0.9 },
    stop: { fill: "#fff", stroke: BOXLN, sw: 0.8, dash: "2 2" },
    ns: { fill: "#fff", stroke: BOXLN, sw: 0.9 },
};

// The codon's nine single-nucleotide neighbors, by changed position: x 276-446, y 57-143. Blue keeps the parent's
// bases, as in TAT beside it; the changed base and its amino acid are gray for a candidate that didn't happen (the text
// gray, dark enough to read as content) and red for the one that did (m*). Stops stay faint.
function neighborGrid(p) {
    const { rect, txt } = p;
    NEIGHBORS.forEach((row, r) => {
        const y = GY0 + r * (GH + GG);
        txt(GX0 - 6, y + 17, `nt ${r + 1}`, { size: F_SMALL, fill: FAINT, anchor: "end" });
        row.forEach(([codon, pos, aa, kind], c) => {
            const x = GX0 + c * (GW + GG);
            rect(x, y, GW, GH, { r: 3, ...CELL[kind] });
            const [hot, acol] = kind === "star" ? [RED, RED] : kind === "stop" ? [MUTED, FAINT] : [TEXT, TEXT];
            [...codon].forEach((ch, j) => txt(x + 6 + j * 6, y + 17, ch,
                { size: F_SMALL, cls: "mono", fill: j === pos ? hot : BLUE, weight: j === pos ? "600" : null }));
            txt(x + 26, y + 17, "→", { size: F_SMALL, fill: FAINT });
            txt(x + 35, y + 17, aa, { size: kind === "stop" ? F_BODY : F_RES, fill: acol, cls: "mono",
                weight: kind === "ns" || kind === "star" ? "600" : null });
        });
    });
}

// The model's P(m) as bars over the candidates, gray as the candidate pool and red for m*: most are low (most mutations
// are deleterious), a few moderate, and the realized m* the tallest. x 476-622, y 97-149.
function candidateBars(p) {
    const { line, rect, txt } = p;
    const star = PM.indexOf(Math.max(...PM));
    line(AX - 2, BASE + 0.5, AX + PM.length * STEP - 1, BASE + 0.5, { stroke: BOXLN, sw: 0.8 });
    PM.forEach((h, i) => {
        const hot = i === star;
        rect(AX + i * STEP, BASE - h, 3.0, h, { r: 1.0, fill: hot ? RED : GREYLN, stroke: hot ? RED : GREYLN, sw: 0.5 });
    });
    txt(AX + PM.length * STEP + 2, BASE - 3, "…", { fill: FAINT });
    const sx = AX + star * STEP + 1.5;
    line(sx, BASE + 4, sx, BASE + 10, { stroke: RED, sw: 0.9 });
    txt(sx, BASE + 23, "*{m}*", { fill: RED, anchor: "middle" });
}

// The legend, one [x, y] baseline per item.
const LEGEND = [["ns", "nonsynonymous"], ["syn", "synonymous, γ = 0"], ["stop", "stop"], ["star", "realized *{m}*"]];
function legend(p, at) {
    LEGEND.forEach(([kind, label], k) => {
        const [x, y] = at[k];
        p.rect(x, y - 8, 9, 9, { r: 2, ...CELL[kind], sw: kind === "star" ? 1.2 : CELL[kind].sw });
        p.txt(x + 13, y, label, { size: F_SMALL, fill: MUTED });
    });
}

// ---- wide: left to right, a caption under each stage -------------------------
function wide(p) {
    const { txt, arrow } = p;

    tree(p);
    txt(ML, CAPY, "an observed");
    txt(ML, CAPY + 14, "parent → child");
    arrow(110, YA, 124, YA);

    wedge(p, [CB.x1, CB.y0, CB.x1, CB.y1], [GX0, GY0, GX0, GY1]);
    sequence(p);
    txt(CB.x0 + RW / 2, DY0 + 32, "codon *{i}", { size: F_SMALL, fill: BLUE, anchor: "middle" });
    txt(132, CAPY, "parent coding sequence *{x}");      // x DNA, a protein, as in the text
    txt(132, CAPY + 14, "and its protein *{a}");

    neighborGrid(p);
    txt(GX0 - 28, GY0 - 9, "all nine neighbors of that codon");
    txt(GX0 - 28, CAPY, "each one a candidate");
    arrow(GX1 + 8, YA, GX1 + 22, YA);

    txt(AX, GY0 + 9, "9*{n} candidates", { size: F_CALL, fill: INK, weight: "600" });
    txt(AX, GY0 + 24, "nine per codon", { size: F_SMALL });
    candidateBars(p);
    txt(AX, CAPY, "the model's P(*{m}) over all");
    txt(AX, CAPY + 14, "candidates, scored on !{*{m}*}");

    legend(p, [[272.0, 202], [370.6, 202], [479.2, 202], [523.9, 202]]);   // as measured in Plex Sans
}

// ---- narrow: stacked down one axis, narrated on the right ---------------------
// The stages keep their wide geometry, shifted onto the axis (the grid's center); the right column starts at NX.
const AXIS = 102, NX = 186;
const SHIFT = {
    tree: [AXIS - 62, -53],                       // centered on the axis
    seq: [AXIS - 196, 36],                        // the focal codon on the axis
    grid: [5 - 276, 144],                         // the grid and its nt labels from the left edge
    bars: [29 - AX, 221],                         // flush with the grid
};
const NARROW_H = 418;

function narrow(p) {
    const { txt, arrow } = p;
    const at = (k) => p.at(...SHIFT[k]);
    const [sx, sy] = SHIFT.seq, [gx, gy] = SHIFT.grid;

    tree(at("tree"));
    txt(NX, 44, "an observed");
    txt(NX, 58, "parent → child");
    arrow(AXIS, 94, AXIS, 108);

    wedge(p, [CB.x0 + sx, CB.y1 + sy, CB.x1 + sx, CB.y1 + sy], [GX0 + gx, GY0 + gy, GX1 + gx, GY0 + gy]);
    sequence(at("seq"));
    txt(AXIS, CB.y1 + sy + 15, "codon *{i}", { size: F_SMALL, fill: BLUE, anchor: "middle" });
    txt(NX, 136, "parent coding sequence *{x}");
    txt(NX, 150, "and its protein *{a}");

    neighborGrid(at("grid"));
    txt(NX, 234, "all nine neighbors");
    txt(NX, 248, "of that codon,");
    txt(NX, 262, "each one a candidate");
    arrow(AXIS, 293, AXIS, 307);

    candidateBars(at("bars"));
    txt(NX, 323, "9*{n} candidates", { size: F_CALL, fill: INK, weight: "600" });
    txt(NX, 338, "nine per codon", { size: F_SMALL });
    txt(NX, 358, "the model's P(*{m}) over all");
    txt(NX, 372, "candidates, scored on !{*{m}*}");

    legend(p, [[29, 396], [NX, 396], [29, 411], [NX, 411]]);
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: 30, h: 185, draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
