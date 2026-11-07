// Four levels of evaluation (#fig:evaluation, the supplement's lattice proteins).
//
// A schematic of how held-out data is drawn at four increasing distances from training. Each dot is a sequence;
// connecting segments are substitutions. Colour is binary — training data (blue) vs held-out data (gold) — and the four
// levels are numbered: (1) train, (2) held-out clade, (3) held-out trajectory, (4) held-out ligand. Within one training
// landscape (a fixed ligand) the model sees a phylogenetic tree (train) with one excised clade (held-out clade) and
// independent walks on the same landscape (held-out trajectory); an entirely new ligand is a new landscape (held-out
// ligand).
//
// Two compositions on the shared schematic canvas and type scale (../lib/schematic.js). Wide (640 units) sets the two
// ligands' cards side by side with the four levels along their foot. Narrow (320 units, phones) stacks the cards, the
// tree above the trajectories in Ligand A, and sets each level beside the thing it names. The tree and the trajectories
// are laid out from their boxes, so each composition sizes them to fit; the text stays the shared type scale.
//
// data = {
//   colors: { train, heldout, ligand },
//   legend: [{ label, key }],                                    // key: a colors key
//   trainingRegion: { primaryLigand: { label, glyph: [[x, y], …] }, treeLabel, trajLabel },
//   newRegion: { ligands: [{ label, glyph }] },
//   levels: [{ n, label, heldout }],                             // in order: train, clade, trajectory, ligand
// }
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; mode is ignored
//
// Pure: no fetching, no ResizeObserver. The host owns data loading and resize.
// Returns { element, layout, resize(width?), destroy() }.

import { W, W_NARROW, F_HEAD, F_SMALL, INK, BOXLN, mountSchematic } from "../lib/schematic.js";

// Schematic tree topology (parent map + per-node depth + tip order + excised clade). Geometry is illustrative.
const MAIN_TREE = {
    root: "R",
    parent: { P: "R", Q: "R", P1: "P", C: "P", T1: "P1", T2: "P1", T3: "C", T4: "C", Q1: "Q", T7: "Q", T5: "Q1", T6: "Q1" },
    depth: { R: 0, P: 1, Q: 1, P1: 2, C: 2, Q1: 2, T1: 3, T2: 3, T3: 3, T4: 3, T5: 3, T6: 3, T7: 3 },
    tips: ["T1", "T2", "T3", "T4", "T5", "T6", "T7"],
    clade: ["C", "T3", "T4"],
};

const DOT_LINE = 0.5;                            // the thin ink outline of every dot and ligand cell

function luminance(hex) {
    const m = hex.replace("#", "");
    const lin = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const r = lin(parseInt(m.slice(0, 2), 16) / 255);
    const g = lin(parseInt(m.slice(2, 4), 16) / 255);
    const b = lin(parseInt(m.slice(4, 6), 16) / 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
const labelColor = (fill) => (typeof fill === "string" && fill[0] === "#" && luminance(fill) > 0.45 ? INK : "#fff");

// ---- parts, each laid out from where it is told to go ----------------------------

// A dot-chain: substitutions between sequences.
function chain(p, pts, color, r) {
    p.path(pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" "), { stroke: color, sw: 1.3 });
    for (const [x, y] of pts) p.circ(x, y, r, { fill: color, stroke: INK, sw: DOT_LINE });
}

// A rectangular cladogram in `box`: horizontal branches are dot-chains, a dot every `dotGap` or so; vertical
// connectors are thin lines. Branches are training blue, the excised clade held-out gold, or all `color`.
function tree(p, C, box, { dotGap = 8, r = 2.2, color = null } = {}) {
    const spec = MAIN_TREE;
    const children = {};
    for (const [c, pa] of Object.entries(spec.parent)) (children[pa] ||= []).push(c);
    const maxD = Math.max(...Object.values(spec.depth));
    const y = {};
    spec.tips.forEach((t, i) => { y[t] = box.y + ((i + 0.5) / spec.tips.length) * box.h; });
    const internals = Object.keys(spec.depth).filter((id) => children[id]).sort((a, b) => spec.depth[b] - spec.depth[a]);
    for (const id of internals) y[id] = children[id].reduce((s, c) => s + y[c], 0) / children[id].length;
    const clade = new Set(spec.clade);
    const px = (id) => box.x + (spec.depth[id] / maxD) * box.w;
    const col = (id) => color ?? (clade.has(id) ? C.heldout : C.train);

    for (const [child, parent] of Object.entries(spec.parent)) {
        const cc = col(child);
        p.line(px(parent), y[parent], px(parent), y[child], { stroke: cc, sw: 1.1 });
        const d = px(child) - px(parent), nd = Math.max(2, Math.round(d / dotGap));
        chain(p, Array.from({ length: nd + 1 }, (_, i) => [px(parent) + d * (i / nd), y[child]]), cc, r);
    }
    p.circ(px(spec.root), y[spec.root], r, { fill: col(spec.root), stroke: INK, sw: DOT_LINE });
}

// Independent trajectories: one straight 9-dot chain per row, from x0 across w.
function trajectories(p, x0, w, rows, r) {
    for (const [y, color] of rows) chain(p, Array.from({ length: 9 }, (_, i) => [x0 + (w * i) / 8, y]), color, r);
}

// A ligand's glyph: its cells, `cell` units square.
function glyph(p, C, cells, x, y, cell = 5) {
    for (const [cx, cy] of cells) p.rect(x + cx * cell, y + cy * cell, cell, cell, { r: 0, fill: C.ligand, stroke: INK, sw: DOT_LINE });
}
const glyphW = (cells, cell = 5) => (Math.max(...cells.map((c) => c[0])) + 1) * cell;

// A ligand's card heading: its glyph and name.
function heading(p, C, ligand, x, y) {
    glyph(p, C, ligand.glyph, x, y - 9);
    p.txt(x + glyphW(ligand.glyph) + 7, y, ligand.label, { size: F_HEAD, fill: INK, weight: "600" });
}

// A numbered level: its disc, coloured training or held-out, and its name.
function badge(p, C, level, cx, cy) {
    const fill = level.heldout ? C.heldout : C.train;
    p.circ(cx, cy, 8, { fill, stroke: INK, sw: DOT_LINE });
    p.txt(cx, cy + 3.6, String(level.n), { size: F_SMALL, fill: labelColor(fill), weight: "600", anchor: "middle" });
    p.txt(cx + 13, cy + 4, level.label, { size: F_HEAD, fill: INK, weight: "600" });
}

// The legend: a dot and a label per entry, at fixed positions (the labels' widths measured in Plex Sans).
function legend(p, C, entries, at) {
    entries.forEach(({ label, key }, k) => {
        const [x, y] = at[k];
        p.circ(x, y, 4.5, { fill: C[key], stroke: INK, sw: DOT_LINE });
        p.txt(x + 10, y + 3.5, label);
    });
}

const card = (p, x0, y0, x1, y1) => p.rect(x0, y0, x1 - x0, y1 - y0, { r: 6, stroke: BOXLN, sw: 1.0 });

// ---- wide: the two ligands side by side, the levels along their foot -------------
function wide(p, data) {
    const C = data.colors, tr = data.trainingRegion, lig = data.newRegion.ligands[0], lv = data.levels;
    const train6 = Array.from({ length: 6 }, (_, i) => [86 + 16 * i, C.train]);

    legend(p, C, data.legend, [[456, 16], [551, 16]]);

    card(p, 14, 30, 446, 252);
    heading(p, C, tr.primaryLigand, 24, 49);
    p.txt(24, 70, tr.treeLabel);
    tree(p, C, { x: 30, y: 80, w: 196, h: 120 });
    p.txt(256, 70, tr.trajLabel);
    trajectories(p, 258, 168, [...train6, [184, C.heldout], [200, C.heldout]], 2.2);
    badge(p, C, lv[0], 32, 230);
    badge(p, C, lv[1], 132, 230);
    badge(p, C, lv[2], 266, 230);

    card(p, 460, 30, 626, 252);
    heading(p, C, lig, 470, 49);
    p.txt(470, 70, tr.treeLabel, { size: F_SMALL });
    tree(p, C, { x: 474, y: 80, w: 138, h: 68 }, { dotGap: 9, r: 1.8, color: C.heldout });
    p.txt(470, 168, tr.trajLabel, { size: F_SMALL });
    trajectories(p, 476, 136, [182, 196, 210].map((y) => [y, C.heldout]), 1.9);
    badge(p, C, lv[3], 478, 230);
}

// ---- narrow: the cards stacked, each level beside what it names -----------------
const NARROW_H = 540;

function narrow(p, data) {
    const C = data.colors, tr = data.trainingRegion, lig = data.newRegion.ligands[0], lv = data.levels;
    const train6 = Array.from({ length: 6 }, (_, i) => [246 + 14 * i, C.train]);

    legend(p, C, data.legend, [[8, 12], [104, 12]]);

    card(p, 4, 26, 316, 382);
    heading(p, C, tr.primaryLigand, 14, 45);
    p.txt(14, 66, tr.treeLabel);
    tree(p, C, { x: 20, y: 76, w: 272, h: 110 });
    badge(p, C, lv[0], 22, 206);
    badge(p, C, lv[1], 160, 206);
    p.txt(14, 232, tr.trajLabel);
    trajectories(p, 22, 272, [...train6, [334, C.heldout], [348, C.heldout]], 2.2);
    badge(p, C, lv[2], 22, 368);

    card(p, 4, 394, 316, 534);
    heading(p, C, lig, 14, 413);
    p.txt(14, 434, tr.treeLabel, { size: F_SMALL });
    tree(p, C, { x: 20, y: 444, w: 126, h: 56 }, { dotGap: 9, r: 1.8, color: C.heldout });
    p.txt(164, 434, tr.trajLabel, { size: F_SMALL });
    trajectories(p, 168, 132, [452, 468, 484].map((y) => [y, C.heldout]), 1.9);
    badge(p, C, lv[3], 22, 520);
}

export function render(container, data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: 6, h: 252, draw: (p) => wide(p, data) },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: (p) => narrow(p, data) },
    });
}
