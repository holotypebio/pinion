// Four levels of evaluation.
//
// A schematic of how held-out data is drawn at four increasing distances from
// training. Each dot is a sequence; connecting segments are substitutions.
// Colour is binary — training data (blue) vs held-out data (gold) — and the four
// levels are numbered: (1) train, (2) held-out clade, (3) held-out trajectory,
// (4) held-out ligand. Within one training landscape (a fixed ligand) the model
// sees a phylogenetic tree (train) with one excised clade (held-out clade) and
// independent walks on the same landscape (held-out trajectory); an entirely new
// ligand is a new landscape (held-out ligand).
//
// Pure SVG, no dependencies. Colour belongs to data; chrome is achromatic ink.

const SVGNS = "http://www.w3.org/2000/svg";

const INK = "var(--ink, #181b1e)";
const PAPER = "var(--paper, #f9fafb)";
const INK_FILL = "var(--ink-fill, #3e4144)";
const INK_MUTED = "var(--ink-muted, #686b6e)";
const LINE = "var(--line, #d3d4d6)";
const MONO = "var(--mono, 'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace)";
// Labels take the host theme's figure font when it sets one, else mono.
const FIGURE = `var(--figure-font, ${MONO})`;

const VIEW_W = 1200;
const VIEW_H = 660;

// Schematic tree topologies (parent map + per-node depth + tip order + excised
// clade). Geometry is illustrative; the footnote says as much.
const MAIN_TREE = {
    root: "R",
    parent: { P: "R", Q: "R", P1: "P", C: "P", T1: "P1", T2: "P1", T3: "C", T4: "C", Q1: "Q", T7: "Q", T5: "Q1", T6: "Q1" },
    depth: { R: 0, P: 1, Q: 1, P1: 2, C: 2, Q1: 2, T1: 3, T2: 3, T3: 3, T4: 3, T5: 3, T6: 3, T7: 3 },
    tips: ["T1", "T2", "T3", "T4", "T5", "T6", "T7"],
    clade: ["C", "T3", "T4"],
};

function svg(tag, attrs = {}, style = null) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (style) Object.assign(e.style, style);
    return e;
}

function luminance(hex) {
    const m = hex.replace("#", "");
    const lin = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const r = lin(parseInt(m.slice(0, 2), 16) / 255);
    const g = lin(parseInt(m.slice(2, 4), 16) / 255);
    const b = lin(parseInt(m.slice(4, 6), 16) / 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function labelColor(fill) {
    if (typeof fill !== "string" || fill[0] !== "#") return PAPER;
    return luminance(fill) > 0.45 ? "#181b1e" : PAPER;
}

export function render(container, data, opts = {}) {
    const C = data.colors;

    const root = document.createElement("div");
    Object.assign(root.style, { fontFamily: FIGURE, color: INK, maxWidth: "1080px", margin: "0 auto" });
    container.appendChild(root);

    const scene = svg("svg", { viewBox: `0 28 ${VIEW_W} 460`, preserveAspectRatio: "xMidYMid meet" });
    Object.assign(scene.style, { display: "block", width: "100%", height: "auto" });
    root.appendChild(scene);

    // --- primitives ----------------------------------------------------------
    const text = (x, y, s, { size = 14, weight = 400, fill = INK_FILL, anchor = "start", mid = false } = {}) => {
        const t = svg("text", { x, y, "text-anchor": anchor, "font-size": size }, { fill, fontFamily: FIGURE, fontWeight: weight });
        if (mid) t.setAttribute("dominant-baseline", "central");
        t.textContent = s;
        return t;
    };
    const mtext = (x, y, s, opts = {}, lineH = 18) => {
        const g = svg("g");
        String(s).split("\n").forEach((ln, i) => g.appendChild(text(x, y + i * lineH, ln, opts)));
        return g;
    };
    const dot = (x, y, color, r) => svg("circle", { cx: x, cy: y, r }, { fill: color, stroke: INK, strokeWidth: 0.6 });
    const chain = (pts, color, r) => {
        const g = svg("g");
        g.appendChild(svg("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join(" ") },
            { fill: "none", stroke: color, strokeWidth: 2.4, strokeLinejoin: "round", strokeLinecap: "round" }));
        for (const [x, y] of pts) g.appendChild(dot(x, y, color, r));
        return g;
    };

    // wavy independent trajectory: a horizontal dot-chain with gentle wiggle
    function trajRow(x0, y0, w, n, amp, phase, color, r = 4) {
        const pts = [];
        for (let i = 0; i < n; i++) pts.push([x0 + (w * i) / (n - 1), y0 + amp * Math.sin(i * 0.8 + phase)]);
        return chain(pts, color, r);
    }
    // one straight dot-chain per colour in `colors` (row per entry)
    function trajStack(x0, y0, w, gap, n, colors, r = 4) {
        const g = svg("g");
        colors.forEach((color, i) => g.appendChild(trajRow(x0, y0 + i * gap, w, n, 0, 0, color, r)));
        return g;
    }

    // rectangular cladogram; horizontal branches are dot-chains (substitutions),
    // vertical connectors are thin lines; branch colour = train blue or clade gold
    function drawTree(spec, box, { dotGap = 15, r = 4, color = null } = {}) {
        const g = svg("g");
        const children = {};
        for (const [c, p] of Object.entries(spec.parent)) (children[p] ||= []).push(c);
        const maxD = Math.max(...Object.values(spec.depth));
        const nTips = spec.tips.length;
        const y = {};
        spec.tips.forEach((t, i) => { y[t] = box.y + ((i + 0.5) / nTips) * box.h; });
        const internals = Object.keys(spec.depth).filter((id) => children[id]).sort((a, b) => spec.depth[b] - spec.depth[a]);
        for (const id of internals) y[id] = children[id].reduce((s, c) => s + y[c], 0) / children[id].length;
        const cladeSet = new Set(spec.clade || []);
        const px = (id) => box.x + (spec.depth[id] / maxD) * box.w;
        const col = (id) => color ?? (cladeSet.has(id) ? C.heldout : C.train);

        for (const [child, parent] of Object.entries(spec.parent)) {
            const cc = col(child);
            g.appendChild(svg("line", { x1: px(parent), y1: y[parent], x2: px(parent), y2: y[child] },
                { stroke: cc, strokeWidth: 2, strokeLinecap: "round" }));
            const d = px(child) - px(parent), nd = Math.max(2, Math.round(d / dotGap));
            const pts = [];
            for (let i = 0; i <= nd; i++) pts.push([px(parent) + d * (i / nd), y[child]]);
            g.appendChild(chain(pts, cc, r));
        }
        g.appendChild(dot(px(spec.root), y[spec.root], col(spec.root), r));
        return g;
    }

    function glyph(cells, x, y, cell = 9) {
        const g = svg("g");
        for (const [cx, cy] of cells)
            g.appendChild(svg("rect", { x: x + cx * cell, y: y + cy * cell, width: cell, height: cell },
                { fill: C.ligand, stroke: INK, strokeWidth: 0.6 }));
        return g;
    }
    const glyphW = (cells, cell = 9) => (Math.max(...cells.map((c) => c[0])) + 1) * cell;

    function badge(cx, cy, n, heldout) {
        const g = svg("g");
        const fill = heldout ? C.heldout : C.train;
        g.appendChild(svg("circle", { cx, cy, r: 13 }, { fill, stroke: INK, strokeWidth: 0.6 }));
        g.appendChild(text(cx, cy + 1, String(n), { size: 15, weight: 700, fill: labelColor(fill), anchor: "middle", mid: true }));
        return g;
    }
    // a numbered level: badge + coloured label + muted description
    function level(cx, cy, lv) {
        const g = svg("g");
        g.appendChild(badge(cx, cy, lv.n, lv.heldout));
        g.appendChild(text(cx + 22, cy, lv.label, { size: 16, weight: 700, fill: INK_FILL, mid: true }));
        return g;
    }

    // --- compose -------------------------------------------------------------
    function build() {
        scene.replaceChildren();
        const tr = data.trainingRegion, nr = data.newRegion, lv = data.levels;

        // legend (right-aligned to the right card's edge)
        {
            const size = 15, r = 8, gap = 14, itemGap = 44;
            const wOf = (s) => 2 * r + gap + s.length * size * 0.6;
            const total = wOf(data.legend[0].label) + itemGap + wOf(data.legend[1].label);
            let lx = 1168 - total;
            for (const item of data.legend) {
                const color = item.key === "train" ? C.train : C.heldout;
                scene.appendChild(dot(lx + r, 40, color, r));
                scene.appendChild(text(lx + 2 * r + gap, 45, item.label, { size, fill: INK_FILL }));
                lx += wOf(item.label) + itemGap;
            }
        }

        // region cards (tight corners); data-chrome lets a theme restyle non-data chrome
        scene.appendChild(svg("rect", { x: 32, y: 70, width: 806, height: 410, rx: 5, "data-chrome": "panel" }, { fill: PAPER, stroke: LINE, strokeWidth: 1.5 }));
        scene.appendChild(svg("rect", { x: 864, y: 70, width: 304, height: 410, rx: 5, "data-chrome": "panel" }, { fill: PAPER, stroke: LINE, strokeWidth: 1.5 }));

        // ---- LEFT: Ligand A (a seen ligand) ----
        const lg = tr.primaryLigand;
        scene.appendChild(glyph(lg.glyph, 52, 92));
        scene.appendChild(text(52 + glyphW(lg.glyph) + 12, 108, lg.label, { size: 16, weight: 700, fill: INK_FILL }));

        scene.appendChild(text(52, 150, tr.treeLabel, { size: 14, fill: INK_MUTED }));
        scene.appendChild(text(500, 150, tr.trajLabel, { size: 14, fill: INK_MUTED }));

        scene.appendChild(drawTree(MAIN_TREE, { x: 66, y: 170, w: 386, h: 224 }));
        // most independent trajectories on a landscape are training data (blue);
        // a held-out subset (gold) is the held-out-trajectory evaluation
        scene.appendChild(trajStack(500, 184, 300, 30, 9, [C.train, C.train, C.train, C.train, C.train, C.train]));
        scene.appendChild(trajStack(500, 372, 300, 30, 9, [C.heldout, C.heldout]));

        // ---- RIGHT: Ligand B (a held-out ligand — entirely gold) ----
        const bLig = nr.ligands[0];
        scene.appendChild(glyph(bLig.glyph, 884, 92, 8));
        scene.appendChild(text(884 + glyphW(bLig.glyph, 8) + 12, 108, bLig.label, { size: 16, weight: 700, fill: INK_FILL }));
        scene.appendChild(text(884, 150, tr.treeLabel, { size: 13, fill: INK_MUTED }));
        scene.appendChild(drawTree(MAIN_TREE, { x: 892, y: 168, w: 250, h: 132 }, { dotGap: 16, r: 3, color: C.heldout }));
        scene.appendChild(text(884, 328, tr.trajLabel, { size: 13, fill: INK_MUTED }));
        scene.appendChild(trajStack(896, 348, 250, 28, 9, [C.heldout, C.heldout, C.heldout], 3.5));

        // the four evaluation levels, inline along the bottom (1-3 evenly spaced
        // across Ligand A, 4 aligned to Ligand B's content)
        scene.appendChild(level(65, 448, lv[0]));
        scene.appendChild(level(296, 448, lv[1]));
        scene.appendChild(level(606, 448, lv[2]));
        scene.appendChild(level(897, 448, lv[3]));
    }

    build();
    return { element: root, resize() {}, destroy() { root.remove(); } };
}
