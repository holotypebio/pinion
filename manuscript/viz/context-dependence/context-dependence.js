// Context-dependence figure: how the rbcL mutational landscape depends on sequence background, distilled from
// the committed context seams by rubisco/scripts/build_context_figure.py. Six panels in two rows (reading order
// down each column of row 1, then left -> right; notes/2026-10-14-rubisco-context-dependence-spec.md):
//   row 1 — the landscape across the tree (A over B), and its convergence (C over D)
//     A preference space   each node's within-site-centered 20-AA preference profile (a clade x pathway-balanced
//                          subsample) on PC1 x PC2, rotated 135° to fit the panel, at equal scale, over the phylogeny
//                          connecting them; colored by clade; a compass shows the PC1 / PC2 directions
//     B angiosperms        the angiosperms in the same rotated plane, larger, colored by pathway (labeled in-plot);
//                          a toggle draws each C3->C4 origin as an arrow over faded nodes
//     C C4 convergence     per family, each C3->C4 origin's alignment (cosine) with the other families' shift of
//                          the full landscape, over matched C3 placebo bands (c4_convergence.json); origins in red and
//                          placebos in blue-gray, the C4 and C3 pathway colors in B
//     D mean C4 shift      the sites with the largest family-balanced mean shift over origins (RMS Δγ per amino
//                          acid), a dot over a band to the matched placebo 95th percentile; a bracket under the axis
//                          marks the known C4 sites
//   row 2 — single substitutions reshape their 3D neighbourhood (analysis 3, effect_shifts.json)
//     E example            a prespecified substitution's shift Δγ = γ_child − γ_parent at its most-reshaped
//                          sites (ordered by 8RUC distance to it) x 20 AA; accessible cells outlined; later occurrences in the subtree (filled) and
//                          the sister lineage (hollow); a selector steps through the cases
//     F shift vs distance  mean site-RMS Δγ at all unchanged sites by 8RUC distance to the substitution,
//                          against a permuted-substitution null
//
// data = { dataset, label, colors:{clade,pathway}, embedding, convergence, decay, cases, summary, kappa }
// opts = { mode?: "inline"|"slide", width?, height?, origins?: boolean, case?: number, panels?, letters? }
//   Defaults (no origin arrows in B, data.default_case, else the first case) are the print state.
//   origins: true (or "true") opens B with its C3->C4 origin arrows on (a toggle in B's header flips them).
//   Pointing at an origin in C shows its arrow in B: alone when the arrows are off, and picked out among them
//   (the others grayed) when they are on. It also draws the nodes the arrow stands for, in A and in B (the origin's
//   last non-C4 ancestor, ringed, its internal C4 descendants and the branches joining them), over the other
//   nodes faded.
//   panels: row groups to show, as steps (cf. zoetrope's report-card; ../lib/steps.js): a comma sequence of steps,
//   each a "+"-joined set of groups or "all". Groups are the rows: embedding (A-D) and shift (E, F). E.g.
//   panels="embedding,all" reveals the second row on the next Reveal step. The figure lays out every group any
//   step uses and hides the others' rows (keeping their space), so its size holds across steps; panel letters
//   show only for the full figure.
//   letters: true (or "true", as a figure directive passes it) letters a subset too, in reading order over the panels
//   shown, so a paper can split the figure: `panels=embedding letters=true` (A-D) and `panels=shift letters=true` (A-B).
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend, colorScale } from "../lib/colors.js";
import { BLUE, BLUE_GRAY, DIVERGING_BLUE_RED, GRAY, RED } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";
import { tipsOverflow } from "../lib/tips.js";

const GAP = 22;          // px between panels
const MIN_PANEL = 300;   // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42; // px under a panel's x axis (tick labels + axis label)
const INK = "#333";      // panel letters, rules, frames
const MUTED = GRAY.gray; // nulls: the permuted substitution
const C3 = BLUE_GRAY;    // matched C3 placebo branches (C, D): the C3 pathway's color in B
// BLUE (palette primary): the observed series (observed shifts in F)
const C4 = RED;          // C3->C4 origins and their mean shift (C, D): the palette's highlight red, as the C4 pathway in B
// Δγ heatmap: the palette's blue <-> red diverging ramp in its own orientation, negative blue, positive red.
const DELTA_RANGE = DIVERGING_BLUE_RED;
const AAS = "ACDEFGHIKLMNPQRSTVWY".split("");
const svgEl = (tag, attrs = {}) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
};
const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 270);
    let showOrigins = opts.origins === true || opts.origins === "true";
    let caseIdx = Math.min(Math.max(0, opts.case ?? data.default_case ?? 0), Math.max(0, (data.cases?.length ?? 1) - 1));

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    const bg = backdrop(container);                        // page color behind the figure (halos, control fills)
    let lastWidth = 0;

    function measureWidth() {
        // the content box: a padded container would otherwise get plots wider than it, which Plot scales down
        const cs = getComputedStyle(container);
        const pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
        const w = opts.width ?? Math.floor((container.getBoundingClientRect().width || container.clientWidth) - pad);
        return Math.max(MIN_PANEL, w || 900);
    }

    const base = (width, over = {}) => ({
        style: { fontSize: axisFont, background: "transparent" },
        width, height: panelHeight,
        marginTop: 12, marginLeft: 58, marginBottom: MARGIN_BOTTOM, marginRight: 14,
        ...over,
    });
    // House style (cf. fitness-effects.js): no label arrows, centered axis labels, L-shaped spines drawn first.
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    // A panel cell: the panel letter, optional controls, then the legend right-aligned inline; `slot` holds the plot.
    function cell(letter, controls, legendEl) {
        const c = document.createElement("div");
        Object.assign(c.style, { minWidth: 0 });
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline", flexWrap: "wrap",
            columnGap: "12px", rowGap: "2px", margin: "0 0 2px 2px", minHeight: "16px" });
        if (letter != null) {                                       // subsets carry no panel letters
            const lab = document.createElement("div");
            lab.textContent = letter;
            Object.assign(lab.style, { fontWeight: "700", fontSize: "14px", color: INK, flex: "0 0 auto" });
            head.append(lab);
        }
        if (controls) head.append(controls);
        if (legendEl) {
            Object.assign(legendEl.style, { flex: "1 1 0%", minWidth: "0", justifyContent: "flex-end" });
            head.append(legendEl);
        }
        const slot = document.createElement("div");
        slot.style.overflow = "visible";
        c.append(head, slot);
        return { el: c, head, slot };
    }

    function legend(series, orientation = "horizontal") {
        const color = {}, name = {};
        for (const s of series) { color[s.key] = s.color; name[s.key] = s.label; }
        const scale = { majorVariants: series.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] };
        return buildLegend(scale, { orientation, fontSize: "11.5px", swatch: 10 });
    }

    // An on/off switch, as lattice-schematic's ligand switch: ink-filled with the knob right when on, washed with the
    // knob left when off. set(on) moves it (animated); click, Enter or Space calls onFlip.
    function switchControl(label, on, onFlip) {
        const wrap = document.createElement("span");
        Object.assign(wrap.style, { display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "11.5px",
            color: "var(--ink-fill, #3e4144)", cursor: "pointer", userSelect: "none", flex: "0 0 auto" });
        wrap.dataset.chrome = "control";
        const track = document.createElement("span");
        Object.assign(track.style, { position: "relative", width: "30px", height: "16px", boxSizing: "border-box",
            borderRadius: "8px", transition: "background 0.15s", flex: "0 0 auto" });
        const knob = document.createElement("span");
        Object.assign(knob.style, { position: "absolute", top: "3px", width: "10px", height: "10px",
            borderRadius: "50%", transition: "left 0.15s, background 0.15s" });
        track.append(knob);
        wrap.append(label, track);
        wrap.tabIndex = 0;
        wrap.setAttribute("role", "switch");
        const set = (v) => {
            track.style.background = v ? "var(--ink, #181b1e)" : "var(--wash, #eaebec)";
            knob.style.left = v ? "17px" : "3px";
            knob.style.background = v ? "var(--paper, #f9fafb)" : "var(--ink-fill, #3e4144)";
            wrap.setAttribute("aria-checked", String(v));
        };
        set(on);
        wrap.addEventListener("click", onFlip);
        wrap.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onFlip(); } });
        return { el: wrap, set };
    }

    // --- A, B: preference space, over the whole tree and zoomed to the angiosperms ---
    // Each node's profile on PC1 x PC2 (PC2 across, PC1 up), rotated 135° counter-clockwise (distances unchanged) so
    // the tree's long diagonal runs vertically and fills a tall panel, the angiosperms at the bottom with their
    // C3 -> C4 axis left to right; hence the axes are rotated components, and a compass in A shows the PC1 and PC2
    // directions. Each panel has one px-per-unit scale on both axes, B's larger. The data hold [pc1, pc2]; `at`
    // places a point.
    const E = data.embedding;
    const ROT = (3 * Math.PI) / 4;
    const turn = (x, y) => ({ x: x * Math.cos(ROT) - y * Math.sin(ROT), y: x * Math.sin(ROT) + y * Math.cos(ROT) });
    const at = (pc1, pc2) => turn(pc2, pc1);
    const scales = { clade: colorScale(data.colors.clade), pathway: colorScale(data.colors.pathway) };
    const node = ([pc1, pc2, c, p]) => ({ ...at(pc1, pc2), clade: E.clades[c], pathway: E.pathways[p] });
    const pts = E.points.map(node);
    // Phylogeny behind the points: each kept node (the sample closed under LCA) joined to its nearest kept ancestor,
    // colored by the child (as Auspice colors a branch), so pathway transitions show as color changes along branches.
    const tnodes = E.tree.nodes.map(node);
    const segs = E.tree.parent.flatMap((pj, j) => (pj < 0 ? [] : [{ a: tnodes[pj], b: tnodes[j] }]));
    // B: the angiosperms alone, by pathway, C3 underneath so the rarer C4 / CAM / C3-C4 nodes stay visible
    const ZOOM_CLADE = "angiosperms";
    const inZoom = (d) => d.clade === ZOOM_CLADE;
    const zoomPts = pts.filter(inZoom).sort((a, b) => (a.pathway === "C3" ? 0 : 1) - (b.pathway === "C3" ? 0 : 1));
    const zoomSegs = segs.filter(({ a, b }) => inZoom(a) && inZoom(b));
    // B's arrows: each C3->C4 origin from its last non-C4 ancestor to the mean of its internal C4 descendants, the
    // origin's landscape shift (as C measures it) seen in this plane
    const arrows = (E.origins ?? []).map((o) => {
        const a = at(...o.from), b = at(...o.to);
        return { x1: a.x, y1: a.y, x2: b.x, y2: b.y, family: o.family, tips: o.n_c4_tips };
    });
    // C's points and B's arrows are the same origins. The two lists carry no shared id, so they are linked by
    // position, and only when they agree along their length (the export writes both from one list of origins).
    const CO = data.convergence?.origins ?? [];
    const LINKED = arrows.length > 0 && arrows.length === CO.length
        && arrows.every((d, i) => d.family === CO[i].family && d.tips === CO[i].n_c4_tips);
    // The nodes each arrow stands for: the origin's last non-C4 ancestor (first) and its internal C4 descendants,
    // each joined to its nearest ancestor among them. All of them, where A and B draw a sample.
    const subtrees = (E.origins ?? []).map((o) => (o.sub ? {
        nodes: o.sub.nodes.map(([pc1, pc2, p]) => ({ ...at(pc1, pc2), pathway: E.pathways[p] })),
        parent: o.sub.parent,
    } : null));
    // The origin pointed at in C (its index), and what shows it: its nodes in A (tree) and in B (zoom), B's arrow and
    // C's own point. Each plot sets its own when it is drawn, so a redrawn B (the toggle, a resize) picks the
    // pointer up where it is.
    let hoverOrigin = null;
    const hoverShow = { tree: () => {}, zoom: () => {}, arrow: () => {}, dot: () => {} };
    function setHoverOrigin(i) {
        if (i === hoverOrigin) return;
        hoverOrigin = i;
        for (const show of Object.values(hoverShow)) show(i);
    }
    // A layer over a plot's nodes for the pointed-at origin's: a mark that draws nothing until show(i), which fills
    // it (`g`) with origin i's branches and nodes in the C4 red, the ancestor larger, in its own pathway's color and
    // ringed, and fades the plot's own nodes and branches behind them (unless they are faded already: `faded`).
    function subtreeLayer({ r, width, faded = false }) {
        // its own opacities: B moves it in among the arrows (linkArrows), whose group sets theirs
        const g = svgEl("g", { "pointer-events": "none", "stroke-opacity": 1, "fill-opacity": 1 });
        let s = null;
        const mark = (_index, scales) => { s = scales; return g; };
        const show = (i) => {
            const sub = i == null ? null : subtrees[i];
            g.replaceChildren();
            if (!faded) {
                const own = g.ownerSVGElement?.querySelectorAll('[data-layer="branches"], g[aria-label="dot"]');
                for (const el of own ?? []) {
                    el.style.transition = "opacity 0.12s";
                    el.style.opacity = sub ? SUBTREE.fade : "";
                }
            }
            if (!sub || !s) return;
            const px = sub.nodes.map((d) => [s.x(d.x).toFixed(1), s.y(d.y).toFixed(1)]);
            g.append(svgEl("path", { d: sub.parent.map((pj, j) => (pj < 0 ? "" : `M${px[pj]}L${px[j]}`)).join(""),
                fill: "none", stroke: scales.pathway.color("C4"), "stroke-width": width, "stroke-linecap": "round" }));
            for (let j = px.length - 1; j >= 0; j--) {                   // the ancestor last, over the rest
                const first = j === 0;
                g.append(svgEl("circle", { cx: px[j][0], cy: px[j][1], r: first ? r + 1 : r,
                    fill: scales.pathway.color(sub.nodes[j].pathway), stroke: first ? INK : bg,
                    "stroke-width": first ? 1.2 : 0.4 }));
            }
        };
        return { g, mark, show };
    }
    function branchesMark(list, key, opacity = 0.4) {
        const sc = scales[key], order = key === "pathway" ? E.pathways : E.clades;   // C3 / early clades underneath
        return (_index, s) => {
            const g = svgEl("g", { "data-layer": "branches" });       // found by subtreeLayer, to fade it
            const d = new Map(order.map((k) => [k, []]));
            for (const { a, b } of list) {
                d.get(b[key])?.push(`M${s.x(a.x).toFixed(1)},${s.y(a.y).toFixed(1)}`
                    + `L${s.x(b.x).toFixed(1)},${s.y(b.y).toFixed(1)}`);
            }
            for (const [k, parts] of d) {
                if (!parts.length) continue;
                const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
                for (const [attr, v] of [["d", parts.join("")], ["fill", "none"], ["stroke", sc.color(k)],
                    ["stroke-width", "0.6"], ["stroke-opacity", String(opacity)], ["stroke-linecap", "round"]]) {
                    path.setAttribute(attr, v);
                }
                g.append(path);
            }
            return g;
        };
    }
    // A node set's extent, padded 3%; equal scale fits it at the largest common px/unit, then widens the other axis
    // so the plot fills at that same px/unit, putting xLeft of any spare x on the left (half, centering, by default).
    const extent = (nodes) => {
        const ext = (v) => { const lo = Math.min(...v), hi = Math.max(...v), pad = 0.03 * (hi - lo); return [lo - pad, hi + pad]; };
        return { x: ext(nodes.map((d) => d.x)), y: ext(nodes.map((d) => d.y)) };
    };
    // B's extent holds the arrows too, so it is the same with them on or off
    const TREE_EXT = extent(tnodes), ZOOM_EXT = extent([...tnodes.filter(inZoom),
        ...arrows.flatMap((d) => [{ x: d.x1, y: d.y1 }, { x: d.x2, y: d.y2 }])]);
    function equalDomains(e, aw, ah, xLeft = 0.5) {
        const k = Math.min(aw / (e.x[1] - e.x[0]), ah / (e.y[1] - e.y[0]));
        const grow = ([lo, hi], px, left) => { const spare = px / k - (hi - lo); return [lo - left * spare, hi + (1 - left) * spare]; };
        return { x: grow(e.x, aw, xLeft), y: grow(e.y, ah, 0.5) };
    }
    const AXES = { x: "Rotated component 1", y: "Rotated component 2" };
    // B is as tall as its extent at the full plot width, up to ZOOM_SHARE of the two plots' combined height (a wide
    // column would otherwise give it all); A takes the rest of the column. B's header has a fixed height so that A's
    // can be solved for when the column is fit to its neighbour (alignRows).
    const ZOOM_HEAD = 20, ZOOM_GAP = 6, ZOOM_TOP = 8, ZOOM_SHARE = 0.45;
    // B's origin arrows: at rest, pointed at from C (heavy), and beside one that is (dimmed)
    const ARROW = { opacity: 0.65, width: 1.2, heavy: 1.8, casing: 1, dimmed: 0.15 };   // casing: px each side
    const PICK_RADIUS = 12;                                         // px within which C's pointer picks an origin
    // the pointed-at origin's nodes: the opacity of the rest behind them (B's with its arrows on: 0.6 x 0.3 = 0.18)
    const SUBTREE = { fade: 0.3 };
    function zoomLayout(width, ahMax = Infinity) {
        const b = base(width), aw = width - b.marginLeft - b.marginRight;
        const ah = Math.round(Math.min(ahMax, aw * (ZOOM_EXT.y[1] - ZOOM_EXT.y[0]) / (ZOOM_EXT.x[1] - ZOOM_EXT.x[0])));
        return { height: ah + ZOOM_TOP + MARGIN_BOTTOM, dom: equalDomains(ZOOM_EXT, aw, ah) };
    }
    // The PC1 and PC2 directions in the rotated plane: arrows from a common origin (screen y runs down).
    function compass(svg, x0, y0) {
        const NS = "http://www.w3.org/2000/svg", L = 22;
        const el = (tag, attrs) => {
            const e = document.createElementNS(NS, tag);
            for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
            return svg.appendChild(e);
        };
        const dirs = [["PC1", at(1, 0), E.evr[0]], ["PC2", at(0, 1), E.evr[1]]];
        for (const [name, v, evr] of dirs) {
            const dx = v.x * L, dy = -v.y * L, ux = v.x, uy = -v.y;
            el("line", { x1: x0, y1: y0, x2: x0 + dx, y2: y0 + dy, stroke: INK, "stroke-width": 1 });
            // arrowhead: a small triangle at the tip
            const hx = x0 + dx, hy = y0 + dy, s = 4;
            el("path", { d: `M${hx + ux * s},${hy + uy * s}L${hx - uy * s * 0.6},${hy + ux * s * 0.6}`
                + `L${hx + uy * s * 0.6},${hy - ux * s * 0.6}Z`, fill: INK });
            el("text", { x: hx + ux * (s + 3), y: hy + uy * (s + 3), "text-anchor": ux < 0 ? "end" : "start",
                "dominant-baseline": "middle", fill: INK, "font-size": "11px" })
                .textContent = `${name} (${(evr * 100).toFixed(0)}%)`;
        }
    }
    function plotTree(width, height, marginTop) {
        const b = base(width, { height, marginTop });
        const aw = width - b.marginLeft - b.marginRight, ah = height - b.marginTop - b.marginBottom;
        const dom = equalDomains(TREE_EXT, aw, ah, 0.62);       // the tree a little right of center, clear of the legend
        const sub = subtreeLayer({ r: 1.5, width: 0.8 });
        const svg = Plot.plot({ ...b,
            x: ax({ label: AXES.x, domain: dom.x, grid: true }),
            y: ax({ label: AXES.y, domain: dom.y, grid: true }),
            marks: [
                ...axisFrame(),
                branchesMark(segs, "clade"),
                Plot.dot(pts, { x: "x", y: "y", r: 1.5, fillOpacity: 0.6, fill: (d) => scales.clade.color(d.clade) }),
                sub.mark,
            ],
        });
        svg.style.display = "block";
        hoverShow.tree = sub.show;
        sub.show(hoverOrigin);
        // The rotated tree is an L (the earlier lineages up the middle, the seed plants across the bottom): the legend
        // (set compact to fit) and the compass sit in the two empty upper corners.
        compass(svg, width - b.marginRight - 10, b.marginTop + 30);
        const wrap = document.createElement("div");
        wrap.style.position = "relative";
        const leg = legend(scales.clade.majorVariants.map((k) => ({ key: k, color: scales.clade.color(k),
            label: scales.clade.name(k) })), "vertical");
        leg.dataset.chrome = "legend-panel";
        Object.assign(leg.style, { position: "absolute", left: `${b.marginLeft + 4}px`, top: `${b.marginTop + 4}px`,
            padding: "3px 6px", background: backdrop(container, 0.85), borderRadius: "3px", fontSize: "11px",
            lineHeight: "1.2", gap: "1px 0" });
        wrap.append(svg, leg);
        return wrap;
    }
    function plotZoom(width, z) {
        const sub = subtreeLayer({ r: 2.3, width: 1, faded: showOrigins });
        const svg = Plot.plot(base(width, {
            height: z.height, marginTop: ZOOM_TOP,
            x: ax({ label: AXES.x, domain: z.dom.x, grid: true }),
            y: ax({ label: AXES.y, domain: z.dom.y, grid: true, ticks: 3 }),
            marks: [
                ...axisFrame(),
                // with the origin arrows on, the nodes fade behind them
                branchesMark(zoomSegs, "pathway", showOrigins ? 0.12 : 0.4),
                Plot.dot(zoomPts, { x: "x", y: "y", r: 1.5, fillOpacity: showOrigins ? 0.18 : 0.6,
                    fill: (d) => scales.pathway.color(d.pathway) }),
                sub.mark,
                // drawn with the arrows off too, hidden, so that pointing at an origin in C can show its one
                ...(showOrigins || LINKED ? [Plot.arrow(arrows, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: INK,
                    strokeOpacity: ARROW.opacity, strokeWidth: ARROW.width, headLength: 6,
                    ...(showOrigins ? { tip: { maxRadius: PICK_RADIUS },
                        title: (d) => `${d.family} origin\n${d.tips} C4 tips` } : {}) })] : []),
                Plot.text(["Angiosperms"], { frameAnchor: "top-left", dx: 6, dy: 0, fill: INK, stroke: bg,
                    strokeWidth: 3, fontSize: axisFont }),
            ],
        }));
        svg.style.display = "block";
        hoverShow.zoom = sub.show;
        sub.show(hoverOrigin);
        linkArrows(svg, sub.g);
        return svg;
    }
    // B's arrows as C's pointer has them. At rest they are as the toggle says: all drawn, or all hidden. With an
    // origin pointed at, its arrow is a little heavier and in full ink, over a thin casing in the page color so it
    // reads across the nodes, and the others are grayed (toggle on) or stay hidden (toggle off). The origin's own
    // nodes (`subtree`, B's subtreeLayer) go between the casing and the arrow: a lone C4 node sits under the
    // arrow's tip, and would be lost under the casing.
    function linkArrows(svg, subtree) {
        // B's one arrow mark: a path for each origin, in their order
        const group = svg.querySelector('g[aria-label="arrow"]');
        const paths = [...(group?.querySelectorAll("path") ?? [])];
        if (!LINKED || paths.length !== arrows.length) {
            if (group && !showOrigins) group.style.display = "none";   // not to be linked: just as the toggle says
            return;
        }
        let casing = null;
        hoverShow.arrow = (i) => {
            casing?.remove();
            casing = null;
            paths.forEach((path, j) => {
                const on = j === i;
                path.style.visibility = showOrigins || on ? "visible" : "hidden";
                path.setAttribute("stroke-opacity", on ? 1 : i == null ? ARROW.opacity : ARROW.dimmed);
                path.setAttribute("stroke-width", on ? ARROW.heavy : ARROW.width);
            });
            if (i == null) return;
            const path = paths[i];
            casing = path.cloneNode(false);
            casing.setAttribute("stroke", bg);
            casing.setAttribute("stroke-opacity", 0.9);
            casing.setAttribute("stroke-width", ARROW.heavy + 2 * ARROW.casing);
            path.parentNode.append(casing, subtree, path);          // the pointed-at arrow over the rest
        };
        hoverShow.arrow(hoverOrigin);
    }
    // A over B in one column; B gets its own header (letter + pathway legend). Called with the column's full height
    // when fit to its neighbour, else A takes the default panel height.
    function plotLandscapePanel(width, height, marginTop = 12) {
        const fixed = marginTop + ZOOM_GAP + ZOOM_HEAD + ZOOM_TOP + 2 * MARGIN_BOTTOM;   // all but the plots
        const z = zoomLayout(width, height != null ? ZOOM_SHARE * (height - fixed) : Infinity);
        const treeH = height != null ? height - ZOOM_GAP - ZOOM_HEAD - z.height : panelHeight;
        const wrap = document.createElement("div");
        const tree = plotTree(width, treeH, marginTop);
        // the switch redraws B alone (its size holds), so the knob's slide plays
        const toggle = arrows.length ? switchControl("C3→C4 origins", showOrigins, () => {
            showOrigins = !showOrigins;
            toggle.set(showOrigins);
            zoom.slot.replaceChildren(tipsOverflow(plotZoom(width, z)));
        }) : null;
        const zoom = cell(LETTER.zoom, toggle?.el, legend(scales.pathway.majorVariants.map((k) => ({ key: k,
            color: scales.pathway.color(k), label: scales.pathway.name(k) }))));
        zoom.el.style.marginTop = `${ZOOM_GAP}px`;
        // the switch's label starts level with B's y axis: the letter's box spans the gap (past the head's 2px left
        // margin and its 12px column gap), or with no letter the switch is inset to it
        if (toggle) {
            const lead = base(width).marginLeft - 2;
            if (LETTER.zoom) zoom.head.firstChild.style.width = `${lead - 12}px`;
            else toggle.el.style.marginLeft = `${lead}px`;
        }
        Object.assign(zoom.head.style, { height: `${ZOOM_HEAD - 2}px`, minHeight: "0", boxSizing: "border-box" });
        zoom.slot.append(tipsOverflow(plotZoom(width, z)));
        wrap.append(tree, zoom.el);
        return wrap;
    }

    // --- C, D: C3->C4 convergence of the full landscape, and the sites carrying it ---
    const CV = data.convergence;
    // Row-label room, sized as monospace (~0.62 em per character in the figure font).
    const labelMargin = (labels) => Math.ceil(12 + 0.62 * parseFloat(axisFont) * Math.max(...labels.map((l) => l.length)));
    // The site strip: 12 sites; angle the labels when they would collide at this width. BRACKET is the room under the
    // tick labels for the "known C4 sites" bracket; the figure's chin grows with it, and B's x axis stays level with
    // D's (axisInset).
    const N_SITES_SHOWN = 12, SITES_MARGIN_LEFT = 46, BRACKET = 26;
    function sitesLayout(width) {
        const labels = CV.sites.slice(0, N_SITES_SHOWN).map((s) => `${s.anc}${s.col}${s.der ?? ""}`);
        const step = (width - SITES_MARGIN_LEFT - 14) / N_SITES_SHOWN;
        const rotate = step < 0.6 * parseFloat(axisFont) * Math.max(...labels.map((l) => l.length)) + 6;
        return { rotate, marginBottom: (rotate ? 48 : 34) + BRACKET };
    }
    function plotConvergence(width) {
        const S = CV.summary.alignment;
        const ALL = "All origins";
        const rows = [ALL, ...CV.families.map((f) => f.family)];
        const seen = {};
        const fmtc = (x) => fmt(x, 2);
        const dots = CV.origins.map((o, i) => ({ ...o, i })).filter((o) => o.alignment != null).map((o) => {
            const k = (seen[o.family] = (seen[o.family] ?? -1) + 1);
            return { y: o.family, x: o.alignment, dy: ((k % 5) - 2) * 2.4, i: o.i,
                tip: `${o.family} origin\n${o.n_c4_tips} C4 tips\nalignment ${fmtc(o.alignment)}` };
        });
        const layers = [...new Set(dots.map((d) => d.dy))].map((dy) => dots.filter((d) => d.dy === dy));
        // the two means of the top row, as one-point layers
        const placebo = [{ y: ALL, x: S.placebo, dy: 4,
            tip: `placebo sets\nmean ${fmtc(S.placebo)} [${fmtc(S.placebo_lo)}, ${fmtc(S.placebo_hi)}]` }];
        const mean = [{ y: ALL, x: S.mean, dy: -4,
            tip: `all origins\nmean ${fmtc(S.mean)} [${fmtc(S.lo)}, ${fmtc(S.hi)}]\nfamily bootstrap` }];
        const band = CV.families.map((f) => ({ y: f.family, ...f.placebo }));
        const xs = [...dots.map((d) => d.x), ...band.map((b) => b.q05), S.placebo_lo, S.lo];
        const lo = Math.min(-0.2, ...xs) - 0.05;
        const svg = Plot.plot(base(width, {
            height: Math.max(panelHeight - 40, 30 + 21 * rows.length + 42), marginLeft: labelMargin(rows),
            // right-anchored, as in F: the family labels leave the plot narrower than this label
            x: ax({ label: "Alignment with other families (cosine)", labelAnchor: "right", domain: [lo, 1], grid: true }),
            y: ax({ label: null, domain: rows, padding: 0.25 }),
            marks: [
                Plot.frame({ anchor: "bottom", stroke: INK }),
                Plot.ruleX([0], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
                Plot.ruleY(band, { y: "y", x1: "q05", x2: "q95", stroke: C3, strokeOpacity: 0.35, strokeWidth: 7 }),
                Plot.ruleY(band, { y: "y", x1: "q25", x2: "q75", stroke: C3, strokeOpacity: 0.75, strokeWidth: 7 }),
                Plot.tickX(band, { y: "y", x: "q50", stroke: bg, strokeWidth: 1.5 }),
                Plot.ruleY([{ y: ALL, x1: S.placebo_lo, x2: S.placebo_hi }], { y: "y", x1: "x1", x2: "x2",
                    stroke: C3, strokeWidth: 2.5, dy: 4 }),
                Plot.dot(placebo, { y: "y", x: "x", fill: C3, r: 3.5, dy: placebo[0].dy }),
                Plot.ruleY([{ y: ALL, x1: S.lo, x2: S.hi }], { y: "y", x1: "x1", x2: "x2", stroke: C4,
                    strokeWidth: 2.5, dy: -4 }),
                Plot.dot(mean, { y: "y", x: "x", fill: C4, r: 4, symbol: "diamond", dy: mean[0].dy }),
                // Plot's dy is a per-mark constant, not a channel: one dot layer per within-family stagger offset.
                ...layers.map((layer) => Plot.dot(layer, {
                    y: "y", x: "x", dy: layer[0].dy, fill: C4, fillOpacity: 0.85, r: 3 })),
                // a tip for every point, each drawn at its point's own offset; linkDots shows the one pointed at
                ...[placebo, mean, ...layers].map((layer) => Plot.tip(layer, {
                    y: "y", x: "x", dy: layer[0].dy, title: "tip" })),
            ],
        }));
        linkDots(svg, [placebo, mean, ...layers]);
        return svg;
    }
    // C's points as the pointer has them: the nearest within PICK_RADIUS is the one pointed at (so close points in a
    // family can each be reached) and shows its tip. Plot's own pointer would not do: it takes a point to be where
    // it is before its layer's offset, so it cannot tell a family's stacked origins apart. An origin pointed at is
    // also ringed in ink, and A and B show its nodes and arrow (subtreeLayer, linkArrows). A tap picks a point
    // too, and a tap elsewhere in the panel lets it go.
    function linkDots(svg, layers) {
        // C's dot marks and tip marks are these layers', in order: an element for each point of the layer
        const kids = (label) => [...svg.querySelectorAll(`g[aria-label="${label}"]`)].map((g) => [...g.children]);
        const dotEls = kids("dot"), tipEls = kids("tip");
        const fits = (els) => els.length === layers.length && els.every((e, k) => e.length === layers[k].length);
        if (!fits(dotEls) || !fits(tipEls)) {
            for (const el of tipEls.flat()) el.remove();               // no tip rather than one left showing
            return;
        }
        const points = layers.flatMap((layer, k) => layer.map((d, j) => ({ el: dotEls[k][j], tip: tipEls[k][j],
            i: LINKED ? d.i ?? null : null })));
        for (const p of points) p.tip.style.visibility = "hidden";
        let tipped = null;
        const showTip = (p) => {
            if (p === tipped) return;
            if (tipped) tipped.tip.style.visibility = "hidden";
            if (p) p.tip.style.visibility = "visible";
            tipped = p;
        };
        const origins = points.filter((p) => p.i != null);
        hoverShow.dot = (i) => {
            for (const m of origins) {
                const on = m.i === i;
                m.el.setAttribute("stroke", on ? INK : "none");
                m.el.setAttribute("stroke-width", on ? 1.5 : 0);
                m.el.setAttribute("fill-opacity", on || i == null ? 0.85 : 0.35);
                if (on) m.el.parentNode.append(m.el);               // over its neighbours
            }
        };
        const pick = (e) => {
            let best = null, bestD = PICK_RADIUS;
            for (const p of points) {
                const r = p.el.getBoundingClientRect();
                const d = Math.hypot(e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height / 2));
                if (d < bestD) { best = p; bestD = d; }
            }
            showTip(best);
            setHoverOrigin(best?.i ?? null);
        };
        svg.addEventListener("pointermove", pick);
        svg.addEventListener("pointerdown", pick);
        svg.addEventListener("pointerleave", (e) => {
            if (e.pointerType !== "mouse") return;
            showTip(null);
            setHoverOrigin(null);
        });
        hoverShow.dot(hoverOrigin);
        showTip(origins.find((p) => p.i === hoverOrigin) ?? null);      // a redrawn C keeps a held origin's tip
    }
    function plotConvergenceSites(width) {
        // name the derived residue only where it is common among the origins (>= a quarter of them)
        const common = (s) => s.der && s.n_origins_der >= CV.summary.n_origins / 4;
        const { rotate, marginBottom } = sitesLayout(width);
        const rows = CV.sites.slice(0, N_SITES_SHOWN).map((s) => ({
            ...s, lab: common(s) ? `${s.anc}${s.col}${s.der}` : `${s.anc}${s.col}`,
        }));
        // The mean C4 shift as a dot over a grey band from 0 to the placebo 95th percentile; linear y from 0, so
        // heights read as effect sizes.
        const height = 116 + marginBottom;
        const svg = Plot.plot(base(width, {
            height, marginTop: 8, marginBottom, marginLeft: SITES_MARGIN_LEFT,
            x: ax({ label: null, domain: rows.map((r) => r.lab), padding: 0.25, tickRotate: rotate ? -45 : 0 }),
            y: ax({ label: "C4 shift (RMS Δγ)", domain: [0, Math.max(...rows.map((r) => r.rms)) * 1.08], grid: true,
                ticks: 4 }),
            marks: [
                ...axisFrame(),
                Plot.ruleX(rows, { x: "lab", y1: 0, y2: "placebo_q95", stroke: C3, strokeOpacity: 0.6,
                    strokeWidth: 7 }),
                Plot.dot(rows, { x: "lab", y: "rms", fill: C4, r: 4, tip: "x",
                    title: (r) => `${r.lab}\nmean C4 shift ${r.rms} RMS Δγ\n`
                        + `placebo 95th percentile ${r.placebo_q95}\n`
                        + (r.der ? `→${r.der} in ${r.n_origins_der} of ${CV.summary.n_origins} origins`
                            : "unchanged in all origins")
                        + (r.c4_literature ? "\nknown C4 site" : "") }),
            ],
        }));
        // "known C4 sites": a bracket under the known sites' tick labels (adjacent here, the top two), its label
        // centered below. Label widths as in sitesLayout; angled labels end at their tick and run down-left.
        const known = rows.filter((r) => r.c4_literature);
        if (known.length) {
            const NS = "http://www.w3.org/2000/svg", xs = svg.scale("x");
            const tick = (r) => xs.apply(r.lab) + xs.bandwidth / 2;
            const labW = (r) => 0.6 * parseFloat(axisFont) * r.lab.length;
            const [first, last] = [known[0], known.at(-1)];
            const x1 = rotate ? tick(first) - Math.SQRT1_2 * labW(first) : tick(first) - labW(first) / 2;
            const x2 = rotate ? tick(last) + 2 : tick(last) + labW(last) / 2;
            const y = height - BRACKET + 4;
            const path = document.createElementNS(NS, "path");
            Object.entries({ d: `M${x1},${y - 4}V${y}H${x2}V${y - 4}`, fill: "none", stroke: INK, "stroke-width": 1 })
                .forEach(([k, v]) => path.setAttribute(k, v));
            const text = document.createElementNS(NS, "text");
            Object.entries({ x: (x1 + x2) / 2, y: height - 4, "text-anchor": "middle", fill: INK })
                .forEach(([k, v]) => text.setAttribute(k, v));
            text.textContent = "known C4 sites";
            svg.append(path, text);
        }
        return svg;
    }
    // C (the alignment) with D (the mean-C4-shift sites) stacked under it in one column; D gets its own header.
    function plotConvergencePanel(width) {
        const wrap = document.createElement("div");
        const top = plotConvergence(width);
        top.style.display = "block";                                // no inline-baseline gap below it
        const sites = cell(LETTER.sites, null, legend([{ key: "o", color: C4, label: "mean over origins" },
            { key: "p", color: C3, label: "placebo 95%" }]));
        sites.el.style.marginTop = "6px";
        const strip = plotConvergenceSites(width);
        strip.style.display = "block";
        sites.slot.append(strip);
        wrap.append(top, sites.el);
        wrap.dataset.axisInset = String(sitesLayout(width).marginBottom);   // slot bottom -> the site strip's x axis
        return wrap;
    }
    function legendConvergence() {
        return legend([{ key: "o", color: C4, label: "C3→C4 origin" },
                       { key: "p", color: C3, label: "matched C3 placebo" }]);
    }

    // --- E: example substitution heatmap ---
    const RAMP_W = 46;      // px: the vertical Δγ ramp to the right of the heatmap
    const HEAT = { right: 4, top: 24, bottom: 8 };   // heatmap margins (the ramp sits right; left fits the row labels)
    // A vertical strip of the heatmap's own color scale (so the two always agree), spanning its cell rows.
    function deltaRamp(colorScale, m, top, bottom) {
        const NS = "http://www.w3.org/2000/svg";
        const el = (tag, attrs, parent) => {
            const e = document.createElementNS(NS, tag);
            for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
            parent?.append(e);
            return e;
        };
        const svg = el("svg", { width: RAMP_W, height: bottom + 8, "font-size": "10.5px" });
        Object.assign(svg.style, { display: "block", flex: "0 0 auto", overflow: "visible" });
        const id = `cd-ramp-${Math.random().toString(36).slice(2, 9)}`;
        const grad = el("linearGradient", { id, x1: 0, y1: 0, x2: 0, y2: 1 }, el("defs", {}, svg));
        for (let k = 0; k <= 16; k++) {
            el("stop", { offset: k / 16, "stop-color": colorScale.apply(m - (2 * m * k) / 16) }, grad);
        }
        const x0 = 8, bw = 11, y = (v) => top + ((m - v) / (2 * m)) * (bottom - top);
        el("rect", { x: x0, y: top, width: bw, height: bottom - top, fill: `url(#${id})` }, svg);
        const step = m >= 10 ? 5 : m >= 4 ? 2 : 1;
        for (let v = -Math.floor(m / step) * step; v <= m + 1e-9; v += step) {
            el("line", { x1: x0 + bw, x2: x0 + bw + 3, y1: y(v), y2: y(v), stroke: INK }, svg);
            const t = el("text", { x: x0 + bw + 5, y: y(v), dy: "0.32em", fill: INK }, svg);
            t.textContent = v < 0 ? `−${-v}` : `${v}`;
        }
        const title = el("text", { x: x0, y: top - 9, fill: INK, "font-weight": "600" }, svg);
        title.textContent = "Δγ";
        return svg;
    }
    function plotCase(width) {
        const cs = data.cases[caseIdx];
        const rowLab = (r) => `${r.ref}${r.col}${r.dist != null ? ` · ${r.dist.toFixed(0)} Å` : ""}`;
        // the case's most-reshaped sites, nearest to the substitution in 8RUC first (as in F); unresolved sites last
        const rows = [...cs.rows].sort((a, b) => (a.dist ?? Infinity) - (b.dist ?? Infinity) || a.col - b.col);
        const ylabs = rows.map(rowLab);
        const cells = [], acc = [], refs = [], sub = [], sis = [];
        let m = 0;
        rows.forEach((r, ri) => {
            AAS.forEach((a, ai) => {
                const y = ylabs[ri];
                const dv = r.delta[ai];
                if (dv != null) m = Math.max(m, Math.abs(dv));
                cells.push({ x: a, y, v: dv, gp: r.g_parent[ai], gc: r.g_child[ai], site: `${r.ref}${r.col}`,
                    sub: r.later_sub[ai], sis: r.later_sis[ai] });
                if (r.accessible[ai]) acc.push({ x: a, y });
                if (a === r.ref) refs.push({ x: a, y });
                if (r.later_sub[ai]) sub.push({ x: a, y, n: r.later_sub[ai] });
                if (r.later_sis[ai]) sis.push({ x: a, y, n: r.later_sis[ai] });
            });
        });
        m = Math.min(Math.max(1, m), 12);
        // square cells: each row as tall as a column is wide, within 15-20 px
        const left = labelMargin(ylabs) - 6;
        const colStep = (width - RAMP_W - left - HEAT.right) / AAS.length;
        const h = HEAT.top + HEAT.bottom + rows.length * Math.min(20, Math.max(15, colStep));
        const heat = Plot.plot(base(width - RAMP_W, {
            height: h, marginLeft: left, marginRight: HEAT.right, marginTop: HEAT.top, marginBottom: HEAT.bottom,
            x: ax({ label: null, domain: AAS, axis: "top", tickSize: 0, padding: 0.06 }),
            y: ax({ label: null, domain: ylabs, tickSize: 0, padding: 0.06 }),
            color: { type: "linear", domain: DELTA_RANGE.map((_, k) => -m + (2 * m * k) / (DELTA_RANGE.length - 1)),
                range: DELTA_RANGE, interpolate: "lab", clamp: true },
            marks: [
                Plot.cell(cells, { x: "x", y: "y", fill: "v", tip: true,
                    title: (d) => `${d.site}→${d.x}\nΔγ ${fmt(d.v)}\nγ ${fmt(d.gp)} → ${fmt(d.gc)}`
                        + (d.sub ? `\nlater in subtree: ${d.sub}×` : "")
                        + (d.sis ? `\nin sister lineage: ${d.sis}×` : "") }),
                Plot.cell(acc, { x: "x", y: "y", fill: "none", stroke: INK, strokeWidth: 1, inset: 0.5 }),
                Plot.dot(refs, { x: "x", y: "y", r: 1.6, fill: INK }),
                // their counts are on the cell's tip
                Plot.dot(sub, { x: "x", y: "y", r: 3.2, fill: GRAY.ink, stroke: bg, strokeWidth: 0.8, dx: -3 }),
                Plot.dot(sis, { x: "x", y: "y", r: 3.2, fill: "none", stroke: GRAY.ink, strokeWidth: 1.2, dx: 3 }),
            ],
        }));
        heat.style.display = "block";
        const wrap = document.createElement("div");
        Object.assign(wrap.style, { display: "flex", alignItems: "flex-start" });
        wrap.append(heat, deltaRamp(heat.scale("color"), m, HEAT.top, h - HEAT.bottom));
        Object.assign(wrap.dataset, { plotTop: HEAT.top, axisInset: HEAT.bottom });   // the cell rows' top / bottom insets
        return wrap;
    }
    function controlsCase() {
        const sel = document.createElement("select");
        sel.dataset.chrome = "control";
        Object.assign(sel.style, { font: "inherit", fontSize: "11.5px", padding: "0 2px", flex: "0 0 auto" });
        data.cases.forEach((c, i) => {
            const o = document.createElement("option");
            o.value = String(i);
            o.textContent = `${c.label}${c.kind === "typical" ? " (typical)" : ""}`;
            if (i === caseIdx) o.selected = true;
            sel.append(o);
        });
        sel.onchange = () => { caseIdx = Number(sel.value); draw(lastWidth); };
        return sel;
    }
    function legendCase() {
        const lg = legend([{ key: "s", color: GRAY.ink, label: "later in subtree" },
                           { key: "a", color: "#fff", label: "accessible (outlined)" }]);
        // the accessible swatch is an outlined box, as the cells are
        Object.assign(lg.querySelector('[data-variant="a"] span').style, { border: `1px solid ${INK}`,
            boxSizing: "border-box" });
        return lg;
    }
    function caseCaption() {
        const cs = data.cases[caseIdx];
        const div = document.createElement("div");
        Object.assign(div.style, { fontSize: "11.5px", color: "#555", margin: "2px 2px 0 2px" });
        const rec = cs.recurrence ? ` · recurs ${cs.recurrence.n_occ}× (shift r = ${cs.recurrence.within_corr?.toFixed(2)})` : "";
        div.textContent = `${cs.from}${cs.col}${cs.to} in ${cs.group} (${cs.pathway}) · ${cs.n_tips} tips · `
            + `RMS Δγ ${cs.rms_all.toFixed(2)} (${cs.rms_pct?.toFixed(0)}th pct), ${cs.n_reshaped} reshaped sites${rec}.`;
        return div;
    }

    // --- F: shift vs 3D distance to the substitution ---
    const D = data.decay;
    // Uniform distance bins at their midpoints; the open last bin (the sites at the 40 Å cap of
    // structure_distances.py) has no midpoint and is left off.
    const binLab = (b) => `${b.lo}–${b.hi}`;
    const DIST_MAX = Math.max(...D.bins.filter((b) => b.hi != null).map((b) => b.hi));
    function plotDecay(width, height = panelHeight, marginTop = 12) {
        const series = [
            { key: "obs_all", color: BLUE, dash: null, label: "observed" },
            { key: "null_all", color: MUTED, dash: "4,3", label: "permuted substitution" },
        ];
        const marks = [...axisFrame()];
        const ys = [], tips = [];
        for (const s of series) {
            const d = D.bins.filter((b) => b.hi != null).map((b) => ({ x: (b.lo + b.hi) / 2, bin: binLab(b),
                y: b[s.key], n: b[`n_${s.key}`] })).filter((e) => e.y != null && e.n >= 50);
            ys.push(...d.map((e) => e.y));
            marks.push(Plot.line(d, { x: "x", y: "y", stroke: s.color, strokeWidth: 1.9, strokeDasharray: s.dash }),
                Plot.dot(d, { x: "x", y: "y", fill: s.color, r: 3 }));
            tips.push(...d.map((e) => ({ ...e, tip: `${s.label}\n${e.bin} Å\nshift ${e.y.toFixed(3)} RMS Δγ\n`
                + `n = ${e.n.toLocaleString("en-US")}` })));
        }
        // one tip mark over both series: a mark's own tip does not give way to another mark's
        marks.push(Plot.tip(tips, Plot.pointer({ x: "x", y: "y", title: "tip" })));
        return Plot.plot(base(width, {
            height, marginTop,
            // right-anchored: the label is wider than this narrow panel, so it runs left under the y ticks
            x: ax({ label: "Distance to the substitution in 8RUC (Å)", labelAnchor: "right", domain: [0, DIST_MAX], ticks: 8 }),
            y: ax({ label: "Shift at unchanged site (RMS Δγ)", type: "log", grid: true, tickFormat: "~g",
                domain: [Math.min(...ys) / 1.12, Math.max(...ys) * 1.12] }),
            marks,
        }));
    }
    function legendDecay() {
        return legend([
            { key: "o", color: BLUE, label: "observed" },
            { key: "n", color: MUTED, label: "permuted substitution" },
        ]);
    }

    // Row groups (opts.panels): embedding (A over B, beside C over D) and shift (E, F). `key` names a panel (spanOf
    // refers to it); `letters` lists the panel letters it carries (each row-1 column letters its inner second panel).
    const ROWS = [
        { group: "embedding", panels: [
            { key: "embedding", letters: ["embedding", "zoom"], plot: plotLandscapePanel, spanOf: "convergence" },
            { key: "convergence", letters: ["convergence", "sites"], plot: plotConvergencePanel,
              legend: legendConvergence, when: () => !!data.convergence },
        ] },
        { group: "shift", panels: [
            { key: "case", plot: plotCase, legend: legendCase, controls: controlsCase, after: caseCaption, weight: 3,
              when: () => (data.cases?.length ?? 0) > 0 },
            { key: "decay", plot: plotDecay, legend: legendDecay, weight: 2, spanOf: "case" },
        ] },
    ].map((r) => ({ ...r, panels: r.panels.filter((p) => !p.when || p.when()) })).filter((r) => r.panels.length);
    const STEPS = parsePanelSteps(opts.panels, ROWS.map((r) => r.group));
    const SHOWN = ROWS.filter((r) => STEPS.union.includes(r.group));
    // Letters run in reading order over what is laid out (A-F for the full figure); none for a subset unless
    // opts.letters asks for them.
    const lettered = STEPS.full || opts.letters === true || opts.letters === "true";
    const LETTER = {};
    SHOWN.flatMap((r) => r.panels.flatMap((p) => p.letters ?? [p.key]))
        .forEach((k, i) => { LETTER[k] = lettered ? String.fromCharCode(65 + i) : null; });
    let stepIdx = 0;
    let rowEls = [];

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        const twoCol = totalWidth >= 2 * MIN_PANEL + GAP;
        // A group's panels side by side in one row (splitting its width by the panels' weights), else one per row.
        const rows = twoCol ? SHOWN.map((r) => ({ group: r.group, panels: r.panels }))
            : SHOWN.flatMap((r) => r.panels.map((p) => ({ group: r.group, panels: [p] })));
        const stack = document.createElement("div");
        Object.assign(stack.style, { display: "flex", flexDirection: "column", gap: `${GAP}px` });
        const cellRows = rows.map(({ panels: row }) => {
            const ws = row.map((p) => p.weight ?? 1), tot = ws.reduce((a, b) => a + b, 0);
            const avail = Math.max(MIN_PANEL, totalWidth) - GAP * (row.length - 1);
            const grid = document.createElement("div");
            Object.assign(grid.style, { display: "grid", gap: `${GAP}px`, alignItems: "start",
                gridTemplateColumns: ws.map((w) => `minmax(0, ${w}fr)`).join(" ") });
            const cells = row.map((p, k) => {
                const width = Math.floor((avail * ws[k]) / tot);
                const c = cell(LETTER[p.key], p.controls?.(), p.legend?.());
                c.slot.appendChild(tipsOverflow(p.plot(width)));
                if (p.after) c.el.append(p.after());
                grid.append(c.el);
                return { p, width, ...c };
            });
            stack.append(grid);
            return cells;
        });
        rowEls = rows.map((r, k) => ({ group: r.group, el: stack.children[k] }));
        root.appendChild(stack);
        if (twoCol) alignRows(cellRows);
        applyStep();
    }

    // Show the current step's groups; the rest keep their space (visibility), so the figure's size holds.
    function applyStep() {
        const shown = STEPS.steps[stepIdx];
        for (const r of rowEls) r.el.style.visibility = shown.includes(r.group) ? "" : "hidden";
    }

    function alignRows(cellRows) {
        // Side by side: equal header heights within a row (so the plots start level), then fit a panel with spanOf
        // to its neighbour: its plot top level with the neighbour's (dataset.plotTop) and its x axis level with the
        // neighbour's bottom axis (dataset.axisInset above the neighbour's slot bottom).
        for (const cells of cellRows) {
            const h = Math.max(...cells.map((c) => c.head.offsetHeight));
            for (const c of cells) c.head.style.minHeight = `${h}px`;
            for (const c of cells) {
                const nb = cells.find((o) => o.p.key === c.p.spanOf);
                if (!nb) continue;
                const ds = nb.slot.firstChild?.dataset ?? {};
                const inset = Number(ds.axisInset ?? MARGIN_BOTTOM), top = Number(ds.plotTop ?? 12);
                const target = Math.round(nb.slot.getBoundingClientRect().bottom - c.slot.getBoundingClientRect().top
                    - inset + MARGIN_BOTTOM);
                if (target > top + MARGIN_BOTTOM + 60) {
                    c.slot.replaceChildren(tipsOverflow(c.p.plot(c.width, target, top)));
                }
            }
        }
    }

    draw(measureWidth());
    // A 0-width container at first paint would mis-size the panels (and the ResizeObserver may not
    // fire in a static capture); re-measure on the next frame and redraw if it changed.
    requestAnimationFrame(() => { const w = measureWidth(); if (w !== lastWidth) draw(w); });

    return {
        element: root,
        resize(width, newHeight) {
            if (newHeight) panelHeight = newHeight;
            draw(width ? Math.max(MIN_PANEL, Math.floor(width)) : measureWidth());
        },
        stepCount: STEPS.steps.length,
        setStep(i) {
            stepIdx = Math.max(0, Math.min(STEPS.steps.length - 1, i | 0));
            applyStep();
        },
        destroy() { root.remove(); },
    };
}
