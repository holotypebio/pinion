// Context-dependence figure: how the rbcL mutational landscape depends on sequence background, distilled from
// the committed context seams by rubisco/scripts/build_context_figure.py. Five panels in two rows (reading order
// left -> right, top -> bottom; notes/2026-10-14-rubisco-context-dependence-spec.md):
//   row 1 — the landscape across the tree, and its convergence (B and C stacked beside A)
//     A preference space   PC1 (vertical) x PC2 at equal scale, of each node's within-site-centered 20-AA
//                          preference profile (a clade x pathway-balanced subsample) over the phylogeny connecting
//                          them; points and branches colored by clade (default) or pathway (analysis 2)
//     B C4 convergence     per family, each C3->C4 origin's alignment (cosine) with the other families' shift of
//                          the full landscape, over matched placebo bands (c4_convergence.json)
//     C mean C4 shift      the sites with the largest family-balanced mean shift over origins (RMS Δγ per amino
//                          acid), vs the placebo 95th percentile
//   row 2 — single substitutions reshape their 3D neighbourhood (analysis 3, effect_shifts.json)
//     D example            a prespecified substitution's shift Δγ = γ_child − γ_parent at its most-reshaped
//                          sites (ordered by 8RUC distance to it) x 20 AA; accessible cells outlined; later occurrences in the subtree (filled) and
//                          the sister lineage (hollow); a selector steps through the cases
//     E shift vs distance  mean site-RMS Δγ at all unchanged sites by 8RUC distance to the substitution,
//                          against a permuted-substitution null
//
// data = { dataset, label, colors:{clade,pathway}, embedding, convergence, decay, cases, summary, kappa }
// opts = { mode?: "inline"|"slide", width?, height?, colorBy?: "clade"|"pathway", case?: number, panels?, letters? }
//   Defaults (clade coloring, data.default_case, else the first case) are the print state.
//   panels: row groups to show, as steps (cf. zoetrope's report-card; ../lib/steps.js): a comma sequence of steps,
//   each a "+"-joined set of groups or "all". Groups are the rows: embedding (A, B, C) and shift (D, E). E.g.
//   panels="embedding,all" reveals the second row on the next Reveal step. The figure lays out every group any
//   step uses and hides the others' rows (keeping their space), so its size holds across steps; panel letters
//   show only for the full figure.
//   letters: true (or "true", as a figure directive passes it) letters a subset too, in reading order over the panels
//   shown, so a paper can split the figure: `panels=embedding letters=true` (A-C) and `panels=shift letters=true` (A-B).
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend, colorScale } from "../lib/colors.js";
import { BLUE, DIVERGING_BLUE_RED, GRAY, RED } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";

const GAP = 22;          // px between panels
const MIN_PANEL = 300;   // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42; // px under a panel's x axis (tick labels + axis label)
const INK = "#333";      // panel letters, rules, frames
const MUTED = GRAY.gray; // nulls: matched placebo branches, the permuted substitution
// BLUE (palette primary): the observed series (C3->C4 origins, observed shifts)
const C4 = RED;          // known C4 sites (the palette's highlight red, as the C4 pathway)
// Δγ heatmap: the palette's blue <-> red diverging ramp in its own orientation, negative blue, positive red.
const DELTA_RANGE = DIVERGING_BLUE_RED;
const AAS = "ACDEFGHIKLMNPQRSTVWY".split("");
const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 270);
    let colorBy = opts.colorBy === "pathway" ? "pathway" : "clade";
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

    function segmented(options, value, onPick) {
        const bar = document.createElement("div");
        Object.assign(bar.style, { display: "flex", gap: "4px", flex: "0 0 auto" });
        for (const { key, label } of options) {
            const b = document.createElement("button");
            b.textContent = label;
            const on = key === value;
            b.dataset.chrome = "control";       // themes restyle controls by this hook and aria-pressed
            b.setAttribute("aria-pressed", on ? "true" : "false");
            Object.assign(b.style, { font: "inherit", fontSize: "11.5px", padding: "1px 8px", cursor: "pointer",
                borderRadius: "5px", border: `1px solid ${on ? INK : "#cdd0d6"}`, background: on ? INK : bg,
                color: on ? "#fff" : "#444", fontWeight: on ? "600" : "400" });
            b.onclick = () => onPick(key);
            bar.append(b);
        }
        return bar;
    }

    // --- A: preference space ---
    // PC1 runs vertically and PC2 horizontally, at one shared scale (px per PC unit), so each axis's spread shows that
    // component's variance. The data hold [pc1, pc2]; `at` places a point. PC2 is reflected (a component's sign is
    // arbitrary) so the earlier-diverging lineages sit bottom-left; the Auspice PC2 coloring keeps the stored sign.
    const E = data.embedding;
    const at = (pc1, pc2) => ({ x: -pc2, y: pc1 });
    const scales = { clade: colorScale(data.colors.clade), pathway: colorScale(data.colors.pathway) };
    const pts = E.points.map(([pc1, pc2, c, p]) => ({ ...at(pc1, pc2), clade: E.clades[c], pathway: E.pathways[p] }));
    // pathway view: C3 underneath so the rarer C4 / CAM / C3-C4 nodes stay visible
    const ptsByPathway = [...pts].sort((a, b) => (a.pathway === "C3" ? 0 : 1) - (b.pathway === "C3" ? 0 : 1));
    // Phylogeny behind the points: each kept node (the sample closed under LCA) joined to its nearest kept ancestor,
    // colored by the child (as Auspice colors a branch), so pathway transitions show as color changes along branches.
    const tnodes = E.tree.nodes.map(([pc1, pc2, c, p]) => ({ ...at(pc1, pc2), clade: E.clades[c], pathway: E.pathways[p] }));
    const segs = E.tree.parent.flatMap((pj, j) => (pj < 0 ? [] : [{ a: tnodes[pj], b: tnodes[j] }]));
    function branchesMark(sc) {
        const order = colorBy === "pathway" ? E.pathways : E.clades;      // C3 / early clades underneath
        return (_index, scales) => {
            const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
            const d = new Map(order.map((k) => [k, []]));
            for (const { a, b } of segs) {
                d.get(b[colorBy])?.push(`M${scales.x(a.x).toFixed(1)},${scales.y(a.y).toFixed(1)}`
                    + `L${scales.x(b.x).toFixed(1)},${scales.y(b.y).toFixed(1)}`);
            }
            for (const [k, parts] of d) {
                if (!parts.length) continue;
                const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
                for (const [attr, v] of [["d", parts.join("")], ["fill", "none"], ["stroke", sc.color(k)],
                    ["stroke-width", "0.6"], ["stroke-opacity", "0.4"], ["stroke-linecap", "round"]]) {
                    path.setAttribute(attr, v);
                }
                g.append(path);
            }
            return g;
        };
    }
    // Equal scale: fit the data extent at the largest common px/unit, then widen the axis with room to spare about its
    // center so it fills the plot at that same px/unit.
    function equalDomains(width, height, marginTop) {
        const b = base(width, { height, marginTop });
        const xs = tnodes.map((d) => d.x), ys = tnodes.map((d) => d.y);    // the tree nodes include every point
        const ext = (v) => { const lo = Math.min(...v), hi = Math.max(...v), pad = 0.03 * (hi - lo); return [lo - pad, hi + pad]; };
        const [x, y] = [ext(xs), ext(ys)];
        const aw = width - b.marginLeft - b.marginRight, ah = height - b.marginTop - b.marginBottom;
        const k = Math.min(aw / (x[1] - x[0]), ah / (y[1] - y[0]));
        const grow = ([lo, hi], px) => [(lo + hi) / 2 - px / k / 2, (lo + hi) / 2 + px / k / 2];
        return { x: grow(x, aw), y: grow(y, ah) };
    }
    function plotEmbedding(width, height = panelHeight, marginTop = 12) {
        const sc = scales[colorBy];
        const dom = equalDomains(width, height, marginTop);
        const marks = [
            ...axisFrame(),
            branchesMark(sc),
            Plot.dot(colorBy === "pathway" ? ptsByPathway : pts, { x: "x", y: "y", r: 1.5, fillOpacity: 0.6,
                fill: (d) => sc.color(d[colorBy]) }),
        ];
        const b = base(width, {
            height, marginTop,
            x: ax({ label: `PC2 (${(E.evr[1] * 100).toFixed(0)}% of variance)`, domain: dom.x, grid: true }),
            y: ax({ label: `PC1 (${(E.evr[0] * 100).toFixed(0)}% of variance)`, domain: dom.y, grid: true }),
            marks,
        });
        // The legend sits inside the plot, in the empty high-PC1 / low-PC2 corner, so the panel header stays one line
        // (a wrapped legend there would heighten the whole row's headers).
        const wrap = document.createElement("div");
        wrap.style.position = "relative";
        const svg = Plot.plot(b);
        svg.style.display = "block";
        const leg = legendEmbedding();
        leg.dataset.chrome = "legend-panel";
        Object.assign(leg.style, { position: "absolute", left: `${b.marginLeft + 8}px`, top: `${b.marginTop + 6}px`,
            padding: "3px 6px", background: backdrop(container, 0.85), borderRadius: "3px" });
        wrap.append(svg, leg);
        return wrap;
    }
    function controlsEmbedding() {
        return segmented([{ key: "clade", label: "clade" }, { key: "pathway", label: "pathway" }], colorBy,
            (k) => { if (k !== colorBy) { colorBy = k; draw(lastWidth); } });
    }
    function legendEmbedding() {
        const sc = scales[colorBy];
        const series = sc.majorVariants.map((k) => ({ key: k, color: sc.color(k), label: sc.name(k) }));
        return legend(series, "vertical");
    }

    // --- B, C: C3->C4 convergence of the full landscape, and the sites carrying it ---
    const CV = data.convergence;
    // Row-label room, sized as monospace (~0.62 em per character in the figure font).
    const labelMargin = (labels) => Math.ceil(12 + 0.62 * parseFloat(axisFont) * Math.max(...labels.map((l) => l.length)));
    // The site strip: 12 bars; angle the labels when they would collide at this width.
    const N_SITES_SHOWN = 12, SITES_MARGIN_LEFT = 46;
    function sitesLayout(width) {
        const labels = CV.sites.slice(0, N_SITES_SHOWN).map((s) => `${s.anc}${s.col}${s.der ?? ""}`);
        const step = (width - SITES_MARGIN_LEFT - 14) / N_SITES_SHOWN;
        const rotate = step < 0.6 * parseFloat(axisFont) * Math.max(...labels.map((l) => l.length)) + 6;
        return { rotate, marginBottom: rotate ? 48 : 34 };
    }
    function plotConvergence(width) {
        const S = CV.summary.alignment;
        const ALL = "All origins";
        const rows = [ALL, ...CV.families.map((f) => f.family)];
        const seen = {};
        const dots = CV.origins.filter((o) => o.alignment != null).map((o) => {
            const k = (seen[o.family] = (seen[o.family] ?? -1) + 1);
            return { y: o.family, x: o.alignment, dy: ((k % 5) - 2) * 2.4, tips: o.n_c4_tips };
        });
        const band = CV.families.map((f) => ({ y: f.family, ...f.placebo }));
        const xs = [...dots.map((d) => d.x), ...band.map((b) => b.q05), S.placebo_lo, S.lo];
        const lo = Math.min(-0.2, ...xs) - 0.05;
        const fmtc = (x) => fmt(x, 2);
        return Plot.plot(base(width, {
            height: Math.max(panelHeight - 40, 30 + 21 * rows.length + 42), marginLeft: labelMargin(rows),
            // right-anchored, as in E: the family labels leave the plot narrower than this label
            x: ax({ label: "Alignment with other families (cosine)", labelAnchor: "right", domain: [lo, 1], grid: true }),
            y: ax({ label: null, domain: rows, padding: 0.25 }),
            marks: [
                Plot.frame({ anchor: "bottom", stroke: INK }),
                Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.6 }),
                Plot.ruleY(band, { y: "y", x1: "q05", x2: "q95", stroke: MUTED, strokeOpacity: 0.35, strokeWidth: 7 }),
                Plot.ruleY(band, { y: "y", x1: "q25", x2: "q75", stroke: MUTED, strokeOpacity: 0.75, strokeWidth: 7 }),
                Plot.tickX(band, { y: "y", x: "q50", stroke: bg, strokeWidth: 1.5 }),
                Plot.ruleY([{ y: ALL, x1: S.placebo_lo, x2: S.placebo_hi }], { y: "y", x1: "x1", x2: "x2",
                    stroke: MUTED, strokeWidth: 2.5, dy: 4 }),
                Plot.dot([{ y: ALL, x: S.placebo }], { y: "y", x: "x", fill: MUTED, r: 3.5, dy: 4,
                    title: () => `placebo sets: mean ${fmtc(S.placebo)} [${fmtc(S.placebo_lo)}, ${fmtc(S.placebo_hi)}]` }),
                Plot.ruleY([{ y: ALL, x1: S.lo, x2: S.hi }], { y: "y", x1: "x1", x2: "x2", stroke: BLUE,
                    strokeWidth: 2.5, dy: -4 }),
                Plot.dot([{ y: ALL, x: S.mean }], { y: "y", x: "x", fill: BLUE, r: 4, symbol: "diamond", dy: -4,
                    title: () => `all origins: mean ${fmtc(S.mean)} [${fmtc(S.lo)}, ${fmtc(S.hi)}] (family bootstrap)` }),
                // Plot's dy is a per-mark constant, not a channel: one dot layer per within-family stagger offset.
                ...[...new Set(dots.map((d) => d.dy))].map((dy) => Plot.dot(dots.filter((d) => d.dy === dy), {
                    y: "y", x: "x", dy, fill: BLUE, fillOpacity: 0.85, r: 3,
                    title: (d) => `${d.y} origin (${d.tips} C4 tips): ${fmtc(d.x)}` })),
            ],
        }));
    }
    function plotConvergenceSites(width) {
        // name the derived residue only where it is common among the origins (>= a quarter of them)
        const common = (s) => s.der && s.n_origins_der >= CV.summary.n_origins / 4;
        const { rotate, marginBottom } = sitesLayout(width);
        const rows = CV.sites.slice(0, N_SITES_SHOWN).map((s) => ({
            ...s, lab: common(s) ? `${s.anc}${s.col}${s.der}` : `${s.anc}${s.col}`,
            fill: s.c4_literature ? C4 : BLUE,
        }));
        return Plot.plot(base(width, {
            height: 94 + marginBottom, marginTop: 8, marginBottom, marginLeft: SITES_MARGIN_LEFT,
            x: ax({ label: null, domain: rows.map((r) => r.lab), padding: 0.25, tickRotate: rotate ? -45 : 0 }),
            y: ax({ label: "C4 shift (RMS Δγ)", grid: true, ticks: 3 }),
            marks: [
                ...axisFrame(),
                Plot.barY(rows, { x: "lab", y: "rms", fill: "fill",
                    title: (r) => `${r.lab}: mean C4 shift ${r.rms} RMS Δγ (placebo 95th pct ${r.placebo_q95})`
                        + (r.der ? ` · →${r.der} in ${r.n_origins_der}/${CV.summary.n_origins} origins` : " · no change")
                        + (r.c4_literature ? " · known C4 site" : "") }),
                Plot.tickY(rows, { x: "lab", y: "placebo_q95", stroke: INK, strokeWidth: 1.5 }),
            ],
        }));
    }
    // B (the alignment) with C (the mean-C4-shift sites) stacked under it in one column; C gets its own header.
    function plotConvergencePanel(width) {
        const wrap = document.createElement("div");
        const top = plotConvergence(width);
        top.style.display = "block";                                // no inline-baseline gap below it
        const sites = cell(LETTER.sites, null, legend([{ key: "c", color: C4, label: "known C4 site" }]));
        sites.el.style.marginTop = "6px";
        const strip = plotConvergenceSites(width);
        strip.style.display = "block";
        sites.slot.append(strip);
        wrap.append(top, sites.el);
        wrap.dataset.axisInset = String(sitesLayout(width).marginBottom);   // slot bottom -> the site strip's x axis
        return wrap;
    }
    function legendConvergence() {
        return legend([{ key: "o", color: BLUE, label: "C3→C4 origin" },
                       { key: "p", color: MUTED, label: "matched C3 placebo" }]);
    }

    // --- D: example substitution heatmap ---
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
        // the case's most-reshaped sites, nearest to the substitution in 8RUC first (as in E); unresolved sites last
        const rows = [...cs.rows].sort((a, b) => (a.dist ?? Infinity) - (b.dist ?? Infinity) || a.col - b.col);
        const ylabs = rows.map(rowLab);
        const cells = [], acc = [], refs = [], sub = [], sis = [];
        let m = 0;
        rows.forEach((r, ri) => {
            AAS.forEach((a, ai) => {
                const y = ylabs[ri];
                const dv = r.delta[ai];
                if (dv != null) m = Math.max(m, Math.abs(dv));
                cells.push({ x: a, y, v: dv, gp: r.g_parent[ai], gc: r.g_child[ai] });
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
                Plot.cell(cells, { x: "x", y: "y", fill: "v",
                    title: (d) => `${d.y.split(" ")[0]}→${d.x}: Δγ ${fmt(d.v)} (γ ${fmt(d.gp)} → ${fmt(d.gc)})` }),
                Plot.cell(acc, { x: "x", y: "y", fill: "none", stroke: INK, strokeWidth: 1, inset: 0.5 }),
                Plot.dot(refs, { x: "x", y: "y", r: 1.6, fill: INK }),
                Plot.dot(sub, { x: "x", y: "y", r: 3.2, fill: GRAY.ink, stroke: bg, strokeWidth: 0.8, dx: -3,
                    title: (d) => `later in subtree: ${d.n}×` }),
                Plot.dot(sis, { x: "x", y: "y", r: 3.2, fill: "none", stroke: GRAY.ink, strokeWidth: 1.2, dx: 3,
                    title: (d) => `in sister lineage: ${d.n}×` }),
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

    // --- E: shift vs 3D distance to the substitution ---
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
        const ys = [];
        for (const s of series) {
            const d = D.bins.filter((b) => b.hi != null).map((b) => ({ x: (b.lo + b.hi) / 2, bin: binLab(b),
                y: b[s.key], n: b[`n_${s.key}`] })).filter((e) => e.y != null && e.n >= 50);
            ys.push(...d.map((e) => e.y));
            marks.push(Plot.line(d, { x: "x", y: "y", stroke: s.color, strokeWidth: 1.9, strokeDasharray: s.dash }),
                Plot.dot(d, { x: "x", y: "y", fill: s.color, r: 3,
                    title: (e) => `${s.label}, ${e.bin} Å: ${e.y.toFixed(3)} (n=${e.n.toLocaleString()})` }));
        }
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

    // Row groups (opts.panels): embedding (A, with B and C stacked beside it) and shift (D, E). `key` names a panel
    // (spanOf refers to it); `letters` lists the panel letters it carries (B also letters C, its inner sites header).
    const ROWS = [
        { group: "embedding", panels: [
            { key: "embedding", plot: plotEmbedding, controls: controlsEmbedding, spanOf: "convergence" },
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
    // Letters run in reading order over what is laid out (A-E for the full figure); none for a subset unless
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
                c.slot.appendChild(p.plot(width));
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
                if (target > top + MARGIN_BOTTOM + 60) c.slot.replaceChildren(c.p.plot(c.width, target, top));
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
