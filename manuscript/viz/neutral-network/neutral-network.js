// Neutral-network figure: the S9 neutral network on the Actinomycetota tree, distilled from the neutral-network seams by
// scripts/build_neutral_network_figure.py (notes/2026-11-08-s9-neutral-network-spec.md). Four panels in two rows that
// zoom from the whole tree to one clade to one lineage; one case selector (in C's header) drives all four:
//   row 1 — the tree
//     A tree        every sampled node placed by its fitness landscape (classical MDS of the landscape distance at
//                   sites where two nodes carry the same residue), the tree drawn through them, colored by GTDB order;
//                   the selected case's clade ringed. A switch moves the same nodes to sequence space (MDS of residue
//                   differences, Procrustes-aligned) and back.
//     B turnover    the share of an ancestor's allowed mutations (γ > −1) still allowed in a descendant, by their
//                   residue differences: all sampled tips (band = 95% family bootstrap), held-out tips, and the
//                   selected lineage; without epistasis the share is exactly 1
//   row 2 — one clade
//     C slice       every combination of the clade's observed residues at its variable sites: fitness relative to the
//                   clade ancestor against residue differences from it; observed nodes and the tree's branches between
//                   them on top. A switch shows the McCandlish (2011) layout of the walk on the same slice instead.
//     D lineage     along the root-to-tip lineage through the clade, the mutations whose allowed status turns over:
//                   γ at each node relative to its current residue (dark: the residue it carries); above, the fitness
//                   change of each branch (two-ended estimate)
//
// data = { dataset, label, allowed, colors:{order}, default_case, cases, embedding, turnover, lineages, slices }
// opts = { mode?: "inline"|"slide", width?, height?, case?: index|id, space?: "landscape"|"sequence", walk?: boolean,
//          panels?, letters? }
//   panels: row-group steps (../lib/steps.js): groups `tree` (A, B) and `clade` (C, D), e.g. panels="tree,all".
//   letters: true (or "true") letters a subset too.
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import * as d3 from "../lib/d3.js";
import { backdrop, buildLegend, colorScale } from "../lib/colors.js";
import { BLUE, DIVERGING_BLUE_RED, GRAY, YELLOW } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";

const GAP = 22;            // px between panels
const MIN_PANEL = 300;     // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42;  // px under a panel's x axis (tick labels + axis label)
const INK = "#333";        // panel letters, rules, frames
const NULL = GRAY.gray;    // the no-epistasis line, the slice's unobserved combinations
const HELDOUT = YELLOW;
const GAMMA_MAX = 5;       // γ color scale clamps at ±5
const MORPH_MS = 750;

const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));
const pct = (x) => `${(100 * x).toFixed(0)}%`;
// deterministic jitter in [-1, 1) from an integer
const jitter = (i) => { let h = (i + 0x9e3779b9) | 0; h = Math.imul(h ^ (h >>> 16), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35); return ((h ^ (h >>> 16)) >>> 0) / 2 ** 31 - 1; };

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 280);
    const caseOf = (c) => {
        if (c == null) return data.default_case ?? 0;
        const i = typeof c === "number" ? c : data.cases.findIndex((d) => d.id === c || String(data.cases.indexOf(d)) === String(c));
        return Math.min(Math.max(0, i < 0 ? 0 : i), data.cases.length - 1);
    };
    let caseIdx = caseOf(opts.case);
    let seqSpace = opts.space === "sequence";
    let walk = opts.walk === true || opts.walk === "true";

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    const bg = backdrop(container);
    let lastWidth = 0;

    function measureWidth() {
        const cs = getComputedStyle(container);
        const pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
        const w = opts.width ?? Math.floor((container.getBoundingClientRect().width || container.clientWidth) - pad);
        return Math.max(MIN_PANEL, w || 900);
    }

    const base = (width, over = {}) => ({
        style: { fontSize: axisFont, background: "transparent" },
        width, height: panelHeight,
        marginTop: 12, marginLeft: 52, marginBottom: MARGIN_BOTTOM, marginRight: 14,
        ...over,
    });
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    function cell(letter, controls, legendEl) {
        const c = document.createElement("div");
        Object.assign(c.style, { minWidth: 0 });
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline", flexWrap: "wrap",
            columnGap: "12px", rowGap: "2px", margin: "0 0 2px 2px", minHeight: "16px" });
        if (letter != null) {
            const lab = document.createElement("div");
            lab.textContent = letter;
            Object.assign(lab.style, { fontWeight: "700", fontSize: "14px", color: INK, flex: "0 0 auto" });
            head.append(lab);
        }
        for (const ctl of [controls].flat().filter(Boolean)) head.append(ctl);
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
        const el = buildLegend(scale, { orientation, fontSize: "11.5px", swatch: 10 });
        for (const s of series) {                      // line / ring swatches where the mark is not a filled area
            const sw = el.querySelector(`[data-variant="${s.key}"] span`);
            if (!sw) continue;
            if (s.shape === "line") Object.assign(sw.style, { height: "0", borderTop: `2px ${s.dash ? "dashed" : "solid"} ${s.color}`, background: "none", borderRadius: "0" });
            if (s.shape === "ring") Object.assign(sw.style, { background: "none", border: `1.5px solid ${s.color}`, borderRadius: "50%", boxSizing: "border-box" });
            if (s.shape === "dot") Object.assign(sw.style, { borderRadius: "50%" });
        }
        return el;
    }

    // An on/off switch, as in context-dependence (ink-filled with the knob right when on).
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

    const orders = colorScale(data.colors.order);
    const E = data.embedding;
    const F = Object.fromEntries(E.fields.map((f, i) => [f, i]));
    const nodes = E.nodes.map((r, i) => ({ i, x: r[F.x], y: r[F.y], xs: r[F.xs], ys: r[F.ys], group: E.groups[r[F.group]] ?? null,
        parent: r[F.parent], role: r[F.role], case: r[F.case], tip: r[F.tip] }));
    const drawn = nodes.filter((d) => d.role !== 2);          // sampled + case nodes; closure nodes only carry branches
    const segs = nodes.filter((d) => d.parent >= 0).map((d) => ({ a: nodes[d.parent], b: d }));
    const caseId = () => data.cases[caseIdx].id;

    // --- A: the tree in landscape space (or sequence space) ---
    // One equal px-per-unit domain holds both layouts, so the morph moves points without rescaling the axes.
    const extent = (pts) => {
        const ext = (v) => { const lo = Math.min(...v), hi = Math.max(...v), pad = 0.04 * (hi - lo); return [lo - pad, hi + pad]; };
        return { x: ext(pts.flatMap((d) => [d.x, d.xs])), y: ext(pts.flatMap((d) => [d.y, d.ys])) };
    };
    const TREE_EXT = extent(nodes);
    function equalDomains(e, aw, ah) {
        const k = Math.min(aw / (e.x[1] - e.x[0]), ah / (e.y[1] - e.y[0]));
        const grow = ([lo, hi], px) => { const spare = px / k - (hi - lo); return [lo - spare / 2, hi + spare / 2]; };
        return { x: grow(e.x, aw), y: grow(e.y, ah) };
    }
    let morph = null;                                          // the drawn A elements, for the space switch
    function plotTree(width, height = panelHeight) {
        const b = base(width, { height, marginLeft: 22, marginBottom: 26 });
        const aw = width - b.marginLeft - b.marginRight, ah = height - b.marginTop - b.marginBottom;
        const dom = equalDomains(TREE_EXT, aw, ah);
        const cid = data.cases[caseIdx] ? caseIdx : -1;
        const layer = (_index, s) => {
            const NS = "http://www.w3.org/2000/svg";
            const g = document.createElementNS(NS, "g");
            const kx = seqSpace ? "xs" : "x", ky = seqSpace ? "ys" : "y";
            const lines = [], dots = [];
            for (const { a, b: c } of segs) {
                const l = document.createElementNS(NS, "line");
                for (const [k, v] of [["x1", s.x(a[kx])], ["y1", s.y(a[ky])], ["x2", s.x(c[kx])], ["y2", s.y(c[ky])],
                    ["stroke", orders.color(c.group ?? "other")], ["stroke-width", "0.6"], ["stroke-opacity", "0.35"]]) l.setAttribute(k, v);
                g.append(l);
                lines.push({ el: l, a, b: c });
            }
            const order = [...drawn].sort((p, q) => (p.case === cid) - (q.case === cid));
            for (const d of order) {
                const on = d.case === cid;
                const el = document.createElementNS(NS, "circle");
                for (const [k, v] of [["cx", s.x(d[kx])], ["cy", s.y(d[ky])], ["r", on ? 2.6 : 1.5],
                    ["fill", orders.color(d.group ?? "other")], ["fill-opacity", on ? "1" : "0.65"],
                    ["stroke", on ? INK : "none"], ["stroke-width", on ? "1" : "0"]]) el.setAttribute(k, v);
                g.append(el);
                dots.push({ el, d });
            }
            morph = { lines, dots, sx: s.x, sy: s.y };
            return g;
        };
        const svg = Plot.plot({ ...b,
            x: ax({ label: null, domain: dom.x, ticks: [] }),
            y: ax({ label: null, domain: dom.y, ticks: [] }),
            marks: [Plot.frame({ stroke: GRAY.line }), layer],
        });
        svg.style.display = "block";
        const wrap = document.createElement("div");
        wrap.style.position = "relative";
        const tag = document.createElement("div");
        Object.assign(tag.style, { position: "absolute", left: `${b.marginLeft + 6}px`, bottom: `${b.marginBottom + 4}px`,
            fontSize: "11px", color: "#555", background: backdrop(container, 0.85), padding: "1px 4px", borderRadius: "3px" });
        const st = E.stats;
        const setTag = () => {
            tag.textContent = seqSpace
                ? `sequence space · order explains ${pct(st.order_r2_sequence)} of the spread`
                : `landscape space · order explains ${pct(st.order_r2_landscape)} · sequence distance ρ = ${st.spearman.toFixed(2)}`;
        };
        setTag();
        wrap.append(svg, tag);
        wrap._setTag = setTag;
        return wrap;
    }
    function morphTo(seq) {
        if (!morph) return;
        const kx = seq ? "xs" : "x", ky = seq ? "ys" : "y", { sx, sy } = morph;
        const t = d3.transition().duration(MORPH_MS).ease(d3.easeCubicInOut);
        for (const { el, a, b: c } of morph.lines) {
            d3.select(el).transition(t).attr("x1", sx(a[kx])).attr("y1", sy(a[ky])).attr("x2", sx(c[kx])).attr("y2", sy(c[ky]));
        }
        for (const { el, d } of morph.dots) d3.select(el).transition(t).attr("cx", sx(d[kx])).attr("cy", sy(d[ky]));
    }
    function controlsTree() {
        const sw = switchControl("Sequence space", seqSpace, () => {
            seqSpace = !seqSpace;
            sw.set(seqSpace);
            morphTo(seqSpace);
            treeSlot?.firstChild?._setTag?.();
        });
        return sw.el;
    }
    function legendTree() {
        return legend(orders.majorVariants.map((k) => ({ key: k, color: orders.color(k), label: orders.name(k), shape: "dot" })));
    }
    let treeSlot = null;

    // --- B: turnover of allowed mutations ---
    const T = data.turnover;
    function plotTurnover(width, height = panelHeight) {
        const all = T.all.filter((d) => d.median != null), held = T.held_out.filter((d) => d.median != null);
        const raw = T.cases[caseId()] ?? [];
        const byX = d3.rollups(raw, (v) => d3.median(v, (p) => p[1]), (p) => p[0]).sort((p, q) => p[0] - q[0])
            .map(([x, y]) => ({ x, y }));
        const xmax = Math.max(...all.map((d) => d.x), ...byX.map((d) => d.x), 40) * 1.15;
        // a log axis drawn as log2 positions with explicit labels (Plot's log axis blanks some tick labels)
        const L2 = (v) => Math.log2(v);
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "Residue differences from ancestor", domain: [L2(0.9), L2(xmax)],
                ticks: [0, 1, 2, 3, 4, 5, 6].filter((t) => 2 ** t < xmax), tickFormat: (t) => String(2 ** t) }),
            y: ax({ label: "Allowed mutations still allowed", domain: [0, 1.04], grid: true, tickFormat: (v) => `${Math.round(v * 100)}%` }),
            marks: [
                ...axisFrame(),
                Plot.ruleY([1], { stroke: NULL, strokeDasharray: "3,3" }),
                Plot.text([{ x: L2(0.95), y: 1 }], { x: "x", y: "y", text: () => "no epistasis", textAnchor: "start", dy: -7, fill: "#666", fontSize: 10.5 }),
                Plot.line(byX, { x: (d) => L2(d.x), y: "y", stroke: INK, strokeWidth: 1, strokeOpacity: 0.75, curve: "linear" }),
                Plot.areaY(all, { x: (d) => L2(d.x), y1: "lo", y2: "hi", fill: BLUE, fillOpacity: 0.18 }),
                Plot.line(all, { x: (d) => L2(d.x), y: "median", stroke: BLUE, strokeWidth: 2 }),
                Plot.dot(all, { x: (d) => L2(d.x), y: "median", fill: BLUE, r: 3,
                    title: (d) => `all tips, ${d.x} differences: ${pct(d.median)} [${pct(d.lo)}, ${pct(d.hi)}] (${d.tips} tips)` }),
                Plot.line(held, { x: (d) => L2(d.x), y: "median", stroke: HELDOUT, strokeWidth: 1.6, strokeDasharray: "5,3" }),
                Plot.dot(held, { x: (d) => L2(d.x), y: "median", stroke: HELDOUT, fill: bg, strokeWidth: 1.6, r: 3,
                    title: (d) => `held-out tips, ${d.x} differences: ${pct(d.median)} (${d.tips} tips)` }),
                ...(T.half_life ? [Plot.ruleX([L2(T.half_life)], { y1: 0, y2: 0.5, stroke: BLUE, strokeDasharray: "2,3", strokeOpacity: 0.8 }),
                    Plot.text([L2(T.half_life)], { x: (d) => d, y: 0.04, text: () => `half-life ${T.half_life.toFixed(0)}`, dx: -5, textAnchor: "end", fill: BLUE, fontSize: 10.5 })] : []),
            ],
        }));
        svg.style.display = "block";
        return svg;
    }
    function legendTurnover() {
        return legend([
            { key: "a", color: BLUE, label: "all tips", shape: "line" },
            { key: "h", color: HELDOUT, label: "held-out tips", shape: "line", dash: true },
            { key: "c", color: INK, label: "selected lineage", shape: "line" },
        ]);
    }

    // --- C: the clade slice ---
    const gammaColor = (m) => ({ type: "linear", domain: DIVERGING_BLUE_RED.map((_, k) => -m + (2 * m * k) / (DIVERGING_BLUE_RED.length - 1)),
        range: DIVERGING_BLUE_RED, interpolate: "lab", clamp: true });
    function plotSlice(width, height = panelHeight) {
        const S = data.slices[caseId()];
        const n = S.F.length;
        const obsSet = new Map(S.observed.map((o) => [o.g, o]));
        const pts = [];
        for (let g = 0; g < n; g++) {
            if (obsSet.has(g)) continue;
            pts.push(walk ? { x: S.xy[g][0], y: S.xy[g][1], f: S.F[g] } : { x: S.hd[g] + 0.34 * jitter(g), y: S.F[g], f: S.F[g] });
        }
        const at = (g) => (walk ? { x: S.xy[g][0], y: S.xy[g][1] } : { x: S.hd[g], y: S.F[g] });
        const obs = S.observed.map((o) => ({ ...at(o.g), ...o, f: S.F[o.g] }));
        const links = S.edges.map(([p, c]) => { const a = at(p), b = at(c); return { x1: a.x, y1: a.y, x2: b.x, y2: b.y }; });
        const name = (o) => o.names.length ? o.names.join(", ") + (o.tips > o.names.length ? ", …" : "") : "ancestors only";
        const vlab = (g) => {                                   // the genotype's residues at the variable columns
            let rest = g, out = [];
            const rad = S.residues.map((r) => r.length);
            for (let k = rad.length - 1; k >= 0; k--) { out.unshift(S.residues[k][rest % rad[k]]); rest = Math.floor(rest / rad[k]); }
            return out.join("");
        };
        const marks = walk ? [
            Plot.frame({ stroke: GRAY.line }),
            Plot.dot(pts, { x: "x", y: "y", r: 1.2, fill: "f", fillOpacity: 0.55 }),
            Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: INK, strokeWidth: 1, strokeOpacity: 0.8 }),
            Plot.dot(obs, { x: "x", y: "y", r: 3.6, fill: "f", stroke: INK, strokeWidth: 1.2,
                title: (o) => `${name(o)}\n${vlab(o.g)} · fitness ${fmt(o.f)} · ${o.tips} tips` }),
        ] : [
            ...axisFrame(),
            Plot.ruleY([0], { stroke: INK, strokeOpacity: 0.35 }),
            Plot.ruleY([data.allowed ?? -1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.8 }),
            Plot.dot(pts, { x: "x", y: "y", r: 1, fill: NULL, fillOpacity: 0.3 }),
            Plot.link(links, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: INK, strokeWidth: 1, strokeOpacity: 0.7 }),
            Plot.dot(obs, { x: "x", y: "y", r: (o) => 2.4 + Math.min(3, Math.sqrt(o.tips)), fill: BLUE, stroke: bg, strokeWidth: 0.8,
                title: (o) => `${name(o)}\n${vlab(o.g)} · fitness ${fmt(o.f)} · ${o.tips} tips` }),
        ];
        const fs = S.F.filter((v) => v != null);
        const lo = Math.min(...fs), hi = Math.max(...fs);
        const svg = Plot.plot(base(width, { height,
            ...(walk ? {
                marginLeft: 22, marginBottom: 26,
                x: ax({ label: null, ticks: [] }), y: ax({ label: null, ticks: [] }),
                color: gammaColor(8),
            } : {
                x: ax({ label: "Residue differences from clade ancestor", domain: [-0.6, S.residues.length + 0.6], ticks: d3.range(0, S.residues.length + 1, S.residues.length > 10 ? 2 : 1) }),
                y: ax({ label: "Fitness relative to clade ancestor", domain: [lo - 0.5, hi + 0.5], grid: true }),
            }),
            marks,
        }));
        svg.style.display = "block";
        return svg;
    }
    function controlsSlice() {
        const sel = document.createElement("select");
        sel.dataset.chrome = "control";
        Object.assign(sel.style, { font: "inherit", fontSize: "11.5px", padding: "0 2px", flex: "0 0 auto", maxWidth: "260px" });
        data.cases.forEach((c, i) => {
            const o = document.createElement("option");
            o.value = String(i);
            o.textContent = c.label;
            if (i === caseIdx) o.selected = true;
            sel.append(o);
        });
        sel.onchange = () => { caseIdx = Number(sel.value); draw(lastWidth); };
        const sw = switchControl("Walk layout", walk, () => {
            walk = !walk;
            sw.set(walk);
            sliceSlot?.replaceChildren(plotSlice(sliceWidth));
            sliceLegendSlot?.replaceChildren(legendSliceInner());
        });
        return [sel, sw.el];
    }
    function legendSliceInner() {
        return walk
            ? legend([{ key: "o", color: INK, label: "observed (ringed)", shape: "ring" }, { key: "l", color: INK, label: "tree branch", shape: "line" }])
            : legend([{ key: "c", color: NULL, label: "all combinations", shape: "dot" }, { key: "o", color: BLUE, label: "observed", shape: "dot" },
                { key: "b", color: INK, label: "drift barrier", shape: "line", dash: true }]);
    }
    let sliceLegendSlot = null, sliceSlot = null, sliceWidth = 0;
    function legendSlice() {
        const span = document.createElement("span");
        span.style.display = "flex";
        sliceLegendSlot = span;
        span.append(legendSliceInner());
        return span;
    }
    function sliceCaption() {
        const c = data.cases[caseIdx], S = data.slices[c.id].stats;
        const div = document.createElement("div");
        Object.assign(div.style, { fontSize: "11.5px", color: "#555", margin: "2px 2px 0 2px" });
        div.textContent = `${c.tips} tips · ${data.slices[c.id].residues.length} variable sites · ${S.genotypes.toLocaleString()} combinations · `
            + `${(100 * S.additive).toFixed(1)}% additive · ${pct(S.neutral_share)} within the drift barrier, ${S.neutral_components === 1 ? "one connected set" : `${S.neutral_components} sets`}`;
        return div;
    }

    // --- D: the lineage ---
    const RAMP_W = 44;
    function gammaRamp(scale, m, top, bottom) {
        const NS = "http://www.w3.org/2000/svg";
        const el = (tag, attrs, parent) => {
            const e = document.createElementNS(NS, tag);
            for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
            parent?.append(e);
            return e;
        };
        const svg = el("svg", { width: RAMP_W, height: bottom + 8, "font-size": "10.5px" });
        Object.assign(svg.style, { display: "block", flex: "0 0 auto", overflow: "visible" });
        const id = `nn-ramp-${Math.random().toString(36).slice(2, 9)}`;
        const grad = el("linearGradient", { id, x1: 0, y1: 0, x2: 0, y2: 1 }, el("defs", {}, svg));
        for (let k = 0; k <= 16; k++) el("stop", { offset: k / 16, "stop-color": scale.apply(m - (2 * m * k) / 16) }, grad);
        const x0 = 6, bw = 10, y = (v) => top + ((m - v) / (2 * m)) * (bottom - top);
        el("rect", { x: x0, y: top, width: bw, height: bottom - top, fill: `url(#${id})` }, svg);
        for (const v of [-m, -1, 0, m]) {
            el("line", { x1: x0 + bw, x2: x0 + bw + 3, y1: y(v), y2: y(v), stroke: INK }, svg);
            el("text", { x: x0 + bw + 5, y: y(v), dy: "0.32em", fill: INK }, svg).textContent = v < 0 ? `−${-v}` : `${v}`;
        }
        el("rect", { x: x0, y: bottom + 6 - 10, width: bw, height: 0, fill: "none" }, svg);
        el("text", { x: x0, y: top - 8, fill: INK, "font-weight": "600" }, svg).textContent = "γ";
        return svg;
    }
    function plotLineage(width, height = panelHeight) {
        const Lg = data.lineages[caseId()];
        const ncol = Lg.nodes.length, nrow = Lg.rows.length;
        // x is residue changes along the lineage: node t holds from its arrival until the next node's (the last node
        // gets one unit), so a long branch takes room and a run of unchanged nodes collapses
        const at = [0];
        for (let t = 1; t < ncol; t++) at.push(at[t - 1] + Lg.nodes[t].changes);
        const end = (t) => (t + 1 < ncol ? at[t + 1] : at[t] + 1);
        const total = end(ncol - 1);
        const cells = [], cur = [];
        Lg.cells.forEach((row, r) => row.forEach((v, t) => {
            if (end(t) <= at[t]) return;                       // a node with no changes before the next one
            if (v === "cur") cur.push({ x1: at[t], x2: end(t), r, t });
            else if (v != null) cells.push({ x1: at[t], x2: end(t), r, t, v });
        }));
        const STRIP = 54, left = 40;
        const heatH = Math.max(160, height - STRIP);
        const w = width - RAMP_W;
        const deltas = Lg.nodes.map((n, t) => ({ t, x1: t ? at[t - 1] : 0, x2: at[t], v: n.delta }))
            .filter((d) => d.v != null && d.x2 > d.x1);
        const dmax = Math.max(1, ...deltas.map((d) => Math.abs(d.v)));
        const strip = Plot.plot({
            style: { fontSize: axisFont, background: "transparent" }, width: w, height: STRIP,
            marginLeft: left, marginRight: 4, marginTop: 6, marginBottom: 6,
            x: { domain: [0, total], axis: null },
            y: ax({ label: null, domain: [-dmax, dmax], ticks: 2, tickFormat: (v) => (v === 0 ? "0" : fmt(v, 0)) }),
            marks: [
                Plot.ruleY([0], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.rectY(deltas, { x1: "x1", x2: "x2", y: "v", insetLeft: 0.5, insetRight: 0.5,
                    fill: (d) => (d.v >= 0 ? DIVERGING_BLUE_RED[7] : DIVERGING_BLUE_RED[1]),
                    title: (d) => `${Lg.nodes[d.t].name}: branch fitness change ${fmt(d.v)} (${Lg.nodes[d.t].changes} residue changes)` }),
            ],
        });
        strip.style.display = "block";
        const clade = Lg.nodes.map((n, t) => (n.in_clade ? t : null)).filter((t) => t != null);
        const heat = Plot.plot({
            style: { fontSize: axisFont, background: "transparent" }, width: w, height: heatH,
            marginLeft: left, marginRight: 4, marginTop: 12, marginBottom: MARGIN_BOTTOM,
            x: ax({ label: "Residue changes along the lineage, root → tip", domain: [0, total] }),
            y: ax({ label: "Mutations, by when allowed", domain: d3.range(nrow), ticks: [], padding: 0 }),
            color: gammaColor(GAMMA_MAX),
            marks: [
                Plot.rect(cells, { x1: "x1", x2: "x2", y: "r", fill: "v", inset: 0,
                    title: (d) => `${Lg.rows[d.r].col}→${Lg.rows[d.r].to} at ${Lg.nodes[d.t].name}: γ ${fmt(d.v)}` }),
                Plot.rect(cur, { x1: "x1", x2: "x2", y: "r", fill: GRAY.fill, inset: 0,
                    title: (d) => `${Lg.rows[d.r].col}${Lg.rows[d.r].to} carried at ${Lg.nodes[d.t].name}` }),
                ...(clade.length ? [Plot.ruleY([0], { x1: at[clade[0]], x2: total, dy: -6, stroke: INK, strokeWidth: 2.5 }),
                    Plot.text([at[clade[0]]], { x: (d) => d, y: 0, dy: -6, text: () => "clade", textAnchor: "end", dx: -4, fill: INK, fontSize: 10.5 })] : []),
            ],
        });
        heat.style.display = "block";
        const colWrap = document.createElement("div");
        colWrap.append(strip, heat);
        const wrap = document.createElement("div");
        Object.assign(wrap.style, { display: "flex", alignItems: "flex-start" });
        wrap.append(colWrap, gammaRamp(heat.scale("color"), GAMMA_MAX, STRIP + 12, STRIP + heatH - MARGIN_BOTTOM));
        return wrap;
    }
    function legendLineage() {
        return legend([{ key: "c", color: GRAY.fill, label: "residue carried" }]);
    }
    function lineageCaption() {
        const Lg = data.lineages[caseId()];
        const div = document.createElement("div");
        Object.assign(div.style, { fontSize: "11.5px", color: "#555", margin: "2px 2px 0 2px" });
        div.textContent = `${Lg.nodes.length} nodes · ${Lg.turnover_rows} mutations change allowed status (${Lg.rows.length} shown, by swing) · `
            + `${Lg.always_allowed} allowed throughout`;
        return div;
    }

    // Row groups (opts.panels): tree (A, B) and clade (C, D).
    const ROWS = [
        { group: "tree", panels: [
            { key: "tree", plot: plotTree, legend: legendTree, controls: controlsTree, weight: 1 },
            { key: "turnover", plot: plotTurnover, legend: legendTurnover, weight: 1 },
        ] },
        { group: "clade", panels: [
            { key: "slice", plot: plotSlice, legend: legendSlice, controls: controlsSlice, after: sliceCaption, weight: 1 },
            { key: "lineage", plot: plotLineage, legend: legendLineage, after: lineageCaption, weight: 1 },
        ] },
    ];
    const STEPS = parsePanelSteps(opts.panels, ROWS.map((r) => r.group));
    const SHOWN = ROWS.filter((r) => STEPS.union.includes(r.group));
    const lettered = STEPS.full || opts.letters === true || opts.letters === "true";
    const LETTER = {};
    SHOWN.flatMap((r) => r.panels.map((p) => p.key)).forEach((k, i) => { LETTER[k] = lettered ? String.fromCharCode(65 + i) : null; });
    let stepIdx = 0;
    let rowEls = [];

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        morph = null;
        const twoCol = totalWidth >= 2 * MIN_PANEL + GAP;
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
                if (p.key === "slice") { sliceSlot = c.slot; sliceWidth = width; }
                if (p.key === "tree") treeSlot = c.slot;
                c.slot.appendChild(p.plot(width));
                if (p.after) c.el.append(p.after());
                grid.append(c.el);
                return c;
            });
            stack.append(grid);
            return cells;
        });
        rowEls = rows.map((r, k) => ({ group: r.group, el: stack.children[k] }));
        root.appendChild(stack);
        if (twoCol) {
            for (const cells of cellRows) {                      // level plots within a row
                const h = Math.max(...cells.map((c) => c.head.offsetHeight));
                for (const c of cells) c.head.style.minHeight = `${h}px`;
            }
        }
        applyStep();
    }

    function applyStep() {
        const shown = STEPS.steps[stepIdx];
        for (const r of rowEls) r.el.style.visibility = shown.includes(r.group) ? "" : "hidden";
    }

    draw(measureWidth());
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
