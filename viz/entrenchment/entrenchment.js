// Entrenchment figure: what happens to a substitution after it fixes, distilled from an entrenchment seam by
// scripts/build_entrenchment_figure.py (rubisco: the model on the rbcL tree; trellis: the oracle and the model on
// lattice walks). Three panels in two rows (notes/2026-10-29-trellis-entrenchment.md):
//   row 1 — around a substitution
//     A rates around a substitution   the median change in rate since arrival, by amino-acid differences from the
//                                      moment of arrival: ancestors that still carry the old residue run left of 0
//                                      (the substitution itself, solid; the other alternatives, dashed),
//                                      descendants that keep the new residue run right (its reversion, solid;
//                                      onward changes, dashed)
//   row 2 — reversion
//     B reversion share               of the next changes at the site, the share that go back to the old residue,
//                                      by differences at that change: observed against the expectations with the
//                                      current background (solid) and with the background frozen at arrival (dashed)
//     C forward vs reverse            gamma of each substitution against gamma of its reversal right after it, as a
//                                      density; a fitness function puts every point on the line y = -x
//
// data = { dataset, label, n_sites, min_n, density, toggles:[{key, default, options:[{key,label}]}],
//          views:{ "<toggle values joined by |>": { around, share, asym, counts } } }
// opts = { mode?: "inline"|"slide", width?, height?, panels?, <toggle key>?: option key }
//   The print state is each toggle's default. panels: row groups as steps (../lib/steps.js): "around", "reversion".
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop } from "../lib/colors.js";
import { BLUE_RAMP, GRAY } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";

const GAP = 22;            // px between panels
const MIN_PANEL = 300;     // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42;  // px under a panel's x axis (tick labels + axis label)
const MARGIN_TOP = 44;     // px over a panel with the top (% of sites) axis
const INK = "#333";        // panel letters, rules, frames
const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));
const pct = (x) => (x === 0 ? "0%" : `${(100 * x).toFixed(x < 0.01 ? 1 : 0)}%`);

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 260);
    const state = {};
    for (const t of data.toggles ?? []) {
        state[t.key] = t.options.some((o) => o.key === opts[t.key]) ? opts[t.key] : t.default;
    }
    const view = () => data.views[(data.toggles ?? []).map((t) => state[t.key]).join("|")];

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
        marginTop: 12, marginLeft: 58, marginBottom: MARGIN_BOTTOM, marginRight: 14,
        ...over,
    });
    // House style (cf. context-dependence.js): no label arrows, centered axis labels, L-shaped spines drawn first.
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

    // A legend of line samples, swatches and dots: items {label, color, dash?, kind: "line"|"swatch"|"dot"}.
    function legend(items) {
        const div = document.createElement("div");
        Object.assign(div.style, { display: "flex", flexWrap: "wrap", gap: "3px 14px", alignItems: "center",
            fontSize: "11.5px", lineHeight: "1.3" });
        for (const it of items) {
            const item = document.createElement("span");
            Object.assign(item.style, { display: "inline-flex", alignItems: "center", gap: "5px", whiteSpace: "nowrap" });
            const ns = "http://www.w3.org/2000/svg";
            const svg = document.createElementNS(ns, "svg");
            svg.setAttribute("width", "20");
            svg.setAttribute("height", "10");
            if (it.kind === "swatch") {
                const r = document.createElementNS(ns, "rect");
                for (const [k, v] of Object.entries({ x: 5, y: 0, width: 10, height: 10, rx: 2, fill: it.color })) r.setAttribute(k, v);
                svg.append(r);
            } else {
                const l = document.createElementNS(ns, "line");
                for (const [k, v] of Object.entries({ x1: 1, x2: 19, y1: 5, y2: 5, stroke: it.color, "stroke-width": 2 })) l.setAttribute(k, v);
                if (it.dash) l.setAttribute("stroke-dasharray", it.dash);
                if (it.kind === "dot") l.setAttribute("stroke-opacity", "0.6");
                svg.append(l);
                if (it.kind === "dot") {
                    const c = document.createElementNS(ns, "circle");
                    for (const [k, v] of Object.entries({ cx: 10, cy: 5, r: 3.2, fill: it.color })) c.setAttribute(k, v);
                    svg.append(c);
                }
            }
            item.append(svg, document.createTextNode(it.label));
            div.append(item);
        }
        return div;
    }

    function segmented(options, value, onPick) {
        const bar = document.createElement("div");
        Object.assign(bar.style, { display: "flex", gap: "4px", flex: "0 0 auto" });
        for (const { key, label } of options) {
            const b = document.createElement("button");
            b.textContent = label;
            const on = key === value;
            b.dataset.chrome = "control";
            b.setAttribute("aria-pressed", on ? "true" : "false");
            Object.assign(b.style, { font: "inherit", fontSize: "11.5px", padding: "1px 8px", cursor: "pointer",
                borderRadius: "5px", border: `1px solid ${on ? INK : "#cdd0d6"}`, background: on ? INK : bg,
                color: on ? "#fff" : "#444", fontWeight: on ? "600" : "400" });
            b.onclick = () => onPick(key);
            bar.append(b);
        }
        return bar;
    }

    function controls() {
        if (!(data.toggles ?? []).length) return null;
        const wrap = document.createElement("div");
        Object.assign(wrap.style, { display: "flex", flexWrap: "wrap", gap: "4px 12px", flex: "0 0 auto" });
        for (const t of data.toggles) {
            wrap.append(segmented(t.options, state[t.key], (k) => { state[t.key] = k; draw(lastWidth); }));
        }
        return wrap;
    }

    // --- the divergence axis: symlog in amino-acid differences, powers of two, % of sites on top ---
    function kTicks(kmin, kmax) {
        const out = [0];
        for (let p = 1; p <= Math.max(Math.abs(kmin), Math.abs(kmax)) * 1.01; p *= 2) {
            if (p <= kmax * 1.01) out.push(p);
            if (-p >= kmin * 1.01) out.push(-p);
        }
        return out.sort((a, b) => a - b);
    }
    const kDomain = (ks) => {
        const lo = Math.min(0, ...ks), hi = Math.max(0, ...ks);
        const pad = (v) => (v === 0 ? 0 : v * 1.18);
        return [pad(lo), pad(hi)];
    };
    // Explicit axis marks (an explicit top axis would otherwise drop the implicit bottom one): differences below,
    // the same ticks as % of sites above.
    // Narrow panels keep every other power of two on the top axis.
    const kAxes = (ticks, label, signed, width) => [
        Plot.axisX({ anchor: "bottom", ticks, tickFormat: (k) => String(signed ? Math.abs(k) : k), label,
            labelArrow: "none", labelAnchor: "center" }),
        Plot.axisX({ anchor: "top", ticks: width < 600 ? ticks.filter((k) => k === 0 || Math.log2(Math.abs(k)) % 2 === 1) : ticks,
            tickFormat: (k) => pct(Math.abs(k) / data.n_sites),
            label: `% of the ${data.n_sites} ${data.dataset === "trellis" ? "other sites" : "sites"}`,
            labelArrow: "none", labelAnchor: "center", color: GRAY.muted, tickSize: 3 }),
    ];

    // --- A: rates around a substitution ---
    function plotAround(width, height = panelHeight) {
        const v = view().around;
        const ks = v.series.flatMap((s) => s.points.map((p) => p.k));
        const ticks = kTicks(Math.min(...ks), Math.max(...ks));
        const marks = [...axisFrame(), Plot.ruleY([0], { stroke: v.reference.color, strokeWidth: 1.2 }),
            Plot.ruleX([0], { stroke: GRAY.line, strokeWidth: 1 })];
        const ys = [0];
        for (const s of v.series) {
            const own = s.key.endsWith("_own");
            const d = s.points.map((p) => ({ ...p, side: p.k < 0 ? "ancestor" : "descendant" }));
            ys.push(...d.flatMap((p) => (own && p.lo != null ? [p.lo, p.hi] : [p.y])));
            if (own) {
                marks.push(Plot.areaY(d, { x: "k", y1: "lo", y2: "hi", fill: s.color, fillOpacity: 0.12, curve: "linear" }));
            }
            marks.push(Plot.line(d, { x: "k", y: "y", stroke: s.color, strokeWidth: own ? 2 : 1.6,
                strokeDasharray: s.dash ?? undefined }),
            Plot.dot(d.filter((p) => p.n != null), { x: "k", y: "y", fill: own ? s.color : bg, stroke: s.color,
                r: own ? 3 : 2.6,
                title: (p) => `${s.label}, ${own ? (p.k < 0 ? "the substitution" : "its reversion") : "other alternatives"}`
                    + ` at ${Math.abs(p.k).toFixed(1)} differences (${p.side}s): ${fmt(p.y)}`
                    + (p.lo != null ? ` [${fmt(p.lo)}, ${fmt(p.hi)}]` : "")
                    + (p.sd != null ? `, seed sd ${p.sd.toFixed(2)}` : "") + ` (n=${p.n.toLocaleString()})` }));
        }
        const lo = Math.min(...ys), hi = Math.max(...ys), padY = 0.06 * (hi - lo || 1);
        marks.push(...kAxes(ticks, width < 600 ? "← ancestors · differences · descendants →"
            : "← ancestors with the old residue · differences from arrival · descendants with the new residue →",
        true, width));
        return Plot.plot(base(width, {
            height, marginTop: MARGIN_TOP,
            x: { type: "symlog", constant: 1, domain: kDomain(ks) },
            y: ax({ label: "Change in rate since arrival (log)", grid: true, domain: [lo - padY, hi + padY] }),
            marks,
        }));
    }
    function legendAround() {
        const v = view().around;
        const seen = new Set(), items = [];
        for (const s of v.series) {
            if (seen.has(s.label)) continue;
            seen.add(s.label);
            items.push({ label: s.label, color: s.color, kind: "swatch" });
        }
        items.push({ label: "the substitution · its reversion", color: GRAY.muted, kind: "line" },
            { label: "other alternatives", color: GRAY.muted, dash: "5,3", kind: "line" },
            { label: v.reference.label, color: v.reference.color, kind: "line" });
        return legend(items);
    }

    // --- B: reversion share of the next change ---
    function plotShare(width, height = panelHeight) {
        const v = view().share;
        const ks = v.series.flatMap((s) => s.points.map((p) => p.k));
        const ticks = kTicks(0, Math.max(...ks));
        const marks = [...axisFrame()];
        const ys = [0];
        for (const s of v.series) {
            const d = s.points;
            if (s.mark === "points") {
                ys.push(...d.flatMap((p) => [p.lo ?? p.y, p.hi ?? p.y]));
                marks.push(Plot.ruleX(d, { x: "k", y1: "lo", y2: "hi", stroke: s.color, strokeWidth: 1.4 }),
                    Plot.dot(d, { x: "k", y: "y", fill: s.color, r: 3.4,
                        title: (p) => `${s.label}, ${p.bin} differences: ${p.y.toFixed(3)} [${p.lo?.toFixed(3)}, `
                            + `${p.hi?.toFixed(3)}] (n=${p.n.toLocaleString()} substitutions)` }));
            } else {
                ys.push(...d.map((p) => p.y));
                marks.push(Plot.line(d, { x: "k", y: "y", stroke: s.color, strokeWidth: 1.8,
                    strokeDasharray: s.dash ?? undefined,
                    title: (p) => `${s.label}, ${p.bin} differences: ${p.y.toFixed(3)}` }));
            }
        }
        marks.push(...kAxes(ticks, "Differences from arrival at the next change", false, width));
        return Plot.plot(base(width, {
            height, marginTop: MARGIN_TOP,
            x: { type: "symlog", constant: 1, domain: kDomain(ks) },
            y: ax({ label: "Share of next changes that revert", grid: true, domain: [0, Math.max(...ys) * 1.08] }),
            marks,
        }));
    }
    function legendShare() {
        return legend(view().share.series.map((s) => ({ label: s.label, color: s.color, dash: s.dash ?? undefined,
            kind: s.mark === "points" ? "dot" : "line" })));
    }

    // --- C: forward vs reverse gamma ---
    function plotAsym(width, height = panelHeight) {
        const a = view().asym;
        const E = a.edges, C = a.counts;
        const cells = [];
        let tot = 0;
        for (let i = 0; i < C.length; i++) for (let j = 0; j < C[i].length; j++) {
            if (C[i][j] > 0) { cells.push({ x1: E[i], x2: E[i + 1], y1: E[j], y2: E[j + 1], n: C[i][j] }); tot += C[i][j]; }
        }
        // view: the box holding 99% of the points (by marginal quantiles), square in gamma units
        const q = (vals, p) => { let c = 0; for (const [e, n] of vals) { c += n; if (c >= p * tot) return e; } return vals.at(-1)[0]; };
        const marg = (axis) => {
            const m = new Map();
            for (const c of cells) { const e = axis === "x" ? c.x1 : c.y1; m.set(e, (m.get(e) ?? 0) + c.n); }
            return [...m.entries()].sort((u, w) => u[0] - w[0]);
        };
        const step = E[1] - E[0];
        const mx = marg("x"), my = marg("y");
        const lo = Math.min(q(mx, 0.005), q(my, 0.005), 0) - step, hi = Math.max(q(mx, 0.995), q(my, 0.995), 0) + 2 * step;
        const marks = [
            ...axisFrame(),
            Plot.rect(cells, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "n", clip: true,
                title: (c) => `forward ${c.x1}…${c.x2}, reverse ${c.y1}…${c.y2}: ${c.n.toLocaleString()}` }),
            Plot.ruleX([0], { stroke: GRAY.line }), Plot.ruleY([0], { stroke: GRAY.line }),
            Plot.line([[lo, -lo], [hi, -hi]], { stroke: GRAY.ink, strokeWidth: 1.4, strokeDasharray: "5,3", clip: true }),
            Plot.text([`both > 0: ${pct(a.stats.frac_both_pos)}`], { frameAnchor: "top-right", dx: -6, dy: 4,
                fill: INK, fontSize: 11, stroke: bg, strokeWidth: 4, paintOrder: "stroke" }),
        ];
        return Plot.plot(base(width, {
            height, marginTop: 12,
            x: ax({ label: "γ of the substitution", domain: [lo, hi] }),
            y: ax({ label: "γ of its reversal", domain: [lo, hi] }),
            color: { type: "log", range: [BLUE_RAMP[7], BLUE_RAMP[0]], interpolate: "lab" },
            marks,
        }));
    }
    function legendAsym() {
        const a = view().asym;
        return legend([{ label: `${a.who} (density)`, color: BLUE_RAMP[3], kind: "swatch" },
            { label: a.line_label, color: GRAY.ink, dash: "5,3", kind: "line" }]);
    }
    function asymCaption() {
        const a = view().asym, s = a.stats;
        const div = document.createElement("div");
        Object.assign(div.style, { fontSize: "11.5px", color: "#555", margin: "2px 2px 0 2px" });
        div.textContent = `Model medians: forward ${fmt(s.forward_median)}, reverse ${fmt(s.reverse_median)}, `
            + `sum ${fmt(s.sum_median)} (n=${s.n.toLocaleString()}).`
            + (a.oracle ? ` Oracle: forward ${fmt(a.oracle.forward_median)}, reverse ${fmt(a.oracle.reverse_median)}.` : "");
        return div;
    }

    const ROWS = [
        { group: "around", panels: [{ key: "around", plot: plotAround, legend: legendAround, controls }] },
        { group: "reversion", panels: [
            { key: "share", plot: plotShare, legend: legendShare, weight: 3 },
            { key: "asym", plot: plotAsym, legend: legendAsym, after: asymCaption, weight: 2 },
        ] },
    ];
    const STEPS = parsePanelSteps(opts.panels, ROWS.map((r) => r.group));
    const SHOWN = ROWS.filter((r) => STEPS.union.includes(r.group));
    const LETTER = {};
    SHOWN.flatMap((r) => r.panels.map((p) => p.key))
        .forEach((k, i) => { LETTER[k] = STEPS.full ? String.fromCharCode(65 + i) : null; });
    let stepIdx = 0;
    let rowEls = [];

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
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
        if (twoCol) {
            for (const cells of cellRows) {               // equal header heights within a row: plots start level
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
