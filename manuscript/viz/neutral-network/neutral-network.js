// Neutral-network figure: what one fixation does to the S9 fitness landscape, distilled from the neutral-network seam by
// scripts/build_neutral_network_figure.py (notes/2026-11-08-s9-neutral-network-fixations-spec.md). A fixation is a
// single-substitution branch of the Actinomycetota tree; at the sites it leaves unchanged, a mutation is allowed when
// γ > −1, closed when allowed before the fixation and not after, opened the reverse. One row of three panels:
//   A closings and openings   the share of fixations that close (and that open) k mutations, k = 0 to 8+: two
//                             histogram lines, which coincide if closing and opening balance, over a dashed geometric
//                             distribution with their average mean (a Poisson underfits the zeros and the tail)
//   B where effects land      mean number of mutations closed or opened at the k-th nearest unchanged site, ranked
//                             by 3D distance within S9 (8FR8) and by sequence distance, against sites ranked by
//                             distance to a random other site
//   C by the fixation's effect net mutations opened per fixation (opened − closed) in a window of width 1 sliding along
//                             the fixation's own fitness effect (its γ in the parent), centers from −3 to +3, with a 95%
//                             family-bootstrap band (paired, so between-family variation in overall turnover cancels);
//                             shaded teal where fixations open more than they close, mauve where they close more;
//                             dotted lines at ±1 mark near neutrality
//
// A Measure toggle (above the panels; stripped from the static export) switches all three panels between the open /
// closed counts (the default) and the continuous view: each fixation's mean change in γ over every mutation at the
// sites it leaves unchanged. A becomes the distribution of that mean across fixations, C its mean in the sliding window,
// and B the mean shift in fitness effects at the k-th nearest site (RMS Δγ over the site's alternatives).
//
// data = { dataset, label, primary, allowed, a, b, c }
// opts = { mode?: "inline"|"slide", width?, height?, measure?: "counts"|"gamma", panels?, letters? }
//   panels: one row group, `fixations` (A–C). letters: true (or "true") letters a subset too.
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { BLUE, CLOSED as CLOSED_FILL, GRAY, OPENED as OPENED_FILL, strokeOf } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";

const GAP = 22;            // px between panels
const MIN_PANEL = 220;     // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42;  // px under a panel's x axis (tick labels + axis label)
const INK = "#333";        // panel letters, rules, frames
const NULL = GRAY.gray;    // the random-site null
// the palette's opened / closed roles, as their stroke companions (lines and small marks need >= 3:1 on paper)
const OPENED = strokeOf(OPENED_FILL);
const CLOSED = strokeOf(CLOSED_FILL);

const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 270);
    let measure = opts.measure === "gamma" ? "gamma" : "counts";
    const MEASURES = [{ key: "counts", label: "Open / closed" }, { key: "gamma", label: "Mean γ" }];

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
        marginTop: 12, marginLeft: 48, marginBottom: MARGIN_BOTTOM, marginRight: 10,
        ...over,
    });
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    function cell(letter, legendEl) {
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
        if (legendEl) {
            Object.assign(legendEl.style, { flex: "1 1 0%", minWidth: "0", justifyContent: "flex-end" });
            head.append(legendEl);
        }
        const slot = document.createElement("div");
        slot.style.overflow = "visible";
        c.append(head, slot);
        return { el: c, head, slot };
    }

    function legend(series) {
        const color = {}, name = {};
        for (const s of series) { color[s.key] = s.color; name[s.key] = s.label; }
        const scale = { majorVariants: series.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] };
        const el = buildLegend(scale, { orientation: "horizontal", fontSize: "11.5px", swatch: 10 });
        for (const s of series) {
            const sw = el.querySelector(`[data-variant="${s.key}"] span`);
            if (sw && s.shape === "line") {
                Object.assign(sw.style, { height: "0", borderTop: `2px ${s.dash ? "dashed" : "solid"} ${s.color}`,
                    background: "none", borderRadius: "0" });
            }
            if (sw && s.shape === "dot") Object.assign(sw.style, { borderRadius: "50%" });
        }
        return el;
    }

    // --- A: closings and openings per fixation ---
    const A = data.a;
    const signed = (v, d) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
    function plotHist(width, height = panelHeight) {
        return measure === "gamma" ? plotMeanGammaHist(width, height) : plotCountHist(width, height);
    }
    // the continuous view: each fixation's mean change in γ over every mutation at its unchanged sites
    function plotMeanGammaHist(width, height) {
        const M = A.mean_gamma;
        const bars = M.share.map((y, i) => ({ x1: M.edges[i], x2: M.edges[i + 1], y }));
        const lo = M.edges[0], hi = M.edges[M.edges.length - 1];
        const svg = Plot.plot(base(width, { height, marginLeft: 58,
            x: ax({ label: "Mean change in γ per fixation", domain: [lo, hi], ticks: [-0.2, -0.1, 0, 0.1, 0.2],
                tickFormat: (v) => (v === 0 ? "0" : signed(v, 1)) }),
            y: ax({ label: "Share of fixations", grid: true, tickFormat: (v) => pct(v) }),
            marks: [
                ...axisFrame(),
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", insetLeft: 0.5, insetRight: 0.5,
                    fill: (d) => (d.x1 >= 0 ? OPENED_FILL : CLOSED_FILL), fillOpacity: 0.85,
                    title: (d) => `${pct(d.y, 1)} of fixations shift mean γ by ${signed(d.x1, 3)} to ${signed(d.x2, 3)}` }),
                Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.6 }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function plotCountHist(width, height) {
        const K = A.hist.closed.length - 1;
        const lab = (k) => (k === K ? `${K}+` : String(k));
        const pts = (key) => A.hist[key].map((y, k) => ({ k, y, key }));
        const cl = pts("closed"), op = pts("opened");
        const geo = A.geometric.map((y, k) => ({ k, y }));
        const ymax = Math.max(...cl.map((d) => d.y), ...op.map((d) => d.y), ...geo.map((d) => d.y)) * 1.08;
        const svg = Plot.plot(base(width, { height, marginLeft: 58,
            x: ax({ label: "Mutations closed or opened", domain: [-0.4, K + 0.4], ticks: [0, 2, 4, 6, K], tickFormat: lab }),
            y: ax({ label: "Share of fixations", domain: [0, ymax], grid: true, tickFormat: (v) => pct(v) }),
            marks: [
                ...axisFrame(),
                Plot.line(geo, { x: "k", y: "y", stroke: NULL, strokeWidth: 1.6, strokeDasharray: "4,3",
                    title: (d) => `geometric, mean ${A.pooled_mean.toFixed(2)}: ${pct(d.y, 1)} at ${lab(d.k)}` }),
                Plot.line(cl, { x: "k", y: "y", stroke: CLOSED, strokeWidth: 1.8, dx: -2 }),
                Plot.line(op, { x: "k", y: "y", stroke: OPENED, strokeWidth: 1.8, dx: 2 }),
                Plot.dot(cl, { x: "k", y: "y", fill: CLOSED, r: 3, dx: -2,
                    title: (d) => `${pct(d.y, 1)} of fixations close ${lab(d.k)}` }),
                Plot.dot(op, { x: "k", y: "y", fill: OPENED, r: 3, dx: 2,
                    title: (d) => `${pct(d.y, 1)} of fixations open ${lab(d.k)}` }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function captionHist() {
        const div = document.createElement("div");
        Object.assign(div.style, { fontSize: "11px", color: "#555", margin: "2px 2px 0 2px", lineHeight: "1.35" });
        const M = A.mean_gamma;
        div.textContent = measure === "gamma"
            ? `${A.fixations.toLocaleString()} fixations, ~${Number(M.mutations).toLocaleString()} mutations each · mean `
              + `${signed(M.mean[0], 3)} [${signed(M.mean[1], 3)}, ${signed(M.mean[2], 3)}] · ${pct(M.share_positive)} raise it`
            : `${A.fixations.toLocaleString()} fixations, ~${A.allowed_set.toFixed(0)} allowed mutations `
              + `before each · ${pct(A.no_change)} close and open none`;
        return div;
    }
    function legendHist() {                                // means in the labels, as the fitness-effects figure does
        if (measure === "gamma") {
            return legend([{ key: "u", color: OPENED_FILL, label: "γ rose" }, { key: "d", color: CLOSED_FILL, label: "γ fell" }]);
        }
        return legend([
            { key: "c", color: CLOSED, label: `closed (mean ${A.closed[0].toFixed(2)})`, shape: "line" },
            { key: "o", color: OPENED, label: `opened (mean ${A.opened[0].toFixed(2)})`, shape: "line" },
            { key: "g", color: NULL, label: "geometric", shape: "line", dash: true },
        ]);
    }

    // --- B: where a fixation's effects land: flips (closed or opened) per site, or the shift in γ ---
    const B = data.b;
    function plotRanks(width, height = panelHeight) {
        const gamma = measure === "gamma";
        const V = gamma ? B.shift : B.flips;
        const pts = (key) => B.k.map((k, i) => ({ k, y: V.curves[key][i][0], lo: V.curves[key][i][1],
            hi: V.curves[key][i][2] }));
        const s3 = pts("structure"), sq = pts("sequence"), nl = pts("null");
        const dist = (key, i, unit) => {
            const v = B.median_distance[key][i];
            return v == null ? "" : ` (median ${key === "structure" ? v.toFixed(1) : v.toFixed(0)} ${unit})`;
        };
        const ymax = Math.max(...s3.map((d) => d.hi), ...sq.map((d) => d.hi)) * 1.08;
        const sh = V.shares;
        const note = [`${B.nearest} nearest carry ${pct(sh.structure[0])} (3D)`,
            `vs ${pct(sh.sequence[0])} (sequence), ${pct(sh.null[0])} (random)`];
        const what = gamma ? "" : " mutations closed or opened";
        const svg = Plot.plot(base(width, { height, marginLeft: 58,
            x: ax({ label: "Unchanged sites, nearest first", domain: [1, B.k.length], ticks: [1, 10, 20, 30] }),
            y: ax({ label: gamma ? "Shift in fitness effects (RMS Δγ)" : "Mutations closed or opened per site",
                domain: [0, ymax], grid: true, ticks: 5 }),
            marks: [
                ...axisFrame(),
                Plot.line(nl, { x: "k", y: "y", stroke: NULL, strokeWidth: 1.6, strokeDasharray: "2,3" }),
                Plot.areaY(s3, { x: "k", y1: "lo", y2: "hi", fill: BLUE, fillOpacity: 0.16 }),
                Plot.areaY(sq, { x: "k", y1: "lo", y2: "hi", fill: BLUE, fillOpacity: 0.08 }),
                Plot.line(sq, { x: "k", y: "y", stroke: BLUE, strokeWidth: 1.6, strokeDasharray: "5,3",
                    title: (d) => `${d.k}th nearest in sequence${dist("sequence", d.k - 1, "residues")}: ${d.y.toFixed(3)}${what}` }),
                Plot.line(s3, { x: "k", y: "y", stroke: BLUE, strokeWidth: 2,
                    title: (d) => `${d.k}th nearest in 3D${dist("structure", d.k - 1, "Å")}: ${d.y.toFixed(3)}${what}` }),
                // Plot's dy is a per-mark constant, not a channel: one text mark per line
                ...note.map((line, i) => Plot.text([line], { frameAnchor: "top-right", dy: 2 + 13 * i, dx: -2,
                    text: (d) => d, textAnchor: "end", fill: "#555", fontSize: 10.5, stroke: bg, strokeWidth: 3 })),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendRanks() {
        return legend([
            { key: "s", color: BLUE, label: "3D", shape: "line" },
            { key: "q", color: BLUE, label: "sequence", shape: "line", dash: true },
            { key: "n", color: NULL, label: "random site", shape: "line", dash: true },
        ]);
    }

    // --- C: by the fixation's own effect ---
    const Cc = data.c;
    function plotEffect(width, height = panelHeight) {
        const gamma = measure === "gamma";
        const key = gamma ? "mean_dgamma" : "net";
        const net = Cc.windows.map((w) => ({ x: w.x, y: w[key][0], lo: w[key][1], hi: w[key][2], n: w.fixations,
            op: w.opened[0], cl: w.closed[0] }));
        const xs = net.map((d) => d.x);
        const ext = Math.max(...net.map((d) => Math.max(Math.abs(d.lo), Math.abs(d.hi)))) * 1.08;
        const half = (Cc.width ?? 1) / 2;
        const tip = (d) => `fixation γ ${(d.x - half).toFixed(1)} to ${(d.x + half).toFixed(1)}: `
            + (gamma ? `mean change in γ ${signed(d.y, 3)} [${signed(d.lo, 3)}, ${signed(d.hi, 3)}]`
                : `net ${signed(d.y, 2)} [${d.lo.toFixed(2)}, ${d.hi.toFixed(2)}] (${d.op.toFixed(2)} opened, `
                  + `${d.cl.toFixed(2)} closed)`) + `, ${d.n} fixations`;
        const svg = Plot.plot(base(width, { height, marginLeft: 62,
            x: ax({ label: "Fitness effect of the fixation (γ)", domain: [Math.min(...xs), Math.max(...xs)],
                ticks: [-3, -2, -1, 0, 1, 2, 3], tickFormat: (v) => (v < 0 ? `−${-v}` : `${v}`) }),
            y: ax({ label: gamma ? "Mean change in γ" : "Net mutations opened per fixation",
                domain: [-ext, ext], grid: true, ticks: 5, tickFormat: (v) => (v === 0 ? "0" : signed(v, gamma ? 2 : 1)) }),
            marks: [
                ...axisFrame(),
                Plot.ruleX([-1, 1], { stroke: INK, strokeDasharray: "1,3", strokeOpacity: 0.7 }),
                Plot.areaY(net, { x: "x", y1: "lo", y2: "hi", fill: GRAY.gray, fillOpacity: 0.25 }),
                Plot.areaY(net, { x: "x", y1: 0, y2: (d) => Math.max(0, d.y), fill: OPENED_FILL, fillOpacity: 0.75 }),
                Plot.areaY(net, { x: "x", y1: (d) => Math.min(0, d.y), y2: 0, fill: CLOSED_FILL, fillOpacity: 0.55 }),
                Plot.ruleY([0], { stroke: INK, strokeOpacity: 0.6 }),
                Plot.line(net, { x: "x", y: "y", stroke: INK, strokeWidth: 1.6 }),
                Plot.dot(net, { x: "x", y: "y", r: 6, fill: "transparent", title: tip }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendNet() {
        return measure === "gamma"
            ? legend([{ key: "o", color: OPENED_FILL, label: "γ rose" }, { key: "c", color: CLOSED_FILL, label: "γ fell" }])
            : legend([{ key: "o", color: OPENED_FILL, label: "more opened" }, { key: "c", color: CLOSED_FILL, label: "more closed" }]);
    }

    // The Measure toggle, a segmented control pulled right above the panels as in the fitness-effects figure; its
    // role=radiogroup is the hook press uses to strip it from the static export (which shows the default, the counts).
    function measureToggle() {
        const bar = document.createElement("div");
        bar.setAttribute("role", "radiogroup");
        bar.setAttribute("aria-label", "Measure");
        Object.assign(bar.style, { display: "flex", alignItems: "center", justifyContent: "flex-end",
            gap: "8px", margin: "0 2px 10px 2px", font: "inherit", fontSize: "12px" });
        const lab = document.createElement("span");
        lab.textContent = "Measure:";
        Object.assign(lab.style, { color: INK, fontWeight: "600" });
        bar.append(lab);
        for (const v of MEASURES) {
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("role", "radio");
            b.dataset.chrome = "control";
            b.textContent = v.label;
            const on = v.key === measure;
            b.setAttribute("aria-checked", on ? "true" : "false");
            Object.assign(b.style, { font: "inherit", fontSize: "12px", padding: "3px 10px", cursor: "pointer",
                borderRadius: "5px", border: `1px solid ${on ? INK : "#cdd0d6"}`, background: on ? INK : bg,
                color: on ? "#fff" : "#444", fontWeight: on ? "600" : "400" });
            b.onclick = () => { if (measure !== v.key) { measure = v.key; draw(lastWidth); } };
            bar.append(b);
        }
        return bar;
    }

    // One row group (opts.panels): fixations (A–C).
    const ROWS = [
        { group: "fixations", panels: [
            { key: "hist", plot: plotHist, legend: legendHist, after: captionHist, weight: 1 },
            { key: "ranks", plot: plotRanks, legend: legendRanks, weight: 1 },
            { key: "effect", plot: plotEffect, legend: legendNet, weight: 1 },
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
        const fits = (n) => totalWidth >= n * MIN_PANEL + (n - 1) * GAP;
        const rows = SHOWN.flatMap((r) => (fits(r.panels.length) ? [{ group: r.group, panels: r.panels }]
            : r.panels.map((p) => ({ group: r.group, panels: [p] }))));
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
                const c = cell(LETTER[p.key], p.legend?.());
                c.slot.appendChild(p.plot(width));
                if (p.after) c.el.append(p.after());
                grid.append(c.el);
                return c;
            });
            stack.append(grid);
            return cells;
        });
        rowEls = rows.map((r, k) => ({ group: r.group, el: stack.children[k] }));
        root.appendChild(measureToggle());
        root.appendChild(stack);
        for (const cells of cellRows) {                          // level plots within a row
            const h = Math.max(...cells.map((c) => c.head.offsetHeight));
            for (const c of cells) c.head.style.minHeight = `${h}px`;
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
