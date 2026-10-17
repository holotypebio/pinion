// S9 recipe-sweep card curves: a 3×4 small-multiples grid of training-step line charts. Rows are three lever
// views (co-train mix λ at broad MLM · co-train mix λ at narrow MLM · broad-vs-narrow MLM at λ=0.5); columns
// are four metrics (train/held-out nonsyn info gain, train/held-out median DFE). Each panel draws one
// equal-weight line per lever level; y is shared per column (same metric, so comparable across levers); the
// two DFE columns keep γ=0 in view (its gridline is the reference). The grid is data-driven — it renders one row per lever
// present, so dropping/adding a lever needs no code change.
//
// data = {
//   dataset, anchor,
//   x: { key:"step", label, max, epochs, epoch_caption },
//   metrics: [{ key, label, split, zero }],                      // 4, in column order
//   levers:  [{ key, panel?, label, held, series:[{ key,label,color,anchor, step:[…], <metricKey>:[…] }] }],  // one per row
// }
// opts = { mode?: "inline"|"slide", width?, height?, panels? }
//   panels: rows to show, as steps (cf. zoetrope's report-card; ../lib/steps.js): a comma sequence of steps, each a
//   "+"-joined set of row names or "all". The data names its rows (each lever's `panel`, else its `key`; s9-sweep:
//   broad, narrow, compare), so the component hard-codes none. E.g. panels="broad,broad+narrow,all" builds up the
//   grid over three Reveal steps. The figure lays out every row any step uses and hides the others (keeping their
//   space), so its size holds across steps; the column headers stay put, and panel letters show only for the full
//   figure. Each column's y range is shared across the laid-out rows.
//
// Pure: no fetching, no ResizeObserver. The host owns data loading and resize.
// Returns { element, resize(width?, height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import * as d3 from "../lib/d3.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { parsePanelSteps } from "../lib/steps.js";

const INK = "#1a1a1a";
const MUTED = "#555";
const FRAME = "#333";
const GAP = 16;          // px between metric panels within a strip
const STRIP_GAP = 16;    // px between lever row-strips
const MIN_PANEL = 150;   // px below which the four metric columns stack
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX";

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "12px" : "10px";
    let panelHeight = opts.height ?? (mode === "slide" ? 180 : 155);

    const metrics = data.metrics;
    const nMetric = metrics.length;
    // Rows (opts.panels): named by the data, each lever's `panel` or else its `key`.
    const rowName = (lv) => String(lv.panel ?? lv.key).toLowerCase();
    const STEPS = parsePanelSteps(opts.panels, data.levers.map(rowName));
    const levers = data.levers.filter((lv) => STEPS.union.includes(rowName(lv)));   // the rows laid out
    let stepIdx = 0;
    let rowEls = [];

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: INK });
    container.appendChild(root);
    const bg = backdrop(container);                        // page color behind the figure (marker halos)
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.getBoundingClientRect().width || container.clientWidth);
        return Math.max(MIN_PANEL, w || 900);
    }

    // Shared y-domain for a metric (column) across every series in every laid-out lever (row), padded 8%;
    // DFE columns always include γ=0 so its gridline (the reference) is in view.
    function yDomain(metric) {
        let lo = Infinity, hi = -Infinity;
        for (const lv of levers) {
            for (const s of lv.series) {
                for (const v of s[metric.key]) {
                    if (v == null || !isFinite(v)) continue;
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            }
        }
        if (!isFinite(lo) || !isFinite(hi)) return undefined;
        if (metric.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
        const pad = (hi - lo || 1) * 0.08;
        return [lo - pad, hi + pad];
    }

    function seriesRows(lever, metric) {
        const out = [];
        for (const s of lever.series) {
            const ys = s[metric.key];
            for (let i = 0; i < s.step.length; i++) {
                const v = ys[i];
                if (v == null || !isFinite(v)) continue;
                out.push({ step: s.step[i], y: v, series: s.label });
            }
        }
        return out;
    }

    const xMax = data.x.max;
    const epochStep = data.x.epochs ? data.x.max / data.x.epochs : null;   // steps in one epoch (epoch=1 guide line)

    function panel(lever, metric, { width, letter, domain }) {
        const marks = [Plot.frame({ anchor: "left", stroke: FRAME }), Plot.frame({ anchor: "bottom", stroke: FRAME })];
        if (epochStep) marks.push(Plot.ruleX([epochStep], { stroke: "#ccc", strokeWidth: 1, strokeDasharray: "3,3" }));
        // Non-anchor levels first, the anchor last (drawn on top).
        const ordered = [...lever.series].sort((a, b) => (a.anchor === b.anchor ? 0 : a.anchor ? 1 : -1));
        for (const s of ordered) {
            const rows = [];
            for (let i = 0; i < s.step.length; i++) {
                const v = s[metric.key][i];
                if (v != null && isFinite(v)) rows.push({ step: s.step[i], y: v });
            }
            marks.push(Plot.line(rows, { x: "step", y: "y", stroke: s.color,
                strokeWidth: 1.8, strokeOpacity: 0.9 }));
        }
        // Primary (fig:s9) checkpoint: a dot on the primary arm's curve at its epoch-1 step, shown only in
        // the rows where that arm appears (the narrow λ-sweep and the broad-vs-narrow comparison).
        if (data.primary) {
            const ps = lever.series.find((s) => s.key === data.primary.arm);
            const pi = ps ? ps.step.indexOf(data.primary.step) : -1;
            const pv = pi >= 0 ? ps[metric.key][pi] : null;
            if (pv != null && isFinite(pv))
                marks.push(Plot.dot([{ step: ps.step[pi], y: pv }], { x: "step", y: "y",
                    fill: ps.color, stroke: bg, strokeWidth: 2, r: 4.5 }));
        }
        marks.push(Plot.tip(seriesRows(lever, metric), Plot.pointer({
            x: "step", y: "y",
            title: (d) => `${d.series}\nstep ${d.step.toLocaleString()}\n${metric.label} = ${d.y.toFixed(3)}`,
        })));

        const el = Plot.plot({
            style: { fontSize: axisFont, background: "transparent" },
            width,
            height: panelHeight,
            marginTop: 12,
            marginLeft: 52,                 // constant across every panel in a column -> plot areas stay aligned
            marginBottom: 26,
            marginRight: 10,
            // x ticks on every panel: endpoints plus the epoch=1 mark (0k / 10k / 20k), kept sparse for legibility.
            x: { type: "linear", domain: [0, xMax], ticks: epochStep ? [0, epochStep, xMax] : [0, xMax],
                 tickFormat: (t) => (t / 1000) + "k", label: null },
            // The measure (info gain / DFE) is the y-axis label; the train/held-out split is the column header.
            // labelOffset pulls the rotated label in toward the tick numbers (default leaves a wider gap).
            y: { label: metric.ylabel, labelAnchor: "center", labelArrow: "none", labelOffset: 38, grid: true, domain },
            marks,
        });
        el.style.overflow = "visible";
        el.style.position = "relative";
        el.addEventListener("pointerenter", () => { el.style.zIndex = "5"; });
        el.addEventListener("pointerleave", () => { el.style.zIndex = ""; });

        const wrap = document.createElement("div");
        Object.assign(wrap.style, { position: "relative", minWidth: "0" });
        wrap.append(el);
        if (letter != null) {                                       // subsets carry no panel letters
            const lab = document.createElement("div");
            lab.textContent = letter;
            Object.assign(lab.style, { position: "absolute", top: "0", left: "54px",
                fontWeight: "700", fontSize: "12px", color: INK, pointerEvents: "none", zIndex: "2" });
            wrap.append(lab);
        }
        return wrap;
    }

    // Column header: the train / held-out split, centered over the plot area (offset by the panel's left margin).
    function metricHeader(metric, width) {
        const h = document.createElement("div");
        h.textContent = metric.col;
        Object.assign(h.style, { width: `${width}px`, boxSizing: "border-box", paddingLeft: "52px",
            textAlign: "center", fontWeight: "600", fontSize: "12px", color: INK, margin: "0 0 2px",
            lineHeight: "1.25" });
        return h;
    }

    // Row-strip header: the lever name + held-fixed caption, then its legend pulled right. The header is sized
    // to the panel strip (not the container) and wraps, so the right-aligned legend lines up with the panels'
    // right edge and never runs off into the fixed-width static capture.
    function leverHeader(lever, stripWidth) {
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline", flexWrap: "wrap",
            columnGap: "14px", rowGap: "2px", width: `${stripWidth}px`, boxSizing: "border-box",
            paddingRight: "6px", margin: "2px 0 3px 2px", borderTop: "1px solid #eee", paddingTop: "5px" });
        const title = document.createElement("div");
        title.textContent = lever.label;
        Object.assign(title.style, { fontWeight: "700", fontSize: "13px", color: INK, flex: "0 0 auto" });
        let held = null;
        if (lever.held) {                                    // omit the "held:" caption when a lever has none
            held = document.createElement("div");
            held.textContent = "held: " + lever.held;
            Object.assign(held.style, { fontSize: "10.5px", color: MUTED, flex: "0 0 auto" });
        }
        const legSeries = lever.series.map((s) => ({ key: s.key, label: s.label, color: s.color }));
        const color = {}, name = {};
        for (const s of legSeries) { color[s.key] = s.color; name[s.key] = s.label; }
        const legend = buildLegend({ majorVariants: legSeries.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] },
            { orientation: "horizontal", fontSize: "11px", swatch: 9 });
        // Pull the legend to the right; it wraps within the header (flex-wrap) so it never overflows/clips.
        Object.assign(legend.style, { marginLeft: "auto", flex: "0 1 auto", minWidth: "0", justifyContent: "flex-end" });
        head.append(...[title, held, legend].filter(Boolean));
        return head;
    }

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        const sideBySide = totalWidth >= nMetric * MIN_PANEL + (nMetric - 1) * GAP;
        const panelWidth = sideBySide
            ? Math.floor((totalWidth - (nMetric - 1) * GAP) / nMetric)
            : Math.max(MIN_PANEL, Math.floor(totalWidth));
        // Actual width the panel strip occupies — the header and metric-header row align to THIS, not the container.
        const stripWidth = sideBySide ? nMetric * panelWidth + (nMetric - 1) * GAP : panelWidth;

        const domains = metrics.map((m) => yDomain(m));

        rowEls = [];
        levers.forEach((lever, row) => {
            const head = leverHeader(lever, stripWidth);
            root.appendChild(head);

            // Metric column headers appear once, above the first strip's panels (they align with every strip).
            if (row === 0 && sideBySide) {
                const hdr = document.createElement("div");
                Object.assign(hdr.style, { display: "flex", gap: `${GAP}px`, alignItems: "end" });
                metrics.forEach((m) => hdr.appendChild(metricHeader(m, panelWidth)));
                root.appendChild(hdr);
            }

            const stripEl = document.createElement("div");
            Object.assign(stripEl.style, { display: "flex", flexDirection: sideBySide ? "row" : "column",
                gap: `${GAP}px`, alignItems: "flex-start", flexWrap: "nowrap",
                marginBottom: `${STRIP_GAP}px` });
            metrics.forEach((metric, col) => {
                const letter = STEPS.full ? LETTERS[row * nMetric + col] : null;
                // When stacked (narrow), prefix each panel with its metric name since there's no header row.
                if (!sideBySide) stripEl.appendChild(metricHeader(metric, panelWidth));
                stripEl.appendChild(panel(lever, metric, { width: panelWidth, letter, domain: domains[col] }));
            });
            root.appendChild(stripEl);
            // The step toggles a row's header and strip; the column headers above the first row stay visible.
            rowEls.push({ name: rowName(lever), els: [head, stripEl] });
        });

        const cap = document.createElement("div");
        Object.assign(cap.style, { fontSize: "11.5px", color: MUTED, textAlign: "center", margin: "2px 0 0" });
        cap.textContent = `${data.x.label} — ${data.x.epoch_caption}`;
        root.appendChild(cap);
        applyStep();
    }

    // Show the current step's rows; the rest keep their space (visibility), so the figure's size holds.
    function applyStep() {
        const shown = STEPS.steps[stepIdx];
        for (const r of rowEls) for (const el of r.els) el.style.visibility = shown.includes(r.name) ? "" : "hidden";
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
