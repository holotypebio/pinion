// S9 recipe-sweep card curves: a small-multiples grid of training-step line charts. Columns are the three lever
// experiments (co-train mix λ with the broad MLM corpus · with the narrow corpus · broad vs narrow corpus at
// λ=0.5); rows are metrics (by default train and held-out nonsyn info gain, then train and held-out median
// substitution γ; opts.metrics picks a subset). Each panel draws one equal-weight line per lever level; y is shared
// along a row (one metric, so the experiments compare side by side), the leftmost panel carrying the y label and a
// row label naming the split; γ rows keep γ=0 in view (its gridline is the reference). The grid is data-driven — one
// column per lever present, one row per metric shown — so dropping/adding either needs no code change. Below a
// minimum width the columns stack, each experiment with its metrics beneath it.
//
// data = {
//   dataset, anchor, primary?: { arm, step },
//   x: { key:"step", label, max, epochs, epoch_caption },
//   metrics: [{ key, split, ylabel, label, zero }],               // in row order; split names the row
//   levers:  [{ key, panel?, label, held, series:[{ key,label,color,anchor, step:[…], <metricKey>:[…] }] }],  // one per column
// }
// opts = { mode?: "inline"|"slide", width?, height?, panels?, metrics? }
//   metrics: the rows to show, a comma list of metric keys (e.g. "train_nonsyn_ig,test_nonsyn_ig"); default all.
//   panels: columns to show, as steps (cf. zoetrope's report-card; ../lib/steps.js): a comma sequence of steps, each
//   a "+"-joined set of column names or "all". The data names its columns (each lever's `panel`, else its `key`;
//   s9-sweep: broad, narrow, compare), so the component hard-codes none. E.g. panels="broad,broad+narrow,all"
//   builds up the grid over three Reveal steps. The figure lays out every column any step uses and hides the others
//   (keeping their space), so its size holds across steps; the row labels stay put, and the column letters (A, B, C)
//   show only for the full figure. Each row's y range is shared across the laid-out columns.
//
// Pure: no fetching, no ResizeObserver. The host owns data loading and resize.
// Returns { element, resize(width?, height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { parsePanelSteps } from "../lib/steps.js";

const INK = "#1a1a1a";
const MUTED = "#555";
const FRAME = "#333";
const GAP = 16;          // px between lever columns
const ROW_GAP = 6;       // px between metric rows
const ROW_LABEL = 18;    // px gutter for the rotated row labels (the split)
const ML_FIRST = 52;     // left margin of the leftmost panels: tick labels plus the y label
const ML_INNER = 34;     // left margin of the other panels: tick labels only (the row shares the leftmost's y label)
const MR = 10;
const MT = 12, MB = 26;  // panel top and bottom margins (the row label centres on the plot area between them)
const MIN_PLOT = 100;    // px of plot area below which the columns stack
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX";

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "12px" : "10px";
    let panelHeight = opts.height ?? (mode === "slide" ? 180 : 155);

    // Rows (opts.metrics): metric keys, in the order given; unknown keys are dropped.
    const wanted = opts.metrics ? String(opts.metrics).split(",").map((s) => s.trim()).filter(Boolean) : null;
    const picked = wanted ? wanted.map((k) => data.metrics.find((m) => m.key === k)).filter(Boolean) : [];
    const metrics = picked.length ? picked : data.metrics;
    // Columns (opts.panels): named by the data, each lever's `panel` or else its `key`.
    const colName = (lv) => String(lv.panel ?? lv.key).toLowerCase();
    const STEPS = parsePanelSteps(opts.panels, data.levers.map(colName));
    const levers = data.levers.filter((lv) => STEPS.union.includes(colName(lv)));   // the columns laid out
    let stepIdx = 0;
    let colEls = [];

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: INK });
    container.appendChild(root);
    const bg = backdrop(container);                        // page color behind the figure (marker halos)
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.getBoundingClientRect().width || container.clientWidth);
        return Math.max(ML_FIRST + MIN_PLOT + MR, w || 900);
    }

    // Shared y-domain for a metric (row) across every series in every laid-out lever (column), padded 8%;
    // γ rows always include γ=0 so its gridline (the reference) is in view.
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

    // One panel. `first`: the leftmost of its row (or a stacked panel), which carries the y label.
    function panel(lever, metric, { width, domain, first }) {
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
        // the columns where that arm appears (the narrow λ-sweep and the broad-vs-narrow comparison).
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
            marginTop: MT,
            marginLeft: first ? ML_FIRST : ML_INNER,
            marginBottom: MB,
            marginRight: MR,
            // x ticks on every panel: endpoints plus the epoch=1 mark (0k / 10k / 20k), kept sparse for legibility.
            x: { type: "linear", domain: [0, xMax], ticks: epochStep ? [0, epochStep, xMax] : [0, xMax],
                 tickFormat: (t) => (t / 1000) + "k", label: null },
            // The measure is the y label, on the row's leftmost panel only; the split is the row label beside it.
            // labelOffset pulls the rotated label in toward the tick numbers (default leaves a wider gap).
            y: { label: first ? metric.ylabel : null, labelAnchor: "center", labelArrow: "none", labelOffset: 38,
                 grid: true, domain },
            marks,
        });
        el.style.overflow = "visible";
        el.style.position = "relative";
        el.addEventListener("pointerenter", () => { el.style.zIndex = "5"; });
        el.addEventListener("pointerleave", () => { el.style.zIndex = ""; });

        const wrap = document.createElement("div");
        Object.assign(wrap.style, { position: "relative", minWidth: "0" });
        wrap.append(el);
        return wrap;
    }

    // Row label: the split (train / held-out clade), rotated and centred on the plot area beside the y label.
    function rowLabel(metric) {
        const cell = document.createElement("div");
        Object.assign(cell.style, { display: "flex", alignItems: "center", justifyContent: "center",
            height: `${panelHeight}px`, boxSizing: "border-box", paddingTop: `${MT}px`, paddingBottom: `${MB}px` });
        const t = document.createElement("div");
        t.textContent = metric.split;
        Object.assign(t.style, { writingMode: "vertical-rl", transform: "rotate(180deg)", whiteSpace: "nowrap",
            fontWeight: "600", fontSize: "12px", color: INK, lineHeight: "1" });
        cell.append(t);
        return cell;
    }

    // Column header: the letter and the experiment's name, its held-fixed caption, then its legend on the line
    // below; inset by the panel's left margin so it sits over the plot area.
    function leverHeader(lever, letter, inset) {
        const head = document.createElement("div");
        Object.assign(head.style, { boxSizing: "border-box", paddingLeft: `${inset}px`, margin: "0 0 2px",
            minWidth: "0" });
        const line = document.createElement("div");
        Object.assign(line.style, { display: "flex", alignItems: "baseline", flexWrap: "wrap", columnGap: "8px",
            rowGap: "2px", margin: "0 0 4px" });
        if (letter != null) {                                // subsets carry no letters
            const lab = document.createElement("div");
            lab.textContent = letter;
            Object.assign(lab.style, { fontWeight: "700", fontSize: "14px", color: INK, flex: "0 0 auto" });
            line.append(lab);
        }
        const title = document.createElement("div");
        title.textContent = lever.label;
        Object.assign(title.style, { fontWeight: "700", fontSize: "13px", color: INK, flex: "0 1 auto" });
        line.append(title);
        if (lever.held) {                                    // omit the "held:" caption when a lever has none
            const held = document.createElement("div");
            held.textContent = "held: " + lever.held;
            Object.assign(held.style, { fontSize: "10.5px", color: MUTED, flex: "0 0 auto" });
            line.append(held);
        }
        const legSeries = lever.series.map((s) => ({ key: s.key, label: s.label, color: s.color }));
        const color = {}, name = {};
        for (const s of legSeries) { color[s.key] = s.color; name[s.key] = s.label; }
        const legend = buildLegend({ majorVariants: legSeries.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] },
            { orientation: "horizontal", fontSize: "11px", swatch: 9 });
        head.append(line, legend);
        return head;
    }

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        const nCol = levers.length;
        const domains = metrics.map((m) => yDomain(m));
        const letterOf = (c) => (STEPS.full ? LETTERS[c] : null);
        colEls = levers.map((lv) => ({ name: colName(lv), els: [] }));

        // Equal plot areas: the leftmost column is wider by its y label's margin.
        const margins = levers.map((_, c) => (c === 0 ? ML_FIRST : ML_INNER) + MR);
        const plotW = Math.floor((totalWidth - ROW_LABEL - nCol * GAP - margins.reduce((a, b) => a + b, 0)) / nCol);
        const sideBySide = plotW >= MIN_PLOT;

        if (sideBySide) {
            const widths = margins.map((m) => plotW + m);
            const grid = document.createElement("div");
            Object.assign(grid.style, { display: "grid", columnGap: `${GAP}px`, rowGap: `${ROW_GAP}px`,
                gridTemplateColumns: `${ROW_LABEL}px ${widths.map((w) => `${w}px`).join(" ")}`, alignItems: "end" });
            grid.append(document.createElement("div"));          // the corner over the row labels
            levers.forEach((lv, c) => {
                const head = leverHeader(lv, letterOf(c), c === 0 ? ML_FIRST : ML_INNER);
                grid.append(head);
                colEls[c].els.push(head);
            });
            metrics.forEach((metric, r) => {
                grid.append(rowLabel(metric));
                levers.forEach((lv, c) => {
                    const p = panel(lv, metric, { width: widths[c], domain: domains[r], first: c === 0 });
                    grid.append(p);
                    colEls[c].els.push(p);
                });
            });
            root.append(grid);
        } else {
            // Narrow: each experiment in turn, its metrics stacked beneath it, each panel labelled with its split.
            const width = Math.max(ML_FIRST + MIN_PLOT + MR, Math.floor(totalWidth));
            levers.forEach((lv, c) => {
                const block = document.createElement("div");
                Object.assign(block.style, { margin: "0 0 12px" });
                block.append(leverHeader(lv, letterOf(c), ML_FIRST));
                metrics.forEach((metric, r) => {
                    const lab = document.createElement("div");
                    lab.textContent = metric.split;
                    Object.assign(lab.style, { paddingLeft: `${ML_FIRST}px`, fontWeight: "600", fontSize: "12px",
                        color: INK, margin: "4px 0 0" });
                    block.append(lab, panel(lv, metric, { width, domain: domains[r], first: true }));
                });
                root.append(block);
                colEls[c].els.push(block);
            });
        }

        const cap = document.createElement("div");
        Object.assign(cap.style, { fontSize: "11.5px", color: MUTED, textAlign: "center", margin: "4px 0 0" });
        cap.textContent = `${data.x.label} — ${data.x.epoch_caption}`;
        root.appendChild(cap);
        applyStep();
    }

    // Show the current step's columns; the rest keep their space (visibility), so the figure's size holds.
    function applyStep() {
        const shown = STEPS.steps[stepIdx];
        for (const c of colEls) for (const el of c.els) el.style.visibility = shown.includes(c.name) ? "" : "hidden";
    }

    draw(measureWidth());
    requestAnimationFrame(() => { const w = measureWidth(); if (w !== lastWidth) draw(w); });

    return {
        element: root,
        resize(width, newHeight) {
            if (newHeight) panelHeight = newHeight;
            draw(width ? Math.max(ML_FIRST + MIN_PLOT + MR, Math.floor(width)) : measureWidth());
        },
        stepCount: STEPS.steps.length,
        setStep(i) {
            stepIdx = Math.max(0, Math.min(STEPS.steps.length - 1, i | 0));
            applyStep();
        },
        destroy() { root.remove(); },
    };
}
