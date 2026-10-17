// Model-metrics small multiples: one panel per metric (information gain, recall at 10%, nonsyn
// Spearman) sharing an x-axis of report-card cells, a line per shown model family with
// ±sd-over-seeds error bars, and — on the ceiling metrics — the oracle ceiling as a dashed line.
// An arm toggle switches which rung is shown (train / held-out clade / trajectory / ligand); a
// family toggle collapses simple+complex into one "combined" curve (default) or splits them; a
// subset toggle shows the subset metrics (info gain, recall) over nonsynonymous fixations (scored
// within the nonsynonymous candidate pool) or over all fixations, as the S9 / rubisco panels do.
//
// The x-axis is generic: `data.x.kind === "ordinal"` (Experiment A's thinning levels) uses a
// point scale over `data.x.order`; a future `"linear"` figure (Experiment B's λ frontier) would use
// a numeric scale. So this one component serves the A/B/C metric figures via `?figure=`.
//
// data = {
//   figure, title, subtitle,
//   x: { kind:"ordinal", label, order:[levelKey...], labels:{levelKey->tick}, d:{levelKey->hamming} },
//   metrics: [{ key, label, dir:"up"|"down", ceiling:bool, subsets:bool }],
//   subsets?: ["nonsyn","all"], default_subset?,
//   families: ["all","simple","complex"], default_family, arms:[...], default_arm,
//   familyColors?: { all, simple, complex },   // hue = training objective, shade = family (builder-chosen)
//   ceilings: { metric: { subset: { family: { arm: number } } } },
//   records: [{ level, family, arm, metric, subset?, mean, sd, n_seeds }],   // subset only on subset metrics
// }
// opts = { mode?: "inline"|"slide", arm?, family?: "combined"|"split", subset?: "nonsyn"|"all", width?, height? }
//
// Pure: no fetching, no ResizeObserver. The host owns data loading and resize.
// Returns { element, resize(width?, height?), destroy() }.

import * as Plot from "../lib/plot.js";
import * as d3 from "../lib/d3.js";
import { buildLegend } from "../lib/colors.js";
import { BLUE_RAMP, GRAY, ROLE } from "../lib/palette.js";

// Fallback family colors when the data carries none (data.familyColors): the co-train hue, shaded by family.
const FAMILY_COLOR = { all: ROLE.primary, simple: BLUE_RAMP[6], complex: BLUE_RAMP[1] };
const FAMILY_NAME = { all: "combined", simple: "simple", complex: "complex" };
const SUBSET_LABEL = { nonsyn: "nonsyn", all: "all" };
const ARM_LABEL = {
    train: "train",
    clade: "held-out clade",
    trajectory: "held-out trajectory",
    ligand: "held-out ligand",
};
const GAP = 20;         // px between panels
const MIN_PANEL = 220;  // px below which panels stack one-per-row
const TRANSITION_MS = 500;  // toggle glide duration

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "14px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 320 : 280);
    let arm = data.arms.includes(opts.arm) ? opts.arm : (data.default_arm ?? data.arms[0]);
    let famMode = opts.family === "split" || opts.family === "by-family" ? "split"
        : opts.family === "combined" ? "combined"
        : (data.default_family === "all" ? "combined" : "split");
    const subsets = data.subsets ?? [];
    let subset = subsets.includes(opts.subset) ? opts.subset : (data.default_subset ?? subsets[0]);

    const ordinal = data.x.kind !== "linear";
    const series = data.series;                                 // {field, order, labels, colors} or undefined
    const seriesField = series?.field ?? "family";             // colored dimension: family (default) or model
    const famFilter = data.default_family ?? "all";            // pooled family shown when series isn't family
    const x = (d) => (ordinal ? d.level : d.x);
    const seriesKeys = () => (seriesField === "family"
        ? (famMode === "split" ? ["simple", "complex"] : ["all"])
        : series.order);
    const seriesColor = (k) => series?.colors?.[k] ?? data.familyColors?.[k] ?? FAMILY_COLOR[k] ?? GRAY.gray;
    const seriesName = (k) => series?.labels?.[k] ?? FAMILY_NAME[k] ?? k;

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.clientWidth);
        return Math.max(MIN_PANEL, w || 900);
    }

    // A record is shown when it is the current arm + metric, in the current subset (subset-free metrics carry
    // none), and — when the colored series is the model — in the pooled family.
    function shown(r, metricKey) {
        return r.arm === arm && r.metric === metricKey && (r.subset == null || r.subset === subset)
            && (seriesField === "family" || r.family === famFilter);
    }

    function recordsFor(metricKey, key) {
        return data.records.filter((r) => shown(r, metricKey) && r[seriesField] === key);
    }

    function xOptions() {
        return ordinal
            ? { type: "point", domain: data.x.order, tickFormat: (lv) => data.x.labels[lv] ?? lv,
                tickRotate: -40, label: null, grid: false }
            : { type: "linear", label: null, nice: true };
    }

    // y-axis scaled to the plotted points (mean ± sd), NOT the oracle ceiling — so the curve fills the panel.
    function yDomain(metric) {
        const keys = seriesKeys();
        const recs = data.records.filter((r) => shown(r, metric.key) && keys.includes(r[seriesField]));
        const lo = d3.min(recs, (r) => r.mean - r.sd);
        const hi = d3.max(recs, (r) => r.mean + r.sd);
        if (lo == null || hi == null) return undefined;
        const pad = (hi - lo || 1) * 0.08;
        return [lo - pad, hi + pad];
    }

    function panel(metric, width) {
        const dom = yDomain(metric);
        const marks = [
            Plot.frame({ anchor: "left", stroke: "#333" }),
            Plot.frame({ anchor: "bottom", stroke: "#333" }),
        ];
        // Draw the oracle ceiling only when it falls within the point-scaled view (off-scale by default).
        if (metric.ceiling) {
            const ceilFams = seriesField === "family" ? seriesKeys() : [famFilter];
            for (const f of ceilFams) {
                const c = data.ceilings?.[metric.key]?.[metric.subsets ? subset : "null"]?.[f]?.[arm];
                const col = seriesField === "family" ? seriesColor(f) : "#333";
                if (c != null && (!dom || c <= dom[1])) marks.push(Plot.ruleY([c], { stroke: col,
                    strokeOpacity: 0.45, strokeDasharray: "3,3" }));
            }
        }
        for (const k of seriesKeys()) {
            const recs = recordsFor(metric.key, k);
            marks.push(
                Plot.ruleX(recs, { x, y1: (d) => d.mean - d.sd, y2: (d) => d.mean + d.sd,
                                   stroke: seriesColor(k), strokeOpacity: 0.55, strokeWidth: 1 }),
                Plot.line(recs, { x, y: "mean", stroke: seriesColor(k), strokeWidth: 1.75, curve: "linear" }),
                Plot.dot(recs, { x, y: "mean", fill: seriesColor(k), stroke: "white", strokeWidth: 0.6, r: 3.4 }),
            );
        }
        const keys = seriesKeys();
        const tipRecs = data.records.filter((r) => shown(r, metric.key) && keys.includes(r[seriesField]));
        marks.push(Plot.tip(tipRecs, Plot.pointer({
            x, y: "mean",
            title: (d) => `${seriesName(d[seriesField])}\n` +
                `${ordinal ? (data.x.labels[d.level] ?? d.level) : d.x}\n` +
                `${metric.label}${d.subset ? ` (${SUBSET_LABEL[d.subset] ?? d.subset})` : ""} ` +
                `${d.mean.toFixed(3)} ± ${d.sd.toFixed(3)}\nn = ${d.n_seeds} seeds`,
        })));
        const arrow = metric.dir === "down" ? "  (↓ better)" : metric.dir === "up" ? "  (↑ better)" : "";
        const el = Plot.plot({
            style: { fontSize: axisFont, background: "transparent" },
            width,
            height: panelHeight,
            marginTop: 16,
            marginLeft: 66,
            marginBottom: ordinal ? 64 : 44,
            marginRight: 12,
            x: xOptions(),
            y: { label: metric.label + arrow, labelAnchor: "center", labelArrow: "none", grid: true,
                 domain: dom },
            marks,
        });
        // Let hover tips spill past the panel edges instead of being clipped by the <svg> box, and raise
        // the hovered panel so its tip floats above neighboring panels / page content.
        el.style.overflow = "visible";
        el.style.position = "relative";
        el.addEventListener("pointerenter", () => { el.style.zIndex = "5"; });
        el.addEventListener("pointerleave", () => { el.style.zIndex = ""; });
        return el;
    }

    // Segmented toggle. `role=radiogroup` on the wrap (and `role=radio` on the buttons) is both correct
    // a11y and the hook press uses to strip interactive chrome from the static (PDF/LaTeX) export.
    function segToggle(items, current, onPick) {
        const wrap = document.createElement("div");
        wrap.setAttribute("role", "radiogroup");
        Object.assign(wrap.style, { display: "inline-flex", flexWrap: "wrap", border: "1px solid #ccc",
            borderRadius: "5px", overflow: "hidden", fontSize: "12px" });
        items.forEach(({ key, label }, i) => {
            const active = key === current;
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("role", "radio");
            b.setAttribute("aria-checked", active ? "true" : "false");
            b.textContent = label;
            Object.assign(b.style, { border: "none", borderLeft: i ? "1px solid #ccc" : "none",
                padding: "4px 10px", cursor: active ? "default" : "pointer", font: "inherit",
                background: active ? "#333" : "#fff", color: active ? "#fff" : "#555" });
            b.addEventListener("click", () => { if (!active) onPick(key); });
            wrap.appendChild(b);
        });
        return wrap;
    }

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();

        // No in-component title/subtitle: like the fitness-flux components, the figure title and
        // description live in the manuscript :::figure caption. Only the plot, controls, and legend render.
        const controls = document.createElement("div");
        Object.assign(controls.style, { display: "flex", flexWrap: "wrap", justifyContent: "space-between",
            alignItems: "center", gap: "12px", margin: "0 0 10px" });
        // Legend on the left (split only), toggles pulled right — the fitness-flux header layout.
        const legendHolder = document.createElement("div");
        const keys = seriesKeys();
        if (keys.length > 1) {                                  // legend when >1 line: split families or the models
            const scale = { majorVariants: keys, color: seriesColor, name: seriesName };
            legendHolder.appendChild(buildLegend(scale, { orientation: "horizontal", fontSize: "13px" }));
        }
        const toggles = document.createElement("div");
        Object.assign(toggles.style, { display: "flex", flexWrap: "wrap", gap: "12px", alignItems: "center" });
        toggles.append(segToggle(data.arms.map((a) => ({ key: a, label: ARM_LABEL[a] ?? a })), arm,
            (k) => { arm = k; animatedRedraw(); }));
        if (seriesField === "family") {                        // combined/split family toggle (family-series only)
            toggles.append(segToggle([{ key: "combined", label: "combined" }, { key: "split", label: "by family" }],
                famMode, (k) => { famMode = k; animatedRedraw(); }));
        }
        if (subsets.length > 1) {                              // nonsyn / all fixations (info gain, recall)
            toggles.append(segToggle(subsets.map((k) => ({ key: k, label: SUBSET_LABEL[k] ?? k })), subset,
                (k) => { subset = k; animatedRedraw(); }));
        }
        controls.append(legendHolder, toggles);
        root.appendChild(controls);

        const n = data.metrics.length;
        const sideBySide = totalWidth >= n * MIN_PANEL + (n - 1) * GAP;
        const panelWidth = sideBySide
            ? Math.floor((totalWidth - (n - 1) * GAP) / n)
            : Math.max(MIN_PANEL, Math.floor(totalWidth));

        const rowEl = document.createElement("div");
        Object.assign(rowEl.style, { display: "flex", flexDirection: sideBySide ? "row" : "column",
            gap: `${GAP}px`, flexWrap: "nowrap", alignItems: "flex-start" });
        for (const metric of data.metrics) rowEl.appendChild(panel(metric, panelWidth));
        root.appendChild(rowEl);

        const cap = document.createElement("div");
        Object.assign(cap.style, { fontSize: "12.5px", color: "#555", textAlign: "center", margin: "6px 0 0" });
        cap.textContent = data.x.label ?? "";
        root.appendChild(cap);
    }

    // Glide marks to their new positions on toggle (like fitness-flux's animateToggle): snapshot the old
    // dot/line/error-bar geometry, redraw (axis + labels snap), then transition each mark old → new. Only
    // transitions when the mark counts match (an arm switch keeps the same points; combined↔split changes
    // the count and simply snaps).
    function snapshotMarks() {
        return [...root.querySelectorAll("svg")].map((svg) => ({
            dot: [...svg.querySelectorAll('g[aria-label="dot"] circle')],
            line: [...svg.querySelectorAll('g[aria-label="line"] path')],
            rule: [...svg.querySelectorAll('g[aria-label="rule"] line')],
        }));
    }

    function animatedRedraw() {
        const width = lastWidth || measureWidth();
        const before = snapshotMarks().map((p) => ({
            dot: p.dot.map((c) => c.getAttribute("cy")),
            line: p.line.map((el) => el.getAttribute("d")),
            rule: p.rule.map((el) => [el.getAttribute("y1"), el.getAttribute("y2")]),
        }));
        draw(width);
        snapshotMarks().forEach((p, i) => {
            const b = before[i];
            if (!b) return;
            if (b.dot.length === p.dot.length) p.dot.forEach((c, j) => {
                const to = c.getAttribute("cy"); c.setAttribute("cy", b.dot[j]);
                d3.select(c).transition().duration(TRANSITION_MS).attr("cy", to);
            });
            if (b.line.length === p.line.length) p.line.forEach((el, j) => {
                const to = el.getAttribute("d"); el.setAttribute("d", b.line[j]);
                d3.select(el).transition().duration(TRANSITION_MS).attr("d", to);
            });
            if (b.rule.length === p.rule.length) p.rule.forEach((el, j) => {
                const y1 = el.getAttribute("y1"), y2 = el.getAttribute("y2");
                el.setAttribute("y1", b.rule[j][0]); el.setAttribute("y2", b.rule[j][1]);
                d3.select(el).transition().duration(TRANSITION_MS).attr("y1", y1).attr("y2", y2);
            });
        });
    }

    draw(measureWidth());

    return {
        element: root,
        resize(width, newHeight) {
            if (newHeight) panelHeight = newHeight;
            draw(width ? Math.max(MIN_PANEL, Math.floor(width)) : measureWidth());
        },
        destroy() { root.remove(); },
    };
}
