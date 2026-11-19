// Model-metrics small multiples: one panel per metric (information gain, top-10% recall, nonsyn
// Spearman) sharing an x-axis of report-card cells, a line per series with ±sd-over-seeds error
// bars, and — on the ceiling metrics — the oracle ceiling as a dashed line (when on scale).
// Every series draws at once, with a legend: one per evaluation arm (held-out clade, held-out
// trajectory), and in the interaction figure one per model × arm, the legend then a row per model.
// A family toggle shows one ligand family at a time (combined (default) / simple / complex); a
// subset toggle shows the subset metrics (info gain, recall) over nonsynonymous fixations (scored
// within the nonsynonymous candidate pool) or over all fixations, as the S9 / rubisco panels do.
// When the data name a `default_arm` (the scaling figure, whose series are model sizes; the climb
// figure, oracle vs model), the evaluation arm is a toggle instead (held-out clade / trajectory /
// ligand).
//
// The x-axis is generic: `data.x.kind === "ordinal"` (the thinning levels) uses a point scale over
// `data.x.order`; `"linear"` (the λ frontier) and `"log"` (the scaling figure's training-ligand
// counts) use a numeric scale over each record's `x`, ticked at the sampled values.
// A dense x (`data.x.dense`: the climb figure's 100 steps) draws each series as a line with a ±sd band
// instead of a dot and an error bar per x. A metric may set `scale: "log"` (a log y-axis) and `rule: y` (a
// dotted reference line, kept in view). A figure with no `subsets` (the climb figure) has no second toggle, and
// its records carry no `subset`.
//
// data = {
//   figure, title, subtitle,
//   x: { kind:"ordinal"|"linear"|"log", label, order?:[levelKey...], labels?:{levelKey->tick},
//        d?:{levelKey->hamming}, marker?, dense?, unit? },   // order/labels/d: ordinal only. marker: a chosen x
//                                             // value (the base level; λ*) drawn as a dashed vertical rule.
//                                             // dense: line + band per series; unit: the tooltip's x prefix
//   metrics: [{ key, label, dir:"up"|"down"|null, ceiling:bool, subsets:bool, scale?:"log", rule?:number }],
//   subsets?: ["nonsyn","all"], default_subset?,
//   families: ["all","simple","complex"], default_family, arms:[...], default_arm?,   // default_arm: arm toggle
//   series: [{ key, arm?, model?, label, group?, color }],   // hue = training objective, shade = arm (builder-chosen);
//                                                            // no arm (arm toggle) = drawn for the current arm
//   ceilings: { metric: { subset: { family: { arm: number } } } },
//   records: [{ level, x?, family, arm, model?, metric, subset?, mean, sd, n_seeds }],   // x: numeric axes only;
//                                                                                         // subset: subset metrics
// }
// opts = { mode?: "inline"|"slide", family?: "combined"|"simple"|"complex", subset?: "nonsyn"|"all",
//          arm?: "clade"|"trajectory"|"ligand", width?, height? }
//
// Pure: no fetching, no ResizeObserver. The host owns data loading and resize.
// Returns { element, resize(width?, height?), destroy() }.

import * as Plot from "../lib/plot.js";
import * as d3 from "../lib/d3.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { GRAY } from "../lib/palette.js";

const FAMILY_NAME = { all: "combined", simple: "simple", complex: "complex" };
const SUBSET_LABEL = { nonsyn: "nonsyn", all: "all" };
const ARM_LABEL = { clade: "held-out clade", trajectory: "held-out trajectory", ligand: "held-out ligand" };
const GAP = 20;         // px between panels
const MIN_PANEL = 220;  // px below which panels stack one-per-row
const TRANSITION_MS = 500;  // toggle glide duration

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "14px" : "12px";
    const bg = backdrop(container);                        // page color behind the figure (dot halos, toggles)
    let panelHeight = opts.height ?? (mode === "slide" ? 320 : 280);
    const famKey = opts.family === "combined" ? "all" : opts.family;
    let family = data.families.includes(famKey) ? famKey : (data.default_family ?? data.families[0]);
    const subsets = data.subsets ?? [];
    let subset = subsets.includes(opts.subset) ? opts.subset : (data.default_subset ?? subsets[0]);
    const armToggle = data.default_arm != null;            // series are models; the arm is picked, not drawn
    let arm = data.arms.includes(opts.arm) ? opts.arm : (data.default_arm ?? data.arms[0]);

    const kind = data.x.kind ?? "ordinal";
    const ordinal = kind === "ordinal";
    const dense = data.x.dense === true;                   // many x values: a line + band per series
    const series = data.series;
    const x = (d) => (ordinal ? d.level : d.x);
    // A numeric x ticks at the sampled values themselves (the λ grid 0, 0.2, …, 1; the ligand counts) when few.
    const xValues = ordinal ? [] : [...new Set(data.records.map((r) => r.x))].sort((a, b) => a - b);
    const seriesName = (s) => (s.group ? `${s.group}, ${s.label}` : s.label);

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.clientWidth);
        return Math.max(MIN_PANEL, w || 900);
    }

    // A record is shown when it is the current family + metric, in the current subset (subset-free metrics
    // carry none) and, with the arm toggle, the current arm; it belongs to the series of its arm (and model).
    function shown(r, metricKey) {
        return r.family === family && r.metric === metricKey && (r.subset == null || r.subset === subset) &&
            (!armToggle || r.arm === arm);
    }

    const inSeries = (r, s) => (s.arm == null || r.arm === s.arm) && (s.model == null || r.model === s.model);

    function recordsFor(metricKey, s) {
        return data.records.filter((r) => shown(r, metricKey) && inSeries(r, s));
    }

    function xOptions() {
        if (ordinal) return { type: "point", domain: data.x.order, tickFormat: (lv) => data.x.labels[lv] ?? lv,
                              tickRotate: -60, label: null, grid: false };  // steep enough that monospace ticks clear
        if (kind === "log") {                                  // padded so the end points sit off the frame
            const [lo, hi] = d3.extent(xValues);
            return { type: "log", label: null, domain: [lo / 1.25, hi * 1.25], ticks: xValues,
                     tickFormat: d3.format("~g") };
        }
        return { type: "linear", label: null, nice: true,
                 ...(xValues.length <= 12 ? { ticks: xValues, tickFormat: d3.format(".1f") } : {}) };
    }

    // y-axis scaled to the plotted points (mean ± sd), NOT the oracle ceiling — so the curve fills the panel.
    // A reference rule stays in view; a log axis pads multiplicatively over positive values.
    const logY = (metric) => metric.scale === "log";
    const bandLo = (metric) => (d) => (logY(metric) ? Math.max(d.mean - d.sd, d.mean / 1.5) : d.mean - d.sd);
    function yDomain(metric) {
        const recs = data.records.filter((r) => shown(r, metric.key));
        let lo = d3.min(recs, bandLo(metric)), hi = d3.max(recs, (r) => r.mean + r.sd);
        if (lo == null || hi == null) return undefined;
        if (metric.rule != null) [lo, hi] = [Math.min(lo, metric.rule), Math.max(hi, metric.rule)];
        if (logY(metric)) return [lo / 1.15, hi * 1.15];
        const pad = (hi - lo || 1) * 0.08;
        return [lo - pad, hi + pad];
    }
    // Log axes tick (and grid) at 1-2-5 per decade inside the domain. Plot's log axis drops labels whose mantissa
    // exceeds a density threshold (d3's log tickFormat), so log panels draw an explicit axis that labels each tick.
    function logTicks(dom) {
        if (!dom) return undefined;
        const out = [];
        for (let e = Math.floor(Math.log10(dom[0])); e <= Math.ceil(Math.log10(dom[1])); e++) {
            for (const m of [1, 2, 5]) {
                const v = +(m * 10 ** e).toPrecision(3);
                if (v >= dom[0] && v <= dom[1]) out.push(v);
            }
        }
        return out.length >= 2 ? out : undefined;
    }

    function panel(metric, width) {
        const dom = yDomain(metric);
        const marks = [
            Plot.frame({ anchor: "left", stroke: "#333" }),
            Plot.frame({ anchor: "bottom", stroke: "#333" }),
        ];
        // The chosen x value (the thinning figure's base level, the λ figure's λ*), behind the data.
        if (data.x.marker != null) {
            marks.push(Plot.ruleX([data.x.marker], { stroke: GRAY.ink, strokeOpacity: 0.5, strokeWidth: 1,
                                                     strokeDasharray: "4,3" }));
        }
        if (metric.rule != null) {                             // a reference line (γ = 0; dN/dS = 1), behind the data
            marks.push(Plot.ruleY([metric.rule], { stroke: GRAY.ink, strokeOpacity: 0.45, strokeWidth: 1,
                                                   strokeDasharray: "2,3" }));
        }
        // Draw the oracle ceiling (model-independent: one per arm, in its first series' color; with the arm toggle,
        // the current arm's in neutral gray) only when it falls within the point-scaled view (off-scale by default).
        if (metric.ceiling) {
            for (const a of armToggle ? [arm] : data.arms) {
                const c = data.ceilings?.[metric.key]?.[metric.subsets ? subset : "null"]?.[family]?.[a];
                const col = series.find((s) => s.arm === a)?.color ?? GRAY.muted;
                if (c != null && (!dom || c <= dom[1])) marks.push(Plot.ruleY([c], { stroke: col,
                    strokeOpacity: 0.45, strokeDasharray: "3,3" }));
            }
        }
        for (const s of series) {
            const recs = recordsFor(metric.key, s);
            if (dense) {                                       // a line with a ±sd band (no band for sd 0)
                marks.push(
                    Plot.areaY(recs, { x, y1: bandLo(metric), y2: (d) => d.mean + d.sd, fill: s.color,
                                       fillOpacity: 0.2, curve: "linear" }),
                    Plot.line(recs, { x, y: "mean", stroke: s.color, strokeWidth: 1.5, curve: "linear" }),
                );
                continue;
            }
            marks.push(
                Plot.ruleX(recs, { x, y1: (d) => d.mean - d.sd, y2: (d) => d.mean + d.sd,
                                   stroke: s.color, strokeOpacity: 0.55, strokeWidth: 1 }),
                Plot.line(recs, { x, y: "mean", stroke: s.color, strokeWidth: 1.75, curve: "linear" }),
                Plot.dot(recs, { x, y: "mean", fill: s.color, stroke: bg, strokeWidth: 0.6, r: 3.4 }),
            );
        }
        const seriesOf = (r) => series.find((s) => inSeries(r, s));
        const tipRecs = data.records.filter((r) => shown(r, metric.key) && seriesOf(r));
        marks.push(Plot.tip(tipRecs, Plot.pointer({
            x, y: "mean",
            title: (d) => `${seriesName(seriesOf(d))}\n` +
                `${ordinal ? (data.x.labels[d.level] ?? d.level) : (data.x.unit ? `${data.x.unit} ${d.x}` : d.x)}\n` +
                `${metric.label}${d.subset ? ` (${SUBSET_LABEL[d.subset] ?? d.subset})` : ""} ` +
                (d.n_seeds > 1 ? `${d.mean.toFixed(3)} ± ${d.sd.toFixed(3)}\nn = ${d.n_seeds} seeds`
                               : `${d.mean.toFixed(3)}`),
        })));
        const arrow = metric.dir === "down" ? "  (↓ better)" : metric.dir === "up" ? "  (↑ better)" : "";
        const yTicks = logY(metric) ? logTicks(dom) : undefined;
        if (yTicks) marks.push(Plot.axisY(yTicks, { label: metric.label + arrow, labelAnchor: "center",
                                                    labelArrow: "none", text: (d) => d3.format("~g")(d) }));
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
                 domain: dom, ...(logY(metric) ? { type: "log", ticks: yTicks } : {}) },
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
        wrap.dataset.chrome = "control-group";  // themes restyle controls by these hooks and aria-checked
        Object.assign(wrap.style, { display: "inline-flex", flexWrap: "wrap", border: "1px solid #ccc",
            borderRadius: "5px", overflow: "hidden", fontSize: "12px" });
        items.forEach(({ key, label }, i) => {
            const active = key === current;
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("role", "radio");
            b.setAttribute("aria-checked", active ? "true" : "false");
            b.dataset.chrome = "control";
            b.textContent = label;
            Object.assign(b.style, { border: "none", borderLeft: i ? "1px solid #ccc" : "none",
                padding: "4px 10px", cursor: active ? "default" : "pointer", font: "inherit",
                background: active ? "#333" : bg, color: active ? "#fff" : "#555" });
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
        // Legend on the left, toggles pulled right — the fitness-flux header layout. Series with a group (the
        // model, in the interaction figure) get one legend row per group, led by its name.
        const legendHolder = document.createElement("div");
        const grouped = series.some((s) => s.group);
        Object.assign(legendHolder.style, { display: "grid", gridTemplateColumns: grouped ? "auto auto" : "auto",
            gap: "4px 10px", alignItems: "center", fontSize: "13px" });
        for (const group of new Set(series.map((s) => s.group))) {
            const members = new Map(series.filter((s) => s.group === group).map((s) => [s.key, s]));
            const scale = { majorVariants: [...members.keys()], color: (k) => members.get(k).color,
                name: (k) => members.get(k).label };
            if (grouped) {
                const name = document.createElement("span");
                name.textContent = group;
                name.style.whiteSpace = "nowrap";
                legendHolder.append(name);
            }
            legendHolder.append(buildLegend(scale, { orientation: "horizontal", fontSize: "13px" }));
        }
        const toggles = document.createElement("div");
        Object.assign(toggles.style, { display: "flex", flexWrap: "wrap", gap: "12px", alignItems: "center" });
        if (armToggle) {                                       // one evaluation arm at a time
            toggles.append(segToggle(data.arms.map((a) => ({ key: a, label: ARM_LABEL[a] ?? a })), arm,
                (k) => { arm = k; animatedRedraw(); }));
        }
        if (data.families.length > 1) {                        // one ligand family at a time
            toggles.append(segToggle(data.families.map((f) => ({ key: f, label: FAMILY_NAME[f] ?? f })), family,
                (k) => { family = k; animatedRedraw(); }));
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
    // transitions when the mark counts match (a family or subset switch keeps the same points).
    function snapshotMarks() {
        return [...root.querySelectorAll("svg")].map((svg) => ({
            dot: [...svg.querySelectorAll('g[aria-label="dot"] circle')],
            line: [...svg.querySelectorAll('g[aria-label="line"] path')],
            area: [...svg.querySelectorAll('g[aria-label="area"] path')],
            rule: [...svg.querySelectorAll('g[aria-label="rule"] line')],
        }));
    }

    // Glide a path old -> new only when both have the same number of commands (an arm switch can change
    // the number of x values; interpolating mismatched paths would scramble them).
    const nCommands = (d) => (d ?? "").replace(/[^A-Za-z]/g, "").length;
    function glidePaths(olds, news) {
        if (olds.length !== news.length) return;
        news.forEach((el, j) => {
            const to = el.getAttribute("d");
            if (nCommands(olds[j]) !== nCommands(to)) return;
            el.setAttribute("d", olds[j]);
            d3.select(el).transition().duration(TRANSITION_MS).attr("d", to);
        });
    }

    function animatedRedraw() {
        const width = lastWidth || measureWidth();
        const before = snapshotMarks().map((p) => ({
            dot: p.dot.map((c) => c.getAttribute("cy")),
            line: p.line.map((el) => el.getAttribute("d")),
            area: p.area.map((el) => el.getAttribute("d")),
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
            if (dense) {
                glidePaths(b.line, p.line);
                glidePaths(b.area, p.area);
            } else if (b.line.length === p.line.length) p.line.forEach((el, j) => {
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
