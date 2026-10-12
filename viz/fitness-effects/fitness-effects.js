// Fitness-effects figure: a sparer interactive replacement for the static S9 panel, distilled from an
// eval-card bundle (dfe.json + strat.json) by scripts/build_fitness_effects_data.py. Four panels, in
// reading order (skill -> selection):
//   A per-fixation info-gain   step histograms, all (brown) vs nonsyn pool (blue), zero rule
//   B capture curve            cap(q)=fraction observed with rank-quantile <= q, vs random diagonal
//   C DFE                       available pool (filled grey) vs realized fixations (blue step), gamma=kappa*ell
//   D fixation propensity       fixed/available density ratio (log-y) vs Kimura phi(gamma)
//
// data = {
//   dataset, group, kappa,
//   panels: {
//     infogain:  { xlabel, xdomain:[lo,hi], zero, series:[{key,label,color,n,mean,bins:[{x1,x2,y}]}] },
//     capture:   { xlabel, ylabel, mark, q:[...], series:[{key,label,color,n,y:[...]}] },
//     dfe:       { xlabel, xdomain, drift:[-1,1], available:{label,color,n,bins}, fixed:{label,color,n,bins},
//                  fixed_groups?:[{key,label,color,n,median,bins}] },   // if present, drawn instead of pooled fixed
//     propensity:{ xlabel, ylabel, xdomain, drift, color, kimuraColor, g:[...], ratio:[...], kimura:[...] },
//   }
// }
// opts = { mode?: "inline"|"slide", width?, height?, xmin?, xmax? }
//   xmin / xmax: γ-axis bounds for panels C and D (default: the data's xdomain, [-15, 10]). Passed per figure via
//   the directive, e.g. `:::figure{#fig:x component=fitness-effects dataset=rubisco xmin=-10 xmax=15}`. The γ
//   panels are binned over the full data range, so any window shows real (not renormalized) densities.
//
// Pure: no fetching, no ResizeObserver (the host owns both). Returns { element, resize(width?,height?), destroy() }.

import * as Plot from "../lib/plot.js";
import { buildLegend } from "../lib/colors.js";

const GAP = 22;          // px between panels
const MIN_PANEL = 300;   // px below which panels stack one-per-row
const INK = "#333";      // panel letter / zero + drift rules
const MUTED = "#8a8f98"; // random diagonal / 10%-nominated guide

// A bin list [{x1,x2,y}] -> a flat step outline [{x,y}] (horizontal across each bin, vertical risers between).
function stepPoints(bins) {
    const pts = [];
    for (const b of bins) pts.push({ x: b.x1, y: b.y }, { x: b.x2, y: b.y });
    return pts;
}

function zip(xs, ys) {
    const out = [];
    for (let i = 0; i < xs.length; i++) out.push({ x: xs[i], y: ys[i] });
    return out;
}

// Keep only what falls in the x window, so off-screen tails neither draw nor stretch the y scale.
const binsIn = (bins, [lo, hi]) => bins.filter((b) => b.x2 > lo && b.x1 < hi);
const ptsIn = (pts, [lo, hi]) => pts.filter((d) => d.x >= lo && d.x <= hi);

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 260);
    const P = data.panels;
    // γ window shared by panels C and D (the figure directive's xmin/xmax override the data's default view).
    const gammaDomain = (xdomain) => [
        typeof opts.xmin === "number" ? opts.xmin : xdomain[0],
        typeof opts.xmax === "number" ? opts.xmax : xdomain[1],
    ];

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.getBoundingClientRect().width || container.clientWidth);
        return Math.max(MIN_PANEL, w || 900);
    }

    const base = (width, over = {}) => ({
        style: { fontSize: axisFont, background: "transparent" },
        width, height: panelHeight,
        marginTop: 12, marginLeft: 58, marginBottom: 42, marginRight: 14,
        ...over,
    });
    // House style (cf. metrics.js): no Observable Plot label arrows; centered axis labels.
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    // L-shaped axis spines (left + bottom), matching the metrics (fig:interaction) and card-curve
    // (fig:s9-sweep) panels. Drawn first so the data marks sit on top.
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    // A panel cell: the panel letter at the left with the legend swatches right-aligned inline. The
    // legend fills the remaining header width (flex: 1 1 0%), a definite size, so its swatches wrap
    // right-aligned instead of overflowing on narrow widths. No panel title.
    function cell(letter, legendEl, plotEl) {
        const c = document.createElement("div");
        Object.assign(c.style, { minWidth: 0 });
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline",
            columnGap: "12px", margin: "0 0 2px 2px", minHeight: "16px" });
        const lab = document.createElement("div");
        lab.textContent = letter;
        Object.assign(lab.style, { fontWeight: "700", fontSize: "14px", color: INK, flex: "0 0 auto" });
        head.append(lab);
        if (legendEl) {
            Object.assign(legendEl.style, { flex: "1 1 0%", minWidth: "0", justifyContent: "flex-end" });
            head.append(legendEl);
        }
        plotEl.style.overflow = "visible";
        c.append(head, plotEl);
        return c;
    }

    function legend(series) {
        const color = {}, name = {};
        for (const s of series) { color[s.key] = s.color; name[s.key] = s.label; }
        const scale = { majorVariants: series.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] };
        return buildLegend(scale, { orientation: "horizontal", fontSize: "11.5px", swatch: 10 });
    }

    // --- A: per-fixation info-gain (step histograms) ---
    function panelInfogain(width) {
        const g = P.infogain;
        const marks = [...axisFrame(), Plot.ruleX([g.zero ?? 0], { stroke: INK, strokeWidth: 1.2 })];
        for (const s of g.series) {
            marks.push(Plot.line(stepPoints(s.bins), { x: "x", y: "y", stroke: s.color, strokeWidth: 1.8,
                clip: true }));
        }
        const el = Plot.plot(base(width, {
            x: ax({ label: g.xlabel, domain: g.xdomain, grid: false }),
            y: ax({ label: "Density", grid: true, labelAnchor: "center" }),
            marks,
        }));
        const legSeries = g.series.map((s) => ({ ...s,
            label: `${s.label}${s.mean != null ? ` (mean ${s.mean >= 0 ? "" : ""}${s.mean.toFixed(2)})` : ""}` }));
        return cell("A", legend(legSeries), el);
    }

    // --- B: capture curve ---
    function panelCapture(width) {
        const c = P.capture;
        const marks = [
            ...axisFrame(),
            Plot.line([{ x: 0, y: 0 }, { x: 1, y: 1 }], { x: "x", y: "y", stroke: MUTED, strokeDasharray: "2,3" }),
            Plot.ruleX([c.mark ?? 0.1], { stroke: MUTED, strokeDasharray: "2,3" }),
        ];
        for (const s of c.series) {
            marks.push(Plot.line(zip(c.q, s.y), { x: "x", y: "y", stroke: s.color, strokeWidth: 2.1 }));
        }
        const el = Plot.plot(base(width, {
            x: ax({ label: c.xlabel, domain: [0, 1], grid: false }),
            y: ax({ label: c.ylabel, domain: [0, 1], grid: true, labelAnchor: "center" }),
            marks,
        }));
        const legSeries = c.series.map((s) => ({ ...s,
            label: `${s.label}${s.mark_capture != null ? ` (${Math.round(s.mark_capture * 100)}% @ ${Math.round(c.mark * 100)}%)` : ""}` }));
        return cell("B", legend(legSeries), el);
    }

    // --- C: DFE (available filled vs fixed step) ---
    function panelDfe(width) {
        const d = P.dfe;
        const dom = gammaDomain(d.xdomain);
        // Split fixed DFE (e.g. angiosperms vs other green plants), each density-normalized within its group;
        // otherwise the single pooled fixed line.
        const fixedSeries = d.fixed_groups?.length ? d.fixed_groups : [{ key: "fixed", ...d.fixed }];
        const marks = [
            ...axisFrame(),
            Plot.rectY(binsIn(d.available.bins, dom), { x1: "x1", x2: "x2", y: "y", fill: d.available.color,
                fillOpacity: 0.55, clip: true }),
            ...fixedSeries.map((f) => Plot.line(stepPoints(binsIn(f.bins, dom)), { x: "x", y: "y", stroke: f.color,
                strokeWidth: 1.8, clip: true })),
            Plot.ruleX(d.drift ?? [-1, 1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
        ];
        const el = Plot.plot(base(width, {
            x: ax({ label: d.xlabel, domain: dom, grid: false }),
            y: ax({ label: "Density", grid: true, labelAnchor: "center" }),
            marks,
        }));
        const legSeries = [
            ...fixedSeries.map((f) => ({ key: f.key, color: f.color,
              label: `${f.label}${f.median != null ? ` (median ${f.median.toFixed(2)})` : ""}` })),
            { key: "available", color: d.available.color,
              label: `available${d.available.median != null ? ` (median ${d.available.median.toFixed(2)})` : ""}` },
        ];
        return cell("C", legend(legSeries), el);
    }

    // --- D: fixation propensity vs Kimura (log y) ---
    function panelPropensity(width) {
        const p = P.propensity;
        // The empirical ratio is already null in bins without enough raw data (build_fitness_effects_data.py
        // gates it on per-bin fixed/available counts). Keep those nulls in the line's data so Plot interrupts
        // the line at sparse bins rather than bridging the noisy tails; the dots (and the log scale) take only
        // the finite, positive points.
        const dom = gammaDomain(p.xdomain);
        const ratioPts = ptsIn(zip(p.g, p.ratio), dom);
        const ratioDots = ratioPts.filter((d) => d.y != null && d.y > 0);
        const kim = ptsIn(zip(p.g, p.kimura), dom).filter((d) => d.y != null && d.y > 0);
        const marks = [
            ...axisFrame(),
            Plot.ruleX(p.drift ?? [-1, 1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
            Plot.line(kim, { x: "x", y: "y", stroke: p.kimuraColor, strokeWidth: 1.8, strokeDasharray: "5,4" }),
            Plot.line(ratioPts, { x: "x", y: "y", stroke: p.color, strokeWidth: 1.6 }),
            Plot.dot(ratioDots, { x: "x", y: "y", fill: p.color, r: 2.3 }),
        ];
        const el = Plot.plot(base(width, {
            x: ax({ label: p.xlabel, domain: dom, grid: false }),
            y: ax({ label: p.ylabel, type: "log", grid: true, labelAnchor: "center", tickFormat: "~f" }),
            marks,
        }));
        const legSeries = [
            { key: "ratio", color: p.color, label: "fixed / available" },
            { key: "kimura", color: p.kimuraColor, label: "Kimura φ(γ)" },
        ];
        return cell("D", legend(legSeries), el);
    }

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        const twoCol = totalWidth >= 2 * MIN_PANEL + GAP;
        const panelWidth = twoCol ? Math.floor((totalWidth - GAP) / 2) : Math.max(MIN_PANEL, Math.floor(totalWidth));

        const grid = document.createElement("div");
        Object.assign(grid.style, { display: "grid", gap: `${GAP}px`,
            gridTemplateColumns: twoCol ? "repeat(2, minmax(0, 1fr))" : "minmax(0, 1fr)", alignItems: "start" });
        grid.append(
            panelInfogain(panelWidth),
            panelCapture(panelWidth),
            panelDfe(panelWidth),
            panelPropensity(panelWidth),
        );
        root.appendChild(grid);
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
        destroy() { root.remove(); },
    };
}
