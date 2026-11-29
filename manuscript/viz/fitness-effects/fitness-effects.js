// Fitness-effects figure: a sparer interactive replacement for the static S9 panel, distilled from an
// eval-card bundle (dfe.json + strat.json) by scripts/build_fitness_effects_data.py. Four panels, in
// reading order (skill -> selection):
//   A per-fixation info-gain   step histograms, all (brown) vs nonsyn pool (blue), zero rule
//   B capture curve            cap(q)=fraction observed with rank-quantile <= q, vs random diagonal
//   C DFE                       available pool (filled grey) vs realized fixations (blue step), gamma=kappa*ell
//   D fixation propensity       fixed/available density ratio (log-y) vs Kimura phi(gamma), rescaled
// With a synonymous-yardstick seam (builder --dnds, e.g. rubisco), D is re-anchored and two panels follow:
//   D dN/dS per gamma class     observed / neutral (synonymous-clock) fixations per gamma bin vs phi(gamma) UNSCALED
//   E tree tiles                empirical dN/dS of disjoint tree tiles vs the model omega from each node's DFE
//                                (log-log scatter, colored by clade)
//   F fixed gamma per clade     ridgeline of short-branch nonsyn fixation gamma per major clade, median ticked, with
//                                each clade's empirical dN/dS and median gamma in the right margin
//
// data = {
//   dataset, group, kappa,
//   panels: {
//     infogain:  { xlabel, xdomain:[lo,hi], zero, series:[{key,label,color,n,mean,bins:[{x1,x2,y}]}] },
//     capture:   { xlabel, ylabel, mark, q:[...], series:[{key,label,color,n,mark_capture,y:[...]}] },
//     dfe:       { xlabel, xdomain, drift:[-1,1], available:{label,color,n,median,bins}, fixed:{...} },
//     propensity:{ xlabel, ylabel, xdomain, drift, color, kimuraColor, min_count, g:[...], ratio:[...], kimura:[...] },
//     gammaDnds?:{ xlabel, ylabel, xdomain, ref, color, heldoutColor, kimuraColor, phi:{g:[...],y:[...]},
//                  all:{x,y,lo,hi,n}, test:{x,y,lo,hi,n} }            (per gamma bin; null where unreported)
//     dnds?:     { xlabel, ylabel, tileSyn, rho, x:[...], y:[...], s:[...], g?:[...], clade:[...],
//                  clades:[{key,label,color}], family?:[...], families?:[...] }
//                  (rho: Spearman correlation of tile x and y, shown as an inset; for a tile's tip, g: its median γ
//                  over its nonsynonymous fixations, and family: its dominant family, an index into families)
//     ridges?:   { xlabel, xdomain, g:[...], rows:[{key,label,color,n,median,dnds,y:[...]}] }
//                  (y: each clade's smoothed fixed-γ density on the shared grid g)
//   },
//   contextFree?: { kappa, panels }   // the context-free additive baseline, same panel keys (the Model toggle)
// }
// opts = { mode?: "inline"|"slide", width?, height?, xmin?, xmax?, model?: "full"|"contextFree", panels?, letters? }
//   xmin / xmax: γ-axis bounds for panels C, D and F (default: the data's xdomain, [-15, 10]). Passed per figure via
//   the directive, e.g. `:::figure{#fig:x component=fitness-effects dataset=rubisco xmin=-10 xmax=15}`. The γ
//   panels are binned over the full data range, so any window shows real (not renormalized) densities.
//   panels: row groups to show, as steps (cf. zoetrope's report-card; ../lib/steps.js): a comma sequence of steps,
//   each a "+"-joined set of groups or "all". Groups are the rows: metrics (A, B), dfe (C, D) and dnds (E, the tree
//   tiles, and F, fixed γ per clade; rubisco only). E.g. panels="metrics,metrics+dfe,all" builds up the figure over three Reveal steps. The
//   figure lays out every group any step uses and hides the others' cells (keeping their space), so its size holds
//   across steps; panel letters show only for the full figure.
//   letters: true (or "true", as a figure directive passes it) letters a subset too, in order over the panels shown,
//   so a paper can split the figure: `panels=metrics+dfe letters=true` (A-D) and `panels=dnds letters=true` (A-B).
//
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { GRAY, strokeOf } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";
import { tipsOverflow } from "../lib/tips.js";

const GAP = 22;          // px between panels
const MIN_PANEL = 300;   // px below which panels stack one-per-row
const INK = "#333";      // panel letter / zero + drift rules
const MUTED = GRAY.gray; // references: random diagonal, 10%-nominated guide, 1:1 line (the palette's null grey)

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

// Log-axis ticks (and grid lines) at m x 10^k for the given mantissas, inside [lo, hi]: Plot's default log grid
// draws every minor tick, which crowds the dN/dS panels.
function logTicks([lo, hi], mantissas = [1]) {
    const out = [];
    for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++) {
        for (const m of mantissas) {
            const v = m * 10 ** k;
            if (v >= lo && v <= hi) out.push(+v.toPrecision(3));
        }
    }
    return out;
}

// Model-toggle transition: both variants are binned on an identical x-grid (build_fitness_effects_data.py
// uses one shared γ grid), so toggling just slides every mark vertically to its new y. These tween only
// the y values and hold x. Null-safe: a vertex null in the target ends null; one null in the source pops
// straight to the target. A length mismatch (defensive — e.g. an old bundle) means no tween: snap to target.
const TWEEN_MS = 340;
const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
function lerpArr(A, B, t) {
    if (!A || !B || A.length !== B.length) return B;
    return B.map((w, i) => (w == null ? null : A[i] == null ? w : A[i] + (w - A[i]) * t));
}
function lerpBins(A, B, t) {
    if (!A || !B || A.length !== B.length) return B;
    return B.map((b, i) => ({ x1: b.x1, x2: b.x2, y: A[i].y + (b.y - A[i].y) * t }));
}
// Two decimals with a typographic minus; values that round to zero print unsigned (no "−0.00" mid-tween).
const fmtSigned = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace("-", "−");
// Readouts for the pointer tips (as card-curve's and metrics': a name, then a line per value)
const pct1 = (v) => `${+(100 * v).toFixed(1)}%`;                    // a fraction as a percentage, 1 decimal at most
const sig3 = (v) => String(+v.toPrecision(3));                      // 3 significant figures
const fmtGamma = (v) => `γ = ${fmtSigned(v)}`;
function lerpSeries(A, B, t) {
    if (!A || !B) return B;
    return { ...B, x: lerpArr(A.x, B.x, t), y: lerpArr(A.y, B.y, t), lo: lerpArr(A.lo, B.lo, t), hi: lerpArr(A.hi, B.hi, t) };
}
function lerpPanels(from, to, t) {
    const out = { ...to,
        infogain: { ...to.infogain,
            series: to.infogain.series.map((s, i) => ({ ...s, bins: lerpBins(from.infogain.series[i]?.bins, s.bins, t) })) },
        capture: { ...to.capture,
            series: to.capture.series.map((s, i) => ({ ...s, y: lerpArr(from.capture.series[i]?.y, s.y, t) })) },
        dfe: { ...to.dfe,
            available: { ...to.dfe.available, bins: lerpBins(from.dfe.available.bins, to.dfe.available.bins, t) },
            fixed: { ...to.dfe.fixed, bins: lerpBins(from.dfe.fixed.bins, to.dfe.fixed.bins, t) } },
    };
    if (to.propensity && from.propensity) out.propensity = { ...to.propensity,
        ratio: lerpArr(from.propensity.ratio, to.propensity.ratio, t),
        kimura: lerpArr(from.propensity.kimura, to.propensity.kimura, t) };
    // D (per-γ dN/dS): bins share one index across variants, so points slide in x (bin-mean γ) and y.
    if (to.gammaDnds && from.gammaDnds) out.gammaDnds = { ...to.gammaDnds,
        all: lerpSeries(from.gammaDnds.all, to.gammaDnds.all, t),
        test: lerpSeries(from.gammaDnds.test, to.gammaDnds.test, t) };
    // E (tiles): one tile order across variants; empirical dN/dS (y) is model-free, so tiles slide along x.
    if (to.dnds && from.dnds) out.dnds = { ...to.dnds,
        x: lerpArr(from.dnds.x, to.dnds.x, t),
        rho: lerpArr([from.dnds.rho], [to.dnds.rho], t)[0] };
    // F (ridges): one γ grid and clade order across variants, so each ridge reshapes in place and its median
    // tick and value slide; the empirical dN/dS is model-free.
    if (to.ridges && from.ridges) out.ridges = { ...to.ridges,
        rows: to.ridges.rows.map((r, i) => {
            const f = from.ridges.rows[i];
            return { ...r, y: lerpArr(f?.y, r.y, t), median: lerpArr([f?.median], [r.median], t)[0] };
        }) };
    return out;
}

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 260);

    // Model variants the figure can toggle between: the full contextual model (default) and, when present,
    // the context-free site-specific additive baseline (rubisco/scripts/context_gain.py). Only `full` exists
    // for datasets without a `contextFree` block (e.g. s9), so no toggle is shown there.
    const VARIANTS = [{ key: "full", label: "context-dependent", panels: data.panels }];
    if (data.contextFree) VARIANTS.push({ key: "contextFree", label: "context-free", panels: data.contextFree.panels });
    let current = VARIANTS.some((v) => v.key === opts.model) ? opts.model : "full";
    let P = VARIANTS.find((v) => v.key === current).panels;
    // γ window shared by panels C and D (the figure directive's xmin/xmax override the data's default view).
    const gammaDomain = (xdomain) => [
        typeof opts.xmin === "number" ? opts.xmin : xdomain[0],
        typeof opts.xmax === "number" ? opts.xmax : xdomain[1],
    ];

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    const bg = backdrop(container);                        // page color behind the figure (halos, hollow rings)
    let lastWidth = 0;

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.getBoundingClientRect().width || container.clientWidth);
        return Math.max(MIN_PANEL, w || 900);
    }

    const base = (width, over = {}) => ({
        style: { fontSize: axisFont, background: "transparent" },
        width, height: panelHeight,
        // marginLeft fits a 6-character log tick (0.0001) beside the y label in the monospace figure font.
        marginTop: 12, marginLeft: 70, marginBottom: 42, marginRight: 14,
        ...over,
    });
    // Rendered width (px) of a label at the axis size, for sizing text margins: a canvas measure in the font a
    // Plot SVG actually computes to here (Plot's own default unless the page restyles it), probed once.
    const measureCtx = document.createElement("canvas").getContext("2d");
    let plotFont = null;
    function textWidth(text, weight = 400) {
        if (plotFont == null) {
            const probe = Plot.plot({ width: 10, height: 10, style: { fontSize: axisFont }, marks: [] });
            root.appendChild(probe);
            plotFont = getComputedStyle(probe).fontFamily || "sans-serif";
            probe.remove();
        }
        measureCtx.font = `${weight} ${axisFont} ${plotFont}`;
        return measureCtx.measureText(text).width;
    }
    // House style (cf. metrics.js): no Observable Plot label arrows; centered axis labels.
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    // L-shaped axis spines (left + bottom), matching the metrics (fig:interaction) and card-curve
    // (fig:s9-sweep) panels. Drawn first so the data marks sit on top.
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    // A panel cell: the panel letter at the left with the legend swatches right-aligned inline. `slot`
    // holds the Plot SVG and is swapped in place — during the toggle transition the head/legend/axes stay
    // put and only `slot` re-renders each frame. The legend fills the remaining header width (flex: 1 1 0%),
    // a definite size, so its swatches wrap right-aligned instead of overflowing on narrow widths.
    function cell(letter, legendEl) {
        const c = document.createElement("div");
        Object.assign(c.style, { minWidth: 0 });
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline",
            columnGap: "12px", margin: "0 0 2px 2px", minHeight: "16px" });
        const lab = document.createElement("div");
        lab.textContent = letter ?? "";
        Object.assign(lab.style, { fontWeight: "700", fontSize: "14px", color: INK, flex: "0 0 auto" });
        if (letter == null) lab.style.display = "none";            // subsets carry no panel letters
        head.append(lab);
        const slot = document.createElement("div");
        slot.style.overflow = "visible";
        c.append(head, slot);
        setLegend(head, legendEl);
        return { el: c, head, slot };
    }

    // Replace a head's legend (keeping the panel letter, its first child). Used when a toggle flips the
    // legend to the target variant's means/medians at the start of the transition.
    function setLegend(head, legendEl) {
        while (head.children.length > 1) head.removeChild(head.lastChild);
        if (legendEl) {
            Object.assign(legendEl.style, { flex: "1 1 0%", minWidth: "0", justifyContent: "flex-end" });
            head.append(legendEl);
        }
    }

    function legend(series) {
        const color = {}, name = {};
        for (const s of series) { color[s.key] = s.color; name[s.key] = s.label; }
        const scale = { majorVariants: series.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] };
        return buildLegend(scale, { orientation: "horizontal", fontSize: "11.5px", swatch: 10 });
    }

    // A segmented control, pulled to the right above the panels, that tweens the model variant
    // (context-dependent <-> context-free). Clicking animates every panel's marks vertically to the
    // target; the button state and legends flip immediately (see animateTo). `role=radiogroup` on the bar
    // (cf. metrics.js) is correct a11y and the hook press uses to strip the whole bar, label included,
    // from the static (PDF/LaTeX) export.
    const toggleBtns = [];
    function styleToggle() {
        for (const { key, btn } of toggleBtns) {
            const on = key === current;
            btn.setAttribute("aria-checked", on ? "true" : "false");
            Object.assign(btn.style, { border: `1px solid ${on ? INK : "#cdd0d6"}`,
                background: on ? INK : bg, color: on ? "#fff" : "#444", fontWeight: on ? "600" : "400" });
        }
    }
    function modelToggle() {
        toggleBtns.length = 0;
        const bar = document.createElement("div");
        bar.setAttribute("role", "radiogroup");
        bar.setAttribute("aria-label", "Model");
        Object.assign(bar.style, { display: "flex", alignItems: "center", justifyContent: "flex-end",
            gap: "8px", margin: "0 2px 10px 2px", font: "inherit", fontSize: "12px" });
        const lab = document.createElement("span");
        lab.textContent = "Model:";
        Object.assign(lab.style, { color: INK, fontWeight: "600" });
        bar.append(lab);
        for (const v of VARIANTS) {
            const b = document.createElement("button");
            b.type = "button";
            b.setAttribute("role", "radio");
            b.dataset.chrome = "control";       // themes restyle controls by this hook and aria-checked
            b.textContent = v.label;
            Object.assign(b.style, { font: "inherit", fontSize: "12px", padding: "3px 10px", cursor: "pointer",
                borderRadius: "5px" });
            b.onclick = () => animateTo(v.key);
            toggleBtns.push({ key: v.key, btn: b });
            bar.append(b);
        }
        styleToggle();
        return bar;
    }

    // Each panel is split into a pure plot builder `plot(width, pan, ydom)` (reads only geometry, so it
    // can be re-rendered every transition frame from an interpolated `pan`) and a `legend(pan)` builder
    // (the mean/median labels, redrawn only when the variant changes). `ydom` is the shared y-domain
    // (see unionYDomains) or undefined for Plot's auto scale.

    // --- A: per-fixation info-gain (step histograms) ---
    function plotInfogain(width, pan, ydom) {
        const g = pan.infogain;
        // the zero baseline, dashed as the drift and neutral references of C and D
        const marks = [...axisFrame(),
            Plot.ruleX([g.zero ?? 0], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 })];
        for (const s of g.series) {
            marks.push(Plot.line(stepPoints(s.bins), { x: "x", y: "y", stroke: s.color, strokeWidth: 1.8, clip: true }));
        }
        return Plot.plot(base(width, {
            x: ax({ label: g.xlabel, domain: g.xdomain, grid: false }),
            y: ax({ label: "Density", grid: true, labelAnchor: "center", ...(ydom ? { domain: ydom } : {}) }),
            marks,
        }));
    }
    function legendInfogain(pan) {
        return legend(pan.infogain.series.map((s) => ({ ...s,
            label: `${s.label}${s.mean != null ? ` (mean ${s.mean.toFixed(2)})` : ""}` })));
    }

    // --- B: capture curve ---
    function plotCapture(width, pan) {
        const c = pan.capture;
        const marks = [
            ...axisFrame(),
            Plot.line([{ x: 0, y: 0 }, { x: 1, y: 1 }], { x: "x", y: "y", stroke: MUTED, strokeDasharray: "2,3" }),
            Plot.ruleX([c.mark ?? 0.1], { stroke: MUTED, strokeDasharray: "2,3" }),
        ];
        for (const s of c.series) {
            marks.push(Plot.line(zip(c.q, s.y), { x: "x", y: "y", stroke: s.color, strokeWidth: 2.1 }));
        }
        // the point pointed at along a curve (the nearest in x, then of the series the nearer)
        marks.push(Plot.tip(c.series.flatMap((s) => zip(c.q, s.y).map((d) => ({ ...d, series: s.label }))),
            Plot.pointerX({ x: "x", y: "y", title: (d) => `${d.series}\n${pct1(d.x)} of candidates nominated\n`
                + `${pct1(d.y)} of observed captured` })));
        return Plot.plot(base(width, {
            x: ax({ label: c.xlabel, domain: [0, 1], grid: false }),
            y: ax({ label: c.ylabel, domain: [0, 1], grid: true, labelAnchor: "center" }),
            marks,
        }));
    }
    function legendCapture(pan) {
        const c = pan.capture;
        return legend(c.series.map((s) => ({ ...s,
            label: `${s.label}${s.mark_capture != null ? ` (${Math.round(s.mark_capture * 100)}% @ ${Math.round(c.mark * 100)}%)` : ""}` })));
    }

    // --- C: DFE (available filled vs fixed step) ---
    function plotDfe(width, pan, ydom) {
        const d = pan.dfe;
        const dom = gammaDomain(d.xdomain);
        const marks = [
            ...axisFrame(),
            Plot.rectY(binsIn(d.available.bins, dom), { x1: "x1", x2: "x2", y: "y", fill: d.available.color,
                fillOpacity: 0.55, clip: true }),
            Plot.line(stepPoints(binsIn(d.fixed.bins, dom)), { x: "x", y: "y", stroke: d.fixed.color, strokeWidth: 1.8,
                clip: true }),
            Plot.ruleX(d.drift ?? [-1, 1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
        ];
        return Plot.plot(base(width, {
            x: ax({ label: d.xlabel, domain: dom, grid: false }),
            y: ax({ label: "Density", grid: true, labelAnchor: "center", ...(ydom ? { domain: ydom } : {}) }),
            marks,
        }));
    }
    function legendDfe(pan) {
        const d = pan.dfe;
        return legend([
            { key: "fixed", color: d.fixed.color,
              label: `fixed${d.fixed.median != null ? ` (median ${d.fixed.median.toFixed(2)})` : ""}` },
            { key: "available", color: d.available.color,
              label: `available${d.available.median != null ? ` (median ${d.available.median.toFixed(2)})` : ""}` },
        ]);
    }

    // --- D: fixation propensity vs Kimura (log y) ---
    function plotPropensity(width, pan, ydom) {
        const p = pan.propensity;
        // The empirical ratio is already null in bins without enough raw data (build_fitness_effects_data.py
        // gates it on per-bin fixed/available counts). Keep those nulls in the line's data so Plot interrupts
        // the line at sparse bins rather than bridging the noisy tails; the dots (and the log scale) take only
        // the finite, positive points.
        const dom = gammaDomain(p.xdomain);
        const ratioPts = ptsIn(p.g.map((x, i) => ({ x, y: p.ratio[i], k: p.kimura[i] })), dom);
        const ratioDots = ratioPts.filter((d) => d.y != null && d.y > 0);
        const kim = ptsIn(zip(p.g, p.kimura), dom).filter((d) => d.y != null && d.y > 0);
        const marks = [
            ...axisFrame(),
            Plot.ruleX(p.drift ?? [-1, 1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
            Plot.line(kim, { x: "x", y: "y", stroke: p.kimuraColor, strokeWidth: 1.8, strokeDasharray: "5,4" }),
            Plot.line(ratioPts, { x: "x", y: "y", stroke: p.color, strokeWidth: 1.6 }),
            Plot.dot(ratioDots, { x: "x", y: "y", fill: p.color, r: 2.3, tip: true,
                title: (d) => `${fmtGamma(d.x)}\nfixed / available = ${sig3(d.y)}`
                    + (d.k != null && d.k > 0 ? `\nKimura φ(γ) = ${sig3(d.k)}` : "") }),
        ];
        return Plot.plot(base(width, {
            x: ax({ label: p.xlabel, domain: dom, grid: false }),
            y: ax({ label: p.ylabel, type: "log", grid: true, labelAnchor: "center", tickFormat: "~f",
                ...(ydom ? { domain: ydom } : {}) }),
            marks,
        }));
    }
    function legendPropensity(pan) {
        return legend([
            { key: "ratio", color: pan.propensity.color, label: "fixed / available" },
            { key: "kimura", color: pan.propensity.kimuraColor, label: "Kimura φ(γ)" },
        ]);
    }

    // --- D (re-anchored): dN/dS per γ class vs the unscaled Kimura curve (log y) ---
    // Each bin's observed nonsynonymous fixations over their neutral expectation from the synonymous clock, at
    // the bin's mean γ. φ is drawn as is: φ(0) = 1 is the synonymous rate (dashed), so a γ > 0 class sits above
    // the synonymous rate and a γ < 0 class below it.
    const seriesPts = (sr, dom) => sr ? ptsIn(sr.x.map((x, i) => ({ x, y: sr.y[i], lo: sr.lo?.[i], hi: sr.hi?.[i] }))
        .filter((d) => d.x != null && d.y != null && d.y > 0), dom) : [];
    const dndsTip = (d) => `${d.name}\n${fmtGamma(d.x)}\ndN/dS = ${sig3(d.y)}`
        + (d.lo > 0 && d.hi > 0 ? ` [${sig3(d.lo)}, ${sig3(d.hi)}]` : "");
    function plotGammaDnds(width, pan, ydom) {
        const p = pan.gammaDnds;
        const dom = gammaDomain(p.xdomain);
        const all = seriesPts(p.all, dom);
        const test = seriesPts(p.test, dom);
        const phi = ptsIn(zip(p.phi.g, p.phi.y), dom).filter((d) => d.y > 0);
        const marks = [
            ...axisFrame(),
            Plot.ruleY([p.ref ?? 1], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
            Plot.ruleX([0], { stroke: INK, strokeDasharray: "2,3", strokeOpacity: 0.7 }),
            Plot.line(phi, { x: "x", y: "y", stroke: p.kimuraColor, strokeWidth: 1.8, strokeDasharray: "5,4" }),
            Plot.ruleX(all.filter((d) => d.lo > 0 && d.hi > 0), { x: "x", y1: "lo", y2: "hi", stroke: p.color,
                strokeWidth: 1.2, strokeOpacity: 0.8 }),
            Plot.dot(test, { x: "x", y: "y", stroke: p.heldoutColor, fill: bg, strokeWidth: 1.8, r: 3.4 }),
            Plot.dot(all, { x: "x", y: "y", fill: p.color, r: 2.4 }),
            // one tip mark over both series: a mark's own tip does not give way to another mark's
            Plot.tip([...test.map((d) => ({ ...d, name: "held-out branches" })),
                ...all.map((d) => ({ ...d, name: "all branches" }))], Plot.pointer({ x: "x", y: "y", title: dndsTip })),
        ];
        return Plot.plot(base(width, {
            x: ax({ label: p.xlabel, domain: dom, grid: false }),
            y: ax({ label: p.ylabel, type: "log", grid: true, labelAnchor: "center", tickFormat: "~g",
                ...(ydom ? { domain: ydom, ticks: logTicks(ydom) } : {}) }),
            marks,
        }));
    }
    function legendGammaDnds(pan) {
        const p = pan.gammaDnds;
        return legend([
            { key: "all", color: p.color, label: "all branches" },
            { key: "test", color: p.heldoutColor, label: "held-out branches" },
            { key: "phi", color: p.kimuraColor, label: "Kimura φ(γ)" },
        ]);
    }

    // --- E: tree tiles ---
    // Each disjoint tile's empirical dN/dS against the model's ω from its nodes' DFEs, log-log, each axis on its own
    // range (doms.x, doms.y), with the dashed 1:1 line as reference; dot area ∝ synonymous changes. Tiles take their
    // clade's color, keyed by panel F's rows (so E carries no legend of its own).
    function plotDnds(width, pan, doms) {
        const L = pan.dnds;
        const color = Object.fromEntries(L.clades.map((c) => [c.key, c.color]));
        const cladeName = Object.fromEntries(L.clades.map((c) => [c.key, c.label]));
        const pts = L.x.map((x, i) => ({ x, y: L.y[i], s: L.s[i], c: L.clade[i], g: L.g?.[i],
            family: L.families?.[L.family?.[i]] }))
            .filter((d) => d.x > 0 && d.y > 0);
        const tk = (d) => (d ? { domain: d, ticks: logTicks(d, [1, 2, 5]) } : {});
        // the 1:1 line over the values both axes show
        const one = doms?.x && doms?.y ? [Math.max(doms.x[0], doms.y[0]), Math.min(doms.x[1], doms.y[1])] : null;
        return Plot.plot(base(width, {
            x: ax({ label: L.xlabel, type: "log", grid: true, tickFormat: "~g", ...tk(doms?.x) }),
            y: ax({ label: L.ylabel, type: "log", grid: true, tickFormat: "~g", ...tk(doms?.y) }),
            r: { range: [0, 5.5] },
            marks: [
                ...axisFrame(),
                ...(one ? [Plot.line(one, { x: (d) => d, y: (d) => d, stroke: MUTED, strokeDasharray: "4,3" })] : []),
                Plot.dot(pts, { x: "x", y: "y", r: "s", fill: (d) => color[d.c] ?? MUTED, fillOpacity: 0.55,
                    stroke: bg, strokeWidth: 0.4, clip: true, tip: true,
                    title: (d) => `${d.family ? `${d.family} (${cladeName[d.c] ?? d.c})` : cladeName[d.c] ?? d.c}\n`
                        + `expected dN/dS = ${sig3(d.x)}\n`
                        + `empirical dN/dS = ${sig3(d.y)}\n${Math.round(d.s).toLocaleString("en-US")} synonymous changes`
                        + (d.g != null ? `\nmedian fixed γ = ${fmtSigned(d.g)}` : "") }),
                ...(L.rho != null ? [Plot.text([`ρ = ${fmtSigned(L.rho)}`], {
                    frameAnchor: "top-left", dx: 8, dy: 8, fontSize: 13, fill: INK,
                    stroke: bg, strokeWidth: 3, paintOrder: "stroke" })] : []),
            ],
        }));
    }

    // --- F: fixed γ per clade (ridgeline) ---
    // One row per major clade in tree order, top to bottom: the density of γ over the clade's short-branch
    // nonsynonymous fixations (the panel C set) with an ink tick at its median. Rows share
    // one height scale (`peak`: the tallest in-window density over both variants, so a toggle slides against a fixed
    // scale) and rise into the row above; later rows paint over earlier ones on a page-colored underlay. Row labels
    // sit on the left; on the right, each clade's empirical dN/dS and its median γ (the tick's value, as in C's legend).
    const RIDGE_RISE = 1.6;      // the tallest ridge, in row spacings
    function plotRidges(width, pan, peak) {
        const R = pan.ridges;
        const dom = gammaDomain(R.xdomain);
        const n = R.rows.length;
        const rowsIn = R.rows.map((r) => ptsIn(zip(R.g, r.y), dom));
        const top = peak ?? Math.max(...rowsIn.flat().map((d) => d.y));
        const h = RIDGE_RISE / (top || 1);
        const rowY = (i) => n - 1 - i;                             // the first row (earliest-diverging) on top
        const at = (pts, x) => {                                   // linear interpolation of a row's density at x
            const j = pts.findIndex((d) => d.x >= x);
            if (j <= 0) return pts[Math.max(j, 0)]?.y ?? 0;
            const a = pts[j - 1], b = pts[j];
            return a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x);
        };
        const wide = (texts, weight) => Math.max(...texts.map((t) => textWidth(t, weight)));
        // Two centered columns in the right margin. The medians right-align among themselves (decimal points in
        // line) as a block centered under their header; the block is as wide as the widest median of any variant,
        // so the column holds still through a toggle.
        const medW = wide(VARIANTS.flatMap((v) => v.panels.ridges?.rows.map((r) => fmtSigned(r.median ?? 0)) ?? []), 400);
        const w1 = wide(["dN/dS", "0.00"], 600), w2 = Math.max(wide(["median γ"], 600), medW);
        const c1 = 12 + w1 / 2, c2 = 12 + w1 + 14 + w2 / 2;    // column centers (dx past the plot's right edge)
        const marks = [Plot.frame({ anchor: "bottom", stroke: INK })];
        R.rows.forEach((r, i) => {
            const y0 = rowY(i);
            const pts = rowsIn[i].map((d) => ({ x: d.x, y1: y0, y2: y0 + d.y * h }));
            marks.push(
                Plot.ruleY([y0], { stroke: strokeOf(r.color), strokeWidth: 0.8 }),
                Plot.areaY(pts, { x: "x", y1: "y1", y2: "y2", fill: bg }),
                Plot.areaY(pts, { x: "x", y1: "y1", y2: "y2", fill: r.color, fillOpacity: 0.75 }),
                Plot.line(pts, { x: "x", y: "y2", stroke: strokeOf(r.color), strokeWidth: 1.2 }),
            );
            if (r.median != null && r.median >= dom[0] && r.median <= dom[1]) {
                marks.push(Plot.ruleX([r.median], { y1: y0, y2: y0 + at(rowsIn[i], r.median) * h, stroke: INK,
                    strokeWidth: 1.5 }));
            }
        });
        const rows = R.rows.map((r, i) => ({ ...r, y: rowY(i) }));
        const txt = { y: "y", lineAnchor: "bottom", dy: -2, fill: INK };
        marks.push(
            Plot.text(rows, { ...txt, x: () => dom[0], text: "label", textAnchor: "end", dx: -8 }),
            Plot.text(rows.filter((r) => r.dnds != null), { ...txt, x: () => dom[1], textAnchor: "middle", dx: c1,
                text: (r) => r.dnds.toFixed(2), fontVariant: "tabular-nums" }),
            Plot.text(rows.filter((r) => r.median != null), { ...txt, x: () => dom[1], textAnchor: "end",
                dx: c2 + medW / 2, text: (r) => fmtSigned(r.median), fontVariant: "tabular-nums" }),
            ...[["dN/dS", c1], ["median γ", c2]].map(([head, dx]) => Plot.text([head], {
                x: () => dom[1], y: () => n - 1 + RIDGE_RISE, lineAnchor: "bottom", textAnchor: "middle", dx, fill: INK,
                fontWeight: 600 })),
        );
        return Plot.plot(base(width, {
            marginLeft: Math.ceil(14 + wide(R.rows.map((r) => r.label), 400)),
            marginRight: Math.ceil(c2 + w2 / 2 + 4),
            // ticks every 10 in γ: the narrow plot area otherwise drops to two
            x: ax({ label: R.xlabel, domain: dom, grid: false,
                ticks: Array.from({ length: Math.floor(dom[1] / 10) - Math.ceil(dom[0] / 10) + 1 },
                    (_, k) => 10 * (Math.ceil(dom[0] / 10) + k)) }),
            y: { domain: [-0.1, n - 1 + RIDGE_RISE + 0.1], axis: null },
            marks,
        }));
    }

    // Panel registry: the panels a dataset carries, in row groups (opts.panels), lettered in order. D is the
    // synonymous-anchored dN/dS per γ class when the data has it (the builder then drops the fixed/available
    // propensity); E (tree tiles) and F (fixed γ per clade) share the last row.
    const PANEL_DEFS = [
        { key: "infogain", group: "metrics", plot: plotInfogain, legend: legendInfogain },
        { key: "capture", group: "metrics", plot: plotCapture, legend: legendCapture },
        { key: "dfe", group: "dfe", plot: plotDfe, legend: legendDfe },
        { key: "gammaDnds", group: "dfe", plot: plotGammaDnds, legend: legendGammaDnds },
        { key: "propensity", group: "dfe", plot: plotPropensity, legend: legendPropensity },
        { key: "dnds", group: "dnds", plot: plotDnds, legend: () => null },
        { key: "ridges", group: "dnds", plot: plotRidges, legend: () => null },
    ];
    const present = PANEL_DEFS.filter((d) => P[d.key]);
    const STEPS = parsePanelSteps(opts.panels, [...new Set(present.map((d) => d.group))]);
    const lettered = STEPS.full || opts.letters === true || opts.letters === "true";
    const PANELS = present.filter((d) => STEPS.union.includes(d.group))
        .map((d, i) => ({ ...d, letter: lettered ? String.fromCharCode(65 + i) : null }));
    let stepIdx = 0;

    // Fixed per-panel y-domains spanning BOTH variants, so a toggle slides the marks against a stable
    // axis (pure vertical motion) rather than rescaling mid-transition. Only when there is something to
    // toggle between; single-variant datasets (e.g. s9) keep Plot's auto y-scale, unchanged. Capture is
    // always [0, 1]. Extents are taken over the in-window bins (the γ panels honour xmin/xmax).
    function unionYDomains() {
        const vp = VARIANTS.map((v) => v.panels);
        // E's log domains always span every variant, one per axis, so a toggle slides the tiles against fixed
        // axes. F's ridge height scale likewise: the tallest in-window density over every variant.
        const extent = (vals, pad) => {
            let lo = Infinity, hi = 0;
            for (const v of vals) if (v != null && v > 0) { if (v < lo) lo = v; if (v > hi) hi = v; }
            return isFinite(lo) && hi > 0 ? [lo / pad, hi * pad] : undefined;
        };
        const ls = vp.map((pp) => pp.dnds).filter(Boolean);
        const dnds = ls.length ? { x: extent(ls.flatMap((L) => L.x), 1.15), y: extent(ls.flatMap((L) => L.y), 1.15) }
            : undefined;
        const rr = vp.map((pp) => pp.ridges).filter(Boolean);
        const ridges = rr.length ? Math.max(...rr.flatMap((R) => {
            const rdom = gammaDomain(R.xdomain);
            return R.rows.flatMap((r) => ptsIn(zip(R.g, r.y), rdom).map((d) => d.y));
        })) : undefined;
        if (VARIANTS.length < 2) return { dnds, ridges };
        let igMax = 0;
        for (const pp of vp) for (const s of pp.infogain.series) for (const b of s.bins) if (b.y > igMax) igMax = b.y;
        const ddom = gammaDomain(vp[0].dfe.xdomain);
        let dMax = 0;
        for (const pp of vp) {
            for (const b of binsIn(pp.dfe.available.bins, ddom)) if (b.y > dMax) dMax = b.y;
            for (const b of binsIn(pp.dfe.fixed.bins, ddom)) if (b.y > dMax) dMax = b.y;
        }
        let pLo = Infinity, pHi = 0;
        if (vp[0].propensity) {
            const pdom = gammaDomain(vp[0].propensity.xdomain);
            for (const pp of vp) {
                const pts = [...ptsIn(zip(pp.propensity.g, pp.propensity.ratio), pdom),
                             ...ptsIn(zip(pp.propensity.g, pp.propensity.kimura), pdom)];
                for (const d of pts) if (d.y != null && d.y > 0) { if (d.y < pLo) pLo = d.y; if (d.y > pHi) pHi = d.y; }
            }
        }
        let nLo = Infinity, nHi = 0;
        if (vp[0].gammaDnds) {
            const ndom = gammaDomain(vp[0].gammaDnds.xdomain);
            for (const pp of vp) {
                const pts = [...seriesPts(pp.gammaDnds.all, ndom), ...seriesPts(pp.gammaDnds.test, ndom)];
                const ys = [...pts.flatMap((d) => [d.y, d.lo, d.hi]),
                            ...ptsIn(zip(pp.gammaDnds.phi.g, pp.gammaDnds.phi.y), ndom).map((d) => d.y)];
                for (const y of ys) if (y != null && y > 0) { if (y < nLo) nLo = y; if (y > nHi) nHi = y; }
            }
        }
        return {
            infogain: [0, igMax * 1.04 || 1],
            dfe: [0, dMax * 1.04 || 1],
            propensity: isFinite(pLo) && pHi > 0 ? [pLo / 1.6, pHi * 1.6] : undefined,
            gammaDnds: isFinite(nLo) && nHi > 0 ? [nLo / 1.4, nHi * 1.4] : undefined,
            dnds,
            ridges,
        };
    }
    const YDOM = unionYDomains();

    let slots = [];
    let animToken = 0;

    function draw(totalWidth) {
        lastWidth = totalWidth;
        animToken++;               // cancel any in-flight transition; a redraw settles on the current variant
        root.replaceChildren();
        if (VARIANTS.length > 1) root.appendChild(modelToggle());
        const twoCol = totalWidth >= 2 * MIN_PANEL + GAP;
        const panelWidth = twoCol ? Math.floor((totalWidth - GAP) / 2) : Math.max(MIN_PANEL, Math.floor(totalWidth));

        const grid = document.createElement("div");
        Object.assign(grid.style, { display: "grid", gap: `${GAP}px`,
            gridTemplateColumns: twoCol ? "repeat(2, minmax(0, 1fr))" : "minmax(0, 1fr)", alignItems: "start" });

        slots = PANELS.map((d, i) => {
            const { el, head, slot } = cell(d.letter, d.legend(P));
            const span = d.span && twoCol;
            if (span) el.style.gridColumn = "1 / -1";
            else if (twoCol && PANELS[i - 1]?.group !== d.group) el.style.gridColumnStart = "1";   // a group opens a row
            const width = span ? Math.floor(totalWidth) : panelWidth;
            slot.appendChild(tipsOverflow(d.plot(width, P, YDOM[d.key])));
            grid.append(el);
            return { d, el, head, slot, width };
        });
        root.appendChild(grid);
        applyStep();
    }

    // Show the current step's groups; the rest keep their space (visibility), so the figure's size holds.
    function applyStep() {
        const shown = STEPS.steps[stepIdx];
        for (const sl of slots) sl.el.style.visibility = shown.includes(sl.d.group) ? "" : "hidden";
    }

    // Tween every panel from the current variant to `toKey` by re-rendering the (small) Plot SVGs each
    // frame with vertex-interpolated y against the shared y-axis. The chrome (toggle, legends, axes)
    // stays put; the button state and legends flip immediately to the target.
    function animateTo(toKey) {
        if (toKey === current || !VARIANTS.some((v) => v.key === toKey)) return;
        const from = P;
        const to = VARIANTS.find((v) => v.key === toKey).panels;
        current = toKey;
        P = to;
        styleToggle();
        for (const sl of slots) setLegend(sl.head, sl.d.legend(to));
        const token = ++animToken;
        const t0 = performance.now();
        const step = (now) => {
            if (token !== animToken) return;        // superseded by another toggle or a redraw
            const t = Math.min(1, (now - t0) / TWEEN_MS);
            const fp = t >= 1 ? to : lerpPanels(from, to, easeInOut(t));
            for (const sl of slots) sl.slot.replaceChildren(tipsOverflow(sl.d.plot(sl.width, fp, YDOM[sl.d.key])));
            if (t < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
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
