// Hillside figure: nearly neutral evolution of S9 as a walk along a contour of its fitness landscape, distilled from the
// hillside seam by scripts/build_hillside_figure.py (notes/2026-11-08-s9-hillside-spec.md). A genotype's peak is the
// best residue at every confident site in its own landscape; its altitude is the summed gap to it, in γ, and a site is
// off peak when another residue scores higher. Two rows of three panels:
//   contour  A the contour         every observed tip's fitness relative to its peak, in tree order across
//                                  Actinomycetota (running median, middle 50% and 80%), against the drift–selection
//                                  expectation
//            B the off-peak sites  along the S9 sequence, the share of tips off peak at each site (shaded by the mean
//                                  gap when off)
//            C sites × gap         each tip's altitude as the number of sites off peak times their mean gap: all tips
//                                  (gray density), GTDB families (blue, sized by tips), curves of equal altitude, the
//                                  median tip (ring) and the drift–selection expectation (×)
//   walk     D turnover            mutations closed and opened per fixation at the sites it leaves unchanged: two
//                                  histogram lines over a geometric
//            E elsewhere           mutations closed and opened per unchanged site, by 3D distance from the fixed site,
//                                  against sites ranked from a random other site
//            F couplings           the coupling map from fixations (upper triangle) against 8FR8 contacts (lower)
//
// data = { dataset, label, primary, contour, anatomy, summary, turnover, footprint, coupling }
// opts = { mode?: "inline"|"slide", width?, height?, panels?, letters? }
//   panels: row groups `contour` (A–C) and `walk` (D–F), as steps (e.g. "contour,contour+walk"). letters: true (or
//   "true") letters a subset too.
// Pure: no fetching, no ResizeObserver (the host owns both).
// Returns { element, resize(width?,height?), stepCount, setStep(i), destroy() }.

import * as Plot from "../lib/plot.js";
import { backdrop, buildLegend } from "../lib/colors.js";
import { BLUE, BLUE_RAMP, CLOSED as CLOSED_FILL, GRAY, OPENED as OPENED_FILL, RED, strokeOf } from "../lib/palette.js";
import { parsePanelSteps } from "../lib/steps.js";
import { tipsOverflow } from "../lib/tips.js";

const GAP = 22;            // px between panels
const MIN_PANEL = 220;     // px below which panels stack one-per-row
const MARGIN_BOTTOM = 42;  // px under a panel's x axis (tick labels + axis label)
const MARGIN_LEFT = 56;    // px left of every y axis, so axes line up down each column
const INK = "#333";        // panel letters, rules, frames
const NULL = GRAY.gray;    // expectations and random-site nulls
const OPENED = strokeOf(OPENED_FILL);
const RAMP = [BLUE_RAMP[7], BLUE_RAMP[5], BLUE_RAMP[3], BLUE_RAMP[1]];   // light -> dark: a larger gap when off
const CLOSED = strokeOf(CLOSED_FILL);

const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const minus = (s) => String(s).replace("-", "−");

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 230);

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
        marginTop: 12, marginLeft: MARGIN_LEFT, marginBottom: MARGIN_BOTTOM, marginRight: 10,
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
            if (sw && s.shape === "ring") {
                Object.assign(sw.style, { background: "none", border: `1.5px solid ${s.color}`, borderRadius: "50%" });
            }
        }
        return el;
    }

    // --- A: the contour ---
    const A = data.contour;
    function plotContour(width, height = panelHeight) {
        const q = (k) => A.q[k];
        const pts = A.x.map((x, i) => ({ x, q10: -q("10")[i], q25: -q("25")[i], q50: -q("50")[i], q75: -q("75")[i],
            q90: -q("90")[i] }));
        const lo = -(A.expected.mean + A.expected.sd), hi = -(A.expected.mean - A.expected.sd);
        const span = [{ x: 0 }, { x: A.tips }];
        const ymin = Math.min(...pts.map((d) => d.q90)) - 4;
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "Tips, in tree order", domain: [0, A.tips], ticks: [0, 5000, 10000],
                tickFormat: (v) => v.toLocaleString("en-US") }),
            y: ax({ label: "Fitness relative to the peak (γ)", domain: [ymin, 5], grid: true, ticks: 5,
                tickFormat: (v) => minus(v) }),
            marks: [
                ...axisFrame(),
                Plot.areaY(span, { x: "x", y1: lo, y2: hi, fill: GRAY.wash, fillOpacity: 0.9 }),
                Plot.ruleY([-A.expected.mean], { stroke: NULL, strokeDasharray: "4,3" }),
                Plot.areaY(pts, { x: "x", y1: "q10", y2: "q90", fill: BLUE, fillOpacity: 0.13 }),
                Plot.areaY(pts, { x: "x", y1: "q25", y2: "q75", fill: BLUE, fillOpacity: 0.25 }),
                Plot.line(pts, { x: "x", y: "q50", stroke: BLUE, strokeWidth: 1.6 }),
                Plot.ruleY([0], { stroke: INK, strokeDasharray: "4,3" }),
                Plot.text(["peak"], { x: 0, y: 0, text: (d) => d, textAnchor: "start", lineAnchor: "bottom", dx: 4, dy: -2,
                    fill: INK, fontSize: 10.5 }),
                Plot.tip(pts, Plot.pointerX({ x: "x", y: "q50",
                    title: (d) => `around tip ${d.x.toLocaleString("en-US")}\n`
                        + `median ${(-d.q50).toFixed(1)} γ below the peak\n`
                        + `middle 50%: ${(-d.q25).toFixed(1)} to ${(-d.q75).toFixed(1)}` })),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendContour() {
        return legend([
            { key: "m", color: BLUE, label: "tips: median, middle 50% and 80%", shape: "line" },
            { key: "e", color: NULL, label: "drift–selection expectation", shape: "line", dash: true },
        ]);
    }

    // --- B: the off-peak sites along the sequence ---
    const B = data.anatomy;
    function plotSites(width, height = panelHeight) {
        const sites = B.sites.map(([res, share, gap]) => ({ res, share, gap: gap ?? 0 }));
        const top = Math.max(...sites.map((d) => d.share)) * 1.05;
        const resMin = Math.min(...sites.map((d) => d.res)), resMax = Math.max(...sites.map((d) => d.res));
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "S9 residue", domain: [resMin - 1, resMax + 1], ticks: [40, 80, 120] }),
            y: ax({ label: "Share of tips off peak", domain: [0, top], grid: true, ticks: 5,
                tickFormat: (v) => pct(v) }),
            color: { type: "linear", domain: [0, 4], range: [RAMP[0], RAMP[3]], clamp: true, interpolate: "rgb" },
            marks: [
                ...axisFrame(),
                Plot.rectY(sites, { x1: (d) => d.res - 0.45, x2: (d) => d.res + 0.45, y: "share", fill: "gap", tip: "x",
                    title: (d) => `residue ${d.res}\noff peak in ${pct(d.share, 1)} of tips\n`
                        + `by ${d.gap.toFixed(2)} γ when off` }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendSites() {
        return legend([
            { key: "s", color: RAMP[2], label: "share of tips off peak" },
        ]);
    }

    // --- C: the altitude as sites off peak times their mean gap ---
    const Sm = data.summary;
    function plotSummary(width, height = panelHeight) {
        const xmax = 34, ymax = 3.6;
        const cells = Sm.density.cells.filter(([k, g]) => k <= xmax && g < ymax)
            .map(([k, g, n]) => ({ x1: k - 0.5, x2: k + 0.5, y1: g, y2: g + Sm.density.gap_step, n }));
        const contour = (D) => Array.from({ length: 60 }, (_, i) => {
            const x = D / ymax + (i / 59) * (xmax - D / ymax);
            return { x, y: D / x, D };
        });
        const contours = [10, 25, 50].flatMap(contour);
        const fams = Sm.families;
        const big = [...fams].sort((a, b) => b.tips - a.tips).slice(0, 2).map((f) => f.family);
        const ext = [fams[0], fams[fams.length - 1]].map((f) => f.family);
        const labeled = fams.filter((f) => big.includes(f.family) || ext.includes(f.family));
        const typical = { x: Sm.k_median, y: Sm.D_median / Sm.k_median };
        // place each label above, below, left or right of its point: the first spot inside the plot area that clears
        // the family points, the median tip and the labels already placed (pixel boxes, about 5.4 px per character at
        // 9.5 px). When none is clear, the nearest clear box farther out, joined to its point by a leader line.
        const ml = MARGIN_LEFT, mr = 10, mt = 12, pw = width - ml - mr, ph = height - mt - MARGIN_BOTTOM;
        const px = (k) => ml + (k / xmax) * pw, py = (g) => mt + (1 - g / ymax) * ph;
        const unpx = (X, Y) => ({ x: ((X - ml) / pw) * xmax, y: (1 - (Y - mt) / ph) * ymax });
        const rad = (t) => Math.sqrt(t / Math.max(...fams.map((f) => f.tips))) * 9;
        // the equal-altitude labels at the right edge (about 5.7 px per character at 10 px)
        const boxes = [10, 25, 50].map((D) => [ml + pw - 2 - `${D} γ`.length * 5.7, py(D / xmax) - 12, ml + pw - 2,
            py(D / xmax)]);
        const obstacles = [...fams.map((g) => ({ f: g, x: px(g.k), y: py(g.gap), r: rad(g.tips) })),
            { x: px(typical.x), y: py(typical.y), r: 8 }];                       // the median tip's ring and the ×
        const placed = labeled.map((f) => {
            const w = f.family.length * 5.4, h = 11, x = px(f.k), y = py(f.gap), r = rad(f.tips) + 3;
            // above and below may slide sideways to stay inside the plot area
            const cx = Math.min(Math.max(x, ml + 2 + w / 2), ml + pw - w / 2);
            const spots = [
                { anchor: "middle", dx: cx - x, dy: -(r + h / 2), box: [cx - w / 2, y - r - h, cx + w / 2, y - r] },
                { anchor: "middle", dx: cx - x, dy: r + h / 2, box: [cx - w / 2, y + r, cx + w / 2, y + r + h] },
                { anchor: "end", dx: -r, dy: 0, box: [x - r - w, y - h / 2, x - r, y + h / 2] },
                { anchor: "start", dx: r, dy: 0, box: [x + r, y - h / 2, x + r + w, y + h / 2] },
            ];
            const inside = (b) => b[0] >= ml + 2 && b[2] <= ml + pw && b[1] >= mt && b[3] <= mt + ph;
            const hits = (b, own = false) => boxes.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])
                || obstacles.some((o) => (own || o.f !== f) && o.x + o.r > b[0] && o.x - o.r < b[2] && o.y + o.r > b[1]
                    && o.y - o.r < b[3]);
            const far = () => {                                                  // on a 2 px grid, nearest first
                let best = null;
                for (let dy = -60; dy <= 60; dy += 2) for (let dx = -100; dx <= 100; dx += 2) {
                    const box = [x + dx - w / 2, y + dy - h / 2, x + dx + w / 2, y + dy + h / 2];
                    if (!inside(box) || hits(box, true)) continue;
                    const nx = Math.min(Math.max(x, box[0]), box[2]), ny = Math.min(Math.max(y, box[1]), box[3]);
                    const d = Math.hypot(nx - x, ny - y);
                    if (!best || d < best.d) best = { anchor: "middle", dx, dy, box, d, nx, ny };
                }
                return best;
            };
            const spot = spots.find((sp) => inside(sp.box) && !hits(sp.box)) ?? far()
                ?? spots.find((sp) => inside(sp.box)) ?? spots[0];
            boxes.push(spot.box);
            let lead = null;
            if (spot.d) {                  // placed farther out: from the edge of its point to the nearest point of its box
                const r0 = rad(f.tips) / spot.d;
                const a = unpx(x + (spot.nx - x) * r0, y + (spot.ny - y) * r0), b = unpx(spot.nx, spot.ny);
                lead = { x1: a.x, y1: a.y, x2: b.x, y2: b.y };
            } else if (spot.anchor === "middle" && Math.abs(spot.dx) > 6) {    // slid sideways: to the near edge of its box
                const b = unpx(x + spot.dx, spot.dy < 0 ? spot.box[3] : spot.box[1]);
                lead = { x1: f.k, y1: f.gap, x2: b.x, y2: b.y };
            }
            return { family: f.family, x: f.k, y: f.gap, anchor: spot.anchor, dx: spot.dx, dy: spot.dy, lead };
        });
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "Sites off peak", domain: [0, xmax], ticks: [0, 10, 20, 30] }),
            y: ax({ label: "Mean gap per off-peak site (γ)", domain: [0, ymax], grid: true, ticks: 4 }),
            opacity: { domain: [0, Math.max(...cells.map((d) => d.n))], range: [0, 0.55] },
            r: { type: "sqrt", domain: [0, Math.max(...fams.map((f) => f.tips))], range: [0, 9] },
            marks: [
                ...axisFrame(),
                Plot.rect(cells, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: GRAY.muted, fillOpacity: "n" }),
                Plot.line(contours, { x: "x", y: "y", z: "D", stroke: NULL, strokeWidth: 1.2, strokeDasharray: "4,3" }),
                Plot.text([10, 25, 50], { x: xmax, y: (D) => D / xmax, text: (D) => `${D} γ`, textAnchor: "end", dy: -6,
                    dx: -2, fill: "#666", fontSize: 10, stroke: bg, strokeWidth: 3 }),
                Plot.dot(fams, { x: "k", y: "gap", r: "tips", fill: BLUE, fillOpacity: 0.85, stroke: bg, strokeWidth: 0.8,
                    tip: true,
                    title: (f) => `${f.family} (${f.order})\n${f.tips.toLocaleString("en-US")} tips\n`
                        + `${f.k.toFixed(1)} sites off peak × ${f.gap.toFixed(2)} γ\n`
                        + `= ${f.D.toFixed(1)} γ below the peak` }),
                Plot.link(placed.filter((d) => d.lead).map((d) => d.lead), { x1: "x1", y1: "y1", x2: "x2", y2: "y2",
                    stroke: GRAY.muted, strokeWidth: 0.8 }),
                // Plot's textAnchor, dx and dy are per-mark constants, not channels: one text mark per label
                ...placed.map((d) => Plot.text([d], { x: "x", y: "y", text: "family", textAnchor: d.anchor, dx: d.dx,
                    dy: d.dy, fontSize: 9.5, fill: INK, stroke: bg, strokeWidth: 3 })),
                Plot.dot([typical], { x: "x", y: "y", r: 6.5, fill: "none", stroke: INK, strokeWidth: 1.6 }),
                Plot.dot([Sm.expected], { x: "k", y: "gap", r: 6, symbol: "times", stroke: GRAY.muted, strokeWidth: 2 }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendSummary() {
        return legend([
            { key: "f", color: BLUE, label: "GTDB families", shape: "dot" },
            { key: "t", color: INK, label: "median tip", shape: "ring" },
            { key: "e", color: GRAY.muted, label: "drift–selection (×)", shape: "line" },
        ]);
    }

    // --- D: the available set turns over ---
    const T = data.turnover;
    function plotTurnover(width, height = panelHeight) {
        const K = T.hist.closed.length - 1;
        const lab = (k) => (k === K ? `${K}+` : String(k));
        const pts = (key) => T.hist[key].map((y, k) => ({ k, y }));
        const cl = pts("closed"), op = pts("opened");
        const geo = T.geometric.map((y, k) => ({ k, y }));
        const top = Math.max(...cl.map((d) => d.y), ...op.map((d) => d.y), ...geo.map((d) => d.y)) * 1.05;
        const x0 = -0.4, x1 = K + 0.4;
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "Closed or opened per fixation", domain: [x0, x1], ticks: [0, 2, 4, 6, K],
                tickFormat: lab }),
            y: ax({ label: "Share of fixations", domain: [0, top], grid: true, ticks: 5, tickFormat: (v) => pct(v) }),
            marks: [
                ...axisFrame(),
                Plot.line(geo, { x: "k", y: "y", stroke: NULL, strokeWidth: 1.6, strokeDasharray: "4,3" }),
                Plot.line(cl, { x: "k", y: "y", stroke: CLOSED, strokeWidth: 1.8, dx: -2 }),
                Plot.line(op, { x: "k", y: "y", stroke: OPENED, strokeWidth: 1.8, dx: 2 }),
                Plot.dot(cl, { x: "k", y: "y", fill: CLOSED, r: 3, dx: -2 }),
                Plot.dot(op, { x: "k", y: "y", fill: OPENED, r: 3, dx: 2 }),
                // one tip mark over the three series: a mark's own tip does not give way to another mark's
                Plot.tip([
                    ...geo.map((d) => ({ ...d,
                        tip: `geometric, mean ${T.pooled_mean.toFixed(2)}\n${pct(d.y, 1)} at ${lab(d.k)}` })),
                    ...cl.map((d) => ({ ...d, tip: `closed\n${pct(d.y, 1)} of fixations close ${lab(d.k)}` })),
                    ...op.map((d) => ({ ...d, tip: `opened\n${pct(d.y, 1)} of fixations open ${lab(d.k)}` })),
                ], Plot.pointer({ x: "k", y: "y", title: "tip" })),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendTurnover() {
        return legend([
            { key: "c", color: CLOSED, label: `closed (mean ${T.closed[0].toFixed(2)})`, shape: "line" },
            { key: "o", color: OPENED, label: `opened (mean ${T.opened[0].toFixed(2)})`, shape: "line" },
            { key: "g", color: NULL, label: "geometric", shape: "line", dash: true },
        ]);
    }

    // --- E: what a step opens and closes elsewhere ---
    const E = data.footprint;
    const SHORT = ["< 5 Å", "5–10 Å", "≥ 10 Å"];
    function plotFootprint(width, height = panelHeight) {
        const w = 0.32;
        const rows = E.classes.flatMap((c, i) => [
            { i, kind: "closed", x1: i - w, x2: i, v: c.closed, nul: c.null_closed, label: c.label },
            { i, kind: "opened", x1: i, x2: i + w, v: c.opened, nul: c.null_opened, label: c.label },
        ]);
        const ymax = Math.max(...rows.map((d) => d.v[2])) * 1.12;
        const svg = Plot.plot(base(width, { height,
            x: ax({ label: "3D distance from the fixed site", domain: [-0.6, E.classes.length - 0.4],
                ticks: E.classes.map((_, i) => i), tickFormat: (i) => SHORT[i] ?? "" }),
            y: ax({ label: "Closed or opened per site", domain: [0, ymax], grid: true, ticks: 5,
                tickFormat: (v) => v.toFixed(2) }),
            marks: [
                ...axisFrame(),
                Plot.rectY(rows, { x1: "x1", x2: "x2", y: (d) => d.v[0], insetLeft: 1, insetRight: 1,
                    fill: (d) => (d.kind === "closed" ? CLOSED_FILL : OPENED_FILL),
                    tip: true,
                    title: (d) => `${d.label}\n${d.v[0].toFixed(4)} ${d.kind} per site per fixation\n`
                        + `[${d.v[1].toFixed(4)}, ${d.v[2].toFixed(4)}]\nrandom site ${d.nul[0].toFixed(4)}` }),
                Plot.ruleX(rows, { x: (d) => (d.x1 + d.x2) / 2, y1: (d) => d.v[1], y2: (d) => d.v[2], stroke: INK,
                    strokeWidth: 1.2 }),
                Plot.ruleY(rows, { x1: "x1", x2: "x2", y: (d) => d.nul[0], stroke: NULL, strokeWidth: 2.2 }),
            ] }));
        svg.style.display = "block";
        return svg;
    }
    function legendFootprint() {
        return legend([
            { key: "c", color: CLOSED, label: "closed" },
            { key: "o", color: OPENED_FILL, label: "opened" },
            { key: "n", color: NULL, label: "random site", shape: "line" },
        ]);
    }

    // --- F: couplings are contacts ---
    const F = data.coupling;
    function plotCoupling(width, height = panelHeight) {
        const n = F.residues.length;
        const mt = 12, mb = MARGIN_BOTTOM, ml = MARGIN_LEFT;
        const side = Math.max(120, Math.min(width - ml - 10, height - mt - mb));
        const mr = Math.max(10, width - ml - side);
        const top = F.top.map(([i, j, contact]) => ({ i, j, contact }));
        const marked = new Map(top.map((d) => [`${d.i},${d.j}`, d.contact]));    // the strongest pairs, ringed
        const upper = F.upper.filter(([, , v]) => v > 0.01).map(([i, j, v]) => ({ i, j, v }));   // white below 0.01
        const lower = F.lower.map(([i, j, d]) => ({ i, j, d }));
        const res = (i) => F.residues[Math.round(i)] ?? "";
        const ticks = F.residues.map((r, i) => (r != null && r % 40 === 0 ? i : null)).filter((i) => i != null);
        const svg = Plot.plot({ ...base(width, { height, marginTop: mt, marginBottom: mb, marginLeft: ml, marginRight: mr }),
            x: ax({ label: "S9 residue", domain: [0, n], ticks, tickFormat: res }),
            y: ax({ label: "S9 residue", domain: [0, n], reverse: true, ticks, tickFormat: res }),
            color: { type: "linear", domain: [0, 0.5], range: ["#ffffff", BLUE_RAMP[0]], clamp: true, interpolate: "rgb" },
            marks: [
                Plot.rect(lower, { x1: "i", x2: (d) => d.i + 1, y1: "j", y2: (d) => d.j + 1,
                    fill: (d) => (d.d < 5 ? INK : GRAY.line) }),
                Plot.rect(upper, { x1: "j", x2: (d) => d.j + 1, y1: "i", y2: (d) => d.i + 1, fill: "v",
                    tip: { maxRadius: 12 },
                    title: (d) => {
                        const contact = marked.get(`${d.i},${d.j}`);
                        return `residues ${res(d.i)} and ${res(d.j)}\ncoupling ${d.v.toFixed(3)}`
                            + (contact == null ? "" : `\n${contact ? "in contact" : "not in contact"} in 8FR8`);
                    } }),
                Plot.dot(top, { x: (d) => d.j + 0.5, y: (d) => d.i + 0.5, r: 4.5, fill: "none",
                    stroke: (d) => (d.contact ? INK : RED), strokeWidth: 1.4 }),
                Plot.frame({ stroke: INK }),
            ] });
        svg.style.display = "block";
        return svg;
    }
    function legendCoupling() {
        return legend([
            { key: "u", color: BLUE_RAMP[2], label: "coupling (upper)" },
            { key: "l", color: INK, label: "contact (lower)" },
            { key: "c", color: INK, label: "top 25: contact", shape: "ring" },
            { key: "n", color: RED, label: "not", shape: "ring" },
        ]);
    }

    // Two row groups (opts.panels): contour (A–C) and walk (D–F).
    const ROWS = [
        { group: "contour", panels: [
            { key: "contour", plot: plotContour, legend: legendContour },
            { key: "sites", plot: plotSites, legend: legendSites },
            { key: "summary", plot: plotSummary, legend: legendSummary },
        ] },
        { group: "walk", panels: [
            { key: "turnover", plot: plotTurnover, legend: legendTurnover },
            { key: "footprint", plot: plotFootprint, legend: legendFootprint },
            { key: "coupling", plot: plotCoupling, legend: legendCoupling },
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
        // equal columns in every row: with one left margin, the y axes line up down each column
        const cellRows = rows.map(({ panels: row }) => {
            const avail = Math.max(MIN_PANEL, totalWidth) - GAP * (row.length - 1);
            const width = Math.floor(avail / row.length);
            const grid = document.createElement("div");
            Object.assign(grid.style, { display: "grid", gap: `${GAP}px`, alignItems: "start",
                gridTemplateColumns: `repeat(${row.length}, minmax(0, 1fr))` });
            const cells = row.map((p) => {
                const c = cell(LETTER[p.key], p.legend?.());
                c.slot.appendChild(tipsOverflow(p.plot(width)));
                grid.append(c.el);
                return c;
            });
            stack.append(grid);
            return cells;
        });
        rowEls = rows.map((r, k) => ({ group: r.group, el: stack.children[k] }));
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
