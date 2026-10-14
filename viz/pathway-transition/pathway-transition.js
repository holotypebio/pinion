// Pathway-transition figure: fitness effects of rbcL substitutions around independent origins of a CO2-
// concentrating pathway (C3->C4, C3->CAM, C3->C3-C4), distilled by rubisco/scripts/pathway_transition.py.
//
// Main panels (opts.panels = "main", default):
//   A fixed-γ violins at x_-10..x_+10 (x_0 = transition branch), origin-weighted, internal branches; placebo
//     median + 95% band (grey); ranks with < 10 origins faded; n origins above each violin
//   B three-bin contrasts (pre x_-5..-1, x_0, post x_+1..+5): median γ minus matched placebo, bootstrap 95% CI,
//     primary + sensitivities
//   C sister contrast: median post-side γ of each origin's target subtree vs its C3 sister clade(s)
//   D model-free timing: convergent states first gained in each window, observed vs placebo expectation
// Supplementary panels (opts.panels = "supp"):
//   E timing table: where each convergent / literature state first appears, per origin (grouped by family)
//   F nonsynonymous / synonymous ratio per window vs placebo
//   G priming: model γ of the later-gained convergent states at ancestors above the pivot, minus placebo
//
// Selection panels (opts.panels = "selection"; data.selection from rubisco/scripts/selection_shift.py):
//   H Kimura comparison: observed / expected nonsyn fixations per γ bin under the C3 reference landscape (post
//     window), origins vs matched placebo, by site class; lines = each set's fitted (k, ε, r) curve; C3 terminal
//     branches and the heterotroph control for what relaxation looks like
//   I departures from the C3 landscape, origins minus placebo: log ratio for k, r, A, difference for ε, by window,
//     for this target, the other target, the heterotroph control and the placebo self-test
//   J rate by synonymous time since the origin: A (origins / placebo) with the null ±1.96 sd (power simulation)
//   K convergent states, γ-free: ω_gain and ω_loss per state (1 = neutral) for origins (leave-one-out), placebo
//     and the C3 background
//   L state sets: origins' gains and losses against the placebo rate of each state (state-standardized log O/E);
//     MK split, α and hitchhiking below
//   M power: how often each planted departure is detected on the real post-window branches
//
// opts = { mode?: "inline"|"slide", width?, height?, panels?: "main"|"supp"|"selection", ymin?, ymax?, dmax? }
//   ymin / ymax: γ window of panel A (default [-20, 25]); dmax: half-width of panel B's Δ axis (default 12).
// Pure: no fetching, no ResizeObserver (the host owns both). Returns { element, resize(width?,height?), destroy() }.

import * as Plot from "../lib/plot.js";
import { buildLegend } from "../lib/colors.js";

const GAP = 22;
const MIN_PANEL = 300;
const INK = "#333";
const MUTED = "#8a8f98";
const PLACEBO = "#9aa0a8";
const STATUS = ["pre", "x0", "post", "ancestral", "never"];
const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "") + x.toFixed(d));

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const which = opts.panels ?? "main";
    const axisFont = mode === "slide" ? "13px" : "12px";
    let panelHeight = opts.height ?? (mode === "slide" ? 300 : 270);
    const C = data.colors;
    const T = data.target;
    const yDom = [typeof opts.ymin === "number" ? opts.ymin : -20, typeof opts.ymax === "number" ? opts.ymax : 25];
    const rankLabel = (k) => (k === 0 ? "x₀" : k < 0 ? `−${-k}` : `+${k}`);
    const sideColor = (k) => (k < 0 ? C.pre : k === 0 ? C.x0 : C.post);
    const statusColor = { pre: C.pre, x0: C.x0, post: C.post, ancestral: "#c9ccd1", never: "#f1f2f4" };

    const root = document.createElement("div");
    Object.assign(root.style, { font: "inherit", color: "#1a1a1a" });
    container.appendChild(root);
    let lastWidth = 0;

    const measureWidth = () => Math.max(MIN_PANEL,
        opts.width ?? (Math.floor(container.getBoundingClientRect().width || container.clientWidth) || 900));
    const base = (width, over = {}) => ({
        style: { fontSize: axisFont, background: "transparent" },
        width, height: panelHeight,
        marginTop: 16, marginLeft: 58, marginBottom: 42, marginRight: 14,
        ...over,
    });
    const ax = (o) => ({ labelArrow: "none", labelAnchor: "center", ...o });
    const axisFrame = () => [Plot.frame({ anchor: "left", stroke: INK }), Plot.frame({ anchor: "bottom", stroke: INK })];

    function cell(letter, legendEl, plotEl, span = 1) {
        const c = document.createElement("div");
        Object.assign(c.style, { minWidth: 0, gridColumn: span > 1 ? `span ${span}` : "auto" });
        const head = document.createElement("div");
        Object.assign(head.style, { display: "flex", alignItems: "baseline", columnGap: "12px",
            margin: "0 0 2px 2px", minHeight: "16px" });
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
        return buildLegend({ majorVariants: series.map((s) => s.key), color: (k) => color[k], name: (k) => name[k] },
            { orientation: "horizontal", fontSize: "11.5px", swatch: 10 });
    }
    const sideLegend = () => legend([
        { key: "pre", color: C.pre, label: `before (${data.sources.join("/")})` },
        { key: "x0", color: C.x0, label: "transition branch" },
        { key: "post", color: C.post, label: `after (${T})` },
        { key: "placebo", color: PLACEBO, label: "matched C3 placebo" },
    ]);

    // --- A: violins ---
    function panelViolins(width) {
        const P = data.profile.internal;
        const edges = data.edges;
        const centers = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);
        let dmax = 0;
        for (const d of P.density) if (d) for (const v of d) dmax = Math.max(dmax, v);
        const half = 0.42 / (dmax || 1);
        const area = [], meds = [], tips = [];
        P.ranks.forEach((k, i) => {
            const d = P.density[i];
            if (!d) return;
            const faded = P.n_origins[i] < 10;
            centers.forEach((y, j) => {
                if (y < yDom[0] || y > yDom[1] || d[j] * half < 0.004) return;
                area.push({ k, y, x1: k - d[j] * half, x2: k + d[j] * half, faded });
            });
            meds.push({ k, y: P.median[i], x1: k - 0.32, x2: k + 0.32, faded });
            tips.push({ k, y: P.median[i], n: P.n_origins[i], subs: P.n_subs[i], q25: P.q25[i], q75: P.q75[i],
                fp: P.frac_pos[i], pl: data.profile.internal.placebo.median[i] });
        });
        const pl = P.ranks.map((k, i) => ({ k, m: P.placebo.median[i], lo: P.placebo.lo[i], hi: P.placebo.hi[i] }))
            .filter((d) => d.m != null);
        const marks = [
            ...axisFrame(),
            Plot.ruleY([0], { stroke: INK, strokeOpacity: 0.35 }),
            Plot.areaY(pl, { x: "k", y1: "lo", y2: "hi", fill: PLACEBO, fillOpacity: 0.18, curve: "step" }),
            Plot.line(pl, { x: "k", y: "m", stroke: PLACEBO, strokeWidth: 1.6, strokeDasharray: "4,3", curve: "step" }),
            Plot.ruleX([-0.5, 0.5], { stroke: INK, strokeOpacity: 0.25, strokeDasharray: "2,3" }),
            Plot.areaX(area, { y: "y", x1: "x1", x2: "x2", z: "k", fill: (d) => sideColor(d.k),
                fillOpacity: (d) => (d.faded ? 0.25 : 0.7), stroke: (d) => (d.k === 0 ? "#8a6a14" : "none"),
                strokeWidth: 0.8, curve: "basis" }),
            Plot.ruleY(meds, { y: "y", x1: "x1", x2: "x2", stroke: INK, strokeWidth: 2,
                strokeOpacity: (d) => (d.faded ? 0.4 : 1) }),
            Plot.text(tips, { x: "k", text: (d) => `${d.n}`, frameAnchor: "top", dy: -12, fill: MUTED,
                fontSize: 9.5 }),
            Plot.tip(tips, Plot.pointerX({ x: "k", y: "y", title: (d) =>
                `x ${rankLabel(d.k)}\nmedian γ ${fmt(d.y)} (IQR ${fmt(d.q25)}…${fmt(d.q75)})\n` +
                `frac γ>0 ${d.fp == null ? "–" : d.fp.toFixed(2)}\nplacebo median ${fmt(d.pl)}\n` +
                `${d.n} origins, ${d.subs} substitution weights` })),
        ];
        const el = Plot.plot(base(width, {
            height: panelHeight + 20,
            x: ax({ label: "Substitution rank relative to the first " + T + " node", domain: [-10.6, 10.6],
                ticks: P.ranks.filter((k) => k % 2 === 0), tickFormat: rankLabel }),
            y: ax({ label: "Fixed fitness effect γ", domain: yDom, grid: true }),
            marks,
        }));
        return cell("A", sideLegend(), el, 2);
    }

    // --- B: three-bin contrasts, primary + sensitivities ---
    function panelContrasts(width) {
        const rows = [];
        const shown = data.sensitivity.filter((s) => !s.name.startsWith("test split"));
        const names = shown.map((s) => s.name);
        const xw = opts.dmax ?? 12;
        for (const s of shown) {
            for (const b of ["pre", "x0", "post"]) {
                const r = s[b];
                if (!r || r.delta == null) continue;
                rows.push({ name: s.name, bin: b, d: r.delta, lo: r.ci?.[0], hi: r.ci?.[1], p: r.p,
                    primary: s.name.startsWith("primary"), selftest: s.name.startsWith("self-test") });
            }
        }
        const binLabel = { pre: "pre x₋₅…x₋₁", x0: "x₀", post: "post x₊₁…x₊₅" };
        const binColor = { pre: C.pre, x0: C.x0, post: C.post };
        const el = Plot.plot(base(width, {
            height: Math.max(panelHeight, 18 * names.length + 60), marginLeft: 178,
            fx: { domain: ["pre", "x0", "post"], tickFormat: (b) => binLabel[b], label: null, padding: 0.12 },
            x: ax({ label: "Δ median γ vs placebo (95% CI)", grid: true, domain: [-xw, xw], ticks: [-xw / 2, 0, xw / 2] }),
            y: ax({ domain: names, label: null, tickSize: 0 }),
            marks: [
                Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.ruleY(rows, { fx: "bin", y: "name", x1: "lo", x2: "hi", clip: true, stroke: (d) => binColor[d.bin],
                    strokeOpacity: (d) => (d.selftest ? 0.4 : 0.9), strokeWidth: 1.6 }),
                Plot.dot(rows, { fx: "bin", y: "name", x: "d", clip: true, r: (d) => (d.primary ? 4.5 : 3.2),
                    fill: (d) => (d.selftest ? PLACEBO : binColor[d.bin]), stroke: "white", strokeWidth: 1,
                    tip: true, title: (d) => `${d.name}\n${binLabel[d.bin]}: Δ ${fmt(d.d)} ` +
                        `[${fmt(d.lo)}, ${fmt(d.hi)}], p = ${d.p}` }),
            ],
        }));
        return cell("B", null, el);
    }

    // --- C: sister contrast ---
    function panelSister(width) {
        const S = data.sister;
        const pairs = S.pairs.filter((r) => r.post[0] != null && r.post[1] != null)
            .map((r) => ({ ...r, label: `${r.family} · ${r.origin}`, c4: r.post[0], c3: r.post[1] }))
            .sort((a, b) => (a.c4 - a.c3) - (b.c4 - b.c3));
        const el = Plot.plot(base(width, {
            height: Math.max(panelHeight, 13 * pairs.length + 60), marginLeft: 150,
            x: ax({ label: "Median post-side γ (x₊₁…x₊₅)", grid: true }),
            y: ax({ domain: pairs.map((d) => d.label), label: null, tickSize: 0, tickFormat: (s) => s.split(" · ")[0] }),
            marks: [
                Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.35 }),
                Plot.link(pairs, { y1: "label", y2: "label", x1: "c3", x2: "c4", stroke: MUTED, strokeWidth: 1.2 }),
                Plot.dot(pairs, { y: "label", x: "c3", r: 4, fill: C.pre, stroke: "white" }),
                Plot.dot(pairs, { y: "label", x: "c4", r: 4, fill: C.post, stroke: "white", tip: true,
                    title: (d) => `${d.label}\n${T} subtree ${fmt(d.c4)}\nC3 sister ${fmt(d.c3)}` }),
            ],
        }));
        const s = S.post;
        const leg = legend([{ key: "c4", color: C.post, label: `${T} subtree` },
            { key: "c3", color: C.pre, label: `C3 sister (${T} higher in ${Math.round((s.frac_target_higher ?? 0) * s.n)}/${s.n}, sign p=${s.p_sign})` }]);
        return cell("C", leg, el);
    }

    // --- D: model-free timing (observed vs placebo expectation) ---
    function panelTiming(width) {
        const E = data.timing.enrichment;
        const sets = [["loo_convergent", `${T}-convergent states (leave-one-out)`],
            ["C4_convergent", "C4-convergent states"], ["literature", "literature (C4) states"]]
            .filter(([k]) => E[k] && E[k].n_states_per_origin > 0);
        const rows = [];
        for (const [key, lab] of sets) {
            const e = E[key];
            if (!e) continue;
            for (const w of ["pre", "x0", "post"]) {
                rows.push({ set: lab, w, kind: "observed", v: e[w].real, p: e[w].p, ci: e[w].ci, ex: e[w].excess });
                rows.push({ set: lab, w, kind: "placebo", v: e[w].placebo });
            }
        }
        const wColor = { pre: C.pre, x0: C.x0, post: C.post };
        const el = Plot.plot(base(width, {
            fx: { domain: sets.map((s) => s[1]), label: null, padding: 0.15 },
            x: { domain: ["pre", "x0", "post"], tickFormat: (w) => (w === "x0" ? "x₀" : w), label: null, padding: 0.2 },
            y: ax({ label: "States first gained (sum over origins)", grid: true }),
            marks: [
                ...axisFrame(),
                Plot.barY(rows.filter((d) => d.kind === "placebo"), { fx: "set", x: "w", y: "v", fill: PLACEBO,
                    fillOpacity: 0.45, insetLeft: 2, insetRight: 2 }),
                Plot.barY(rows.filter((d) => d.kind === "observed"), { fx: "set", x: "w", y: "v",
                    fill: (d) => wColor[d.w], insetLeft: 9, insetRight: 9, tip: true,
                    title: (d) => `${d.set}, ${d.w}\nobserved ${d.v}\nexcess ${fmt(d.ex, 1)} [${d.ci?.map((x) => fmt(x, 1)).join(", ")}]\np = ${d.p}` }),
            ],
        }));
        const leg = legend([{ key: "obs", color: "#555", label: "origins (observed; coloured by window)" },
            { key: "pl", color: PLACEBO, label: "matched C3 placebo (expected)" }]);
        return cell("D", leg, el, 2);
    }

    // --- E: timing table ---
    function panelTable(width) {
        const tm = data.timing;
        const nShow = Math.min(tm.panel.length, 14);
        const states = tm.panel.slice(0, nShow).concat(tm.panel.slice(nShow).filter((s) =>
            (data.convergence.literature || []).some(([c, a]) => `${a}${c}` === s)));
        const order = data.origins.map((o, i) => ({ i, fam: o.family, node: o.node }))
            .sort((a, b) => (a.fam || "").localeCompare(b.fam || "") || a.i - b.i);
        const cells = [];
        for (const o of order) {
            const row = tm.rows[o.i];
            for (const s of states) {
                const j = tm.panel.indexOf(s);
                const c = row[j];
                cells.push({ origin: `${o.fam} · ${o.node}`, state: s, ...c });
            }
        }
        const el = Plot.plot(base(width, {
            height: Math.max(panelHeight, 12 * order.length + 70), marginLeft: 150, marginBottom: 50,
            x: { domain: states, label: null, tickRotate: -45 },
            y: { domain: order.map((o) => `${o.fam} · ${o.node}`), label: null, tickFormat: (s) => s.split(" · ")[0], tickSize: 0 },
            marks: [
                Plot.cell(cells, { x: "state", y: "origin", fill: (d) => statusColor[d.status], inset: 0.5, tip: true,
                    title: (d) => `${d.origin}\n${d.state}: ${d.status}${d.rank != null ? ` (rank ${d.rank})` : ""}\n` +
                        `freq ${T} tips ${d.f_target ?? "–"} · C3 sister tips ${d.f_sister ?? "–"}` }),
            ],
        }));
        return cell("E", legend(STATUS.map((s) => ({ key: s, color: statusColor[s], label: s === "x0" ? "transition branch" : s }))), el, 2);
    }

    // --- F: nonsyn/syn ---
    function panelOmega(width) {
        const O = data.omega;
        const rows = ["pre", "x0", "post"].flatMap((w) => [
            { w, kind: `origins (${T})`, v: O[w].real, p: O[w].p, ci: O[w].ci, lr: O[w].log_ratio },
            { w, kind: "placebo", v: O[w].placebo }]);
        const wColor = { pre: C.pre, x0: C.x0, post: C.post };
        const el = Plot.plot(base(width, {
            x: { domain: ["pre", "x0", "post"], tickFormat: (w) => (w === "x0" ? "x₀" : w), label: null, padding: 0.25 },
            y: ax({ label: "Nonsynonymous / synonymous substitutions", grid: true }),
            marks: [
                ...axisFrame(),
                Plot.barY(rows.filter((d) => d.kind === "placebo"), { x: "w", y: "v", fill: PLACEBO, fillOpacity: 0.45,
                    insetLeft: 4, insetRight: 4 }),
                Plot.barY(rows.filter((d) => d.kind !== "placebo"), { x: "w", y: "v", fill: (d) => wColor[d.w],
                    insetLeft: 14, insetRight: 14,
                    tip: true, title: (d) => `${d.w}: ${d.v?.toFixed(3)}\nlog ratio vs placebo ${fmt(d.lr)} ` +
                        `[${d.ci?.map((x) => fmt(x)).join(", ")}], p = ${d.p}` }),
            ],
        }));
        return cell("F", legend([{ key: "o", color: "#555", label: "origins (coloured by window)" },
            { key: "p", color: PLACEBO, label: "matched placebo" }]), el);
    }

    // --- G: priming ---
    function panelPriming(width) {
        const pr = data.priming;
        let el;
        if (!pr) {
            el = document.createElement("div");
            el.textContent = "priming: no candidate dump for this dataset";
            Object.assign(el.style, { color: MUTED, fontSize: "12px", padding: "40px 12px" });
        } else {
            const S = pr.summary;
            const pts = S.depth.map((d, i) => ({ d, v: S.median_delta[i], n: S.n[i] })).filter((p) => p.v != null);
            el = Plot.plot(base(width, {
                x: ax({ label: "Branches above the first " + T + " node (0 = the node itself)", reverse: true,
                    ticks: S.depth }),
                // at least ±1 γ, so a small flat offset does not read as a trend
                y: ax({ label: "Δ predicted γ of later-gained state vs placebo", grid: true,
                    domain: [Math.min(-1, ...pts.map((p) => p.v)), Math.max(1, ...pts.map((p) => p.v))] }),
                marks: [
                    ...axisFrame(),
                    Plot.ruleY([0], { stroke: INK, strokeOpacity: 0.4 }),
                    Plot.line(pts, { x: "d", y: "v", stroke: C.post, strokeWidth: 2 }),
                    Plot.dot(pts, { x: "d", y: "v", fill: C.post, r: 4, stroke: "white", tip: true,
                        title: (p) => `depth ${p.d}: median Δγ ${fmt(p.v)} (n=${p.n})` }),
                ],
            }));
        }
        return cell("G", null, el);
    }

    // ---------------------------------------------------------------- selection panels
    const SEL = data.selection;
    const TB = SEL?.this ? SEL.targets[SEL.this] : null;
    const HET = "#7B5EA7";
    const PARAMS = [["k_rest", "k, rest", "log ratio"], ["k_site", "k, active site", "log ratio"],
        ["r_site", "r, active site", "log ratio"], ["eps_rest", "ε, rest (×10⁻³)", "difference"],
        ["A", "A, short branches", "log ratio"], ["A_all", "A, all branches", "log ratio"]];
    const binLabels = (edges) => edges.slice(0, -1).map((e, i) => {
        const h = edges[i + 1];
        return e == null ? `<${h}` : h == null ? `≥${e}` : `${e}…${h}`;
    });
    function note(text) {
        const el = document.createElement("div");
        el.textContent = text;
        Object.assign(el.style, { color: MUTED, fontSize: "12px", padding: "40px 12px" });
        return el;
    }

    // --- H: Kimura comparison ---
    function panelKimura(width) {
        const W = TB.oe.lineage ?? TB.oe.post;
        const labs = binLabels(W.edges);
        const cls = ["rest of protein", "active site"];
        const rows = [], lines = [];
        const add = (set, blk, fitLine) => {
            if (!blk) return;
            for (const c of [0, 1]) blk.O[c].forEach((o, b) => {
                const e = blk.E_ref[c][b];
                if (!(e >= 2)) return;                               // too few expected fixations to read
                const r = { set, cls: cls[c], bin: labs[b], oe: o / e, O: o, E: e, fit: blk.E_fit ? blk.E_fit[c][b] / e : null };
                rows.push(r);
                if (fitLine && r.fit != null) lines.push(r);
            });
        };
        add("origins", W.real, true);
        add("placebo", W.placebo, true);
        add("C3 terminal", SEL.reference.oe_terminal, false);
        add("heterotroph", SEL.targets.heterotroph?.oe?.clade?.real, false);
        const color = { origins: C.post, placebo: PLACEBO, "C3 terminal": MUTED, heterotroph: HET };
        const ymax = Math.min(4, Math.max(2, ...rows.filter((r) => r.set !== "C3 terminal").map((r) => r.oe)));
        const el = Plot.plot(base(width, {
            height: panelHeight + 30, marginBottom: 58,
            fx: { domain: cls, label: null, padding: 0.08 },
            x: { domain: labs, label: "Fitness effect γ of the fixed substitution (C3 reference landscape)", tickRotate: -40 },
            y: ax({ label: "Observed / expected fixations", grid: true, domain: [0, ymax] }),
            color: { domain: Object.keys(color), range: Object.values(color) },
            marks: [
                Plot.ruleY([1], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.line(rows.filter((r) => r.set === "C3 terminal"), { fx: "cls", x: "bin", y: (d) => Math.min(d.oe, ymax),
                    stroke: MUTED, strokeDasharray: "4,3", strokeWidth: 1.4 }),
                Plot.line(rows.filter((r) => r.set === "heterotroph"), { fx: "cls", x: "bin", y: (d) => Math.min(d.oe, ymax),
                    stroke: HET, strokeWidth: 1.2, strokeOpacity: 0.8 }),
                Plot.line(lines, { fx: "cls", x: "bin", y: "fit", z: "set", stroke: (d) => color[d.set], strokeWidth: 2 }),
                Plot.dot(rows.filter((r) => r.set === "origins" || r.set === "placebo"), { fx: "cls", x: "bin",
                    y: (d) => Math.min(d.oe, ymax), r: (d) => Math.max(2.5, Math.min(7, Math.sqrt(d.E) * 1.2)),
                    fill: (d) => color[d.set], stroke: "white", strokeWidth: 1, tip: true,
                    title: (d) => `${d.set}, ${d.cls}, γ ${d.bin}\nobserved ${d.O.toFixed(1)} / expected ${d.E.toFixed(1)} = ` +
                        `${d.oe.toFixed(2)}\nfitted curve ${d.fit == null ? "–" : d.fit.toFixed(2)}` }),
            ],
        }));
        const leg = legend([{ key: "o", color: C.post, label: `${T} lineages, short branches (dots: O/E; line: fitted curve)` },
            { key: "p", color: PLACEBO, label: "matched C3 placebo" },
            { key: "t", color: MUTED, label: "C3 terminal branches" },
            { key: "h", color: HET, label: "heterotroph clades" }]);
        return cell("H", leg, el, 2);
    }

    // --- I: departures forest ---
    function panelForest(width) {
        const rows = [];
        const winColor = { pre: C.pre, x0: C.x0, post: C.post, lineage: C.post, terminal: C.post };
        const winLabel = { pre: "pre (5 branches)", x0: "x₀", post: "post (depth 1–5)", lineage: "lineage (x₀ + subtree)",
            terminal: "terminal branches", clade: "whole clade" };
        const famLabel = { post: "post", lineage: "lineage" };
        const push = (label, blk, color, faded = false, blkAll = null) => {
            if (!blk && !blkAll) return;
            for (const [k] of PARAMS) {
                const r = k === "A_all" ? blkAll?.A : blk?.[k];
                if (!r || r.delta == null) continue;
                const sc = k.startsWith("eps") ? 1000 : 1;
                rows.push({ label, k, d: r.delta * sc, lo: r.ci?.[0] * sc, hi: r.ci?.[1] * sc, p: r.p, color, faded,
                    real: r.real, placebo: r.placebo, n: (k === "A_all" ? blkAll : blk).n_nonsyn });
            }
        };
        for (const w of ["pre", "x0", "post", "lineage", "terminal"])
            push(`${T} · ${winLabel[w]}`, TB.windows[w], winColor[w], w === "terminal", TB.windows_all?.[w]);
        for (const w of ["post", "lineage"])
            push(`${T} · ${famLabel[w]} vs family C3`, TB.family?.[w], winColor[w], true, TB.family_all?.[w]);
        for (const [name, blk] of Object.entries(SEL.targets)) {
            if (name === SEL.this) continue;
            if (name === "heterotroph") push("heterotroph · whole clade", blk.windows.clade, HET, false, blk.windows_all?.clade);
            else for (const w of ["post", "lineage"]) push(`${name} · ${winLabel[w]}`, blk.windows[w], "#555", false, blk.windows_all?.[w]);
        }
        push("placebo self-test · post", TB.placebo_self_test ?? SEL.targets.C4?.placebo_self_test, PLACEBO);
        const labels = [...new Set(rows.map((r) => r.label))];
        const wrap = document.createElement("div");
        Object.assign(wrap.style, { display: "flex", gap: "4px" });
        const each = Math.floor((width - 228) / PARAMS.length) - 4;
        PARAMS.forEach(([k, title, kind], i) => {
            const rs = rows.filter((r) => r.k === k);
            const span = Math.max(0.2, ...rs.flatMap((r) => [Math.abs(r.lo ?? 0), Math.abs(r.hi ?? 0)]).filter(Number.isFinite));
            const el = Plot.plot(base(each + (i === 0 ? 228 : 0), {
                height: Math.max(panelHeight, 20 * labels.length + 70), marginLeft: i === 0 ? 236 : 8, marginRight: 6,
                x: ax({ label: `${title}: ${kind}`, grid: true, domain: [-span, span], ticks: 3 }),
                y: ax({ domain: labels, label: null, tickSize: 0, axis: i === 0 ? "left" : null }),
                marks: [
                    Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.5 }),
                    Plot.ruleY(rs, { y: "label", x1: "lo", x2: "hi", stroke: "color", strokeOpacity: (d) => (d.faded ? 0.45 : 0.9),
                        strokeWidth: 1.6 }),
                    Plot.dot(rs, { y: "label", x: "d", fill: "color", fillOpacity: (d) => (d.faded ? 0.5 : 1), r: 4,
                        stroke: "white", tip: true, title: (d) => `${d.label}\n${title}: origins ${d.real} vs placebo ` +
                            `${d.placebo}\nΔ ${fmt(d.d, 3)} [${fmt(d.lo, 3)}, ${fmt(d.hi, 3)}], p = ${d.p}\nnonsyn ${d.n?.[0]} / ${d.n?.[1]}` }),
                ],
            }));
            wrap.append(el);
        });
        return cell("I", null, wrap, 2);
    }

    // --- J: rate by synonymous time ---
    function panelTime(width) {
        // all branches (filled; the rate test keeps long branches) and short branches only (open)
        const nullSd = (TB.power ?? SEL.targets.C4?.power)?.time_bins_null ?? {};
        const rows = [];
        for (const [set, W, T_] of [["all", TB.windows_all ?? TB.windows, TB.time], ["short", TB.windows, TB.time_short ?? {}]]) {
            for (const [k, lab, b] of [["x0", "x₀", W.x0], ["T0", "0", T_.T0], ["T1-3", "1–3", T_["T1-3"]],
                ["T4-9", "4–9", T_["T4-9"]], ["T10+", "≥10", T_["T10+"]]]) {
                if (b?.A?.delta == null || !b.A.ci) continue;
                rows.push({ set, k, lab, r: Math.exp(b.A.delta), lo: Math.exp(b.A.ci[0]), hi: Math.exp(b.A.ci[1]),
                    p: b.A.p, real: b.A.real, placebo: b.A.placebo, n: b.n_nonsyn,
                    nlo: set === "all" && nullSd[k] ? Math.exp(-1.96 * nullSd[k].sd_log_A) : null,
                    nhi: set === "all" && nullSd[k] ? Math.exp(1.96 * nullSd[k].sd_log_A) : null });
            }
        }
        const el = Plot.plot(base(width, {
            x: { domain: ["x₀", "0", "1–3", "4–9", "≥10"], label: "Synonymous changes between the origin and the branch", padding: 0.3 },
            y: ax({ label: "A, origins / placebo", type: "log", grid: true, domain: [0.25, 4], ticks: [0.25, 0.5, 1, 2, 4],
                tickFormat: (v) => `${v}` }),
            marks: [
                ...axisFrame(),
                Plot.ruleY([1], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.barY(rows.filter((r) => r.nlo != null), { x: "lab", y1: (d) => Math.max(0.25, d.nlo), y2: (d) => Math.min(4, d.nhi),
                    fill: PLACEBO, fillOpacity: 0.3 }),
                Plot.ruleX(rows, { x: "lab", dx: (d) => (d.set === "all" ? -5 : 5), y1: (d) => Math.max(0.25, d.lo),
                    y2: (d) => Math.min(4, d.hi), stroke: (d) => (d.k === "x0" ? C.x0 : C.post), strokeWidth: 2,
                    strokeOpacity: (d) => (d.set === "all" ? 1 : 0.5) }),
                Plot.dot(rows, { x: "lab", dx: (d) => (d.set === "all" ? -5 : 5), y: (d) => Math.min(4, Math.max(0.25, d.r)),
                    fill: (d) => (d.set === "all" ? (d.k === "x0" ? C.x0 : C.post) : "white"), stroke: (d) => (d.k === "x0" ? C.x0 : C.post),
                    strokeWidth: 1.5, r: 4.5, tip: true, title: (d) => `${d.lab} (${d.set} branches): A ${d.real} vs placebo ${d.placebo}\n` +
                        `ratio ${d.r.toFixed(2)} [${d.lo.toFixed(2)}, ${d.hi.toFixed(2)}], p = ${d.p}\nnonsyn ${d.n?.[0]} / ${d.n?.[1]}` }),
            ],
        }));
        return cell("J", legend([{ key: "o", color: C.post, label: "origins / placebo: all branches (filled), short (open)" },
            { key: "n", color: PLACEBO, label: "null ±1.96 sd" }]), el);
    }

    // --- K: per-state omega ---
    function panelStates(width) {
        const P = TB.per_state;
        const lit = new Set((data.convergence?.literature ?? []).map(([c, a]) => `${a}${c}`));
        const rs = P.rows.filter((r) => r.n_origins_in_set > 0 || lit.has(r.state));
        rs.sort((a, b) => (b.real_all_origins[0] ?? 0) - (a.real_all_origins[0] ?? 0));
        const states = rs.map((r) => r.state);
        const pts = [];
        const floor = 0.02;
        for (const r of rs) for (const [kind, j] of [["gain", 1], ["loss", 3]]) {
            for (const [set, v, n] of [["origins", r.real[j], r.real[j - 1]], ["placebo", r.placebo[j], r.placebo[j - 1]],
                ["C3 background", r.background[j], r.background[j - 1]]]) {
                if (v == null) continue;
                pts.push({ state: r.state, kind, set, v: Math.max(floor, v), raw: v, n, nOr: r.n_origins_in_set });
            }
        }
        const color = { origins: C.post, placebo: PLACEBO, "C3 background": INK };
        const el = Plot.plot(base(width, {
            height: Math.max(panelHeight, 15 * states.length + 70), marginLeft: 52,
            fx: { domain: ["gain", "loss"], tickFormat: (k) => (k === "gain" ? "ω gain (to the state)" : "ω loss (away from it)"),
                label: null, padding: 0.1 },
            x: ax({ type: "log", label: "Rate per unit neutral opportunity (1 = neutral)", grid: true, domain: [floor, 30] }),
            y: ax({ domain: states, label: null, tickSize: 0 }),
            marks: [
                Plot.ruleX([1], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.dot(pts, { fx: "kind", y: "state", x: "v", r: (d) => (d.set === "C3 background" ? 3 : 4),
                    fill: (d) => (d.set === "C3 background" ? "none" : color[d.set]), stroke: (d) => (d.set === "C3 background" ? INK : "white"),
                    tip: true, title: (d) => `${d.state} ${d.kind}, ${d.set}: ω ${d.raw.toFixed(3)} (${d.n} events)` +
                        (d.set === "origins" ? `\n${d.nOr} origins with it in their leave-one-out set` : "") }),
            ],
        }));
        return cell("K", legend([{ key: "o", color: C.post, label: `${T} origins (leave-one-out)` },
            { key: "p", color: PLACEBO, label: "placebo" }, { key: "b", color: INK, label: "C3 background (open)" }]), el);
    }

    // --- L: pooled state sets + MK / alpha / hitchhiking ---
    function panelPooled(width) {
        const setLabel = { loo: "leave-one-origin-out", lofo: "leave-one-family-out",
            literature_nonsource: "literature, other families", literature_all: "literature, all",
            C4_convergent: "C4-convergent" };
        const rows = [];
        for (const [k, s] of Object.entries(TB.sites ?? {})) {
            for (const kind of ["gain", "loss"]) {
                const st = s[`std_${kind}`];
                if (!st || st.log_ratio == null) continue;
                rows.push({ set: `${setLabel[k] ?? k} (${s.states_per_origin}/origin)`, kind, d: st.log_ratio, lo: st.ci?.[0],
                    hi: st.ci?.[1], p: st.p, O: st.O, E: st.E, wr: s.real[`omega_${kind}`], wp: s.placebo[`omega_${kind}`],
                    mk: s.mk.real });
            }
        }
        const sets = [...new Set(rows.map((r) => r.set))];
        const span = Math.max(1, ...rows.flatMap((r) => [Math.abs(r.lo ?? 0), Math.abs(r.hi ?? 0)]).filter(Number.isFinite));
        const kColor = { gain: C.post, loss: C.pre };
        const el = sets.length ? Plot.plot(base(width, {
            height: Math.max(170, 26 * sets.length + 70), marginLeft: 238,
            fx: { domain: ["gain", "loss"], tickFormat: (k) => `ω ${k}`, label: null, padding: 0.1 },
            x: ax({ label: "log(observed / expected at each state's placebo rate)", grid: true, domain: [-span, span], ticks: 3 }),
            y: ax({ domain: sets, label: null, tickSize: 0 }),
            marks: [
                Plot.ruleX([0], { stroke: INK, strokeOpacity: 0.5 }),
                Plot.ruleY(rows, { fx: "kind", y: "set", x1: "lo", x2: "hi", stroke: (d) => kColor[d.kind], strokeWidth: 1.6, clip: true }),
                Plot.dot(rows, { fx: "kind", y: "set", x: "d", fill: (d) => kColor[d.kind], r: 4.5, stroke: "white", clip: true, tip: true,
                    title: (d) => `${d.set}, ${d.kind}s: ${d.O} observed vs ${d.E} expected at placebo rates\nlog O/E ${fmt(d.d)} ` +
                        `[${fmt(d.lo)}, ${fmt(d.hi)}], p = ${d.p}\npooled ω ${d.wr} vs placebo ${d.wp} (1 = neutral)` }),
            ],
        })) : note("no convergent state sets for this target");
        const box = document.createElement("div");
        box.append(el);
        const lines = [];
        const a = TB.alpha;
        if (a) lines.push(`α = 1 − E/O on ${T} lineages: non-convergent sites ${fmt(a.non_S.alpha)} (O ${a.non_S.O}, E ${a.non_S.E}); ` +
            `convergent states ${fmt(a.S.alpha)} (O ${a.S.O}, E ${a.S.E}); total ${fmt(a.total.alpha)}`);
        const h = TB.hitchhiking;
        if (h) lines.push(`Hitchhiking: γ<0 fixations O/E ${h.carrier.OE} on ${h.n_carrier_branches} branches carrying a gain vs ` +
            `${h.other.OE} on ${h.n_other_branches} others (p = ${h.p})`);
        const mk = TB.sites?.loo?.mk;
        if (mk) lines.push(`MK split (leave-one-out states): ω loss internal ${mk.real.omega_loss_internal}, terminal ` +
            `${mk.real.omega_loss_terminal} (two-sided p, internal = terminal: ${mk.real.p_terminal_excess}); placebo ` +
            `${mk.placebo.omega_loss_internal} / ${mk.placebo.omega_loss_terminal}`);
        for (const t of lines) {
            const d = document.createElement("div");
            d.textContent = t;
            Object.assign(d.style, { fontSize: "11.5px", color: INK, margin: "4px 4px 0 8px",
                fontFamily: "system-ui, -apple-system, sans-serif" });
            box.append(d);
        }
        return cell("L", legend([{ key: "g", color: C.post, label: "gains" }, { key: "l", color: C.pre, label: "losses" }]), box);
    }

    // --- M: power ---
    function panelPower(width) {
        const pw = TB.power ?? SEL.targets.C4?.power;
        if (!pw) return cell("M", null, note("power simulation run for C4 only"));
        const planted = { "slope k x0.6": [["k_rest", "below"], ["k_site", "below"]], "floor eps=0.005": [["eps_rest", "above"]],
            "active-site k x0.6": [["k_site", "below"]], "rate A x1.5": [["A", "above"]] };
        const cells = [];
        const cols = [...pw.params, "S sites"];
        for (const [name, sc] of Object.entries(pw.scenarios)) {
            pw.params.forEach((k, j) => {
                const dir = (planted[name] ?? []).find(([p]) => p === k)?.[1];
                const v = name === "null" ? Math.max(sc.below_null[j], sc.above_null[j]) : dir ? sc[`${dir}_null`][j]
                    : Math.max(sc.below_null[j], sc.above_null[j]);
                cells.push({ sc: name, p: k, v, planted: !!dir, med: sc.median[j] });
            });
        }
        for (const [name, s] of Object.entries(pw.sites)) {
            if (typeof s !== "object" || !s.omega) continue;
            cells.push({ sc: `S: ${name}`, p: "S sites", v: s.called_adaptation, planted: name.startsWith("adaptation"), med: null });
        }
        const el = Plot.plot(base(width, {
            height: Math.max(panelHeight, 24 * new Set(cells.map((c) => c.sc)).size + 80), marginLeft: 150, marginBottom: 54,
            x: { domain: cols, label: null, tickRotate: -30 },
            y: { domain: [...new Set(cells.map((c) => c.sc))], label: null, tickSize: 0 },
            color: { type: "linear", domain: [0, 1], range: ["#f4f6fa", "#2f5d9b"] },
            marks: [
                Plot.cell(cells, { x: "p", y: "sc", fill: "v", inset: 1, stroke: (d) => (d.planted ? INK : "none"), strokeWidth: 1.4 }),
                Plot.text(cells, { x: "p", y: "sc", text: (d) => (d.v == null ? "" : d.v.toFixed(2)),
                    fill: (d) => (d.v > 0.55 ? "white" : INK), fontSize: 10.5, tip: true,
                    title: (d) => `${d.sc} · ${d.p}\nfraction beyond the null 95% range ${d.v}` + (d.med != null ? `\nmedian estimate ${d.med}` : "") }),
            ],
        }));
        return cell("M", legend([{ key: "pl", color: INK, label: `planted parameter (outlined); ${pw.R} replicates` }]), el);
    }

    function draw(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        const twoCol = totalWidth >= 2 * MIN_PANEL + GAP;
        const colW = twoCol ? Math.floor((totalWidth - GAP) / 2) : Math.max(MIN_PANEL, Math.floor(totalWidth));
        const fullW = twoCol ? totalWidth : colW;
        const grid = document.createElement("div");
        Object.assign(grid.style, { display: "grid", gap: `${GAP}px`,
            gridTemplateColumns: twoCol ? "repeat(2, minmax(0, 1fr))" : "minmax(0, 1fr)", alignItems: "start" });
        if (which === "supp") grid.append(panelTable(fullW), panelOmega(colW), panelPriming(colW));
        else if (which === "selection") {
            if (!TB) grid.append(cell("", null, note("no selection_shift results for this dataset")));
            else grid.append(panelKimura(fullW), panelForest(fullW), panelTime(colW), panelPower(colW),
                panelStates(colW), panelPooled(colW));
        }
        else grid.append(panelViolins(fullW), panelContrasts(colW), panelSister(colW), panelTiming(fullW));
        root.appendChild(grid);
    }

    draw(measureWidth());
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
