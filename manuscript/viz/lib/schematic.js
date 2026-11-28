// Shared drawing for the manuscript's schematic figures (next-substitution-task, next-substitution-model, the
// supplement's four, and eval-levels): the palette, one canvas width and type scale, the running example, the drawing
// primitives and shared parts, and the mount that picks a wide or a narrow composition. Ported from
// scripts/svg_schematic.py, which drew them as static SVGs until the last moved here (it is in git history).
//
// Each schematic has two compositions on one type scale. Wide is 640 units set at column width: the desktop page, and
// the PNG `press figures` renders for print and LaTeX. Narrow is 320 units with the stages stacked, used below 600 px
// of column (phones) and capped at 400 px wide, so its text lands near the desktop size (about 11-13 px).
//
// Fonts come from the page, never by family: labels inherit the host's figure font (press sets --figure-font on the
// figure, ../lib/fonts.css does for standalone previews), and residues and nucleotides take var(--mono). The layouts
// were drawn in IBM Plex Sans and Mono, the holotype theme's. Every coordinate is fixed by the figure, never measured
// at render time, since `press figures` doesn't wait for fonts; checkFit() catches overflow in preview, the way to
// check a theme with wider faces.
//
// Text takes a small markup: _{sub} ^{sup} *{italic} @{blue} !{red}, nesting freely.
//
// Self-contained (no imports): press freezes only the ../lib/*.js files a component imports itself.

const SVGNS = "http://www.w3.org/2000/svg";

// ---------------------------------------------------------------- palette ---
// As scripts/svg_schematic.py. BLUE and RED are palette.js's ROLE.primary and ROLE.highlight.
export const INK = "#0b0b0b";
export const TEXT = "#52514e";
export const MUTED = "#898781";
export const FAINT = "#a9a7a1";
export const RULE = "#dedcd8";
export const TREELN = "#bfbdb8";
export const LANDLN = "#9d9d9d";   // a fitness landscape
export const BLUE = "#3471ae";     // sequences / the model
export const BLUEFILL = "#e1eaf3";
export const BLUEMID = "#99b7d6";
export const BLUEPALE = "#f2f6fb";
export const RED = "#dc2100";      // the realized substitution m*
export const REDFILL = "#faded9";
export const CREAM = "#f1efe8";
export const CREAMLN = "#ddd9ce";
export const OFFW = "#fcfcfb";
export const BOXLN = "#d7d5d0";
export const GREY = "#eef1f4";
export const GREYLN = "#c2cad3";

// ------------------------------------------------------ canvas and type ---
export const W = 640;              // wide: 10.5-unit text near 12.7 px in the 774 px column, 7 pt in LaTeX
export const W_NARROW = 320;       // narrow: half the canvas, the same type scale
export const NARROW_BELOW = 600;   // px of column below which the narrow composition is drawn
export const NARROW_MAX = 400;     // px: the narrow composition's widest

export const F_CALL = 13;          // the one big callout
export const F_HEAD = 11;          // bold section labels
export const F_BODY = 10.5;        // labels, captions and equations
export const F_SMALL = 10;         // secondary labels -- the floor
export const F_RES = 11.5;         // residue glyphs

// ------------------------------------------------------ running example ---
// One example runs through every schematic: the parent K L Y G T, whose focal residue Y (codon TAT) becomes F (TTT),
// the realized substitution m*. The schematics draw no data; this is what they show.
export const RES = ["K", "L", "Y", "G", "T"];
export const FOC = 2;
export const REF = RES[FOC];
export const ALT = "F";

// Residues and nucleotides: the host's mono. A style rather than an attribute, since SVG presentation attributes
// don't resolve var(). Labels name no font and inherit.
export const MONO = "var(--mono, ui-monospace, Menlo, Consolas, monospace)";

// ----------------------------------------------------------------- pen ------
function el(tag, attrs) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    return e;
}

const r1 = (v) => Math.round(v * 10) / 10;

const MARKS = {
    _: { "font-size": "0.68em" },
    "^": { "font-size": "0.68em" },
    "*": { "font-style": "italic" },
    "@": { fill: BLUE },
    "!": { fill: RED },
};
// Sub- and superscripts move by 0.38 of the surrounding size, where Chromium puts baseline-shift sub/super in these
// fonts. They move with dy, the same in every browser (Firefox sets baseline-shift sub about half as deep), and the
// run after one moves back.
const SHIFT = { _: 0.38, "^": -0.38 };

// The markup as DOM: text nodes, and a tspan for each mark, nested. `size` is the surrounding font size. Returns the
// dy still owed when the text ends on a sub/superscript.
function markup(parent, s, size) {
    let buf = "", back = 0;
    const tspan = (attrs = {}, dy = 0) => {        // a tspan that also pays back any dy owed
        dy += back;
        back = 0;
        return parent.appendChild(el("tspan", { ...attrs, dy: dy ? Math.round(dy * 100) / 100 : null }));
    };
    const flush = () => {
        if (!buf) return;
        (back ? tspan() : parent).appendChild(document.createTextNode(buf));
        buf = "";
    };
    for (let i = 0; i < s.length;) {
        const ch = s[i];
        if (MARKS[ch] && s[i + 1] === "{") {
            let depth = 1, j = i + 2;
            for (; j < s.length && depth; j++) {
                if (s[j] === "{") depth++;
                else if (s[j] === "}") depth--;
            }
            flush();
            const shift = (SHIFT[ch] ?? 0) * size;
            const t = tspan(MARKS[ch], shift);
            back = markup(t, s.slice(i + 2, j - 1), SHIFT[ch] ? size * 0.68 : size) - shift;
            i = j;
        } else {
            buf += ch;
            i++;
        }
    }
    flush();
    return back;
}

// Drawing primitives into `parent` (an <svg> or <g>), with svg_schematic.py's signatures and defaults.
export function pen(parent) {
    const add = (tag, attrs) => parent.appendChild(el(tag, attrs));
    const p = {
        // A pen into a <g> shifted by (dx, dy): a stage drawn at its wide coordinates, placed elsewhere.
        at(dx, dy) {
            return pen(add("g", { transform: `translate(${r1(dx)},${r1(dy)})` }));
        },
        txt(x, y, s, { size = F_BODY, fill = TEXT, anchor = "start", cls = "sans", weight = null } = {}) {
            const t = add("text", {
                x: r1(x), y: r1(y), "font-size": size, fill,
                "text-anchor": anchor === "start" ? null : anchor, "font-weight": weight,
            });
            if (cls === "mono") t.style.fontFamily = MONO;
            markup(t, s, size);
            return t;
        },
        rect(x, y, w, h, { r = 4, fill = "none", stroke = BOXLN, sw = 0.9, dash = null } = {}) {
            return add("rect", {
                x: r1(x), y: r1(y), width: r1(w), height: r1(h), rx: r, fill, stroke, "stroke-width": sw,
                "stroke-dasharray": dash,
            });
        },
        line(x1, y1, x2, y2, { stroke = RULE, sw = 0.9, dash = null, cap = "round", op = null } = {}) {
            return add("line", {
                x1: r1(x1), y1: r1(y1), x2: r1(x2), y2: r1(y2), stroke, "stroke-width": sw, "stroke-linecap": cap,
                "stroke-dasharray": dash, opacity: op,
            });
        },
        path(d, { stroke = MUTED, sw = 1.1, fill = "none", op = null } = {}) {
            return add("path", {
                d, fill, stroke, "stroke-width": sw, "stroke-linecap": "round", "stroke-linejoin": "round",
                opacity: op,
            });
        },
        // A straight arrow. The head is a path rather than a <marker>, whose id would be shared across the page when
        // two schematics sit in one document; its geometry is svg_schematic.py's marker (viewBox 10, refX 8.6), `head`
        // stroke widths long.
        arrow(x1, y1, x2, y2, { stroke = MUTED, sw = 1.1, head = 6 } = {}) {
            p.path(`M${r1(x1)},${r1(y1)} L${r1(x2)},${r1(y2)}`, { stroke, sw });
            const k = (head * sw) / 10, a = Math.atan2(y2 - y1, x2 - x1), c = Math.cos(a), s = Math.sin(a);
            const pt = ([u, v]) => `${r1(x2 + k * (u * c - v * s))},${r1(y2 + k * (u * s + v * c))}`;
            return add("path", { d: `M${pt([-8, -4.1])} L${pt([0.4, 0])} L${pt([-8, 4.1])} Z`, fill: stroke });
        },
        circ(cx, cy, r, { fill = "#fff", stroke = BLUE, sw = 1.0 } = {}) {
            return add("circle", { cx: r1(cx), cy: r1(cy), r, fill, stroke, "stroke-width": sw });
        },
    };
    return p;
}

// ------------------------------------------------------------- shared parts ---
// Kimura fixation weight relative to a neutral mutation, φ(γ) = γ / (1 − e^−γ).
export const phi = (g) => (Math.abs(g) < 1e-9 ? 1.0 : g / (1 - Math.exp(-g)));

// The running example as bare residue tiles from x0 on the row at Y, with an ellipsis at each end: the focal site
// either masked (cream "?") or the parent's residue (blue). x0 − 13 to x0 + 126.
export function residueTiles(p, x0, Y, { masked = false } = {}) {
    const BW = 20, BG = 3;
    RES.forEach((res, i) => {
        const x = x0 + i * (BW + BG), focal = i === FOC;
        const m = masked && focal, f = !masked && focal;
        p.rect(x, Y - 10, BW, 20, { r: 3, fill: m ? CREAM : f ? BLUEFILL : OFFW, stroke: m ? "#b9b3a2" : f ? BLUE : BOXLN,
            sw: m || f ? 1.1 : 0.8 });
        p.txt(x + BW / 2, Y + 5, m ? "?" : res, { size: F_RES, cls: "mono", fill: m ? "#6b6454" : f ? BLUE : INK,
            anchor: "middle", weight: "600" });
    });
    p.txt(x0 - 8, Y + 5, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
    p.txt(x0 + RES.length * (BW + BG) + 6, Y + 5, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
}

// ---------------------------------------------------------------- mount -----
// Mount a schematic's two compositions, each { w, y0, h, draw(pen) } over the viewBox 0 y0 w h, and draw the one the
// container's width calls for (opts.layout "wide" | "narrow" forces one; opts.width overrides the measured width).
// Pure: no fetching, no ResizeObserver. Returns { element, layout, resize(width?), destroy() }.
export function mountSchematic(container, opts, compositions) {
    const root = document.createElement("div");
    container.appendChild(root);
    let layout = null;

    const measure = () => opts.width ?? Math.floor(container.getBoundingClientRect().width || container.clientWidth);
    const pick = (width) => {
        if (opts.layout === "wide" || opts.layout === "narrow") return opts.layout;
        return width > 0 && width < NARROW_BELOW ? "narrow" : "wide";
    };

    function draw(name) {
        layout = name;
        const c = compositions[name];
        const svg = el("svg", {
            viewBox: `0 ${c.y0} ${c.w} ${c.h}`, "aria-hidden": "true",
        });
        Object.assign(svg.style, {
            display: "block", width: "100%", height: "auto", margin: "0 auto",
            maxWidth: name === "narrow" ? `${NARROW_MAX}px` : "",
        });
        c.draw(pen(svg));
        root.replaceChildren(svg);
    }

    draw(pick(measure()));
    return {
        element: root,
        get layout() { return layout; },
        resize(width) {
            const name = pick(width ?? measure());
            if (name !== layout) draw(name);
        },
        destroy() { root.remove(); },
    };
}

// ---------------------------------------------------------------- check -----
// Preview-only: warn about any label that runs off its canvas (svg_schematic.py's emit() warning). Call once fonts
// have loaded. Returns the offending labels.
export function checkFit(svg) {
    const vb = svg.viewBox.baseVal, toSvg = svg.getScreenCTM().inverse(), bad = [];
    for (const t of svg.querySelectorAll("text")) {
        const b = t.getBBox(), m = toSvg.multiply(t.getScreenCTM());
        const xs = [b.x, b.x + b.width].map((x) => m.a * x + m.e), ys = [b.y, b.y + b.height].map((y) => m.d * y + m.f);
        if (xs[0] < vb.x + 2 || xs[1] > vb.x + vb.width - 2 || ys[0] < vb.y || ys[1] > vb.y + vb.height) {
            bad.push(t.textContent);
            console.warn(`schematic: ${JSON.stringify(t.textContent)} spans x ${xs.map(Math.round).join("..")}, ` +
                `y ${ys.map(Math.round).join("..")}, outside ${vb.x} ${vb.y} ${vb.width} ${vb.height}`);
        }
    }
    return bad;
}
