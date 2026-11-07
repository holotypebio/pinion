// The next-substitution model (#fig:next_substitution_model, the main text's Model section): one shared protein
// language model, two objectives. Masked conditionals (MLM) from a sequence corpus; and the wildtype-marginal log-odds
// of observed transitions, read out through Kimura fixation, weighted by the mutation spectrum and normalized into
// P(m). Both losses feed the co-training objective. Details the caption or text carry (the full loss formulas) are
// left out.
//
// Two compositions on the shared canvas and type scale (../lib/schematic.js). Wide (640 units) runs the MLM lane along
// the top and the substitution lane along the bottom, through one tall model box, with L_subst rising into the
// objective at the MLM lane's end. Narrow (320 units, phones) is its transpose: the MLM lane runs down the left, the
// substitution lane down the right, through one wide model box, and the objective fills the foot of the short MLM lane
// with L_subst arriving sideways from P(m). The stages are drawn once, at their wide coordinates, and shifted into
// place for narrow.
//
// Color: gray is the MLM lane, blue the substitution lane and the model; red the realized substitution m*.
//
// Draws no data (the figure names no dataset=): the running example is ../lib/schematic.js's RES, FOC, REF and ALT,
// and the figure's own part of it is below.
// opts = { mode?, width?, layout?: "wide" | "narrow" }   // layout forces a composition; else chosen by width
//
// Pure: no fetching, no ResizeObserver. The host owns resize.
// Returns { element, layout, resize(width?), destroy() }.

import {
    W, W_NARROW, F_HEAD, F_BODY, F_SMALL, F_RES, INK, TEXT, MUTED, FAINT, RULE, BLUE, BLUEFILL, BLUEPALE, RED,
    REDFILL, CREAM, OFFW, BOXLN, GREY, GREYLN, RES, FOC, REF, ALT, mountSchematic,
} from "../lib/schematic.js";

// ---- the example ------------------------------------------------------------
// The masked conditionals at the focal site, relative to the largest; the wildtype log-odds ℓ of the candidates
// there, around the reference (null); and their scaled selection coefficients γ, in P(m) row order.
const CONDITIONALS = [["Y", 1.00], ["I", 0.52], ["D", 0.23]];
const LOGODDS = [["Y", null], ["F", 1.46], ["C", 0.38], ["S", -0.23], ["N", -0.92], ["H", -1.85], ["D", -2.77]];
const GAMMAS = [["F", 1.9], ["C", 0.5], ["Y", 0.0], ["S", -0.3], ["N", -1.2], ["H", -2.4], ["D", -3.6]];

// ---- wide geometry, shared by both compositions -----------------------------
const Y_MLM = 304, Y_SUB = 454;                  // the two lanes
const ML = 14, MR = 626;

// inputs
const IX0 = ML, IW = 162;
const BW = 20, BG = 3, BX0 = IX0 + 30;

// the model
const EX0 = 194, EX1 = 262, EY0 = 272, EY1 = 486;

// the lanes
const HX = 284;                                  // first stage after the model
const OX0 = 412, OH = 66, OY0 = Y_MLM - OH / 2, OW = MR - 412;
const ZX = 330, SCALE = 10.5, RH = 12;           // the log-odds chart
const R_Y0 = Y_SUB - 39;                         // 7 rows centred on the lane axis
const AXL = Y_SUB + 58;                          // shared axis-label baseline
const CX0 = 398, CX1 = 488, CY0 = Y_SUB - 43, CY1 = Y_SUB + 43;
const G_LO = -5.0, G_HI = 3.6, P_HI = 4.4;
const PX = 534;

const gx = (g) => CX0 + ((g - G_LO) / (G_HI - G_LO)) * (CX1 - CX0);
const py = (ph) => CY1 - (ph / P_HI) * (CY1 - CY0);
const phi = (g) => (Math.abs(g) < 1e-9 ? 1.0 : g / (1 - Math.exp(-g)));

// ---- stages, at their wide coordinates ---------------------------------------

// One input's residue tiles, bare as in the task figure, on the row at Y: the masked site is cream, the parent's focal
// residue blue. x 31-170.
function tiles(p, Y, masked) {
    const { rect, txt } = p;
    RES.forEach((res, i) => {
        const x = BX0 + i * (BW + BG), focal = i === FOC;
        const m = masked && focal, f = !masked && focal;
        rect(x, Y - 10, BW, 20, { r: 3, fill: m ? CREAM : f ? BLUEFILL : OFFW, stroke: m ? "#b9b3a2" : f ? BLUE : BOXLN,
            sw: m || f ? 1.1 : 0.8 });
        txt(x + BW / 2, Y + 5, m ? "?" : res, { size: F_RES, cls: "mono", fill: m ? "#6b6454" : f ? BLUE : INK,
            anchor: "middle", weight: "600" });
    });
    txt(BX0 - 8, Y + 5, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
    txt(BX0 + RES.length * (BW + BG) + 6, Y + 5, "…", { size: F_RES, fill: FAINT, anchor: "middle" });
}

// The masked conditionals and their labels: x 284-360, y 280-354.
function maskedConditionals(p) {
    const { txt, rect } = p;
    CONDITIONALS.forEach(([aa, v], i) => {
        const y = Y_MLM - 24 + i * 17;
        txt(HX + 2, y + 10, aa, { fill: INK, weight: "600", cls: "mono" });
        rect(HX + 14, y, 62 * v, 12, { r: 3, fill: BLUEFILL, stroke: BLUE, sw: 0.9 });
    });
    txt(HX, Y_MLM + 34, "masked conditionals");
    txt(HX, Y_MLM + 47, "p(*{a}_{i} | *{ã})");
}

// The co-training objective: a pale box, its formula, and what λ's ends mean on one line or more.
function objective(p, x, y, w, h, lambda) {
    const { rect, txt } = p;
    rect(x, y, w, h, { r: 6, fill: BLUEPALE, stroke: "#cddbea", sw: 1.0 });
    txt(x + 11, y + 18, "co-training objective", { fill: BLUE, weight: "600" });
    txt(x + 11, y + 38, "L = (1 − λ) L_{MLM} + λ L_{subst}", { size: F_RES, fill: INK });
    lambda.forEach((s, k) => txt(x + 11, y + 55 + 13 * k, s, { size: F_SMALL }));
}

// The wildtype log-odds of each candidate at the focal site, around the reference: x 284-384, y 394-515.
function logOdds(p) {
    const { txt, line, rect, circ } = p;
    txt(HX, Y_SUB - 52, "wildtype log-odds ℓ");
    line(ZX, R_Y0 - 6, ZX, R_Y0 + 6 * RH + 12, { stroke: BOXLN, sw: 0.8 });
    LOGODDS.forEach(([aa, l], i) => {
        const y = R_Y0 + i * RH, isf = aa === ALT;
        txt(ZX - 34, y + 8, aa, { fill: isf ? RED : INK, weight: "600", anchor: "end", cls: "mono" });
        if (l == null) {
            circ(ZX, y + 4, 2.4, { fill: BLUE, stroke: BLUE, sw: 0.8 });
            txt(ZX + 6, y + 7, "ref *{r}", { size: F_SMALL, fill: MUTED });
            return;
        }
        const w = Math.abs(l) * SCALE;
        rect(l > 0 ? ZX : ZX - w, y, w, 9, { r: 2, fill: isf ? REDFILL : GREY, stroke: isf ? RED : GREYLN,
            sw: isf ? 1.1 : 0.8 });
        if (isf) txt(ZX + w + 4, y + 7, "*{m}*", { size: F_SMALL, fill: RED });
    });
    txt(ZX, AXL, "0", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    txt(ZX + 22, AXL, "ℓ", { anchor: "middle" });
}

// Kimura fixation φ(γ), the candidates on it: x 394-492, y 406-515.
function fixation(p) {
    const { line, txt, path, circ } = p;
    line(CX0 - 4, py(0), CX1 + 4, py(0), { stroke: BOXLN, sw: 0.8 });
    line(CX0 - 4, CY1 + 3, CX0 - 4, CY0 - 5, { stroke: BOXLN, sw: 0.8 });
    line(CX0 - 4, py(1), CX1 + 4, py(1), { stroke: "#c8c6c1", sw: 0.8, dash: "3 2" });
    txt(CX0 + 1, py(1) - 6, "φ = 1", { size: F_SMALL, fill: MUTED });
    const pts = [];
    for (let g = G_LO; g <= G_HI + 1e-9; g += 0.1) pts.push(`${gx(g).toFixed(1)},${py(phi(g)).toFixed(1)}`);
    path("M" + pts.join(" L"), { stroke: BLUE, sw: 1.7 });
    for (const [aa, g] of GAMMAS) {
        const s = aa === ALT;
        circ(gx(g), py(phi(g)), s ? 3.0 : 2.3, { fill: s ? RED : CREAM, stroke: s ? RED : BLUE, sw: s ? 1.1 : 1.0 });
    }
    txt(CX0 + 1, CY0 + 9, "fixation φ");
    txt((CX0 + CX1) / 2, AXL, "γ = κ ℓ", { anchor: "middle" });
}

// The candidates' P(m), normalized, in the same pitch and centre as the log-odds rows: x 534-617, y 415-515.
function normalized(p) {
    const { rect, txt } = p;
    const phis = GAMMAS.map(([, g]) => phi(g));
    const tot = phis.reduce((a, b) => a + b, 0), pmax = Math.max(...phis) / tot;
    GAMMAS.forEach(([aa], i) => {
        const y = R_Y0 + i * RH, s = aa === ALT;
        rect(PX, y, Math.max(1.8, (62 * phis[i]) / tot / pmax), 9, { r: 2, fill: s ? REDFILL : GREY,
            stroke: s ? RED : GREYLN, sw: s ? 1.1 : 0.8 });
        if (s) txt(PX + 67, y + 7, "*{m}*", { size: F_SMALL, fill: RED, weight: "600" });
        if (aa === REF) txt(PX + 30, y + 7, "synonymous", { size: F_SMALL, fill: MUTED });
    });
    txt(PX, AXL, "P(*{m}), normalized");
}

// ---- wide: the MLM lane along the top, the substitution lane along the bottom --
function wide(p) {
    const { txt, rect, line, arrow } = p;

    // inputs
    for (const [Y, masked, head, cap, accent] of [
        [Y_MLM, true, "sequence corpus", "one site masked", TEXT],
        [Y_SUB, false, "observed transitions", "nothing masked", BLUE],
    ]) {
        txt(IX0, Y - 20, head, { size: F_HEAD, fill: accent, weight: "600" });
        tiles(p, Y, masked);
        txt(IX0 + 8, Y + 5, masked ? "*{ã}" : "*{a}", { fill: masked ? TEXT : BLUE });   // the protein the pLM reads
        txt(IX0, Y + 27, cap);
    }

    // one shared model: an outline only (nothing white to glow on the page), its rules around each lane
    rect(EX0, EY0, EX1 - EX0, EY1 - EY0, { r: 6, stroke: BOXLN, sw: 1.0 });
    for (const i of [0, 1, 4, 5]) line(EX0 + 10, EY0 + 20 + i * 36, EX1 - 10, EY0 + 20 + i * 36, { stroke: RULE, sw: 0.8, op: 0.8 });
    const ecx = (EX0 + EX1) / 2;
    txt(ecx, EY0 + 91, "protein", { size: F_HEAD, anchor: "middle", weight: "600" });
    txt(ecx, EY0 + 105, "language", { size: F_HEAD, anchor: "middle", weight: "600" });
    txt(ecx, EY0 + 119, "model", { size: F_HEAD, anchor: "middle", weight: "600" });
    txt(ecx, EY0 + 134, "ESMC · θ", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    txt(ecx, EY1 + 15, "shared weights", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    arrow(IX0 + IW + 4, Y_MLM, EX0 - 4, Y_MLM);
    arrow(IX0 + IW + 4, Y_SUB, EX0 - 4, Y_SUB, { stroke: BLUE });

    // MLM: masked conditionals, into the objective
    arrow(EX1 + 4, Y_MLM, HX - 6, Y_MLM);
    maskedConditionals(p);
    arrow(HX + 84, Y_MLM, OX0 - 5, Y_MLM);
    txt((HX + 84 + OX0 - 5) / 2, Y_MLM - 6, "L_{MLM}", { anchor: "middle" });
    objective(p, OX0, OY0, OW, OH, ["λ = 0 pure MLM · λ = 1 pure substitution"]);

    // substitutions: log-odds, fixation, the next-substitution law, and its loss up into the objective
    arrow(EX1 + 4, Y_SUB, HX - 6, Y_SUB, { stroke: BLUE });
    logOdds(p);
    arrow(ZX + 42, Y_SUB, 386, Y_SUB, { stroke: BLUE });
    fixation(p);
    arrow(CX1 + 10, Y_SUB, CX1 + 34, Y_SUB, { stroke: BLUE });
    txt(CX1 + 22, Y_SUB - 7, "× μ", { size: F_SMALL, anchor: "middle" });
    normalized(p);
    const LX = PX + 46;
    arrow(LX, Y_SUB - 46, LX, OY0 + OH + 6, { stroke: BLUE });
    txt(LX - 5, Y_SUB - 60, "L_{subst}", { fill: BLUE, anchor: "end" });
}

// ---- narrow: the transpose, the MLM lane down the left, substitutions down the right ----
// Each lane runs down its axis; the stages keep their wide geometry, shifted onto it.
const A_MLM = 80, A_SUB = 240;
const YC = 34;                                   // the inputs' tile row
const NARROW_H = 552;

function narrow(p) {
    const { txt, rect, line, arrow } = p;
    const mid = BX0 + 2 * (BW + BG) + BW / 2;   // the middle tile's centre, onto each axis

    // inputs, side by side; the protein each passes to the model labels its arrow
    for (const [A, masked, head, cap, accent, sym] of [
        [A_MLM, true, "sequence corpus", "one site masked", TEXT, "*{ã}"],
        [A_SUB, false, "observed transitions", "nothing masked", BLUE, "*{a}"],
    ]) {
        txt(A, YC - 20, head, { size: F_HEAD, fill: accent, weight: "600", anchor: "middle" });
        tiles(p.at(A - mid, 0), YC, masked);
        txt(A, YC + 27, cap, { anchor: "middle" });
        arrow(A, 68, A, 84, { stroke: masked ? undefined : BLUE });
        txt(A + 6, 80, sym, { fill: accent });
    }

    // one shared model, wide, its rules around each lane
    rect(44, 88, 232, 60, { r: 6, stroke: BOXLN, sw: 1.0 });
    for (const x of [62, 98, 222, 258]) line(x, 98, x, 138, { stroke: RULE, sw: 0.8, op: 0.8 });
    txt(160, 108, "protein", { size: F_HEAD, anchor: "middle", weight: "600" });
    txt(160, 122, "language model", { size: F_HEAD, anchor: "middle", weight: "600" });
    txt(160, 137, "ESMC · θ", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    txt(160, 161, "shared weights", { size: F_SMALL, fill: MUTED, anchor: "middle" });
    arrow(A_MLM, 152, A_MLM, 166);
    arrow(A_SUB, 152, A_SUB, 166, { stroke: BLUE });

    // MLM: masked conditionals, then down the lane into the objective at its foot
    maskedConditionals(p.at(A_MLM - 322, -108));
    arrow(A_MLM, 251, A_MLM, 443);
    txt(A_MLM + 6, 350, "L_{MLM}");
    objective(p, 6, 447, 148, 80, ["λ = 0 pure MLM", "λ = 1 pure substitution"]);

    // substitutions: log-odds, fixation, P(m), and its loss across into the objective
    logOdds(p.at(A_SUB - ZX, -222));
    arrow(A_SUB, 297, A_SUB, 311, { stroke: BLUE });
    fixation(p.at(A_SUB - (CX0 + CX1) / 2, -91));
    arrow(A_SUB, 428, A_SUB, 442, { stroke: BLUE });
    txt(A_SUB + 7, 438, "× μ", { size: F_SMALL });
    normalized(p.at(199 - PX, 32));
    arrow(193, 487, 158, 487, { stroke: BLUE });
    txt(175.5, 481, "L_{subst}", { fill: BLUE, anchor: "middle" });
}

export function render(container, _data, opts = {}) {
    return mountSchematic(container, opts, {
        wide: { w: W, y0: 258, h: 270, draw: wide },
        narrow: { w: W_NARROW, y0: 0, h: NARROW_H, draw: narrow },
    });
}
