// The Pegasus palette (../palette, seed default/palette.config.json; computed by src/palette.ts) and the one
// meaning each hue carries across the manuscript's figures. scripts/palette.py mirrors these constants for the
// Python builders that write colors into viz/*/data/*.json; `python scripts/palette.py check` keeps the two equal.
//
// Import this file directly from each component: press freezes only the ../lib/*.js files a component itself
// imports, not their transitive imports.

// Categorical n=8, in path order (blue -> blue-gray -> green -> olive -> yellow -> brown -> red -> purple).
export const BLUE = "#3471ae";
export const BLUE_GRAY = "#8bb0be";
export const GREEN = "#53af87";
export const OLIVE = "#a7aa6a";
export const YELLOW = "#ebbc00";
export const BROWN = "#9f7d4b";
export const RED = "#dc2100";
export const PURPLE = "#8a629d";
export const CATEGORICAL_8 = [BLUE, BLUE_GRAY, GREEN, OLIVE, YELLOW, BROWN, RED, PURPLE];
// Categorical n=10 (the palette's default count): n=8 plus a second blue-grey and a second brown.
export const CATEGORICAL_10 = [BLUE, "#7298b5", "#99c7c9", GREEN, OLIVE, YELLOW, "#b99345", "#986544", RED, PURPLE];

// Darker companions for thin strokes and small marks, for the fills below 3:1 contrast on paper.
// Possibilities opened and closed: two hues from the palette path that carry no other role or categorical meaning
// (teal at h 180 and mauve at h 353; categorical(seed, 1024) entries 224 and 960). Used for the mutations a fixation
// opens and closes in the S9 neutral-network figure.
export const OPENED = "#83c2b5";
export const CLOSED = "#975a74";

export const STROKE = { [BLUE_GRAY]: "#6d919f", [GREEN]: "#3f9c75", [OLIVE]: "#8f9152", [YELLOW]: "#af8b00",
    "#7298b5": "#6c92ae", "#99c7c9": "#689497", "#b99345": "#ad8638", [OPENED]: "#5e9c90" };
export const strokeOf = (c) => STROKE[c] ?? c;

// Neutrals: the palette's ink -> paper mixes.
export const GRAY = {
    ink: "#181b1e",
    fill: "#3e4144",
    muted: "#686b6e",
    gray: "#a2a4a6",
    line: "#d3d4d6",
    wash: "#eaebec",
};

// Sequential ramps (dark -> light, 9 steps) and the blue <-> red diverging ramp (low / blue end first: a neutral
// near-white centre, and equal chroma on both arms at each step), as written by scripts/palette_dense.ts.
export const BLUE_RAMP = ["#122f4d", "#1e4368", "#2b5885", "#396ea2", "#4884bf", "#5c9cda", "#85b3e0", "#abc9e8", "#d0e0f1"];
export const PURPLE_RAMP = ["#3d2438", "#553450", "#6d456b", "#865787", "#9f69a5", "#b580bf", "#c39fcd", "#d3bddb", "#e4d9ea"];
export const DIVERGING_BLUE_RED = ["#275889", "#3b7ec1", "#68a6e7", "#aecef1", "#f5f5f5", "#efbdb3", "#e08575", "#b85b4b", "#823e33"];

// One meaning per hue across figures.
export const ROLE = {
    primary: BLUE,         // the co-trained model, its training data and its signal (train, co-train, nonsyn, observed)
    heldout: YELLOW,       // held-out data
    baseline: GRAY.muted,  // the MLM-only (lambda = 0) arm
    null: GRAY.gray,       // nulls and references: placebo, permuted, random, guides, the "other" clade
    //   (one exception: a placebo of pure C3 branches beside a pathway view takes the C3 color, PATHWAY_COLORS.C3,
    //   as the matched C3 placebo in the Rubisco C3 -> C4 convergence panels)
    available: GRAY.line,  // the available candidate pool
    theory: GRAY.ink,      // the Kimura fixation curve
    ligand: PURPLE,        // lattice ligand
    allSubs: BROWN,        // all substitutions, synonymous included
    highlight: RED,        // known / called-out (the realized substitution in schematics; the C4 pathway, its origins)
    opened: OPENED,        // possibilities a fixation opens (mutations newly allowed)
    closed: CLOSED,        // possibilities a fixation closes (mutations no longer allowed)
};

// Clades sample the n=10 categorical set in tree order, root -> crown, skipping its blue and red, so no clade shares
// the primary blue (nonsyn, observed) or the highlight red (the C4 pathway) of the panels beside it. Pathways keep C4
// red.
export const CLADE_COLORS = {
    chlorophytes: "#7298b5",
    streptophyte_algae: "#99c7c9",
    liverworts: GREEN,
    mosses: OLIVE,
    lycophytes: YELLOW,
    ferns: "#b99345",
    gymnosperms: "#986544",
    angiosperms: PURPLE,
    other: GRAY.gray,
};
export const PATHWAY_COLORS = { C3: BLUE_GRAY, "C3-C4": YELLOW, C4: RED, CAM: GREEN };
