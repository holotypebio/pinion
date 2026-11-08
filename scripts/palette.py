"""The Pegasus palette and the one meaning each hue carries across the manuscript's figures.

Mirrors ``manuscript/viz/lib/palette.js``, which is the reference for the components. This copy serves the Python builders
that write colors into ``manuscript/viz/*/data/*.json``. The source is the palette repo (``../palette``, seed
``default/palette.config.json``, computed by ``src/palette.ts``).

    python scripts/palette.py check     # assert every constant here equals its manuscript/viz/lib/palette.js twin

``categorical_dense(n)`` draws any number of categorical colors (e.g. 182 taxonomic orders in an Auspice tree) from
``scripts/palette_dense.json``, a dense sample of the palette's categorical path written by ``scripts/palette_dense.ts``.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

# Categorical n=8, in path order (blue -> blue-gray -> green -> olive -> yellow -> brown -> red -> purple).
BLUE = "#3471ae"
BLUE_GRAY = "#8bb0be"
GREEN = "#53af87"
OLIVE = "#a7aa6a"
YELLOW = "#ebbc00"
BROWN = "#9f7d4b"
RED = "#dc2100"
PURPLE = "#8a629d"
CATEGORICAL_8 = [BLUE, BLUE_GRAY, GREEN, OLIVE, YELLOW, BROWN, RED, PURPLE]
# Categorical n=10 (the palette's default count): n=8 plus a second blue-grey and a second brown.
CATEGORICAL_10 = [BLUE, "#7298b5", "#99c7c9", GREEN, OLIVE, YELLOW, "#b99345", "#986544", RED, PURPLE]

# Darker companions for thin strokes and small marks, for the fills below 3:1 contrast on paper.
# Possibilities opened and closed: two hues from the palette path that carry no other role or categorical meaning
# (teal at h 180 and mauve at h 353; categorical(seed, 1024) entries 224 and 960). Used for the mutations a fixation
# opens and closes in the S9 neutral-network figure.
OPENED = "#83c2b5"
CLOSED = "#975a74"

STROKE = {BLUE_GRAY: "#6d919f", GREEN: "#3f9c75", OLIVE: "#8f9152", YELLOW: "#af8b00",
          "#7298b5": "#6c92ae", "#99c7c9": "#689497", "#b99345": "#ad8638", OPENED: "#5e9c90"}


def stroke_of(c):
    return STROKE.get(c, c)


# Neutrals: the palette's ink -> paper mixes.
GRAY = {"ink": "#181b1e", "fill": "#3e4144", "muted": "#686b6e", "gray": "#a2a4a6", "line": "#d3d4d6",
        "wash": "#eaebec"}

# Sequential ramps (dark -> light, 9 steps) and the blue <-> red diverging ramp (low / blue end first: a neutral
# near-white centre, and equal chroma on both arms at each step), as written by scripts/palette_dense.ts.
BLUE_RAMP = ["#122f4d", "#1e4368", "#2b5885", "#396ea2", "#4884bf", "#5c9cda", "#85b3e0", "#abc9e8", "#d0e0f1"]
PURPLE_RAMP = ["#3d2438", "#553450", "#6d456b", "#865787", "#9f69a5", "#b580bf", "#c39fcd", "#d3bddb", "#e4d9ea"]
DIVERGING_BLUE_RED = ["#275889", "#3b7ec1", "#68a6e7", "#aecef1", "#f5f5f5", "#efbdb3", "#e08575", "#b85b4b",
                      "#823e33"]

# One meaning per hue across figures.
ROLE = {
    "primary": BLUE,          # the co-trained model, its training data and its signal (train, co-train, nonsyn, observed)
    "heldout": YELLOW,        # held-out data
    "baseline": GRAY["muted"],  # the MLM-only (lambda = 0) arm
    "null": GRAY["gray"],     # nulls and references: placebo, permuted, random, guides, the "other" clade
    #   (one exception: a placebo of pure C3 branches beside a pathway view takes the C3 color, PATHWAY_COLORS["C3"],
    #   as the matched C3 placebo in the Rubisco C3 -> C4 convergence panels)
    "available": GRAY["line"],  # the available candidate pool
    "theory": GRAY["ink"],    # the Kimura fixation curve
    "ligand": PURPLE,         # lattice ligand
    "allSubs": BROWN,         # all substitutions, synonymous included
    "highlight": RED,         # known / called-out (the realized substitution in schematics; the C4 pathway, its origins)
    "opened": OPENED,         # possibilities a fixation opens (mutations newly allowed)
    "closed": CLOSED,         # possibilities a fixation closes (mutations no longer allowed)
}

# Clades sample the n=10 categorical set in tree order, root -> crown, skipping its blue and red, so no clade shares
# the primary blue (nonsyn, observed) or the highlight red (the C4 pathway) of the panels beside it. Pathways keep C4
# red.
CLADE_COLORS = {
    "chlorophytes": "#7298b5",
    "streptophyte_algae": "#99c7c9",
    "liverworts": GREEN,
    "mosses": OLIVE,
    "lycophytes": YELLOW,
    "ferns": "#b99345",
    "gymnosperms": "#986544",
    "angiosperms": PURPLE,
    "other": GRAY["gray"],
}
PATHWAY_COLORS = {"C3": BLUE_GRAY, "C3-C4": YELLOW, "C4": RED, "CAM": GREEN}

JS = pathlib.Path(__file__).resolve().parents[1] / "manuscript" / "viz" / "lib" / "palette.js"
DENSE = pathlib.Path(__file__).resolve().parent / "palette_dense.json"


def categorical_dense(n):
    """``n`` categorical colors spread evenly along the palette path (blue -> purple): evenly spaced picks from the
    dense equal-ΔE sample, which approximates the palette's own ``categorical(n)`` for large n."""
    colors = json.loads(DENSE.read_text())["colors"]
    if n == 1:
        return [colors[0]]
    return [colors[round(i * (len(colors) - 1) / (n - 1))] for i in range(n)]


def _parse_js(text):
    """The palette.js constants as Python values: hex scalars, hex arrays, and objects whose values are hexes or
    references to the scalars / GRAY entries (``BLUE``, ``GRAY.muted``); computed keys (``[BLUE_GRAY]``) resolve."""
    out = {}

    def val(tok):
        tok = tok.strip()
        if tok.startswith('"'):
            return tok.strip('"')
        if tok.startswith("GRAY."):
            return out["GRAY"][tok[5:]]
        return out[tok]

    # comments first: a ';' inside a comment would otherwise end the constant early (ROLE's comments have one)
    text = re.sub(r"//[^\n]*", "", text)
    for name, body in re.findall(r"export const (\w+) = ([^;]+);", text, flags=re.S):
        body = body.strip()
        if body.startswith('"'):
            out[name] = body.strip('"')
        elif body.startswith("["):
            out[name] = [val(t) for t in body[1:-1].split(",") if t.strip()]
        elif body.startswith("{"):
            obj = {}
            for line in re.sub(r"//[^\n]*", "", body[1:-1]).replace("\n", " ").split(","):
                if not line.strip():
                    continue
                k, v = line.split(":", 1)
                k = k.strip().strip('"')
                k = val(k[1:-1]) if k.startswith("[") else k
                obj[k] = val(v)
            out[name] = obj
    return out


def check():
    js = _parse_js(JS.read_text())
    py = {k: v for k, v in globals().items() if k.isupper() and k not in ("JS", "DENSE")}
    bad = [k for k in py if js.get(k) != py[k]] + [k for k in js if k not in py]
    for k in bad:
        print(f"MISMATCH {k}: palette.py={py.get(k)!r} palette.js={js.get(k)!r}")
    derived = json.loads(DENSE.read_text())
    if derived["diverging_blue_red"] != DIVERGING_BLUE_RED:
        bad.append("DIVERGING_BLUE_RED vs palette_dense.json")
        print(f"MISMATCH DIVERGING_BLUE_RED: palette.py={DIVERGING_BLUE_RED} "
              f"palette_dense.json={derived['diverging_blue_red']}")
    dense = derived["colors"]
    if dense[0] != BLUE or dense[-1] != PURPLE:
        bad.append("DENSE ends")
        print(f"MISMATCH palette_dense.json ends: {dense[0]} .. {dense[-1]} (want {BLUE} .. {PURPLE})")
    for pin in (BLUE, YELLOW, RED, PURPLE, GREEN):
        if pin not in dense:
            bad.append("DENSE pins")
            print(f"MISMATCH palette_dense.json lacks pinned hue {pin}")
    if bad:
        sys.exit(1)
    print(f"palette.py == manuscript/viz/lib/palette.js ({len(py)} constants); palette_dense.json diverging, ends and pins ok")


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        sys.exit(__doc__)
    check()
