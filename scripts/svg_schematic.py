"""
Shared drawing helpers for the manuscript's schematic SVGs (scripts/build_model_figure.py,
scripts/build_substitutions_figure.py): the palette, one canvas width and type scale, the running
example, and the drawing primitives. manuscript/viz/lib/schematic.js ports them for the schematics
drawn as viz components (next-substitution-task), and the two should stay in step.

Text is IBM Plex Sans for labels and IBM Plex Mono for residues, embedded as WOFF2 subsets of
the fonts in manuscript/viz/lib/fonts (SIL OFL) -- only the glyphs a figure draws -- so a figure renders the
same as an <img> in the browser and as the PNG `press figures` makes for LaTeX. Every label is
measured with the font's own advance widths, and emit() warns about any that runs off the
canvas. Output is byte-reproducible.

    from svg_schematic import *
    def draw(): txt(20, 40, "the *{italic} m!{*}", size=11); arrow(20, 50, 80, 50)
    emit(path, width, yoff, height, draw)

Text takes a small markup: _{sub} ^{sup} *{italic} @{blue} !{red}, nesting freely.
"""
import base64, io, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "manuscript/viz/lib/fonts"

# ---------------------------------------------------------------- palette ---
INK      = "#0b0b0b"
TEXT     = "#52514e"
MUTED    = "#898781"
FAINT    = "#a9a7a1"
RULE     = "#dedcd8"
TREELN   = "#bfbdb8"
LANDLN   = "#9d9d9d"   # a fitness landscape, grey as in mlm_logodds
BLUE     = "#3471ae"   # sequences / the model
BLUEFILL = "#e1eaf3"
BLUEMID  = "#99b7d6"
BLUEPALE = "#f2f6fb"
RED      = "#dc2100"   # the realized substitution m*
REDFILL  = "#faded9"
CREAM    = "#f1efe8"
CREAMLN  = "#ddd9ce"
OFFW     = "#fcfcfb"
BOXLN    = "#d7d5d0"
GREY     = "#eef1f4"
GREYLN   = "#c2cad3"

# ------------------------------------------------------ canvas and type ---
# press sets every figure at column width (the whole HTML column, \textwidth in LaTeX), so one
# canvas width and one type scale keep the schematics' text the same size on the page: 640
# units puts 10.5-unit text near 7 pt in the 15 cm LaTeX column and near 12.7 px in the
# ~775 px HTML column.
W      = 640
ML, MR = 14, 626

F_CALL  = 13            # the one big callout
F_HEAD  = 11            # bold section labels
F_BODY  = 10.5          # labels, captions and equations
F_SMALL = 10            # secondary labels -- the floor
F_RES   = 11.5          # residue glyphs

# ------------------------------------------------------ running example ---
# One example runs through every schematic: the parent K L Y G T, whose focal residue Y
# (codon TAT) becomes F (TTT) -- the realized substitution m*.
RES, FOC = ["K", "L", "Y", "G", "T"], 2
REF, ALT = RES[FOC], "F"


# ------------------------------------------------------------------ fonts ---
class Font:
    """A WOFF2 face: advance widths for layout, and a base64 subset of the characters drawn."""

    def __init__(self, name):
        from fontTools.ttLib import TTFont
        self.path = FONTS / name
        self.tt = TTFont(self.path)
        self.cmap = self.tt.getBestCmap()
        self.upm = self.tt["head"].unitsPerEm
        self.chars = set()

    def width(self, s, size):
        hmtx = self.tt["hmtx"]
        return sum(hmtx[self.cmap[ord(c)]][0] for c in s if ord(c) in self.cmap) * size / self.upm

    def use(self, s):
        missing = {c for c in s if ord(c) not in self.cmap}
        if missing:
            sys.exit(f"svg_schematic: {self.path.name} has no glyph for {sorted(missing)}")
        self.chars.update(s)

    def subset_b64(self):
        from fontTools import subset
        from fontTools.ttLib import TTFont
        opts = subset.Options()
        opts.flavor = "woff2"
        opts.layout_features = ["*"]
        opts.hinting = False
        opts.name_IDs = [0, 1, 2, 3, 4, 5, 6]            # keep the licence-bearing names
        font = TTFont(self.path, recalcTimestamp=False)   # a byte-reproducible SVG
        sub = subset.Subsetter(opts)
        sub.populate(text="".join(sorted(self.chars | {" "})))
        sub.subset(font)
        buf = io.BytesIO()
        font.flavor = "woff2"
        font.save(buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")


FACES = {
    ("sans", False): Font("IBMPlexSans-Variable.woff2"),
    ("sans", True):  Font("IBMPlexSans-Italic-Variable.woff2"),
    ("mono", "400"): Font("IBMPlexMono-400.woff2"),
    ("mono", "600"): Font("IBMPlexMono-600.woff2"),
}

def style_block():
    def face(family, style, weight, font):
        return (f'  @font-face{{font-family:"{family}";font-style:{style};font-weight:{weight};'
                f'src:url(data:font/woff2;base64,{font.subset_b64()}) format("woff2");}}')
    rules = [face("IBM Plex Sans", "normal", "100 700", FACES[("sans", False)])]
    if FACES[("sans", True)].chars:
        rules.append(face("IBM Plex Sans", "italic", "100 700", FACES[("sans", True)]))
    for wt in ("400", "600"):
        if FACES[("mono", wt)].chars:
            rules.append(face("IBM Plex Mono", "normal", wt, FACES[("mono", wt)]))
    return "\n".join([
        "<style>",
        "  /* Figure fonts: IBM Plex Sans for labels, IBM Plex Mono for residues and",
        "     nucleotides; both embedded, since an SVG loaded as an image has no page fonts. */",
        *rules,
        '  .mono { font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace; }',
        '  .sans { font-family: "IBM Plex Sans", "Helvetica Neue", Helvetica, Arial, sans-serif; }',
        "</style>",
    ])


out, extents = [], []
def add(s): out.append(s)

# ------------------------------------------------------------ rich text -----
MARKS = {"_": 'baseline-shift="sub" font-size="0.68em"',
         "^": 'baseline-shift="super" font-size="0.68em"',
         "*": 'font-style="italic"',
         "@": f'fill="{BLUE}"',
         "!": f'fill="{RED}"'}

def _parse(s, italic=False, scale=1.0):
    """mini markup: _{sub} ^{sup} *{italic} @{blue} !{red}; nests freely.
    Returns (svg, [(text, italic, scale)]) -- the tspans and the runs to measure and subset."""
    svg, runs, buf, i, n = [], [], [], 0, len(s)
    def flush():
        if buf:
            t = "".join(buf)
            runs.append((t, italic, scale))
            svg.append(t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
            buf.clear()
    while i < n:
        ch = s[i]
        if ch in MARKS and i + 1 < n and s[i + 1] == "{":
            depth, j = 1, i + 2
            while j < n and depth:
                if s[j] == "{":   depth += 1
                elif s[j] == "}": depth -= 1
                j += 1
            flush()
            inner_svg, inner_runs = _parse(s[i + 2:j - 1], italic or ch == "*",
                                           scale * (0.68 if ch in "_^" else 1.0))
            svg.append(f"<tspan {MARKS[ch]}>{inner_svg}</tspan>")
            runs.extend(inner_runs)
            i = j
        else:
            buf.append(ch)
            i += 1
    flush()
    return "".join(svg), runs

def txt(x, y, s, size=F_BODY, fill=TEXT, anchor="start", cls="sans", weight=None):
    svg, runs = _parse(s)
    w = 0.0
    for t, ital, sc in runs:
        face = FACES[("mono", "600" if weight in ("600", "700") else "400")] if cls == "mono" \
            else FACES[("sans", ital)]
        face.use(t)
        w += face.width(t, size * sc) * (1.04 if cls == "sans" and weight in ("600", "700") else 1.0)
    x0 = x - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
    extents.append((x0, x0 + w, s))
    a = [f'x="{x:.1f}" y="{y:.1f}"', f'class="{cls}"', f'font-size="{size}"', f'fill="{fill}"']
    if anchor != "start": a.append(f'text-anchor="{anchor}"')
    if weight: a.append(f'font-weight="{weight}"')
    add(f'<text {" ".join(a)}>{svg}</text>')

def rect(x, y, w, h, r=4, fill="none", stroke=BOXLN, sw=0.9, dash=None):
    a = [f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"', f'rx="{r}"',
         f'fill="{fill}"', f'stroke="{stroke}"', f'stroke-width="{sw}"']
    if dash: a.append(f'stroke-dasharray="{dash}"')
    add(f'<rect {" ".join(a)}/>')

def line(x1, y1, x2, y2, stroke=RULE, sw=0.9, dash=None, cap="round", op=None):
    a = [f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"',
         f'stroke="{stroke}"', f'stroke-width="{sw}"', f'stroke-linecap="{cap}"']
    if dash: a.append(f'stroke-dasharray="{dash}"')
    if op:   a.append(f'opacity="{op}"')
    add(f'<line {" ".join(a)}/>')

def path(d, stroke=MUTED, sw=1.1, fill="none", marker=None, op=None):
    a = [f'd="{d}"', f'fill="{fill}"', f'stroke="{stroke}"', f'stroke-width="{sw}"',
         'stroke-linecap="round"', 'stroke-linejoin="round"']
    if marker: a.append(f'marker-end="url(#{marker})"')
    if op:     a.append(f'opacity="{op}"')
    add(f'<path {" ".join(a)}/>')

def arrow(x1, y1, x2, y2, stroke=MUTED, sw=1.1, marker="agray"):
    path(f"M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}", stroke=stroke, sw=sw, marker=marker)

def circ(cx, cy, r, fill="#fff", stroke=BLUE, sw=1.0):
    add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>')


# ================================================================== emit =====
def emit(path_, width, yoff, height, draw, markers=(("agray", MUTED), ("ablue", BLUE)), marker_size=6):
    """Render one figure into its own canvas, shifted up by yoff, with only the glyphs it
    draws embedded and an arrowhead marker per (id, colour); warn about any label that
    runs off the canvas."""
    out.clear(); extents.clear()
    for f in FACES.values(): f.chars.clear()
    draw()
    body = out[:]
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">', style_block(), "", "<defs>"]
    for name, col in markers:
        head.append(f'<marker id="{name}" viewBox="0 0 10 10" refX="8.6" refY="5" '
                    f'markerWidth="{marker_size}" markerHeight="{marker_size}" orient="auto-start-reverse">'
                    f'<path d="M0.6,0.9 L9,5 L0.6,9.1 Z" fill="{col}"/></marker>')
    head += ["</defs>", f'<rect width="{width}" height="{height}" fill="none"/>',
             f'<g transform="translate(0,{-yoff})">']
    path_.write_text("\n".join(head + body + ["</g>", "</svg>", ""]))
    for x0, x1, s in extents:
        if x0 < 2 or x1 > width - 2:
            print(f"  warning: {s!r} spans {x0:.0f}..{x1:.0f}, outside 0..{width}")
    print("wrote", path_, f"({width} x {height})")
