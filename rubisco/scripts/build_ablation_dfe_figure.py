#!/usr/bin/env python3
"""Supplementary figure: fitness effects of fixed changes under two ablation arms, as a static SVG.

Two rows of three panels, one row per ablation arm, each against the primary model:
  row 1  log-linear fixation (selection enters as exp(gamma), not the Kimura probability phi(gamma))
  row 2  amino acids only (no codons; 19·L candidates, re-scored over the primary's pool)
    A/D  the primary's panel C of the fitness-effects figure: available changes (filled grey) vs fixed changes (blue)
    B/E  the same for the arm, over the same available pool and the same fixed changes
    C/F  each fixed change's gamma under the arm against the primary's (hexagonal bins, log count), with 1:1

Reads only three committed seams in rubisco/source-data/fitness-effects/: dfe.json (the primary's eval bundle),
dfe.loglinear.json (the loglinear arm's eval bundle) and dfe.aa.json (the aa arm, re-scored over the primary's
pool by matched_pool_dfe.py). The fixed changes are the same 63,693 nonsynonymous fixations in all three, in the
same order. Histograms bin the 200,000-value background sample and the full foreground at 0.25 in gamma, as the
fitness-effects figure does.

The SVG labels in IBM Plex Sans and sets tick numerals in IBM Plex Mono, both embedded as WOFF2 subset to the
glyphs the figure uses, since an SVG loaded as an image has no page fonts (as for the other SVGs in
manuscript/figures/). Fonts come from manuscript/viz/lib/fonts/ (SIL OFL).

    build_ablation_dfe_figure.py --bundle rubisco/source-data/fitness-effects \\
        --out manuscript/figures/rubisco-ablation-fitness-effects.svg
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from palette import BLUE_RAMP, GRAY, ROLE  # noqa: E402

FONT_SANS = ROOT / "manuscript/viz/lib/fonts/IBMPlexSans-Variable.woff2"
FONT_MONO = ROOT / "manuscript/viz/lib/fonts/IBMPlexMono-400.woff2"

ROWS = [  # (arm, seam, panel title, hexbin y label)
    ("loglinear", "dfe.loglinear.json", "Log-linear fixation", "Fixed γ, log-linear model"),
    ("aa", "dfe.aa.json", "Amino acids only", "Fixed γ, amino-acid model"),
]
GAMMA_VIEW = (-10.0, 20.0)       # the fitness-effects figure's rubisco window (xmin=-10 xmax=20)
BIN = 0.25
DENSITY_MAX = 0.35
HEX_VIEW = (-15.0, 50.0)         # square, wide enough for the primary's fixed tail (max ~48)
HEX_R = 2.0                      # hexagon circumradius, px

# Geometry (px). Each row: a header line, then the plot area, then tick labels and the axis label.
W = 860
HEAD, PLOT_H, FOOT, ROW_GAP, TOP = 22, 165, 42, 16, 6
DFE_W = 200
COLS = [10, 286, 560]            # panel left edges
Y_GUTTER = 48                    # panel edge -> plot area (y label + tick labels)
CBAR_GAP, CBAR_W = 10, 8

TEXT = "#1a1a1a"                 # the fitness-effects figure's text color
INK = "#333"                     # its axis spines and drift rules
MUTED = GRAY["gray"]             # its 1:1 reference line


def fmt(v, nd=2):
    """Fixed decimals with a typographic minus; values that round to zero print unsigned."""
    s = f"{(0.0 if abs(v) < 0.5 * 10 ** -nd else v):.{nd}f}"
    return s.replace("-", "−")


def tick(v):
    return (f"{v:g}" if v != 0 else "0").replace("-", "−")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------------------------- fonts

class Font:
    """A WOFF2 face: advance widths for layout, and a base64 subset to the characters drawn in it."""

    def __init__(self, path):
        from fontTools.ttLib import TTFont
        self.path = path
        self.tt = TTFont(path)
        self.cmap = self.tt.getBestCmap()
        self.upm = self.tt["head"].unitsPerEm
        self.chars = set()

    def width(self, s, size):
        """Advance width of s at the default instance (weight 400); kerning ignored."""
        hmtx = self.tt["hmtx"]
        return sum(hmtx[self.cmap[ord(c)]][0] for c in s) * size / self.upm

    def use(self, s):
        missing = {c for c in s if ord(c) not in self.cmap}
        if missing:
            sys.exit(f"build_ablation_dfe_figure: {self.path.name} has no glyph for {sorted(missing)}")
        self.chars.update(s)

    def subset_b64(self):
        from fontTools import subset
        from fontTools.ttLib import TTFont
        opts = subset.Options()
        opts.flavor = "woff2"
        opts.layout_features = ["*"]
        opts.hinting = False
        opts.name_IDs = [0, 1, 2, 3, 4, 5, 6]       # keep the copyright/licence-bearing names
        font = TTFont(self.path, recalcTimestamp=False)     # keep head.modified: a byte-reproducible SVG
        sub = subset.Subsetter(opts)
        sub.populate(text="".join(sorted(self.chars | {" "})))
        sub.subset(font)
        buf = io.BytesIO()
        font.flavor = "woff2"
        font.save(buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")


class Svg:
    def __init__(self):
        self.out = []
        self.sans = Font(FONT_SANS)
        self.mono = Font(FONT_MONO)

    def add(self, s):
        self.out.append(s)

    def text(self, x, y, s, *, cls="sans", size=11, fill=TEXT, anchor=None, weight=None, rotate=False):
        (self.sans if cls == "sans" else self.mono).use(s)
        a = f' text-anchor="{anchor}"' if anchor else ""
        w = f' font-weight="{weight}"' if weight else ""
        t = f' transform="rotate(-90 {x:.1f} {y:.1f})"' if rotate else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" fill="{fill}"{a}{w}{t}>'
                 f'{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=INK, width=1.0, dash=None, opacity=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' stroke-opacity="{opacity}"' if opacity is not None else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"{d}{o}/>')

    def render(self, height, defs):
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}">',
            "<style>",
            "  /* Figure fonts: IBM Plex Sans for labels, IBM Plex Mono for tick numerals; both embedded, subset to",
            "     the glyphs used, since an SVG loaded as an image has no page fonts. */",
            '  @font-face{font-family:"IBM Plex Sans";font-style:normal;font-weight:100 700;'
            f'src:url(data:font/woff2;base64,{self.sans.subset_b64()}) format("woff2");}}',
            '  @font-face{font-family:"IBM Plex Mono";font-style:normal;font-weight:400;'
            f'src:url(data:font/woff2;base64,{self.mono.subset_b64()}) format("woff2");}}',
            '  .mono { font-family: "IBM Plex Mono", ui-monospace, Menlo, monospace; }',
            '  .sans { font-family: "IBM Plex Sans", "Helvetica Neue", Helvetica, Arial, sans-serif; }',
            "</style>",
            "<defs>", *defs, "</defs>",
            f'<rect width="{W}" height="{height}" fill="none"/>',
        ]
        return "\n".join(head + self.out + ["</svg>"]) + "\n"


# ---------------------------------------------------------------------------------------------- data

def density(x, edges):
    """Density over the view's bins, normalized by ALL values (so the window shows real, not renormalized,
    densities, as in the fitness-effects figure)."""
    x = np.asarray(x, float)
    return np.histogram(x, edges)[0] / x.size / BIN


def hexbin(x, y, r):
    """Pointy-top hexagons of circumradius r over pixel coordinates: centres (cx, cy) and counts."""
    q = (math.sqrt(3) / 3 * x - y / 3) / r
    s = (2 / 3 * y) / r
    # cube rounding (q, s, -q-s)
    cq, cs = np.round(q), np.round(s)
    cz = np.round(-q - s)
    dq, ds, dz = np.abs(cq - q), np.abs(cs - s), np.abs(cz - (-q - s))
    fix_q = (dq > ds) & (dq > dz)
    fix_s = ~fix_q & (ds > dz)
    cq = np.where(fix_q, -cs - cz, cq)
    cs = np.where(fix_s, -cq - cz, cs)
    keys, counts = np.unique(np.stack([cq, cs], 1).astype(np.int64), axis=0, return_counts=True)
    cx = r * math.sqrt(3) * (keys[:, 0] + keys[:, 1] / 2)
    cy = r * 1.5 * keys[:, 1]
    return cx, cy, counts


def ramp(t):
    """Light -> dark along the palette's blue ramp, piecewise-linear in sRGB, t in [0, 1]."""
    stops = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in BLUE_RAMP[::-1]]
    u = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    k = min(int(u), len(stops) - 2)
    f = u - k
    c = [round(a + (b - a) * f) for a, b in zip(stops[k], stops[k + 1])]
    return "#%02x%02x%02x" % tuple(c)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


# ---------------------------------------------------------------------------------------------- panels

def axes(svg, x0, y0, w, h, xdom, ydom, xticks, yticks, xlabel, ylabel, grid=False):
    sx = lambda v: x0 + (v - xdom[0]) / (xdom[1] - xdom[0]) * w        # noqa: E731
    sy = lambda v: y0 + h - (v - ydom[0]) / (ydom[1] - ydom[0]) * h    # noqa: E731
    if grid:
        for v in yticks:
            if v != ydom[0]:
                svg.line(x0, sy(v), x0 + w, sy(v), stroke=TEXT, width=1, opacity=0.1)
    svg.line(x0, y0, x0, y0 + h)
    svg.line(x0, y0 + h, x0 + w, y0 + h)
    for v in xticks:
        svg.line(sx(v), y0 + h, sx(v), y0 + h + 5)
        svg.text(sx(v), y0 + h + 16, tick(v), cls="mono", size=10.5, anchor="middle")
    for v in yticks:
        svg.line(x0 - 5, sy(v), x0, sy(v))
        svg.text(x0 - 8, sy(v) + 3.6, tick(v), cls="mono", size=10.5, anchor="end")
    svg.text(x0 + w / 2, y0 + h + 34, xlabel, size=11.5, anchor="middle")
    svg.text(x0 - Y_GUTTER + 10, y0 + h / 2, ylabel, size=11.5, anchor="middle", rotate=True)
    return sx, sy


def header(svg, x, y, letter, title):
    svg.text(x, y + 13, letter, size=13.5, weight="700", fill=INK)
    svg.text(x + 16, y + 13, title, size=12, weight="500")


def step_path(edges, ys, sx, sy, close):
    pts = []
    for x1, x2, v in zip(edges[:-1], edges[1:], ys):
        pts += [(sx(x1), sy(v)), (sx(x2), sy(v))]
    if close:
        pts = [(sx(edges[0]), sy(0))] + pts + [(sx(edges[-1]), sy(0))]
    return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) + (" Z" if close else "")


def dfe_panel(svg, x, y, letter, title, dfe, clip_id):
    edges = np.arange(GAMMA_VIEW[0], GAMMA_VIEW[1] + BIN / 2, BIN)
    bg, fg = np.asarray(dfe["background"]), np.asarray(dfe["foreground"])
    da, df = density(bg, edges), density(fg, edges)
    if max(da.max(), df.max()) > DENSITY_MAX:
        sys.exit(f"build_ablation_dfe_figure: a density exceeds the shared y window {DENSITY_MAX}")
    header(svg, x, y, letter, title)
    x0, y0 = x + Y_GUTTER, y + HEAD
    sx, sy = axes(svg, x0, y0, DFE_W, PLOT_H, GAMMA_VIEW, (0, DENSITY_MAX), list(range(-10, 21, 5)),
                  [0, 0.1, 0.2, 0.3], "Scaled selective coefficient γ", "Density", grid=True)
    svg.add(f'<g clip-path="url(#{clip_id})">')
    svg.add(f'<path d="{step_path(edges, da, sx, sy, True)}" fill="{ROLE["available"]}" fill-opacity="0.55"/>')
    svg.add(f'<path d="{step_path(edges, df, sx, sy, False)}" fill="none" stroke="{ROLE["primary"]}" '
            f'stroke-width="1.8" stroke-linejoin="round"/>')
    svg.add("</g>")
    for v in (-1, 1):                                     # the drift band |gamma| < 1
        svg.line(sx(v), y0, sx(v), y0 + PLOT_H, dash="2,3", opacity=0.7)
    # Legend in the empty upper right, clear of the drift band: swatch, label, and the median in a mono column.
    right = x0 + DFE_W - 2
    rows = [("fixed", fmt(np.median(fg))), ("available", fmt(np.median(bg)))]
    num_w = max(svg.mono.width(v, 10.5) for _, v in rows)
    left = right - num_w - 8 - max(svg.sans.width(k, 11) for k, _ in rows) - 17
    if left < sx(1) + 6:
        sys.exit("build_ablation_dfe_figure: the legend would cross the drift band")
    svg.text(left, y0 + 11, "Median γ", size=10.5, fill=GRAY["muted"])
    for k, (label, value) in enumerate(rows):
        ly = y0 + 25 + 14 * k
        if label == "fixed":
            svg.line(left, ly - 3.5, left + 12, ly - 3.5, stroke=ROLE["primary"], width=1.8)
        else:
            svg.add(f'<rect x="{left:.1f}" y="{ly - 8:.1f}" width="12" height="9" fill="{ROLE["available"]}"/>')
        svg.text(left + 17, ly, label, size=11)
        svg.text(right, ly, value, cls="mono", size=10.5, anchor="end")
    return {"available_median": float(np.median(bg)), "fixed_median": float(np.median(fg)),
            "fixed_frac_pos": float(np.mean(fg > 0)), "kappa": dfe["kappa"]}


def hex_panel(svg, x, y, letter, title, xg, yg, ylabel, cmax, clip_id):
    header(svg, x, y, letter, title)
    x0, y0, S = x + Y_GUTTER, y + HEAD, PLOT_H
    ticks = list(range(-10, 51, 10))
    sx, sy = axes(svg, x0, y0, S, S, HEX_VIEW, HEX_VIEW, ticks, ticks, "Fixed γ, primary model", ylabel)
    inside = (xg >= HEX_VIEW[0]) & (xg <= HEX_VIEW[1]) & (yg >= HEX_VIEW[0]) & (yg <= HEX_VIEW[1])
    if not inside.all():
        sys.exit(f"build_ablation_dfe_figure: {int((~inside).sum())} fixed changes fall outside {HEX_VIEW}")
    px = (xg - HEX_VIEW[0]) / (HEX_VIEW[1] - HEX_VIEW[0]) * S
    py = (HEX_VIEW[1] - yg) / (HEX_VIEW[1] - HEX_VIEW[0]) * S
    cx, cy, n = hexbin(px, py, HEX_R)
    svg.add(f'<g clip-path="url(#{clip_id})">')
    for i in np.argsort(n, kind="stable"):
        c = ramp(math.log(n[i]) / math.log(cmax))
        svg.add(f'<use href="#hex" x="{x0 + cx[i]:.2f}" y="{y0 + cy[i]:.2f}" fill="{c}"/>')
    svg.add("</g>")
    svg.line(sx(HEX_VIEW[0]), sy(HEX_VIEW[0]), sx(HEX_VIEW[1]), sy(HEX_VIEW[1]), stroke=MUTED, width=1.2,
             dash="4,3")
    rho = spearman(xg, yg)
    svg.text(x0 + 8, y0 + 14, f"Spearman ρ = {rho:.2f}", size=11)
    # colorbar (log count), shared scale across rows
    bx = x0 + S + CBAR_GAP
    svg.add(f'<rect x="{bx:.1f}" y="{y0:.1f}" width="{CBAR_W}" height="{S}" fill="url(#cbar)"/>')
    for v in (1, 10, 100, 1000):
        if v <= cmax:
            ty = y0 + S - math.log(v) / math.log(cmax) * S
            svg.line(bx + CBAR_W, ty, bx + CBAR_W + 4, ty)
            svg.text(bx + CBAR_W + 7, ty + 3.6, f"{v:,}", cls="mono", size=10.5)
    lx = bx + CBAR_W + 7 + svg.mono.width("1,000", 10.5) + 14
    svg.text(lx, y0 + S / 2, "Fixed changes per hexagon", size=11, anchor="middle", rotate=True)
    return {"rho": rho, "n_hex": int(n.size), "max_count": int(n.max())}


def build(bundle, out):
    prim = json.loads((bundle / "dfe.json").read_text())
    arms = {arm: json.loads((bundle / f).read_text()) for arm, f, _, _ in ROWS}
    for arm, d in arms.items():
        for k in ("foreground_nsub", "foreground_terminal", "n_background_full", "n_foreground"):
            if d[k] != prim[k]:
                sys.exit(f"build_ablation_dfe_figure: {arm} {k} does not match the primary's")
    xg = np.asarray(prim["foreground"], float)
    n_fixed = xg.size

    # one log color scale for both hexbin panels
    def hex_counts(yg):
        px = (xg - HEX_VIEW[0]) / (HEX_VIEW[1] - HEX_VIEW[0]) * PLOT_H
        py = (HEX_VIEW[1] - yg) / (HEX_VIEW[1] - HEX_VIEW[0]) * PLOT_H
        return hexbin(px, py, HEX_R)[2]
    cmax = max(int(hex_counts(np.asarray(arms[a]["foreground"], float)).max()) for a, _, _, _ in ROWS)

    svg = Svg()
    defs, summary = [], {"n_fixed": n_fixed, "rows": {}}
    row_h = HEAD + PLOT_H + FOOT
    for r, (arm, _, title, ylabel) in enumerate(ROWS):
        y = TOP + r * (row_h + ROW_GAP)
        L = "ABCDEF"[3 * r:3 * r + 3]
        ids = [f"clip{r}{c}" for c in range(3)]
        for c, cid in enumerate(ids):
            w = DFE_W if c < 2 else PLOT_H
            defs.append(f'<clipPath id="{cid}"><rect x="{COLS[c] + Y_GUTTER}" y="{y + HEAD}" width="{w}" '
                        f'height="{PLOT_H}"/></clipPath>')
        d = arms[arm]
        s_prim = dfe_panel(svg, COLS[0], y, L[0], f"Primary model (κ = {prim['kappa']:.3f})", prim, ids[0])
        s_arm = dfe_panel(svg, COLS[1], y, L[1], f"{title} (κ = {d['kappa']:.3f})", d, ids[1])
        s_hex = hex_panel(svg, COLS[2], y, L[2], f"The same {n_fixed:,} fixed changes", xg,
                          np.asarray(d["foreground"], float), ylabel, cmax, ids[2])
        summary["rows"][arm] = {"primary": s_prim, "arm": s_arm, "hexbin": s_hex}
    height = TOP + 2 * row_h + ROW_GAP

    hx = " ".join(f"{HEX_R * math.cos(math.radians(60 * k + 30)):.3f},"
                  f"{HEX_R * math.sin(math.radians(60 * k + 30)):.3f}" for k in range(6))
    defs.append(f'<polygon id="hex" points="{hx}"/>')
    stops = "".join(f'<stop offset="{k / 20:.2f}" stop-color="{ramp(k / 20)}"/>' for k in range(21))
    defs.append(f'<linearGradient id="cbar" x1="0" y1="1" x2="0" y2="0">{stops}</linearGradient>')

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg.render(height, defs))
    summary["hex_color_max"] = cmax
    print(json.dumps(summary, indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", default=str(ROOT / "rubisco/source-data/fitness-effects"),
                    help="dir holding dfe.json, dfe.loglinear.json and dfe.aa.json")
    ap.add_argument("--out", default=str(ROOT / "manuscript/figures/rubisco-ablation-fitness-effects.svg"))
    args = ap.parse_args(argv)
    build(pathlib.Path(args.bundle), pathlib.Path(args.out))


if __name__ == "__main__":
    main()
