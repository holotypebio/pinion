#!/usr/bin/env python3
"""Draw the paper's link-preview card, ``manuscript/figures/card.png`` (laptop, stdlib and a Chromium).

The card is what a link to the paper shows when it is posted: the title beside the Rubisco preference space of
Figure 9A. It is drawn from that figure's committed data (``manuscript/viz/context-dependence/data/rubisco.json``):
the same nodes and branches in the same colors, without axes, turned a quarter and flipped so that the tree runs
across the card. ``card:`` in the manuscript's front matter names the result.

The title is set in the paper's text face, which is licensed and not in this repository: pass its file, as press's
holotype theme carries it. A headless Chromium (Chrome, by default) takes the picture, at twice 1200x630.

    scripts/build_card.py --title-font ../press/themes/holotype/fonts/licensed/martina-plantijn-regular.woff2

Re-run it when the title or the figure's data changes.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "manuscript"
DATA = MANUSCRIPT / "viz/context-dependence/data/rubisco.json"
LABEL_FONT = MANUSCRIPT / "viz/lib/fonts/IBMPlexSans-Variable.woff2"

# The title as the card breaks it: joined, it must be the manuscript's.
TITLE = ["Next-substitution prediction", "maps protein fitness", "landscapes"]
# What the picture is, in a line over its legend.
CAPTION = "The fitness landscape of Rubisco across green plants"

W, H = 1200, 630
TOP, BOTTOM, RIGHT = 40, 40, 48       # px around the tree, which sits against the right edge
PAPER, INK = "#f7f8f9", "#161616"     # the page's ground and text, as the holotype theme sets them
CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium", "chromium-browser"]


def manuscript_title() -> str:
    match = re.search(r"^title:\s*(.+)$", (MANUSCRIPT / "pinion.md").read_text(), re.M)
    return match.group(1).strip().strip("\"'") if match else ""


def tree_svg() -> str:
    """The figure's nodes and branches, in the card's frame."""
    d = json.loads(DATA.read_text())
    e = d["embedding"]
    color = {c["variant"]: c["color"] for c in d["colors"]["clade"]}

    # The figure's plane is PC2 across and PC1 up, rotated 135 degrees counter-clockwise. The card turns that a
    # further quarter counter-clockwise and flips it top to bottom: the lycophytes point left, the angiosperms sit
    # top right, and the upper-left corner is free for the title.
    rot = 3 * math.pi / 4

    def at(pc1: float, pc2: float) -> tuple[float, float]:
        fx = pc2 * math.cos(rot) - pc1 * math.sin(rot)
        fy = pc2 * math.sin(rot) + pc1 * math.cos(rot)
        return -fy, -fx

    points = [(*at(p[0], p[1]), e["clades"][p[2]]) for p in e["points"]]
    nodes = [(*at(p[0], p[1]), e["clades"][p[2]]) for p in e["tree"]["nodes"]]
    xs, ys = [n[0] for n in nodes], [n[1] for n in nodes]
    k = (H - TOP - BOTTOM) / (max(ys) - min(ys))            # px per unit, on both axes
    left = W - RIGHT - (max(xs) - min(xs)) * k

    def px(x: float, y: float) -> str:
        return f"{left + (x - min(xs)) * k:.1f},{TOP + (max(ys) - y) * k:.1f}"

    # Each branch takes its child's color, and the clades are drawn in the figure's order.
    paths: dict[str, list[str]] = {c: [] for c in e["clades"]}
    for j, parent in enumerate(e["tree"]["parent"]):
        if parent >= 0:
            paths[nodes[j][2]].append(f"M{px(*nodes[parent][:2])}L{px(*nodes[j][:2])}")
    branches = "".join(
        f'<path d="{"".join(p)}" fill="none" stroke="{color[c]}" stroke-width="1" stroke-opacity="0.4" stroke-linecap="round"/>'
        for c, p in paths.items() if p)
    dots = "".join('<circle cx="{}" cy="{}" r="2.9" fill="{}"/>'.format(*px(x, y).split(","), color[c]) for x, y, c in points)
    legend = "".join(
        f'<div><i style="background:{c["color"]}"></i>{c["display_name"]}</div>'
        for c in sorted((c for c in d["colors"]["clade"] if c["is_major"]), key=lambda c: c["order"]))
    return (f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{branches}<g fill-opacity="0.6">{dots}</g></svg>'
            f'<div class="legend">{legend}</div>')


def page(title_font: pathlib.Path) -> str:
    def b64(p: pathlib.Path) -> str:
        return base64.b64encode(p.read_bytes()).decode()

    # The legend stops short of the bottom-left corner, where X sets the title over the image.
    return f"""<!doctype html><meta charset="utf-8"><style>
@font-face {{ font-family: Title; src: url(data:font/woff2;base64,{b64(title_font)}) format("woff2"); }}
@font-face {{ font-family: Label; font-weight: 100 700; src: url(data:font/woff2;base64,{b64(LABEL_FONT)}) format("woff2"); }}
html, body {{ margin: 0; }}
body {{ width: {W}px; height: {H}px; background: {PAPER}; color: {INK}; position: relative; overflow: hidden; }}
svg {{ position: absolute; inset: 0; }}
h1 {{ position: absolute; left: 60px; top: 44px; margin: 0; white-space: nowrap;
     font: 400 60px/1.12 Title, serif; letter-spacing: -0.012em; }}
.caption {{ position: absolute; left: 62px; top: 388px; white-space: nowrap; font: 500 20px/1.2 Label, sans-serif; }}
.legend {{ position: absolute; left: 62px; top: 432px; font: 400 18.5px/1.2 Label, sans-serif; color: #333;
          display: grid; grid-template-rows: repeat(3, auto); grid-auto-flow: column; gap: 9px 30px; }}
.legend div {{ display: flex; align-items: center; gap: 10px; }}
.legend i {{ width: 15px; height: 15px; border-radius: 3px; flex: none; }}
</style>
{tree_svg()}
<h1>{"<br>".join(TITLE)}</h1>
<div class="caption">{CAPTION}</div>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title-font", type=pathlib.Path, required=True, help="the title's font file (woff2)")
    ap.add_argument("--out", type=pathlib.Path, default=MANUSCRIPT / "figures/card.png")
    ap.add_argument("--chrome", help="a Chrome or Chromium to take the picture with")
    args = ap.parse_args()

    if " ".join(TITLE) != manuscript_title():
        sys.exit(f"build_card: the card's title is {' '.join(TITLE)!r}, the manuscript's {manuscript_title()!r}")
    chrome = next((c for c in ([args.chrome] if args.chrome else CHROMES) if shutil.which(c)), None)
    if not chrome:
        sys.exit("build_card: no Chrome or Chromium found; name one with --chrome")

    with tempfile.TemporaryDirectory() as tmp:
        html = pathlib.Path(tmp) / "card.html"
        html.write_text(page(args.title_font))
        subprocess.run(
            [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
             f"--window-size={W},{H}", "--virtual-time-budget=3000", f"--screenshot={args.out.resolve()}", html.as_uri()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"build_card: wrote {args.out}")


if __name__ == "__main__":
    main()
