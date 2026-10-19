#!/usr/bin/env python
"""Render a slice of the manuscript to standalone HTML for review.

This is NOT `press build`. press is not publicly released and is not installed here, so this
cannot reproduce the themed bundle, the interactive `component=` figures, or citation
resolution. It covers exactly the case we need for review: static `src=figures/*.svg` figures,
KaTeX-free math left as written, and `[@fig:x]` turned into resolved figure numbers.

Anything it cannot render faithfully is left visible rather than silently dropped -- an
interactive component becomes a labelled placeholder, so a reviewer can never mistake this
preview for the real build.
"""
from __future__ import annotations

import argparse
import html
import os
import re

import markdown

FIG_OPEN = re.compile(r"^:::figure\{#fig:([^\s}]+)([^}]*)\}\s*$")
SRC = re.compile(r"src=([^\s}]+)")
COMPONENT = re.compile(r"component=([^\s}]+)")


def collect(md_text):
    """-> ordered list of figure ids, so [@fig:x] can resolve to a number."""
    return [m.group(1) for line in md_text.splitlines() if (m := FIG_OPEN.match(line))]


def convert(md_text, base_dir, order):
    num = {fid: i + 1 for i, fid in enumerate(order)}
    out, i = [], 0
    lines = md_text.splitlines()
    while i < len(lines):
        m = FIG_OPEN.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1; continue
        fid, attrs = m.group(1), m.group(2)
        body, i = [], i + 1
        while i < len(lines) and lines[i].strip() != ":::":
            body.append(lines[i]); i += 1
        i += 1
        cap = markdown.markdown("\n".join(body), extensions=["extra"])
        src = SRC.search(attrs)
        comp = COMPONENT.search(attrs)
        if src:
            p = os.path.join(base_dir, src.group(1))
            if os.path.exists(p) and p.endswith(".svg"):
                art = open(p).read()
                art = art[art.index("<svg"):]                 # drop the XML prolog for inlining
            else:
                art = f'<p class="missing">missing figure file: {html.escape(src.group(1))}</p>'
        else:
            art = (f'<p class="missing">interactive component '
                   f'<code>{html.escape(comp.group(1) if comp else "?")}</code> — not rendered by '
                   f'this preview (press only)</p>')
        out.append(f'<figure id="fig-{fid}"><div class="art">{art}</div>'
                   f'<figcaption><b>Figure {num.get(fid, "?")}.</b> {cap}</figcaption></figure>')
    body = markdown.markdown("\n".join(out), extensions=["extra", "toc"])
    # [@fig:x] -> Figure N (press does this via its own cross-ref pass)
    body = re.sub(r"\[?@fig:([a-z0-9_-]+)\]?",
                  lambda m: f'<a href="#fig-{m.group(1)}">Figure {num.get(m.group(1), "?")}</a>',
                  body)
    return body


CSS = """
:root{--ink:#1a1a1a;--ink2:#4d4d4d;--muted:#8a8983;--rule:#e6e6e6;--accent:#087F83}
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;max-width:54rem;
margin:2rem auto 6rem;padding:0 1.5rem;color:var(--ink);line-height:1.62;font-size:15.5px}
h1{font-size:1.6rem;margin:2.4rem 0 .4rem}h2{font-size:1.25rem;margin:2.6rem 0 .5rem}
h3{font-size:1.02rem;margin:1.9rem 0 .4rem;color:var(--ink2)}
figure{margin:2rem 0;padding:1rem 0;border-top:1px solid var(--rule);
border-bottom:1px solid var(--rule)}
figure .art svg{max-width:100%;height:auto;display:block;margin:0 auto}
figcaption{font-size:.86rem;color:var(--ink2);margin-top:.8rem;line-height:1.5}
a{color:var(--accent)}code{background:#f4f4f4;padding:.1rem .3rem;border-radius:3px;font-size:.88em}
.missing{background:#fff6f6;border-left:3px solid #e34948;padding:.6rem .9rem;color:#8a3a3a;
font-size:.88rem}
.banner{background:#fffbe6;border:1px solid #e8dca0;padding:.7rem 1rem;border-radius:4px;
font-size:.86rem;color:#6b5d20;margin-bottom:2rem}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="manuscript/next-step-prediction.md")
    ap.add_argument("--out", default="/tmp/section_preview.html")
    ap.add_argument("--from-heading", default="", help="render only from this heading onward")
    ap.add_argument("--to-heading", default="", help="...and stop before this one")
    a = ap.parse_args()

    full = open(a.md).read()
    order = collect(full)                      # number figures against the WHOLE document
    text = full
    if a.from_heading:
        text = text[text.index(a.from_heading):]
    if a.to_heading and a.to_heading in text:
        text = text[:text.index(a.to_heading)]
    body = convert(text, os.path.dirname(a.md), order)
    open(a.out, "w").write(
        f"<!DOCTYPE html><meta charset='utf-8'><title>manuscript preview</title>"
        f"<style>{CSS}</style>"
        f"<div class='banner'><b>Local preview — not <code>press build</code>.</b> "
        f"press is not installed here, so interactive components, citations and the project "
        f"theme are absent. Static figures and text are faithful.</div>{body}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
