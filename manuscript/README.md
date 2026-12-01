# Pinion — manuscript

`press` (not yet publicly released) renders the Markdown-ish manuscript into a themed, self-contained HTML paper with inline interactive figures, math, and citations.

- Entry: `pinion.md`
- Config: `press.config.yaml` (entry, `bib: pinion.bib`, `theme: holotype`)
- Bibliography: `pinion.bib`
- Theme: press's bundled `holotype` theme (`press/themes/holotype/`): Martina Plantijn text and headings, justified at 19/1.6 in a 660px column; IBM Plex Sans figures, captions and byline; IBM Plex Mono section numbers hanging in the margin, dates and code; a cool near-white page; ink links with the figures' blue underline. The theme carries the licensed Martina Plantijn. The static SVG figures label in embedded Plex Sans, residues in Plex Mono.
- Interactive figure components live in `viz/<component>/`, where press looks by default; the analyses write their render-ready data there

## Install

Install press once, globally. Its repository is private, so this needs the same GitHub access as cloning it:

```sh
npx -y npm@12 install -g --allow-git=root github:holotypebio/press
```

Run the same line again to update to the latest `main`. `npx -y npm@12` runs npm 12 for that command, whatever npm you have; press's README explains why. The Holotype theme, Martina Plantijn included, comes with press.

## Author locally (live preview)

From this directory:

```sh
press preview .
```

Open http://localhost:8000. The page hot-reloads on edits to the Markdown, the `.bib`, the theme, and the live `viz/` components and their data — the fast edit/refresh loop in place of the LaTeX PDF cycle.

## Build a static bundle

```sh
press build .
```

Writes a self-contained bundle to `dist/` (gitignored). Open `dist/index.html` to check it. The bundle freezes each interactive figure, copies static figures, vendors the KaTeX assets, and includes a `.nojekyll` file so GitHub Pages serves it as-is.

> Note: open the built page over **http** (e.g. `python3 -m http.server -d dist 8099`), not by double-clicking the file — browsers block the figures' module imports/fetches over `file://`.

## PDF

For quick PDF, `press pdf` outputs HTML to PDF. Print/PDF can't use the live interactive figures, so press renders each component to a high-DPI static PNG (committed under `figures/`) and uses those for print.

```sh
press figures .  # render each labelled component → figures/<slug>.png (re-run when a component or its data changes)
press pdf .      # build + headless-print → dist/pinion.pdf (US letter, 0.65in margins)
```

`press figures` writes `figures/<slug>.png` (the `#fig:<slug>` label) as each figure's automatic static fallback, and skips any figure with an explicit `static=` override. `figures`/`pdf` use headless Chromium — install it once with `npx playwright install chromium`.

## Link preview

`card:` in the front matter names `figures/card.png`, the image a link to the paper shows when it is posted, and `url:` the page it is posted for. The card is the title beside Figure 9A's preference space, drawn from that figure's data. Redraw it when the title or the data changes (the title's face is licensed, and comes with press's holotype theme):

```sh
../scripts/build_card.py --title-font ../../press/themes/holotype/fonts/licensed/martina-plantijn-regular.woff2
```

## LaTeX

For a journal-grade PDF, `press tex` emits a LaTeX source that `\includegraphics` the same `figures/<slug>.png` images and cites `pinion.bib` through `plos.bst`, so references come out in PLOS style.

```sh
press figures .   # only if components or data changed since the last run
press tex .       # → pinion.tex
pdflatex pinion && bibtex pinion && pdflatex pinion && pdflatex pinion
```

The generated `pinion.tex` is a clean PLOS-style article (authblk author/affiliation block, abstract, sectioned body, math, `\cite`/`\ref`, figures via `\includegraphics`) — the natural source-submission artifact. The pdflatex byproducts (`.aux`, `.bbl`, `.log`, `.out`, `.pdf`) are build artifacts to gitignore. Requires a LaTeX install (`pdflatex`, `bibtex`).

## Deploy to GitHub Pages (future)

The paper is published from a `gh-pages` branch that holds **only the generated site** (force-pushed as a single commit; `main` is never touched).

`publish.sh` does the build + publish in one step:

```sh
./publish.sh
```
