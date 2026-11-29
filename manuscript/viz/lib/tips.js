// Pointer tips that run past their plot. Plot draws a tip inside the plot's own SVG, which clips it at the SVG's
// edges, so in a small panel a tip is often cut off. tipsOverflow lets each plot under `el` that has a tip mark
// (el itself, or the plots within it) paint past its edges, and lifts the one under the pointer over its
// neighbours, so its tip is not painted over by the next panel. As card-curve and metrics do for their panels,
// but only from the first time the pointer comes: until then the plot is laid out and painted just as it was
// (an SVG that may overflow rasterizes a little differently, which would change the static figure).

export function tipsOverflow(el) {
    const plots = el.matches?.("svg") ? [el] : [...(el.querySelectorAll?.("svg") ?? [])];
    for (const svg of plots) {
        if (!svg.querySelector('g[aria-label="tip"]')) continue;
        // a tip still showing once the pointer has left: one held by a click or a tap
        const held = () => [...svg.querySelectorAll('g[aria-label="tip"] > *')].some((t) => t.style.visibility !== "hidden");
        svg.addEventListener("pointerenter", () => {
            Object.assign(svg.style, { overflow: "visible", position: "relative", zIndex: "5" });
        });
        svg.addEventListener("pointerleave", () => {
            if (!held()) Object.assign(svg.style, { position: "", zIndex: "" });
        });
    }
    return el;
}
