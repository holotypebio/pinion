// Row-group steps for a component's `opts.panels` (cf. zoetrope's report-card): a comma sequence of steps, each a
// "+"-joined set of group names, or "all", e.g. "metrics,metrics+dfe,all". Case-insensitive. Unknown names and
// groups the data lacks are dropped, then empty steps; with nothing left (or no spec) there is one step of every
// group. The number of steps is the component's stepCount (Reveal fragments in zoetrope), and setStep(i) shows step i.
//
// `groups` lists the groups this dataset has, in the component's fixed order. Returns
//   { steps: [[group, ...], ...]   each step's groups, in that order
//     union: [group, ...]          the groups any step shows: the ones to lay out
//     full: boolean }              every step shows every group (the default figure, keeping its panel letters)
export function parsePanelSteps(spec, groups) {
    let steps = String(spec ?? "all").split(",").map((step) => {
        const names = step.split("+").map((s) => s.trim().toLowerCase()).filter(Boolean);
        const pick = new Set(names.includes("all") ? groups : names);
        return groups.filter((g) => pick.has(g));
    }).filter((s) => s.length);
    if (!steps.length) steps = [groups.slice()];
    return {
        steps,
        union: groups.filter((g) => steps.some((s) => s.includes(g))),
        full: steps.every((s) => s.length === groups.length),
    };
}
