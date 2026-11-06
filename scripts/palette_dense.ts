// Colors derived from the Pegasus palette's own code, which Python can't run (an OKLab spline with gamut limits):
//   colors              a dense sample of the categorical path, categorical(seed, N), for palette.py's
//                       categorical_dense(n) to pick evenly spaced entries from
//   diverging_blue_red  the palette's blue <-> red diverging ramp, diverging(seed, "A-C"); palette.py /
//                       manuscript/viz/lib/palette.js carry it as DIVERGING_BLUE_RED, and `palette.py check` holds them to
//                       this file
// Expects the palette repo checked out beside this one (../palette).
// From the repo root:
//
//   ../palette/node_modules/.bin/esbuild scripts/palette_dense.ts --bundle --platform=node --format=esm \
//       | node --input-type=module > scripts/palette_dense.json

import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { categorical, diverging } from "../../palette/src/palette";
import { seedPath } from "../../palette/src/seed";

const N = 1024;
const SEED = "../palette/default/palette.config.json";
const git = (cmd: string) => execSync(`git -C ../palette ${cmd}`, { encoding: "utf8" }).trim();

const out = {
    _meta: {
        source: "colors: palette categorical(seedPath, N) fills, in path order (blue -> purple); "
            + "diverging_blue_red: palette diverging(seedPath, 'A-C') fills, low (blue) -> high (red)",
        n: N,
        palette_commit: git("rev-parse HEAD") + (git("status --porcelain") ? " (dirty)" : ""),
        seed_sha256: createHash("sha256").update(readFileSync(SEED)).digest("hex"),
        command: "../palette/node_modules/.bin/esbuild scripts/palette_dense.ts --bundle --platform=node "
            + "--format=esm | node --input-type=module > scripts/palette_dense.json",
    },
    colors: categorical(seedPath, N).map((s) => s.fill),
    diverging_blue_red: diverging(seedPath, "A-C").map((s) => s.fill),
};
console.log(JSON.stringify(out));
