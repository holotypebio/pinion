// Dense sample of the Pegasus palette's categorical path, for scripts/palette.py's categorical_dense(n): Python can't
// run the palette's sampler (an equal-ΔE OKLab spline with pinned hues), so this writes categorical(seed, N) once
// and Python picks evenly spaced entries from it. Expects the palette repo checked out beside this one (../palette).
// From the repo root:
//
//   ../palette/node_modules/.bin/esbuild scripts/palette_dense.ts --bundle --platform=node --format=esm \
//       | node --input-type=module > scripts/palette_dense.json

import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { categorical } from "../../palette/src/palette";
import { seedPath } from "../../palette/src/seed";

const N = 1024;
const SEED = "../palette/default/palette.config.json";
const git = (cmd: string) => execSync(`git -C ../palette ${cmd}`, { encoding: "utf8" }).trim();

const out = {
    _meta: {
        source: "palette categorical(seedPath, N) fills, in path order (blue -> purple)",
        n: N,
        palette_commit: git("rev-parse HEAD") + (git("status --porcelain") ? " (dirty)" : ""),
        seed_sha256: createHash("sha256").update(readFileSync(SEED)).digest("hex"),
        command: "../palette/node_modules/.bin/esbuild scripts/palette_dense.ts --bundle --platform=node "
            + "--format=esm | node --input-type=module > scripts/palette_dense.json",
    },
    colors: categorical(seedPath, N).map((s) => s.fill),
};
console.log(JSON.stringify(out));
