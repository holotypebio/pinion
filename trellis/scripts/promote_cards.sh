#!/usr/bin/env bash
# Promote the GPU host's report cards into the committed seam (trellis/source-data/cards/<draw>/), by hand — the seam
# has no producing rule, so a laptop build never re-runs the GPU chain. Run from the repo root after syncing
# trellis/data/cards/ (and each run's select.json) back from the GPU host:
#
#   rsync -a HOST:pinion/trellis/data/cards/ trellis/data/cards/
#   rsync -a --include='*/' --include='select.json' --exclude='*' HOST:pinion/trellis/data/weights-best/ \
#       trellis/data/weights-best/
#   bash trellis/scripts/promote_cards.sh
#
# Promotes exactly the sweep's arms (copied by arm id, so stray local cards never reach the seam) and refuses a
# partial sweep: every arm needs a card on each of its `draws`. The chosen step of every best-validation checkpoint
# (every arm's, the scaling bases' included) -> source-data/best-checkpoints.tsv.
set -euo pipefail

python3 - trellis/source-data/sweep.yaml <<'EOF'
import json, math, pathlib, shutil, sys, yaml
sw = yaml.safe_load(open(sys.argv[1]))
data, seam = pathlib.Path("trellis/data"), pathlib.Path("trellis/source-data")
cards = [(d, a["id"]) for a in sw["arms"] for d in a.get("draws") or []]
runs = sorted(a["id"] for a in sw["arms"])
missing = [f"{d}/{r}" for d, r in cards if not (data / "cards" / d / f"{r}.json").exists()]
missing += [f"select {r}" for r in runs if not (data / "weights-best" / r / "select.json").exists()]
if missing:
    sys.exit(f"promote_cards: {len(missing)} missing, e.g. {missing[:5]}")
for d, r in cards:
    (seam / "cards" / d).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data / "cards" / d / f"{r}.json", seam / "cards" / d / f"{r}.json")
print(f"promoted {len(cards)} cards -> trellis/source-data/cards/")
rows = ["run\tstep\tval_nonsyn_ig\tfinal_step\tfinal_val_nonsyn_ig"]
for r in runs:
    s = json.loads((data / "weights-best" / r / "select.json").read_text())
    fin = s["candidates"].get(str(s["final_step"]), math.nan)   # non-finite (a diverged run) is no candidate
    rows.append(f"{s['run']}\t{s['step']}\t{s['test_nonsyn_ig']:.4f}\t{s['final_step']}\t{fin:.4f}")
(seam / "best-checkpoints.tsv").write_text("\n".join(rows) + "\n")
print(f"wrote trellis/source-data/best-checkpoints.tsv ({len(runs)} runs)")
EOF
