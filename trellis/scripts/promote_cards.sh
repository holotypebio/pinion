#!/usr/bin/env bash
# Promote the GPU host's report cards into the committed seam (trellis/source-data/cards/<draw>/ and
# cards-best/<draw>/), by hand — the seam has no producing rule, so a laptop build never re-runs the GPU chain. Run
# from the repo root after syncing trellis/data/cards/ back from the GPU host:
#
#   rsync -a HOST:nsp/trellis/data/cards/ trellis/data/cards/
#   rsync -a HOST:nsp/trellis/data/cards-best/ trellis/data/cards-best/    # + weights-best/*/select.json
#   bash trellis/scripts/promote_cards.sh
#
# Promotes exactly the sweep's arms (copied by arm id, so stray local cards never reach the seam) and refuses a
# partial sweep: every arm needs a card on each of its draws (an arm's `draws`, default the sweep's; scaling arms
# carry none), and every scaling fine-tune a best-validation card on each of `scaling.best_draws`. The chosen steps of
# every best-validation checkpoint (the fine-tunes and the bases they start from) -> source-data/best-checkpoints.tsv.
set -euo pipefail

python3 - trellis/source-data/sweep.yaml <<'EOF'
import json, math, pathlib, shutil, sys, yaml
sw = yaml.safe_load(open(sys.argv[1]))
sc = sw.get("scaling") or {}
data, seam = pathlib.Path("trellis/data"), pathlib.Path("trellis/source-data")
cards = [(d, a["id"]) for a in sw["arms"] for d in a.get("draws", sw["draws"])]
ft = [a["id"] for a in sw["arms"] if a["exp"] == "L" and float(a["lambda"]) == float(sc.get("lambda", -1))]
best_cards = [(d, r) for r in ft for d in sc.get("best_draws", [])]
best_runs = sorted(set(ft) | {a["init"] for a in sw["arms"] if a.get("init_select") == "best"})
missing = [f"{d}/{r}" for d, r in cards if not (data / "cards" / d / f"{r}.json").exists()]
missing += [f"best {d}/{r}" for d, r in best_cards if not (data / "cards-best" / d / f"{r}.json").exists()]
missing += [f"select {r}" for r in best_runs if not (data / "weights-best" / r / "select.json").exists()]
if missing:
    sys.exit(f"promote_cards: {len(missing)} card(s) missing, e.g. {missing[:5]}")
for sub, pairs in (("cards", cards), ("cards-best", best_cards)):
    for d, r in pairs:
        (seam / sub / d).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data / sub / d / f"{r}.json", seam / sub / d / f"{r}.json")
    print(f"promoted {len(pairs)} cards -> trellis/source-data/{sub}/")
rows = ["run\tstep\tval_nonsyn_ig\tfinal_step\tfinal_val_nonsyn_ig"]
for r in best_runs:
    s = json.loads((data / "weights-best" / r / "select.json").read_text())
    fin = s["candidates"].get(str(s["final_step"]), math.nan)   # non-finite (a diverged run) is no candidate
    rows.append(f"{s['run']}\t{s['step']}\t{s['test_nonsyn_ig']:.4f}\t{s['final_step']}\t{fin:.4f}")
(seam / "best-checkpoints.tsv").write_text("\n".join(rows) + "\n")
print(f"wrote trellis/source-data/best-checkpoints.tsv ({len(best_runs)} runs)")
EOF
