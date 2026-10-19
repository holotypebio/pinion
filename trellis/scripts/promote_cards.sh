#!/usr/bin/env bash
# Promote the GPU host's report cards into the committed seam (trellis/source-data/cards/<draw>/), by hand —
# the seam has no producing rule, so a laptop build never re-runs the GPU chain. Run from the repo root after
# syncing trellis/data/cards/ back from the GPU host:
#
#   rsync -a HOST:nsp/trellis/data/cards/ trellis/data/cards/
#   rsync -a HOST:nsp/trellis/data/cards-best/ trellis/data/cards-best/    # + weights-best/*/select.json
#   bash trellis/scripts/promote_cards.sh
#
# Refuses to promote a partial sweep: every arm in sweep.yaml must have a card on each of its draws (an arm's
# `draws`, default the sweep's; pilot arms carry none), and every scaling fine-tune a best-validation card on each of
# `scaling.best_draws` (-> source-data/cards-best/<draw>/; the chosen steps -> source-data/best-checkpoints.tsv).
set -euo pipefail

SWEEP=trellis/source-data/sweep.yaml
python3 - "$SWEEP" <<'EOF'
import sys, yaml, pathlib
sw = yaml.safe_load(open(sys.argv[1]))
missing = [f"{d}/{a['id']}" for a in sw["arms"] for d in a.get("draws", sw["draws"])
           if not pathlib.Path(f"trellis/data/cards/{d}/{a['id']}.json").exists()]
sc = sw.get("scaling") or {}
best = [a["id"] for a in sw["arms"] if a["exp"] in ("S", "L") and float(a["lambda"]) == float(sc.get("lambda", -1))]
missing += [f"best {d}/{r}" for r in best for d in sc.get("best_draws", [])
            if not (pathlib.Path(f"trellis/data/cards-best/{d}/{r}.json").exists()
                    and pathlib.Path(f"trellis/data/weights-best/{r}/select.json").exists())]
if missing:
    sys.exit(f"promote_cards: {len(missing)} card(s) missing, e.g. {missing[:5]}")
EOF
for d in $(python3 -c "import yaml; sw = yaml.safe_load(open('$SWEEP'))
print(' '.join(dict.fromkeys(d for a in sw['arms'] for d in a.get('draws', sw['draws']))))"); do
  mkdir -p "trellis/source-data/cards/$d"
  cp trellis/data/cards/"$d"/*.json "trellis/source-data/cards/$d/"
  echo "promoted $(ls trellis/source-data/cards/"$d" | wc -l | tr -d ' ') cards -> trellis/source-data/cards/$d/"
done
for d in $(python3 -c "import yaml; sc = yaml.safe_load(open('$SWEEP')).get('scaling', {})
print(' '.join(sc.get('best_draws', [])))"); do
  mkdir -p "trellis/source-data/cards-best/$d"
  cp trellis/data/cards-best/"$d"/*.json "trellis/source-data/cards-best/$d/"
  n=$(ls trellis/source-data/cards-best/"$d" | wc -l | tr -d ' ')
  echo "promoted $n best-validation cards -> trellis/source-data/cards-best/$d/"
done
if ls trellis/data/weights-best/*/select.json >/dev/null 2>&1; then
  python3 - > trellis/source-data/best-checkpoints.tsv <<'PY'
import glob, json
print("run\tstep\tval_nonsyn_ig\tfinal_step\tfinal_val_nonsyn_ig")
for p in sorted(glob.glob("trellis/data/weights-best/*/select.json")):
    s = json.load(open(p))
    fin = s["candidates"].get(str(s["final_step"]), float("nan"))  # non-finite (a diverged run) is no candidate
    print(f"{s['run']}\t{s['step']}\t{s['test_nonsyn_ig']:.4f}\t{s['final_step']}\t{fin:.4f}")
PY
  n=$(($(wc -l < trellis/source-data/best-checkpoints.tsv) - 1))
  echo "wrote trellis/source-data/best-checkpoints.tsv ($n runs)"
fi
