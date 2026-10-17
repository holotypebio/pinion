#!/usr/bin/env bash
# Promote the GPU host's report cards into the committed seam (trellis/source-data/cards/<draw>/), by hand —
# the seam has no producing rule, so a laptop build never re-runs the GPU chain. Run from the repo root after
# syncing trellis/data/cards/ back from the GPU host:
#
#   rsync -a conatus:nsp-trellis/trellis/data/cards/ trellis/data/cards/
#   bash trellis/scripts/promote_cards.sh
#
# Refuses to promote a partial sweep: every arm in sweep.yaml must have a card on every draw.
set -euo pipefail

SWEEP=trellis/source-data/sweep.yaml
python3 - "$SWEEP" <<'EOF'
import sys, yaml, pathlib
sw = yaml.safe_load(open(sys.argv[1]))
missing = [f"{d}/{a['id']}" for d in sw["draws"] for a in sw["arms"]
           if not pathlib.Path(f"trellis/data/cards/{d}/{a['id']}.json").exists()]
if missing:
    sys.exit(f"promote_cards: {len(missing)} card(s) missing, e.g. {missing[:5]}")
EOF
for d in $(python3 -c "import yaml; print(' '.join(yaml.safe_load(open('$SWEEP'))['draws']))"); do
  mkdir -p "trellis/source-data/cards/$d"
  cp trellis/data/cards/"$d"/*.json "trellis/source-data/cards/$d/"
  echo "promoted $(ls trellis/source-data/cards/"$d" | wc -l | tr -d ' ') cards -> trellis/source-data/cards/$d/"
done
