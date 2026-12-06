#!/usr/bin/env bash
# Train the bounce policies one after another (one training at a time), each with its card published first (rule 1).
#   fr3/scripts/train_fr3_bounce.sh                   450k bounces for the first, 300k for the other two (one night)
# Order: one camera; two cameras; a wilder world started from the first. caffeinate keeps the Mac awake while it runs.
# About 75 bounces a second with 14 workers on this Mac, so 1.05M bounces is about four hours.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
mkdir -p out/fr3/bounce
for spec in "fr3-bounce-1::450000" "fr3-bounce-stereo-1::300000" "fr3-bounce-2:fr3-bounce-1:300000"; do
  id="${spec%%:*}"; rest="${spec#*:}"; init="${rest%%:*}"; STEPS="${rest#*:}"
  if [ -f "fr3/policies/$id/weights.npz" ] && [ "$($PY -c "import json;print(json.load(open('fr3/policies/$id/card.json'))['status'])")" != "training" ]; then
    echo "$id already trained, skipping"; continue
  fi
  [ -f "fr3/policies/$id/card.json" ] || $PY -m fr3.bounce.publish "$id"
  echo "=== $id $(date) ==="
  caffeinate -i $PY -m fr3.bounce.train "$id" --steps "$STEPS" ${init:+--init "$init"} 2>&1 | grep -v -i warning | tee -a "out/fr3/bounce/train-$id.log"
done
echo "=== all done $(date) ==="
