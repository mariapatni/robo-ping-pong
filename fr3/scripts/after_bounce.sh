#!/usr/bin/env bash
# After the bounce chain: test every controller on unseen worlds, film them, build the report.
#   fr3/scripts/after_bounce.sh            waits until the chain's last policy (fr3-bounce-2) has finished training
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
done_training() { [ -f fr3/policies/fr3-bounce-2/card.json ] && $PY -c "import json,sys; sys.exit(json.load(open('fr3/policies/fr3-bounce-2/card.json'))['status'] not in ('trained','retired'))"; }
until done_training; do sleep 30; done
echo "=== evaluate $(date) ==="
caffeinate -i $PY -m fr3.bounce.evaluate --ids planner@fr3-bounce-1 fr3-bounce-1 planner fr3-bounce-stereo-1 fr3-bounce-2 \
  --tries 64 --noise-tries 48 --noises --stereo --wide 2>&1 | grep -v -i warning
echo "=== clips $(date) ==="
caffeinate -i $PY -m fr3.bounce.clips 2>&1 | grep -v -i warning
echo "=== report $(date) ==="
caffeinate -i $PY -m fr3.bounce.report 2>&1 | grep -v -i warning
echo "=== after done $(date) ==="
