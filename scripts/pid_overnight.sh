#!/bin/bash
# Run hw.pid_overnight until a deadline, restarting it (up to 3 times) if it crashes.
# It resumes from out/hw/pid_overnight/state.json each time. Usage: scripts/pid_overnight.sh [hours]
cd "$(dirname "$0")/.."
HOURS=${1:-8}
UNTIL=$(python3 -c "import time; print(time.time() + $HOURS * 3600)")
# To stop cleanly (finish the tour, fold, torque off; no restart): touch out/hw/pid_overnight/STOP
rm -f out/hw/pid_overnight/STOP
for attempt in 1 2 3 4; do
  [ -e out/hw/pid_overnight/STOP ] && exit 0
  SO101_ARM=arm2 .venv/bin/python -u -m hw.pid_overnight --until "$UNTIL" && exit 0
  [ -e out/hw/pid_overnight/STOP ] && exit 0
  echo "pid_overnight exited with $? (attempt $attempt); restarting in 30 s" >&2
  python3 -c "import time,sys; sys.exit(time.time() > $UNTIL)" || exit 1
  sleep 30
done
