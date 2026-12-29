#!/bin/sh
# Train the Balance 2 policies (hollow ball, slow arm) one after another, only while the Mac is on the charger.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p out/fr3/balance
for ms in "$@"; do
  until pmset -g batt | grep -q "AC Power"; do sleep 20; done
  [ -f "fr3/policies/fr3-balance2-${ms}ms/card.json" ] || .venv/bin/python -m fr3.balance.publish "$ms" --two || continue
  caffeinate -ims .venv/bin/python -m fr3.balance.train "fr3-balance2-${ms}ms" --hours 60 > "out/fr3/balance/train2-${ms}ms.log" 2>&1
  echo "fr3-balance2-${ms}ms ended with $?" >> out/fr3/balance/chain2.log
done
echo "chain2 done" >> out/fr3/balance/chain2.log
