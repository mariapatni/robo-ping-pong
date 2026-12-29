#!/bin/sh
# Train the Balance 3 policies (measured arm, racket turned as mounted) one after another, only on the charger.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p out/fr3/balance
for ms in "$@"; do
  until pmset -g batt | grep -q "AC Power"; do sleep 20; done
  [ -f "fr3/policies/fr3-balance3-${ms}ms/card.json" ] || .venv/bin/python -m fr3.balance.publish "$ms" --three || continue
  caffeinate -ims .venv/bin/python -m fr3.balance.train "fr3-balance3-${ms}ms" --hours 60 > "out/fr3/balance/train3-${ms}ms.log" 2>&1
  echo "fr3-balance3-${ms}ms ended with $?" >> out/fr3/balance/chain3.log
done
echo "chain3 done" >> out/fr3/balance/chain3.log
