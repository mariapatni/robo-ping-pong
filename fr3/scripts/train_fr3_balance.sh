#!/bin/sh
# Train the FR3 balance policies one after another: one beat each, the same practice time.
cd "$(dirname "$0")/../.." || exit 1
for ms in "$@"; do
  .venv/bin/python -m fr3.balance.publish "$ms" || continue
  .venv/bin/python -m fr3.balance.train "fr3-balance-${ms}ms" --hours 40 > "out/fr3/balance/train-${ms}ms.log" 2>&1
  echo "fr3-balance-${ms}ms ended with $?" >> out/fr3/balance/chain.log
done
echo "chain done" >> out/fr3/balance/chain.log
