---
title: Balance, with the ball knocked about
date: 22 Oct 2026
trained: 10M steps from scratch (training)
---

balance1's task with much harsher perturbation (sim.balance.BalanceHardEnv), so the policy learns to win the ball back rather than only hold it still.

## What changed from the previous version
- Sideways kicks to the ball ~1 per second at ~12 cm/s one-sigma (balance1: 0.3 per second at 5 cm/s).
- Starts up to 4 cm off the centre and rolling at ~6 cm/s (balance1: 2 cm, 3 cm/s).
- Otherwise the same: wild randomisation (servo delay and torque, the lift's hesitation, 30 fps camera), the printed 150 mm paddle, 30 s tries, from scratch.
