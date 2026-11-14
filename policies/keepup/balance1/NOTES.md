---
title: Balance - hold the ball still on the paddle
date: 22 Oct 2026
trained: 10M steps from scratch (queued)
---

A new, simpler task (sim.balance.BalanceEnv): the ball starts resting on the face with a small nudge; every second it stays on scores, more near the centre; it ends when the ball rolls off or falls. Trained from scratch.

## What changed from the previous version
- Not keep-up at all: no bouncing. A stepping stone the user asked for.
- Same arm, printed 150 mm paddle, observation and action as keep-up, and the same wild randomisation as v10 (servo delay and torque, the lift's hesitation, the 30 fps camera), without the string. 30 s tries.
