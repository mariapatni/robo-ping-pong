---
title: Balance on the string, contact only, smooth
date: 22 Oct 2026
trained: 10M steps from scratch (training)
---

Holding the ball still on the face, scored so that hopping it does not pay (sim.balance.BalanceStringEnv).

## What changed from the previous version
- balance1 and balance2 were wrong and are abandoned: their reward counted any moment the ball was over the blade, touching or not, and they learned to bat it up in jerky hops. Run in sim, balance1's best lasted 1.3 s; on the real arm 0.3-0.5 s, the wrist driven 35 deg in half a second. Its evaluation's 231 s was not reproducible (likely a state the end-of-try test missed).
- Reward only while the ball touches the face (bottom within 5 mm). A hop over 3 cm or a tilt past 30 deg ends the try.
- Penalties on jerky commands and fast joints 10x keep-up's.
- The ball is on its string, as on the rig: each try starts just after the paddle lifted it 2-6 cm off its hang point (up to 10 cm away sideways), string slack; if the paddle drops away the string catches it.
- Same wild randomisation (servo delay and torque, the lift's hesitation, 30 fps camera), printed 150 mm paddle, 30 s tries.
