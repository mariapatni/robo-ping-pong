# Noise for sim-to-real: what others model, what we measured, what Bounce 5 trains with

Written 2026-12-09 for Bounce 5. The numbers in "measured" are from today's runs on the real rig.

## What the projects nearest ours do

| | What they model besides "lag" and "position noise" | How big | Ramp |
|---|---|---|---|
| Google DeepMind, human-level table tennis (2024) | Latency per channel as Gaussians from real measurements: ball seen 40 ms (variance 8.2), arm seen 29-33 ms, arm acts 56-84 ms. Paddle and table damping and friction randomised. The robot reset between balls ("crucial" for zero-shot transfer). Starting balls taken from recorded real ones, with small perturbations. 8 frames of history. | Centred on measurements | None stated |
| i-Sim2Real, table tennis (2022) | Same latency model. Without simulated latency "sim-to-real transfer completely failed". Ball position noise every step, uniform, 2 x the ball's diameter. 8 frames of history. | Noise bigger than the real error, on purpose | None stated |
| OpenAI, Rubik's cube hand (2019), "ADR" | Size, friction, masses, actuator gains, delays, camera, all randomised. | Each range starts at a single point and widens on its own | **Automatic**: a range widens only once the policy does well at its edge |
| Peng et al., dynamics randomisation (2018) | Masses, friction, damping, *action delay*, *observation noise* | Wide, hand-set | None |
| JuggleRL, quadrotor juggling (2025) | Ball start position and *restitution* randomised. Ball and vehicle dynamics calibrated first. 462 hits in a row on the real thing. | Around calibrated values | None stated |

What they agree on:
- **Measure first, then randomise around the measurement.** Every working system measured its latencies, and the noise sits around those numbers.
- **Latency matters most.** It was the one ingredient whose absence broke transfer outright.
- **Keep the policy's memory short.** About 0.15 s of history.
- **Start from what really happens.** Initial states come from the real distribution.

None of them states a "k standard deviations" rule. The practice is:
- cover the measured spread, plus a margin;
- deliberately over-cover the cheap noises (i-Sim2Real's position noise is far bigger than its real error);
- for what is unmeasured, use a wide range and check performance at its extremes.

## Our rule

1. **Every number comes from a measurement where one exists.** The training range is the measured middle, plus or minus about 2-3 of the measured spreads, and never narrower than the measured spread itself.
2. **Unmeasured numbers** (restitution, the rubber's bumps) get a wide uniform range, and the checks include a world pinned at its edge.
3. **Ramp: a ladder of worlds, each earned (ADR-like).** Training moves to the next world when the network does at least as well there as the planner alone, and after at least 12% of training in the current one. Each world also has a latest start, so a stuck run still sees every world. Checks always play all three worlds, and the kept network is the best mean across them. Bounce 3 lost because it was picked on the hardest world alone.
4. **Sim and arm obey the same limits.** The joint box, speed and acceleration caps and tracking guard are now the same in the sim (`World.room_deg`) and the runner (`deploy.room_deg`, `deploy.track_deg`).

## Measured today, and what the sim draws

| Quantity | Measured 2026-12-09 | Sim (Bounce 5's worlds) |
|---|---|---|
| Picture taken to its stamp | 2 ms (`fr3.cams.delay`, arm rocking a tag) | in the arrival time |
| Stamp to Python | 21 ms median; 5% over 40 ms, 1% over 120 ms (roll-off recording, 34k frames) | 20-30 ms, plus 4% of frames late by another 40-130 ms |
| Camera A vs B | 0.6 ms apart | camera clocks off by up to 4 ms in R5-HARD |
| Frames a second | 80 when idle; 55-60 while training runs | 55-90 |
| Arm: target to motion | delay **45 ms** plus a **50 ms** lag, every joint alike, rms 0.5 deg over a 12 s rally replayed without a ball (`fr3.bounce.replay`) | delay 45-75 ms, lag 30-55 ms |
| Arm tracking (target minus measured) | up to 19.4 deg on joint 4 during that rally | the runner's guard raised to 25 deg for Bounce 5 (sim worst 16 deg) |
| Joint box at the balance home | every edge driven on the arm without a ball (`fr3.bounce.roomcheck`); joint 2 folds back only 22 deg (the collision sim's links touch past 25) | the same box, in the sim |
| Paddle off level, mount off the model | unmeasured at the balance home; the balancer was trained to bear 1.5 deg | R5-OFF: 1.5 and 1.0 deg; TILTED: 2.5 and 2.0 deg |
| Restitution, rubber bumps | unmeasured | 0.78-0.90 (R5-HARD: 0.72-0.92); bump 0.3-1.2 deg |
| Sideways shove at a bounce | unmeasured (models a mishit, seam, uneven rubber) | R5-OFF: 0.05 m/s; R5-HARD: 0.10 m/s, one sigma |
| Tracking gaps and wrong blobs | 1-3% missed | R5-HARD: gaps 0.2/s per camera, 0.05/s both, 1% wrong blobs |

## Sideways recovery

The planner already meets the ball where it will land, up to REACH from home, and leans the paddle to send the ball back toward the middle. The network sets "pull to middle" (kappa) and the extra lean.

What was missing was **practice at it**. The ball only left the line by chance. Now:
- every bounce in R5-OFF and R5-HARD gets a random sideways shove;
- the ball starts up to 5 cm out.

So the policy is rewarded for chasing a ball that has drifted and bringing it back.

## When we trust it

| Stage | Passes when | If not |
|---|---|---|
| Sim, per world | Mean hits at least the planner's alone, in each of the three worlds (48 unseen tries) | Deploy the planner alone, or the parent |
| Sim, tonight's gate | 15 hits or more in most tries of R5 (measured rig) | Not deployed |
| Real, shadow | Sees and follows the ball and decides, arm still. Picture age under 60 ms, no late ticks. | Fix the rig first |
| Real, live | The runner's guards: box, speed, tracking, lost ball. The first runs are judged by hits in a row. | Back to the last version that kept the ball |

## Sources

- [Achieving Human Level Competitive Robot Table Tennis](https://arxiv.org/abs/2408.03906) (D'Ambrosio et al., 2024), Table X latencies, Table XI randomisation
- [i-Sim2Real](https://arxiv.org/abs/2207.06572) (Abeyruwan et al., 2022), Section 5: latency, observation noise
- [Solving Rubik's Cube with a Robot Hand](https://arxiv.org/abs/1910.07113) (OpenAI, 2019): automatic domain randomisation
- [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537) (Peng et al., 2018)
- [JuggleRL](https://arxiv.org/abs/2509.24892) (2025): restitution randomised, 462 hits in a row
