# PID tuning the SO-101 servos (arm 2)

Arm 2's servos arrived at the factory gains (P 16, D 32, I 0). At those gains
no joint responds to steps under ~0.5 deg, and the elbow ignores anything
under ~1 deg and settles ~1.2 deg short - exactly the size of correction a
balancing policy makes (0.02-0.1 deg per decision). Arm 1's gains do not
transfer: different gearing, load and friction per joint. Each joint is tuned
on its own, iteratively, then validated as a whole arm.

## What we can set (STS3215, EEPROM, per servo)

| Register | Addr | Range | Effect |
|---|---|---|---|
| P | 21 | 0-254 | push per unit error: speed, and how small an error still moves the joint |
| D | 22 | 0-254 | damping: less overshoot and ringing; too much makes it sluggish/noisy |
| I | 23 | 0-254 | removes steady offset (gravity sag); too much hunts or winds up |
| punch | 24 | 0-1000 | minimum output when moving: breaks static friction for tiny steps |
| CW/CCW dead zone | 26/27 | ticks | already 1 tick (minimum useful) - leave it |

Writes need LOCK (55) = 0, then LOCK = 1. They persist across power cycles.
Originals are in `hw/arm2/calibration_backup.json`; every change is also
logged with its before value so it can be reverted.

## Test conditions (fixed for every measurement)

- Arm 2 (`SO101_ARM=arm2`), from Griffin's home pose (`--start-from` a
  play_ethan try), torque cap 0.8 (what Griffin runs at), acceleration 0.
- Supply logged; a measurement only counts at 12.4-12.7 V.
- One joint changed at a time; the others stay at their current gains.

## The score for one joint (one ~1 min step test)

Steps of 0.25, 0.5, 1, 2, 5 deg out and back, 3 repeats, 0.8 s holds:

- **deadband**: smallest step that reaches 90% in >= 80% of repeats (target <= 0.25 deg)
- **dead time** (to 5%) and **t90** at 1 and 5 deg (target: dead <= 30 ms, t90 <= 80 ms)
- **overshoot** at 5 deg (limit 10%)
- **settled error** mean and spread (target |mean| <= 0.2 deg)
- **hold**: 3 s still at the home pose - encoder std and any limit cycle
  (limit: <= 1 tick std, no oscillation), peak load and temperature

Combined into one cost, lower is better, with hard fails (overshoot > 10%,
limit cycle, load at cap > 0.5 s, temperature > 55 C) scoring infinite.

## The loop, per joint (coordinate descent)

1. **Baseline** at the current gains.
2. **P**: step up 16 -> 24 -> 32 -> 48 -> 64 -> 96. Stop at the first hard
   fail; keep the best cost, backed off ~25% from where ringing or a limit
   cycle began.
3. **D** at that P: 0, 16, 32, 48, 64. Keep the best (usually the smallest
   that keeps overshoot under 5%).
4. **I** at that P, D: 0, 1, 2, 4, 8. Only kept if it cuts the settled error
   without hunting at hold (gravity joints: lift, elbow, wrist flex).
5. **punch**: 16 (now), 32, 64, 100 - only if the 0.25 deg step still fails.
6. **Repeat 2-5** with finer steps around the current best until one full pass
   improves the cost by < 5%, or 3 passes. Each pass is a few minutes.

Order: elbow, lift, wrist flex (gravity-loaded, worst), then pan, wrist roll.

## Validation (after every joint is tuned)

None of these were used to choose the gains:

1. **Other poses**: repeat the step test at two more poses (paddle higher,
   paddle further out). The gravity load changes; deadband and overshoot must
   still pass.
2. **Chirp tracking**: 0.5-5 deg sine, 0.5-5 Hz, all joints one at a time -
   lag and RMS error vs the factory gains.
3. **Griffin's own commands**: replay the recorded command stream from
   `out/hw/play_ethan/20261113_200209/try_06.npz` on the arm (no ball) and
   compare tracking RMS and the fraction of commands that move the joint,
   factory vs tuned. This is the test that matters most.
4. **All joints together**: the same replay with all five moving - no
   coupled ringing.
5. **Endurance**: 60 s hold + 60 s replay; temperature rise and no buzz.
6. **Re-run `hw.actuator_verify`** (steps, chirp, settle, backlash) and save
   the fitted actuator model - the sim's actuator model must be updated to it
   (and Griffin fine-tuned on it), or the policy is trained on a different arm.
7. **End to end**: Griffin balance tries vs the factory-gain session
   (best 11.2 s, tries 4.3/1.1/0.8/0.8/1.9/11.2).

Pass: every joint deadband <= 0.25-0.5 deg at all three poses, overshoot
<= 10%, no limit cycle, replay tracking RMS at least halved vs factory.

## Safety

- Torque cap 0.8 and the load watchdog stay on; the arm folds on any stop.
- A gain that rings or buzzes is reverted immediately, before the next test.
- `--revert` restores every servo's P/D/I/punch from the backup.

## Results so far

| Joint | Gains | Deadband | Dead time 2 deg | t90 5 deg | Settled error |
|---|---|---|---|---|---|
| elbow | P16 D32 I0 (factory) | > 1 deg (fails 2 deg half the time) | 136 ms | 249 ms | ~1.2 deg |
| elbow | P32 D32 I0 | ~1 deg (45%) | 24 ms | 79 ms | ~0.55 deg |

First full run, 2026-11-13 (`out/hw/pid_tune_20261113_204703/`), now written to arm 2's servos.
"Landed" = the share of steps that ended within 1 encoder tick of the target, for steps of
0.25 / 0.5 / 1 / 2 / 5 deg:

| Joint | Tuned gains | Landed (factory) | Landed (tuned) | Worst steady offset |
|---|---|---|---|---|
| wrist flex | P120 D53 I8 | 0 / 12 / 25 / 12 / 25% | **100% at every size** | 0.07 deg (was 0.57) |
| wrist roll | P24 D48 I0 | 14 / 0 / 0 / 0 / 0% | 71 / 88 / 100 / 100 / 88% | 0.14 deg (was 0.28) |
| pan | P16 D32 I0 (factory kept) | 57 / 62 / 100 / 100 / 100% | same | 0.18 deg |
| elbow | P32 D48 I4 | - | 57 / 38 / 0 / 38 / 100% | 0.34 deg |
| lift | P16 D0 I2 | 0 / 38 / 25 / 88 / 100% | 57 / 50 / 25 / 0 / 100% | 0.36 deg |

**These gains are NOT safe: reverted to factory on 2026-11-13.** Wrist flex P120 D53 I8 goes
unstable away from the tuning pose. During a camera calibration it shook at 12 Hz, 36 ticks
(3.2 deg) peak-to-peak, at pose [-1.057, -0.616, 0.671, 1.347, 0.805] (wrist flex bent to 77 deg).
The elbow (8 ticks), wrist roll (9) and lift (6) shook at the same 12 Hz, but only because wrist
flex shook them. Logged by `hw.stag_calibrate --gains` in `out/hw/stag_cal/<run>/joints.npz`.
Any gains must pass the step test at several poses (calibration poses included) before use.

Caveat: the hold check (fail past 4 ticks peak-to-peak) rejected 20 settings on elbow and lift,
and lift's factory gains with them (0.79 deg p-p but only 0.08 deg std: a late jump, not an
oscillation). It is probably too strict, and it stopped the P sweep early on pan, lift and elbow.
Re-tune those three with the hold judged on spread (std), not peak-to-peak.
