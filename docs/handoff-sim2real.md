# Handoff: real-arm constraints the balance policy must be trained with

You are picking up sim-to-real work on a ball-balancing policy for an SO-101 arm (5 STS3215
servos, paddle on the wrist-roll horn, no gripper). Repos (siblings):
`~/Documents/GitHub/robo-ping-pong` (ours: hardware, calibration, vision) and
`~/Documents/GitHub/robo-ping-pong-ethan` (Ethan's: sim, training, agents).

**Goal:** fine-tune or retrain Ethan's `griffin` policy (an RG-LRU recurrent block plus banded
attention, ~14k weights, PPO; `src/robo_ping_pong/agents/griffin_ppo.py`) in a sim that matches
the measured arm below. As trained, it holds the ball 0.8–11 s on the real arm, while in sim it
holds indefinitely.

## How it runs on the real arm now
- `hw/play_ethan.py` (ours) runs his `AgentController` on a MuJoCo mirror of the real arm, with
  our tagged paddle swapped in (`hw/ethan_bridge.py`). Use arm 2: `SO101_ARM=arm2`, port
  `/dev/cu.usbmodem5A7A0567111`.
- **Loop rates:**
  - Decisions at 50 Hz (20 ms). Servo targets written at 250 Hz (4 ms, measured 249.9/s, 0 late).
  - Actions are smoothed 0.8/0.2. Targets are limited to 4 rad/s and 50 rad/s².
  - Encoders are read once per decision (~0.8 ms for a sync read of all 5).
- **Ball:** ELP global-shutter camera at 80 fps, ~1.5 ms per frame to detect. Orange ball, white
  paddle carrying an STag marker; the arm is also orange. The newest frame is 0–12.5 ms old at
  each decision, plus capture/USB latency (not yet measured). Velocity is differenced between
  frames.
- **Calibration** (camera pose, joint offsets, gravity sag, paddle mount):
  `out/hw/stag_cal/20261113_194441/results.json`. It is not in git.

## Measured constraints the sim lacks (in priority order)
1. **Encoder and command quantisation: 4096 ticks/rev = 0.088° per tick**, on every joint.
   - Targets are rounded to whole ticks.
   - Joint velocity differenced over 20 ms is quantised to about 4.4°/s.
   - The sim is fully continuous.
2. **Dead zone and stiffness.** Sim servo: kp 998 N·m/rad with a 2.94 N·m limit, so full torque at
   0.17° of error.
   - **Real, at factory gains (P16 D32 I0):** no joint completes steps under ~0.5°. The elbow
     ignores steps of 1° and under.
   - Griffin's corrections are 0.02–0.1° per decision (0.2–1.1 ticks), so most are rounded away
     or fall in the dead zone.
   - Encoders on lift and elbow were unchanged in 90–100% of decisions during real tries.
3. **Per-joint delay and speed (arm 2, factory gains, fitted from step tests):**

   | Joint | Delay | Time constant | Max speed | Steady offset |
   |---|---|---|---|---|
   | pan | 20 ms | 75 ms | 1.31 rad/s | 0.0° |
   | lift | 20 ms | 75 ms | 1.31 rad/s | +0.3° |
   | elbow | 120 ms | 150 ms | 0.63 rad/s | +1.0° |
   | wrist flex | 70 ms | 150 ms | 0.38 rad/s | +0.3° |
   | wrist roll | 90 ms | 100 ms | 0.49 rad/s | 0.0° |

   The sim predicts 12–50 ms responses with no dead zone. Its RMS error against the real arm is
   2–5× the fitted model's.
   - Source: `out/hw/actuator_verify_20261113_201729/` (report.txt, fit.json, raw.npz).
   - Tool: `hw/actuator_verify.py` (`--amps-deg`, `--start-from`).
4. **Gravity sag.** In sim, his controller adds a gravity feedforward,
   `ctrl = qcommand + (kv*qvel + qfrc_bias)/kp` (`control.py:162`), using the sim kp.
   - On the real arm we send `qcommand` only, so gravity joints settle short (elbow ~1°).
   - Our calibration's sag model compensates partly.
   - The sim should model a P-only servo with a steady offset, or the feedforward should match
     the real servo.
5. **Gains are changing.**
   - The elbow is now P32 (about 4× faster: 23 ms delay, 5° step in 79 ms, offset ~0.55°). Even
     so, 0.25–0.5° steps land within a tick only about half the time.
   - Per-joint P/D/I/punch tuning is running: `hw/pid_tune.py`, process in `docs/pid-tuning.md`,
     results in `out/hw/pid_tune_*/best.json`.
   - **Re-run `hw/actuator_verify` after tuning** and fit the sim to those numbers, not to the
     factory ones above.
   - Punch (minimum output) of 64–100 lands even 0.25° steps but overshoots 1–9 ticks, a
     candidate trade-off.
6. **Unit-to-unit spread.**
   - Arm 1 and arm 2 differ: gearing, EEPROM limits, and arm 1 is at P32 on all joints.
   - Randomise each joint's delay, dead zone, speed and offset over the spread of repeated tests,
     not one value.
7. **Paddle and ball.**
   - Our bare-PLA paddle's restitution is ~0.60, against his training's 0.75–0.85. Matters for
     bouncing, less for holding.
   - The real failure mode is the ball rolling off toward or away from the arm. That's the tilt
     driven by lift and elbow, the two weakest joints.

## What done looks like
- A sim actuator model with tick rounding, quantised velocity, a dead zone, and per-joint delay,
  time constant, speed and offset, randomised over the measured spread.
- Replaying recorded real commands through the sim reproduces the real joint traces. The
  "fitted model" column in `actuator_verify`'s report is the bar to match.
- Griffin fine-tuned in that sim, then real tries on arm 2 longer than the 11.2 s best. Recorded
  tries are in `out/hw/play_ethan/20261113_200209/try_NN.npz` (`rec` and `raw` arrays: joints,
  commands, face pose, ball, frame age).

## Working rules
- The user handles the arm during tests: say before any motion.
- Torque cap 0.8 while playing. The arm folds on stop.
- One process on the servo bus at a time. Check `tmux ls` (session `so101`) first.
- The lab dashboard is at localhost:8801. Report long jobs through `lab.live.Live`.
- Nothing from today is committed: offer to commit.
