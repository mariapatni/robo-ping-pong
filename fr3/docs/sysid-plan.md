# Teaching the sim how our FR3 really moves (system identification)

Draft 2026-12-03, before any of it has run. Goal: the sim should predict, for any move we
send, what the real arm does: where it ends up, how late, and how hard each joint works.

## What we can measure (checked on the arm, 2026-12-03)

| Signal | Rate | Status |
|---|---|---|
| Joint angles, commanded and measured | 8 ms (1 ms possible) | good: sim matches within 0.6 mm at two poses |
| Joint speed | 8 ms | good |
| "Torque" / "current" / "driver torque" | 8 ms | live, identical, **unknown units** (about -0.2 on joint 2 at full reach, where the sim expects ~38 N m). Needs a per-joint scale |
| Hand position (the box's own maths) | on request | good |
| ServoJ timing stamps | 2 ms | read 0 on this firmware |
| Robot clock (`timestamp_us`) | 2 ms | counts, 2 ms apart |
| Joint temperature | | reads 0: not available |

There is no force sensor. Everything about mass comes from the "torque" signal, so **its
per-joint scale is the first thing to pin down** (step E).

## What we can tune in the sim, most useful first

```
 what we send ──> [ delay ] ──> [ servo: stiffness, damping ] ──> [ motor: rotor inertia, friction ] ──> [ links: mass, centre of mass, inertia ] ──> what it does
                     80 ms          how it tracks a target             what it costs to turn                  how heavy, where the weight sits
```

1. **Delay**, per joint (about 80 ms measured). Matters most for a policy.
2. **Servo response**: how fast and how smoothly each joint follows a target (sim:
   `SERVO_HZ`, `SERVO_ZETA`). Also matters a lot for a policy, because we send positions.
3. **Friction**, per joint: a constant part (sticking) and a part that grows with speed.
4. **Rotor inertia** (the motor's own spin, multiplied by the gear): often bigger than the link's
   own inertia on geared arms. Our sim currently has "perfect motors" (`fr3-perfect-motors`).
5. **Link masses and centres of mass**: what gravity pulls on. Only certain combinations can
   be identified from joint data; we fit those, and keep the manual's values for the rest.
6. **Link inertias**: how hard it is to swing each part. Needs fast, varied moves.
7. **Torque-signal scale**, per joint: turns the box's numbers into N m.
8. **Limits**: the real top acceleration per joint (not published).
9. Later, needs a camera: **joint springiness** (gear flex: the hand sags a little more when
   reaching out than the joint angles say) and **table wobble** under fast moves.

## How we visit the workspace

Every move is planned and checked in the sim first, like today's: no contact with the arm or
the table, at least 10 deg from singular points (joint 5 = 0, joint 3 = 0, wrist over the
base axis), inside the soft limits, the hand at least 10 cm above the table, and inside a fence
you draw (away from the window). Every script checks first and moves only with
`--go --confirm "at the e-stop"`.

| Step | What the arm does | Learns | Time |
|---|---|---|---|
| **A. Still poses** | 40-60 poses chosen by the computer to be as different as possible for gravity (joints 2, 3, 4 matter; joint 1 does not). Hold each 3 s, arrive once from above and once from below | link masses and centres of mass (with step E), kinematics over the whole workspace | 30 min |
| **B. Slow sweeps** | one joint at a time, ±20 deg at constant speeds 2, 5, 10, 20 deg/s, both ways | friction per joint | 20 min |
| **C. Steps and wiggles** | 2 deg steps and slow-to-fast wiggles (0.2-5 Hz) per joint | delay and servo response per joint | 20 min |
| **D. Smooth fast mixes** | sim-planned smooth paths moving several joints at once, speed raised in stages (20, 40, 60 deg/s) | rotor and link inertias | 15 min |
| **E. Known weight** | repeat 10 poses of A with a weighed mass on the flange (a dive weight or the racket holder) | the torque signal's scale in N m | 10 min |

Steps B-D move faster than anything so far. Fast moves were **not** part of today's tip test:
the table needs its weights on first.

## How we know it worked

- Fit on 80 % of the data, test on the 20 % the fit never saw, plus one fresh path.
- Pass marks, measured on that held-out data:
  - joint angle error under 0.5 deg while moving;
  - delay within 10 ms;
  - torque predicted within 15 % of the joint's range.
- Every number goes to `fr3/results/sim/`, with a chart on the dashboard. Changing
  `fr3/sim/spec.py` affects every FR3 policy, so it is staged and agreed before it lands.

## Order

C first: it is cheap and matters most to policies. Then A and E, then B, then D last, once
the table weights are on.

## Done so far

- **Step C, 2026-12-03** (real arm, bare flange, halfway pose, all six joints): every joint is
  a 36 ms pure delay then a 47 ms first-order lag, no overshoot. Error on the held-out wiggle
  0.02-0.09 deg, against 0.43-0.52 deg for the sim's current 8 ms / 20 Hz guess. Passes both
  marks. Conclusion `fr3-servo-measured`; script `fr3/sysid/analyse_servo.py`.
- **Sim changed, 2026-12-03**: `LATENCY` 0.008 -> 0.0155 and a new `SERVO_TAU` 0.045 (the
  bench backend's filter), fitted by replaying the recording through the sim
  (`fr3/sysid/replay.py`). Replay error 0.02-0.10 deg on every joint. Not yet carried into the
  balance env, whose delay ranges are drawn per try and belong to its policies.
