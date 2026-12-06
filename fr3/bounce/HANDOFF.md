# Ball bouncing on the FR3: hand-off (2026-12-06)

For the next agent picking up the bounce policy. Read `fr3/RULES.md` first (binding: cards, results log, debug
recorder, shadow mode before the arm moves). Everything below is **sim** unless it says real.

## What works today

- **`fr3-bounce-stereo-1`** (status `trained`, sim only): the two-camera bouncer. From rest it centres the ball, tosses,
  pumps the height and rallies at ~16 cm. 64 unseen 30 s sim tries: 40.4 hits, 67% never drop; in 2-minute tries median
  86 s, 15/32 lasted the full 2 min (it re-centres and re-tosses by itself when it loses the ball).
- One camera: no trained policy beats the hand-written planner (5.7 hits); `fr3-bounce-1/2` learned to dribble and
  `fr3-bounce-3` (cost fixed) does 4.0. All three are `retired`. Results: `fr3-bounce-dribble`, `fr3-bounce-one-camera`.
- Morning report (videos, cost, architecture): https://claude.ai/artifact/KFjYUPjHprA3eto9m6wCQP

## How the controller is built (fr3/bounce/core.py: frozen per policy as fr3/policies/<id>/deploy.py)

```
camera frames (u, v, radius px)  ->  Estimator (EKF: ball p, v; bounce model; landing prediction + spread)
                                        |  (one EKF, every camera's frames fused in time order, each with its own pinhole)
joint readings every 10 ms  ------->  Bouncer phases: SETTLE -> CENTER (PID lean) -> LAUNCH (toss) -> RALLY
                                        |  network asked ONCE PER BOUNCE: 27 inputs -> 5 corrections
                                        v  (aim height, pull to middle, lean x/y, push scale)
                                     Reference (paddle path laid out delay ahead, lag lead) -> IK -> 6 joint targets
```

Bouncer API (what a real runner must call):
- `bot = mod.Bouncer(geo, cams, brain)`: `geo` = `fr3.bounce.sim.geometry()` (bounce home, racket -90 deg);
  `cams` = list of `core.Camera(f, cx, cy, R_cam_in_base, p_cam_in_base)` (undistorted pinholes), index 0 = Camera A.
- every camera frame: `bot.frame(t_exposure, cam_index, (u_undist, v_undist, radius_px) or None)`
- every 10 ms: `q_target = bot.tick(t, q_measured)`; then `if bot.wants_decision: bot.decide(brain(bot.obs(t)))`
- `bot.log`: one dict per hit (predicted landing, paddle command, then what was seen).

Bounce home: **[0, -140, -80, 40, 90, 90] deg** (not balance home: that caps the push at 0.73 m/s). Result `fr3-bounce-home`.

## Run it in sim

```bash
# watch it on the dashboard (localhost:8800 -> Live -> Sim -> "Bounce (sim, on loop)"); picks fr3-bounce-stereo-1 first
.venv/bin/python -m fr3.bounce.loop                       # run in tmux (window so101:bounceloop)

# one recorded sim try with the debug recorder (frames, ticks, hits, decisions + truth) and its report
.venv/bin/python -m fr3.bounce.debuglog --sim fr3-bounce-stereo-1 --seed 3000000

# evaluate on unseen worlds (one flaw at a time, two cameras, a wilder world) -> out/fr3/bounce/eval.json
.venv/bin/python -m fr3.bounce.evaluate --ids fr3-bounce-stereo-1 planner --tries 64 --noises --stereo --wide

# film a try (safe drawing: plain shapes, no room; for anything shared)
.venv/bin/python -m fr3.bounce.film --id fr3-bounce-stereo-1 --stereo --out out/fr3/bounce/clips/x.mp4

# in Python
from fr3.bounce.evaluate import brain_for; from fr3.bounce.sim import Sim, World
brain, Bouncer = brain_for("fr3-bounce-stereo-1")
s = Sim(World(stereo=True), bouncer=Bouncer).reset(seed=1)
while s.run_until_decision(): s.bot.decide(brain(s.bot.obs(s.t)))
```

Train (one at a time, card first: rule 1): `fr3/scripts/train_fr3_bounce.sh` / `python -m fr3.bounce.train <id>`; the
cost is in `fr3/bounce/env.py` (docstring). Tests: `fr3/tests/test_fr3_bounce.py`, `test_fr3_flight.py`.

## What is NOT done before it can run on the real arm (in this order)

1. **Camera B's real pose.** The sim puts Camera B at a made-up spot (`fr3/bounce/sim.py: camera_b`, 90 deg round the
   paddle from A). Calibrate Camera B (fr3/cams/calibrate.py; it reads Camera A's id today) and preferably both cameras
   together (frames where both see tags 8/9). Then put the real B pose in the sim (`calibration_camera`/`camera_b`) and
   re-evaluate `fr3-bounce-stereo-1`; retrain if it drops (the placement changes which direction depth is weak in).
2. **Real runner with shadow mode** (RULES: "Every policy ships with its debugger"; none exists for bounce yet). Model it
   on `fr3/balance/real.py`. Perception: `fr3/cams/flight.py` (`FlightTracker` with `NetFinder`, the trained ball
   network, 93%/91% found held-out, 0 false balls, ~2.4 ms; colour finder as fallback). Note `FlightTracker` has its own
   `core.Estimator`; for the policy, feed undistorted pixel + radius into `Bouncer.frame()` instead (one filter).
   Recorder: `fr3/bounce/debuglog.Recorder(...).attach(bot)` works unchanged on the real arm. Shadow first.
3. **Limiter:** the streamer allows 20 deg/s; bouncing needs up to 180 deg/s and ~4000 deg/s2 (open: `fr3-bounce-limiter`,
   the user's decision). Move to the bounce home slowly and look first (model says it is clear).
4. **Measure the bounce** (restitution, open `fr3-bounce`; sim guesses 0.78-0.90) and the arm's smoothing at speed: bumpy
   rubber (2-3 deg) or 80-100 ms smoothing break the stereo policy in sim (`fr3-bounce-flaws`).
5. **Camera settings:** exposure can only be set while the camera is idle (`fr3/cams/uvcctl.swift`); auto exposes ~10 ms
   (3 cm smear at 3 m/s). A fixed ~3.75 ms at full gain and 200 fps is the recommendation (`fr3-camera-exposure`). The
   ball network was trained on auto-exposure frames: record a short session at the new setting before relying on it.

## Hardware state (real, 2026-12-06 ~12:30)

- Camera A: Anker hub on the Mac's first port, id `0x21000032e45234`. Camera B: Anker 568 USB4 dock on the second port,
  **needs the USB4 cable** (charge/USB-2 cables give 480 Mb/s or nothing). Over USB4: B does 1280x720 at 80/120/200 fps
  and 1920x1080 at 120. Ids follow the USB position; the dashboard names them by port (`fr3/dash/hardware.py assign`)
  and passes ids to the stream (`--uid`). Live -> Real shows A and B side by side.
- **Open:** inside the two-camera stream (both asked for 80 fps) Camera B delivered ~120 fps after a 120 fps test,
  even after reopening it at 30 then 80 on its own (which gave 80). Check before relying on equal settings; a replug of
  B probably clears it.
- The robot was on and connected, no fault.

## Watch out

- Only one training at a time (out/fr3/training/current.json). The dashboard on 8800 is shared: don't restart it unasked.
- Pictures from the cameras show a private home and people: they stay in `out/`, never in the repo or an artifact.
- Renders for anything shared: `film.Painter(safe=True)` (FAIRINO meshes have no licence).
- Rewards that pay per bounce teach dribbling (so101-pay-per-bounce, fr3-bounce-dribble): keep the 8 cm floor.
