"""Run one of Ethan's trained networks on the real arm, closed loop.

    .venv/bin/python -m hw.play_ethan                          # griffin, hold the orange ball still
    .venv/bin/python -m hw.play_ethan --policy gru --tries 3
    .venv/bin/python -m hw.play_ethan --height 0.05            # hold, then bounce to 5 cm (see below)
    .venv/bin/python -m hw.play_ethan --dry-run                # everything but the servos: prints the plan

Live on the dashboard (card "Ethan's network on the real arm"). It talks.

His networks (hw/ethan_bridge.py) run under his own controller
(robo_ping_pong.control.AgentController): a decision every 20 ms, servo
targets stepped every 4 ms within 4 rad/s and 50 rad/s^2, actions smoothed
0.8/0.2. The controller reads a MuJoCo mirror of the real arm - his scene,
with our tagged paddle in place of his (ethan_bridge.use_paddle), so his IK
puts its home pose where our paddle's face is level at his home point, 26 cm
out and 24 cm up from the base. That is the setup scripts/ethan_paddle_test.py
scores in simulation.

From the real arm to his mirror, and back:

    joints   the encoders through our STag calibration (offsets, sag, play,
             the paddle's half turn: ArmModel.to_sim), minus `delta`: the gap
             between the home pose our calibrated model solves for our face
             and the one his IK solves (mostly the wrist roll, as his face is
             mounted a quarter turn from ours). His network sees joint
             offsets from home, which `delta` keeps equal on both.
    ball     the camera's ball (hw.ball_eye: a colour test near the image tracker's prediction,
             ~0.2 ms a frame, placed through the calibrated lens) in the base frame (ours and his agree: the base
             at the origin, x out in front), relative to the home point;
             velocity differenced between frames, as his camera model does.
    targets  his controller's joint command plus `delta`, inside our joint
             limits and table guard, through ArmModel.to_arm to servo ticks.

A try starts once the ball has sat still on the face for a second. It ends
when the ball rolls off, falls or is lost for 0.4 s; a joint lags its target
by over 0.35 rad (blocked or stalled); the face strays 12 cm from home or
tilts past 60 degrees; or the loop keeps falling behind. Ctrl-C folds the arm.

Bouncing (--height > 0) is untested on our arm: Ethan found one camera at
30 fps can hold a ball but not bounce it (depth along the line of sight), and
our paddle model's bare-PLA bounciness (0.60) is below his training's
0.75-0.85. Hold first.

Writes out/hw/play_ethan/<stamp>/{tries.json, try_NN.npz, log.txt}.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import signal
import sys
import time

import cv2
import mujoco
import numpy as np

from . import ethan_bridge as eb  # puts his src on the path
from .ball_hover import ArmModel, LensCam, latest_cal, load_cal
from .ball_point import say
from .ball_eye import TrackedBallEye
from .play_policy import BallEye
from .vision import BALL_R, ROOT, BallDetector, DetectorConfig, NamedCamera

OUT = ROOT / "out" / "hw" / "play_ethan"
MAX_TRACKING = 0.35  # rad between a joint's command and where it is (his robot/safety.py)
WORKSPACE = 0.12  # m from home the face may go (his Simulation.check_workspace)
MIN_NORMAL_Z = 0.5  # the face up at least this much: 60 degrees
LOST_S = 0.4  # s without the ball
OFF_FACE = 3  # decisions running with the ball seen off the face before a try ends
LATE_S = 0.02  # a tick this late is a hiccup; MAX_LATE of them in a second stops
MAX_LATE = 5


class Mirror:
    """His controller on a MuJoCo mirror of the real arm (his scene, our paddle)."""

    def __init__(self, checkpoint, height: float):
        from robo_ping_pong.agents.base import as_trained
        from robo_ping_pong.control import DEFAULT_CONTROLLER, AgentController
        from robo_ping_pong.physics import DEFAULT_PHYSICS, load_model

        eb.use_paddle()
        self.model = load_model(DEFAULT_PHYSICS)
        self.data = mujoco.MjData(self.model)
        config = as_trained(DEFAULT_CONTROLLER, checkpoint)
        self.controller = AgentController(self.model, config, checkpoint)
        self.c = self.controller
        # The policy's exact input and output at each decision, for the data log.
        self.last_obs = None
        act = self.c.agent.act

        def recording_act(obs):
            self.last_obs = np.array(obs, np.float32)
            return act(obs)

        self.c.agent.act = recording_act
        self.height = height
        self.cfg = config

    @property
    def home_q(self) -> np.ndarray:
        return self.c.home_q.copy()

    def reset(self) -> None:
        self.c.target_height = 0.0
        self.c.reset()

    def set_state(self, q, qd, t) -> None:
        self.data.qpos[self.c.kin.qids] = q
        self.data.qvel[self.c.kin.dofs] = qd
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)

    def tick(self) -> np.ndarray:
        """One 4 ms servo tick (a decision every fifth): the joint command, his frame."""
        self.c.update(self.data)
        return self.c.qcommand.copy()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="griffin", help="a bundled kind of Ethan's, or a policy.pt path")
    p.add_argument("--ball", choices=("orange", "black"), default="orange")
    p.add_argument("--camera", default=None,
                   help="macOS device name (default: the calibration's, from its capture.json)")
    p.add_argument("--fps", type=int, default=None, help="camera frame rate (default: the calibration's)")
    p.add_argument("--height", type=float, default=0.0,
                   help="bounce target (m) after --hold-s of holding; 0 holds throughout")
    p.add_argument("--hold-s", type=float, default=3.0, help="seconds held before rising to --height")
    p.add_argument("--torque", type=int, default=800,
                   help="servo torque limit while playing (0-1000); his training covers 800-1000")
    p.add_argument("--tries", type=int, default=5, help="0: keep trying until stopped (Ctrl-C or the dashboard's Stop)")
    p.add_argument("--max-s", type=float, default=30.0, help="longest try")
    p.add_argument("--dry-run", action="store_true", help="load and plan, print the home pose, touch no servo")
    p.add_argument("--old-eye", action="store_true",
                   help="hw.play_policy.BallEye (hw.vision's detector, ~25 ms a frame) instead of hw.ball_eye's tracker")
    args = p.parse_args(argv)

    from sim.paddle import tagged_paddle

    from lab.live import Live

    checkpoint = eb.policy_path(args.policy)
    label = f"{args.policy} ({checkpoint.parent.name})"
    paddle = tagged_paddle()
    blade_r = paddle.blade_diameter / 2

    cal = latest_cal()
    res, flip = load_cal(cal)
    # The camera as the calibration was taken (capture.json; older runs: 30 fps).
    capture = json.loads((cal / "capture.json").read_text()) if (cal / "capture.json").exists() else {}
    camera_name = args.camera or capture.get("camera", "Global Shutter Camera")
    # The frame rate the camera runs at now (the dashboard's Camera page, out/hw/cam/settings.json),
    # else the calibration's: at 1280x720 the camera's modes share one sensor area (80 and 120 fps
    # frames agree to 0.03 px), so the calibration holds across them.
    cam_file = ROOT / "out" / "hw" / "cam" / "settings.json"
    cam_now = json.loads(cam_file.read_text()) if cam_file.exists() else {}
    fps = args.fps or cam_now.get("fps") or capture.get("fps", 30)
    cam = LensCam.from_cal(res)
    model = ArmModel(res, flip)
    mirror = Mirror(checkpoint, args.height)
    home_point = mirror.c.home.copy()  # his home: the face centre at rest, base frame
    dt_tick = mirror.cfg.control_dt
    ticks_per_decision = round(mirror.cfg.policy_dt / dt_tick)

    def face(q_arm):
        return model.face(q_arm, "hitting")

    # Our home: the arm angles putting our calibrated face level at his home
    # point. Started from his home pose with the roll a quarter turn either way
    # (where his face sits from ours), keeping the best fit.
    from .so101 import SimCheck

    check = SimCheck(paddle=paddle)
    lo_sim, hi_sim = np.asarray(check.lower, float), np.asarray(check.upper, float)

    def table_gap(q_sim):
        gap = check.guard.clearance(q_sim)  # inf: nothing near enough for a contact to be found
        return "well clear of the table" if np.isinf(gap) else f"{gap * 1000:.0f} mm above the table"
    starts = [model.to_arm(mirror.home_q + [0, 0, 0, 0, r]) for r in (0.0, np.pi / 2, -np.pi / 2, np.pi)]
    wide = np.full(5, 3.2)
    q_home_arm, mm, deg = model.solve(home_point, "hitting", starts, -wide, wide)
    q_home_sim = model.to_sim(q_home_arm)
    delta = q_home_sim - mirror.home_q
    c_home, n_home = face(q_home_arm)
    plan = (f"home: face {np.round(c_home * 1000).astype(int)} mm (his point "
            f"{np.round(home_point * 1000).astype(int)}), {mm:.1f} mm off, {deg:.1f} deg tilt; "
            f"sim angles {np.round(q_home_sim, 3)}; his {np.round(mirror.home_q, 3)}; "
            f"delta {np.round(delta, 3)}; {table_gap(q_home_sim)}")
    if mm > 4 or deg > 4:
        print(plan)
        raise SystemExit("our calibrated face can't reach his home point level: not starting")
    if np.any(q_home_sim < lo_sim) or np.any(q_home_sim > hi_sim) or not check.guard.is_safe(q_home_sim):
        print(plan)
        raise SystemExit("the home pose is outside our joint limits or table guard: not starting")
    if args.dry_run:
        print(f"policy {label}\ncalibration {cal}\n{plan}")
        return 0

    from .so101 import SO101

    out = OUT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("play_ethan", f"Ethan's network on the real arm: {label}",
                f"Ethan's sim-trained {label} driving the real arm under his own controller (decisions at "
                "50 Hz, servo steps at 250 Hz), from the encoders, our calibration and the camera. Yellow = "
                "the ball as seen, cyan = the face. A try starts when the ball has sat still on the face "
                "for a second.", kind="hardware", max_fps=10)

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        live.log(s)

    S = {"phase": "starting", "face": None, "line": ""}

    def overlay(img, e):
        img = img.copy()
        if S["face"] is not None:
            c, n = S["face"]
            e1 = np.cross(n, [1, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            a = np.linspace(0, 2 * np.pi, 40)
            ring = c + blade_r * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
            cv2.polylines(img, [cam.pixels(ring).astype(np.int32)], True, (255, 255, 0), 2)
        if e is not None:
            cv2.circle(img, (int(e[2]), int(e[3])), int(e[4]), (0, 230, 255), 2)
        for k, s in enumerate([S["phase"], S["line"]]):
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th, cv2.LINE_AA)
        return img

    if args.old_eye:
        eye = BallEye(cam, live, overlay, camera=NamedCamera(camera_name, fps=fps))
        if args.ball == "orange":
            eye.det = BallDetector(DetectorConfig(ball="orange"))
    else:
        eye = TrackedBallEye(cam, live, overlay, NamedCamera(camera_name, fps=fps), {**cam_now, "fps": fps}, log=log)
    arm = SO101(check=check, log=lambda s: None)
    tries = []

    def expect(c, n):
        pt = c + n * BALL_R
        uv = cam.pixels(pt[None])[0]
        return float(uv[0]), float(uv[1]), float(cam.radius_px(pt))

    def look(q_arm):
        """Point the camera thread at the face: where the ball should be."""
        c, n = face(q_arm)
        S["face"] = (c, n)
        eye.expect = expect(c, n)
        eye.plane = (c + n * BALL_R, n)
        return c, n

    def wait_on_face():
        S["phase"] = f"put the {args.ball} ball on the paddle"
        log(f"READY: put the {args.ball} ball on the paddle, near its centre, and let go")
        say("Put the ball on the paddle.")
        hist = collections.deque()
        while True:
            c, n = look(arm.q())
            b = eye.ball()
            now = time.monotonic()
            if b is not None:
                rel = b[0] - c
                side = np.linalg.norm(rel - (rel @ n) * n)
                up = rel @ n - BALL_R
                S["line"] = (f"ball seen {side * 1000:.0f} mm off centre, {up * 1000:+.0f} mm above the face; "
                             f"found in {np.mean(eye.seen) * 100:.0f}% of frames")
                if side < 0.07 and abs(up) < 0.04:
                    hist.append((now, b[0]))
            else:
                S["line"] = f"ball not seen (found in {np.mean(eye.seen) * 100 if eye.seen else 0:.0f}% of frames)"
            while hist and now - hist[0][0] > 1.0:
                hist.popleft()
            if len(hist) >= 10 and hist[-1][0] - hist[0][0] > 0.8 and np.ptp([h[1] for h in hist], 0).max() < 0.012:
                return
            time.sleep(0.03)

    def play(k):
        """One try under his controller. Returns (seconds, why it ended, loop stats)."""
        mirror.reset()
        last_ball = [None]
        bounce = {"vz": 0.0}

        def ball_source():
            b = eye.ball()
            if b is not None:
                last_ball[0] = (b[0] - c_home + home_point, b[1])
            return last_ball[0]

        mirror.c.ball_source = ball_source
        q_arm = arm.q()
        q_prev = model.to_sim(q_arm) - delta
        t0 = time.monotonic()
        t_read = t0
        mirror.set_state(q_prev, np.zeros(5), 0.0)
        cmd_sim = model.to_sim(q_arm)
        rec, hiccups = [], collections.deque()
        obs_log, raw = [], []
        obs_n = mirror.c.agent.observation_size
        why, lost_since, ticks, late_total, off_face = "time", None, 0, 0, 0
        next_tick = t0
        rising = False
        while True:
            now = time.monotonic()
            t = now - t0
            if t > args.max_s:
                break
            if args.height > 0 and not rising and t >= args.hold_s:
                mirror.c.target_height, rising = args.height, True
                log(f"try {k}: target {args.height * 100:.0f} cm")
            if ticks % ticks_per_decision == 0:
                # A decision: read the arm into the mirror, check the try.
                q_arm = arm.q()
                q_his = model.to_sim(q_arm) - delta
                qd = (q_his - q_prev) / max(now - t_read, 1e-3)
                q_prev, t_read = q_his, now
                mirror.set_state(q_his, qd, t)
                c, n = look(q_arm)
                b = eye.ball()
                if b is None:
                    lost_since = lost_since or now
                    if now - lost_since > LOST_S:
                        why = "ball lost (fell, or the camera lost it)"
                        break
                else:
                    lost_since = None
                    rel = b[0] - c
                    side = float(np.linalg.norm(rel - (rel @ n) * n))
                    # Off the face for OFF_FACE decisions running (~60 ms), not one: a single
                    # misplaced frame ended holds after 0.1-0.2 s.
                    off = side > blade_r + 0.01 or rel @ n < -0.01
                    off_face = off_face + 1 if off else 0
                    if off:  # what the stop check saw, kept for when a try ends
                        log(f"try {k} t {t:.3f}: ball seen off the face ({off_face}/{OFF_FACE}): ball "
                            f"{np.round(b[0] * 1000).astype(int)} mm, face {np.round(c * 1000).astype(int)} mm, "
                            f"{side * 1000:.0f} mm from its centre, {(rel @ n - BALL_R) * 1000:+.0f} mm above it")
                    if off_face >= OFF_FACE:
                        why = "rolled off" if side > blade_r else "fell"
                        break
                    # A bounce: the ball turning upward near the face (vision's, for his clock).
                    if bounce["vz"] < -0.05 and b[1][2] > 0.05 and rel @ n < 0.04:
                        mirror.c.on_bounce()
                    bounce["vz"] = b[1][2]
                lag = np.abs(model.to_sim(q_arm) - cmd_sim).max()
                if lag > MAX_TRACKING:
                    why = f"a joint lags its target by {lag:.2f} rad (blocked or stalled?)"
                    break
                if np.linalg.norm(c - c_home) > WORKSPACE or n[2] < MIN_NORMAL_Z:
                    why = "the face left its workspace"
                    break
                if b is not None:
                    rel = b[0] - c
                    S["line"] = (f"try {k}: {t:4.1f} s   ball {np.linalg.norm(rel - (rel @ n) * n) * 1000:3.0f} mm "
                                 f"off centre   {ticks / max(t, 1e-3):.0f} ticks/s")
            q_cmd_his = mirror.tick()
            cmd_sim = np.clip(q_cmd_his + delta, lo_sim, hi_sim)
            cmd_sim = check.guard.clamp(cmd_sim, model.to_sim(q_arm))
            arm.write_ticks(arm.to_ticks(model.to_arm(cmd_sim)))
            if ticks % ticks_per_decision == 0:
                bp = last_ball[0][0] if last_ball[0] is not None else np.full(3, np.nan)
                bv = last_ball[0][1] if last_ball[0] is not None else np.full(3, np.nan)
                rec.append(np.r_[t, q_prev, q_cmd_his, mirror.c.action, bp, bv, mirror.c.target_height])
                es = getattr(eye, "state", None)
                obs_log.append(mirror.last_obs if mirror.last_obs is not None else np.full(obs_n, np.nan))
                raw.append(np.r_[
                    q_arm, cmd_sim, c, n,
                    (es[1] if es is not None else np.full(3, np.nan)),  # ball, world (unshifted)
                    (es[3:6] if es is not None else np.full(3, np.nan)),  # pixel u, v, r
                    (now - es[0] if es is not None else np.nan),  # age of that frame
                    float(eye.seen[-1]) if eye.seen else np.nan,  # measured this frame (not coasting)
                ])
            ticks += 1
            next_tick += dt_tick
            now = time.monotonic()
            if now > next_tick + LATE_S:
                hiccups.append(now)
                late_total += 1
                next_tick = now  # skip what was missed, don't catch up
            while hiccups and now - hiccups[0] > 1.0:
                hiccups.popleft()
            if len(hiccups) >= MAX_LATE:
                why = "the control loop kept falling behind (servo bus too slow?)"
                break
            time.sleep(max(0.0, next_tick - time.monotonic()))
        secs = time.monotonic() - t0
        np.savez(out / f"try_{k:02d}.npz", rec=np.array(rec),
                 columns=np.array(["t", "q_his[5]", "cmd_his[5]", "action[5]", "ball_obs[3]", "ball_vel[3]",
                                   "target"]),
                 obs=np.array(obs_log, np.float32),
                 raw=np.array(raw),
                 raw_columns=np.array(["q_arm[5]", "cmd_sim[5]", "face_c[3]", "face_n[3]", "ball_world[3]",
                                       "pixel_uvr[3]", "frame_age", "measured"]),
                 end=np.array(why), seconds=np.array(time.monotonic() - t0),
                 policy=np.array(args.policy), calibration=np.array(str(cal)))
        stats = {"ticks_per_s": round(ticks / max(secs, 1e-3), 1), "late": late_total}
        if hasattr(eye, "timing") and eye.timing:
            stats["eye_ms_median"] = round(float(np.median(eye.timing)), 2)
        return secs, why, stats

    def on_term(*_):  # the dashboard's Stop: end like Ctrl-C, so the arm is held and folded
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    try:
        log(f"Ethan's {label}; calibration {cal}; camera {camera_name} at {fps} fps; ball {args.ball}; "
            f"torque {args.torque}")
        log(plan)
        log(f"supply {arm.check_supply():.1f} V")
        arm.configure(acceleration=30, torque_limit=350)
        arm.torque(True)
        S["phase"] = "unfolding"
        arm.unfold()
        arm.move_to(q_home_arm, speed=0.4)
        look(arm.q())
        for k in (itertools.count(1) if args.tries <= 0 else range(1, args.tries + 1)):
            arm.configure(acceleration=30, torque_limit=350)
            arm.move_to(q_home_arm, speed=0.3)
            wait_on_face()
            arm.configure(acceleration=0, torque_limit=args.torque)
            S["phase"] = f"try {k}: {args.policy} in control"
            say("Go.")
            secs, why, stats = play(k)
            arm.hold()
            tries.append({"try": k, "seconds": round(secs, 2), "end": why, **stats})
            (out / "tries.json").write_text(json.dumps(tries, indent=1))
            live.point("seconds the ball stayed on", k, secs)
            live.status(tries=k, last_s=round(secs, 1), best_s=round(max(t["seconds"] for t in tries), 1))
            log(f"try {k}: {secs:.1f} s ({why}); {stats['ticks_per_s']} servo ticks/s (250 wanted), "
                f"{stats['late']} late")
            S["phase"] = f"try {k}: {secs:.1f} s - {why}"
            say(f"{secs:.0f} seconds.", wait=True)
    except KeyboardInterrupt:
        pass
    finally:
        S["phase"] = "done: folding"
        try:
            arm.configure(acceleration=30, torque_limit=350)
            arm.hold()
            arm.fold()
        finally:
            arm.torque(False)
            eye.close()
            live.done(tries=len(tries))
            say("Done. The arm is folded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
