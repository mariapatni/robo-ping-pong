"""Run a sim-trained policy on the real arm, closed loop, ~30 times a second.

    .venv/bin/python -m hw.play_policy --run balance1          # hold a ball still on the paddle
    .venv/bin/python -m hw.play_policy --run balance2 --ckpt best

Live on the dashboard (card "Policy on the real arm"). It talks.

Every decision builds exactly the 33 numbers the sim gives the policy
(sim.keepup.KeepUpEnv._obs), from the real arm and camera:

    joints   the encoders, put in the sim's frame: + the paddle's half turn
             on the roll, the STag calibration's joint offsets, and its
             gravity sag and hidden play - where the joints really are.
             Without the sag and play, the sim's start pose left the real
             face 3 cm low and 7.5 deg off level
    target   the joint targets the policy has been moving (sim frame)
    speeds   joint speeds, differenced between decisions
    ball     the black ball from the camera - its outline fitted where it
             should be on the face, 3D from its size through the solved lens -
             relative to the face centre; its velocity differenced between
             the last two frames, as the sim's camera model does
    face     centre and normal through the calibrated model (offsets, sag,
             hidden play, paddle mount)
    home     the face centre relative to the task's home spot
    action   the previous action, and the decision period in 1/30 s

The action (joint target velocities) moves the target by the sim's own rule,
through the sim's table guard, and the target goes to the servos converted
back the same way, so the real face goes where the sim means it to. A try starts when the ball has sat still on the
face for a second, and ends when it falls, rolls off or is lost.

Writes out/hw/play_policy/<stamp>/{tries.json, try_NN.npz, log.txt}.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .ball_hover import ArmModel, LensCam, latest_cal, load_cal
from .ball_point import say
from .vision import BALL_R, ROOT, BlackBallDetector

OUT = ROOT / "out" / "hw" / "play_policy"
HZ = 30.0
BLADE_R = 0.075


class BallEye:
    """The camera on its own thread: the black ball near where the caller
    says it should be, its 3D position, and the dashboard view."""

    def __init__(self, cam: LensCam, live, overlay, camera=None):
        """`camera`: an open hw.vision camera (default: the FaceTime camera,
        by index) - it must be the one `cam`'s calibration was solved for."""
        from .stag_calibrate import facetime_index
        from .vision import Camera
        self.cam, self.live, self.overlay = cam, live, overlay
        # On the face, the ball's lower outline is against the pale paddle and
        # its upper against the dark sofa and arm: only part of it shows, so
        # a smaller arc is accepted - it is searched for only where it should be.
        self.det = BlackBallDetector(min_cover=0.3, max_resid=0.8, max_resid_frac=0.03, gate_px=90)
        self.seen = collections.deque(maxlen=30)  # 1 per frame: was the ball found
        self.camera = camera if camera is not None else Camera(facetime_index())
        self.lock = threading.Lock()
        self.frames: collections.deque = collections.deque(maxlen=8)  # (t, p_world, u, v, r)
        self.expect = None  # (u, v, r): where the ball should be
        self.plane = None  # (point, normal): when the ball sits on the face, the plane its centre is in
        self.tape = None  # a string_bounce.TapeTracker: find the hanging ball by its tape (pickup)
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        n = 0
        while not self._stop:
            try:
                img, t, n = self.camera.read(after=n)
            except TimeoutError:
                continue
            ex, plane, tape = self.expect, self.plane, self.tape
            e = None
            if tape is not None:
                f = tape(img)
                if f is not None:
                    e = (t, f[3], f[0], f[1], f[2])
            else:
                d = self.det(img, predict=ex[:2] if ex else None, r_expect=ex[2] if ex else None)
                if d is not None:
                    p = self.cam.ball_in_world(d.u, d.v, d.r)
                    if plane is not None and abs((p - plane[0]) @ plane[1]) < 0.03:
                        # On the face: its centre is one radius above the face,
                        # which the calibrated arm knows to a few mm. Keep the
                        # camera's line of sight, drop its depth-from-size -
                        # the reading that jumped centimetres between frames.
                        p = self.on_plane(d.u, d.v, *plane)
                    e = (t, p, d.u, d.v, d.r)
            self.seen.append(e is not None)
            if e is not None:
                with self.lock:
                    self.frames.append(e)
            if self.live.due():
                self.live.frame(self.overlay(img, e))

    def on_plane(self, u, v, point, normal) -> np.ndarray:
        """Where the camera ray through pixel (u, v) meets a plane."""
        n = cv2.undistortPoints(np.array([[[u, v]]], float), self.cam.K, self.cam.dist).reshape(2)
        d = self.cam.R.T @ np.r_[n, 1.0]
        c = self.cam.position
        return c + d * ((point - c) @ normal) / (d @ normal)

    def ball(self, max_age: float = 0.2):
        """(position, velocity from the last two frames, age of the newest) or None."""
        with self.lock:
            f = list(self.frames)
        if not f or time.monotonic() - f[-1][0] > max_age:
            return None
        if len(f) < 2 or f[-1][0] - f[-2][0] > 0.1:
            return f[-1][1], np.zeros(3), time.monotonic() - f[-1][0]
        (t0, p0, *_), (t1, p1, *_) = f[-2], f[-1]
        return p1, (p1 - p0) / max(t1 - t0, 1e-3), time.monotonic() - t1

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.camera.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="balance1", help="policies/keepup/<run>")
    p.add_argument("--ckpt", default="best", help="'best', a step count, or '' for policy.zip")
    p.add_argument("--plant", default=None, help="the sim world it was trained in (default: from the run name)")
    p.add_argument("--torque", type=int, default=700, help="servo torque limit while playing (0-1000)")
    p.add_argument("--tries", type=int, default=10)
    p.add_argument("--max-s", type=float, default=60.0, help="longest try")
    p.add_argument("--pickup", action="store_true",
                   help="the ball hangs on its string: come in from the side under it, lift it gently onto the "
                        "face up to the task's home height, then hand over to the policy")
    args = p.parse_args(argv)

    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_keepup import load_policy
    from train_keepup import config, env_class

    from lab.live import Live
    from .so101 import SO101, SimCheck

    plant = args.plant or ("balance_hard" if args.run.startswith("balance2") else
                           "balance" if args.run.startswith("balance") else "wild")
    sim = env_class(plant)(config(True, args.max_s, plant))  # the task's geometry, guard and limits
    act, label = load_policy(args.run, args.ckpt or None)
    cal = latest_cal()
    res, flip = load_cal(cal)
    cam = LensCam.from_cal(res)
    model = ArmModel(res, flip)

    out = OUT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("play_policy", f"Policy on the real arm: {label}",
                f"The sim-trained policy {label} ({plant} world) driving the real arm closed loop at ~30 Hz from the "
                "encoders, the calibration and the camera. Yellow = the ball as seen, cyan = the face as the "
                "calibrated model puts it. A try starts when the ball has sat still on the face for a second.",
                kind="hardware", max_fps=10)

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
            ring = c + BLADE_R * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
            cv2.polylines(img, [cam.pixels(ring).astype(np.int32)], True, (255, 255, 0), 2)
        if e is not None:
            cv2.circle(img, (int(e[2]), int(e[3])), int(e[4]), (0, 230, 255), 2)
        for k, s in enumerate([S["phase"], S["line"]]):
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
                cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th, cv2.LINE_AA)
        return img

    eye = BallEye(cam, live, overlay)
    arm = SO101(check=SimCheck(paddle=sim.world.cfg.paddle), log=lambda s: None)
    tries = []

    def face(q_arm):
        return model.face(q_arm, "hitting")

    def expect(c, n):
        """Where the ball should be in the image: on the face centre."""
        p = c + n * BALL_R
        uv = cam.pixels(p[None])[0]
        return float(uv[0]), float(uv[1]), float(cam.radius_px(p))

    to_arm = model.to_arm  # sim angles -> encoder angles to command, sag and play compensated

    a_, b_ = arm.to_rad(arm.lo), arm.to_rad(arm.hi)
    lo = np.maximum(arm.check.lower, np.minimum(a_, b_) + 0.05)
    hi = np.minimum(arm.check.upper, np.maximum(a_, b_) - 0.05)
    lo[4], hi[4] = arm.check.lower[4], arm.check.upper[4]

    def reach(target, q0):
        """Arm angles putting the (sim's) face centre at target, level; None if not."""
        q, mm, deg = model.solve(np.asarray(target, float), "hitting", [q0], lo, hi)
        return q if mm < 4 and deg < 4 and arm.check.guard.is_safe(q) else None

    def pickup():
        """Find the hanging ball, come in beside it low, slide under, and
        lift it slowly onto the face up to the task's home height."""
        from .string_bounce import TapeTracker
        S["phase"] = "let the ball hang still on its string"
        say("Let the ball hang still.")
        eye.tape, eye.expect, eye.plane = TapeTracker(cam), None, None
        with eye.lock:
            eye.frames.clear()
        while True:
            with eye.lock:
                f = [x for x in eye.frames if time.monotonic() - x[0] < 1.0]
            if len(f) >= 15 and np.ptp([x[1] for x in f], 0).max() < 0.004:
                H = np.median([x[1] for x in f], 0)
                break
            time.sleep(0.05)
        eye.tape = None
        bottom = H[2] - BALL_R
        log(f"ball hangs at {np.round(H * 1000).astype(int)} mm; coming in from the side under it")
        q_now = arm.q()
        home_t = np.array([sim.home[0], sim.home[1], sim.face0[2]])
        for side in (0.12, -0.12):
            beside = reach([H[0], H[1] + side, bottom - 0.025], q_now)
            above_beside = reach([H[0], H[1] + side, max(bottom + 0.06, home_t[2])], q_now)
            under = reach([H[0], H[1], bottom - 0.025], beside) if beside is not None else None
            up = reach(home_t, under) if under is not None else None
            if all(x is not None for x in (beside, above_beside, under, up)):
                break
        else:
            raise RuntimeError("can't find a way under the ball from either side")
        S["phase"] = "coming in under the ball"
        arm.configure(acceleration=30, torque_limit=350)
        arm.move_to(above_beside, speed=0.3)
        arm.move_to(beside, speed=0.25)
        arm.move_to(under, speed=0.15)
        S["phase"] = "lifting the ball onto the face"
        arm.move_to(up, speed=0.08)  # slowly: the ball rides up on the face, the string goes slack
        time.sleep(0.5)

    def wait_on_face():
        """Until the ball has sat still on the face centre region for 1 s."""
        S["phase"] = "put the ball on the paddle"
        say("Put the ball on the paddle.")
        hist = collections.deque()
        while True:
            q = arm.q()
            c, n = face(q)
            S["face"] = (c, n)
            eye.expect = expect(c, n)
            eye.plane = (c + n * BALL_R, n)
            b = eye.ball()
            now = time.monotonic()
            if b is not None:
                rel = b[0] - c
                side = np.linalg.norm(rel - (rel @ n) * n)
                up = rel @ n - BALL_R
                S["line"] = (f"ball seen {side * 1000:.0f} mm off centre, {up * 1000:+.0f} mm above the face; "
                             f"found in {np.mean(eye.seen) * 100:.0f}% of frames")
                # Loose: the camera reads depth to ~7 mm, worse with the
                # ball's outline running into the paddle's.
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
        """One try. Returns (seconds, why it ended)."""
        q_arm = arm.q()
        q_sim = model.to_sim(q_arm)
        target = q_sim.copy()
        prev_a = np.zeros(5)
        q_prev, t_prev = q_sim.copy(), time.monotonic()
        rec = []
        t0 = time.monotonic()
        why = "time"
        lost_since = None
        while time.monotonic() - t0 < args.max_s:
            t_loop = time.monotonic()
            q_arm = arm.q()
            q_sim = model.to_sim(q_arm)
            dt = max(t_loop - t_prev, 1e-3)
            qd = (q_sim - q_prev) / dt
            q_prev, t_prev = q_sim, t_loop
            c, n = face(q_arm)
            S["face"] = (c, n)
            eye.expect = expect(c, n)
            eye.plane = (c + n * BALL_R, n)
            b = eye.ball()
            if b is None:
                lost_since = lost_since or t_loop
                if t_loop - lost_since > 0.4:
                    why = "ball lost (fell, or the camera lost it)"
                    break
                pos, vel = c + n * BALL_R, np.zeros(3)  # hold the last belief: on the face
            else:
                lost_since = None
                pos, vel = b[0], b[1]
            rel = pos - c
            side = float(np.linalg.norm(rel - (rel @ n) * n))
            if b is not None and (side > BLADE_R + 0.01 or rel @ n < -0.01):
                why = "rolled off" if side > BLADE_R else "fell"
                break
            to_home = c - np.array([sim.home[0], sim.home[1], sim.face0[2]])
            obs = np.concatenate([q_sim - sim.q0, target - sim.q0, qd, pos - c, vel, n, to_home, prev_a,
                                  [dt * 30.0]]).astype(np.float32)
            a = np.clip(act(obs), -1.0, 1.0)
            want = sim.world.clip(target + a * sim.cfg.max_joint_speed * (1.0 / HZ))
            target = sim.guard.clamp(want, q_sim)
            arm.write_ticks(arm.to_ticks(to_arm(target)))
            prev_a = a
            rec.append(np.r_[t_loop - t0, q_sim, target, pos, vel, c, n, a, float(b is not None)])
            S["line"] = f"try {k}: {t_loop - t0:4.1f} s   ball {side * 1000:3.0f} mm off centre"
            time.sleep(max(0.0, 1.0 / HZ - (time.monotonic() - t_loop)))
        secs = time.monotonic() - t0
        np.savez(out / f"try_{k:02d}.npz", rec=np.array(rec))
        return secs, why

    try:
        log(f"policy {label} ({plant}); calibration {cal}")
        log(f"supply {arm.check_supply():.1f} V")
        arm.configure(acceleration=30, torque_limit=350)
        arm.torque(True)
        S["phase"] = "unfolding"
        arm.unfold()
        home = to_arm(sim.q0)
        arm.move_to(home, speed=0.4)
        S["face"] = face(arm.q())
        c, n = S["face"]
        log(f"at the task's start pose: face centre {np.round(c * 1000).astype(int)} mm, "
            f"{np.degrees(np.arccos(np.clip(n[2], -1, 1))):.1f} deg off level")
        for k in range(1, args.tries + 1):
            arm.configure(acceleration=30, torque_limit=350)
            if args.pickup:
                try:
                    pickup()
                except RuntimeError as e:
                    log(f"pickup failed: {e}")
                    say("I couldn't pick it up. Let it hang still and I'll try again.", wait=True)
                    continue
            else:
                arm.move_to(home, speed=0.3)
            wait_on_face()
            arm.configure(acceleration=0, torque_limit=args.torque)
            S["phase"] = f"try {k}: policy in control"
            say("Go.")
            secs, why = play(k)
            arm.hold()
            tries.append({"try": k, "seconds": round(secs, 2), "end": why})
            (out / "tries.json").write_text(json.dumps(tries, indent=1))
            live.point("seconds the ball stayed on", k, secs)
            live.status(tries=k, last_s=round(secs, 1), best_s=round(max(t["seconds"] for t in tries), 1))
            log(f"try {k}: {secs:.1f} s ({why})")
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
    raise SystemExit(main())
