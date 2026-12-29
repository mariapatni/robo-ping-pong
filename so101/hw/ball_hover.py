"""Hold a ball up; the arm brings the centre of its paddle, face level,
directly under where the camera thinks the ball is. A check of everything
the STag calibration (hw.stag_calibrate) knows: the lens, the camera's pose,
and the arm's offsets, sag and hidden play.

    .venv/bin/python -m hw.ball_hover                   # black (inked) ball, until Ctrl-C
    .venv/bin/python -m hw.ball_hover --watch           # camera only: the ball's 3D estimate, arm untouched

Live on the dashboard (Live page, card "Ball hover"). It talks (macOS `say`).
Each round:

  1. Hold the ball still somewhere the paddle can reach (15-44 cm out in
     front of the arm, 15-35 cm up).
  2. The camera places it: centre and pixel radius, undistorted with the
     solved lens, then depth from the true size (a regulation ball is 40 mm
     across, both colours: hw.vision.BALL_R = 20 mm) - CameraModel inverts
     the exact off-axis outline of a sphere.
  3. The arm puts the paddle's face centre HOVER below the ball's underside,
     face level, whichever face needs less wrist roll. The joint angles are
     solved through the calibrated model (offsets, gravity sag, play), then
     corrected once against the angles the encoders actually read.
  4. Optional ground truth: rest the ball on the centre of the face. Its true
     centre is then the face centre plus one radius along the normal, from
     the arm's model; the camera's reading of it there is its error.

Writes out/hw/ball_hover/<stamp>/{points.json, NN_hover.jpg, NN_truth.jpg, summary.json}.
"""

from __future__ import annotations

import argparse
import collections
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .ball_point import STILL_S, Watcher, say
from .vision import BALL_R, ROOT, CameraModel

OUT = ROOT / "out" / "hw" / "ball_hover"
HOVER = 0.03  # m between the ball's underside and the face
FACE_Z = (0.08, 0.35)  # face heights the arm is sent to
REACH = (0.15, 0.44)  # m from the base, where it holds the face level
APPROACH = 0.05  # rad below on lift, elbow and wrist flex, as in the calibration
HOLD_WINDOW_S = 1.5  # s of sightings the "held still" test looks at
SETTLE_S = 2.0  # s for the paddle to stop ringing before anything is read


def latest_cal() -> Path:
    """The newest hw.stag_calibrate run with a saved parameter vector: the
    camera moves whenever the laptop does, so always the last calibration."""
    runs = sorted(p.parent for p in (ROOT / "out" / "hw" / "stag_cal").glob("2*/results.json")
                  if "\"x\"" in p.read_text())
    return runs[-1]


@dataclass
class LensCam(CameraModel):
    """CameraModel behind the solved lens: detections are undistorted first."""

    K: np.ndarray = field(default_factory=lambda: np.eye(3))
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    @classmethod
    def from_cal(cls, res: dict) -> "LensCam":
        K = np.array(res["lens"]["K"])
        return cls(f=K[0, 0], cx=K[0, 2], cy=K[1, 2], R=np.array(res["camera"]["R"]),
                   t=np.array(res["camera"]["t"]), K=K, dist=np.array(res["lens"]["dist_k1_k2_p1_p2_k3"]))

    def undistort(self, u, v, r) -> tuple[float, float, float]:
        """The detected circle, undistorted: its rim through the lens model
        and a circle fitted back through it."""
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim = np.c_[u + r * np.cos(a), v + r * np.sin(a)].reshape(-1, 1, 2)
        p = cv2.undistortPoints(rim, self.K, self.dist, P=self.K).reshape(-1, 2)
        A = np.c_[2 * p, np.ones(len(p))]
        (cu, cv_, c), *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
        return float(cu), float(cv_), float(np.sqrt(c + cu ** 2 + cv_ ** 2))

    def ball_in_world(self, u, v, r_px, ball_r: float = BALL_R) -> np.ndarray:
        return super().ball_in_world(*self.undistort(u, v, r_px), ball_r)

    def pixels(self, P) -> np.ndarray:
        """Where world points (N, 3) land in the raw image."""
        rv = cv2.Rodrigues(self.R)[0]
        return cv2.projectPoints(np.atleast_2d(np.asarray(P, float)), rv, self.t, self.K, self.dist)[0].reshape(-1, 2)


class ArmModel:
    """The paddle face from the arm's read angles, through the calibrated
    hw.stag_calibrate.ArmCam (joint offsets, sag, play, paddle mount), and
    the inverse: angles that put a face centre at a point, face level."""

    def __init__(self, res: dict, flip: float):
        from .handeye import NominalWorld
        from .stag_calibrate import ArmCam
        self.world = NominalWorld()
        self.ac = ArmCam(self.world, tuple(res["terms"]))
        self.x = np.array(res["x"])
        self.F = np.array([0, 0, 0, 0, flip])
        p = self.world.cfg.paddle
        # (centre, outward normal) in the paddle frame: the hitting face is
        # z = 0 facing -z, the back is one blade thickness up facing +z.
        self.faces = {"hitting": (np.asarray(p.face_pos, float), np.array([0, 0, -1.0])),
                      "back": (np.asarray(p.face_pos, float) + [0, 0, p.blade_thickness], np.array([0, 0, 1.0]))}

    def face(self, q_arm, side: str) -> tuple[np.ndarray, np.ndarray]:
        _, _, off, mt, mR, (grav, lash), _, _ = self.ac.parts(self.x)
        qm = np.asarray(q_arm, float) + self.F
        qe = qm + off
        g = self.ac.gravity(qm)[1:4]
        qe[1:4] += grav * g + lash * np.tanh(g / 0.05)
        Rb, pb = self.world.kin.paddle(qe)
        c, n = self.faces[side]
        return (c @ mR.T + mt) @ Rb.T + pb, Rb @ mR @ n

    def hidden(self, q_arm) -> np.ndarray:
        """How far each joint really sits from what its encoder says, from
        gravity sag and the play after the encoders (rad; lift, elbow, wrist
        flex only), per the calibration."""
        _, _, off, _, _, (grav, lash), _, _ = self.ac.parts(self.x)
        g = self.ac.gravity(np.asarray(q_arm, float) + self.F)[1:4]
        d = np.zeros(5)
        d[1:4] = grav * g + lash * np.tanh(g / 0.05)
        return d

    def to_sim(self, q_arm) -> np.ndarray:
        """The sim's joint angles for real encoder angles: the paddle's half
        turn, the joint offsets, and the sag and play - where the joints
        really are, which is what the sim's joints mean."""
        _, _, off, *_ = self.ac.parts(self.x)
        return np.asarray(q_arm, float) + self.F + off + self.hidden(q_arm)

    def to_arm(self, q_sim) -> np.ndarray:
        """Encoder angles to command so the joints really end up at q_sim:
        to_sim inverted (a few fixed-point steps; the sag is smooth)."""
        _, _, off, *_ = self.ac.parts(self.x)
        q = np.asarray(q_sim, float) - self.F - off
        for _ in range(4):
            q = np.asarray(q_sim, float) - self.F - off - self.hidden(q)
        q[4] = (q[4] + np.pi) % (2 * np.pi) - np.pi
        return q

    def arm_points(self, q_arm, step: float = 0.01) -> np.ndarray:
        """Points along the arm from the base to the wrist (not the paddle),
        1 cm apart, through the calibrated model: where a "ball" cannot be.
        The wrist servo's rounded top otherwise passes for a black ball."""
        _, _, off, _, _, (grav, lash), _, _ = self.ac.parts(self.x)
        qm = np.asarray(q_arm, float) + self.F
        qe = qm + off
        g = self.ac.gravity(qm)[1:4]
        qe[1:4] += grav * g + lash * np.tanh(g / 0.05)
        self.world.kin.paddle(qe)
        X = self.world.kin.data.xpos[1:7]  # base .. gripper; the paddle is body 7
        pts = [X[0]]
        for p0, p1 in zip(X[:-1], X[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
            pts += [p0 + (p1 - p0) * k / n for k in range(1, n + 1)]
        return np.array(pts)

    def solve(self, target, side: str, q_start, lo, hi) -> tuple[np.ndarray, float, float]:
        """Arm angles putting `side`'s centre at target, normal up: (q, mm off, deg tilt)."""
        from scipy.optimize import least_squares

        def res(q):
            c, n = self.face(q, side)
            return np.r_[c - target, 0.05 * (n - [0, 0, 1.0])]

        best = None
        for q0 in q_start:
            q0 = np.clip(q0, lo + 1e-3, hi - 1e-3)
            s = least_squares(res, q0, bounds=(lo, hi), x_scale=0.1)
            if best is None or s.cost < best.cost:
                best = s
        c, n = self.face(best.x, side)
        return best.x, float(np.linalg.norm(c - target) * 1000), float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))


class Eye:
    """Camera on its own thread: detects the ball in every frame, keeps the
    still-held estimate, and streams the annotated view to the dashboard so
    it stays live while the arm moves."""

    def __init__(self, cam: LensCam, ball: str, live, overlay, record: Path | None = None):
        from .stag_calibrate import facetime_index
        from .vision import Camera
        self.cam, self.live, self.overlay = cam, live, overlay
        self.w = Watcher(cam, ball)
        if ball == "black":
            from .vision import BlackBallDetector
            self.w.det = BlackBallDetector()
        self.record, self._rec_t = record, 0.0
        self.camera = Camera(facetime_index())
        self.lock = threading.Lock()
        self.det = self.held = self.img = None
        self.hist: collections.deque = collections.deque()  # (t, u, v, r) sightings
        self.near = None  # (u, v, r) to search around, or None for anywhere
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
            d = self.w(img, t, near=self.near)
            with self.lock:
                if d is not None:
                    self.hist.append((t, d.u, d.v, d.r))
                while self.hist and t - self.hist[0][0] > HOLD_WINDOW_S:
                    self.hist.popleft()
                held = self._still()
                self.img, self.det, self.held = img, d, held
            if self.record is not None and t - self._rec_t >= 0.25:  # raw frames, for tuning the detector
                cv2.imwrite(str(self.record / f"{n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self._rec_t = t
            if self.live.due():
                self.live.frame(self.overlay(img, d, held))

    def _still(self):
        """Median (u, v, r) of the last HOLD_WINDOW_S of sightings, if they are
        enough, span a second, and agree. Fingers hide the outline in many
        frames, so this takes what it gets rather than needing every frame."""
        h = np.array(self.hist)
        if len(h) < 8 or h[-1, 0] - h[0, 0] < STILL_S:
            return None
        if h[:, 1].std() > 2.5 or h[:, 2].std() > 2.5 or h[:, 3].std() > 0.05 * np.median(h[:, 3]):
            return None
        return tuple(float(x) for x in np.median(h[:, 1:], axis=0))

    def reset(self, near=None):
        with self.lock:
            self.hist.clear()
            self.w.hist.clear()
            self.w.last = None
            self.w.det.reset()
            self.near, self.held = near, None

    def wait_held(self, timeout: float | None = None):
        """(u, v, r) once the ball has been still for STILL_S, or None on timeout."""
        t0 = time.monotonic()
        while timeout is None or time.monotonic() - t0 < timeout:
            with self.lock:
                if self.held is not None:
                    return self.held
            time.sleep(0.05)
        return None

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.camera.close()


def load_cal(run: Path) -> tuple[dict, float]:
    res = json.loads((run / "results.json").read_text())
    if "x" not in res:
        raise SystemExit(f"{run}/results.json has no parameter vector; run "
                         f"`python -m hw.stag_calibrate --refit {run}` once")
    return res, json.loads((run / "roll_flip.json").read_text())["roll_flip_rad"]


def session(args) -> int:
    from lab.live import Live
    from sim.paddle import PADDLE_HOME, tagged_paddle
    from .so101 import SO101, SimCheck

    args.cal = args.cal or latest_cal()
    print("calibration", args.cal, flush=True)
    res, flip = load_cal(args.cal)
    cam = LensCam.from_cal(res)
    model = None if args.watch else ArmModel(res, flip)
    out = OUT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    live = Live("ball_hover", "Ball hover: paddle under the ball (real arm)",
                f"Hold the {args.ball} ball still; the camera places it in 3D (40 mm ball, depth from its "
                "size, STag-solved lens and camera pose), and the arm puts the paddle's face centre "
                f"{HOVER * 1000:.0f} mm under it, face level. Yellow = ball as detected, cyan = the face "
                "centre and outline as the calibrated arm model puts them. Rest the ball on the face centre "
                "after each hover for a ground-truth reading of the camera's error.",
                kind="calibration", max_fps=8)
    S = {"phase": "starting", "face": None, "side": "", "lines": []}

    def overlay(img, d, held):
        img = img.copy()
        if d is not None:
            cv2.circle(img, (int(d.u), int(d.v)), int(d.r), (0, 230, 255), 2)
        if S["face"] is not None:
            c, n = S["face"]
            e1 = np.cross(n, [1, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            a = np.linspace(0, 2 * np.pi, 40)
            ring = c + 0.075 * (np.outer(np.cos(a), e1) + np.outer(np.sin(a), e2))
            cv2.polylines(img, [cam.pixels(ring).astype(np.int32)], True, (255, 255, 0), 2)
            uv = cam.pixels(c[None])[0]
            cv2.drawMarker(img, (int(uv[0]), int(uv[1])), (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
        lines = [f"{S['phase']}  ({args.ball} ball)"]
        if d is not None:
            p = cam.ball_in_world(d.u, d.v, d.r)
            lines.append(f"ball  x {p[0] * 1000:+.0f}  y {p[1] * 1000:+.0f}  z {p[2] * 1000:+.0f} mm   "
                         f"r {d.r:.1f} px{'  HELD' if held else ''}")
            if args.ball == "black":
                lines.append(f"edge found on {d.outline * 100:.0f}% of the outline, "
                             f"{d.r * (1 - d.circularity):.2f} px rms off a circle")
        else:
            lines.append("ball not seen")
        lines += S["lines"]
        for k, s in enumerate(lines):
            cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, s, (12, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    rec = None
    if args.record:
        rec = out / "frames"
        rec.mkdir(exist_ok=True)
    eye = Eye(cam, args.ball, live, overlay, rec)
    if args.watch:
        S["phase"] = "watching (arm not used)"
        say("Watching. Hold the ball up.")
        try:
            while True:
                held = eye.wait_held(timeout=1.0)
                if held is not None:
                    p = cam.ball_in_world(*held)
                    live.status(ball_mm=np.round(p * 1000).tolist(), r_px=round(held[2], 2))
        except KeyboardInterrupt:
            pass
        finally:
            eye.close()
            live.done()
        return 0

    arm = SO101(check=SimCheck(paddle=tagged_paddle()), log=lambda s: None)
    a, b = arm.to_rad(arm.lo), arm.to_rad(arm.hi)
    lo = np.maximum(arm.check.lower, np.minimum(a, b) + 0.05)
    hi = np.minimum(arm.check.upper, np.maximum(a, b) - 0.05)
    lo[4], hi[4] = arm.check.lower[4], arm.check.upper[4]
    pts: list[dict] = []

    def plan(ball):
        """(q, side, target, why): the face centre under the ball, both faces tried."""
        reach = float(np.hypot(ball[0], ball[1]))
        if ball[0] < 0.05 or not REACH[0] <= reach <= REACH[1]:
            return None, None, None, f"that is {reach * 100:.0f} centimetres from the base. Hold it " \
                                      f"{REACH[0] * 100:.0f} to {REACH[1] * 100:.0f} out, in front of the arm"
        target = ball - [0, 0, BALL_R + HOVER]
        if not FACE_Z[0] <= target[2] <= FACE_Z[1]:
            return None, None, None, "that is too " + ("low" if target[2] < FACE_Z[0] else "high")
        q_now = arm.q()
        starts = [q_now, PADDLE_HOME.copy()]
        best = None
        for side in ("hitting", "back"):
            for roll in (0.0, np.pi):
                for q0 in starts:
                    q0 = q0.copy()
                    q0[4] = (q0[4] + roll + np.pi) % (2 * np.pi) - np.pi
                    q, mm, deg = model.solve(target, side, [q0], lo, hi)
                    if mm > 3 or deg > 3 or not arm.check.guard.is_safe(q):
                        continue
                    cost = abs(q[4] - q_now[4]) + 0.2 * np.abs(q[:4] - q_now[:4]).sum()
                    if best is None or cost < best[0]:
                        best = (cost, q, side)
        if best is None:
            return None, None, target, "I can't reach that with the face level"
        return best[1], best[2], target, ""

    def go(q):
        pre = q - [0, APPROACH, APPROACH, APPROACH, 0]
        arm.move_to(pre, speed=args.speed)
        arm.move_to(q, speed=0.2)
        time.sleep(SETTLE_S)

    try:
        print(f"supply {arm.check_supply():.1f} V", flush=True)
        arm.configure(acceleration=30, torque_limit=350)  # 35%: the arm is on 12 V
        arm.torque(True)
        S["phase"] = "unfolding"
        arm.unfold()
        ready = PADDLE_HOME.copy()
        arm.move_to(ready, speed=0.4)
        S["face"] = model.face(arm.q(), "hitting")
        while args.points is None or len(pts) < args.points:
            k = len(pts)
            S["phase"] = f"round {k + 1}: hold the ball still"
            say("Hold the ball still where you want the paddle.")
            eye.reset()
            held = eye.wait_held()
            ball = cam.ball_in_world(*held)
            q, side, target, why = plan(ball)
            print(f"#{k + 1} ball seen at {np.round(ball * 1000).astype(int)} mm (r {held[2]:.1f} px)", flush=True)
            if q is None:
                S["lines"] = [f"can't: {why}"]
                say(f"I can't get under that. {why}.", wait=True)
                time.sleep(2.0)
                continue
            S["phase"], S["side"] = f"round {k + 1}: moving under it ({side} face up)", side
            say("Got it. Keep it there.")
            try:
                go(q)
                # One correction against what the encoders read: the P loop
                # stops short of the command by a tick or two under load.
                q_read = arm.q()
                c, _ = model.face(q_read, side)
                if np.linalg.norm(c - target) > 0.002:
                    arm.move_to(np.clip(q + (q - q_read), lo, hi), speed=0.1)
                    time.sleep(0.8)
            except Exception as e:  # refused by the sim check, or a stall
                arm.hold()
                print("move failed:", e, flush=True)
                say("I couldn't get there safely. Let's try another spot.", wait=True)
                arm.move_to(ready, speed=0.4)
                continue
            q_read = arm.q()
            c, n = model.face(q_read, side)
            S["face"] = (c, n)
            ball_after = None
            with eye.lock:
                img, d = eye.img.copy(), eye.det
            if d is not None:
                ball_after = cam.ball_in_world(d.u, d.v, d.r)
            under = (ball_after if ball_after is not None else ball) - c
            S["lines"] = [f"face centre  x {c[0] * 1000:+.0f}  y {c[1] * 1000:+.0f}  z {c[2] * 1000:+.0f} mm",
                          f"ball - face: sideways {np.hypot(*under[:2]) * 1000:.1f} mm "
                          f"(x {under[0] * 1000:+.1f}, y {under[1] * 1000:+.1f}), "
                          f"gap {(under[2] - BALL_R) * 1000:.0f} mm"]
            cv2.imwrite(str(out / f"{k:02d}_hover.jpg"), overlay(img, d, None))
            rec = {"ball_seen": ball.tolist(), "uvr": list(held), "side": side, "target": target.tolist(),
                   "q": q_read.tolist(), "face": c.tolist(), "normal": n.tolist(),
                   "ball_seen_after": None if ball_after is None else ball_after.tolist()}
            # Ground truth: the ball resting on the face centre.
            truth = c + n * BALL_R
            S["phase"] = f"round {k + 1}: rest the ball on the centre of the face"
            say("Now rest the ball on the centre of the paddle and hold it there.")
            uv = cam.pixels(truth[None])[0]
            eye.reset(near=(uv[0], uv[1], cam.radius_px(truth)))
            held_t = eye.wait_held(timeout=args.truth_wait)
            if held_t is not None:
                seen = cam.ball_in_world(*held_t)
                err = seen - truth
                ray = (truth - cam.position) / np.linalg.norm(truth - cam.position)
                rec |= {"truth": truth.tolist(), "seen_on_face": seen.tolist(), "uvr_on_face": list(held_t),
                        "err_mm": (err * 1000).tolist(), "depth_err_mm": float(err @ ray * 1000),
                        "sideways_err_mm": float(np.linalg.norm(err - (err @ ray) * ray) * 1000)}
                cv2.imwrite(str(out / f"{k:02d}_truth.jpg"), overlay(eye.img.copy(), eye.det, held_t))
                live.point("camera error, ball on face (mm)", k + 1, float(np.linalg.norm(err) * 1000))
                live.point("depth part (mm)", k + 1, abs(rec["depth_err_mm"]))
                live.point("sideways part (mm)", k + 1, rec["sideways_err_mm"])
                S["lines"].append(f"camera error on the face: {np.linalg.norm(err) * 1000:.1f} mm "
                                  f"(depth {rec['depth_err_mm']:+.1f}, sideways {rec['sideways_err_mm']:.1f})")
                print(f"   truth {np.round(truth * 1000).astype(int)}  camera {np.round(seen * 1000).astype(int)}  "
                      f"error {np.round(err * 1000, 1)} mm", flush=True)
                say(f"The camera was {np.linalg.norm(err) * 1000:.0f} millimetres off. Lift the ball away.", wait=True)
            else:
                say("No reading on the paddle; skipping that part. Lift the ball away.", wait=True)
            pts.append(rec)
            (out / "points.json").write_text(json.dumps(pts, indent=1))
            live.status(rounds=len(pts), **summary(pts))
            S["face"] = None
            arm.move_to(ready, speed=0.4)
            S["face"] = model.face(arm.q(), "hitting")
            time.sleep(args.pause)
    except KeyboardInterrupt:
        pass
    finally:
        S["phase"] = "done: folding"
        try:
            arm.hold()
            arm.fold()
        finally:
            arm.torque(False)
            eye.close()
        s = summary(pts)
        (out / "summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1), flush=True)
        live.done(rounds=len(pts), **s)
        say("Done. The arm is folded.")
    return 0


def summary(pts: list[dict]) -> dict:
    """RMS camera error over the rounds with a truth reading, and the radius
    scale that would take out the depth bias (a detector reading the ball's
    edge a fraction of a pixel in or out reads as depth)."""
    t = [p for p in pts if "err_mm" in p]
    if not t:
        return {"truth_rounds": 0}
    e = np.array([p["err_mm"] for p in t])
    dep = np.array([p["depth_err_mm"] for p in t])
    side = np.array([p["sideways_err_mm"] for p in t])
    return {"truth_rounds": len(t), "rmse_mm": round(float(np.sqrt((e ** 2).sum(1).mean())), 2),
            "depth_rmse_mm": round(float(np.sqrt((dep ** 2).mean())), 2),
            "depth_bias_mm": round(float(dep.mean()), 2),
            "sideways_rmse_mm": round(float(np.sqrt((side ** 2).mean())), 2),
            "xyz_rmse_mm": np.round(np.sqrt((e ** 2).mean(0)), 2).tolist()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ball", choices=("black", "orange", "white"), default="black")
    p.add_argument("--record", action="store_true", help="save raw frames (4 a second) to the run folder")
    p.add_argument("--watch", action="store_true", help="camera only: show the ball's 3D estimate")
    p.add_argument("--points", type=int, default=None, help="stop after this many rounds")
    p.add_argument("--cal", type=Path, default=None, help="hw.stag_calibrate run (default: the latest)")
    p.add_argument("--speed", type=float, default=0.4)
    p.add_argument("--truth-wait", type=float, default=25.0, help="s to wait for the ball on the face")
    p.add_argument("--pause", type=float, default=3.0, help="s between rounds")
    return session(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
