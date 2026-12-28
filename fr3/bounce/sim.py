"""The true world the controller never sees directly: ball physics, the arm as measured, the camera as it really is.

Everything the controller believes (core.py) is a NOMINAL model: drag 0.13/m, bounce 0.84, grip 0.4, arm 15.5 ms late
with 45 ms smoothing, the camera exactly where the calibration says. The world here draws its own numbers every try
(World below), so the controller always meets a ball, an arm and a camera a little unlike the ones it believes in.

Ball. Flight: gravity, quadratic drag, Magnus lift from spin. On the face: a hollow ball rolling on a moving, leaning
plate (3/5 of the downhill pull), with rolling resistance. It leaves the plate when the plate falls away faster than
gravity (that is how a toss works) and bounces with restitution and grip (stick or slip), on a face whose normal is a
little different each bounce (the rubber is not perfectly flat, the ball not perfectly round).

Arm. Joint targets every 10 ms -> speed and acceleration caps (the streamer's limiter) -> a delay -> first-order
smoothing. That is the model fitted to the real FR3 (fr3-sim-servo-fitted), with ranges around it.

Camera. 75-90 frames a second. Each frame shows the ball where it was when the frame was taken, as a pixel and a size,
with noise; it arrives 20-70 ms later; sometimes the finder misses it. The real camera sits a few mm and a few tenths
of a degree from where the calibration put it, so the controller's geometry is slightly wrong all try long.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from collections import deque

import numpy as np

from . import core
from .core import BALL_R, BLADE_R, G, TICK

PHYS = 0.002  # s, physics step
MASS = 0.0027


@dataclass(frozen=True)
class World:
    """Ranges each try draws from: (low, high). `scale` widens every range about its nominal (1 = as written)."""
    # ball and rubber
    e: tuple = (0.78, 0.90)  # restitution on the racket rubber (guess; fr3-bounce is still open)
    e_speed: tuple = (0.0, 0.02)  # restitution falls this much per m/s of impact
    mu: tuple = (0.25, 0.6)
    bump_deg: tuple = (0.3, 1.2)  # one-sigma wobble of the face normal at each bounce
    drag: tuple = (0.11, 0.16)  # 1/m
    magnus: tuple = (0.0, 0.006)  # m, lift = this * spin x velocity
    roll_res: tuple = (0.002, 0.015)  # rolling resistance, fraction of g
    level_deg: float = 1.0  # the paddle at home is off level by up to this (as gravity tilted: rest AND flights feel it)
    face_deg: float = 0.0  # the real face is turned from the model by up to this (racket mount): rest and every hit feel it
    # arm (fr3-sim-servo-fitted: 15.5 ms + 45 ms)
    arm_delay: tuple = (0.010, 0.030)
    arm_tau: tuple = (0.030, 0.065)
    vmax_deg: tuple = (150.0, 180.0)  # joint speed cap, the FR3's own limit is 180
    acc_deg: tuple = (2500.0, 6000.0)  # joint acceleration cap (guess)
    track_deg: float = 0.02  # joint tracking jitter, one sigma
    # camera
    fps: tuple = (75.0, 90.0)
    cam_lat: tuple = (0.020, 0.070)  # s, frame taken -> frame in the filter
    px: tuple = (0.4, 1.2)  # pixel noise of the centre, one sigma
    rad_px: tuple = (0.3, 0.9)  # noise of the apparent radius, one sigma
    rad_scale: tuple = (1.0, 1.0)  # the finder reads the radius this much of the truth (rig 2026-12-12: 0.82, dim room)
    miss: tuple = (0.01, 0.06)
    cal_mm: float = 6.0  # the camera's place is off by up to this
    cal_deg: float = 0.3  # and its aim by up to this
    # tracking trouble (all off by default; the late stage of training turns them on)
    gap_rate: float = 0.0  # per second per camera: the finder loses the ball for a while
    gap_s: tuple = (0.05, 0.35)  # how long each gap lasts
    both_gap_rate: float = 0.0  # per second: both cameras lose it at once (a hand, the arm, the light)
    false_rate: float = 0.0  # fraction of frames with a wrong blob 5-30 cm from the ball
    stamp_ms: float = 0.0  # each camera's clock is off by up to this, as the filter dates its frames
    stamp_jit_ms: float = 0.0  # and every frame's date wobbles this much, one sigma
    lat_jit: float = 0.0  # s: each frame arrives up to this much later than the camera's usual delay
    late_p: float = 0.0  # fraction of frames that arrive very late (measured 2026-12-09: 5% over 40 ms, 1% over 120 ms)
    late_s: tuple = (0.040, 0.130)  # s added to those frames
    blind_p: float = 0.0  # with two cameras: chance one of them sees nothing for the whole try
    kick_v: float = 0.0  # m/s, one sigma: at each bounce the ball also gets this sideways shove (an uneven rubber, a
                         # seam, a mishit), so the paddle must chase a ball that has left the line and bring it back
    # the controller's own timing and the joints' readings (Bounce 7 on; all off by default, so older worlds are unchanged)
    late_tick: float = 0.0  # fraction of 10 ms ticks the controller misses: frames wait, the arm keeps the last target
                            # (real loop 2026-12-06..12: median 11.6 ms a tick, p99 17 ms, i.e. ~14% fewer ticks than 100 Hz)
    stall_p: float = 0.0  # per tick: the controller stalls for stall_s (real: max 147 ms in 75k ticks)
    stall_s: tuple = (0.030, 0.140)
    joint_bias_deg: float = 0.0  # each joint's reading is off by up to this for the whole try (zeroing, gear play)
    # Bounce 7 stage 5 (user 2026-12-13): the ball keeps going AWAY from the robot, and the table shakes
    drift_v: float = 0.0  # m/s: every bounce also pushes the ball this much (0.5-1x, drawn per try) away from the robot,
                          # within 30 deg of straight out (+x of the base)
    level_away: bool = False  # the paddle's off-level tilt (level_deg) leans away from the robot (within 45 deg of +x)
    shake_mm: float = 0.0  # the table shakes the cameras: the ball seems this much further off (1 sigma) per 1500
                           # deg/s2 of the arm's hardest joint acceleration (guess: not measured yet)
    shake_floor_mm: float = 0.0  # and this much while the arm is still
    clamp_amax_deg: tuple = None  # the clamper's acceleration limit per joint (deg/s2); None: its default for all (1500)
    ctrl_lag: tuple = None  # (delay, smoothing) s the CONTROLLER assumes the arm has; None: core's (the real arm's, 65/60
                            # ms). Bounce 7 run 7 on: a stage that simulates a quicker arm tells the controller so, else it
                            # leads its commands for a lag that is not there (measured: a third of the hits)
    # training only: how much the smoothness and stay-home parts of the reward count (0 = not at all; fr3.bounce.env)
    smooth_w: float = 0.0
    clamp: bool = False  # the Bounce 7 clamper (fr3.bounce.clamp) between the controller and the guard, base locked
    home_deg: tuple = None  # the arm's home (and the controller's): None is the bounce home
    room_deg: tuple = None  # each joint target clamped to home +- this, as fr3.bounce.real's client does (None: no box);
                            # an entry may be (minus, plus) for a one-sided box
    stereo: bool = False  # a second camera (Camera B)
    real_cams: bool = False  # with stereo: both cameras where the newest two-camera calibration put them (else A of
                             # 2026-12-05 and B at the made-up right angle the stereo policy was trained with)
    # start
    start_r: float = 0.045  # m: the ball is put down still, anywhere this close to the middle
    start_v: float = 0.02  # m/s
    seconds: float = 45.0
    scale: float = 1.0


# Every range pinned to its middle: the world for testing one flaw at a time.
CALM = World(e=(0.84, 0.84), e_speed=(0.01, 0.01), mu=(0.4, 0.4), bump_deg=(0.6, 0.6), drag=(0.13, 0.13), magnus=(0.003, 0.003),
             roll_res=(0.008, 0.008), level_deg=0.5, arm_delay=(0.0155, 0.0155), arm_tau=(0.045, 0.045), vmax_deg=(170.0, 170.0),
             acc_deg=(4000.0, 4000.0), fps=(85.0, 85.0), cam_lat=(0.040, 0.040), px=(0.8, 0.8), rad_px=(0.6, 0.6), miss=(0.03, 0.03),
             cal_mm=3.0, cal_deg=0.15)

NOMINAL = {"e": core.E0, "mu": core.MU0, "drag": core.DRAG, "arm_delay": core.ARM_DELAY, "arm_tau": core.ARM_TAU}


def widen(rng_, lo_hi, scale, nominal=None):
    lo, hi = lo_hi
    mid = (lo + hi) / 2 if nominal is None else nominal
    return rng_.uniform(mid + (lo - mid) * scale, mid + (hi - mid) * scale) if hi > lo else lo


def calibration_camera():
    """Camera A as the last passing calibration put it (fr3/calibration), pinhole after undistortion."""
    import json
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    d = json.loads((Path(__file__).resolve().parents[1] / "calibration" / "20261205-041630.json").read_text())
    L, c = d["lens"], d["result"]["camera_in_base"]
    return core.Camera(L["f_px"], L["cx"], L["cy"], Rotation.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"])


def real_cameras(session: str | None = None):
    """[Camera A, Camera B] as the newest passing two-camera calibration put them (fr3.cams.stereo_calib: one file per
    camera, fr3/calibration/<session>-elp-a.json and -elp-b.json), pinholes after undistortion. `session` picks one."""
    import json
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    by = {}
    for f in sorted((Path(__file__).resolve().parents[1] / "calibration").glob("*-elp-*.json"), reverse=True):
        d = json.loads(f.read_text())
        st = d.get("stereo") or {}
        if d.get("kind") != "real" or not (d.get("result") or {}).get("pass") or (session and st.get("session") != session):
            continue
        by.setdefault(st.get("session"), {})[d["settings"]["camera"]] = d
        got = by[st.get("session")]
        if {"elp-a", "elp-b"} <= set(got):
            out = []
            for lab in ("elp-a", "elp-b"):
                L, c = got[lab]["lens"], got[lab]["result"]["camera_in_base"]
                out.append(core.Camera(L["f_px"], L["cx"], L["cy"], Rotation.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"]))
            return out
    raise FileNotFoundError("no passing two-camera calibration in fr3/calibration (fr3.cams.stereo_calib)")


def camera_b(home_c):
    """A second camera (not yet mounted): same lens, 1.5 m away at a right angle to Camera A, looking at the paddle."""
    a = calibration_camera()
    rel = a.p - home_c
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    p = home_c + rot @ rel
    return core.Camera(a.f, a.cx, a.cy, rot @ a.R, p)


BOUNCE_HOME_DEG = (0.0, -140.0, -80.0, 40.0, 90.0, 90.0)
# Balance home [0, -110, -115, 45, 90, 90] folds the arm: to push the face straight up joint 4 must undo joints 2 and 3,
# and at its 180 deg/s that caps the push at 0.73 m/s, a 2.7 cm toss. Stretched out, the shoulder does the work:
# 1.16 m/s at the same joint limit, face level, 0.68 m out and 0.275 m up (bounce-home search, fr3-bounce-home).


def arm_model(mount_deg: float = -90.0):
    """The scene with the real racket (fr3/balance/racket.py), turned `mount_deg` about the flange as it is bolted on
    (fr3-holder-turned). Kept here so the bounce code needs nothing beyond the racket and the ball helpers."""
    import mujoco
    from fr3.balance import racket
    from fr3.balance.ball import dress
    m, _ = racket.load()
    m.opt.timestep = PHYS
    dress(m)
    if mount_deg:  # tool0 and the racket share a frame on wrist 3: a turn about the flange axis
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "paddle")
        h = np.radians(mount_deg) / 2
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(h), 0, 0, np.sin(h)]), m.body_quat[b].copy())
        m.body_quat[b] = q
    return m


def face_in_flange(m) -> np.ndarray:
    """The paddle face's frame in the flange frame, from the model."""
    import mujoco
    from fr3.sim import spec as S
    d = mujoco.MjData(m)
    d.qpos[:6] = S.HOME
    mujoco.mj_kinematics(m, d)
    T = np.eye(4)
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "paddle_face")
    T[:3, :3], T[:3, 3] = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    return np.linalg.inv(S.dh_fk(S.HOME)) @ T


def geometry(home_deg=BOUNCE_HOME_DEG):
    """The FR3 with the racket turned -90 deg (j6 +90), at the bounce home."""
    from fr3.sim import spec as S
    return core.Geometry(S.DH_A, S.DH_D, S.DH_ALPHA, face_in_flange(arm_model(-90.0)), np.radians(home_deg))


class Arm:
    def __init__(self, q, vmax, acc, delay, tau, jitter, rng):
        self.q, self.v = np.array(q, float), np.zeros(6)
        self.cmd = np.array(q, float)  # the limiter's setpoint
        self.last_cmd, self.k = self.cmd.copy(), 0
        self.cv = np.zeros(6)
        self.vmax, self.acc, self.tau, self.jitter, self.rng = vmax, acc, tau, jitter, rng
        n = max(1, round(delay / PHYS))
        self.line = [self.cmd.copy() for _ in range(n)]
        self.smooth = self.cmd.copy()
        self.prev = self.q.copy()

    def command(self, target):
        """The streamer: move the setpoint toward the target, capped in speed and acceleration (once per tick)."""
        d, b, dt = target - self.cmd, 0.8 * self.acc, TICK
        s = np.sqrt((b * dt / 2) ** 2 + 2 * b * np.abs(d)) - b * dt / 2
        want = np.copysign(np.minimum(np.minimum(s, self.vmax), np.abs(d) / dt), d)
        self.cv += np.clip(want - self.cv, -self.acc * dt, self.acc * dt)
        self.last_cmd, self.cmd, self.k = self.cmd, self.cmd + self.cv * dt, 0

    def step(self):
        # the controller ramps between streamed points rather than jumping at each one
        self.k += 1
        f = min(1.0, self.k * PHYS / TICK)
        self.line.append(self.last_cmd + f * (self.cmd - self.last_cmd))
        c = self.line.pop(0)
        self.smooth += (PHYS / (self.tau + PHYS)) * (c - self.smooth)
        self.prev = self.q
        self.q = self.smooth.copy()
        return self.q


class Ball:
    """The true ball. mode 'roll' (on the face) or 'fly'."""

    def __init__(self, w: dict, rng):
        self.w, self.rng = w, rng
        self.p, self.v, self.spin = np.zeros(3), np.zeros(3), np.zeros(3)
        self.mode, self.xy, self.vxy = "roll", np.zeros(2), np.zeros(2)  # xy in the face frame when rolling
        self.events = []  # (t, kind, p, v_in, v_out, paddle_c)

    def put(self, T, xy, vxy):
        self.mode, self.xy, self.vxy = "roll", np.array(xy, float), np.array(vxy, float)
        self._from_face(T, None)

    def _from_face(self, T, Tp):
        R, c = T[:3, :3], T[:3, 3]
        loc = np.array([self.xy[0], self.xy[1], BALL_R])
        self.p = c + R @ loc
        if Tp is not None:
            vpt = (R @ loc + c - (Tp[:3, :3] @ loc + Tp[:3, 3])) / PHYS
            self.v = vpt + R[:, :2] @ self.vxy

    def step(self, t, T, Tp, Tpp, g_vec):
        """One physics step. T, Tp, Tpp: the face pose now, one step ago, two steps ago. Returns a cause if lost."""
        w = self.w
        if self.mode == "roll":
            R, c = T[:3, :3], T[:3, 3]
            loc = np.array([self.xy[0], self.xy[1], 0.0])
            P0, P1, P2 = c + R @ loc, Tp[:3, 3] + Tp[:3, :3] @ loc, Tpp[:3, 3] + Tpp[:3, :3] @ loc
            a_pt = (P0 - 2 * P1 + P2) / PHYS ** 2  # acceleration of the face where the ball sits
            n = R[:, 2]
            normal = float((a_pt - g_vec) @ n)  # the push the face must give per unit mass
            if normal < 0:  # the face falls away faster than the ball can: it flies
                self.mode = "fly"
                v_face = (P0 - P1) / PHYS
                self.v = v_face + R @ np.r_[self.vxy, 0.0]
                self.p = c + R @ np.r_[self.xy, BALL_R]
                self.spin = R @ np.r_[-self.vxy[1], self.vxy[0], 0.0] / BALL_R
                self.events.append((t, "leave", self.p.copy(), np.zeros(3), self.v.copy(), c.copy()))
                return None
            tang = R.T @ (g_vec - a_pt)
            acc = 0.6 * tang[:2]  # hollow ball rolling: 1 / (1 + 2/3)
            sp = float(np.hypot(*self.vxy))
            if sp > 1e-4:
                acc -= w["roll_res"] * normal * self.vxy / sp
            self.vxy = self.vxy + acc * PHYS
            self.xy = self.xy + self.vxy * PHYS
            self._from_face(T, Tp)
            if np.hypot(*self.xy) > BLADE_R:
                return "rolled off"
            return None
        # flight
        sp = float(np.linalg.norm(self.v))
        a = g_vec - w["drag"] * sp * self.v + w["magnus"] * core.cross3(self.spin, self.v)
        self.v = self.v + a * PHYS
        self.p = self.p + self.v * PHYS
        R, c = T[:3, :3], T[:3, 3]
        n = R[:, 2]
        rel = self.p - c
        h = float(rel @ n) - BALL_R
        off = rel - (rel @ n) * n
        if h < 0 and float(np.linalg.norm(off)) < BLADE_R:
            loc = R.T @ (self.p - BALL_R * n - c)
            v_face = (R @ loc + c - (Tp[:3, :3] @ loc + Tp[:3, 3])) / PHYS
            if float((self.v - v_face) @ n) < 0:
                # the face's normal is a little off at every bounce
                b = math.radians(w["bump_deg"])
                nb = n + self.rng.normal(0, b, 3)
                nb -= 0.0 * nb
                nb /= np.linalg.norm(nb)
                un = abs(float((self.v - v_face) @ n))
                e = max(0.3, w["e"] - w["e_speed"] * un)
                v_in = self.v.copy()
                self.v, self.spin = core.impact(self.v, self.spin, nb, v_face, e, w["mu"])
                if w.get("kick_v", 0) > 0:  # a sideways shove along the face (drawn only in worlds that have one)
                    k = self.rng.normal(0, w["kick_v"], 2)
                    self.v = self.v + R[:, 0] * k[0] + R[:, 1] * k[1]
                if "drift" in w:  # a steady push away from the robot (stage 5)
                    self.v = self.v + w["drift"]
                self.p = self.p - h * n
                self.events.append((t, "bounce", self.p.copy(), v_in, self.v.copy(), c.copy()))
                if float((self.v - v_face) @ n) < 0.06:  # too slow to leave: it lies on the face again
                    loc = R.T @ (self.p - c)
                    rv = R.T @ (self.v - v_face)
                    self.mode, self.xy, self.vxy = "roll", loc[:2], rv[:2]
                    self.events.append((t, "lie", self.p.copy(), v_in, self.v.copy(), c.copy()))
        if h < -0.03 and float(np.linalg.norm(off)) < BLADE_R:
            return "through the paddle"
        if self.p[2] < c[2] - 0.05:
            return "dropped"
        if float(np.linalg.norm(self.p[:2] - c[:2])) > 0.6:
            return "flew away"
        return None


ARRIVAL_ORDER = True  # frames reach the filter in the order they arrive (False: camera by camera, as before 2026-12-09)


def room_box(room) -> tuple:
    """(minus, plus) degrees per joint from a box written per joint as one number or as (minus, plus)."""
    lo = np.array([r[0] if np.ndim(r) else r for r in room], float)
    hi = np.array([r[1] if np.ndim(r) else r for r in room], float)
    return lo, hi


class Frames:
    """The camera: frames taken on a clock, delivered late, sometimes empty."""

    def __init__(self, cam_true: core.Camera, idx, fps, lat, px, rad_px, miss, rng, t0=0.0, trouble=None):
        self.cam, self.idx, self.dt, self.lat, self.px, self.rad, self.miss, self.rng = cam_true, idx, 1.0 / fps, lat, px, rad_px, miss, rng
        self.rad_scale = 1.0
        self.next_shot, self.queue, self.n = t0 + rng.uniform(0, self.dt), [], 0
        self.tr = trouble or {}
        self.gap_until, self.common_until = -1.0, -1.0  # common_until: set by the Sim for gaps both cameras share
        self.hist = deque(maxlen=400)  # ~4.7 s of frames at 85 fps
        self.count = [0, 0]  # frames without, with the ball

    def shoot(self, t, ball_p, paddle_T):
        if t + 1e-9 < self.next_shot:
            return
        self.next_shot += self.dt
        self.n += 1
        z = None
        tr = self.tr
        if tr.get("gap_rate", 0) > 0 and t > self.gap_until and self.rng.random() < tr["gap_rate"] * self.dt:
            self.gap_until = t + self.rng.uniform(*tr["gap_s"])
        lost = tr.get("blind", False) or t < self.gap_until or t < self.common_until
        # why this frame has no ball (same random draws, in the same order, as before the reasons were kept)
        if lost:
            why = "blind" if tr.get("blind", False) else "both lost" if t < self.common_until else "lost"
        elif not self.cam.sees(ball_p):
            why = "out of view"
        elif self.rng.random() < self.miss:
            why = "missed"
        elif self._hidden(ball_p, paddle_T):
            why = "behind paddle"
        else:
            why = "seen"
            z = self.cam.project(ball_p) + self.rng.normal(0, 1, 3) * [self.px, self.px, self.rad]
            z[2] *= self.rad_scale
        if not lost and tr.get("false_rate", 0) > 0 and self.rng.random() < tr["false_rate"]:
            d = self.rng.normal(0, 1, 3)
            wrong = np.asarray(ball_p) + d / np.linalg.norm(d) * self.rng.uniform(0.05, 0.30)
            if self.cam.sees(wrong):  # a wrong blob: an orange arm link, a reflection
                z = self.cam.project(wrong) + self.rng.normal(0, 1, 3) * [self.px, self.px, self.rad]
                why = "wrong blob"
        stamp = t + tr.get("stamp", 0.0) + (self.rng.normal(0, tr["stamp_jit"]) if tr.get("stamp_jit", 0) > 0 else 0.0)
        late = self.lat + (self.rng.uniform(0, tr["lat_jit"]) if tr.get("lat_jit", 0) > 0 else 0.0)
        if tr.get("late_p", 0) > 0 and self.rng.random() < tr["late_p"]:
            late += self.rng.uniform(*tr["late_s"])
        self.queue.append((t + late, stamp, self.idx, z, self.n))
        # for the live view's tracking panel: (taken, arrives, clock error, why); and counts for the whole try
        self.hist.append((t, t + late, stamp - t, why))
        self.count[why == "seen"] += 1

    def _hidden(self, p, T):
        """Behind the blade, seen from the camera."""
        c, n = T[:3, 3], T[:3, 2]
        d = p - self.cam.p
        den = float(d @ n)
        if abs(den) < 1e-9:
            return False
        s = float((c - self.cam.p) @ n) / den
        if not 0 < s < 1:
            return False
        hit = self.cam.p + s * d
        return float(np.linalg.norm(hit - c)) < BLADE_R and float((p - c) @ n) < -0.005

    def due(self, t):
        out = [q for q in self.queue if q[0] <= t + 1e-9]
        self.queue = [q for q in self.queue if q[0] > t + 1e-9]
        return out


def draw(world: World, rng) -> dict:
    """One try's true world."""
    s, u = world.scale, (lambda r, nom=None: widen(rng, r, world.scale, nom))
    w = {"e": u(world.e, core.E0), "e_speed": u(world.e_speed), "mu": u(world.mu, core.MU0), "bump_deg": u(world.bump_deg),
         "drag": u(world.drag, core.DRAG), "magnus": u(world.magnus), "roll_res": u(world.roll_res),
         "arm_delay": max(0.004, u(world.arm_delay, core.ARM_DELAY)), "arm_tau": max(0.005, u(world.arm_tau, core.ARM_TAU)),
         "vmax": math.radians(world.vmax_deg[1] - (world.vmax_deg[1] - world.vmax_deg[0]) * rng.random()),
         "acc": math.radians(u(world.acc_deg)), "track": math.radians(world.track_deg * s),
         "fps": rng.uniform(*world.fps), "cam_lat": max(0.005, u(world.cam_lat)), "px": u(world.px) * 1.0, "rad_px": u(world.rad_px),
         "miss": min(0.5, u(world.miss))}
    w["e"] = float(np.clip(w["e"], 0.4, 0.97))
    off = math.radians(world.level_deg * s) * math.sqrt(rng.random())
    az = rng.uniform(0, 2 * math.pi) if not world.level_away else rng.uniform(-math.pi / 4, math.pi / 4)
    w["g"] = G * np.array([math.sin(off) * math.cos(az), math.sin(off) * math.sin(az), -math.cos(off)])
    fa = rng.uniform(0, 2 * math.pi)
    w["face_err"] = math.radians(world.face_deg * s) * math.sqrt(rng.random()) * np.array([math.cos(fa), math.sin(fa)])
    w["cal_dp"] = rng.normal(0, 1, 3)
    w["cal_dp"] *= world.cal_mm * s * 1e-3 * rng.random() / max(np.linalg.norm(w["cal_dp"]), 1e-9)
    w["cal_dr"] = rng.normal(0, 1, 3)
    w["cal_dr"] *= math.radians(world.cal_deg * s) * rng.random() / max(np.linalg.norm(w["cal_dr"]), 1e-9)
    w["kick_v"] = world.kick_v * s
    if world.drift_v > 0:  # drawn only when set: older worlds keep their seeds
        da = rng.uniform(-math.pi / 6, math.pi / 6)
        w["drift"] = world.drift_v * s * rng.uniform(0.5, 1.0) * np.array([math.cos(da), math.sin(da), 0.0])
    return w


class Sim:
    """One try: the true world around a core.Bouncer. step_until_decision() runs ticks until the controller asks
    its network, the try ends, or time runs out."""

    ball_class = Ball  # fr3.bounce.measured has one closer to the recordings

    def __init__(self, world: World | None = None, seed=None, geo=None, cams_nominal=None, record=False, bouncer=None, clamp=None):
        self.world = world or World()
        self.Bouncer = bouncer or core.Bouncer  # a policy's own frozen copy of core.py, when one is evaluated
        self.rng = np.random.default_rng(seed)
        self.geo = geo or geometry(self.world.home_deg or BOUNCE_HOME_DEG)
        if cams_nominal is None and self.world.stereo:
            cams_nominal = real_cameras() if self.world.real_cams else [calibration_camera(), camera_b(self.geo.c_home)]
        self.cams_nom = cams_nominal or [calibration_camera()]
        self.record = record
        self.clamp = clamp  # fr3.bounce.clamp.Clamp: between the controller and the guard (the next policy's clamper)
        from fr3.comms.guard import shared
        self.guard = shared()  # the real client's keep-out guard: a target it would refuse ends the try ("guard")

    def reset(self, seed=None, brain=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r, W = self.rng, self.world
        self.w = w = draw(W, r)
        self.arm = Arm(self.geo.home, w["vmax"], w["acc"], w["arm_delay"], w["arm_tau"], w["track"], r)
        self.R_face = core.rotvec_to_R([w["face_err"][0], w["face_err"][1], 0.0])  # the real face vs the model
        self.T = self.Tp = self.Tpp = self.face(self.geo.home)
        self.ball = self.ball_class(w, r)
        a, rad = r.uniform(0, 2 * math.pi), W.start_r * math.sqrt(r.random())
        R = self.T[:3, :3]
        self.ball.put(self.T, (R.T[:2, :2] @ np.array([rad * math.cos(a), rad * math.sin(a)])) if False else [rad * math.cos(a), rad * math.sin(a)],
                      r.normal(0, W.start_v, 2))
        # the cameras as they really are: a little off from the calibration
        self.frames = []
        blind = int(r.integers(len(self.cams_nom))) if len(self.cams_nom) > 1 and W.blind_p > 0 and r.random() < W.blind_p else -1
        self.common_until = -1.0
        for i, c in enumerate(self.cams_nom):
            Rt = core.rotvec_to_R(w["cal_dr"]) @ c.R
            true = core.Camera(c.f, c.cx, c.cy, Rt, c.p + w["cal_dp"])
            tr = {"gap_rate": W.gap_rate, "gap_s": W.gap_s, "false_rate": W.false_rate, "lat_jit": W.lat_jit,
                  "late_p": W.late_p, "late_s": W.late_s,
                  "stamp": r.uniform(-1, 1) * W.stamp_ms * 1e-3, "stamp_jit": W.stamp_jit_ms * 1e-3, "blind": i == blind}
            self.frames.append(Frames(true, i, w["fps"], w["cam_lat"], w["px"], w["rad_px"], w["miss"], r, trouble=tr))
            if tuple(W.rad_scale) != (1.0, 1.0):  # drawn only when set, so older worlds keep their seeds
                self.frames[-1].rad_scale = float(np.random.default_rng((seed or 0) * 7 + i).uniform(*W.rad_scale))
        self.bot = self.Bouncer(self.geo, self.cams_nom, brain)
        if W.ctrl_lag is not None:
            self.bot.ref.delay, self.bot.ref.tau = (float(x) for x in W.ctrl_lag)
        self.t, self.cause, self.done = 0.0, "", False
        self.ticks = 0
        self.guard.begin(np.degrees(self.geo.home))
        if hasattr(self.Bouncer, "make_clamp"):  # Bounce 8 on: the policy brings its clamper (leadclamp.py) to any world
            self.geo.lock = 0
            if self.clamp is None:
                self.clamp = self.Bouncer.make_clamp(self.geo)
            self.bot.clamp = self.clamp
        if W.clamp:  # Bounce 7 worlds: base locked in the planner, the clamper after it (with soft walls at the room box)
            self.geo.lock = 0
            if self.clamp is None:
                from .clamp import Clamp
                kw = {} if W.clamp_amax_deg is None else {"amax_deg": W.clamp_amax_deg}
                self.clamp = Clamp(self.geo.home, walls=room_box(W.room_deg) if W.room_deg is not None else None, **kw)
        if self.clamp is not None:
            self.clamp.reset(self.geo.home)
        self.guard_why = ""
        jb = W.joint_bias_deg
        self.joint_bias = np.radians(r.uniform(-jb, jb, 6)) if jb > 0 else np.zeros(6)  # drawn only when set: old seeds kept
        self.stall_until, self.asked, self.sent, self.n_late = -1.0, self.geo.home.copy(), self.geo.home.copy(), 0
        self.shake, self.cv_prev = np.zeros(3), np.zeros(6)
        self.trace = [] if self.record else None
        self.max_joint_v = 0.0
        return self

    def face(self, q):
        """The real face at joints q: the model's, turned about its centre by the mount error."""
        T = self.geo.face_T(q)
        T[:3, :3] = self.R_face @ T[:3, :3]
        return T

    def tick(self):
        """10 ms: frames in, the controller decides a joint target, physics for five 2 ms steps."""
        b, t = self.bot, self.t
        W = self.world
        if (W.late_tick > 0 or W.stall_p > 0) and self._late(t):
            self.arm.command(self.sent)  # the controller is late: the streamer keeps going toward the last target
            self.n_late += 1
            self._physics()
            return
        # in the order they arrive, as the real runner's queue hands them over (camera A's batch then B's made ~60% of
        # B's frames look older than the filter and get dropped: on the rig it is ~1%, live runs 2026-12-06)
        due = [x for f in self.frames for x in f.due(t)]
        for _, shot, idx, z, n in (sorted(due, key=lambda x: x[0]) if ARRIVAL_ORDER else due):
            b.frame(shot, idx, z)
        q_meas = self.arm.q + (self.rng.normal(0, self.arm.jitter, 6) if self.arm.jitter else 0.0)  # encoders read with a little noise
        target = b.tick(t, q_meas + self.joint_bias)
        self.asked = np.array(target, float)
        if self.world.room_deg is not None:  # the real runner's box (fr3.comms Limits lo/hi)
            lo, hi = room_box(self.world.room_deg)
            target = np.clip(target, self.geo.home - np.radians(lo), self.geo.home + np.radians(hi))
        if self.clamp is not None:
            target = self.clamp(target)
        self.guard_why = self.guard.why(np.degrees(target))
        if self.guard_why:  # the real client refuses this target and the run stops (fr3/comms/guard.py)
            self.cause, self.done = "guard", True
            return
        self.sent = np.array(target, float)
        self.arm.command(target)
        self._physics()

    def _late(self, t) -> bool:
        """Does the controller miss this tick? (Bounce 7 worlds: the real loop's measured lateness.)"""
        W = self.world
        if t < self.stall_until:
            return True
        if W.stall_p > 0 and self.rng.random() < W.stall_p:
            self.stall_until = t + self.rng.uniform(*W.stall_s)
            return True
        return W.late_tick > 0 and self.rng.random() < W.late_tick

    def _physics(self):
        """Five 2 ms steps of the arm and the ball, then the tick's bookkeeping."""
        b = self.bot
        target = self.sent
        W = self.world
        if W.shake_mm > 0 or W.shake_floor_mm > 0:  # the cameras wobble with the table: slow, harder when the arm whips
            acc = float(np.abs(self.arm.cv - self.cv_prev).max()) / TICK / math.radians(1500.0)
            self.cv_prev = self.arm.cv.copy()
            sd = 1e-3 * (W.shake_floor_mm + W.shake_mm * min(acc, 1.5))
            self.shake = 0.7 * self.shake + math.sqrt(1 - 0.7 ** 2) * self.rng.normal(0, sd, 3)
        for _ in range(round(TICK / PHYS)):
            self.arm.step()
            self.Tpp, self.Tp = self.Tp, self.T
            self.T = self.face(self.arm.q)
            self.t += PHYS
            why = self.ball.step(self.t, self.T, self.Tp, self.Tpp, self.w["g"])
            if self.world.both_gap_rate > 0 and self.t > self.common_until and self.rng.random() < self.world.both_gap_rate * PHYS:
                self.common_until = self.t + self.rng.uniform(*self.world.gap_s)
                for f in self.frames:
                    f.common_until = self.common_until
            for f in self.frames:
                f.shoot(self.t, self.ball.p + self.shake, self.T)
            if why:
                self.cause, self.done = why, True
                break
        self.max_joint_v = max(self.max_joint_v, float(np.abs(self.arm.cv).max()))
        self.ticks += 1
        if self.record:
            est = b.est
            self.trace.append({"t": self.t, "q": self.arm.q.copy(), "ball": self.ball.p.copy(), "mode": self.ball.mode, "phase": b.phase,
                               "est": est.now(self.t)[:3].copy() if est.mode == "fly" else (est.x[:3].copy()),
                               "est_mode": est.mode, "plan": None if b.plan is None else (b.plan.t, b.plan.c.copy(), b.plan.n.copy(), b.plan.s),
                               "cmd": target.copy(), "n_bounce": b.n_bounce})
        if not self.done and self.t >= self.world.seconds - 1e-9:
            self.cause, self.done = "time", True

    def run_until_decision(self):
        while not self.done:
            self.tick()
            if self.bot.wants_decision:
                return True
        return False
