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
    level_deg: float = 1.0  # the paddle at home is off level by up to this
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
    miss: tuple = (0.01, 0.06)
    cal_mm: float = 6.0  # the camera's place is off by up to this
    cal_deg: float = 0.3  # and its aim by up to this
    stereo: bool = False  # a second camera at a right angle (Camera B), for comparison only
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


class Frames:
    """The camera: frames taken on a clock, delivered late, sometimes empty."""

    def __init__(self, cam_true: core.Camera, idx, fps, lat, px, rad_px, miss, rng, t0=0.0):
        self.cam, self.idx, self.dt, self.lat, self.px, self.rad, self.miss, self.rng = cam_true, idx, 1.0 / fps, lat, px, rad_px, miss, rng
        self.next_shot, self.queue, self.n = t0 + rng.uniform(0, self.dt), [], 0

    def shoot(self, t, ball_p, paddle_T):
        if t + 1e-9 < self.next_shot:
            return
        self.next_shot += self.dt
        self.n += 1
        z = None
        if self.cam.sees(ball_p) and self.rng.random() >= self.miss and not self._hidden(ball_p, paddle_T):
            z = self.cam.project(ball_p) + self.rng.normal(0, 1, 3) * [self.px, self.px, self.rad]
        self.queue.append((t + self.lat, t, self.idx, z, self.n))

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
    az = rng.uniform(0, 2 * math.pi)
    w["g"] = G * np.array([math.sin(off) * math.cos(az), math.sin(off) * math.sin(az), -math.cos(off)])
    w["cal_dp"] = rng.normal(0, 1, 3)
    w["cal_dp"] *= world.cal_mm * s * 1e-3 * rng.random() / max(np.linalg.norm(w["cal_dp"]), 1e-9)
    w["cal_dr"] = rng.normal(0, 1, 3)
    w["cal_dr"] *= math.radians(world.cal_deg * s) * rng.random() / max(np.linalg.norm(w["cal_dr"]), 1e-9)
    return w


class Sim:
    """One try: the true world around a core.Bouncer. step_until_decision() runs ticks until the controller asks
    its network, the try ends, or time runs out."""

    def __init__(self, world: World | None = None, seed=None, geo=None, cams_nominal=None, record=False, bouncer=None):
        self.world = world or World()
        self.Bouncer = bouncer or core.Bouncer  # a policy's own frozen copy of core.py, when one is evaluated
        self.rng = np.random.default_rng(seed)
        self.geo = geo or geometry()
        self.cams_nom = cams_nominal or ([calibration_camera(), camera_b(self.geo.c_home)] if self.world.stereo else [calibration_camera()])
        self.record = record

    def reset(self, seed=None, brain=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        r, W = self.rng, self.world
        self.w = w = draw(W, r)
        self.arm = Arm(self.geo.home, w["vmax"], w["acc"], w["arm_delay"], w["arm_tau"], w["track"], r)
        self.T = self.Tp = self.Tpp = self.geo.face_T(self.geo.home)
        self.ball = Ball(w, r)
        a, rad = r.uniform(0, 2 * math.pi), W.start_r * math.sqrt(r.random())
        R = self.T[:3, :3]
        self.ball.put(self.T, (R.T[:2, :2] @ np.array([rad * math.cos(a), rad * math.sin(a)])) if False else [rad * math.cos(a), rad * math.sin(a)],
                      r.normal(0, W.start_v, 2))
        # the cameras as they really are: a little off from the calibration
        self.frames = []
        for i, c in enumerate(self.cams_nom):
            Rt = core.rotvec_to_R(w["cal_dr"]) @ c.R
            true = core.Camera(c.f, c.cx, c.cy, Rt, c.p + w["cal_dp"])
            self.frames.append(Frames(true, i, w["fps"], w["cam_lat"], w["px"], w["rad_px"], w["miss"], r))
        self.bot = self.Bouncer(self.geo, self.cams_nom, brain)
        self.t, self.cause, self.done = 0.0, "", False
        self.ticks = 0
        self.trace = [] if self.record else None
        self.max_joint_v = 0.0
        return self

    def tick(self):
        """10 ms: frames in, the controller decides a joint target, physics for five 2 ms steps."""
        b, t = self.bot, self.t
        for f in self.frames:
            for _, shot, idx, z, n in f.due(t):
                b.frame(shot, idx, z)
        q_meas = self.arm.q + (self.rng.normal(0, self.arm.jitter, 6) if self.arm.jitter else 0.0)  # encoders read with a little noise
        target = b.tick(t, q_meas)
        self.arm.command(target)
        for _ in range(round(TICK / PHYS)):
            self.arm.step()
            self.Tpp, self.Tp = self.Tp, self.T
            self.T = self.geo.face_T(self.arm.q)
            self.t += PHYS
            why = self.ball.step(self.t, self.T, self.Tp, self.Tpp, self.w["g"])
            for f in self.frames:
                f.shoot(self.t, self.ball.p, self.T)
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
