"""The balance task in MuJoCo: the FR3, its paddle, and an orange ping pong ball.

One step is one beat. Every try draws its own world (World below), because the real arm's delay,
servos, table and camera are not measured yet.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import mujoco
import numpy as np

from fr3.sim import spec as S

from . import core, racket
from .ball import Ball, dress, set_mass

PHYS_DT, TICK = 0.002, 0.010  # s: physics, and how often the streamer moves its setpoint
VMAX = np.radians(40.0)  # the speed cap on each joint, written in the card
FLIGHT = 0.03  # m above the face: the ball has been thrown


@dataclass(frozen=True)
class World:
    """Ranges each try draws from. (low, high), or one-sigma where it says so."""
    arm_delay: tuple = (0.010, 0.100)  # s, command to motion. Unmeasured
    cam_delay: tuple = (0.010, 0.050)  # s, how old a picture is when the beat starts
    servo_hz: tuple = (8.0, 25.0)
    acc: tuple = (150.0, 800.0)  # deg/s^2, the streamer's limit
    level: float = np.radians(1.5)  # off level by up to this, after levelling the face by hand with a spirit level
    offset: float = 0.005  # m, the camera's constant error
    noise: float = 0.001  # m, one sigma per look
    miss: float = 0.02  # chance a look finds no ball
    friction: tuple = (0.3, 0.9)
    rolling: tuple = (0.0, 3e-4)  # m
    mass: tuple = (0.9, 1.1)  # of the ball, against 2.7 g
    tool: tuple = racket.MASS  # kg
    start_r: float = 0.030  # m from the centre
    start_v: float = 0.04  # m/s, one sigma each way
    push_every: float = 4.0  # s on average; 0 = never
    push_v: float = 0.06  # m/s, one sigma each way
    push_low: float | None = None  # if set, each try's push strength is drawn from push_low to push_v
    wobble: float = 0.0  # s, the arm's delay wanders this far either way during a try
    vmax: tuple = (40.0, 40.0)  # deg/s, the streamer's cap, one per try
    tell_err: float = 0.0  # s, how wrong the delay it is told may be
    tell_bias: float = 0.0  # s, added to that
    tell_as: float | None = None  # s, told this instead, for tests
    arm_tau: tuple = (0.0, 0.0)  # s, the controller's smoothing of each command (first order). The real
    # FR3 has about 45 ms on top of its delay (fr3-sim-servo-fitted); 0 keeps every older world as it was
    mount_deg: float = 0.0  # the racket turned this far about the flange from the CAD; home's j6 turns back by as much


# What Balance 2 practises in. See fr3/balance/NEXT.md for why.
LATE = World(arm_delay=(0.060, 0.300), wobble=0.030, cam_delay=(0.020, 0.080), miss=0.05, vmax=(20.0, 40.0), push_low=0.0, tell_err=0.060)
HIST2 = 12

# What Balance 3 practises in: the arm as measured and the racket as really bolted on (2026-12-05).
#   arm      15.5 ms delay + 45 ms smoothing, 20 Hz servo (fr3-sim-servo-fitted, recorded with the racket on); a margin each way
#   racket   turned -90 deg about the flange (fr3-holder-turned), so home is j6 +90 and the face sits as in the CAD
#   camera   one ELP 2 m away: pictures about 24 ms old on arrival plus finding; the paddle placed to 6-10 mm sideways
#            by the calibration (fr3-camera-calib-real), so a larger constant error and more noise than Balance 1
THREE = World(arm_delay=(0.010, 0.030), arm_tau=(0.030, 0.065), servo_hz=(15.0, 25.0), cam_delay=(0.020, 0.070),
              offset=0.010, noise=0.0015, miss=0.03, vmax=(20.0, 40.0), push_low=0.0, mount_deg=-90.0)


def setup(pid: str) -> tuple:
    """(world, looks remembered, is it told the delay) for a policy id."""
    if pid.startswith("fr3-balance3-"):
        return THREE, core.HIST, False
    return (LATE, HIST2, True) if pid.startswith("fr3-balance2-") else (World(), core.HIST, False)


def home_for(mount_deg: float = 0.0) -> np.ndarray:
    """Home with the racket turned `mount_deg` about the flange: j6 turns back by the same, so the face is where it was."""
    q = np.array(S.HOME, float)
    q[5] -= np.radians(mount_deg)
    return q


def model(mount_deg: float = 0.0):
    m, _ = racket.load()
    m.opt.timestep = PHYS_DT
    dress(m)
    if mount_deg:  # tool0 and the racket share a frame on wrist 3, so this is a turn about the flange axis
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "paddle")
        h = np.radians(mount_deg) / 2
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(h), 0, 0, np.sin(h)]), m.body_quat[b].copy())
        m.body_quat[b] = q
    return m


def face_in_flange(m) -> np.ndarray:
    """The paddle face's frame in the flange frame, from the model."""
    d = mujoco.MjData(m)
    d.qpos[:6] = S.HOME
    mujoco.mj_kinematics(m, d)
    T = np.eye(4)
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "paddle_face")
    T[:3, :3], T[:3, 3] = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    return np.linalg.inv(S.dh_fk(S.HOME)) @ T


def geometry(m) -> core.Geometry:
    return core.Geometry(S.DH_A, S.DH_D, S.DH_ALPHA, face_in_flange(m))


class Ramp:
    """The streamer's law (fr3/comms/client.py Limiter) for both wrist joints: speed and acceleration capped."""

    def __init__(self, q, acc, vmax=VMAX):
        self.q, self.v, self.acc, self.vmax = np.array(q, float), np.zeros(6), float(acc), float(vmax)

    def step(self, target, dt):
        d, b = target - self.q, 0.8 * self.acc
        s = np.sqrt((b * dt / 2) ** 2 + 2 * b * np.abs(d)) - b * dt / 2
        want = np.copysign(np.minimum(np.minimum(s, self.vmax), np.abs(d) / dt), d)
        self.v += np.clip(want - self.v, -self.acc * dt, self.acc * dt)
        self.q = self.q + self.v * dt
        return self.q


class BalanceEnv(gym.Env):
    def __init__(self, beat: float, world: World | None = None, seconds: float = 10.0, seed=None,
                 hist: int = core.HIST, tell: bool = False):
        self.beat, self.cfg, self.seconds = float(beat), world or World(), seconds
        self.hist, self.tell = hist, tell
        self._build(self.cfg.mount_deg)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (core.n_in(hist, tell),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (core.N_OUT,), np.float32)
        self.ticks = max(1, round(self.beat / TICK))
        self.sub = round(TICK / PHYS_DT)
        self.rng = np.random.default_rng(seed)
        self.on_tick = None  # called every tick, for filming

    def _build(self, mount_deg):
        """The model for a racket turned `mount_deg`. Rebuilt only when a world with another mount arrives."""
        self.mount, self.home = float(mount_deg), home_for(mount_deg)
        self.m, self._tool = model(mount_deg), {}
        self.d = mujoco.MjData(self.m)
        self.geo = geometry(self.m)
        m = self.m
        self.b = Ball(m)
        self.g_ball, self.s_face, self.r, self.R = self.b.geom, self.b.face, self.b.r, self.b.R
        self.ball_mass, self.kp, self.kv = m.body_mass[self.b.body], m.actuator_gainprm[:6, 0].copy(), -m.actuator_biasprm[:6, 2].copy()

    # -- a new world every try --

    def _draw(self):
        c, r, m = self.cfg, self.rng, self.m
        u = lambda p: r.uniform(*p)
        az, off = r.uniform(0, 2 * np.pi), c.level * np.sqrt(r.random())
        m.opt.gravity[:] = 9.81 * np.array([np.sin(off) * np.cos(az), np.sin(off) * np.sin(az), -np.cos(off)])
        m.geom_friction[self.g_ball] = [u(c.friction), 0.001, u(c.rolling)]
        b = self.b.body
        set_mass(m, b, self.ball_mass * u(c.mass), self.r)
        racket.set_mass(m, u(c.tool), self._tool)
        k = u(c.servo_hz) / S.SERVO_HZ
        m.actuator_gainprm[:6, 0], m.actuator_biasprm[:6, 1], m.actuator_biasprm[:6, 2] = self.kp * k * k, -self.kp * k * k, -self.kv * k
        self.arm_n, self.cam_n = round(u(c.arm_delay) / PHYS_DT), round(u(c.cam_delay) / PHYS_DT)
        self.off = np.r_[r.uniform(-1, 1, 2) * c.offset, 0.0]
        acc = u(c.acc)
        pick = lambda p: u(p) if p[1] > p[0] else p[0]  # a pinned range uses up no randomness: old worlds stay the same
        self.ramp = Ramp(self.home, np.radians(acc), np.radians(pick(c.vmax)))
        self.push_v = c.push_v if c.push_low is None else pick((c.push_low, c.push_v))
        told = self.arm_n * PHYS_DT + (r.uniform(-c.tell_err, c.tell_err) if c.tell_err else 0.0) + c.tell_bias
        self.told = float(c.tell_as if c.tell_as is not None else max(told, 0.0))
        self.tau = pick(c.arm_tau)  # last, so a pinned range changes no other draw

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.cfg.mount_deg != self.mount:
            self._build(self.cfg.mount_deg)
        self._draw()
        m, d, r, c = self.m, self.d, self.rng, self.cfg
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = d.ctrl[:6] = self.home
        mujoco.mj_forward(m, d)
        a, rad = r.uniform(0, 2 * np.pi), c.start_r * np.sqrt(r.random())
        self.b.put(d, [rad * np.cos(a), rad * np.sin(a)], r.normal(0, c.start_v, 2))
        n = 1 + max(self.arm_n, 1)
        self.smooth = self.home.copy()
        self.line = [self.home.copy()] * n  # commands on their way to the arm, one per physics step
        self.late, self.late_to, self.late_next, self.used = 0.0, 0.0, 0.0, 0  # the delay's wandering, in s
        self.seen_at = [self.b.at(self.d)] * (self.cam_n + 1)
        self.senses, self.goal, self.answer = core.Senses(self.beat, self.hist, self.tell), self.home.copy(), np.zeros(2)
        self.t, self.prev, self.cause, self.xy = 0.0, np.zeros(2), "", None
        self.next_push = self._when()
        return self._look(), {}

    def _wander(self):
        if self.t >= self.late_next:
            self.late_to, self.late_next = self.rng.uniform(-self.cfg.wobble, self.cfg.wobble), self.t + 0.5
        self.late += np.clip(self.late_to - self.late, -0.1 * TICK, 0.1 * TICK)

    def _when(self):
        return self.t + self.rng.exponential(self.cfg.push_every) if self.cfg.push_every else np.inf

    def _look(self):
        c, q = self.cfg, self.d.qpos[:6]
        if self.xy is None or self.rng.random() >= c.miss:
            p = self.seen_at[0] + self.off + self.rng.normal(0, c.noise, 3)
            self.xy = self.geo.on_face(p, q)[:2]
        return self.senses.look(self.xy, core.tilt_of(q, self.home), self.told).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        # What was decided from the last look takes effect now, at the start of this beat's motion;
        # `a` was decided from the look at the start of this beat, so it waits for the next one.
        self.goal = core.joints_for(self.answer * core.TILT, self.home)
        self.answer = a
        self.senses.say(a)
        m, d = self.m, self.d
        out = False
        for _ in range(self.ticks):
            cmd = self.ramp.step(self.goal, TICK)
            if self.cfg.wobble:
                self._wander()
            for _ in range(self.sub):
                self.line.append(cmd)
                if self.cfg.wobble:  # read the one sent `delay` ago; never one older than the last used
                    k = len(self.line) - 1 - max(1, self.arm_n + round(self.late / PHYS_DT))
                    self.used = min(max(self.used, k), len(self.line) - 1)
                    cmd_in = self.line[max(self.used, 0)]
                else:
                    cmd_in = self.line.pop(0)
                if self.tau > 0:
                    self.smooth = self.smooth + (PHYS_DT / (self.tau + PHYS_DT)) * (np.asarray(cmd_in) - self.smooth)
                    cmd_in = self.smooth
                d.ctrl[:6] = cmd_in
                mujoco.mj_step(m, d)
                self.seen_at.append(self.b.at(self.d))
                self.seen_at.pop(0)
            self.t += TICK
            if self.on_tick:
                self.on_tick()
            if self.t >= self.next_push:
                self.b.push(d, self.rng.normal(0, self.push_v, 2))
                self.next_push = self._when()
            x, y, up = self.b.on_face(d)
            off = float(np.hypot(x, y))
            if off > self.R or up < -0.01 or not np.isfinite(d.qpos).all():
                self.cause, out = "fell", True
                break
            if up > FLIGHT:
                self.cause, out = "thrown", True
                break
        da = a - self.prev
        self.prev = a
        v = float(np.linalg.norm(d.qvel[self.b.v:self.b.v + 2]))
        # Alive, near the middle, slow, and gentle. The pull grows all the way to the edge.
        rew = self.beat * (1.0 - 2.0 * (off / self.R) ** 2 - 0.5 * min(v / 0.15, 2.0) ** 2 - 0.25 * float(a @ a)) - 0.02 * float(da @ da)
        if out:
            rew -= 3.0
        trunc = not out and self.t >= self.seconds - 1e-9
        obs = self._look() if not out else np.zeros(core.n_in(self.hist, self.tell), np.float32)
        return obs, float(rew), out, trunc, {"t": self.t, "off": off, "cause": self.cause or ("kept" if trunc else "")}


def fixed(**kw) -> World:
    """A world with some ranges pinned, for tests."""
    return replace(World(), **kw)
