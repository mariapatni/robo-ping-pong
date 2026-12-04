"""One small interface, two arms: SimBackend now, RealBackend (stub) when the FR3 is wired up.

An experiment only ever calls connect / read_state / send_joint / wait_until / now / close and
reads `rate`, so the same code drives either.  Radians, seconds, N m throughout.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from fr3.sim import spec as S
from fr3.sim.build import FR3_XML, SCENE_XML
from fr3.sim.floor import Floor


@dataclass
class State:
    t: float
    q: np.ndarray  # rad
    qd: np.ndarray  # rad/s
    tau: np.ndarray  # N m at the joint


class Backend(ABC):
    kind = "?"
    rate: float  # Hz, fastest joint command the arm accepts

    def __init__(self):  # which limit was busy, counted per step; a real arm cannot tell us
        self.reset_saturation()

    def reset_saturation(self):
        self.saturated = {"velocity": 0, "acceleration": 0, "torque": 0, "steps": 0}

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def now(self) -> float: ...

    @abstractmethod
    def read_state(self) -> State: ...

    @abstractmethod
    def send_joint(self, q) -> None:
        """Queue one absolute joint target. Never blocks for the move."""

    @abstractmethod
    def wait_until(self, t: float) -> list[State]:
        """Let time run to t; return every state seen on the way (1 kHz in sim)."""

    def close(self) -> None: ...


@dataclass
class SimParams:
    """Everything between 'we sent a target' and 'the joint moved'. Labels say what is known."""

    latency: float = S.LATENCY  # real, fitted: send -> controller sees it
    cmd_period: float = S.SERVOJ_CMDT  # spec default cmdT; the controller ramps over this long
    interp: str = "linear"  # "linear": ramp to each target over cmd_period; "hold": jump to it
    filter_tau: float = S.SERVO_TAU  # real, fitted: the controller's first-order smoothing, s
    vmax: float = float(S.VMAX[0])  # spec
    amax: float = float(S.LOAD_CURVE_ACC)  # spec operating point (360 deg/s2), not a published maximum
    servo_hz: float = S.SERVO_HZ  # assumption
    torque_scale: float = 1.0  # times the assumed torque
    timestep: float = 0.001

    def but(self, **kw):
        return replace(self, **kw)

    def dict(self):
        return asdict(self)


def fhan(e, ed, r, h):
    """Discrete time-optimal tracking law: the acceleration (|a| <= r) that brings e, ed to zero."""
    d = r * h * h
    a0 = h * ed
    y = e + a0
    a1 = np.sqrt(d * (d + 8 * np.abs(y)))
    a2 = a0 + np.sign(y) * (a1 - d) / 2
    sy = (np.sign(y + d) - np.sign(y - d)) / 2
    a = (a0 + y - a2) * sy + a2
    sa = (np.sign(a + d) - np.sign(a - d)) / 2
    return -r * (a / d - np.sign(a)) * sa - r * np.sign(a)


class SimBackend(Backend):
    """MuJoCo FR3 behind a latency queue, ramp, filter, velocity/acceleration limiter and servo.

    Pipeline per 1 ms step:  queue(latency) -> ramp or hold(cmd_period) -> low-pass(filter_tau)
    -> limiter(vmax, amax) -> position actuator (2nd-order servo, no velocity feed-forward, torque
    clamped) -> rigid-body physics.  Gravity is compensated, as on the real arm with its payload set.
    """

    kind = "sim"

    def __init__(self, params: SimParams | None = None, scene: bool = False, q0=S.HOME):
        super().__init__()
        self.p = params or SimParams()
        self.q0 = np.array(q0, float)
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML if scene else FR3_XML))
        self.data = mujoco.MjData(self.model)
        self.rate = 1.0 / self.p.timestep
        m = self.model
        m.opt.timestep = self.p.timestep
        k = self.p.servo_hz / S.SERVO_HZ
        m.actuator_gainprm[:, 0] *= k * k
        m.actuator_biasprm[:, 1] *= k * k
        m.actuator_biasprm[:, 2] *= k
        m.actuator_forcerange *= self.p.torque_scale
        m.jnt_actfrcrange *= self.p.torque_scale
        self.face = m.site("paddle_face").id
        arm = {m.body(b).id for b in (*S.LINKS, "paddle")}
        self.floor = Floor(m, np.arange(6), m.body("base_link").id, arm)

    def connect(self):
        d = self.data
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, d, 0)
        else:
            mujoco.mj_resetData(self.model, d)
        d.qpos[:6] = self.q0
        d.ctrl[:6] = self.q0
        mujoco.mj_forward(self.model, d)
        self.queue: deque = deque()
        self.x, self.v = self.q0.copy(), np.zeros(6)  # limiter output
        self.f = self.q0.copy()  # filter state
        self.r0 = self.r1 = self.q0.copy()  # ramp ends
        self.rt = -1.0  # ramp start time
        self.step_n = 0
        self.reset_saturation()

    def now(self):
        return self.step_n * self.p.timestep

    def read_state(self):
        d = self.data
        return State(self.now(), d.qpos[:6].copy(), d.qvel[:6].copy(), d.qfrc_actuator[:6].copy())

    def send_joint(self, q):
        q = np.clip(np.asarray(q, float), S.SOFT_LOWER, S.SOFT_UPPER)
        self.queue.append((self.now() + self.p.latency, q))

    def paddle(self):
        return self.data.site_xpos[self.face].copy()

    def _reference(self, t):
        p = self.p
        while self.queue and self.queue[0][0] <= t + 1e-9:
            _, q = self.queue.popleft()
            self.r0 = self._ramp(t)
            self.r1, self.rt = q, t
        return self._ramp(t)

    def _ramp(self, t):
        if self.p.interp == "hold" or self.p.cmd_period <= self.p.timestep or self.rt < 0:
            return self.r1
        s = min(1.0, (t + self.p.timestep - self.rt) / self.p.cmd_period)
        return self.r0 + s * (self.r1 - self.r0)

    def step(self):
        p, h, d = self.p, self.p.timestep, self.data
        ref = self._reference(self.now())
        f_old = self.f
        self.f = ref if p.filter_tau <= 0 else f_old + (h / (p.filter_tau + h)) * (ref - f_old)
        vref = (self.f - f_old) / h
        # A ramp has a slope to follow; a held target is a jump, with none.
        vref = np.where(np.abs(vref) > p.vmax * 1.001, 0.0, vref) if p.interp == "linear" else np.zeros(6)
        a = fhan(self.x - self.f, self.v - vref, p.amax, h)
        v = np.clip(self.v + h * a, -p.vmax, p.vmax)
        sat = self.saturated
        sat["steps"] += 1
        sat["velocity"] += bool((np.abs(v) >= p.vmax * 0.999).any())
        sat["acceleration"] += bool((np.abs(a) >= p.amax * 0.98).any())
        x, held = self.floor.guard(self.x, self.x + h * v, h) if v.any() else (self.x, False)  # never into the table
        self.v = (x - self.x) / h if held else v
        self.x = x
        d.ctrl[:6] = np.clip(self.x, S.SOFT_LOWER, S.SOFT_UPPER)
        mujoco.mj_step(self.model, d)
        sat["torque"] += bool((np.abs(d.qfrc_actuator[:6]) >= 0.999 * self.model.jnt_actfrcrange[:6, 1]).any())
        self.step_n += 1

    def wait_until(self, t):
        log = []
        n = int(round(t / self.p.timestep))
        while self.step_n < n:
            self.step()
            log.append(self.read_state())
        return log


class RealBackend(Backend):
    """NOT IMPLEMENTED ON PURPOSE. No FR3 is connected; this is the recipe for when one is.

    FAIRINO SDK (https://github.com/FAIR-INNOVATION/fairino-python-sdk, docs
    https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonRobotMovement.html):

      connect     robot = fairino.Robot.RPC(ip); robot.RobotEnable(1); robot.Mode(0); MoveJ slowly to
                  HOME; robot.ServoMoveStart()
      send_joint  robot.ServoJ(joint_pos=deg, axisPos=[0]*4, cmdT=period, cmdType=1)  # 1 = UDP
                  The documented cmdT default is 8 ms. acc, vel, filterT and gain are 'temporarily
                  not open', so the arm does NOT smooth for us: send a trajectory, never a step.
                  Clip velocity and acceleration here first (fhan above), in DEGREES.
      read_state  the SDK's real-time state packet (joint position, velocity, torque); note its period
      wait_until  sleep to just before t, spin the rest, poll state
      close       robot.ServoMoveEnd()

    Before enabling: payload and paddle centre of mass set on the controller, e-stop in hand, speed
    caps low, soft limits matching spec.py. Measure latency by stepping j6 by 1 deg and timing the
    first motion in the state packet; that number replaces S.LATENCY.
    """

    kind = "real"

    def __init__(self, ip: str = "192.168.58.2", period: float = S.SERVOJ_CMDT):
        super().__init__()
        self.ip, self.period, self.rate = ip, period, 1.0 / period

    def _no(self, *a, **k):
        raise NotImplementedError("The real FR3 is not connected. See RealBackend's docstring.")

    connect = now = read_state = send_joint = wait_until = _no


def make(kind: str = "sim", params: SimParams | None = None, **kw) -> Backend:
    return SimBackend(params, **kw) if kind == "sim" else RealBackend(**kw)
