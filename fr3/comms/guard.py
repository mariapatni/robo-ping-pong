"""The keep-out guard: no joint target may put the arm or racket into itself, the table, or near the table top.

Every point `Client` streams to the arm is checked here first, together with the path the arm would take to brake
from it. A point that fails is never sent: the client brakes along the last path that passed, and if even a braking
point fails it stops the controller (StopMotion). The bounce sim uses the same check, so a policy that would trip it
fails its try in training and in every gate.

Why (2026-12-09 19:53, real arm, fr3-bounce5): the controller lost the ball, asked for a paddle 0.66 m out, its joint
solver diverged to targets of thousands of degrees, and the client clamped each joint to its own limits only. Every
joint ran to its limit at once; at that pose the upper arm meets wrist 2 (this model: 3.3 mm overlap) and the arm hit
itself. Joint limits one at a time say nothing about where the links are; this does.

The model is fr3/sim/models/scene.xml with the racket turned the way it is bolted on (cams.calibrate.turn_racket):
links, racket and holder as collision shapes, the round table top and its legs. Rules:
  - any two shapes, one on the arm, at least MARGIN apart (pairs MuJoCo ignores: neighbouring links);
  - pairs closer than MARGIN at a home pose we run from may come to NEAR, never touch;
  - no part of the arm or racket lower than FLOOR_M above the table top, anywhere (also past the table's edge);
  - joints inside the arm's limits;
  - what is already inside its limit where a run starts (the arm left there by a crash) may only get better.
This is software on a laptop: the e-stop stays the safety function. It is what makes a wild target harmless.
"""

from __future__ import annotations

import copy
import math
import threading
from pathlib import Path

import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "sim" / "models" / "scene.xml"  # always the real FR3 scene, never a test's
MARGIN = 0.010  # m between any arm shape and anything else
NEAR = 0.003  # m: pairs a home pose already brings inside MARGIN (bounce home: upper arm 9 mm over the base)
FLOOR_M = 0.03  # m above the table top (sim/spec.FLOOR_M)
SEGMENT_STEP_DEG = 1.0  # a jump between two points is checked at least this finely
LIMIT_SPARE_DEG = 1.0  # inside the model's joint limits by this much
HOMES_DEG = (
    (0.0, -110.0, -115.0, 45.0, 90.0, 90.0),  # balance home (fr3-balance3-50ms, bounce 5)
    (0.0, -140.0, -80.0, 40.0, 90.0, 90.0),  # bounce home (fr3/bounce/sim.BOUNCE_HOME_DEG; a test keeps them equal)
)


class GuardError(RuntimeError):
    pass


class Guard:
    def __init__(self, margin: float = MARGIN, near: float = NEAR, floor_m: float = FLOOR_M):
        import mujoco

        from fr3.cams.calibrate import turn_racket
        from fr3.dash.robot import Arm

        self._mj = mujoco
        arm = Arm(SCENE)
        turn_racket(arm.m)
        m = self.m = arm.m
        self.arm, self.margin, self.near, self.floor_m = arm, float(margin), float(near), float(floor_m)
        self.root = set(arm.root)
        self._ft = np.zeros(6)
        ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.skip = {ball} if ball >= 0 else set()
        for g in range(m.ngeom):  # contacts are reported this far out; no dynamics are ever run on this model
            if int(m.geom_bodyid[g]) in self.root:
                m.geom_margin[g] = m.geom_gap[g] = self.margin + 0.005
        # every pair of shapes that can touch (one on the arm), measured exactly with mj_geomDistance: MuJoCo's contact
        # search does not report a capsule-cylinder pair inside its margin (upper arm - wrist 2 showed up only at 4.4 mm,
        # true distance 27 -> 9 -> 4 mm; found 2026-12-13), so the old contact-based 10 mm rule had a blind spot
        ex = set()
        for sig in m.exclude_signature[: m.nexclude]:
            ex |= {(int(sig) >> 16, int(sig) & 0xFFFF), (int(sig) & 0xFFFF, int(sig) >> 16)}
        par, fp = m.body_parentid, not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        gp = []
        for i in range(m.ngeom):
            for j in range(i + 1, m.ngeom):
                b1, b2 = int(m.geom_bodyid[i]), int(m.geom_bodyid[j])
                if b1 == b2 or not (b1 in self.root or b2 in self.root) or {b1, b2} & self.skip or (b1, b2) in ex:
                    continue
                if not ((m.geom_contype[i] & m.geom_conaffinity[j]) or (m.geom_contype[j] & m.geom_conaffinity[i])):
                    continue
                if fp and ((int(par[b1]) == b2 and b2 != 0) or (int(par[b2]) == b1 and b1 != 0)):
                    continue
                gp.append((i, j, min(b1, b2), max(b1, b2)))
        self._gp = np.array(gp, int).reshape(-1, 4)
        self._rb = np.where(m.geom_rbound > 0, m.geom_rbound, np.inf)  # 0 = a plane: unbounded, always measured
        self._local = threading.local()  # each thread its own MjData: the stream thread and the policy check at once
        self.lo = np.degrees(arm.lo) + LIMIT_SPARE_DEG
        self.hi = np.degrees(arm.hi) - LIMIT_SPARE_DEG
        self.limit = {}  # pair -> least distance allowed, where it is not `margin`
        self.floor_now = self.floor_m
        for h in HOMES_DEG:
            for p, dist in self.pairs(h).items():
                if dist < self.margin:
                    self.limit[p] = min(self.limit.get(p, self.margin), self.near)
        self._limit0, self._lo0, self._hi0, self.checks = dict(self.limit), self.lo.copy(), self.hi.copy(), 0

    @property
    def d(self):
        d = getattr(self._local, "d", None)
        if d is None:
            d = self._local.d = self._mj.MjData(self.m)
        return d

    def fork(self) -> "Guard":
        """A guard of its own (limits loosened by begin() stay its own) on the same read-only model."""
        g = copy.copy(self)
        g._local, g.limit, g.lo, g.hi, g.floor_now = threading.local(), dict(self._limit0), self._lo0.copy(), self._hi0.copy(), self.floor_m
        return g

    def name(self, b: int) -> str:
        return self._mj.mj_id2name(self.m, self._mj.mjtObj.mjOBJ_BODY, b) or str(b)

    def _pose(self, q_deg) -> None:
        d = self.d
        d.qpos[self.arm.qadr] = np.radians(np.asarray(q_deg, float))
        self._mj.mj_kinematics(self.m, d)

    def pairs(self, q_deg) -> dict:
        """{(body, body): least distance in m} for every pair with an arm shape within margin + 5 mm, measured exactly."""
        self._pose(q_deg)
        m, d, out, gp = self.m, self.d, {}, self._gp
        reach = self.margin + 0.005
        if not len(gp):
            return out
        x = d.geom_xpos
        rb = self._rb
        near = np.linalg.norm(x[gp[:, 0]] - x[gp[:, 1]], axis=1) - rb[gp[:, 0]] - rb[gp[:, 1]] < reach
        ft = self._ft
        for i, j, b1, b2 in gp[near]:
            dist = self._mj.mj_geomDistance(m, d, int(i), int(j), reach, ft)
            if dist < reach:
                p = (int(b1), int(b2))
                out[p] = min(out.get(p, np.inf), float(dist))
        return out

    def lowest(self) -> float:
        """Lowest point of the arm and racket above the table top, at the last pose checked."""
        return self.arm.floor.lowest_in(self.d)

    def why(self, q_deg) -> str:
        """'' if the arm may stand at q (degrees); else what is wrong there."""
        self.checks += 1
        q = np.asarray(q_deg, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            return "not six finite joint angles"
        out = [j + 1 for j in range(6) if not self.lo[j] <= q[j] <= self.hi[j]]
        if out:
            return f"joint {out[0]} at {q[out[0] - 1]:.1f} deg is outside its limits"
        for p, dist in self.pairs(q).items():
            if dist < self.limit.get(p, self.margin):
                a, b = (self.name(x) for x in p)
                return f"{a} and {b} {dist * 1e3:.1f} mm apart (at least {self.limit.get(p, self.margin) * 1e3:.0f})"
        low = self.lowest()
        if low < self.floor_now:
            return f"arm or racket {low * 1e3:.0f} mm above the table top (at least {self.floor_now * 1e3:.0f})"
        return ""

    def begin(self, q_deg) -> list[str]:
        """The arm stands at q where a run starts. Anything already inside its limit there (the arm may have been left
        there by a crash) may only get better: pairs only apart, joints only back in. Returns what was loosened."""
        self.limit, self.floor_now = dict(self._limit0), self.floor_m
        self.lo, self.hi = self._lo0.copy(), self._hi0.copy()
        loose = []
        q = np.asarray(q_deg, float)
        for j in range(6):  # a joint past its limit may only come back in
            if q[j] < self.lo[j] or q[j] > self.hi[j]:
                self.lo[j], self.hi[j] = min(self.lo[j], q[j] - 0.05), max(self.hi[j], q[j] + 0.05)
                loose.append(f"joint {j + 1} at {q[j]:.1f} deg")
        for p, dist in self.pairs(q_deg).items():
            if dist < self.limit.get(p, self.margin):
                self.limit[p] = dist - 0.0005
                loose.append(f"{self.name(p[0])}-{self.name(p[1])} {dist * 1e3:.1f} mm")
        low = self.lowest()
        if low < self.floor_now:
            self.floor_now = low - 0.0005
            loose.append(f"table {low * 1e3:.0f} mm")
        return loose

    def segment_why(self, q0, q1) -> str:
        """'' if every pose on the straight joint path from q0 to q1 passes (checked SEGMENT_STEP_DEG apart)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if not (np.isfinite(q0).all() and np.isfinite(q1).all()):
            return "not six finite joint angles"
        n = max(1, int(math.ceil(np.abs(q1 - q0).max() / SEGMENT_STEP_DEG)))
        for s in np.linspace(1.0 / n, 1.0, n):
            w = self.why(q0 + (q1 - q0) * s)
            if w:
                return w
        return ""

    def path_why(self, q_prev, points) -> str:
        """'' if the joint path q_prev -> points[0] -> points[1] ... passes, every pose SEGMENT_STEP_DEG apart."""
        prev = q_prev
        for p in points:
            w = self.segment_why(prev, p)
            if w:
                return w
            prev = p
        return ""


_SHARED: Guard | None = None


_LOCK = threading.Lock()


def shared() -> Guard:
    """A guard of its own on the one model this process loads (~0.2 s); safe from any thread."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = Guard()
    return _SHARED.fork()
