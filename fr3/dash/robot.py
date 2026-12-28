"""The arm as the dashboard sees it: a MuJoCo model with six joints, a base and
a flange, and the limiter every command passes through.

Reads whatever scene it is given: the six joints are found by name
(j1..j6, joint_1...), the flange by site or body name, the rest pose from a
keyframe. Falls back to sensible guesses rather than failing.
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np

from fr3.sim.floor import Floor
from fr3.sim.spec import FLOOR_TRIP_M

PLAN_SPARE = 0.005  # plans stay this much above the floor, so the limiter never has to bend one


def _name(m, kind, i) -> str:
    return mujoco.mj_id2name(m, kind, i) or ""


class Arm:
    def __init__(self, xml: Path | str, from_string: bool = False):
        self.m = mujoco.MjModel.from_xml_string(xml) if from_string else mujoco.MjModel.from_xml_path(str(xml))
        self.xml = None if from_string else Path(xml).resolve()
        m = self.m
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        named = {}
        for j in hinges:
            g = re.search(r"(?:^|[_/\-])(?:j|joint)[_\-]?([1-6])(?:$|_)", _name(m, mujoco.mjtObj.mjOBJ_JOINT, j).lower())
            if g:
                named.setdefault(int(g.group(1)), j)
        self.joints = [named[i] for i in range(1, 7)] if len(named) == 6 else hinges[:6]
        if len(self.joints) < 6:
            raise ValueError("the scene has fewer than six hinge joints")
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joints])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.joints])
        lim = np.array([m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi) for j in self.joints])
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        self.act = self._actuators()
        self.base = int(m.body_parentid[m.jnt_bodyid[self.joints[0]]])
        self.flange = self._flange()
        self.root = self._arm_bodies()
        self.floor = Floor(m, self.qadr, self.base, self.root)
        self.ignore_ball = False  # a policy that plays with the ball may touch it
        self.ball_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self.home = self._home()
        self.margin, self.near_ok = 0.0, set()
        self.data = self.fresh()
        self.home_tool = self.flange_T(self.data)[:3, 3].copy()
        # Contacts present at rest are part of the scene, not a crash.
        self.rest_contacts = self._contacts(self.data)

    def _actuators(self):
        """One position servo per joint, or None: then the joints are set directly."""
        m, out = self.m, []
        for j in self.joints:
            a = [i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                 and m.actuator_trnid[i, 0] == j and m.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_AFFINE
                 and m.actuator_biasprm[i, 1] < 0]
            out.append(a[0] if a else -1)
        return np.array(out) if min(out) >= 0 else None

    def _flange(self):
        m = self.m
        for pat in (r"flange", r"attachment", r"tool0|tcp|\bee\b|end_effector", r"paddle"):
            for s in range(m.nsite):
                if re.search(pat, _name(m, mujoco.mjtObj.mjOBJ_SITE, s).lower()):
                    return ("site", s)
        return ("body", int(m.jnt_bodyid[self.joints[5]]))

    def _arm_bodies(self) -> set:
        m, keep = self.m, set()
        first = m.jnt_bodyid[self.joints[0]]
        for b in range(m.nbody):
            p = b
            while p > 0:
                if p == first:
                    keep.add(b)
                    break
                p = m.body_parentid[p]
        return keep

    def _home(self):
        m = self.m
        for k in range(m.nkey):
            if re.search("home|ready|rest", _name(m, mujoco.mjtObj.mjOBJ_KEY, k).lower()) or m.nkey == 1:
                return np.array(m.key_qpos[k][self.qadr])
        want = np.radians([0, -90, 90, -90, -90, 0])  # the usual ready pose for this kind of arm
        return np.clip(want, self.lo + 0.02, self.hi - 0.02)

    def mount_for(self, dep: dict) -> "Arm":
        """Take a policy's racket mount: deploy.mount_deg turns the racket about the flange (it is bolted on turned,
        fr3-holder-turned) and deploy.home_deg is its home. A card without them puts the scene's racket and home back."""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "paddle")
        if not hasattr(self, "_scene_mount"):
            self._scene_mount = (self.home.copy(), None if b < 0 else self.m.body_quat[b].copy())
        home0, quat0 = self._scene_mount
        deg = float(dep.get("mount_deg") or 0.0)
        if b >= 0 and quat0 is not None:
            h, q = np.radians(deg) / 2, np.zeros(4)
            mujoco.mju_mulQuat(q, np.array([np.cos(h), 0, 0, np.sin(h)]), quat0)
            self.m.body_quat[b] = q
        self.home = np.radians(dep["home_deg"]) if dep.get("home_deg") else home0.copy()
        d = self.fresh()
        self.home_tool = self.flange_T(d)[:3, 3].copy()
        return self

    def fresh(self) -> mujoco.MjData:
        d = mujoco.MjData(self.m)
        for k in range(self.m.nkey):
            if re.search("home|ready|rest", _name(self.m, mujoco.mjtObj.mjOBJ_KEY, k).lower()) or self.m.nkey == 1:
                mujoco.mj_resetDataKeyframe(self.m, d, k)
                break
        d.qpos[self.qadr] = self.home
        d.qvel[:] = 0
        if self.act is not None:
            d.ctrl[self.act] = self.home
        mujoco.mj_forward(self.m, d)
        return d

    def q(self, d=None):
        return np.array((self.data if d is None else d).qpos[self.qadr])

    def qd(self, d=None):
        return np.array((self.data if d is None else d).qvel[self.dadr])

    def command(self, d, q):
        if self.act is not None:
            d.ctrl[self.act] = q
        else:
            d.qpos[self.qadr] = q
            d.qvel[self.dadr] = 0

    def advance(self, d, seconds: float, q_cmd):
        n = max(1, round(seconds / self.m.opt.timestep))
        for _ in range(n):
            self.command(d, q_cmd)
            mujoco.mj_step(self.m, d)

    def base_T(self, d) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = d.xmat[self.base].reshape(3, 3)
        T[:3, 3] = d.xpos[self.base]
        return T

    def flange_T(self, d) -> np.ndarray:
        """Flange in the base frame, from the joint angles in `d`."""
        kind, i = self.flange
        W = np.eye(4)
        W[:3, :3] = (d.site_xmat if kind == "site" else d.xmat)[i].reshape(3, 3)
        W[:3, 3] = (d.site_xpos if kind == "site" else d.xpos)[i]
        return np.linalg.inv(self.base_T(d)) @ W

    def fk(self, d, q) -> np.ndarray:
        """Put scratch data `d` at `q` (forward kinematics and collisions, no dynamics)."""
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_camlight(self.m, d)
        return self.flange_T(d)

    def _contacts(self, d) -> set:
        out = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if (b1 in self.root) or (b2 in self.root):
                pair = (min(b1, b2), max(b1, b2))
                if c.dist < (-0.0005 if pair in self.near_ok else max(self.margin, 0) or -0.0005):
                    out.add(pair)
        return out

    def keep_away(self, metres: float):
        """For planning: count anything this close as touching, except links that always are."""
        for g in range(self.m.ngeom):
            if int(self.m.geom_bodyid[g]) in self.root:
                self.m.geom_margin[g] = self.m.geom_gap[g] = metres  # seen as a contact, never pushed on
        d = self.fresh()
        self.near_ok = set()
        self.margin = metres
        self.near_ok = self._contacts(d)
        self.rest_contacts = self._contacts(d)
        return self

    def touching(self, d) -> set:
        """Arm contacts that were not there at rest."""
        new = self._contacts(d) - self.rest_contacts
        return {p for p in new if self.ball_body not in p} if self.ignore_ball and self.ball_body >= 0 else new

    def too_low(self, d) -> bool:
        """The arm itself, not just its command, has come nearly down to the table."""
        return self.floor.lowest_in(d) < FLOOR_TRIP_M

    def clear(self, d, q) -> bool:
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        if self.floor.lowest_in(d) < self.floor.height + PLAN_SPARE:
            return False
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        return not self.touching(d)

    def camera(self, name: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, name)


class Limiter:
    """The last thing between a policy and the arm: joint limits, a speed cap,
    the hard floor above the table, and a hold when the policy fails. Nothing skips it."""

    def __init__(self, arm: Arm, max_deg_s: float, q0, margin_deg: float = 1.0):
        self.lo = arm.lo + np.radians(margin_deg)
        self.hi = arm.hi - np.radians(margin_deg)
        self.v = np.radians(float(max_deg_s))
        self.q = np.clip(np.array(q0, float), arm.lo, arm.hi)
        self.fault = ""
        self.floor, self.held = arm.floor, False  # held: the floor held part of the last step back

    def step(self, want, dt: float):
        want = np.asarray(want, float)
        if want.shape != (6,) or not np.isfinite(want).all():
            self.fault = "the policy sent something that is not six numbers"
            return self.q
        want = np.clip(want, self.lo, self.hi)
        self.q, self.held = self.floor.guard(self.q, self.q + np.clip(want - self.q, -self.v * dt, self.v * dt), dt)
        return self.q
