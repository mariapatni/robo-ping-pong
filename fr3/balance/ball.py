"""The ball in a MuJoCo model: what it is like, and where it is on the paddle."""

from __future__ import annotations

import mujoco
import numpy as np

ORANGE = (0.97, 0.45, 0.08, 1.0)
ROLLING = 1e-4  # m, a guess


def _id(m, kind, name) -> int:
    return mujoco.mj_name2id(m, kind, name)


def set_mass(m, body: int, kg: float, r: float):
    """A hollow ball's mass. MuJoCo moves a lone free ball with dof_M0, which editing the body leaves as it was."""
    m.body_mass[body], m.body_inertia[body] = kg, 2 / 3 * kg * r ** 2
    v = m.body_dofadr[body]
    m.dof_M0[v:v + 3], m.dof_M0[v + 3:v + 6] = kg, 2 / 3 * kg * r ** 2
    m.body_invweight0[body] = [1 / kg, 1 / (2 / 3 * kg * r ** 2)]
    m.dof_invweight0[v:v + 3], m.dof_invweight0[v + 3:v + 6] = m.body_invweight0[body]


def dress(m) -> bool:
    """An orange ball that is hollow, and may roll to a stop. False: the scene has no ball."""
    g = _id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    if g < 0:
        return False
    b = m.geom_bodyid[g]
    m.geom_matid[g] = -1
    m.geom_rgba[g] = ORANGE
    set_mass(m, b, m.body_mass[b], m.geom_size[g, 0])
    m.geom_condim[g] = 6
    m.geom_friction[g, 2] = ROLLING
    return True


class Ball:
    """Where the ball is on the paddle, and putting it there."""

    def __init__(self, m):
        O = mujoco.mjtObj
        self.m, self.geom, self.blade = m, _id(m, O.mjOBJ_GEOM, "ball"), _id(m, O.mjOBJ_GEOM, "paddle_blade")
        self.face, j = _id(m, O.mjOBJ_SITE, "paddle_face"), _id(m, O.mjOBJ_JOINT, "ball")
        if min(self.geom, self.blade, self.face, j) < 0:
            raise ValueError("the scene has no ball or no paddle face")
        self.body = int(m.geom_bodyid[self.geom])
        self.q, self.v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.r, self.R = float(m.geom_size[self.geom, 0]), float(m.geom_size[self.blade, 0])

    def at(self, d) -> np.ndarray:
        return d.qpos[self.q:self.q + 3].copy()

    def on_face(self, d) -> np.ndarray:
        """x, y in the face and the gap under the ball, exactly."""
        R = d.site_xmat[self.face].reshape(3, 3)
        return R.T @ (self.at(d) - d.site_xpos[self.face]) - [0, 0, self.r]

    def is_on(self, d, margin=0.0) -> bool:
        x, y, up = self.on_face(d)
        return bool(np.hypot(x, y) < self.R + margin and -0.01 < up < 0.05)

    def put(self, d, xy, v=(0.0, 0.0)):
        """On the face, at rest against it, rolling at v."""
        R = d.site_xmat[self.face].reshape(3, 3)
        d.qpos[self.q:self.q + 3] = d.site_xpos[self.face] + R @ [xy[0], xy[1], self.r + 0.0003]
        d.qpos[self.q + 3:self.q + 7] = [1, 0, 0, 0]
        d.qvel[self.v:self.v + 3] = R @ [v[0], v[1], 0]
        d.qvel[self.v + 3:self.v + 6] = R @ [-v[1] / self.r, v[0] / self.r, 0]
        mujoco.mj_forward(self.m, d)

    def push(self, d, v):
        d.qvel[self.v:self.v + 3] += d.site_xmat[self.face].reshape(3, 3) @ [v[0], v[1], 0]
