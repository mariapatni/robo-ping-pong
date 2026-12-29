"""The hard floor: no part of the arm or the paddle may go below FLOOR_M above the table.

The floor is a flat plane at that height over the base's mounting face, everywhere, also past the
table's edge. `Floor.lowest(q)` is the lowest point of the moving collision shapes; `Floor.guard`
takes the largest part of a commanded step that keeps them above it, braking on the way down. Commands go through it, so the
arm stops above the table instead of being caught by a contact with it.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import spec as S

SLOW_S = 0.25  # s; a shape h above the floor may come down at most at h / SLOW_S


class Floor:
    def __init__(self, m: mujoco.MjModel, qadr, base: int, bodies, height: float = S.FLOOR_M):
        self.m, self.qadr, self.base, self.height = m, np.asarray(qadr), int(base), float(height)
        self.d = mujoco.MjData(m)
        self.g = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(bodies)
                           and (m.geom_contype[g] or m.geom_conaffinity[g])], int)
        self.size, self.type = m.geom_size[self.g], m.geom_type[self.g]

    def heights_in(self, d) -> np.ndarray:
        """Lowest point of each collision shape above the mounting face, from the geom poses in `d`."""
        G = mujoco.mjtGeom
        up, at = d.xmat[self.base].reshape(3, 3)[:, 2], d.xpos[self.base]
        z = (d.geom_xpos[self.g] - at) @ up
        a = np.abs(np.einsum("i,nij->nj", up, d.geom_xmat[self.g].reshape(-1, 3, 3)))  # how upright each geom axis is
        r, h = self.size[:, 0], self.size[:, 1]
        return z - np.select(
            [self.type == G.mjGEOM_SPHERE, self.type == G.mjGEOM_CAPSULE, self.type == G.mjGEOM_CYLINDER, self.type == G.mjGEOM_BOX],
            [r, r + h * a[:, 2], h * a[:, 2] + r * np.sqrt(np.clip(1 - a[:, 2] ** 2, 0, None)), (a * self.size).sum(1)],
            self.m.geom_rbound[self.g])

    def heights(self, q) -> np.ndarray:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.heights_in(self.d)

    def lowest_in(self, d) -> float:
        return float(self.heights_in(d).min()) if len(self.g) else np.inf

    def lowest(self, q) -> float:
        return float(self.heights(q).min()) if len(self.g) else np.inf

    def free(self, path, dt: float) -> bool:
        """Would `guard` leave this whole path, one pose every dt, alone?"""
        if not len(self.g):
            return True
        z = np.array([self.heights(q) for q in path]) - self.height
        return bool((z[1:] >= np.where(z[:-1] > 0, z[:-1] * np.exp(-dt / SLOW_S), z[:-1]) - 1e-9).all())

    def guard(self, q0, q1, dt: float):
        """(where to go instead of q1, was anything held back).

        Each shape may use up only the share dt / SLOW_S of its height over the floor, so it slows down
        on the way and has stopped by the time it gets there; a motor cannot stop dead. What is already
        below the floor may only rise.
        """
        if not len(self.g) or np.array_equal(q0, q1):
            return q1, False
        z0 = self.heights(q0)
        bound = np.where(z0 > self.height, self.height + (z0 - self.height) * np.exp(-dt / SLOW_S), z0) - 1e-9
        if (self.heights(q1) >= bound).all():
            return q1, False

        def part(q, step):
            """As much of `step` as the bound allows."""
            z = self.heights(q)
            t = 1.0
            for _ in range(6):
                end = self.heights(q + t * step)
                if (end >= bound).all():
                    return q + t * step
                drop, room = z - end, np.maximum(z - bound, 0)
                over = drop > room
                t *= 0.98 * float((room[over] / drop[over]).min())
            return q
        step = np.asarray(q1, float) - q0
        q = part(np.array(q0, float), step)  # first all joints together: the same way, slower
        for i in range(len(q)):  # then whatever single joints can still do: it slides along the floor
            one = np.zeros(len(q))
            one[i] = q1[i] - q[i]
            if one[i]:
                q = part(q, one)
        return q, True
