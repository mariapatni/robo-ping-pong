"""How far the paddle and the arm's outer links are above the table, for real arm angles.

    from hw.table_clearance import Clearance
    tc = Clearance()                 # the STag paddle, through the latest calibration
    tc.lowest_mm(q_arm)              # (mm above the table top, which body)
    tc.path_ok(q0, q1, min_mm=60)    # every point of the straight joint-space line

The arm's own guard (hw.so101.SimCheck) asks MuJoCo for contacts within a 10 mm margin and reads
the raw encoder angles as the sim's. That let the paddle come down to ~20 mm in the model, and
the model can be a few centimetres off the real arm (gravity sag, joint offsets) and the servos
overshoot on fast moves: on 2026-11-13 the paddle was being driven into the table. This measures
the real gap instead: the arm angles through the calibration's joint offsets and sag
(hw.ball_hover.ArmModel.to_sim), then the lowest corner of every moving geom's box (conservative)
above the table top. Use a margin of several centimetres.
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

MIN_MM = 60.0  # the default margin: model error + overshoot + the paddle's own flex


class Clearance:
    def __init__(self, paddle=None, calibrated: bool = True):
        from hw.so101 import SimCheck
        from sim.paddle import tagged_paddle

        w = SimCheck(paddle=paddle or tagged_paddle()).world
        self.w, self.M = w, w.model
        self.D = mujoco.MjData(self.M)
        self.table = mujoco.mj_name2id(self.M, mujoco.mjtObj.mjOBJ_GEOM, "table")
        name = lambda g: mujoco.mj_id2name(self.M, mujoco.mjtObj.mjOBJ_BODY, self.M.geom_bodyid[g])  # noqa: E731
        # Moving geoms beyond the shoulder (the shoulder turns in place on the base).
        self.geoms = [g for g in range(self.M.ngeom)
                      if self.M.body_weldid[self.M.geom_bodyid[g]] != 0 and self.M.geom_bodyid[g] != w.ball_body
                      and name(g) not in ("world", "base", "shoulder")]
        self.names = {g: name(g) for g in self.geoms}
        self.box = {g: np.array([self.M.geom_aabb[g][:3] + self.M.geom_aabb[g][3:] * np.array(s)
                                 for s in itertools.product([-1, 1], repeat=3)]) for g in self.geoms}
        self.model = None
        if calibrated:
            try:
                from hw.ball_hover import ArmModel, latest_cal, load_cal

                res, flip = load_cal(latest_cal())
                self.model = ArmModel(res, flip)
            except Exception:  # no calibration yet: raw angles, so keep a bigger margin
                self.model = None

    def lowest_mm(self, q_arm) -> tuple[float, str]:
        q = self.model.to_sim(np.asarray(q_arm, float)) if self.model is not None else np.asarray(q_arm, float)
        M, D = self.M, self.D
        D.qpos[:] = M.qpos0
        D.qpos[self.w.qpos_adr] = q
        mujoco.mj_kinematics(M, D)
        top = D.geom_xpos[self.table][2] + M.geom_size[self.table][2]
        best, who = np.inf, ""
        for g in self.geoms:
            z = (D.geom_xmat[g].reshape(3, 3) @ self.box[g].T)[2] + D.geom_xpos[g][2]
            if z.min() - top < best:
                best, who = z.min() - top, self.names[g]
        return 1000 * float(best), who

    def path_min_mm(self, q0, q1, n: int = 40) -> tuple[float, str]:
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        return min((self.lowest_mm(q0 + (q1 - q0) * s) for s in np.linspace(0, 1, n)), key=lambda r: r[0])

    def path_ok(self, q0, q1, min_mm: float = MIN_MM) -> bool:
        return self.path_min_mm(q0, q1)[0] >= min_mm
