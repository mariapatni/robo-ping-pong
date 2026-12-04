"""Self-check of the FR3 model against published numbers.  python -m fr3.sim.check

Writes out/fr3/bench/model_check.json and prints one line per check.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from . import spec as S
from .build import FR3_XML, MODELS, SCENE_XML

OUT = Path(__file__).resolve().parents[2] / "out" / "fr3" / "bench" / "model_check.json"


def load(path=SCENE_XML):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return m, d


def fk_error_mm(n=2000, seed=0):
    """Largest flange position error (mm) and rotation error (deg), model vs the manual's DH."""
    m, d = load(FR3_XML)
    rng = np.random.default_rng(seed)
    worst, worst_r = 0.0, 0.0
    sid = m.site(S.TOOL).id
    for _ in range(n):
        q = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        T = S.dh_fk(q)
        worst = max(worst, 1e3 * np.linalg.norm(T[:3, 3] - d.site_xpos[sid]))
        R = T[:3, :3].T @ d.site_xmat[sid].reshape(3, 3)
        worst_r = max(worst_r, np.rad2deg(np.linalg.norm(R - np.eye(3)) / np.sqrt(2)))
    return worst, worst_r


def _bias_model(tool_mass: float, offset: float = 0.0):
    """The arm with a point mass on the flange instead of the paddle, gravity compensation off."""
    m, d = load(FR3_XML)
    m.body_gravcomp[:] = 0
    p = m.body("paddle").id
    m.body_mass[p] = tool_mass
    m.body_ipos[p] = [0, 0, offset]
    m.body_inertia[p] = [1e-6] * 3
    mujoco.mj_setConst(m, d)
    return m, d


def gravity_torque(tool_mass, n=20000, seed=1, offset=0.0):
    """Worst static holding torque per joint over random poses, N m."""
    m, d = _bias_model(tool_mass, offset)
    rng = np.random.default_rng(seed)
    worst = np.zeros(6)
    for _ in range(n):
        d.qpos[:6] = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        worst = np.maximum(worst, np.abs(d.qfrc_bias[:6]))
    return worst


def torque_floor(n=20000, seed=2, acc=S.LOAD_CURVE_ACC, tool_mass=S.PAYLOAD_KG):
    """Worst torque to accelerate one joint at `acc` while holding the rated load, at rest."""
    m, d = _bias_model(tool_mass)
    rng = np.random.default_rng(seed)
    worst = np.zeros(6)
    M = np.zeros((6, 6))
    for _ in range(n):
        d.qpos[:6] = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_fullM(m, d, M)
        worst = np.maximum(worst, np.abs(d.qfrc_bias[:6]) + np.diag(M) * acc)
    return worst


def braking_evidence(n=20000, seed=4):
    """What the published stopping distances imply.  Distance includes reaction time, so a floor."""
    m, d = _bias_model(S.PAYLOAD_KG)
    rng = np.random.default_rng(seed)
    M, big = np.zeros((6, 6)), np.zeros(6)
    for _ in range(n):
        d.qpos[:6] = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fullM(m, d, M)
        big = np.maximum(big, np.diag(M))
    from .build import reference_inertia
    tau = big * S.STOP_DECEL
    return dict(decel_deg_s2=np.rad2deg(S.STOP_DECEL).round(0).tolist(), label="spec stopping distance, v^2/2d",
                inertia_torque_nm=tau.round(1).tolist(),
                same_torque_at_home_deg_s2=np.rad2deg(tau / reference_inertia()).round(0).tolist(),
                note="full stretch, 180 deg/s, max payload (3 kg used here); torques include the assumed rotor inertia, "
                     "leave out gravity; a brake may help on the real arm", url=S.LOAD_URL)


def com_inside_mesh():
    """Distance (mm) of each published centre of mass outside its mesh's bounding box; 0 = inside.
    Second number: the same for the URDF's own (unconverted) centre of mass."""
    from .build import link_inertia
    res = {}
    for i, l in enumerate(S.LINKS):
        b = (MODELS / "meshes" / f"{l}.stl").read_bytes()
        n = int.from_bytes(b[80:84], "little")
        v = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"]
        lo, hi = v.reshape(-1, 3).min(0), v.reshape(-1, 3).max(0)
        out = lambda c: float(1e3 * np.linalg.norm(np.maximum(0, np.maximum(lo - c, c - hi))))
        res[l] = [round(out(link_inertia(i)[0]), 2), round(out(S.COM_DH[i]), 2)]
    return res


def collision_fit_mm():
    """How far the visual mesh sticks out of the collision primitives, per link (max, 95th pct)."""
    from .build import COL
    res = {}
    for l, prims in COL.items():
        b = (MODELS / "meshes" / f"{l}.stl").read_bytes()
        n = int.from_bytes(b[80:84], "little")
        v = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].reshape(-1, 3)
        best = np.full(len(v), np.inf)
        for r, a, c in prims:
            a, c = np.array(a), np.array(c)
            L = np.linalg.norm(c - a)
            u = (c - a) / L
            s = (v - a) @ u
            if r < 0:
                dist = np.linalg.norm(v - (a + np.clip(s, 0, L)[:, None] * u), axis=1) + r
            else:
                rad = np.linalg.norm(v - (a + s[:, None] * u), axis=1) - r
                ax = np.maximum(-s, s - L)
                dist = np.where((rad > 0) & (ax > 0), np.hypot(rad, ax), np.maximum(rad, ax))
            best = np.minimum(best, dist)
        res[l] = [round(1e3 * float(max(best.max(), 0)), 1), round(1e3 * float(max(np.percentile(best, 95), 0)), 1)]
    return res


def stability(seconds=10.0):
    """Hold home: joint drift, ball drift, worst |qacc| after settling, contacts among robot geoms."""
    m, d = load()
    ball = d.body("ball").xpos.copy()
    robot_contacts = 0
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            names = {m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)}
            robot_contacts += names != {"ball", "table"}
    return dict(joint_drift_deg=float(np.rad2deg(np.abs(d.qpos[:6] - S.HOME).max())),
                ball_drift_mm=float(1e3 * np.linalg.norm(d.body("ball").xpos - ball)),
                max_qvel=float(np.abs(d.qvel).max()), robot_contact_steps=int(robot_contacts),
                finite=bool(np.isfinite(d.qpos).all()))


def self_collision_fraction(n=4000, seed=3):
    m, d = load()
    rng = np.random.default_rng(seed)
    return float(np.mean([_hits(m, d, rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)) for _ in range(n)]))


def _hits(m, d, q):
    d.qpos[:6] = q
    mujoco.mj_fwdPosition(m, d)
    return any(c.dist < 0 for c in d.contact[:d.ncon])


def realtime_factor(steps=5000):
    import time
    m, d = load()
    t = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(m, d)
    return steps * m.opt.timestep / (time.perf_counter() - t)


def run():
    m, d = load()
    mm, deg = fk_error_mm()
    arm = float(S.MASS.sum() + S.BASE_MASS)
    tri = int(m.mesh_facenum.sum())
    floor = torque_floor()
    out = dict(
        fk=dict(max_mm=mm, max_deg=deg, label="model vs spec DH", url=S.MANUAL_URL),
        reach_mm=dict(model=1e3 * float(-S.DH_A[1] - S.DH_A[2] + S.DH_D[4]), spec=1e3 * S.REACH_M),
        mass_kg=dict(model_arm=arm, spec=S.WEIGHT_KG, missing=S.WEIGHT_KG - arm,
                     note="spec says about 15 kg; the gap is probably base internals and cable"),
        gravity_torque_nm=dict(with_paddle=gravity_torque(S.PADDLE_MASS, offset=.1).round(2).tolist(),
                               with_3kg=gravity_torque(S.PAYLOAD_KG).round(2).tolist(), label="model"),
        torque_floor_nm=dict(value=floor.round(1).tolist(), label="model from spec 3 kg at 360 deg/s2",
                             url=S.LOAD_URL, note="includes the assumed rotor inertia"),
        braking_evidence=braking_evidence(),
        torque_assumed_nm=S.TORQUE.tolist(), torque_urdf_nm=S.URDF_TORQUE.tolist(),
        initial_contacts=int(d.ncon), stability_10s=stability(), com_outside_mesh_mm=com_inside_mesh(),
        collision_fit_mm_max_p95=collision_fit_mm(), random_pose_collision_fraction=self_collision_fraction(),
        visual_triangles=tri, realtime_factor=realtime_factor())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:28s} {v}")
