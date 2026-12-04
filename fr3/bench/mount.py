"""Will the coffee table tip?  What the arm does to its own base, and what the bolts feel.

    python -m fr3.bench.mount

The wrench at the base comes from the rigid-body model (inverse dynamics, then checked against the
simulated force sensor in the base). The table is a rigid body on four feet that may tip about the line
between two neighbouring feet. Nothing here tests the wood, the legs or the floor.
"""

from __future__ import annotations

import argparse
from itertools import product

import mujoco
import numpy as np

from fr3.sim import spec as S
from fr3.sim.build import FR3_XML, SCENE_XML

from . import plot
from .backend import SimBackend, SimParams
from .common import stream, trapezoid, write
from .goto import HEADROOM, TARGETS

G = 9.81
TABLE_MASS = [15.0, 25.0, 40.0]  # kg, assumption
FOOT_R = [0.30, 0.36, 0.40]  # m, leg circle, assumption (0.38 in the scene, read from the photo)
ACCS = [360.0, 1000.0]
BOLT_HOLES = np.deg2rad([0, 90, 180, 270])
SIDEWAYS = np.deg2rad([[0.0, -170, 0, -10, 90, 0], [90, -170, 0, -10, 90, 0], [0, -150, -30, 0, 90, 0],
                       [45, -20, -20, -50, 90, 0]])  # arm out flat, for the simulated moves


class Base:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(FR3_XML))
        self.d = mujoco.MjData(self.m)
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    def wrench(self, q, qd=None, qdd=None):
        """Force and moment the arm puts ON the table at the base centre (world axes), weight included."""
        d, m = self.d, self.m
        d.qpos[:6], d.qvel[:6], d.qacc[:6] = q, 0 if qd is None else qd, 0 if qdd is None else qdd
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_comVel(m, d)
        # Newton-Euler over every moving link: m (a - g) and its moment. The base does not move, and
        # MuJoCo reports no acceleration (not even gravity) for welded bodies, so its weight is added.
        F = np.array([0, 0, S.BASE_MASS * G])
        T = np.cross(S.BASE_COM, F)
        acc = np.zeros(6)
        mujoco.mj_rnePostConstraint(m, d)
        for b in range(1, m.nbody):
            if m.body_weldid[b] == 0:
                continue
            mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_BODY, b, acc, 0)  # classical, minus gravity
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
            f = m.body_mass[b] * acc[3:]
            R = d.ximat[b].reshape(3, 3)
            I = R @ np.diag(m.body_inertia[b]) @ R.T
            w = vel[:3]
            F += f
            T += np.cross(d.xipos[b], f) + I @ acc[:3] + np.cross(w, I @ w)
        return -F, -T


def tip_load(F, M, height=S.TABLE_HEIGHT):
    """(overturning moment about the floor point under the table centre, downward push)."""
    f = np.atleast_2d(F)
    t = np.atleast_2d(M) + np.cross(np.array([0, 0, height]), f)
    return np.linalg.norm(t[:, :2], axis=1), -f[:, 2]


def tip_ratio(F, M, mass, foot_r, legs=4):
    """Overturning over holding, any table yaw. 1 = a foot lifts."""
    over, down = tip_load(F, M)
    return over / ((mass * G + down) * foot_r * np.cos(np.pi / legs))


def bolt_load(F, M, holes=BOLT_HOLES, n=72):
    """Worst bolt pull (N): the base pivots on its rim and bolts pull in proportion to distance."""
    f, m = np.asarray(F, float), np.asarray(M, float)
    R, r, worst = S.BASE_RADIUS, S.BOLT_CIRCLE_RADIUS, 0.0
    mag = np.linalg.norm(m[:2])
    for a in np.linspace(0, 2 * np.pi, n, endpoint=False):  # which way it leans relative to the holes
        d = R + r * np.cos(holes - a)
        need = mag + f[2] * R  # f[2] < 0 presses down and helps
        worst = max(worst, max(0.0, need) * d.max() / (d ** 2).sum())
    shear = np.linalg.norm(f[:2]) / len(holes) + abs(m[2]) / (len(holes) * r)
    return worst, shear


def basis(base, q, dirs):
    """Gravity wrench, linear map from joint acceleration, and velocity wrench per unit (rad/s)^2 direction."""
    g = np.concatenate(base.wrench(q))
    lin = np.array([np.concatenate(base.wrench(q, qdd=e)) - g for e in np.eye(6)])
    vel = np.array([np.concatenate(base.wrench(q, qd=u)) - g for u in dirs])
    return g, lin, vel


def poses(n, seed=0):
    """Random poses that touch neither table nor floor, half of them reaching out low and sideways."""
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[6:9] = [0, 0, 5]
    rng, out = np.random.default_rng(seed), []
    face = m.site("paddle_face").id
    while len(out) < n:
        q = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        d.qpos[:6] = q
        mujoco.mj_fwdPosition(m, d)
        if any(c.dist < 0 for c in d.contact[:d.ncon]):
            continue
        if len(out) % 2 and np.linalg.norm(d.site_xpos[face][:2]) < 0.6:
            continue
        out.append(q)
    return np.array(out)


def search(n=700):
    base = Base()
    Q = poses(n)
    single = np.eye(6)
    allj = np.array([s for s in product([-1, 1], repeat=6) if s[0] > 0], float)  # +- handled by sign of the accel
    dirs = np.vstack([single, allj])
    G_, L, V = [], [], []
    for q in Q:
        g, lin, vel = basis(base, q, dirs)
        G_.append(g), L.append(lin), V.append(vel)
    return Q, dirs, np.array(G_), np.array(L), np.array(V)


def worst_case(sr, acc, moving, which, masses=TABLE_MASS, feet=FOOT_R):
    """Largest wrench over poses, directions and signs. `acc`: rad/s2, scalar or per joint."""
    Q, dirs, g, L, V = sr
    sel = slice(0, 6) if which == "one joint" else slice(6, None)
    D = dirs[sel]
    A = np.einsum("pjw,dj->pdw", L, D * acc)  # pose x dir x wrench
    W = []
    for sgn in (-1, 1):
        w = g[:, None, :] + sgn * A
        if moving:
            w = w + V[:, sel] * S.VMAX[0] ** 2
        W.append(w.reshape(-1, 6))
    W = np.vstack(W)
    F, M = W[:, :3], W[:, 3:]
    over, down = tip_load(F, M)
    k = int(np.argmax(np.linalg.norm(M[:, :2], axis=1)))
    ten, sh = bolt_load(F[k], M[k])
    slide = float((np.linalg.norm(F[:, :2], axis=1) / (25.0 * G + down)).max())
    ten3, _ = bolt_load(F[k], M[k], BOLT_HOLES[:3])
    return dict(tilt_moment_nm=float(np.linalg.norm(M[:, :2], axis=1).max()), side_force_n=float(np.linalg.norm(F[:, :2], axis=1).max()),
                vertical_force_n=[float(down.min()), float(down.max())], twist_moment_nm=float(np.abs(M[:, 2]).max()),
                overturning_at_floor_nm=float(over.max()), bolt_pull_4_n=ten, bolt_pull_3_n=ten3, bolt_shear_n=sh,
                friction_needed_25kg=slide,
                tip_ratio={f"{m:g} kg, {r:.2f} m": float(tip_ratio(F, M, m, r).max()) for m in masses for r in feet})


def tipping_acc(sr, which, moving, mass, foot_r):
    """Smallest acceleration (deg/s2) that lifts a foot in the worst pose; None above 6000."""
    Q, dirs, g, L, V = sr
    sel = slice(0, 6) if which == "one joint" else slice(6, None)
    A = np.einsum("pjw,dj->pdw", L, dirs[sel])
    base = g[:, None, :] + (V[:, sel] * S.VMAX[0] ** 2 if moving else 0)
    base = np.broadcast_to(base, A.shape)

    def tips(a):
        for s in (-1, 1):
            w = (base + s * a * A).reshape(-1, 6)
            if tip_ratio(w[:, :3], w[:, 3:], mass, foot_r).max() >= 1:
                return True
        return False

    if tips(0.0):
        return 0.0
    lo, hi = 0.0, np.deg2rad(6000.0)
    if not tips(hi):
        return None
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if tips(mid) else (mid, hi)
    return float(np.rad2deg(hi))


def sensor_wrench(b):
    """The simulated force/torque sensor in the base, as a push ON the table, at the base centre."""
    d, m = b.data, b.model
    adr = lambda n: m.sensor_adr[m.sensor(n).id]
    R = d.site_xmat[m.site("base_mount").id].reshape(3, 3)
    s = d.sensordata
    f, t = s[adr("mount_force"):adr("mount_force") + 3], s[adr("mount_torque"):adr("mount_torque") + 3]
    return -R @ f, -R @ t


def simulated(acc_deg):
    """Peaks over the goto moves from home and the same moves from flat, sideways poses."""
    A = np.deg2rad(acc_deg)
    peak = dict(tilt=0.0, side=0.0, over=0.0, down=[1e9, -1e9])
    ratio = {(m, r): 0.0 for m in TABLE_MASS for r in FOOT_R}
    ten = 0.0
    for start in [S.HOME, *SIDEWAYS]:
        b = SimBackend(SimParams(amax=HEADROOM * A), q0=start)
        for name, off in TARGETS:
            q1 = np.clip(start + np.deg2rad(np.array(off, float)), S.SOFT_LOWER, S.SOFT_UPPER)
            b.connect()
            T, f = trapezoid(start, q1, S.VMAX[0], A)
            W = []
            orig = b.step

            def step():
                orig()
                W.append(np.concatenate(sensor_wrench(b)))

            b.step = step
            stream(b, f, T, S.SERVOJ_CMDT, 0.2)
            b.step = orig
            W = np.array(W)
            F, M = W[:, :3], W[:, 3:]
            over, down = tip_load(F, M)
            tm = np.linalg.norm(M[:, :2], axis=1)
            k = int(tm.argmax())
            ten = max(ten, bolt_load(F[k], M[k])[0])
            peak["tilt"], peak["side"] = max(peak["tilt"], tm.max()), max(peak["side"], np.linalg.norm(F[:, :2], axis=1).max())
            peak["over"] = max(peak["over"], over.max())
            peak["down"] = [min(peak["down"][0], down.min()), max(peak["down"][1], down.max())]
            for m, r in ratio:
                ratio[m, r] = max(ratio[m, r], float(tip_ratio(F, M, m, r).max()))
    return dict(tilt_moment_nm=peak["tilt"], side_force_n=peak["side"], vertical_force_n=peak["down"],
                overturning_at_floor_nm=peak["over"], bolt_pull_4_n=ten,
                tip_ratio={f"{m:g} kg, {r:.2f} m": v for (m, r), v in ratio.items()})


def sensor_check(seed=5):
    """Inverse-dynamics wrench against the simulated sensor on one accelerating move, worst difference."""
    b, base = SimBackend(SimParams(amax=20.0)), Base()
    b.connect()
    b.send_joint(S.HOME + np.deg2rad([30, 20, 20, -20, 15, 20]))
    worst = 0.0
    for _ in range(300):
        b.step()
        mujoco.mj_forward(b.model, b.data)
        F, M = base.wrench(b.data.qpos[:6], b.data.qvel[:6], b.data.qacc[:6])
        f, t = sensor_wrench(b)
        worst = max(worst, np.abs(F - f).max(), np.abs(M - t).max())
    return float(worst)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=int, default=1500)
    a = ap.parse_args(argv)
    sr = search(a.poses)
    stop = S.STOP_DECEL
    cases = {"holding still": worst_case(sr, 0.0, False, "one joint")}
    for acc in ACCS:
        for which in ("one joint", "all joints"):
            cases[f"{which}, {acc:.0f} deg/s2 from rest"] = worst_case(sr, np.deg2rad(acc), False, which)
            cases[f"{which}, {acc:.0f} deg/s2 while at 180 deg/s"] = worst_case(sr, np.deg2rad(acc), True, which)
    cases["one joint, published safety stop from 180 deg/s"] = worst_case(sr, stop, True, "one joint")
    cases["all joints, published safety stop from 180 deg/s"] = worst_case(sr, stop, True, "all joints")
    sims = {f"{acc:.0f}": simulated(acc) for acc in ACCS}
    tip = {f"{which}, {'at 180 deg/s' if mv else 'from rest'}": {
        f"{m:g} kg, {r:.2f} m": tipping_acc(sr, which, mv, m, r) for m in TABLE_MASS for r in FOOT_R}
        for which in ("one joint", "all joints") for mv in (False, True)}
    mid = "25 kg, 0.36 m"
    say = lambda v: "does not tip below 6000" if v is None else f"{v:.0f}"
    one, allj = tip["one joint, from rest"][mid], tip["all joints, from rest"][mid]
    moved = tip["one joint, at 180 deg/s"][mid]
    swing = "All six joints at 180°/s together tip every table tried. " if all(
        v == 0.0 for v in tip["all joints, at 180 deg/s"].values()) else ""
    s = dict(title="Will the table tip?", question="At what acceleration does the coffee table tip?",
             answer=f"With a 25 kg table on a 36 cm leg circle (guesses), the worst pose tips it at {say(one)}°/s² moving one joint, "
                    f"{say(allj)} moving all six, and {say(moved)} when braking one joint from 180°/s. "
                    f"{swing}Clamp or weigh down the table before anything fast.",
             cases=cases, simulated_goto=sims, tipping_acceleration_deg_s2=tip, sensor_vs_model_max_diff=sensor_check(),
             table=dict(height_m=S.TABLE_HEIGHT, feet=4, tip_line="between two neighbouring feet, so 0.71 x the leg circle",
                        label="assumption from photo"),
             bolts=dict(circle_mm=110, count=4, spec="4 x M6 8.8 at 10 N m", url=S.LOAD_URL,
                        model="base pivots on its rim, worst direction; 3-bolt case is one bolt not clamping",
                        m6_8p8_preload_at_10nm_n=10.0 / (0.2 * 0.006), preload_note="T = 0.2 F d, assumption"),
             poses=a.poses, worst_poses_note="worst over random poses clear of table and floor, half reaching beyond 0.6 m; "
             "all-joints is the worst sign combination at once",
             label="model (masses and geometry from spec) with assumed table and accelerations",
             caveat="Rigid table, level floor, no rocking build-up: a real table rocks and walks before it tips. "
                    "Wood, screws into wood, legs and their joints are not checked.")
    png = write("mount", s)
    labels = [f"{m:g} kg, {r * 100:.0f} cm" for m in TABLE_MASS for r in FOOT_R]
    keys = [f"{m:g} kg, {r:.2f} m" for m in TABLE_MASS for r in FOOT_R]
    cap = 2400.0
    get = lambda k: [cap if tip[k][x] is None else min(cap, tip[k][x]) for x in keys]
    plot.rows(png, "How hard the arm may accelerate before the table tips",
              "Worst pose, table mass and leg-circle radius. Simulated; 2400 means 2400 or more.", labels,
              [("All six joints from rest", plot.COLORS[0], get("all joints, from rest")),
               ("One joint from rest", plot.COLORS[1], get("one joint, from rest")),
               ("Braking one joint from 180°/s", plot.COLORS[2], get("one joint, at 180 deg/s"))],
              "Joint acceleration that lifts a foot, °/s²", xmax=2450, left=130, xticks=[0, 360, 1000, 1500, 2000],
              note="360 = manual's operating point (spec). Table mass, leg circle and 42 cm height are guesses. 0 = already tips at 180°/s.")
    return s


if __name__ == "__main__":
    main()
