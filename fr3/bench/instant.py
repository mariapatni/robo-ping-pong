"""If we had instant motor commands, how fast could the arm move, and how far from that are we?

    python -m fr3.bench.instant

Minimum time along a path is found by forward/backward integration of the rigid-body model
(the standard time-optimal path parametrisation): torque limits on all six joints at once, and
optionally joint speed, joint acceleration and paddle speed limits.  No delay and no servo.
The same moves are then run through the simulated ServoJ pipeline.
"""

from __future__ import annotations

import argparse
from itertools import product

import mujoco
import numpy as np

from fr3.sim import spec as S
from fr3.sim.build import FR3_XML, SCENE_XML

from . import plot
from .backend import SimParams, make
from .common import stream, trapezoid, write

# direction of the 90 deg test swing per joint, chosen to stay inside the soft limits from home
DIRS = [1, 1, 1, -1, -1, 1]
MOVES_DEG = [1.0, 5.0, 20.0, 90.0]
TORQUES = {"0.75x": 0.75 * S.TORQUE, "1x": S.TORQUE, "1.5x": 1.5 * S.TORQUE, "URDF 150/28": S.URDF_TORQUE}
HEADROOM = 1.5


class Arm:
    def __init__(self, armature=1.0, scene=False):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE_XML if scene else FR3_XML))
        self.m.body_gravcomp[:] = 0
        self.m.dof_armature[:6] *= armature
        self.d = mujoco.MjData(self.m)
        if scene:
            mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
        self.site = self.m.site("paddle_face").id
        self.M = np.zeros((self.m.nv, self.m.nv))

    def dyn(self, q, qp):
        """M, gravity, and velocity torque for joint velocity qp."""
        d = self.d
        d.qpos[:6], d.qvel[:6] = q, 0
        mujoco.mj_fwdPosition(self.m, d)
        mujoco.mj_fwdVelocity(self.m, d)
        mujoco.mj_fullM(self.m, d, self.M)
        g = d.qfrc_bias[:6].copy()
        d.qvel[:6] = qp
        mujoco.mj_fwdVelocity(self.m, d)
        return self.M[:6, :6].copy(), g, d.qfrc_bias[:6] - g

    def pose(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self, q):
        self.pose(q)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
        return jp[:, :6], jr[:, :6]

    def ik(self, q, p, R):
        for _ in range(100):
            p0, R0 = self.pose(q)
            w = 0.5 * sum(np.cross(R0[:, i], R[:, i]) for i in range(3))
            e = np.concatenate([p - p0, w])
            if np.abs(e).max() < 1e-9:
                break
            jp, jr = self.jac(q)
            q = q + np.linalg.solve(np.vstack([jp, jr]), e)
        return q

    def hits(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        return any(c.dist < 0 for c in self.d.contact[:self.d.ncon])


def topp(arm, Q, ds, tau=None, vmax=None, amax=None, tcp=None):
    """Minimum time along the sampled path Q (n x 6, equal spacing ds in the path variable).

    Solves over x = sdot^2 on the grid: largest x reachable going forward, then cut back so it can
    also stop.  Returns (time, t at each sample).
    """
    n = len(Q)
    Qp = np.gradient(Q, ds, axis=0)
    Qpp = np.gradient(Qp, ds, axis=0)
    A, B, C = [], [], []  # |A u + B x + C(sign handled)| <= limit, u = sddot
    LIM = []
    xcap = np.full(n, np.inf)
    for k in range(n):
        a, b, c, lim = [], [], [], []
        if tau is not None:
            M, g, cor = arm.dyn(Q[k], Qp[k])
            a.append(M @ Qp[k]), b.append(M @ Qpp[k] + cor), c.append(g), lim.append(tau)
        if amax is not None:
            a.append(Qp[k]), b.append(Qpp[k]), c.append(np.zeros(6)), lim.append(np.full(6, amax))
        if not a:
            a, b, c, lim = [np.zeros(1)], [np.zeros(1)], [np.zeros(1)], [np.ones(1)]
        A.append(np.concatenate(a)), B.append(np.concatenate(b)), C.append(np.concatenate(c)), LIM.append(np.concatenate(lim))
        if vmax is not None:
            xcap[k] = min(xcap[k], (vmax / max(np.abs(Qp[k]).max(), 1e-12)) ** 2)
        if tcp is not None:
            xcap[k] = min(xcap[k], (tcp / max(np.linalg.norm(arm.jac(Q[k])[0] @ Qp[k]), 1e-12)) ** 2)

    def urange(k, x):
        lo, hi = -np.inf, np.inf
        for a, b, c, L in zip(A[k], B[k], C[k], LIM[k]):
            if abs(a) < 1e-9:
                if abs(b * x + c) > L:
                    return 1.0, -1.0
                continue
            p, q = sorted(((-L - b * x - c) / a, (L - b * x - c) / a))
            lo, hi = max(lo, p), min(hi, q)
        return lo, hi

    # highest x at each sample for which some acceleration is allowed
    for k in range(n):
        hi = min(xcap[k], 1e8)
        if (lambda r: r[0] > r[1])(urange(k, hi)):
            lo = 0.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                l, h = urange(k, mid)
                lo, hi = (mid, hi) if l <= h else (lo, mid)
            xcap[k] = lo
        else:
            xcap[k] = hi
    f = np.zeros(n)
    for k in range(n - 1):
        u = urange(k, f[k])[1]
        f[k + 1] = min(xcap[k + 1], max(0.0, f[k] + 2 * ds * u))
    f[-1] = 0.0
    for k in range(n - 2, -1, -1):
        u = urange(k + 1, f[k + 1])[0]
        f[k] = min(f[k], max(0.0, f[k + 1] - 2 * ds * u))
    sd = np.sqrt(f)
    dt = 2 * ds / np.maximum(sd[:-1] + sd[1:], 1e-9)
    t = np.concatenate([[0], np.cumsum(dt)])
    return float(t[-1]), t


def joint_path(j, deg, n=160):
    s = np.linspace(0, 1, n)
    Q = np.tile(S.HOME, (n, 1))
    Q[:, j] += DIRS[j] * np.deg2rad(deg) * s
    return Q, s[1] - s[0]


def line_path(arm, direction, dist, n=120, q0=S.HOME):
    """Straight paddle move of `dist` metres, orientation kept, from home."""
    p, R = arm.pose(q0)
    Q, q = [], np.array(q0, float)
    for s in np.linspace(0, 1, n):
        q = arm.ik(q, p + s * dist * np.array(direction, float), R)
        Q.append(q.copy())
    Q = np.array(Q)
    ok = (Q >= S.SOFT_LOWER).all() and (Q <= S.SOFT_UPPER).all()
    return Q, 1.0 / (n - 1), bool(ok)


def servoed(f, T, goal_ok, amax, latency=S.LATENCY, period=S.SERVOJ_CMDT):
    """Run f through the sim pipeline; first time after which goal_ok stays true."""
    b = make("sim", SimParams(amax=HEADROOM * amax, latency=latency))
    b.connect()
    t, q, _, _ = stream(b, f, T, period, 0.5)
    bad = np.nonzero([not goal_ok(x) for x in q])[0]
    return float(t[min(bad[-1] + 1, len(t) - 1)]) if len(bad) else 0.0


def joint_moves():
    arm, coll = Arm(), Arm(scene=True)
    out = {}
    for j, name in enumerate(S.JOINTS):
        out[name] = {}
        for deg in MOVES_DEG:
            Q, ds = joint_path(j, deg)
            q1 = Q[-1]
            tol = np.deg2rad(0.02 * deg)
            r = {"velocity bound": deg / 180.0, "hits_something": bool(any(coll.hits(q) for q in Q[::10]))}
            for tn, tau in TORQUES.items():
                r[f"torque {tn}"] = topp(arm, Q, ds, tau=tau)[0]
                r[f"torque {tn} + 180deg/s"] = topp(arm, Q, ds, tau=tau, vmax=S.VMAX[0])[0]
            for acc in (360.0, 1000.0):
                A = np.deg2rad(acc)
                T, f = trapezoid(S.HOME, q1, S.VMAX[0], A)
                r[f"plan {acc:.0f}"] = T
                r[f"servoed {acc:.0f}"] = servoed(f, T, lambda q: np.abs(q[j] - q1[j]) < tol, A)
            out[name][f"{deg:g}"] = r
    return out


def latency_sensitivity():
    """Servoed paddle moves at 1000 deg/s2 against assumed latency."""
    arm, A = Arm(), np.deg2rad(1000.0)
    out = {}
    for dist in (0.10, 0.20):
        Q, ds, _ = line_path(arm, [0, 1, 0], dist)
        p1 = arm.pose(Q[-1])[0]
        _, t = topp(arm, Q, ds, vmax=S.VMAX[0], amax=A)
        f = lambda x: np.array([np.interp(x, t, Q[:, i]) for i in range(6)])
        out[f"sideways {dist * 100:.0f} cm"] = {
            f"{1e3 * L:g}": servoed(f, t[-1], lambda q: np.linalg.norm(arm.pose(q)[0] - p1) < 0.02 * dist, A, latency=L)
            for L in (0.0, 0.008, 0.016, 0.032, 0.060, 0.160, 0.280)}
    return out


def armature_sensitivity():
    res = {}
    for k in (0.5, 1.0, 2.0):
        arm = Arm(armature=k)
        res[f"{k:g}x rotor inertia"] = {n: topp(arm, *joint_path(j, 20.0), tau=S.TORQUE, vmax=S.VMAX[0])[0]
                                        for j, n in enumerate(S.JOINTS)}
    return res


def paddle_speed(n=4000, seed=0):
    """Fastest the blade centre can go with every joint at 180 deg/s or less (kinematics only)."""
    arm = Arm(scene=True)
    signs = np.array(list(product([-1, 1], repeat=6)), float) * S.VMAX[0]
    top = lambda q: np.linalg.norm(signs @ arm.jac(q)[0].T, axis=1).max()
    rng = np.random.default_rng(seed)
    v, front = [], []
    for _ in range(n):
        q = rng.uniform(S.SOFT_LOWER, S.SOFT_UPPER)
        if not arm.hits(q):
            v.append(top(q))
            p = arm.pose(q)[0]
            if p[0] > 0.3 and 0.1 < p[2] < 0.5:
                front.append(v[-1])
    jp, jr = arm.jac(S.HOME)
    J = np.vstack([jp, jr])
    line = {}
    for nm, u in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        qd = np.linalg.solve(J, np.concatenate([u, np.zeros(3)]))
        line[nm] = float(S.VMAX[0] / np.abs(qd).max())
    free = {nm: float(np.abs(jp[i]).sum() * S.VMAX[0]) for i, nm in enumerate("xyz")}
    return dict(best_found_m_s=float(max(v)), median_pose_m_s=float(np.median(v)), at_home_m_s=float(top(S.HOME)),
                play_zone_median_m_s=float(np.median(front)) if front else None,
                home_straight_line_m_s=line, home_any_rotation_m_s=free, poses=len(v),
                spec_typical_tcp_m_s=S.TCP_SPEED_TYPICAL)


def paddle_moves():
    arm, coll = Arm(), Arm(scene=True)
    out = {}
    for nm, u in (("forward x", [1, 0, 0]), ("sideways y", [0, 1, 0]), ("up z", [0, 0, 1])):
        for dist in (0.10, 0.20):
            Q, ds, ok = line_path(arm, u, dist)
            p1 = arm.pose(Q[-1])[0]
            r = dict(inside_limits=ok, hits_something=bool(any(coll.hits(q) for q in Q[::10])))
            for tn, tau in TORQUES.items():
                r[f"torque {tn}"] = topp(arm, Q, ds, tau=tau)[0]
            V = S.VMAX[0]
            r["torque 1x + 180deg/s"] = topp(arm, Q, ds, tau=S.TORQUE, vmax=V)[0]
            r["velocity bound"] = topp(arm, Q, ds, vmax=V)[0]
            for acc in (360.0, 1000.0):
                A = np.deg2rad(acc)
                r[f"plan {acc:.0f}"], t = topp(arm, Q, ds, vmax=V, amax=A)
                r[f"plan {acc:.0f} + 1m/s"] = topp(arm, Q, ds, vmax=V, amax=A, tcp=S.TCP_SPEED_TYPICAL)[0]
                f = lambda x, t=t: np.array([np.interp(x, t, Q[:, i]) for i in range(6)])
                r[f"servoed {acc:.0f}"] = servoed(
                    f, t[-1], lambda q: np.linalg.norm(arm.pose(q)[0] - p1) < 0.02 * dist, A)
            out[f"{nm} {dist * 100:.0f} cm"] = r
    return out


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    jm, pm, ps, arms = joint_moves(), paddle_moves(), paddle_speed(), armature_sensitivity()
    med = lambda deg, key: float(np.median([jm[j][deg][key] for j in S.JOINTS]))
    worst10 = {k: v for k, v in pm.items() if k.endswith("10 cm")}
    s = dict(title="If motor commands were instant", question="How fast could the arm be with perfect commands?",
             answer=f"A 20° joint move: {1e3 * med('20', 'torque 1x + 180deg/s'):.0f} ms with instant commands, "
                    f"{1e3 * med('20', 'servoed 1000'):.0f} ms through a realistic servo at 1000°/s², {1e3 * med('20', 'servoed 360'):.0f} ms at 360. "
                    f"Moving the paddle 10 cm: {1e3 * np.median([v['torque 1x + 180deg/s'] for v in worst10.values()]):.0f} ms instant, "
                    f"{1e3 * np.median([v['servoed 1000'] for v in worst10.values()]):.0f} to "
                    f"{1e3 * np.median([v['servoed 360'] for v in worst10.values()]):.0f} ms servoed.",
             joint_moves_s=jm, rotor_inertia_sensitivity_20deg_s=arms, paddle_speed=ps, paddle_moves_s=pm, latency_sensitivity_s=latency_sensitivity(),
             servoed_means="within 2% of the move and staying there",
             label="ideal: model with assumed torque and rotor inertia. velocity bound: spec 180 deg/s. "
                   "servoed: model with 20 Hz servo, 8 ms latency (both assumed) and 360 (spec operating point) or 1000 deg/s2 (assumed)",
             caveat="Peak torque is not published. Ideal times scale roughly with 1/sqrt(torque). Joint friction, flex and "
                    "thermal limits are left out, so ideal times are a floor.")
    png = write("instant", s)
    labels = [f"{j} {d:g}°" for d in (5.0, 20.0, 90.0) for j in ("j1", "j2", "j3", "j5")]
    get = lambda key: [1e3 * jm[l.split()[0]][l.split()[1][:-1]][key] for l in labels]
    plot.rows(png, "Big moves hit the speed limit; small ones are lost to acceleration and delay",
              "Time for single-joint moves from home. Simulated.", labels,
              [("180°/s only (spec)", plot.COLORS[2], get("velocity bound")),
               ("Instant commands, torque + 180°/s", plot.COLORS[0], get("torque 1x + 180deg/s")),
               ("Servoed, 1000°/s²", plot.COLORS[1], get("servoed 1000")),
               ("Servoed, 360°/s²", plot.COLORS[3], get("servoed 360"))],
              "Milliseconds", left=110, note="Torque, rotor inertia, 20 Hz servo, 8 ms latency and 1000°/s² are assumptions.")
    labels = list(pm)
    get = lambda key: [1e3 * pm[l][key] for l in labels]
    plot.rows(png.with_name("paddle.png"), "Moving the paddle 10 cm takes twice as long through a servo",
              "Straight moves from home with the blade kept level. Simulated.", labels,
              [("180°/s only (spec)", plot.COLORS[2], get("velocity bound")),
               ("Instant commands, torque + 180°/s", plot.COLORS[0], get("torque 1x + 180deg/s")),
               ("Servoed, 1000°/s²", plot.COLORS[1], get("servoed 1000")),
               ("Servoed, 360°/s²", plot.COLORS[3], get("servoed 360"))],
              "Milliseconds", left=150, note="Same assumptions; the datasheet's 1 m/s typical TCP speed is not applied here.")
    return s


if __name__ == "__main__":
    main()
