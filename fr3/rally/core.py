"""The rally player as it runs: see your shot, guess where it comes down, swing once, send it back to you. numpy only.

Everything carries a batch axis first (B tries at once; the real arm is B = 1), so the sim that tunes it and the arm
that would run it use the very same lines.

    frames -> Filter (where the ball is) -> aim (where to meet it, which lean, how fast) -> path -> joints -> limiter

Frame: the robot's base, z up from the table top. You sit on the long couch, towards -y. Nothing here replaces the
clamper (fr3/bounce/clamp.py) or the client's keep-out guard: both come after it.
"""

from __future__ import annotations

import numpy as np

G, BALL_R, BLADE_R, TICK, DRAG = 9.81, 0.020, 0.0785, 0.010, 0.13
YOU = np.array([0.45, -0.95, 0.35])  # m: where you would like the ball to come down (guess, from the couch in the pictures)
HOME_DEG = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
BOX = np.array([[0.36, -0.36, 0.335], [0.74, 0.16, 0.56]])  # m: where the paddle's middle may go; y -0.36 is its side of the line
LINE_Y = -0.50  # m: the line between you; the arm's own limit is BOX, 6 cm plus a blade short of it

J5_MIN = np.radians(85.0)  # under this, with joint 4 folded, wrist 2 comes within 10 mm of the forearm (exam 2026-12-19: 9.7 mm,
# refused by the keep-out guard). The base and joint 5 both spin the round paddle, so the base does that turning instead.
# Every joint stays 3 deg inside the keep-out guard's limits (model limits less 1 deg): Rally 2's steeper lean asked
# joint 3 for -149.6 deg in its exam (2026-12-20), which the guard refused.
JLO = np.radians([-171.0, -261.0, -140.0, -261.0, 85.0, -171.0])
JHI = np.radians([171.0, 81.0, 146.0, 81.0, 171.0, 171.0])

# what is tuned (fr3/rally/tune.py): name -> (start, spread)
KNOBS = {
    "rx": (0.0, 0.03), "ry": (0.0, 0.03), "rz": (0.05, 0.015),  # m: ready place, from home
    "rlean": (0.35, 0.06),  # rad: ready lean towards you
    "zhit": (0.43, 0.02),  # m: height of the paddle's middle at the hit
    "apex": (0.30, 0.05),  # m: how far above the hit the return goes
    "lag": (0.0, 0.008),  # s: on top of the nominal arm delay
    "early": (0.035, 0.01),  # s: the lean is in place this long before the hit
    "freeze": (0.05, 0.015),  # s before the hit after which the plan is left alone
    "back": (0.40, 0.06),  # s: from the hit to the ready place
    "e": (0.75, 0.02),  # bounciness assumed before learning
    "learn": (0.3, 0.1),  # share of a hit's surprise that is learnt
    "ax": (0.0, 0.03), "ay": (0.0, 0.03),  # m: aim, from the place you like
    "vxk": (1.0, 0.05), "vyk": (1.0, 0.05),  # scale on the sideways and forward speed asked for
    "qa": (0.4, 0.15), "pxs": (1.5, 0.3),  # filter: how crooked the flight, how noisy the pixels
    "wl": (0.5, 0.2),  # joints limited together: what a rad/s of wrong lean costs against a m/s of wrong speed along the face
    "wt": (0.15, 0.08),  # and a m/s of wrong speed across the face
    "win": (0.60, 0.08),  # s: a swing starts at most this long before the hit
    "fol": (0.02, 0.008),  # s: the swing goes on this long past the planned hit
    "lean": (0.65, 0.05),  # sine of the most the paddle may lean each way (Rally 1 has no such knob: 0.5, which flat balls ran into)
}
NAMES = list(KNOBS)
START = np.array([KNOBS[k][0] for k in NAMES])
SPREAD = np.array([KNOBS[k][1] for k in NAMES])


def knobs(x):
    return dict(zip(NAMES, np.asarray(x, float)))


# -- the arm -----------------------------------------------------------------------------------------------------------
class Geo:
    def __init__(s, g):
        """g: fr3.bounce.core.Geometry (DH numbers and the racket's place on the flange)."""
        s.a, s.d, s.ca, s.sa, s.face = g.a, g.d, g.ca, g.sa, g.face
        s.home = np.radians(HOME_DEG)

    def fk(s, q, jac=False):
        B = len(q)
        c, sn = np.cos(q), np.sin(q)
        T = np.broadcast_to(np.eye(4), (B, 4, 4)).copy()
        ax, og = [], []
        for i in range(6):
            ax.append(T[:, :3, 2].copy())
            og.append(T[:, :3, 3].copy())
            A = np.zeros((B, 4, 4))
            A[:, 0, 0], A[:, 0, 1], A[:, 0, 2], A[:, 0, 3] = c[:, i], -sn[:, i] * s.ca[i], sn[:, i] * s.sa[i], s.a[i] * c[:, i]
            A[:, 1, 0], A[:, 1, 1], A[:, 1, 2], A[:, 1, 3] = sn[:, i], c[:, i] * s.ca[i], -c[:, i] * s.sa[i], s.a[i] * sn[:, i]
            A[:, 2, 1], A[:, 2, 2], A[:, 2, 3], A[:, 3, 3] = s.sa[i], s.ca[i], s.d[i], 1.0
            T = T @ A
        T = T @ s.face
        p, n = T[:, :3, 3], T[:, :3, 2]
        if not jac:
            return p, n
        ax, og = np.stack(ax, 2), np.stack(og, 2)  # (B, 3, 6)
        Jp = np.cross(ax, p[:, :, None] - og, axis=1)
        Jn = np.cross(ax, n[:, :, None], axis=1)
        return p, n, Jp, Jn

    def ik(s, p, n, q, iters=2, W=0.25, lam=2e-5):
        """Five things matter (place 3, lean 2); the sixth freedom (the round paddle's own spin) pulls towards home."""
        for _ in range(iters):
            p0, n0, Jp, Jn = s.fk(q, True)
            J = np.concatenate([Jp, W * Jn], 1)
            e = np.concatenate([p - p0, W * (n - n0)], 1)
            Ji = np.swapaxes(J, 1, 2) @ np.linalg.inv(J @ np.swapaxes(J, 1, 2) + lam * np.eye(6))
            h = 0.1 * (s.home - q)
            s.J = Jp, Jn, n0  # kept for the limiter
            q = q + np.clip((Ji @ e[:, :, None])[..., 0] + h - (Ji @ (J @ h[:, :, None]))[..., 0], -0.15, 0.15)
            q = np.clip(q, JLO + 0.01, JHI - 0.01)
        return q


# -- ball maths ---------------------------------------------------------------------------------------------------------
def fly(p, v, dt):
    """dt: (B,) or a number."""
    dt = np.asarray(dt, float)
    dt = dt[:, None] if dt.ndim else dt
    a = -DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v
    a[:, 2] -= G
    vm = v + 0.5 * dt * a
    am = -DRAG * np.linalg.norm(vm, axis=1, keepdims=True) * vm
    am[:, 2] -= G
    return p + dt * vm, v + dt * am


def down_to(p, v, z):
    """Fly until the middle comes down through height z: (time, place, velocity); time is nan if it never does."""
    vz = v[:, 2]
    disc = vz ** 2 + 2 * G * (p[:, 2] - z)
    t = np.where(disc > 0, (vz + np.sqrt(np.maximum(disc, 0))) / G, np.nan)
    t0 = np.nan_to_num(t, nan=0.0).clip(0, 1.5)
    P, V = p, v
    for _ in range(8):
        P, V = fly(P, V, t0 / 8)
    dt = np.where(V[:, 2] < -0.2, (z - P[:, 2]) / np.minimum(V[:, 2], -0.2), 0.0).clip(-0.08, 0.08)
    P, V = fly(P, V, dt)
    return np.where(np.isfinite(t) & (t > 0), t0 + dt, np.nan), P, V


def throw(p, target, apex):
    """Velocity that lobs a ball from p up by `apex` and down on `target` (drag included, three corrections)."""
    up = np.maximum(apex, target[:, 2] - p[:, 2] + 0.08)
    goal = target.copy()
    vz = np.sqrt(2 * G * up) * (1 + 0.5 * DRAG * up)
    for _ in range(4):
        T = (vz + np.sqrt(np.maximum(vz ** 2 + 2 * G * (p[:, 2] - target[:, 2]), 0.01))) / G
        v = np.c_[(goal[:, :2] - p[:, :2]) / T[:, None], vz]
        _, P, _ = down_to(p, v, target[:, 2])
        goal[:, :2] += target[:, :2] - P[:, :2]
    return v


def impact(v, w, n, vf, e, mu):
    """Hollow ball on a moving rubber face: bounciness along n, grip (stick or slip) across it."""
    u = v - vf
    un = (u * n).sum(1, keepdims=True)
    slip = u - un * n - BALL_R * np.cross(w, n)
    sl = np.linalg.norm(slip, axis=1, keepdims=True)
    jn = -(1 + e)[:, None] * un
    jt = np.minimum(sl / 2.5, mu[:, None] * jn)
    sh = slip / np.maximum(sl, 1e-9)
    return v + jn * n - jt * sh, w + 1.5 / BALL_R * jt * np.cross(n, sh)


def solve_hit(vin, vout, e, mu):
    """The face normal and the push along it that turn vin into vout (no spin known)."""
    goal, w = vout.copy(), np.zeros_like(vin)
    for _ in range(4):
        d = goal - vin
        n = d / np.linalg.norm(d, axis=1, keepdims=True)
        s = (vin * n).sum(1) + (d * n).sum(1) / (1 + e)
        out, _ = impact(vin, w, n, s[:, None] * n, e, mu)
        goal = goal + (vout - out)
    return n, s


# -- the filter -----------------------------------------------------------------------------------------------------------
class Filter:
    """Kalman filter on the ball's place and speed, fed one pixel pair at a time from either camera."""

    def __init__(s, cams, B, qa, pxs):
        s.cams, s.B, s.qa, s.r = cams, B, qa, pxs ** 2
        s.x, s.P, s.t = np.zeros((B, 6)), np.broadcast_to(np.eye(6), (B, 6, 6)).copy(), np.zeros(B)
        s.ok, s.bad, s.seen = np.zeros(B, bool), np.zeros(B, int), np.full(B, -9.0)

    def start(s, m, t, p, v, sp=0.10, sv=2.0):
        s.x[m], s.t[m], s.ok[m], s.bad[m] = np.c_[p, v], t, True, 0
        s.P[m] = np.diag([sp ** 2] * 3 + [sv ** 2] * 3)

    def carry(s, m, t):
        """Forward to time t (an array for the tries in m)."""
        dt = np.maximum(t - s.t[m], 0.0)
        p, v = fly(s.x[m, :3], s.x[m, 3:], dt)
        s.x[m] = np.c_[p, v]
        F = np.broadcast_to(np.eye(6), (len(dt), 6, 6)).copy()
        F[:, range(3), range(3, 6)] = dt[:, None]
        Q = np.zeros_like(F)
        for i in range(3):
            Q[:, i, i], Q[:, i, i + 3], Q[:, i + 3, i], Q[:, i + 3, i + 3] = dt ** 3 / 3, dt ** 2 / 2, dt ** 2 / 2, dt
        s.P[m] = F @ s.P[m] @ np.swapaxes(F, 1, 2) + s.qa ** 2 * Q
        s.t[m] = np.maximum(s.t[m], t)

    def frame(s, m, ci, t, uv):
        """m: indices of the tries with a picture from camera ci, taken at t (per try), ball at pixels uv."""
        k = s.ok[m] & (t > s.t[m] - 0.03) & np.isfinite(uv[:, 0])
        m, t, uv = m[k], t[k], uv[k]
        if not len(m):
            return
        s.carry(m, t)
        back = (s.t[m] - t)[:, None]
        C, x = s.cams[ci], s.x[m]
        p = x[:, :3] - back * x[:, 3:]
        c = (p - C.p) @ C.R
        z = np.maximum(c[:, 2], 0.1)
        h = np.c_[C.f * c[:, 0] / z + C.cx, C.f * c[:, 1] / z + C.cy]
        D = np.zeros((len(m), 2, 3))
        D[:, 0, 0], D[:, 1, 1], D[:, 0, 2], D[:, 1, 2] = C.f / z, C.f / z, -C.f * c[:, 0] / z ** 2, -C.f * c[:, 1] / z ** 2
        Hp = D @ C.R.T
        H = np.concatenate([Hp, -back[:, :, None] * Hp], 2)
        P, r = s.P[m], uv - h
        PH = P @ np.swapaxes(H, 1, 2)
        Si = np.linalg.inv(H @ PH + s.r * np.eye(2))
        far = np.einsum("bi,bij,bj->b", r, Si, r) > 25.0
        s.bad[m] = np.where(far, s.bad[m] + 1, 0)
        K = PH @ Si
        g = ~far
        s.x[m[g]] += (K @ r[:, :, None])[g, :, 0]
        s.P[m[g]] = ((np.eye(6) - K @ H) @ P)[g]
        s.seen[m[g]] = t[g]
        lost = m[s.bad[m] >= 2]  # two in a row: somebody hit it. Doubt the speed, keep roughly the place
        if len(lost):
            s.P[lost] += np.diag([0.04 ** 2] * 3 + [3.0 ** 2] * 3)
            s.bad[lost] = 0


# -- the path ------------------------------------------------------------------------------------------------------------
def quint(x, v, a, x1, v1, a1, T):
    """(B, 6, D): coefficients of the smoothest path from (x, v, a) to (x1, v1, a1) in T (B,)."""
    T = T[:, None]
    d, e, f = x1 - (x + v * T + 0.5 * a * T * T), (v1 - v - a * T) * T, (a1 - a) * T * T
    return np.stack([x, v, a / 2, (10 * d - 4 * e + 0.5 * f) / T ** 3, (-15 * d + 7 * e - f) / T ** 4,
                     (6 * d - 3 * e + 0.5 * f) / T ** 5], 1)


def at(c, t):
    t, z, o = t[:, None], np.zeros((len(t), 1)), np.ones((len(t), 1))
    b = np.concatenate([o, t, t ** 2, t ** 3, t ** 4, t ** 5], 1)[:, :, None]
    d = np.concatenate([z, o, 2 * t, 3 * t ** 2, 4 * t ** 3, 5 * t ** 4], 1)[:, :, None]
    dd = np.concatenate([z, z, 2 * o, 6 * t, 12 * t ** 2, 20 * t ** 3], 1)[:, :, None]
    return (c * b).sum(1), (c * d).sum(1), (c * dd).sum(1)


class Player:
    """tick(t, q measured) -> joint targets. frame(...) feeds pictures in as they arrive."""

    DELAY, TAU = 0.060, 0.046  # s: the real arm as fitted (12 logs)

    def __init__(s, geo, cams, B, x=None, vmax=120.0, amax=1500.0, you=None):
        s.g, s.B, s.k = geo, B, knobs(START if x is None else x)
        s.you = np.asarray(YOU if you is None else you, float)  # where it sends the ball: stored with each policy
        k = s.k
        s.vm, s.am = np.radians(vmax) * 0.985, np.radians(amax) * 0.985
        s.f = Filter(cams, B, max(k["qa"], 0.05), max(k["pxs"], 0.3))
        p0, _ = geo.fk(np.broadcast_to(geo.home, (1, 6)))
        s.lean = min(k.get("lean", 0.5), 0.75)
        lean = k["rlean"]
        s.ready = np.r_[np.clip(p0[0] + [k["rx"], k["ry"], k["rz"]], *BOX), 0.0, -np.sin(lean)]
        s.x, s.xv, s.xa = np.tile(s.ready, (B, 1)), np.zeros((B, 5)), np.zeros((B, 5))
        s.qr = geo.ik(*s.pose(s.x), np.tile(geo.home, (B, 1)), iters=25)
        s.q, s.v, s.qlast = s.qr.copy(), np.zeros((B, 6)), s.qr.copy()
        s.mode = np.zeros(B, int)  # 0 waiting / going back to ready, 1 swinging
        s.t1, s.t0 = np.zeros(B), np.zeros(B)
        s.goal, s.goalv = s.x.copy(), np.zeros((B, 5))
        s.eh, s.push = np.full(B, k["e"]), np.zeros((B, 3))
        s.hit_t, s.want, s.due = np.full(B, -9.0), np.zeros((B, 3)), np.zeros(B, bool)
        s.told = np.zeros(B, bool)
        s.swings = np.zeros(B, int)
        s.info = {}

    @staticmethod
    def pose(x):
        n = np.c_[x[:, 3:5], np.sqrt(np.maximum(1 - (x[:, 3:5] ** 2).sum(1), 0.2))]
        return x[:, :3], n

    def serve(s, t, p):
        """You hold the ball at p, about to serve."""
        s.f.start(np.arange(s.B), t, p, np.zeros_like(p), 0.05, 3.0)

    def frame(s, m, ci, t, uv):
        s.f.frame(m, ci, t, uv)

    def tick(s, t, q=None):
        k, B, f = s.k, s.B, s.f
        all_ = np.arange(B)
        lag = s.DELAY + k["lag"]
        ta = t + lag + TICK  # when the arm will be where this tick's command puts it
        # our own hit: the ball leaves as planned, doubt its speed until the cameras say
        m = np.flatnonzero(s.due & (t > s.hit_t))
        if len(m):
            f.carry(m, np.maximum(s.hit_t[m], f.t[m]))
            f.x[m, 3:] = s.want[m]
            f.P[m] += np.diag([0.015 ** 2] * 3 + [0.5 ** 2] * 3)
            s.due[m], s.told[m] = False, True
        # what the last hit taught: bounciness (along the push) and a steady sideways error
        m = np.flatnonzero(s.told & (t > s.hit_t + 0.20))
        if len(m):
            dt = t - s.hit_t[m]
            P, V = s.now(m, t)
            vo = V + DRAG * np.linalg.norm(V, axis=1, keepdims=True) * V * dt[:, None]
            vo[:, 2] += G * dt
            d = np.clip(vo - s.want[m], -0.5, 0.5)
            s.push[m] = np.clip(s.push[m] + k["learn"] * d, -0.5, 0.5)
            s.told[m] = False
        # is a ball coming, and where would the paddle meet it?
        P, V = s.now(all_, t)
        sv = np.sqrt(f.P[:, 4, 4])
        tl, pl, vl = down_to(P, V, np.full(B, k["zhit"] + BALL_R))
        left = np.where(np.isfinite(tl), tl, 9.0) + t - ta
        come = f.ok & (V[:, 1] > 0.4) & (sv < 0.6) & np.isfinite(tl) & (t - f.seen < 0.25) & ~s.due & (pl[:, 1] > -0.48) & (pl[:, 1] < 0.35)
        plan = come & (left > k["freeze"]) & (left < k["win"])
        far = np.abs(pl[:, :2] - np.clip(pl[:, :2], BOX[0, :2] - 0.06, BOX[1, :2] + 0.06)).max(1) > 0
        plan &= ~far
        m = np.flatnonzero(plan)
        if len(m):
            aim = np.broadcast_to(s.you + [k["ax"], k["ay"], 0.0], (len(m), 3)).copy()
            vo = throw(pl[m], aim, np.full(len(m), k["apex"]))
            ask = vo - s.push[m]
            ask[:, 0] *= k["vxk"]
            ask[:, 1] *= k["vyk"]
            n, sp = solve_hit(vl[m], ask, s.eh[m], np.full(len(m), 0.4))
            sp = np.clip(sp, 0.0, 1.0)
            c = pl[m] - BALL_R * n
            s.goal[m] = np.c_[np.clip(c, *BOX), np.clip(n[:, :2], -s.lean, s.lean)]
            s.goalv[m] = np.c_[sp[:, None] * n, np.zeros((len(m), 2))]
            s.swings[m] += s.mode[m] == 0
            s.mode[m], s.t1[m], s.want[m] = 1, ta + left[m], vo
            s.hit_t[m] = t + tl[m]
            s.replan(m, ta)
        # past the hit: back to ready
        m = np.flatnonzero((s.mode == 1) & (ta > s.t1 + k["fol"]))
        if len(m):
            s.mode[m], s.due[m] = 0, True
            s.goal[m], s.goalv[m], s.t1[m] = s.ready, 0.0, ta + k["back"]
            s.replan(m, ta)
        # one tick along the path
        if not hasattr(s, "cp"):
            s.replan(all_, ta)
        u = ta + TICK - s.t0
        R = s.t1 - s.t0
        hold = np.where(s.mode == 1, R + 0.03, R)
        a = at(s.cp, np.minimum(u, R))
        b = at(s.cl, np.minimum(u, s.Rl))
        over = np.clip(u - R, 0.0, 0.03) * (s.mode == 1)
        s.x = np.c_[a[0] + a[1] * over[:, None], b[0]]
        stop, stopl = (u > hold)[:, None], (u > s.Rl)[:, None]
        s.xv = np.c_[np.where(stop, 0, a[1]), np.where(stopl, 0, b[1])]
        s.xa = np.c_[np.where(u[:, None] > R[:, None], 0, a[2]), np.where(stopl, 0, b[2])]
        s.x[:, :3] = np.clip(s.x[:, :3], *BOX)
        s.x[:, 3:] = np.clip(s.x[:, 3:], -s.lean, s.lean)
        qr = s.g.ik(*s.pose(s.x), s.qr, iters=2)
        n = qr + s.TAU * (qr - s.qr) / TICK  # undo the arm's smoothing
        s.qr = qr
        return s.limit(n)

    def replan(s, m, ta):
        if not hasattr(s, "cp"):
            s.cp, s.cl, s.Rl = np.zeros((s.B, 6, 3)), np.zeros((s.B, 6, 2)), np.ones(s.B)
        z = np.zeros((len(m), 3))
        R = np.maximum(s.t1[m] - ta, 0.03)
        s.t0[m], s.t1[m] = ta, ta + R
        s.cp[m] = quint(s.x[m, :3], s.xv[m, :3], s.xa[m, :3], s.goal[m, :3], s.goalv[m, :3], z, R)
        s.Rl[m] = np.where(s.mode[m] == 1, np.maximum(R - s.k["early"], 0.03), R)
        s.cl[m] = quint(s.x[m, 3:], s.xv[m, 3:], s.xa[m, 3:], s.goal[m, 3:], z[:, :2], z[:, :2], s.Rl[m])

    def limit(s, n):
        """Follow the joint path inside the speed and acceleration limits."""
        vt = (n - s.qlast) / TICK
        s.qlast = n.copy()
        d, b = n - (s.q + vt * TICK), 0.5 * s.am
        want = vt + np.copysign(np.minimum(np.sqrt((b * TICK / 2) ** 2 + 2 * b * np.abs(d)) - b * TICK / 2, np.abs(d) / TICK), d)
        lo, hi = np.maximum(s.v - s.am * TICK, -s.vm), np.minimum(s.v + s.am * TICK, s.vm)
        # every joint always keeps the room to brake before its line (joint 5's line is J5_MIN)
        lo = np.maximum(lo, -0.9 * np.sqrt(2 * s.am * np.maximum(s.q - JLO, 0)))
        hi = np.minimum(hi, 0.9 * np.sqrt(2 * s.am * np.maximum(JHI - s.q, 0)))
        lo = np.minimum(lo, hi)
        v = np.clip(want, lo, hi)
        m = np.flatnonzero((v != want).any(1))
        if len(m):  # not all joints can do as asked: the six together spoil the lean least, then the push, then the place
            Jp, Jn, nn = (a[m] for a in s.g.J)
            wt, wl = max(s.k["wt"], 0.0), max(s.k["wl"], 0.0)
            along = np.einsum("bi,bij->bj", nn, Jp)[:, None, :]
            J = np.concatenate([along, wt * (Jp - nn[:, :, None] * along), wl * Jn], 1)
            H = np.swapaxes(J, 1, 2) @ J + 1e-4 * np.eye(6)
            x, w, l, h = v[m], want[m], lo[m], hi[m]
            for _ in range(12):
                for i in range(6):
                    x[:, i] = np.clip(x[:, i] - (H[:, i] * (x - w)).sum(1) / H[:, i, i], l[:, i], h[:, i])
            v[m] = x
        s.v = v
        s.q = s.q + s.v * TICK
        return s.q.copy()

    def now(s, m, t):
        """The ball carried to time t (a copy)."""
        f = s.f
        return fly(f.x[m, :3], f.x[m, 3:], np.maximum(t - f.t[m], 0.0))
