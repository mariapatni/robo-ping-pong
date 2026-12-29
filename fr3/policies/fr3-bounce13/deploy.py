"""The bounce policy as it runs: see the ball, guess where it will land, plan the hit, move the paddle. numpy only.

A frozen copy of this file becomes fr3/policies/<id>/deploy.py beside the weights, and the sim (fr3/bounce/env.py)
drives this very code, so there is one way to see and one way to act.

    camera frames ──> Estimator ──> Planner ──> Reference ──> IK ──> joint targets (every 10 ms tick)
    (pixel + size)    (Kalman,      (phase,       (paddle path      (6 joints)
                       bounce)       hit maths,    in the arm's
                                     + network)    own future)

Phases:  SETTLE (glide home) → CENTER (roll the resting ball to the middle) → LAUNCH (toss it) → RALLY (hit every
descent). A ball that stops bouncing and lies on the paddle sends it back to CENTER: it starts again by itself.

The network is asked ONCE PER BOUNCE (just after the top of each flight, and once before each toss). It does not move
the arm: it nudges the hand-written hit (aim height, how hard to pull to the middle, two tilt corrections, a speed
correction). Everything between bounces is the Kalman filter and the planner, replanning on every new frame.

Frames. Base frame: z up, metres. "Home" is the balance home with the racket turned -90 deg (j6 +90).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

G = 9.81
BALL_R = 0.020  # m
BLADE_R = 0.0785  # m
TICK = 0.010  # s, how often a joint target is sent
DRAG = 0.13  # 1/m, nominal quadratic drag of a 40 mm 2.7 g ball (0.5 rho Cd A / m)
E0 = 0.84  # nominal bounce (restitution) before it is measured online
MU0 = 0.4  # nominal grip of the rubber
ARM_DELAY, ARM_TAU = 0.065, 0.060  # s (Bounce 7 on: speed run 2026-12-13, 60-70 ms + ~60 ms at speed; was 0.060, 0.040), the arm as the bounce runner streams it (live run 2026-12-06 22:14, joints 2 and 4,
# the sim's own Arm model fitted to 0.13 deg rms); fr3-sim-servo-fitted had 0.0155 + 0.045, which planned every hit 45 ms early
S_MAX = 1.0  # m/s, the fastest push along the face normal we plan (0.95 until Bounce 7 run 3, 0.75 in run 3: too weak to
# lift the ball to 40-60 cm)
TILT_MAX = math.radians(20.0)  # the most the face may lean for a hit
CENTER_TILT = math.radians(6.0)  # the most it leans to roll a resting ball home
REACH = 0.08  # m, sideways reach to meet the ball, up to the blade's radius (user, 2026-12-06: on the real arm the ball
# walked 8 cm a bounce and leaning alone could not follow). Was 0: with a network trained to lean, reach halved the rallies.
REACH_DEAD = 0.02  # m (gate 2026-12-07: 2 cm beat 0 and 4): a landing this close to home is met where the paddle already is (only the excess is reached for)
REACH_EARLY = True  # sideways and lean arrive before the push starts and hold, so the face is not sliding at contact
RETIME_HOLD_XY = True
OOS, OOS_MAX = True, 0.030  # use frames dated up to 30 ms before the filter's time (0: drop them, as before)
FACE_LEARN = 0.15  # each hit moves the face's mount-error guess this fraction toward what that hit showed (0 = never learn)
G_LEARN = False  # the flight filter also learns which way gravity really pulls in the cameras' frame (a tilted table,
# or a calibration a little off level): two slow states it keeps from flight to flight
G_SIGMA0, G_WALK = 0.35, 0.02  # m/s^2: first doubt (~2 deg of tilt), and how fast it may drift (per sqrt s)
FACE_MAX = math.radians(5.0)  # the guess stays within this; a single hit may teach at most 3 deg  # once the push has started, only the hit time follows the ball, not the place
# (2026-12-07: with reach 8 cm the paddle met the ball sliding 0.09-0.33 m/s sideways; the grip kicked it off, it ran away)


def reach_to(c0, p):
    """Where the paddle meets a ball landing at p (xy), from home c0 (xy): up to REACH, minus the dead zone."""
    d = np.asarray(p[:2], float) - c0[:2]
    r = float(np.linalg.norm(d))
    if r <= REACH_DEAD or REACH <= 0:
        return c0[:2].copy()
    return c0[:2] + d / r * min(r - REACH_DEAD, REACH)


# The paddle's path is kept inside what the arm can reach (2026-12-09 19:53, real arm: a hit planned with one tick left gave
# a 3.6 m/s sideways path that then coasted; the joint solver diverged and the box clamp drove every joint to its limit,
# into the arm itself). Beyond these, the path is clamped and the rally is given up (the paddle glides home).
SAFE_XY = REACH + 0.05  # m from home, sideways
SAFE_Z = (-0.16, 0.12)  # m from home, down and up
SAFE_V = (3.0, 3.0)  # m/s, sideways and up/down (a normal stroke reaches 1.7 sideways; the runaway 3.6)
SAFE_LEAN = math.radians(25.0)
STEREO_RAD_PX = 6.0  # px: the size's doubt with two cameras (see Estimator)
OTHER_OK_S = 0.06  # s: a frame far from the estimate while another camera agrees with it is a wrong blob, never "lost"
SAFE_STEP = 0.25  # rad: the most any joint target may move in one tick (180 deg/s is 0.03)
# The lag lead (tau x planned joint speed) once stepped 12-14 deg on a joint in one tick and folded wrist 2 into the
# forearm (Bounce 6's three keep-out gate failures, 2026-12-11). Now it is capped at what the arm could use at its top
# speed, may change only a little per tick, and the controller checks its own command against the keep-out shapes with
# a wider margin than the client's guard (fr3/comms/guard.py, 10 mm), so it never asks for what the guard refuses.
LEAD_SPEED = math.radians(180.0)  # rad/s: the arm's top joint speed; a lead for faster motion is never followed
LEAD_SLEW = math.radians(1.0)  # rad per tick: the most the lead may change
SELF_MARGIN = 0.011  # m: the controller's own keep-out margin, 1 mm over the client's guard (0.010); normal strokes pass at 12
_SELF_GUARD = None


def self_guard():
    """The keep-out shapes for the controller's own check, one per process (None where the model cannot load)."""
    global _SELF_GUARD
    if _SELF_GUARD is None:
        try:
            from fr3.comms.guard import Guard
            _SELF_GUARD = Guard(margin=SELF_MARGIN)
        except Exception:  # noqa: BLE001  (the client's guard still checks every target)
            _SELF_GUARD = False
    return _SELF_GUARD or None

T_UP = 0.12  # s, how long the paddle accelerates into a hit
STROKE_T_MIN = 0.04  # s: the shortest stroke into a hit
T_DOWN = 0.12  # s, how long it brakes after a hit
LAUNCH_BRAKE = 1.15 * G  # m/s^2: braking harder than gravity is what lets the resting ball fly (1.4 g until Bounce 7 run 3)
HIT_BRAKE = 1.15 * G  # m/s^2 after a hit: stop soon, so the next hit has room (1.4 g until Bounce 7 run 3)
A_MAX = 11.0  # m/s^2, the most paddle acceleration a plan may ask for (14 until Bounce 7 run 3, 9 in run 3). Inside the
# clamper (1500 deg/s2) the paddle gets ~8 m/s2 sideways (j5 alone) but more up and down (j2-j4 together).
# Planner alone in phase 1, 12 tries each, aiming 55 cm: run 3's 9 m/s2 + 0.75 m/s reached 40 cm+ on 7% of bounces;
# 11 m/s2 + 1.0 m/s + meeting the ball up to 10 cm higher, on 72% (median 46 cm). Both drop within ~3 s: the network
# must learn to keep it.
Z_GRID = (-0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10)  # m about home: heights the paddle may meet the ball at
# (-0.08 .. +0.04 until Bounce 7 run 4: the clamper keeps the paddle 10 in off the table, ~9 cm under home, so a hit
# low down had no room to wind up; meeting it higher leaves room for the stroke)
CENTER_R, CENTER_V, CENTER_HOLD = 0.020, 0.03, 0.4  # m, m/s, s: "near the middle and still" before a toss
# Who centres the resting ball (2026-12-14, user: "yes, try Balance 3"). "balance3": the real-proven balancer (fr3-balance3-50ms,
# 113 s on the real arm) tilts joints 4 and 6 once per 50 ms beat, its answer used from the next beat, at most BAL_SPEED;
# "pid": the hand-written loop (tuned on a quick sim arm, overshoots with the real lag). Same home: (0,-110,-115,45,90,90).
CENTER_BY = "balance3"
SETTLE_S = 0.05  # (0.6 until 2026-12-14: 5 of 16 balls rolled off before centring began) s held still at the start before centring (a ball put down on a paddle 2 deg off level is gone in ~1 s)
BAL_ID = "fr3-balance3-50ms"
BAL_SPEED = math.radians(25.0)  # rad/s per joint: Balance 3 trained at 20-40 deg/s and ran on the arm at 20
H_TARGET = 0.40  # m above the face: the aim height before the network's correction (0.30 until Bounce 7 run 2: the
# user's band is 40-60 cm; in sim, inside the clamper, the planner alone kept the ball longest aiming 0.40)
H_SPAN = 0.15  # m: the network moves the aim this far either way (0.12 until Bounce 7 run 2)
H_LAUNCH = 0.04  # m: the first toss is small; height is pumped up over the next bounces

N_ACT = 5
N_OBS = 33  # 27 until Bounce 3: + paddle sideways speed, learnt gravity pull, learnt face error (2 each)
SETTLE, CENTER, LAUNCH, RALLY, DONE = "settle", "center", "launch", "rally", "done"
PUMP = "pump"
# The rhythm (2026-12-14, user: "yes, try the rhythm"). After the toss the paddle bobs up and down in a steady sine and the
# ball locks into it, as a ball does on a vibrating plate: a bounce every period T, apex g T^2 / 8. Nothing reacts inside
# a hop, so the arm's lag only shifts the sine's phase (known, and led) and shrinks it (known, and made up). It stays
# locked if the paddle is rising but slowing when the ball lands: then a ball that lands late meets a slower paddle and
# goes lower, and catches up (stable while the plate's deceleration at impact is under 2 g (1+e^2)/(1+e)^2).
# Sideways, each bounce leans the face a little to send the ball back to the middle.
# The toss, reshaped to the room (2026-12-14, user: "yes, build the toss"). At home the paddle has ~22 cm up and down (8.8 cm
# to the 10 in floor, ~13 cm up before joint 4 leaves its box). The old stroke (gentle, still at full speed at the ball)
# needs ~28 cm for 1.5 m/s and gave up. This one: sink slowly to TOSS_LOW (slower than the ball falls, so it stays on),
# push up at constant acceleration over TOSS_PUSH, then hand over at speed: the planner's next command is "stop", which
# the arm can only follow at its own deceleration, harder than gravity, so the ball flies on. The command is the wanted
# paddle path at the arm's own time (now + delay) plus smoothing x its speed (the inverse of the arm's first-order lag).
# A ball leaving at 1.5-1.7 m/s rises 11-15 cm: a 0.30-0.35 s hop, enough for the real arm to get under it again.
TOSS2 = False  # off: at 1500 deg/s2 on joint 4 the level paddle brakes at 6.1 m/s2, softer than gravity (2026-12-14)
TOSS_LOW, TOSS_PUSH = 0.070, 0.090  # m: sink this far below the hit height, then push up over this much
TOSS_DOWN_S, TOSS_HOLD_S = 0.40, 0.05  # s: the slow sink, and a still moment at the bottom
TOSS_V, TOSS_VMAX = 1.6, 1.9  # m/s: the ball's speed off the paddle (at the network's middle aim), and the most
RHYTHM = False  # off until it beats the hit planner in sim (first version 2026-12-14: 2.7 bounces per 20 s vs 7.6)
R_T0, R_T1 = 0.26, 0.45  # s: bounce period at the start (apex 8 cm) and at most (apex 25 cm)
R_GROW = 0.02  # s of period added per second while it holds
R_MARGIN = 1.8  # paddle top speed / the speed it must have at impact (sets the impact phase, acos(1/1.8) = 56 deg)
R_KX, R_KV = 0.6, 0.8  # sideways: share of the offset taken back per bounce, and of the sideways speed cancelled
R_LEAN = math.radians(4.0)  # the most the rhythm leans the face


# -- small rotations -----------------------------------------------------------------------------------------------

def cross3(a, b) -> np.ndarray:
    """np.cross for two 3-vectors, eight times quicker."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def rotvec_to_R(w) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def normal_to_rotvec(n) -> np.ndarray:
    """The smallest turn taking +z to n (no twist about the normal). Returns (wx, wy)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    ax = np.array([-n[1], n[0], 0.0])  # z x n
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        return np.zeros(2)
    th = math.atan2(s, n[2])
    return (ax / s * th)[:2]


def rotvec_to_normal(w2) -> np.ndarray:
    return rotvec_to_R([w2[0], w2[1], 0.0])[:, 2]


# -- the arm's geometry ---------------------------------------------------------------------------------------------

class Geometry:
    """Where the paddle's face is, from the joint angles (DH), and back again (IK)."""

    def __init__(self, a, d, alpha, face, home):
        self.a, self.d, self.ca, self.sa = np.asarray(a, float), np.asarray(d, float), np.cos(alpha), np.sin(alpha)
        self.face, self.home = np.asarray(face, float), np.asarray(home, float)
        self.T_home = self.face_T(self.home)
        self.R_home, self.c_home = self.T_home[:3, :3].copy(), self.T_home[:3, 3].copy()
        self._J, self._Jq, self._Jn = None, None, 0

    def face_T(self, q) -> np.ndarray:
        T = np.eye(4)
        for i in range(6):
            c, s = math.cos(q[i]), math.sin(q[i])
            T = T @ np.array([[c, -s * self.ca[i], s * self.sa[i], self.a[i] * c],
                              [s, c * self.ca[i], -c * self.sa[i], self.a[i] * s],
                              [0, self.sa[i], self.ca[i], self.d[i]], [0, 0, 0, 1.0]])
        return T @ self.face

    def target_T(self, c, w2) -> np.ndarray:
        """Face pose with centre c and the home orientation leaned by rotation vector (wx, wy, 0)."""
        T = np.eye(4)
        T[:3, :3] = rotvec_to_R([w2[0], w2[1], 0.0]) @ self.R_home
        T[:3, 3] = c
        return T

    @staticmethod
    def _err(T, Td) -> np.ndarray:
        e = np.empty(6)
        e[:3] = Td[:3, 3] - T[:3, 3]
        R, Rd = T[:3, :3], Td[:3, :3]
        M = Rd @ R.T  # the turn from R to Rd; its skew part is the error
        e[3], e[4], e[5] = 0.5 * (M[2, 1] - M[1, 2]), 0.5 * (M[0, 2] - M[2, 0]), 0.5 * (M[1, 0] - M[0, 1])
        return e

    def jac(self, q) -> np.ndarray:
        T0, J, h = self.face_T(q), np.zeros((6, 6)), 1e-6
        for i in range(6):
            dq = np.array(q, float)
            dq[i] += h
            J[:, i] = self._err(T0, self.face_T(dq)) / h
        return J

    lock = None  # a joint index held at home (0 = the base, user 2026-12-13); None: all six move (every policy before)

    def ik(self, Td, q0, iters: int = 2) -> np.ndarray:
        """Damped Newton from q0. The Jacobian is reused while the joints stay close (it barely changes)."""
        if self.lock is not None:
            return self._ik_locked(Td, q0, iters)
        q = np.array(q0, float)
        if self._J is None or self._Jn > 8 or np.abs(q - self._Jq).max() > 0.05:
            J = self.jac(q)
            self._Jinv = np.linalg.solve(J.T @ J + 1e-6 * np.eye(6), J.T)
            self._J, self._Jq, self._Jn = J, q.copy(), 0
        self._Jn += 1
        for _ in range(iters):
            e = self._err(self.face_T(q), Td)
            if np.abs(e).max() < 2e-5:
                break
            q = q + self._Jinv @ e
        return q

    def _ik_locked(self, Td, q0, iters: int) -> np.ndarray:
        """Five joints, five things that matter: the face's centre (3) and its two tilts. A round paddle's spin about
        its own normal is left free, so the locked joint is never needed (the base and j5 both spin the face; without
        the lock every sideways move swung the base and j5 undid the spin: measured, real runs 2026-12-12).
        _Jinv stays a 6x6 map from (centre, turn) error to joint change, with the locked row zero, for the lag lead."""
        k = int(self.lock)
        q = np.array(q0, float)
        q[k] = self.home[k]
        cols = [i for i in range(6) if i != k]
        n = Td[:3, 2]
        B = np.linalg.svd(np.eye(3) - np.outer(n, n))[0][:, :2]  # the two turns that tilt the face
        P = np.zeros((5, 6))
        P[:3, :3], P[3:, 3:] = np.eye(3), B.T
        for i in range(max(iters, 2)):
            e = self._err(self.face_T(q), Td)
            r = P @ e
            if i and np.abs(r).max() < 2e-5:
                break
            if self._J is None or self._Jn > 8 or np.abs(q - self._Jq).max() > 0.05:
                self._J, self._Jq, self._Jn = self.jac(q), q.copy(), 0
            self._Jn += 1
            Jt = (P @ self._J)[:, cols]
            M = np.linalg.solve(Jt.T @ Jt + 1e-6 * np.eye(5), Jt.T)
            Ji = np.zeros((6, 6))
            Ji[cols] = M @ P
            self._Jinv = Ji
            q[cols] += M @ r
        return q


# -- the camera, as we believe it to be ------------------------------------------------------------------------------

class Camera:
    """Pinhole camera (distortion already removed by the finder). R: camera axes in base (columns), p: its place."""

    def __init__(self, f, cx, cy, R, p, width=1280, height=720):
        self.f, self.cx, self.cy, self.R, self.p = float(f), float(cx), float(cy), np.asarray(R, float), np.asarray(p, float)
        self.w, self.h = width, height

    def project(self, x) -> np.ndarray:
        """Ball centre (base) -> pixel u, v and apparent radius in pixels."""
        c = self.R.T @ (np.asarray(x, float) - self.p)
        z = c[2]
        return np.array([self.f * c[0] / z + self.cx, self.f * c[1] / z + self.cy, self.f * BALL_R / z])

    def ray(self, u, v) -> np.ndarray:
        d = self.R @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        return d / np.linalg.norm(d)

    def sees(self, x) -> bool:
        c = self.R.T @ (np.asarray(x, float) - self.p)
        if c[2] < 0.2:
            return False
        u, v = self.f * c[0] / c[2] + self.cx, self.f * c[1] / c[2] + self.cy
        return 0 <= u < self.w and 0 <= v < self.h


# -- ball flight (nominal model: gravity + drag; the true sim adds spin) ----------------------------------------------

def fly(p, v, dt, drag=DRAG, g=(0.0, 0.0)):
    """One semi-implicit step, plain floats for speed. g: gravity's sideways pull (x, y), m/s^2, if it is not straight down."""
    sp = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    k = drag * sp
    vx, vy, vz = v[0] + (g[0] - k * v[0]) * dt, v[1] + (g[1] - k * v[1]) * dt, v[2] + (-G - k * v[2]) * dt
    return (p[0] + vx * dt, p[1] + vy * dt, p[2] + vz * dt), (vx, vy, vz)


def to_height(p, v, z, drag=DRAG, t_max=2.0, dt=0.004, g=(0.0, 0.0)):
    """Fly until the centre comes DOWN through height z. (t, p, v) or None if it never does."""
    p, v, t = tuple(p), tuple(v), 0.0
    if p[2] < z and v[2] <= 0:
        return None
    while t < t_max:
        p1, v1 = fly(p, v, dt, drag, g)
        if v1[2] < 0 and p1[2] <= z < p[2] + 1e-12:
            f = (p[2] - z) / max(p[2] - p1[2], 1e-12)
            return t + f * dt, tuple(a + f * (b - a) for a, b in zip(p, p1)), tuple(a + f * (b - a) for a, b in zip(v, v1))
        p, v, t = p1, v1, t + dt
    return None


def impact(v_in, w_in, n, v_pad, e, mu):
    """A ball meeting a moving face: restitution along the normal, grip (stick or slip) along it.
    v_in, w_in: ball velocity and spin before; n: face normal; v_pad: the face's velocity at the contact point.
    Hollow ball: I = 2/3 m r^2, so stopping the slip takes 1/2.5 of it from the centre's speed."""
    n = np.asarray(n, float)
    u = np.asarray(v_in, float) - v_pad
    un = float(u @ n)
    if un >= 0:
        return np.asarray(v_in, float), np.asarray(w_in, float)
    ut = u - un * n
    slip = ut - BALL_R * cross3(w_in, n)
    s = float(np.linalg.norm(slip))
    jn = -(1 + e) * un
    jt = min(s / 2.5, mu * jn)
    sh = slip / s if s > 1e-9 else np.zeros(3)
    v_out = np.asarray(v_in, float) + jn * n - jt * sh
    w_out = np.asarray(w_in, float) + (1.5 / BALL_R) * jt * cross3(n, sh)
    return v_out, w_out


# -- the Kalman filter ------------------------------------------------------------------------------------------------

class Estimator:
    """Where the ball is, from camera frames that arrive late, and where it will next come down.

    rest: the ball lies on the face. One camera cannot judge depth, so its line of sight meets the plane one radius
          above the face (as fr3/cams/ball.py does on the real arm). xy and its speed come from an alpha-beta filter.
    fly:  an extended Kalman filter on position and velocity, measuring pixel u, v AND the ball's size in pixels.
          Size gives depth only roughly (12 px +- 0.7 px is +-8 cm at 1.5 m); the fall itself pins depth down over a
          few frames, because the image of a fall accelerates by f g / depth. Each bounce on the paddle is predicted
          with the impact model and the joints, and the filter's doubt about velocity is widened there.
    """

    def __init__(self, geo: Geometry, cams: list, px=1.0, rad_px=0.7, acc_sigma=1.0, drag=DRAG):
        self.geo, self.cams = geo, cams
        # With two cameras, depth comes from where their rays cross; the ball's size only matters with one. On the rig the
        # finder reads the ball 2.7 px (18%) small, spread 1.6-2.8 px (2026-12-12, dim room): trusted at 0.7 px, it pulled
        # the estimate 10 cm along Camera A's ray in flight, Camera B's frames were all rejected and the rally given up.
        if len(cams) >= 2:
            rad_px = max(rad_px, STEREO_RAD_PX)
        self.Rm = np.diag([px * px, px * px, rad_px * rad_px])
        self.qa, self.drag = acc_sigma, drag
        self.e_hat, self.mu = E0, MU0
        self.push = np.zeros(2)  # m/s a hit adds sideways beyond the model (base x, y); learnt by whoever plans the hits
        self.q_hist = []  # (t, q) joint readings, newest last
        self._faces = {}
        self.face_err = np.zeros(2)  # learnt: the real face is the model's turned by this (wx, wy); kept across tosses
        self.R_err = np.eye(3)
        self.g = np.zeros(2)  # learnt sideways gravity, kept across tosses
        self.Pg = np.eye(2) * G_SIGMA0 ** 2
        self.reset()

    def reset(self):
        self.mode, self.t = "rest", None
        self.x, self.P = np.zeros(6), self._P8(np.eye(6))
        self.w = np.zeros(3)  # spin, predicted by the impact model (no camera sees it)
        self.xy, self.vxy, self.rest_t = None, np.zeros(2), None
        self.bounces = []  # (t, p, v_in, v_out) as the filter believed at the time
        self.rejects, self.frames, self.gated = 0, 0, 0
        self.ok_t = {}  # camera -> time of its last frame the filter took
        self.last_seen = -1e9
        self.innov = np.zeros(3)
        self._now_cache = None

    # paddle pose at a past time, from the joint readings
    def joints(self, t, q):
        self.q_hist.append((float(t), np.asarray(q, float).copy()))
        self._now_cache = None  # carried with the paddle where it was thought to be before this reading
        if len(self.q_hist) > 200:
            del self.q_hist[:50]

    def q_at(self, t):
        h = self.q_hist
        if not h:
            return self.geo.home
        if t >= h[-1][0]:
            return h[-1][1]
        for i in range(len(h) - 1, 0, -1):
            if h[i - 1][0] <= t:
                t0, q0 = h[i - 1]
                t1, q1 = h[i]
                f = (t - t0) / max(t1 - t0, 1e-9)
                return q0 + f * (q1 - q0)
        return h[0][1]

    def face_at(self, t):
        k = round(t * 2000)  # half-millisecond buckets: the same instants are asked for again and again
        T = self._faces.get(k)
        if T is None:
            tb = k / 2000  # the bucket's own time, so the answer does not depend on who asked first (2026-12-15: it did,
            T = self.geo.face_T(self.q_at(tb))  # by up to 0.25 ms, and a recorded sim try went another way than a plain one)
            T[:3, :3] = self.R_err @ T[:3, :3]
            if len(self._faces) > 4000:
                self._faces.clear()
            if self.q_hist and tb <= self.q_hist[-1][0]:  # later than the newest joints is a guess: not kept
                self._faces[k] = T
        return T

    def _P8(self, P6):
        """Ball doubt (6x6) joined with the gravity guess's own doubt: the filter carries all eight together."""
        P = np.zeros((8, 8))
        P[:6, :6], P[6:, 6:] = P6, self.Pg
        return P

    def set_face_err(self, w2):
        self.face_err = np.asarray(w2, float).copy()
        self.R_err = rotvec_to_R([self.face_err[0], self.face_err[1], 0.0])
        self._faces.clear()

    def pad_vel(self, t, point):
        """Velocity of the face's material point that is at `point` at time t."""
        T1, T0 = self.face_at(t), self.face_at(t - TICK)
        loc = T1[:3, :3].T @ (np.asarray(point) - T1[:3, 3])
        return (T1[:3, :3] @ loc + T1[:3, 3] - (T0[:3, :3] @ loc + T0[:3, 3])) / TICK

    # -- frames --
    def frame(self, t, cam: int, z):
        """A camera frame taken at time t: z = (u, v, radius px), or None if the finder saw nothing."""
        self.frames += 1
        if z is None:
            return
        z = np.asarray(z, float)
        if self.mode == "rest":
            self._rest(t, cam, z)
        else:
            self._fly(t, cam, z)

    def _rest(self, t, cam, z):
        if cam != 0:
            return  # a resting ball is placed by Camera A alone: two calibrations a few mm apart make it jitter
        T = self.face_at(t)
        n, c = T[:3, 2], T[:3, 3] + BALL_R * T[:3, 2]
        C = self.cams[cam]
        d = C.ray(z[0], z[1])
        den = float(d @ n)
        if abs(den) < 1e-6:
            return
        p = C.p + d * float((c - C.p) @ n) / den
        xy = (p - T[:3, 3])[:2]  # ball relative to the face centre, base x and y
        if self.xy is None or self.rest_t is None:
            self.xy, self.vxy = xy, np.zeros(2)
        else:
            dt = max(t - self.rest_t, 1e-3)
            pred = self.xy + self.vxy * dt
            r = xy - pred
            al, be = getattr(self, '_ab', (0.3, 0.05))  # slow on purpose: quicker ones chase pixel noise (centred 23-85% vs 100%)
            self.xy, self.vxy = pred + al * r, self.vxy + be / max(dt, 0.010) * r
        self.rest_t, self.last_seen = t, t
        self.x[:3], self.x[3:] = p, np.r_[self.vxy, 0.0]

    def launched(self, t, p, v, sp=0.01, sv=0.15):
        """The planner tossed the ball at time t from p with velocity v: start flying."""
        self.mode, self.t = "fly", float(t)
        self.x = np.r_[p, v]
        self.P = self._P8(np.diag([sp * sp] * 3 + [sv * sv] * 3))
        self.w = np.zeros(3)
        self.rejects = 0

    def landed(self, t=None):
        """The ball lies on the paddle again. Its place and roll carry over from the flight filter, so the centring
        starts from how the ball is really moving (starting from 'still' let balls dribbling outward roll off)."""
        if t is not None and self.mode == "fly":
            x = self.now(t)
            T = self.face_at(t)
            self.mode, self.xy, self.vxy, self.rest_t = "rest", (x[:3] - T[:3, 3])[:2], x[3:5].copy(), t
        else:
            self.mode, self.xy, self.rest_t = "rest", None, None

    def _carry(self, x, P, w, t, t1, record):
        """Carry a ball state from t to t1 (P may be None), bouncing off the paddle as the joints say it moved."""
        q = self.qa * self.qa
        while t < t1 - 1e-9:
            dt = min(0.005, t1 - t)
            p, v = fly(x[:3], x[3:6], dt, self.drag, self.g)
            x = np.r_[p, v]
            if P is not None:
                F = np.eye(8)
                F[:3, 3:6] = dt * np.eye(3)
                F[0:2, 6:8], F[3:5, 6:8] = 0.5 * dt * dt * np.eye(2), dt * np.eye(2)
                Q = np.zeros((8, 8))
                Q[:3, :3], Q[:3, 3:6], Q[3:6, :3], Q[3:6, 3:6] = q * dt ** 3 / 3 * np.eye(3), q * dt ** 2 / 2 * np.eye(3), q * dt ** 2 / 2 * np.eye(3), q * dt * np.eye(3)
                Q[6:, 6:] = (G_WALK ** 2 * dt if G_LEARN else 0.0) * np.eye(2)
                P = F @ P @ F.T + Q
            t += dt
            T = self.face_at(t)
            n, c = T[:3, 2], T[:3, 3]
            rel = x[:3] - c
            h = float(rel @ n) - BALL_R
            if h < 0 and float(np.linalg.norm(rel - (rel @ n) * n)) < BLADE_R + 0.01:
                vp = self.pad_vel(t, x[:3] - BALL_R * n)
                if float((x[3:] - vp) @ n) < 0:
                    v_in = x[3:].copy()
                    v_out, w = impact(v_in, w, n, vp, self.e_hat, self.mu)
                    v_out = v_out + np.r_[self.push, 0.0] * min(1.0, abs(float(v_in @ n)) / 1.5)
                    x = np.r_[x[:3] - h * n, v_out]
                    if P is not None:
                        J = np.eye(8)
                        J[3:6, 3:6] -= (1 + self.e_hat) * np.outer(n, n)
                        P = J @ P @ J.T + np.diag([1e-6] * 3 + [(0.08 + 0.06 * abs(float(v_in @ n))) ** 2] * 3 + [0.0, 0.0])
                    if record:
                        self.bounces.append((t, x[:3].copy(), v_in, v_out.copy()))
                        if len(self.bounces) > 50:
                            del self.bounces[:10]
        return x, P, w

    def _predict(self, t1):
        """Carry the filter from self.t to t1, bouncing off the paddle on the way."""
        self.x, self.P, self.w = self._carry(self.x, self.P, self.w, self.t, t1, True)
        self.t = max(self.t, t1)

    def _fly(self, t, cam, z):
        back = 0.0
        if t < self.t:
            # a frame dated a little before the filter's time: the two cameras are not in step, so on the rig ~60% of
            # Camera B's frames came in a few ms 'late' and were dropped (2026-12-09). Use it against where the ball was
            # then (straight back along the flight), unless it is too old or a bounce came in between.
            back = self.t - t
            if not OOS or back > OOS_MAX or (self.bounces and self.bounces[-1][0] > t - 1e-9):
                return
        else:
            self._predict(t)
        C = self.cams[cam]
        g3 = np.r_[self.g, -G]
        pb = self.x[:3] - back * self.x[3:6] + 0.5 * back * back * g3  # where the ball was when this frame was taken
        h0 = C.project(pb)
        Hp = np.zeros((3, 3))
        for i in range(3):
            dx = np.zeros(3)
            dx[i] = 1e-5
            Hp[:, i] = (C.project(pb + dx) - h0) / 1e-5
        H = np.zeros((3, 8))
        H[:, :3], H[:, 3:6], H[:, 6:8] = Hp, -back * Hp, 0.5 * back * back * Hp[:, :2]
        r = z - h0
        S = H @ self.P @ H.T + self.Rm
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        m2 = float(r @ Si @ r)
        if m2 > 25.0:  # far from where it should be: a wrong blob, or the ball did something else
            self.gated += 1
            if any(k != cam and t - tk < OTHER_OK_S for k, tk in self.ok_t.items()):
                return  # another camera follows the ball right now: this one saw something else (Camera B's lamp, 12-12)
            self.rejects += 1
            if self.rejects >= 4:  # lost: widen the doubt and take this one
                self.P[:6, :6] += np.diag([0.02 ** 2] * 3 + [0.5 ** 2] * 3)
                self.rejects = 0
            return
        self.rejects = 0
        self.ok_t[cam] = t
        K = self.P @ H.T @ Si
        dx = K @ r
        self.x = self.x + dx[:6]
        if G_LEARN:
            self.g = np.clip(self.g + dx[6:], -1.0, 1.0)  # at most ~6 deg
        self.P = (np.eye(8) - K @ H) @ self.P
        if not G_LEARN:
            self.P[6:, :] = 0.0
            self.P[:, 6:] = 0.0
            self.P[6:, 6:] = self.Pg
        self.Pg = self.P[6:, 6:].copy()
        self.innov, self.last_seen = r, max(t, self.last_seen or t)

    # -- what the planner asks --
    def now(self, t):
        """Ball state carried to time t, through any bounce the paddle gave it since the last frame (a copy)."""
        if self.mode != "fly":
            return self.x.copy()
        if self._now_cache is not None and self._now_cache[0] == (t, self.t):
            return self._now_cache[1].copy()
        x, _, w = self._carry(self.x, None, self.w.copy(), self.t, t, False)
        self._now_cache = ((t, self.t), x, w)
        return x.copy()

    def spin_now(self, t):
        self.now(t)
        return self._now_cache[2] if self._now_cache is not None else self.w

    def landing(self, t, z_hit):
        """Where and when the ball comes down through the hit height, seen from time t:
        (time, p, v_in, sigma_xy (2), sigma_t) or None."""
        x = self.now(t)
        got = to_height(x[:3], x[3:6], z_hit + BALL_R, self.drag, g=self.g)
        if got is None:
            return None
        tau, p, v = got
        # spread of the landing point, from the filter's doubt (no drag in the slopes; fine for a spread)
        vz = min(v[2], -0.05)
        Jl = np.zeros((2, 6))
        for k in range(2):
            Jl[k, k], Jl[k, 3 + k] = 1.0, tau
            Jl[k, 2] = -v[k] / vz
            Jl[k, 5] = -v[k] / vz * tau
        dt_ = max(t - self.t, 0.0) if self.t is not None else 0.0
        P = self.P[:6, :6].copy()
        P[:3, :3] += P[3:, 3:] * dt_ ** 2
        Pl = Jl @ P @ Jl.T
        st = math.sqrt(max(P[2, 2] + tau ** 2 * P[5, 5], 0.0)) / abs(vz)
        return t + tau, np.array(p), np.array(v), np.sqrt(np.maximum(np.diag(Pl), 0.0)), st

    def learn_bounce(self, v_in_n, v_out_n):
        """After a bounce, the measured speeds along the normal (relative to the paddle) teach the bounciness."""
        if v_in_n < -0.4 and v_out_n > 0:
            e = min(max(v_out_n / -v_in_n, 0.5), 1.0)
            self.e_hat += 0.25 * (e - self.e_hat)


# -- the hit -----------------------------------------------------------------------------------------------------------

def solve_hit(v_in, w_in, v_out_want, e, mu, iters=4):
    """Face normal n and push speed s (along n) that send a ball arriving at v_in out at v_out_want.
    Mirror law first (the change of velocity is along the normal), then corrected for the rubber's grip."""
    v_in = np.asarray(v_in, float)
    target = np.asarray(v_out_want, float)
    goal = target.copy()
    n, s = np.array([0, 0, 1.0]), 0.0
    for _ in range(iters):
        d = goal - v_in
        n = d / max(np.linalg.norm(d), 1e-9)
        if math.acos(min(max(n[2], -1.0), 1.0)) > TILT_MAX:  # lean no more than TILT_MAX
            h = math.hypot(n[0], n[1])
            n = np.array([n[0] / h * math.sin(TILT_MAX), n[1] / h * math.sin(TILT_MAX), math.cos(TILT_MAX)])
        s = float(v_in @ n) + float(d @ n) / (1 + e)
        out, _ = impact(v_in, w_in, n, s * n, e, mu)
        goal = goal + (target - out)
    return n, s


def stroke(up, a_max=A_MAX):
    """The wind-up for a hit at up-speed `up`: (distance below the hit to wait at, how long the stroke takes).
    A cubic from rest that reaches `up` with zero acceleration covers d = 2/3 up T, and starts at 2 up / T."""
    up = max(float(up), 0.0)
    if up < 0.02:
        return 0.0, 0.0
    T = max(2 * up / a_max, STROKE_T_MIN)
    return 2 / 3 * up * T, T


def push_fit(x0, v0, x1, T, want, a_max=A_MAX):
    """The up-speed v1 (0..want) the paddle should arrive at x1 with, T seconds from (x0, v0), and by how much the
    cubic would break the acceleration limit (0 if it fits). A cubic's acceleration is largest at its ends, and both
    ends are straight lines in v1, so a handful of candidates is exact enough."""
    if T <= 0.02:
        return None
    d = x1 - x0
    vs = np.linspace(0.0, max(want, 0.0), 13)
    a0 = (6 * d - 2 * (2 * v0 + vs) * T) / T ** 2
    a1 = (-6 * d + (2 * v0 + 4 * vs) * T) / T ** 2
    viol = np.maximum(np.maximum(np.abs(a0), np.abs(a1)) - a_max, 0.0)
    ok = np.flatnonzero(viol <= 0)
    if ok.size:
        return float(vs[ok[-1]]), 0.0
    i = int(np.argmin(viol))
    return float(vs[i]), float(viol[i])


def ready_fit(x0, v0, x1, T, want, a_max=A_MAX):
    """The fastest up-speed (up to `want`) for which the paddle can get from (x0, v0) to the ready point below x1, still,
    in time to start the stroke; else the direct cubic (push_fit) with how much it breaks the limit."""
    direct = push_fit(x0, v0, x1, T, want, a_max)
    for up in np.linspace(max(want, 0.0), 0.0, 9)[:-1]:
        d, Ts = stroke(up)
        Tg = T - Ts
        if Tg <= 0.02:
            continue
        dd = (x1 - d) - x0
        a0, a1 = (6 * dd - 4 * v0 * Tg) / Tg ** 2, (-6 * dd + 2 * v0 * Tg) / Tg ** 2
        if max(abs(a0), abs(a1)) <= 0.7 * a_max:  # a margin: the glide and the stroke must join without a jolt
            if direct is not None and direct[1] == 0 and direct[0] > up:
                return direct
            return float(up), 0.0
    return direct


class Plan:
    """One hit: where the paddle meets the ball, when, leaning how, pushing how fast."""

    def __init__(self, t, c, n, s, brake, kind, pred=None, want=None):
        self.t, self.c, self.n, self.s, self.brake, self.kind = float(t), np.asarray(c, float), np.asarray(n, float), float(s), float(brake), kind
        self.pred = pred  # what the estimator predicted when this plan was made: (t, p, v_in, sigma_xy, sigma_t)
        self.want = want  # outgoing velocity wanted


class Reference:
    """The paddle's path, planned in the arm's own future (now + its delay), and lag-compensated.

    Up/down: a cubic from where the path is to (hit height, push speed s) at the hit time, then a brake.
    Sideways and lean: a cubic to the hit place and lean, arriving 20 ms early and holding."""

    def __init__(self, geo: Geometry, delay=ARM_DELAY, tau=ARM_TAU):
        self.geo, self.delay, self.tau = geo, float(delay), float(tau)
        self.reset()

    def reset(self, q=None):
        g = self.geo
        q = g.home if q is None else np.asarray(q, float)
        T = g.face_T(q)
        self.c, self.vc = T[:3, 3].copy(), np.zeros(3)
        self.w, self.vw = normal_to_rotvec(T[:3, :3] @ g.R_home.T @ np.array([0, 0, 1.0])), np.zeros(2)
        self.q = np.asarray(q, float).copy()
        self.q_prev = self.q.copy()
        self.after = None  # (t_end, z_end) of a brake after a hit
        self.glide = 18.0  # rad/s, how briskly it returns to rest when nothing is planned
        self.err = np.zeros(2)  # the face's learnt mount error: lean goals are for the REAL face, so ask the model for less
        self.unsafe = False  # the path had to be clamped: the Bouncer gives the rally up
        self.lead = np.zeros(6)
        self.out = self.q.copy()  # the last command sent, which passed the controller's own keep-out check
        self.kept_out = 0  # commands this controller changed to stay clear of the arm itself and the table
        self.guard = self_guard()
        if self.guard is not None:
            self.guard.begin(np.degrees(self.q))

    @staticmethod
    def _cubic(x0, v0, x1, v1, T, dt):
        """State after dt along the cubic from (x0, v0) to (x1, v1) in time T."""
        if T <= dt:
            return np.asarray(x1, float), np.asarray(v1, float)
        a = (2 * (x0 - x1) + (v0 + v1) * T) / T ** 3
        b = (3 * (x1 - x0) - (2 * v0 + v1) * T) / T ** 2
        return x0 + v0 * dt + b * dt ** 2 + a * dt ** 3, v0 + 2 * b * dt + 3 * a * dt ** 2

    def _toward(self, x, v, goal, dt, w=18.0):
        """Critically damped glide to goal."""
        acc = w * w * (goal - x) - 2 * w * v
        v = v + acc * dt
        return x + v * dt, v

    def step(self, t, plan: Plan | None, rest_c, rest_w, dt=TICK):
        """Advance the path by one tick. `t` is now; the path is laid out for t + delay. Returns joint targets."""
        ta = t + self.delay + dt  # the arm-time this command will be reached at
        c, vc, w, vw = self.c, self.vc, self.w, self.vw
        if self.after is not None and ta < self.after[0]:  # braking after a hit
            t_end, z_end, cxy, wend = self.after
            z, vz = self._cubic(c[2], vc[2], z_end, 0.0, t_end - (ta - dt), dt)
            c = np.r_[c[:2] + vc[:2] * dt, z]
            vc = np.r_[vc[:2] * 0.8, vz]
            w, vw = w + vw * dt, vw * 0.8
        elif plan is not None and plan.t > ta - dt - 1e-9:
            self.after = None
            left = plan.t - (ta - dt)
            up = plan.s * plan.n[2]
            d, Ts = stroke(up)
            if left > Ts + dt:  # get to the ready point below the hit, still, just as the stroke must start
                z, vz = self._cubic(c[2], vc[2], plan.c[2] - d, 0.0, left - Ts, dt)
            else:  # the stroke: full speed at the hit, with no acceleration left (nothing for the smoothing to eat)
                z, vz = self._cubic(c[2], vc[2], plan.c[2], up, left, dt)
            wg = normal_to_rotvec(plan.n)
            k = plan.n[:2] / max(plan.n[2], 0.3)  # the push runs along the normal: sideways this much per metre up
            if REACH_EARLY and left > Ts + 0.04 + dt:  # get under the ball, still, before the stroke starts
                arrive = left - Ts - 0.03
                xy, vxy = self._cubic(c[:2], vc[:2], plan.c[:2] - k * d, np.zeros(2), arrive, dt)
                w, vw = self._cubic(w, vw, wg, np.zeros(2), arrive, dt)
            elif REACH_EARLY and left <= Ts + dt + 0.04 and np.linalg.norm(c[:2] - (plan.c[:2] - k * (plan.c[2] - c[2]))) < 0.01:
                # on the stroke: ride the normal's line through the hit point (already there, within 1 cm)
                xy, vxy = plan.c[:2] - k * (plan.c[2] - z), k * vz
                w, vw = self._cubic(w, vw, wg, np.zeros(2), max(left - 0.02, dt), dt) if left - 0.02 > dt else (w, np.zeros(2))
            else:
                arrive = left - 0.02
                if arrive > dt:
                    xy, vxy = self._cubic(c[:2], vc[:2], plan.c[:2], np.zeros(2) + plan.s * plan.n[:2], arrive, dt)
                    w, vw = self._cubic(w, vw, wg, np.zeros(2), arrive, dt)
                else:  # too late to steer: ease toward the hit point (coasting kept any wild speed, 2026-12-09)
                    xy, vxy = self._toward(c[:2], vc[:2], plan.c[:2], dt, 30.0)
                    w, vw = w + vw * dt, vw
            if left <= dt:  # this tick passes the hit: a toss brakes harder than gravity; a hit only follows through
                brake = plan.brake
                T2 = (max(plan.s / brake, 0.02) if plan.s > 0 else 0.05) if plan.kind == "launch" else 0.02
                self.after = (plan.t + T2, plan.c[2] + 0.5 * plan.s * plan.n[2] * T2, plan.c[:2], normal_to_rotvec(plan.n))
            c, vc = np.r_[xy, z], np.r_[vxy, vz]
        else:  # no hit planned: glide to the resting pose (slowly between hits, so the next one starts from rest)
            self.after = None
            c, vc = self._toward(c, vc, rest_c, dt, self.glide)
            w, vw = self._toward(w, vw, rest_w, dt, 14.0)
        c, vc, w, vw, clipped = self._safe(c, vc, w, vw)
        self.c, self.vc, self.w, self.vw = c, vc, w, vw
        q = self.geo.ik(self.geo.target_T(c, w - self.err), self.q)
        if not np.isfinite(q).all() or np.abs(q - self.q).max() > SAFE_STEP:  # diverged: solve afresh from home
            q = self.geo.ik(self.geo.target_T(c, w - self.err), self.geo.home, iters=12)
            if not np.isfinite(q).all() or np.abs(q - self.q).max() > SAFE_STEP:
                q, clipped = self.q.copy(), True  # hold where we were asked to be
        self.unsafe = self.unsafe or clipped
        qd = self.geo._Jinv @ np.r_[vc, vw, 0.0]  # joint speeds of the planned motion, at the same instant
        self.q_prev, self.q = self.q, q
        lead = self.tau * qd
        if not np.isfinite(lead).all():
            lead = np.zeros(6)
        lead = np.clip(lead, -self.tau * LEAD_SPEED, self.tau * LEAD_SPEED)
        lead = self.lead + np.clip(lead - self.lead, -LEAD_SLEW, LEAD_SLEW)
        out = q + lead  # undo the arm's smoothing: ask a little ahead along the way it is going
        if self.guard is not None and self.guard.why(np.degrees(out)):
            self.kept_out += 1  # keep playing: giving the rally up here cost a quarter of the hits off level (sim)
            lead = np.zeros(6)
            out = q
            if self.guard.why(np.degrees(out)):
                out = self.out.copy()  # hold the last command that was clear
        self.lead, self.out = lead, out
        return out

    def _safe(self, c, vc, w, vw):
        """The path clamped to the reachable box about home; True if anything had to be clamped."""
        c0, hit = self.geo.c_home, False
        d = c[:2] - c0[:2]
        r = float(np.linalg.norm(d))
        if not (np.isfinite(c).all() and np.isfinite(vc).all() and np.isfinite(w).all() and np.isfinite(vw).all()):
            return self.c.copy(), np.zeros(3), self.w.copy(), np.zeros(2), True
        if r > SAFE_XY:
            c, hit = np.r_[c0[:2] + d * SAFE_XY / r, c[2]], True
        if not SAFE_Z[0] <= c[2] - c0[2] <= SAFE_Z[1]:
            c, hit = np.r_[c[:2], c0[2] + np.clip(c[2] - c0[2], *SAFE_Z)], True
        sp = float(np.linalg.norm(vc[:2]))
        if sp > SAFE_V[0]:
            vc, hit = np.r_[vc[:2] * SAFE_V[0] / sp, vc[2]], True
        if abs(vc[2]) > SAFE_V[1]:
            vc, hit = np.r_[vc[:2], np.clip(vc[2], -SAFE_V[1], SAFE_V[1])], True
        lw = float(np.linalg.norm(w))
        if lw > SAFE_LEAN:
            w, vw, hit = w * SAFE_LEAN / lw, np.zeros(2), True
        return c, vc, w, vw, hit


# -- the policy's network ---------------------------------------------------------------------------------------------

class Net:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        return np.clip(W @ x + b, -1.0, 1.0)


class Zero:
    """No network: the hand-written planner alone."""

    def __call__(self, x):
        return np.zeros(N_ACT)


def residual(a) -> dict:
    """What the network's five numbers mean."""
    a = np.clip(np.asarray(a, float), -1, 1)
    return {"h": H_TARGET + H_SPAN * a[0],  # aim height, 0.25 to 0.55 m
            "kappa": 0.75 + 0.25 * a[1],  # how much of the way back to the middle in one bounce, 0.5 to 1
            "tilt": math.radians(4.0) * a[2:4],  # extra lean, +-4 deg about base x and y
            "speed": 1.0 + 0.2 * a[4]}  # push speed times 0.8 to 1.2


class Bouncer:
    """The whole controller. Call frame() for every camera frame, tick() every 10 ms. tick() returns joint targets.

    `brain` is asked for its five numbers when tick() returns with self.wants_decision set, through decide(obs)."""

    def __init__(self, geo: Geometry, cams: list, brain=None, delay=ARM_DELAY, tau=ARM_TAU, est_kw=None):
        self.geo, self.brain = geo, brain or Zero()
        self.est = Estimator(geo, cams, **(est_kw or {}))
        self.ref = Reference(geo, delay, tau)
        self.z_hit = geo.c_home[2]
        self.reset()

    def reset(self, q=None, t=0.0):
        self.est.reset()
        self.ref.reset(q)
        self.phase, self.t0, self.t = SETTLE, float(t), float(t)
        self.plan, self.res, self.act = None, residual(np.zeros(N_ACT)), np.zeros(N_ACT)
        self.still_since, self.n_bounce, self.last_hit = None, 0, None
        self.decided_for, self.wants_decision = None, False
        self.ticks_since_plan = 0
        self.isum = np.zeros(2)
        self.recent = []
        self.log = []  # one line per hit: what was predicted, planned, and then seen
        self.last_err, self.last_apex_err, self.top = np.zeros(2), 0.0, 0.0
        self.why = ""

    # -- inputs --
    def frame(self, t, cam, z):
        self.est.frame(t, cam, z)

    def joints(self, t, q):
        self.est.joints(t, q)

    # -- the network's view --
    def obs(self, t) -> np.ndarray:
        e, g = self.est, self.geo
        c0 = g.c_home
        land = e.landing(t, self.z_hit) if e.mode == "fly" else None
        if land is not None:
            tl, p, v, sxy, st = land
            lxy, vin, tt = (p[:2] - c0[:2]) / 0.1, np.asarray(v) / 3.0, (tl - t) / 0.5
            sig = np.r_[sxy / 0.02, st / 0.02]
        else:
            lxy, vin, tt, sig = np.zeros(2), np.zeros(3), 0.0, np.zeros(3)
        x = e.now(t) if e.mode == "fly" else e.x
        rest = (e.xy / 0.05) if (e.mode == "rest" and e.xy is not None) else np.zeros(2)
        o = np.concatenate([[1.0 if self.phase == LAUNCH or e.mode == "rest" else 0.0], lxy, vin, [tt], sig,
                            [(x[2] - self.z_hit) / 0.3], self.last_err / 0.02, [self.last_apex_err / 0.1], [(e.e_hat - E0) / 0.1],
                            (self.ref.c[:2] - c0[:2]) / 0.1, self.ref.w / 0.3, [min(self.n_bounce, 20) / 20], rest, self.act,
                            self.ref.vc[:2] / 0.3, e.g / 0.5, e.face_err / 0.05])
        assert o.size == N_OBS, o.size
        return o.astype(np.float32)

    def decide(self, a):
        self.act = np.clip(np.asarray(a, float), -1, 1)
        self.res = residual(self.act)
        self.wants_decision = False

    # -- centring by Balance 3 --
    def _balancer(self):
        if getattr(self, "_bal", None) is None:
            import importlib.util
            for up in Path(__file__).resolve().parents:  # fr3/bounce/core.py or a frozen fr3/policies/<id>/deploy.py
                f = up / "fr3" / "policies" / BAL_ID / "deploy.py"
                if f.exists():
                    break
            spec = importlib.util.spec_from_file_location("bal3_deploy", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._bal = mod.make()
        return self._bal

    def _bal_fits(self):
        """Balance 3 knows only its own home: anywhere else the hand-written loop centres."""
        if getattr(self, "_bal_ok", None) is None:
            b = self._balancer()
            self._bal_ok = b.home is not None and bool(np.allclose(b.home, self.geo.home, atol=1e-3))
        return self._bal_ok

    def _center_bal(self, t, q):
        """Balance 3 holds the ball and brings it to the middle; the toss starts once it is near the middle and still."""
        b, e = self._balancer(), self.est
        if not getattr(self, "_bal_on", False):
            self._bal_on, self._bal_q = True, np.asarray(self.ref.out, float).copy()
            b.reset({"q": q, "t": t - 60.0})  # no glide of its own: the arm is already at (or gliding to) home
            self._bal_next, self._bal_want = t, self._bal_q.copy()
            self._bal_pending = None
        if t >= self._bal_next - 1e-9:  # a beat: last beat's answer goes out now, this look is answered next beat
            if self._bal_pending is not None:
                self._bal_want = self._bal_pending
            ball = None
            if e.xy is not None and t - e.last_seen <= 0.3:
                T = self.geo.face_T(q)
                ball = np.r_[T[:3, 3][:2] + e.xy, T[2, 3] + BALL_R]
            self._bal_pending = np.asarray(b.act({"t": t, "q": q, "ball": ball}), float)
            self._bal_next += b.beat
        step = BAL_SPEED * TICK
        self._bal_q = self._bal_q + np.clip(self._bal_want - self._bal_q, -step, step)
        self._center(t)  # only for its "near the middle and still" test (its lean is not used)
        if self.phase != CENTER:  # tossing: the path planner takes over from where the balancer left the arm
            self._bal_on = False
            self.ref.reset(self._bal_q)
        return self._bal_q.copy()

    # -- one tick --
    def tick(self, t, q) -> np.ndarray:
        self.ref.err = self.est.face_err
        self.t = t
        if self.phase == PUMP:
            self.joints(t, q)
            return self._pump_step(t)
        if self.phase == LAUNCH and TOSS2:
            self.joints(t, q)
            return self._toss_step(t)
        self._toss = None
        if self.phase == CENTER and CENTER_BY == "balance3" and self._bal_fits():
            self.joints(t, q)
            return self._center_bal(t, q)
        self._bal_on = False
        self.joints(t, q)
        e, g = self.est, self.geo
        rest_c, rest_w = g.c_home.copy(), np.zeros(2)
        if self.phase == SETTLE:
            if t - self.t0 > SETTLE_S:
                self.phase = CENTER
        elif self.phase == CENTER:
            rest_w = self._center(t)
        elif self.phase == LAUNCH:
            self._launch(t)
        elif self.phase == RALLY:
            self._rally(t)
        self.ref.glide = 5.0 if self.phase == RALLY else 18.0
        q = self.ref.step(t, self.plan, rest_c, rest_w)
        if self.ref.unsafe and self.phase != DONE:  # the path left the reachable box: give the rally up, glide home
            self.phase, self.plan, self.why = DONE, None, "unsafe path"
            self.ref.unsafe = False
        return q

    def _center(self, t):
        e = self.est
        if e.xy is None or t - e.last_seen > 0.3:
            self.still_since = None
            return np.zeros(2)
        dx, dv = e.xy, e.vxy
        # lean so the ball rolls back: PID on place and speed. The slow sum beats rolling resistance, which
        # otherwise holds a ball 1-2 cm out against a small lean.
        self.isum = np.clip(self.isum + dx * TICK, -0.07, 0.07)  # room to undo a paddle 3 deg off level (0.02 rolled it off)
        kp, kd, ki = getattr(self, '_gains', (1.0, 0.8, 0.8))  # searched over 60 worlds: all centred, median 2.3 s
        nxy = -(kp * dx + kd * dv + ki * self.isum) - e.g / G  # and lean level with the gravity the flights have shown
        s = float(np.linalg.norm(nxy))
        if s > math.sin(CENTER_TILT):
            nxy *= math.sin(CENTER_TILT) / s
        # "near the middle and still": judged by how far the ball wandered over the hold, not by an instant speed,
        # which pixel noise keeps above any threshold (2 px noise: 1 toss in 10 with the speed test)
        self.recent = [(tt, p) for tt, p in self.recent if t - tt <= CENTER_HOLD] + [(t, dx.copy())]
        pts = np.array([p for _, p in self.recent])
        wander = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        if np.linalg.norm(pts.mean(0)) < CENTER_R and wander < CENTER_V * CENTER_HOLD:
            self.still_since = t if self.still_since is None else self.still_since
            if t - self.still_since > CENTER_HOLD and self.decided_for != ("launch", self.n_bounce):
                self.decided_for = ("launch", self.n_bounce)
                self.wants_decision = True  # the network picks the toss
                self.phase = LAUNCH
                self.plan = None
        else:
            self.still_since = None
        return normal_to_rotvec(np.array([nxy[0], nxy[1], math.sqrt(max(1 - nxy @ nxy, 0.0))]))

    def _launch(self, t):
        """Toss: push up along a slightly leaned normal and brake harder than gravity, so the ball flies on."""
        e, g, r = self.est, self.geo, self.res
        if self.plan is None:
            xy = e.xy if e.xy is not None else np.zeros(2)
            h0 = H_LAUNCH * (r["h"] / H_TARGET)
            vz = math.sqrt(2 * G * h0)
            T = 2 * vz / G
            vxy = -r["kappa"] * xy / T - 0.5 * e.g * T
            v = np.r_[vxy, vz] * r["speed"]
            s = min(float(np.linalg.norm(v)), S_MAX)
            n = v / np.linalg.norm(v)
            w = normal_to_rotvec(n) + r["tilt"]
            n = rotvec_to_normal(w)
            t_hit = t + 0.45
            c = np.r_[g.c_home[:2] + 0 * xy, self.z_hit]
            self.plan = Plan(t_hit, c, n, s, LAUNCH_BRAKE, "launch", pred=(t_hit, np.r_[g.c_home[:2] + xy, self.z_hit + BALL_R], np.zeros(3), np.zeros(2), 0.0),
                             want=s * n)
            self.top = 0.0
        if t >= self.plan.t + 0.03:  # the paddle has braked: the ball is on its way up
            p0 = np.r_[g.c_home[:2] + (e.xy if e.xy is not None else 0), self.z_hit + BALL_R]
            e.launched(self.plan.t, p0, self.plan.s * self.plan.n)
            self._close(self.plan)
            self.last_hit, self.phase, self.plan, self.top = self.plan, RALLY, None, 0.0
            if RHYTHM:
                self.phase = PUMP
                self._pump = {"q": np.asarray(self.ref.out, float).copy(), "theta": None, "T": R_T0, "lean": np.zeros(2),
                              "last_b": e.bounces[-1][0] if e.bounces else -1.0}

    def _toss_step(self, t):
        """The reshaped toss: joint targets for the sink, the push, and the hand-over at speed."""
        e, g, r, R = self.est, self.geo, self.res, self.ref
        P = getattr(self, "_toss", None)
        if P is None:
            xy = e.xy if e.xy is not None else np.zeros(2)
            v = min(TOSS_V * math.sqrt(r["h"] / H_TARGET), TOSS_VMAX) * r["speed"]
            T = 2 * v / G  # the hop's flight
            vxy = -r["kappa"] * xy / T - 0.5 * e.g * T
            n = np.r_[vxy, v]
            n = n / np.linalg.norm(n)
            n = rotvec_to_normal(normal_to_rotvec(n) + r["tilt"])
            a_up = v * v / (2 * TOSS_PUSH)
            P = self._toss = {"q": np.asarray(R.out, float).copy(), "ta0": t + R.delay, "v": v, "n": n, "a": a_up,
                              "tp": v / a_up, "xy": xy.copy()}
        s = t + R.delay - P["ta0"]  # the arm's own time since the toss began
        z0, low, D, H = self.z_hit, TOSS_LOW, TOSS_DOWN_S, TOSS_HOLD_S
        if s < D:  # smooth sink: peak acceleration 6 low / D^2 (2.6 m/s2: the ball stays on)
            u = s / D
            z, vz = z0 - low * (3 * u * u - 2 * u ** 3), -low * (6 * u - 6 * u * u) / D
        elif s < D + H:
            z, vz = z0 - low, 0.0
        else:
            sp = min(s - D - H, P["tp"])
            z, vz = z0 - low + 0.5 * P["a"] * sp * sp, P["a"] * sp
        lean = min(1.0, max(0.0, (s - D) / (H + P["tp"])))  # lean in while pushing, not while sinking
        w = normal_to_rotvec(P["n"]) * lean
        zc = z + R.tau * vz  # lead the arm's smoothing
        c = np.r_[g.c_home[:2], zc]
        q = g.ik(g.target_T(c, w - R.err), P["q"], iters=4)
        if np.all(np.isfinite(q)) and np.abs(q - P["q"]).max() < SAFE_STEP:
            P["q"] = q
        if s >= D + H + P["tp"]:  # at speed: hand over; the path planner's first command stops it (the brake)
            t_rel = t + R.delay + 0.5 * R.tau
            v, n = P["v"], P["n"]
            p0 = np.r_[g.c_home[:2] + P["xy"], z0 - low + TOSS_PUSH + BALL_R]
            plan = Plan(t_rel, np.r_[g.c_home[:2], z0 - low + TOSS_PUSH], n, v, LAUNCH_BRAKE, "launch",
                        pred=(t_rel, p0, np.zeros(3), np.zeros(2), 0.0), want=v * n)
            e.launched(t_rel, p0, v * n)
            self._close(plan)
            R.reset(P["q"])
            self.last_hit, self.plan, self.top, self._toss = plan, None, 0.0, None
            self.phase = PUMP if RHYTHM else RALLY
            if RHYTHM:
                self._pump = {"q": P["q"].copy(), "theta": None, "T": R_T0, "lean": np.zeros(2),
                              "last_b": e.bounces[-1][0] if e.bounces else -1.0}
        return P["q"].copy()

    def _pump_step(self, t):
        """One tick of the rhythm: joint targets for the bobbing, leaning face."""
        e, g, P = self.est, self.geo, self._pump
        T = P["T"]
        w_ = 2 * math.pi / T
        eh = float(np.clip(e.e_hat, 0.6, 0.95))
        v_need = G * T / 2 * (1 - eh) / (1 + eh)  # paddle speed at impact for a steady bounce of period T
        A = R_MARGIN * v_need / w_
        att, lag = 1 / math.hypot(1.0, w_ * self.ref.tau), math.atan(w_ * self.ref.tau)
        land = e.landing(t, self.z_hit) if e.mode == "fly" else None
        if P["theta"] is None:  # first tick: put the paddle at the locking phase when the toss comes down
            P["theta"] = math.acos(1 / R_MARGIN) - w_ * (land[0] - t) if land is not None else 0.0
        P["theta"] += w_ * TICK
        if e.bounces and e.bounces[-1][0] > P["last_b"]:
            P["last_b"] = e.bounces[-1][0]
            self.n_bounce += 1
            P["T"] = min(R_T1, T + R_GROW * T)  # one period's worth of growth per bounce
        if land is not None:  # lean for the coming impact: back to the middle, sideways speed cancelled
            off = land[1][:2] - g.c_home[:2]
            vxy = np.asarray(land[2][:2])
            nxy = -(R_KX * 2 * off / ((1 + eh) * G * T * T) + R_KV * vxy / ((1 + eh) * G * T / 2)) - e.g / G
            sn = float(np.linalg.norm(nxy))
            if sn > math.sin(R_LEAN):
                nxy *= math.sin(R_LEAN) / sn
            P["lean"] = nxy
        nxy = P["lean"]
        n = np.array([nxy[0], nxy[1], math.sqrt(max(1 - nxy @ nxy, 0.0))])
        z = self.z_hit + (A / att) * math.sin(P["theta"] + w_ * self.ref.delay + lag)
        c = np.r_[g.c_home[:2], z]
        q = g.ik(g.target_T(c, normal_to_rotvec(n) - self.ref.err), P["q"], iters=4)
        if np.all(np.isfinite(q)) and np.abs(q - P["q"]).max() < SAFE_STEP:
            P["q"] = q
        x = e.now(t) if e.mode == "fly" else e.x
        if self._lying(t, x):  # it died down to a roll: centre it again
            e.landed(t)
            self.phase, self.plan, self.still_since, self.why = CENTER, None, None, "lying"
            self.ref.reset(P["q"])
        return P["q"].copy()

    def _rally(self, t):
        e, g, r = self.est, self.geo, self.res
        if self.plan is not None and t > self.plan.t + 0.03:  # the hit is behind us
            self._close(self.plan)
            self.last_hit, self.plan = self.plan, None
            self.n_bounce += 1
            self.top = 0.0
        x = e.now(t)
        self.top = max(self.top, float(x[2]))
        if self._lying(t, x):  # the ball has stopped bouncing and lies on the face: start again
            e.landed(t)
            self.phase, self.plan, self.still_since = CENTER, None, None
            self.why = "lying"
            return
        land = e.landing(t, self.z_hit)
        if land is None:
            return
        tl, p, v, sxy, st = land
        since = t - (self.last_hit.t if self.last_hit else -1)
        # ask the network once per descent: when the ball starts down, or soon after a hit if the flight is short
        key = ("hit", self.n_bounce)
        if self.decided_for != key and since > 0.02 and (x[5] < 0 or tl - t < 0.25):
            self.decided_for = key
            self._learn(t, x)
            self.wants_decision = True
            return
        if self.wants_decision or self.decided_for != key:
            return
        if self.plan is not None and self.plan.t - t < self.ref.delay + 0.03:
            return  # too late to change the plan: the arm is already on its way
        if self.plan is not None and self.plan.t - t - self.ref.delay < stroke(self.plan.s * self.plan.n[2])[1] + 0.03:
            self._retime(t, x)  # mid-swing: the push and height stay; only when, where and the lean follow the ball
            return
        if self.ticks_since_plan < 2 and self.plan is not None:
            self.ticks_since_plan += 1
            return
        self.ticks_since_plan = 0
        new = self._best_hit(t, x, land)
        old = self.plan
        if new is not None and old is not None and abs(new.c[2] - old.c[2]) < 1e-6 and abs(new.t - old.t) < 0.06:
            # the filter wobbles from frame to frame: move the plan part of the way, so the swing stays smooth
            k = 0.4
            new.t = old.t + k * (new.t - old.t)
            new.s = old.s + k * (new.s - old.s)
            new.n = old.n + k * (new.n - old.n)
            new.n /= np.linalg.norm(new.n)
            new.c = old.c + k * (new.c - old.c)
        self.plan = new or self.plan

    def _retime(self, t, x):
        p = self.plan
        got = to_height(x[:3], x[3:6], p.c[2] + BALL_R, self.est.drag, g=self.est.g)
        if got is None:
            return
        tau, pb, vb = got
        c0 = self.geo.c_home
        p.t = t + tau
        if not RETIME_HOLD_XY:
            p.c = np.r_[reach_to(c0, pb), p.c[2]]

    def _best_hit(self, t, x, land):
        """Try each hit height; keep the one where the paddle can push closest to the speed the hit needs."""
        e, g, r, ref = self.est, self.geo, self.res, self.ref
        c0 = g.c_home
        best, best_score = None, -1e9
        locked = self.plan is not None and self.plan.t - t < 0.3  # near the hit, the height no longer changes
        for dz in Z_GRID:
            zz = self.z_hit + dz
            if locked and abs(self.plan.c[2] - zz) > 1e-6:
                continue
            got = to_height(x[:3], x[3:6], zz + BALL_R, e.drag, g=e.g)
            if got is None:
                continue
            tau, p, v = got
            p, v = np.array(p), np.array(v)
            left = tau - ref.delay - TICK
            cxy = reach_to(c0, p)
            vz = math.sqrt(2 * G * max(r["h"] - dz, 0.05)) * (1 + DRAG * r["h"] * 0.7)  # a little extra for the air
            T = 2 * vz / G
            want = np.r_[r["kappa"] * (c0[:2] - p[:2]) / T - 0.5 * e.g * T, vz]  # the sideways pull carries it the rest
            n, s_want = solve_hit(v, e.spin_now(t), want, e.e_hat, e.mu)
            n = rotvec_to_normal(normal_to_rotvec(n) + r["tilt"])
            s_want = float(np.clip(s_want * r["speed"], 0.0, S_MAX))
            fit = ready_fit(ref.c[2], ref.vc[2], zz, left, s_want * n[2])
            if fit is None:
                continue
            up, viol = fit
            s = float(np.clip(up / n[2], 0.0, S_MAX))
            score = -abs(s - s_want) - 0.3 * abs(dz) - 0.05 * viol
            if self.plan is not None and abs(self.plan.c[2] - zz) < 1e-6:
                score += 0.15  # keep the height already chosen unless another is clearly better: switching jerks the swing
            if score > best_score:
                land_dz = (t + tau, p, v) + tuple(land[3:])
                best, best_score = Plan(t + tau, np.r_[cxy, zz], n, s, HIT_BRAKE, "hit", pred=land_dz, want=want), score
        return best

    def _back(self, x):
        """Run the filter's ball back in time to where it last crossed the hit height going up: the hit it really had."""
        p, v = tuple(x[:3]), tuple(x[3:])
        z = self.z_hit + BALL_R
        for _ in range(400):
            p1, v1 = fly(p, v, -0.002, self.est.drag, self.est.g)
            if p1[2] <= z:
                f = (p[2] - z) / max(p[2] - p1[2], 1e-12)
                return np.array([a + f * (b - a) for a, b in zip(p, p1)]), np.array(v1)
            p, v = p1, v1
        return None, None

    def _learn(self, t, x):
        """Near the top of a flight: compare the last hit with what it was meant to do."""
        h = self.last_hit
        if h is None or not self.log:
            return
        p_seen, v_seen = self._back(x)
        apex = self.top - self.z_hit - BALL_R
        L = self.log[-1]
        L.update({"seen_apex": float(apex), "seen_t": float(t)})
        if p_seen is not None:
            err = (p_seen - h.pred[1])[:2]
            L.update({"seen_p": [float(a) for a in p_seen], "seen_v_out": [float(a) for a in v_seen], "err_mm": [float(a) * 1e3 for a in err]})
            self.last_err = err
            if h.kind == "hit":
                n = h.n
                u_in, u_out = float(h.pred[2] @ n) - h.s, float(v_seen @ n) - h.s
                self.est.learn_bounce(u_in, u_out)
                if FACE_LEARN > 0:
                    d = self._face_seen(h, v_seen)
                    if d is not None:
                        L["face_err_deg"] = [float(a) for a in np.degrees(d)]
                        self.est.set_face_err(np.clip(self.est.face_err + FACE_LEARN * d, -FACE_MAX, FACE_MAX))
        aim = self.res["h"] if h.kind == "hit" else H_LAUNCH
        self.last_apex_err = apex - aim

    def _face_seen(self, h, v_seen):
        """The lean (wx, wy) that would have sent the ball off as it really went, minus the lean planned: how far the real
        face is from where we think it is. Two Gauss-Newton steps on the impact model; None if the hit does not fit."""
        v_in, s, e, mu = np.asarray(h.pred[2], float), h.s, self.est.e_hat, self.est.mu
        w0 = normal_to_rotvec(h.n)
        out = lambda w: impact(v_in, np.zeros(3), rotvec_to_normal(w), s * rotvec_to_normal(w), e, mu)[0]
        w = w0.copy()
        for _ in range(2):
            r = np.asarray(v_seen, float) - out(w)
            J = np.zeros((3, 2))
            for k in range(2):
                dw = np.zeros(2)
                dw[k] = 1e-4
                J[:, k] = (out(w + dw) - out(w)) / 1e-4
            step = np.linalg.lstsq(J[:2], r[:2], rcond=None)[0]  # sideways only: the up speed also carries timing and bounciness
            w = w + step
        d = w - w0
        if not np.all(np.isfinite(d)) or np.linalg.norm(d) > math.radians(6.0):
            return None  # a wild one: a mis-seen ball, not the face
        return np.clip(d, -math.radians(3.0), math.radians(3.0))

    def _lying(self, t, x):
        """Very small hops for a while: the ball is resting on the face."""
        if len(self.est.bounces) < 2:
            return False
        b = self.est.bounces[-2:]  # two tiny hops in quick succession: catch it before it dribbles off the edge
        return all(abs(bb[3][2]) < 0.35 for bb in b) and t - b[0][0] < 0.3

    def _close(self, plan: Plan):
        """Log the hit: what we predicted it would do, planned to do, and (filled in later) what it did."""
        if plan.pred is None:
            return
        tl, p, v, sxy, st = plan.pred
        self.log.append({"t_plan": float(self.t), "kind": plan.kind, "pred_t": float(tl), "pred_p": [float(a) for a in p],
                         "pred_v": [float(a) for a in v], "pred_sigma_mm": [float(a) * 1e3 for a in sxy],
                         "paddle_c": [float(a) for a in plan.c], "paddle_n": [float(a) for a in plan.n], "push": float(plan.s),
                         "want_v": [float(a) for a in (plan.want if plan.want is not None else np.zeros(3))],
                         "res": self.act.tolist(), "e_hat": float(self.est.e_hat), "bounce": int(self.n_bounce)})


# -- loading the trained network ---------------------------------------------------------------------------------------

def geometry_from(w) -> Geometry:
    return Geometry(w["dh_a"], w["dh_d"], w["dh_alpha"], w["face"], w["home"])


def make():
    """The deployable policy: a Bouncer with its network. The runner supplies cameras from the session's calibration."""
    w = np.load(Path(__file__).with_name("weights.npz"))
    n = sum(k.startswith("W") for k in w.files)
    net = Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(n)])
    return {"net": net, "geometry": geometry_from(w), "beat": None, "make": lambda cams: Bouncer(geometry_from(w), cams, net)}


# ==== the self-tossing bouncer (fr3/bounce/selftoss.py), frozen with the controller above ====
import types as _t0

core = _t0.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith('__')})

# The self-tossing bouncer (Bounce 8; 9: knows the toss's spin, learns the push, plans two hits ahead; 10: keeps the height, joints 2-4 limited together; 11: no self check on missed ticks): the arm centres the ball, tosses it and meets every descent by itself. No network.
#
# This file is not imported as it stands: `python -m fr3.bounce.selftoss_pack` freezes core.py + this file into
# fr3/policies/fr3-bounce8/deploy.py (with `core` = everything above it), and everything (sim, tests, gate, real arm)
# runs that frozen copy. Worked out in out/fr3/bounce/overnight/full_final.py on 2026-12-15; the maths is unchanged.
#
#   CENTER  Balance 3 rolls the ball to the middle; a slow sum learns what "level" really is (TRIM)
#   BOB     one solved stroke = toss + first hit; after the release its pace follows the ball the cameras see (pace),
#           because real tosses leave ~0.3 m/s faster than the sim's; then every hit is planned afresh (bob_)
#   SOFT    ease to the level home pose and stay: the test is over, the hits asked for are done, or the ball is lost
#
# Limits are not this file's job: the clamper (leadclamp.py) and the client's guard come after it.

import types as _types

G, TK = 9.81, core.TICK
BOB, SOFT = "bob", "soft"
REL = 50  # tick of the stroke at which the command lets go of the ball
VM, AM = math.radians(118), math.radians(1480)  # just inside the clamper's 120 / 1500
TRIM = 0.5  # rad/s of lean per metre the resting ball sits off the middle
EXTRA = 0.25  # m/s a real toss leaves faster than the paddle's own path says (15 Dec 2026, 3 of 3 clean runs)
LOST_S = 0.4  # s without the ball while bouncing: stop swinging
EASE_S = 0.8  # s to ease from a swing to level home
SOFT_AFTER = 14  # ticks after REL: a toss-only test follows the stroke this far, then eases to level
ROOM5 = (20.0, (22.0, 35.0), 35.0, 35.0, 30.0, 25.0)
CLAMP = {"kind": "lead", "vmax_deg_s": 120.0, "amax_deg_s2": 1500.0}
# par: st stroke, sw ticks after the first hit before the planner takes over, T flight time s, ad paddle braking at
# impact m/s2, zh hit height m, KD pull to the middle, KV carry-over of the ball's sideways speed, eg bounciness assumed
# before learning, lag trim s, KX follow the ball along x, KI drift sum, trust m of landing doubt that halves the
# correction, amax m/s2 of effort before it hits higher instead, KE share of the height error corrected per hit,
# vmx fastest push m/s, xm most it follows along x m


def quint(p, v, a, p1, v1, a1, T):
    """Coefficients of the smoothest path from (p, v, a) to (p1, v1, a1) in T."""
    d = p1 - (p + v * T + 0.5 * a * T * T)
    e = (v1 - (v + a * T)) * T
    f = (a1 - a) * T * T
    return np.array([p, v, a / 2, (10 * d - 4 * e + 0.5 * f) / T ** 3, (-15 * d + 7 * e - f) / T ** 4, (6 * d - 3 * e + 0.5 * f) / T ** 5])


_U = np.linspace(0, 1, 13)
_A = np.array([[0, 0, 2, 6 * u, 12 * u * u, 20 * u ** 3] for u in _U])
_J = np.array([[0, 0, 0, 6, 24 * u, 60 * u * u] for u in _U])


def effort(p, v, a, p1, v1, a1, T):
    """Hardest push the COMMAND needs along the path (m/s2), the arm's 45 ms smoothing undone."""
    c = quint(p, v, a, p1, v1, a1, T) * T ** np.arange(6)
    return float(np.abs(_A @ c / T ** 2 + 0.045 * (_J @ c) / T ** 3)[1:].max())


def qval(c, t):
    b = t ** np.arange(6)
    d = np.r_[0, np.arange(1, 6) * t ** np.arange(5)]
    dd = np.r_[0, 0, 2, 6 * t, 12 * t * t, 20 * t ** 3]
    return c.T @ b, c.T @ d, c.T @ dd


_w = np.load(Path(__file__).with_name("weights.npz"))
PAR, STR, KH, HZ = _w["par"], _w["C"], _w["K"], _w["hz"]
NS = STR.shape[1]
SETTINGS = ("PUSH0", "PUSH_G", "PUSH_A", "WX", "XF", "AIM", "HOLD", "SPIN0", "GS", "LOOK", "TUP", "TSD", "EL", "LOOKV", "WL", "LMIN", "RMIN", "TGTF", "WX2", "SELF_SKIP",
            "PUSH_LO", "PUSH_N", "PUSH_C", "KDY", "KVY", "WUP", "WIDE", "KW", "FIRST", "FADE")  # tuned with par, frozen in weights.npz


class SelfToss(core.Bouncer):
    PUSH0 = (0.17, 0.0)  # m/s each hit sends the ball away from the robot beyond the model (10 real hits, 2026-12-16)
    PUSH_A = 0.35  # share of each hit's surprise the push learns
    PUSH_N = 0.0  # hits after which the push learns half as fast, and slower still from there (0: always PUSH_A, as Bounce 11)
    PUSH_LO = 0.05  # the slowest it learns
    PUSH_C = 0.4  # m/s: a hit's surprise counts for at most this
    KDY, KVY = 1.0, 1.0  # times KD, KV for the side-to-side lean
    FIRST = (0.0, 0.0)  # KD, KV for the first hit after the toss (0, 0: par's, as Bounce 12)
    FADE = 0.0  # hits over which the return eases from FIRST's KD, KV to par's (the toss leaves the ball well off: 2026-12-21)
    KW = 0.0  # share of the ball's rolling speed (its spin) the lean cancels, beside KV of its sideways speed. A ball that grips
    # leaves with ~0.6 of its speed + 0.4 of its spin's; the spin remembers the last hits: left out, the ball swung with a
    # period of 7 hits (six real runs, 2026-12-21)
    WUP, WIDE = 0.0, 0.045  # s of flight added for a ball landing wide, and the m that gives half of it
    PUSH_G = 1.0  # share of the push the paddle leans against
    HOLD = 14  # tick of the stroke after which the resting ball's place is not trusted (it hops: 11 mm, 2026-12-16)
    SPIN0 = (0.0, 0.0)  # rad/s the toss leaves the ball with (world x, y): it rolls on the face as it is thrown
    GS = 0.0  # share of the lean that held the ball still that is gravity's (the base is not level), not the face's
    LOOK = 0.0  # share of the lean for the hit after next that is planned before the next hit has happened
    TUP = 0.0  # s of flight added (so height) while the ball is well under control
    TSD = 0.05  # m of expected miss that halves TUP: off the middle it bounces lower, then climbs again
    EL = 1.0  # share of the learnt change in bounciness the push uses
    LOOKV = 0.0  # share of the push for the hit after next that is planned from the height the ball will have
    LMIN = 0.04  # s the lean is always given to change: late news moves it gently
    RMIN = 0.045  # s before a hit after which its plan is left alone
    TGTF = 1.0  # share of a new plan (lean) taken per tick; under 1 it averages the cameras' noise
    WX2 = 0.15  # what a m/s of wrong front-back speed costs (see WL)
    SELF_SKIP = 0.0  # 1: ticks the loop missed are clamped without the self check (Bounce 11; 0 gives Bounce 10)
    WL = 0.0  # joints 2-4 limited together: what a rad/s of wrong lean costs against a m/s of wrong height (0: each on its own)
    AIMX = True
    AIM = (0.0, 0.0)  # rad of steady lean during the pumps
    XF = 0.0  # share of the first hit's front-back miss the paddle slides after
    WX = 0.0  # share of the first hit's front-back correction that is used
    par = PAR
    clamp = None  # the clamper, set by whoever runs this: told when the target is a moving path (clamp.lead)
    max_hits = None  # None: keep going. n: ease to level after n hits (0: toss only)
    min_wait = 2.5  # s the ball must have been on the paddle before a toss (the real runner asks for longer: hands)
    max_ease = 3.0  # how far "centred and still" may loosen while it waits

    @staticmethod
    def make_clamp(geo):
        from fr3.bounce.leadclamp import make as _make
        return _make(geo, CLAMP, ROOM5)

    def reset(s, q=None, t=0.0):
        super().reset(q, t)
        s.est.e_hat = 0.77
        s.est.push = np.array(s.PUSH0, float)
        s.est.qa = 0.15  # the ball flies straighter than the old filter assumed
        s.est.Rm[0, 0] = s.est.Rm[1, 1] = 4.0  # (2 px)^2: what the recordings show
        s.zm, s.zl, s.cen, s.bq = [], [], [], []
        s.trim, s.off, s.tin, s.tosses = np.zeros(2), np.zeros(6), t, 0
        s.hit_log, s._nb_seen, s._rel_t, s.over = [], len(s.est.bounces), 1e9, ""
        s.soft_t = None
        s.tilt_map()

    # -- the phases --
    def finish(s, why):
        """Stop swinging: ease to level and stay there."""
        if s.phase != SOFT:
            s.over, s.phase, s.soft_t = why, SOFT, s.t
            # one smooth path, all joints in step: told to go straight home, the joints race each other, the paddle's edge
            # dips on the way and the clamper holds it at the floor for good (sim 2026-12-15)
            s.soft_path = quint(s.q, s.v, np.zeros(6), s.geo.home + s.off, np.zeros(6), np.zeros(6), EASE_S)

    def soft(s):
        """On the way to level home (the balancer's level), then there. Held up by the clamper on the way (a tilted paddle
        at the floor): straight up first, its tilt kept, then home."""
        home, zero = s.geo.home + s.off, np.zeros(6)
        u = s.t - s.soft_t
        if u < EASE_S:
            return qval(s.soft_path, u)[0]
        if s.clamp is None:
            return home
        s.clamp.lead = False
        if u > EASE_S + 0.5 and np.abs(s.clamp.q - home).max() > 0.02 and np.abs(s.clamp.v).max() < 0.01:
            s.soft_t, q0 = s.t, s.clamp.q.copy()
            s.lifts = getattr(s, "lifts", 0) + 1
            if s.lifts % 2:
                T = s.geo.face_T(q0)
                T[2, 3] += 0.06
                s.soft_path = quint(q0, zero, zero, s.geo.ik(T, q0, iters=8), zero, zero, EASE_S)
            else:
                s.soft_path = quint(q0, zero, zero, home, zero, zero, EASE_S)
            return q0
        return home if not getattr(s, "lifts", 0) % 2 else s.clamp.q.copy()

    def tick(s, t, q):
        s.t = t
        if s.phase == SOFT:
            s.joints(t, q)
            return s.soft()
        if s.phase in (core.SETTLE, core.CENTER):
            return s.centre(t, q)
        s.joints(t, q)
        if s.clamp is not None:
            s.clamp.lead = True
        n = int(np.clip(round((t - s.tb) / TK), 1, 6))
        s.tb += n * TK  # ticks the loop missed are stepped through, so the stroke keeps real time
        for i in range(n - 1, 0, -1):
            o = s.bob(t - i * TK)
            if s.phase != BOB:
                return o
            if s.clamp is not None:  # stepped through, never sent: the self check is left to this tick's own call
                s.clamp(o, check_self=s.SELF_SKIP < 0.5)
        s.learn(t, q)
        out = s.bob(t)
        s.count(t)
        if s.phase == BOB:
            if s.max_hits == 0 and s.k >= REL + SOFT_AFTER:
                s.finish("toss done")
            elif s.max_hits and s.n_bounce >= s.max_hits and s.hit_log and t - s.hit_log[-1] > 0.06:
                s.finish(f"{s.max_hits} hits done")
            elif s.flown and t - s.est.last_seen > LOST_S:
                s.finish("ball lost")
        return s.soft() if s.phase == SOFT else out

    def count(s, t):
        """Hits of this toss: real landings (not grazes) after the release."""
        B = s.est.bounces
        for b in B[s._nb_seen:] if len(B) >= s._nb_seen else []:
            if b[0] > s._rel_t + 0.12 and (not s.hit_log or b[0] - s.hit_log[-1] > 0.15):
                s.hit_log.append(b[0])
        s._nb_seen = len(B)
        s.n_bounce = len(s.hit_log)

    def centre(s, t, q):
        if s.clamp is not None:
            s.clamp.lead = False
        e = s.est
        if e.xy is None or t - e.last_seen > 0.5:  # nothing on the paddle: the wait starts when the ball does
            s.tin, s.cen = t, []
        else:
            s.cen = (s.cen + [(t, *e.xy, *e.vxy)])[-60:]
        if not getattr(s, "_wrapped", False):  # the balancer works relative to the level learnt so far
            b = s._balancer()
            if not hasattr(b, "_raw"):
                b._raw = b.act
            b.act = lambda ob: b._raw({**ob, "q": np.asarray(ob["q"], float) - s.M @ s.trim})
            s._wrapped = True
        if s.phase == core.CENTER and e.xy is not None and t - e.last_seen < 0.2:
            s.trim = s.trim - TRIM * np.clip(e.xy, -0.03, 0.03) * TK
            s.trim *= min(1.0, 0.07 / max(np.linalg.norm(s.trim), 1e-9))  # at most 4 deg
        out = super().tick(t, q) + s.M @ s.trim
        s.wants_decision = False
        s.bq = (s.bq + [out.copy()])[-200:]
        if s.phase == core.LAUNCH:
            a = np.array(s.cen)
            wait = t - s.tin
            ease = min(s.max_ease, 1 + max(0.0, wait - 6.0) / 4.0)  # after 6 s it slowly settles for less
            if (wait < s.min_wait or len(a) < 50 or np.linalg.norm(a[:, 1:3].mean(0)) > 0.009 * ease
                    or np.ptp(a[:, 1:3], axis=0).max() > 0.010 * ease or np.linalg.norm(a[-15:, 3:5].mean(0)) > 0.015 * ease):
                s.phase, s.decided_for, s._bal_on = core.CENTER, None, True
        if s.phase != core.LAUNCH:
            return out
        # centred and still: the balancer's average tilt is what "level" really is here
        s.off = np.mean(s.bq, 0) - s.geo.home
        s.off[[0, 1, 2, 4]] = 0
        s.dl, s.dv, s.w_ = np.zeros(2), np.zeros(2), np.zeros(2)
        e.g = -G * s.GS * s.geo.face_T(s.geo.home + s.off)[:2, 2]
        s.gp, s.gd = 1.5, 0.9
        s.k, s.q0, s.q, s.v, s.ik, s.pn = -12, out.copy(), out.copy(), np.zeros(6), None, None
        s.rate, s.took, s.tosses = 1.0, False, s.tosses + 1
        s.phase, s.flown, s.t_free, s.tin = BOB, False, 1e9, t
        s.tb, s.zl, s.lag, s.I = t - TK, [], 0.062, np.zeros(2)
        s.nb, s.ed, s.last_lag = len(e.bounces), False, t
        s.hit_log, s._rel_t, s._nb_seen, s.n_bounce = [], 1e9, len(e.bounces), 0
        # this very tick goes on as the stroke's first
        s.joints(t, q)
        if s.clamp is not None:
            s.clamp.lead = True
        s.tb += TK
        s.learn(t, q)
        return s.bob(t)

    def learn(s, t, q):
        """This run's own arm lag (commanded against measured paddle height), the ball's bounciness, the steady drift."""
        s.zm = (s.zm + [(t, s.geo.face_T(q)[2, 3])])[-70:]
        if t - s.last_lag > 0.1 and len(s.zl) > 45 and len(s.zm) > 35:
            s.last_lag = t
            a, m = np.array(s.zl[-90:]), np.array(s.zm)
            m = m[m[:, 0] > a[0, 0] + 0.1]
            if len(m) > 25 and np.ptp(m[:, 1]) > 0.012:
                G_, z, c = np.arange(0.034, 0.080, 0.003), m[:, 1] - m[:, 1].mean(), []
                for L in G_:
                    y = np.interp(m[:, 0] - L, a[:, 0], a[:, 1])
                    y = y - y.mean()
                    k = float(y @ z) / max(1e-12, float(y @ y))
                    c.append(float(np.sum((z - k * y) ** 2)))
                i = int(np.argmin(c))
                L = G_[i]
                if 0 < i < len(G_) - 1:
                    d = c[i - 1] - 2 * c[i] + c[i + 1]
                    L += 0.003 * 0.5 * (c[i - 1] - c[i + 1]) / d if d > 0 else 0
                s.lag += 0.5 * (L - s.lag)
        B = s.est.bounces
        if len(B) != s.nb:
            s.nb, s.ed = len(B), False
        if B and not s.ed and s.est.mode == "fly" and t - B[-1][0] > 0.10 and s.flown:
            s.ed = True
            tb, p, vi, vm = B[-1]
            x, n = s.est.now(t), s.est.face_at(tb)[:3, 2]
            vp = s.est.pad_vel(tb, p - core.BALL_R * n)
            vo = x[3:6] + np.array([0, 0, G]) * (t - tb) + core.DRAG * np.linalg.norm(x[3:6]) * x[3:6] * (t - tb)
            s.est.learn_bounce(float((vi - vp) @ n), float((vo - vp) @ n))
            s.est.e_hat = float(np.clip(s.est.e_hat, 0.68, 0.86))
            rate = s.PUSH_A if not s.PUSH_N else max(s.PUSH_LO, s.PUSH_A / (1 + len(s.hit_log) / s.PUSH_N))
            s.est.push = np.clip(s.est.push + rate * np.clip(vo[:2] - vm[:2], -s.PUSH_C, s.PUSH_C), -0.45, 0.45)
            s.I = np.clip(s.I + (p[:2] - s.geo.c_home[:2]), -0.15, 0.15)

    def tilt_map(s):
        """Joint 4 and 6 turns for a unit lean of the face along x and y."""
        if not hasattr(s, "M"):
            h = s.geo.home
            N0, J = s.geo.face_T(h)[:2, 2], np.zeros((2, 2))
            for i_, j_ in enumerate((3, 5)):
                d_ = h.copy()
                d_[j_] += 1e-4
                J[:, i_] = (s.geo.face_T(d_)[:2, 2] - N0) / 1e-4
            s.M = np.zeros((6, 2))
            s.M[[3, 5]] = np.linalg.inv(J)

    def face_x(s, c, hit):
        """Where the solved stroke has the paddle's middle, front to back, when it meets the ball."""
        if not hasattr(s, "_fx0"):
            s._fx0 = float(s.geo.face_T(c[min(hit, NS - 1)])[0, 3])
        return s._fx0

    def slide(s):
        """Joint turns (2, 3, 4) that move the face along x by one metre, height and lean kept."""
        if not hasattr(s, "_sl"):
            T = s.geo.face_T(s.geo.home)
            T[0, 3] += 0.01
            s._sl = (s.geo.ik(T, s.geo.home, iters=8) - s.geo.home) / 0.01
            s._sl[[0, 4, 5]] = 0
        return s._sl

    @staticmethod
    def roll(w):
        """The sideways speed at which a ball with spin w would roll along a level face without slipping (m/s, x and y)."""
        return core.BALL_R * np.array([w[1], -w[0]])

    def after(s, p, v, tgt, vp, T1, KD, KV, eg, push):
        """The next hit as planned, played out: lean for the hit after it, time between the two, how far along x it lands."""
        N = np.array([tgt[2], tgt[3], 1.0])
        N /= np.linalg.norm(N)
        vo, wo = core.impact(v, s.est.w, N, np.array([0.0, 0.0, vp]), s.est.e_hat, s.est.mu)
        vo = vo + np.r_[s.est.push, 0.0]
        gap = float(np.clip(2 * vo[2] / G, 0.18, max(0.5, T1 + 0.15)))
        v2 = vo[:2] + s.est.g * gap
        d = p[:2] + 0.5 * (vo[:2] + v2) * gap - s.geo.c_home[:2]
        KY = np.array([1.0, s.kdy]), np.array([1.0, s.kvy])
        vin = max(0.5, G * gap / 2)
        n = (-(KD * KY[0] * d) / T1 - s.PUSH_G * s.est.push - KV * KY[1] * v2 - s.KW * s.roll(wo)) / ((1 + eg) * (push(vin) + vin))
        return np.clip(n, -0.08, 0.08), gap, float(d[0])

    def together(s, want):
        """Joints 2-4 share the height and the front-back lean: the speeds within the limits that spoil the lean least,
        then the height, then the place front to back."""
        lo, hi = np.maximum(s.v[1:4] - AM * TK, -VM), np.minimum(s.v[1:4] + AM * TK, VM)
        if np.all(want >= lo) and np.all(want <= hi):
            return want
        T, J = s.geo.face_T(s.q), np.zeros((3, 3))
        for i in range(3):
            d = s.q.copy()
            d[1 + i] += 1e-4
            A = s.geo.face_T(d)
            J[:, i] = s.WX2 * (A[0, 3] - T[0, 3]) / 1e-4, (A[2, 3] - T[2, 3]) / 1e-4, s.WL * (A[0, 2] - T[0, 2]) / 1e-4
        H = J.T @ J + 1e-5 * np.eye(3)
        v = np.clip(want, lo, hi)
        for _ in range(25):
            for i in range(3):
                v[i] = min(hi[i], max(lo[i], v[i] - H[i] @ (v - want) / H[i, i]))
        return v

    def pace(s, t, ticks, hz, lt):
        """After the release the stroke runs slower or faster so its hit meets the ball where the cameras say it will be."""
        if not s.flown or s.est.mode != "fly":
            want = 1.0
        else:
            l = s.est.landing(t, s.geo.c_home[2] + hz)
            left = None if l is None else l[0] - t - s.lag - lt
            want = s.rate if left is None or left < 0.03 else ticks * TK / left
        s.rate += float(np.clip(np.clip(want, 0.6, 1.25) - s.rate, -0.06, 0.06))

    def bob(s, t):
        o = s.bob_(t)
        if s.phase == BOB:
            z = s.geo.face_T(s.q)[2, 3]
            s.zf = z if not s.zl else s.zf + TK / (0.045 + TK) * (z - s.zf)
            s.zl.append((t, s.zf))  # height the arm should reach one lag later
        return o

    def bob_(s, t):
        st, sw, T1, ad, zh, KD, KV, eg, lt, KX, KI, trust, amax, KE, vmx, xm = s.par
        g, e, k, c = s.geo, s.est, s.k, STR[int(st)]
        s.kdy, s.kvy = s.KDY, s.KVY
        if s.FADE and (m := 1 - len(s.hit_log) / s.FADE) > 0:
            kd, kv = KD + (s.FIRST[0] - KD) * m, KV + (s.FIRST[1] - KV) * m
            s.kdy = (KD * s.KDY + (s.FIRST[0] - KD * s.KDY) * m) / kd
            s.kvy = (KV * s.KVY + (s.FIRST[1] - KV * s.KVY) * m) / kv
            KD, KV = kd, kv
        hit = REL + int(KH[int(st)])
        SW, home, KF = hit + int(sw), g.home + s.off, TK / (0.045 + TK)
        if REL + 6 <= k < hit:
            s.pace(t, hit - k, HZ[int(st)], lt)
        s.k = k + s.rate
        new = k >= SW and not s.took
        s.took = s.took or new
        if k < 0:  # from the balancer's pose to the stroke's start
            f = (k + 13) / 12
            f = f * f * (3 - 2 * f)
            n = s.q0 + (home - s.q0) * f
            s.v = (n - s.q) / TK
            s.q = n
            s.qf = n.copy()
            return s.q.copy()
        if k == REL:
            s.t_free = t + s.lag + 0.035
        if not s.flown and t >= s.t_free:
            s.flown, s._rel_t = True, t
            T = e.face_at(t)
            xy = e.xy if e.xy is not None else np.zeros(2)
            z = np.array([y[1] for y in s.zl[-40:]])
            vz = float(np.max((z[3:] - z[:-3]) / (3 * TK))) + EXTRA
            e.launched(t - 0.005, np.r_[T[:3, 3][:2] + xy, T[2, 3] + core.BALL_R + 0.01], np.array([0, 0, vz - 0.35]), 0.015, 0.12)
            e.w = np.array([s.SPIN0[0], s.SPIN0[1], 0.0])
        if k < SW:  # the solved stroke, with a small lean so the ball stays over the middle
            w = np.zeros(2)
            if k < REL - 6:
                if k < s.HOLD and e.xy is not None:
                    s.wh = -np.clip(s.gp * e.xy + s.gd * e.vxy, -0.035, 0.035)
                w = getattr(s, "wh", w) * (1.0 if k < s.HOLD else max(0.0, 1 - (k - s.HOLD) / 15)) + np.array([0.0, s.AIM[1]])
                if s.AIMX:
                    w = np.array([s.AIM[0], w[1]])
            elif s.flown and e.mode == "fly" and k < hit - 2:
                l = e.landing(t, g.c_home[2] + HZ[int(st)])
                if l is not None:
                    wt = trust ** 2 / (trust ** 2 + float(l[3] @ l[3]) / 2)
                    kd, kv = s.FIRST if s.FIRST[0] else (KD, KV)
                    w = np.clip(wt * (-kd * (l[1][:2] - g.c_home[:2]) / T1 - s.PUSH_G * e.push - kv * l[2][:2]) / (1.77 * 1.9), -0.06, 0.06)
            elif k >= hit - 2:
                w = s.w_
            w = np.array([s.WX * w[0] if s.flown else (w[0] if k < REL - 6 and s.AIMX else 0.0), w[1]])
            s.w_ = w
            dv = np.clip((w - s.dl) / 0.05, -0.9, 0.9)
            s.dv = s.dv + np.clip(dv - s.dv, -0.10, 0.10)
            s.dl = s.dl + s.dv * TK
            i0, i1 = min(int(k), NS - 1), min(int(k) + 1, NS - 1)
            gx = 0.0
            if s.XF and s.flown and e.mode == "fly" and k < hit + 2:
                l = e.landing(t, g.c_home[2] + HZ[int(st)])
                gx = getattr(s, "gx", 0.0) if l is None else s.XF * float(np.clip(l[1][0] - s.face_x(c, hit), -0.05, 0.05))
            elif s.flown:
                gx = getattr(s, "gx", 0.0)
            s.gx = gx
            s.sx, s.sv = (0.0, 0.0) if k < REL else (getattr(s, "sx", 0.0), getattr(s, "sv", 0.0))
            av = np.clip(np.clip((gx - s.sx) / 0.06, -0.35, 0.35) - s.sv, -0.06, 0.06)
            s.sv += float(av)
            s.sx += s.sv * TK
            n = c[i0] + (k % 1) * (c[i1] - c[i0]) + s.off + s.M @ s.dl + s.slide() * s.sx
            s.v = (n - s.q) / TK
            s.q = n.copy()
            o = s.qf
            s.qf = o + KF * (n - o)
            s.qv = (s.qf - o) / TK
            return s.q.copy()
        lag = s.lag + lt
        eg = eg + s.EL * (e.e_hat - 0.77)
        if s.TUP:
            if new:
                s.up = 0.5
            f = e.landing(t, g.c_home[2] + getattr(s, "zh", zh)) if s.flown and e.mode == "fly" else None
            if f is not None:
                m = f[1][:2] - g.c_home[:2] + 0.1 * f[2][:2]  # where it lands, and where it is heading from there
                s.up += 0.1 * (s.TSD ** 2 / (s.TSD ** 2 + float(m @ m)) - s.up)
            T1 = T1 + s.TUP * s.up
        if s.WUP:
            if new:
                s.wu = 0.0
            f = e.landing(t, g.c_home[2] + getattr(s, "zh", zh)) if s.flown and e.mode == "fly" else None
            if f is not None:
                m = f[1][:2] - g.c_home[:2]
                s.wu += 0.2 * (float(m @ m) / (s.WIDE ** 2 + float(m @ m)) - s.wu)
            T1 = T1 + s.WUP * s.wu
        vn = (G * T1 / 2) * (1 - eg) / (1 + eg)  # the push that keeps a steady height
        push = lambda vin: float(np.clip(vn + KE * ((G * T1 / 2 - eg * vin) / (1 + eg) - vn), 0.05, vmx))
        if new:  # take over from where the arm really is on the stroke
            pk = lambda T: np.array([T[2, 3] - g.c_home[2], T[0, 3] - g.c_home[0], T[0, 2], T[1, 2]])
            T0, T_ = g.face_T(s.qf - s.off), g.face_T(s.qf - s.off - s.qv * TK)
            s.p, s.pv, s.pa = pk(T0), (pk(T0) - pk(T_)) / TK, np.zeros(4)
            s.ik, s.ht, s.tgt, s.vp, s.qd = s.qf - s.off, None, np.array([zh, 0.0, 0.0, 0.0]), 0.25, s.qf.copy()
            s.zh, s.rate = zh, 1.0
        x, l = e.now(t), None
        if s.flown and e.mode == "fly":
            l = e.landing(t, g.c_home[2] + s.zh)
            if l is not None and l[0] - t - lag > 0.07:  # time left: meet the ball where the arm can be in time, as low as it can
                vp, best = push(abs(l[2][2])), None
                for z_ in sorted({zh, s.zh, s.zh - 0.008, s.zh + 0.008, s.zh + 0.02}):
                    if not zh <= z_ <= zh + 0.06:
                        continue
                    l_ = e.landing(t, g.c_home[2] + z_) if z_ != s.zh else l
                    if l_ is None or l_[0] - t - lag < 0.05:
                        continue
                    f = effort(s.p[0], s.pv[0], s.pa[0], z_, vp, -ad, l_[0] - t - lag)
                    sc = max(f, amax) + 20 * (z_ - zh)
                    if best is None or sc < best[0]:
                        best = (sc, z_, l_)
                if best is not None:
                    _, s.zh, l = best
        if l is not None:
            tl, p, v, sxy, _ = l
            left, vin = tl - t - lag, abs(v[2])
            wt = trust ** 2 / (trust ** 2 + float(sxy @ sxy) / 2)
            if left > 0.03:
                vp = push(vin)
                d = p[:2] - g.c_home[:2]
                vd = -(KD * np.array([1.0, s.kdy]) * d + KI * s.I) / T1
                n = np.clip(wt * (vd - s.PUSH_G * e.push - KV * np.array([1.0, s.kvy]) * v[:2] - s.KW * s.roll(e.w)) / ((1 + eg) * (vp + vin)), -0.08, 0.08)
                s.ht, s.vp = t + left, vp
                s.tgt = np.array([s.zh, KX * float(np.clip(wt * d[0], -xm, xm)), n[0], n[1]])
            elif s.ht is None or s.ht < t + 0.004:  # that hit is already on its way to the arm: start on the one after
                n, gap, fx = np.zeros(2), T1, 0.0
                if s.LOOK:
                    n, gap, fx = s.after(p, v, s.tgt, s.vp, T1, KD, KV, eg, push)
                s.vp += s.LOOKV * (push(G * gap / 2) - s.vp)
                s.ht, s.zh, s.tgt = tl - lag + gap, zh, np.array([zh, KX * float(np.clip(s.LOOK * wt * fx, -xm, xm)), *(s.LOOK * wt * n)])
        if s.ht is None or s.ht < t:
            s.ht = t + 0.15
        if not hasattr(s, "c0") or new:
            s.ht = max(s.ht, t + 0.06)
        R = s.ht - t
        if s.TGTF < 1.0:
            s.lt_ = s.tgt[2:].copy() if abs(s.ht - getattr(s, "ht_", -9.0)) > 0.06 else s.lt_ + s.TGTF * (s.tgt[2:] - s.lt_)
            s.ht_, s.tgt = s.ht, np.r_[s.tgt[:2], s.lt_]
        if R > s.RMIN or new or not hasattr(s, "c0"):
            s.c0, s.R, s.Rl = t, R, max(s.LMIN, R - 0.025)
            s.cz = quint(s.p[:1], s.pv[:1], s.pa[:1], s.tgt[:1], np.array([s.vp]), np.array([-ad]), R)
            s.cx = quint(s.p[1:2], s.pv[1:2], s.pa[1:2], s.tgt[1:2], 0.0, 0.0, R)
            s.cl = quint(s.p[2:], s.pv[2:], s.pa[2:], s.tgt[2:], 0.0, 0.0, s.Rl)
        u = t + TK - s.c0
        z, xx, ll = qval(s.cz, min(u, s.R + 0.02)), qval(s.cx, min(u, s.R)), qval(s.cl, min(u, s.Rl))
        s.p, s.pv, s.pa = [np.r_[z[i], xx[i], ll[i]] for i in range(3)]
        b = e.bounces[-3:]
        if len(b) >= 3 and all(y[3][2] < 0.25 for y in b) and t - b[0][0] < 0.35 and k > SW + 40:  # it lies on the paddle
            e.landed(t)
            s.phase, s.decided_for, s.still_since, s.recent = core.CENTER, None, None, []
            s.ref.reset(s.q)
            s._bal_on, s.bq, s.cen, s.tin = False, [], [], t
            return s.q.copy()
        w = np.array([-s.p[3], s.p[2]])
        s.ik = g.ik(g.target_T(g.c_home + np.r_[s.p[1], 0, s.p[0]], w), s.ik, iters=3)
        qd = s.ik + s.off
        n = qd + 0.045 * (qd - s.qd) / TK
        s.qd = qd
        vt = (n - s.pn) / TK if s.pn is not None else s.v
        s.pn = n.copy()
        d, b = n - (s.q + vt * TK), 0.5 * AM
        far = np.minimum(np.sqrt((b * TK / 2) ** 2 + 2 * b * np.abs(d)) - b * TK / 2, np.abs(d) / TK)
        if s.WL:
            far[1:4] = np.abs(d[1:4]) / TK * np.min(far[1:4] / np.maximum(np.abs(d[1:4]) / TK, 1e-9))  # the three close their gaps in step
        want = vt + np.copysign(far, d)
        if s.WL:
            want[1:4] = s.together(want[1:4])
        want = np.clip(want, -VM, VM)
        s.v = s.v + np.clip(want - s.v, -AM * TK, AM * TK)
        s.q = s.q + s.v * TK
        return s.q.copy()


for _k in SETTINGS:
    if f"set_{_k}" in _w:  # the prefix keeps WX from looking like a network layer (W0, W1, ...) to the loaders
        _v = _w[f"set_{_k}"]
        setattr(SelfToss, _k, int(_v) if _k == "HOLD" else float(_v) if _v.ndim == 0 else tuple(map(float, _v)))

Bouncer = SelfToss


class Net(Zero):
    """No network: whoever loads a bounce policy expects one, and this one is never asked."""

    def __init__(self, layers=()):
        pass


def make():
    return {"net": Net(), "beat": None, "make": lambda geo, cams: SelfToss(geo, cams, Net())}
