"""Calibrate one real camera against the FR3: where the camera is, its lens, and where the two holder tags really sit.

    .venv/bin/python -m fr3.cams.calibrate --sim                                   # the whole run, in sim, with a hidden camera
    .venv/bin/python -m fr3.cams.calibrate                                         # real: checks and plans only, nothing moves
    .venv/bin/python -m fr3.cams.calibrate --go --confirm "at the e-stop"          # real: moves, photographs, solves

The racket holder carries two printed STags (HD21): id 8 (70 mm) on the hitting side and id 9 (56 mm) on the lid. The CAD
(fr3/cad/out/holder.json = fr3/sim/spec.py) says where they sit, but the holder is bolted on TURNED -90 deg about the
flange axis (MOUNT_TURN_DEG; measured 2026-12-05 from calibration 20261205-001014: the CAD turned -90 deg lands within
3.1 mm / 0.8 deg of the solved tag, +90 and 180 are 39-54 mm off). The planner's sim racket is turned the same way.

  1. Find   Skipped when an earlier real calibration knows roughly where the camera is (--find forces it). Otherwise
            the arm shows tag 8 to 10 directions in turn, stopping at the first clear sighting.
  2. Look   Poses where that camera sees tag 8 big, square-on enough, nothing in the way; a clear tour through them.
            At every pose: a picture, then the wrist turned 180 deg for the other tag. If neither turn saw a tag, the
            wrist tries 90 and 270 deg. Every turn is checked in the sim like every other move.
  3. Back   The way it came, to where it started.
  4. Solve  Camera (6) + tag 8 on the flange (6, held near the turned CAD) + tag 9 (6, held near the CAD's place
            relative to tag 8: the two halves are assumed flush) + lens (focal, centre, k1). A quarter of the pictures
            are held out. Pass (RULES.md): held-out error under 2 px and under 5 mm (the pixel miss at the tag's
            distance). Also reported: the distance between the two tag centres, against the CAD's 65.8 mm.

Pictures are raw sensor frames (1280x720, NOT the dashboard's turned view). While this runs it owns the camera and
keeps out/fr3/cams/live/<label>.jpg fresh with the tags outlined, so the dashboard shows what it sees. Stop
fr3.cams.stream first. Real moves are slow (10 deg/s at most on any joint), start with a spoken warning, and stop on
Ctrl-C (StopMotion).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from fr3.dash import calib, paths
from fr3.dash.robot import Arm
from fr3.dash.world import mount_T
from fr3.sim import spec as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "fr3" / "cams" / "calib"
W, H = 1280, 720
F_GUESS = 1040.0                   # px at 1280x720: the same ELP model on the SO-101 rig (stag_cal 20261112)
MOUNT_TURN_DEG = -90.0             # the holder as bolted on, about the flange axis, from the CAD's orientation
TURN = calib.se3([0, 0, 0], [0, 0, np.radians(MOUNT_TURN_DEG)])
FRONT, BACK = S.HOLDER_TAG_ID, S.BACK_TAG_ID
MARKERS = {FRONT: {"size": S.HOLDER_TAG_MM / 1000, "T": TURN @ mount_T("racket-holder"), "name": "hitting side"},
           BACK: {"size": S.BACK_TAG_MM / 1000, "T": TURN @ mount_T("racket-holder-back"), "name": "lid"}}
TAG_ID, SIZE, T_FM_CAD = FRONT, MARKERS[FRONT]["size"], MARKERS[FRONT]["T"]
BACK_REL_CAD = calib.inv(MARKERS[FRONT]["T"]) @ MARKERS[BACK]["T"]   # tag 9 seen from tag 8, flush halves
CAD_GAP_MM = float(np.linalg.norm(BACK_REL_CAD[:3, 3]) * 1000)
MARKER_SIGMA = (0.001, 1.0)        # m, deg: tag 8 off the turned CAD before it costs a pixel
BACK_SIGMA = (0.003, 3.0)          # m, deg: tag 9 off its CAD place relative to tag 8 (it sits on the lid, which follows the handle)
CENTRE_SIGMA_PX = 15.0             # lens centre off the middle before it costs a pixel (sim seed 2 let it go 35 px)
KEEP_AWAY = 0.03                   # m of spare around every link and the racket in every check
STEP_DEG = 2.0                     # straight moves are checked this often
POSES, HELD_FRAC, MIN_VIEWS, REPLAN_AT = 18, 0.25, 10, 8
REACH_OUT, REACH_HOME_DEG = True, (0.0, -140.0, -80.0, 40.0, 90.0, 90.0)  # also look around the bounce home
J1_SPAN = 45.0                     # deg: the base turns at most this far from where it starts
LOOK_MIN_SIDE, LOOK_TILT, DIST_WEIGHT = 40.0, 50.0, 8.0   # waypoint strategy: smallest tag 8 (px), steepest view (deg), weight on spreading distance
FRAMES, CORNERS = 8, "refined"     # frames averaged at each still pose; which corners the solve uses: raw | refined
MAX_DEG_S, CAL_DEG_S, SETTLE_S = 60.0, 45.0, 0.8  # deg/s cap, deg/s used (was 10: a wrist half-turn took 34 s), s
# Faster moves end in the same SETTLE_S hold before any picture; the user allowed far faster joints (2026-12-06).
FIND_DIRS = [(az, el) for el in (10.0, 35.0) for az in range(0, 360, 72)]
N_PRIOR = 14                       # prior rows at the end of the residual: tag 8 (6), tag 9 (6), lens centre (2)


def _quat_z(deg):
    return np.array([np.cos(np.radians(deg) / 2), 0, 0, np.sin(np.radians(deg) / 2)])


def turn_racket(m: mujoco.MjModel) -> None:
    """Turn the sim's racket (holder, tags, blade) the way the real one is bolted on. tool0 and the racket body share
    a frame on wrist3 (both at z 0.1, unrotated), so this is a turn about the flange axis."""
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "paddle")
    if b < 0:
        raise ValueError("the scene has no racket body named 'paddle'")
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, _quat_z(MOUNT_TURN_DEG), m.body_quat[b].copy())
    m.body_quat[b] = q


# -- the lens --------------------------------------------------------------------------------------------------

def K_of(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def project(lens, p):
    """lens = (f, cx, cy, k1, k2); p in the camera frame (OpenCV axes)."""
    f, cx, cy, k1, k2 = lens
    z = np.maximum(p[:, 2], 1e-6)
    x, y = p[:, 0] / z, p[:, 1] / z
    r2 = x * x + y * y
    d = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * x * d + cx, f * y * d + cy], 1)


def undistort(lens, px):
    """Pixels -> pixels of the same lens with no distortion (a few fixed-point steps)."""
    f, cx, cy, k1, k2 = lens
    xd, yd = (px[:, 0] - cx) / f, (px[:, 1] - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / d, yd / d
    return np.stack([f * x + cx, f * y + cy], 1)


def marker_in_camera(lens, px, size=SIZE):
    """T_cm from one picture's four corners (the better of the two readings a flat square has)."""
    return calib._pnp(K_of(*lens[:3]), calib.corners(size), undistort(lens, px))[0]


def camera_guess(views, lens):
    """A rough camera from single pictures and the CAD: the median of the per-tag estimates."""
    est = []
    for _, T_bf, obs, _ in views:
        for mid, px in obs.items():
            M = MARKERS[mid]
            for T_cm in calib._pnp(K_of(*lens[:3]), calib.corners(M["size"]), undistort(lens, px))[:1]:
                est.append(T_bf @ M["T"] @ calib.inv(T_cm))
    if not est:
        return None
    pos = np.array([E[:3, 3] for E in est])
    return est[int(np.argmin(np.linalg.norm(pos - np.median(pos, 0), axis=1)))]


# -- the solve ----------------------------------------------------------------------------------------------
# A view is (joints, T_bf, {tag id: 4x2 corners}, picture name).

def _se3_vec(T):
    return np.r_[T[:3, 3], Rot.from_matrix(T[:3, :3]).as_rotvec()]


def _unpack(x):
    return calib.se3(x[:3], x[3:6]), calib.se3(x[6:9], x[9:12]), calib.se3(x[12:15], x[15:18]), x[18:23]


def solve(views, lens0, T_bc0=None, fix_lens=False):
    """Camera in base, both tags on the flange, lens."""
    if T_bc0 is None:
        T_bc0 = camera_guess(views, lens0)
    if T_bc0 is None:
        raise ValueError("no tag in any picture")
    rf = Rot.from_matrix(MARKERS[FRONT]["T"][:3, :3])
    rb = Rot.from_matrix(BACK_REL_CAD[:3, :3])

    def resid(x):
        Tc, Tf, Tb, lens = _unpack(x)
        Tm = {FRONT: Tf, BACK: Tb}
        r = [(project(lens, calib.to_camera(Tc, T, Tm[mid], calib.corners(MARKERS[mid]["size"]))) - px).ravel()
             for _, T, obs, _ in views for mid, px in obs.items()]
        df = (Tf[:3, 3] - MARKERS[FRONT]["T"][:3, 3]) / MARKER_SIGMA[0]
        af = np.degrees((Rot.from_matrix(Tf[:3, :3]) * rf.inv()).as_rotvec()) / MARKER_SIGMA[1]
        rel = calib.inv(Tf) @ Tb
        db = (rel[:3, 3] - BACK_REL_CAD[:3, 3]) / BACK_SIGMA[0]
        ab = np.degrees((Rot.from_matrix(rel[:3, :3]) * rb.inv()).as_rotvec()) / BACK_SIGMA[1]
        dc = (lens[1:3] - (W / 2, H / 2)) / CENTRE_SIGMA_PX
        return np.concatenate(r + [df, af, db, ab, dc])

    L = np.asarray(lens0, float).copy()
    L[4] = 0.0  # k2 held at 0: one small tag never fills enough of the frame to tell it from k1 (sim seed 2: -0.68)
    eps = 1e-9
    if fix_lens:
        llo, lhi = L - eps, L + eps
    else:
        llo = np.r_[0.6 * L[0], 0.3 * W, 0.3 * H, -1.0, -eps]
        lhi = np.r_[1.6 * L[0], 0.7 * W, 0.7 * H, 1.0, eps]
    lo, hi = np.r_[[-np.inf] * 18, llo], np.r_[[np.inf] * 18, lhi]
    x0 = np.r_[_se3_vec(T_bc0), _se3_vec(MARKERS[FRONT]["T"]), _se3_vec(MARKERS[BACK]["T"]), L]
    x0 = np.clip(x0, lo + 1e-12, hi - 1e-12)
    s = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, max_nfev=3000)
    Tc, Tf, Tb, lens = _unpack(s.x)
    return {"T_bc": Tc, "T_fm": Tf, "T_bm": Tb, "lens": lens, "fit_px": calib.rms_px(resid(s.x)[:-N_PRIOR])}


def view_error(sol, view):
    """RMS pixel miss of one view, all its tags."""
    Tm = {FRONT: sol["T_fm"], BACK: sol["T_bm"]}
    _, T, obs, _ = view
    r = [project(sol["lens"], calib.to_camera(sol["T_bc"], T, Tm[mid], calib.corners(MARKERS[mid]["size"]))) - px
         for mid, px in obs.items()]
    return calib.rms_px(np.concatenate(r))


def score(sol, views):
    """Held-out pictures: pixel miss, and that miss in mm at the tag's distance (what a ball position would suffer)."""
    Tm = {FRONT: sol["T_fm"], BACK: sol["T_bm"]}
    lens, res, mm, by_tag = sol["lens"], [], [], {FRONT: [], BACK: []}
    for _, T, obs, _ in views:
        for mid, px in obs.items():
            pc = calib.to_camera(sol["T_bc"], T, Tm[mid], calib.corners(MARKERS[mid]["size"]))
            r = project(lens, pc) - px
            res.append(r)
            by_tag[mid].append(r)
            mm.append(np.linalg.norm(r, axis=1) * pc[:, 2] / lens[0] * 1000)
    mm = np.concatenate(mm) if mm else np.array([np.inf])
    px_rms = calib.rms_px(np.concatenate(res)) if res else np.inf
    mm_rms = float(np.sqrt((mm ** 2).mean()))
    return {"px": px_rms, "mm": mm_rms, "mm_worst": float(mm.max()),
            "px_by_tag": {str(k): (calib.rms_px(np.concatenate(v)) if v else None) for k, v in by_tag.items()},
            "pass": bool(px_rms < calib.PASS_PX and mm_rms < calib.PASS_MM)}


# -- reading the tags ----------------------------------------------------------------------------------------

def detect(img_bgr):
    """Every STag HD21 in the picture: [(id, 4x2 corners in calib.corners order, pixel centres at +0.5)]."""
    import cv2
    import stag
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    c, ids, _ = stag.detectMarkers(g, 21)
    if ids is None:
        return []
    return [(int(i), np.asarray(k, float).reshape(4, 2) + 0.5) for k, i in zip(c, np.ravel(ids))]


def find_markers(img_bgr):
    """{tag id: corners} for our two tags only."""
    return {i: k for i, k in detect(img_bgr) if i in MARKERS}


def side_px(px):
    return float(min(np.linalg.norm(px[i] - px[i - 1]) for i in range(4)))


def refine_corners(gray, px, half=4.0, step=0.25, samples=24):
    """Subpixel corners: each of the 4 outer edges of the tag's black square is found along its normal (the strongest
    brightness step, to a quarter pixel, then a parabola), a straight line is fitted through those edge points, and
    each corner is where its two edges meet. Corners in and out are in pixel-centre-at-+0.5 convention."""
    from scipy.ndimage import map_coordinates
    g = gray.astype(np.float32)
    c = np.asarray(px, float) - 0.5  # to array coordinates (pixel centres at integers)
    centre = c.mean(0)
    lines = []
    offs = np.arange(-half, half + 1e-9, step)
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if n @ (centre - (a + b) / 2) < 0:  # normal points into the tag (dark side)
            n = -n
        pts = []
        for t in np.linspace(0.12, 0.88, samples):
            p0 = a + (b - a) * t
            xy = p0[None] + offs[:, None] * n[None]
            prof = map_coordinates(g, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
            gr = -np.gradient(prof)  # light outside -> dark inside: positive step going inwards
            k = int(np.argmax(gr))
            if 0 < k < len(gr) - 1 and gr[k] > 4.0:
                den = gr[k - 1] - 2 * gr[k] + gr[k + 1]
                sub = 0.5 * (gr[k - 1] - gr[k + 1]) / den if den != 0 else 0.0
                pts.append(p0 + n * (offs[k] + sub * step))
        if len(pts) < samples // 2:
            return np.asarray(px, float)  # not enough edge: keep the detector's corners
        P = np.array(pts)
        m = P.mean(0)
        u = np.linalg.svd(P - m)[2][0]  # direction of the fitted line
        lines.append((m, u))
    out = []
    for i in range(4):  # corner i is where edge i-1 (ending at it) meets edge i (starting at it)
        (m1, u1), (m2, u2) = lines[i - 1], lines[i]
        A = np.array([u1, -u2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return np.asarray(px, float)
        s_ = np.linalg.solve(A, m2 - m1)
        out.append(m1 + u1 * s_[0])
    out = np.array(out) + 0.5
    if np.abs(out - px).max() > 3.0:  # refinement wandered off: not trusted
        return np.asarray(px, float)
    return out


def observe(frames):
    """Tags over several frames of a still pose: median raw corners, median refined corners, and the jitter."""
    import cv2
    raw, ref = {}, {}
    for img in frames:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        for i, k in find_markers(img).items():
            raw.setdefault(i, []).append(k)
            ref.setdefault(i, []).append(refine_corners(gray, k))
    need = max(1, len(frames) // 2)  # seen in at least half the frames
    obs_raw = {i: np.median(v, 0) for i, v in raw.items() if len(v) >= need}
    obs_ref = {i: np.median(ref[i], 0) for i in obs_raw}
    stats = {str(i): {"frames": len(raw[i]),
                      "jitter_raw_px": float(np.sqrt(np.mean(np.var(np.array(raw[i]), 0).sum(-1)))) if len(raw[i]) > 1 else None,
                      "jitter_refined_px": float(np.sqrt(np.mean(np.var(np.array(ref[i]), 0).sum(-1)))) if len(ref[i]) > 1 else None,
                      "refine_shift_px": float(np.abs(obs_ref[i] - obs_raw[i]).max())}
             for i in obs_raw}
    return obs_raw, obs_ref, stats


def describe(obs):
    return ", ".join(f"tag {i} {side_px(k):.0f} px" for i, k in sorted(obs.items())) or "no tag"


# -- planning, all in the sim ----------------------------------------------------------------------------

class Planner:
    def __init__(self, seed=0):
        arm = Arm(paths.SCENE)
        turn_racket(arm.m)
        self.arm = arm.keep_away(KEEP_AWAY)
        self.d = self.arm.fresh()
        self.rng = np.random.default_rng(seed)
        self.q0 = None

    def begin(self, q):
        """Where the arm starts. Link pairs already inside the spare there (the folded wrist) may stay close,
        but never touch; anything else keeps the full spare."""
        self.q0 = np.asarray(q, float)
        # the client's keep-out guard, a little stricter: plan nothing it would stop (2026-12-15: a planned way went to
        # 30 mm over the table, the guard braked there and the calibration was lost after 6 poses)
        from fr3.comms.guard import FLOOR_M, MARGIN, NEAR, Guard
        if getattr(self, "guard", None) is None:
            self.guard = Guard(margin=MARGIN + 0.003, near=NEAR + 0.001, floor_m=FLOOR_M + 0.010)
        self.guard.begin(np.degrees(self.q0))
        a = self.arm
        self.d.qpos[a.qadr] = self.q0
        mujoco.mj_kinematics(a.m, self.d)
        mujoco.mj_comPos(a.m, self.d)
        mujoco.mj_collision(a.m, self.d)
        self_pairs = {p for p in a._contacts(self.d) if p[0] in a.root and p[1] in a.root}
        if REACH_OUT:  # the bounce home folds two wrist links 12 mm apart: let that pair stay close (never touch) too,
            # or no pose near it passes and the far side is never seen (2026-12-06: none of 24 reached past x 0.40 m)
            self.d.qpos[a.qadr] = np.radians(REACH_HOME_DEG)
            mujoco.mj_kinematics(a.m, self.d)
            mujoco.mj_comPos(a.m, self.d)
            mujoco.mj_collision(a.m, self.d)
            own = a.root | {a.base}  # the upper arm also folds 17 mm over the base there: allowed close, never touching
            self_pairs |= {p for p in a._contacts(self.d) if p[0] in own and p[1] in own}
            self.d.qpos[a.qadr] = self.q0
            mujoco.mj_kinematics(a.m, self.d)
        a.near_ok |= self_pairs
        a.rest_contacts = a._contacts(a.fresh())
        return self_pairs

    def T(self, q):
        return self.arm.fk(self.d, q)

    def clear(self, q):
        q = np.asarray(q, float)
        lo = np.minimum(self.arm.lo + 0.05, self.q0 - 1e-6)  # it may start inside the margin (folded elbow at -148),
        hi = np.maximum(self.arm.hi - 0.05, self.q0 + 1e-6)  # but never go further in than it started
        if (q < lo).any() or (q > hi).any():
            return False
        T = self.T(q)
        if T[2, 3] < 0.15 or np.hypot(*T[:2, 3]) > 0.62:  # flange 15 cm over the table plane, inside the reach we know
            return False
        if abs(np.degrees(q[0] - self.q0[0])) > J1_SPAN + 1:
            return False
        if not self.arm.clear(self.d, q):
            return False
        g = getattr(self, "guard", None)
        return g is None or not g.why(np.degrees(q))

    def way_clear(self, a, b):
        n = max(2, int(np.degrees(np.abs(b - a).max()) / STEP_DEG) + 1)
        return all(self.clear(a + (b - a) * s) for s in np.linspace(1 / n, 1, n))

    def turned(self, q, deg):
        """q with the wrist (joint 6) turned by deg, either way round, if the turn is clear; else None."""
        for d in (deg, deg - 360 if deg > 0 else deg + 360):
            t = np.array(q, float)
            t[5] += np.radians(d)
            if self.arm.lo[5] + 0.05 <= t[5] <= self.arm.hi[5] - 0.05 and self.way_clear(np.asarray(q, float), t):
                return t
        return None

    def _random(self, centre, wide):
        a, r = self.arm, self.rng
        q = centre + r.uniform(-1, 1, 6) * np.radians([J1_SPAN, 40, 45, 90, 90, 170]) * wide
        q[0] = self.q0[0] + np.clip(q[0] - self.q0[0], -np.radians(J1_SPAN), np.radians(J1_SPAN))
        return np.clip(q, a.lo + 0.06, a.hi - 0.06)

    def hidden(self, q, T_bc, mid=FRONT):
        """Anything between the camera and the tag (and its white edge)?"""
        a, d = self.arm, self.d
        Tq = self.T(q)
        Wb = a.base_T(d)
        eye = (Wb @ T_bc)[:3, 3]
        M = Wb @ Tq @ MARKERS[mid]["T"]
        h = MARKERS[mid]["size"] / 2 * 1.3
        groups, geom = np.array([1, 1, 1, 0, 0, 0], np.uint8), np.zeros(1, np.int32)
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                ray = M[:3, 3] + M[:3, 0] * x * h + M[:3, 1] * y * h - eye
                far = np.linalg.norm(ray)
                hit = mujoco.mj_ray(a.m, d, eye, ray / far, groups, 1, -1, geom)
                if 0 <= hit < far - 0.015:
                    return True
        return False

    def sees(self, q, T_bc, lens, mid, min_side=30.0):
        M = MARKERS[mid]
        return (calib.visible(K_of(*lens[:3]), M["size"], T_bc, M["T"], self.T(q), W, H, max_tilt_deg=55.0, min_side_px=min_side)
                and not self.hidden(q, T_bc, mid))

    def find_poses(self, start):
        """One clear pose per direction in FIND_DIRS, tag 8 facing it within 20 deg."""
        out = []
        for az, el in FIND_DIRS:
            want = np.array([np.cos(np.radians(el)) * np.cos(np.radians(az)), np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el))])
            for k in range(20000):
                q = self._random(start, 0.4 + 0.6 * (k % 3) / 2)
                n = (self.T(q) @ T_FM_CAD)[:3, 2]  # the printed face looks along +z of the tag frame
                if n @ want >= np.cos(np.radians(20)) and self.clear(q):
                    out.append(q)
                    break
        return out

    def look_poses(self, start, T_bc, lens, n=70):
        """Poses where tag 8 is seen well; each knows whether the wrist can turn 180 and whether tag 9 is seen then."""
        found, tries = [], 0
        while len(found) < n and tries < 60000:
            tries += 1
            # every other try is around the bounce home too (2026-12-06, user: poses out where the ball flies, the far
            # side of the table): around the start alone the flange stayed at x <= 0.41 m; the bounce paddle is at 0.68
            centre = start if tries % 2 or not REACH_OUT else np.radians(REACH_HOME_DEG)
            q = self._random(centre, 0.35 + 0.65 * (tries % 3) / 2)
            if not calib.visible(K_of(*lens[:3]), SIZE, T_bc, T_FM_CAD, self.T(q), W, H, max_tilt_deg=LOOK_TILT, min_side_px=LOOK_MIN_SIDE):
                continue
            if self.clear(q) and not self.hidden(q, T_bc):
                found.append(q)
        # spread: each next pose the least like those taken. Distance from the camera counts most: pictures all at
        # one distance cannot tell a longer lens from a camera further back (sim seed 4: focal +3.4%, camera 38 mm off).
        cam = T_bc[:3, 3]
        feat = []
        for q in found:
            M = self.T(q) @ T_FM_CAD
            feat.append(np.r_[M[:3, 3] * 3, M[:3, 2], DIST_WEIGHT * np.linalg.norm(M[:3, 3] - cam)])
        feat = np.array(feat) if feat else np.zeros((0, 7))
        take = [0] if found else []
        while len(take) < min(POSES + 12, len(found)):
            dist = np.min(np.linalg.norm(feat[:, None] - feat[take][None], axis=2), axis=1)
            take.append(int(dist.argmax()))
        return [found[i] for i in take]

    def expect(self, route, T_bc, lens):
        """For the plan printout: in how many poses each tag should be seen, at 0 and at 180 deg of wrist."""
        n8 = n9 = flips = 0
        for q in route:
            n8 += self.sees(q, T_bc, lens, FRONT)
            t = self.turned(q, 180)
            if t is not None:
                flips += 1
                n9 += self.sees(t, T_bc, lens, BACK, 25.0)
        return {"poses": len(route), "tag8": n8, "turns": flips, "tag9_after_turn": n9}

    def tour(self, at, poses, limit):
        """Nearest next pose that a straight checked move reaches; never a pose it cannot leave."""
        left, path = list(poses), []
        while left and len(path) < limit:
            left.sort(key=lambda q: np.abs(q - at).max())
            for i, q in enumerate(left):
                if self.way_clear(at, q):
                    path.append(left.pop(i))
                    at = path[-1]
                    break
            else:
                break
        return path


# -- the arm and the camera: sim stand-ins and the real ones -----------------------------------------------

class Eye2:
    """The scene with both printed STags on the (turned) racket, rendered at the sensor's size."""

    def __init__(self, T_marks: dict):
        import cv2
        so101 = str(ROOT / "so101")
        if so101 not in sys.path:
            sys.path.insert(0, so101)
        from sim.fiducials import BORDER, marker
        spec = mujoco.MjSpec.from_file(str(paths.SCENE))
        body = spec.body("wrist3_link")
        for mid, T_fm in T_marks.items():
            size = MARKERS[mid]["size"]
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            cv2.imwrite(f.name, cv2.cvtColor(marker(mid, 21, 600), cv2.COLOR_GRAY2RGB))
            spec.add_texture(name=f"tag{mid}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=f.name)
            mat = spec.add_material(name=f"tag{mid}", specular=0, shininess=0)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"tag{mid}"
            half = size / 2 * (1 + 2 * BORDER)
            me = spec.add_mesh(name=f"card{mid}")
            V = [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
            uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
            me.uservert = np.array(V + [[x, y, -0.0006] for x, y, _ in V]).ravel()
            me.usertexcoord = np.array(uv + uv, float).ravel()
            me.userface = np.array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5,
                                    2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7])
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, T_fm[:3, :3].ravel())
            body.add_geom(name=f"card{mid}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"card{mid}", material=f"tag{mid}",
                          pos=np.array([0, 0, 0.1]) + T_fm[:3, 3], quat=q, contype=0, conaffinity=0, mass=0, group=2)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
        self.m = spec.compile()
        turn_racket(self.m)
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.sitegroup[4] = 0

    def close(self):
        self.r.close()


class SimRig:
    """The sim arm moves exactly; a hidden camera renders both printed tags. Optionally writes the same overlay
    picture the real run shows on the dashboard (live=label)."""

    def __init__(self, seed, live=None):
        r = np.random.default_rng(seed + 100)
        az, dist, h = r.uniform(-60, 60) + 200.0, r.uniform(1.0, 1.4), r.uniform(0.15, 0.55)
        eye = np.array([dist * np.cos(np.radians(az)), dist * np.sin(np.radians(az)), h])
        look = np.array([0.0, 0.0, 0.25]) + r.normal(0, 0.05, 3)
        z = (look - eye) / np.linalg.norm(look - eye)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Tbc = np.eye(4); Tbc[:3, :3] = np.stack([x, y, z], 1); Tbc[:3, 3] = eye
        T_f = T_FM_CAD @ calib.se3(r.normal(0, 0.0004, 3), np.radians(r.normal(0, 0.3, 3)))
        T_b = T_f @ BACK_REL_CAD @ calib.se3(r.normal(0, 0.001, 3), np.radians(r.normal(0, 1.0, 3)))
        self.truth = {"T_bc": Tbc, "T_fm": T_f, "T_bm": T_b, "f": F_GUESS * r.uniform(0.94, 1.06)}
        self.eye = Eye2({FRONT: T_f, BACK: T_b})
        self.arm = Arm(paths.SCENE)
        turn_racket(self.arm.m)
        self.d = self.arm.fresh()
        self.q = np.radians([45.01, -1.07, -147.96, -122.22, -25.0, 0.0])  # folded, as the arm usually waits
        m = self.eye.m
        Tw = self.arm.base_T(self.d) @ Tbc
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, (Tw[:3, :3] @ np.diag([1, -1, -1])).ravel())
        m.cam_pos[0], m.cam_quat[0], m.cam_mode[0], m.cam_bodyid[0] = Tw[:3, 3], qt, 0, 0
        m.cam_fovy[0] = np.degrees(2 * np.arctan(H / 2 / self.truth["f"]))
        self.live, self.status, self.moving = live, {"step": "starting", "detail": "", "pictures": 0}, False

    def note(self, step, detail="", pictures=None):
        self.status.update(step=step, detail=detail)
        if pictures is not None:
            self.status["pictures"] = pictures
        self._show()

    def joints(self):
        return self.q.copy()

    def move(self, path):
        a, b = self.q.copy(), np.asarray(path[-1], float)
        if self.live:  # a few in-between pictures so the dashboard shows it moving
            self.moving = True
            for s in np.linspace(0.25, 1, 4):
                self.q = a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
                self._show(force=True)
            self.moving = False
        self.q = b

    def picture(self):
        e = self.eye
        e.d.qpos[self.arm.qadr] = self.q
        mujoco.mj_forward(e.m, e.d)
        e.r.update_scene(e.d, 0, e.opt)
        import cv2
        img = cv2.cvtColor(e.r.render(), cv2.COLOR_RGB2BGR)
        self._last = img
        return img

    def pictures(self, n):
        base = self.picture().astype(np.float32)
        rng = np.random.default_rng(len(getattr(self, "_shots", [])))
        self._shots = getattr(self, "_shots", []) + [1]
        return [np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8) for _ in range(n)]

    def _show(self, force=False):
        if not self.live:
            return
        img = self.picture()
        write_overlay(img, self.live, self.status, self.moving, turn=False)

    def close(self):
        self.eye.close()


def write_overlay(img, label, status, moving, turn=True):
    """The dashboard's picture: (turned upright,) every STag outlined with its id, corners and size, and what the
    calibration is doing. Written atomically to out/fr3/cams/live/<label>.jpg."""
    import cv2
    hits = detect(img)
    up = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) if turn else img.copy()
    hh = img.shape[0]
    tf = (lambda p: np.stack([hh - 1 - p[:, 1], p[:, 0]], 1)) if turn else (lambda p: p)
    green, amber = (60, 200, 60), (0, 170, 255)
    for i, k in hits:
        u = tf(k - 0.5)
        col = green if i in MARKERS else amber
        cv2.polylines(up, [u.astype(np.int32).reshape(-1, 1, 2)], True, col, 3, cv2.LINE_AA)
        for n, pt in enumerate(u):
            cv2.circle(up, tuple(pt.astype(int)), 6, col, -1, cv2.LINE_AA)
            cv2.putText(up, str(n), tuple((pt + (8, -8)).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        top = u[np.argmin(u[:, 1])]
        name = MARKERS[i]["name"] if i in MARKERS else "not ours"
        text = f"STag id {i} ({name})  {side_px(k):.0f} px"
        org = tuple((top + (-80, -18)).astype(int))
        cv2.putText(up, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(up, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
    seen = sorted(i for i, _ in hits if i in MARKERS)
    lines = [f"CALIBRATING  {status['step']}  {status['detail']}",
             f"pictures with a tag: {status['pictures']}   " + (("seen: " + ", ".join(f"id {i}" for i in seen)) if seen else "no tag seen"),
             "moving" if moving else "holding"]
    cv2.rectangle(up, (0, 0), (up.shape[1], 30 + 30 * len(lines)), (50, 67, 27), -1)  # #1b4332 in OpenCV's blue-green-red order
    for n, s_ in enumerate(lines):
        cv2.putText(up, s_, (14, 34 + 30 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (233, 242, 246), 2, cv2.LINE_AA)
    live = ROOT / "out" / "fr3" / "cams" / "live"
    live.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(live / f"{label}.tmp.jpg"), up, [cv2.IMWRITE_JPEG_QUALITY, 80])
    os.replace(live / f"{label}.tmp.jpg", live / f"{label}.jpg")



NAMES = {"elp-a": "Camera A", "elp-b": "Camera B"}


def wait_for_pictures(cams: dict, uids: dict, need=40, first_s=15.0, again_s=15.0):
    """Wait until every camera ({label: started AvCam}) has sent `need` pictures. A camera still silent after `first_s` is
    closed and opened once more (2026-12-20: Camera B sent nothing on the first open, right after the picture stream let
    go of it). Still silent: RuntimeError naming it. `cams` is changed in place, so the caller closes what is open."""
    from .avcam import AvCam
    for i, wait in enumerate((first_s, again_s)):
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if min(len(c.recv) for c in cams.values()) >= need:
                return
            time.sleep(0.05)
        slow = [lab for lab, c in cams.items() if len(c.recv) < need]
        if i == 0:
            for lab in slow:
                old = cams[lab]
                old.stop()
                cams[lab] = AvCam("id:" + uids[lab], old.w, old.h, old.rate, label=lab).start()
    names = " and ".join(NAMES.get(lab, lab) for lab in slow)
    said = "; ".join(e["what"] for lab in slow for e in cams[lab].events[-2:])
    raise RuntimeError(f"no pictures from {names} in {first_s + again_s:.0f} s, opened twice"
                       + (f" ({said})" if said else "") + f": unplug {names} and plug it back in, then try again")


class RealRig:
    """The FR3 through fr3.comms.client, and one camera by unique id through fr3.cams.avcam."""

    def __init__(self, host, cam_id, label, speed, ports=None):
        from fr3.comms.jog_in import read
        self.host, self.speed, self.read = host, speed, read
        self.ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (ports or {})
        self.cam_id, self.label, self.c, self.cam = cam_id, label, None, None

    def state(self):
        return self.read(self.host, self.ports)

    def joints(self):
        src = self.c.state.latest[1] if self.c is not None else self.state()
        return np.radians(np.array(src["actual_joint_pos"], float))

    def open_camera(self):
        from .avcam import AvCam
        cams = {self.label: AvCam("id:" + self.cam_id, W, H, 80.0, label=self.label).start()}
        try:  # a camera that sends nothing is opened once more; on failure it is closed again (no helper left holding it)
            wait_for_pictures(cams, {self.label: self.cam_id})
        except BaseException:
            for c in cams.values():
                c.stop()
            raise
        self.cam = cams[self.label]
        self.start_keeper()

    def start_arm(self, lo_deg, hi_deg, confirm):
        from fr3.comms.client import Client, Config, Limits, rpc_proxy
        self.rpc = rpc_proxy(self.host, self.ports["xmlrpc"], 2)
        s = self.state()
        self.mode0 = s["robot_mode"]
        if self.mode0 != 0:
            self.rpc.Mode(0)
            time.sleep(0.3)
        # stale_state 0.25 s, not 0.10: at 10 deg/s that is 2.5 deg unseen at most, inside track_deg; 0.10 s tripped
        # once (2026-12-05) while this process was busy with pictures.
        # track_deg grows with speed: the arm's feedback lags ~0.1 s, so at 45 deg/s it trails the setpoint by ~4.5 deg in a
        # healthy move (2026-12-06: a fixed 4 deg stopped the first 45 deg/s run). 0.15 s of motion, at least 4 deg.
        cfg = Config(transport="udp", legacy_start=True, track_deg=max(4.0, 0.15 * self.speed), stale_state=0.25,
                     limits=Limits(lo=tuple(lo_deg), hi=tuple(hi_deg), vel=self.speed, acc=2 * self.speed))
        self.c = Client(self.host, ports=self.ports, dry_run=False, confirm=confirm, cfg=cfg)
        self.c.connect().start()

    # -- keeping the arm fed, and the dashboard picture --------------------------------------------------------
    # The client stops streaming after 0.5 s without a new target (2026-12-05: planning the look poses took longer,
    # and the first look move was refused). A keeper thread re-sends the hold point whenever no move is running, and
    # draws the dashboard's picture all the time.

    def _keep(self):
        while not self._stop_keeper.is_set():
            with self._mv:
                if not self.moving and self.hold is not None and self.c is not None and not self.c.fault:
                    try:
                        self.c.set_target(self.hold.tolist())
                    except Exception as e:  # noqa: BLE001 - reported by the next move
                        self.keeper_error = str(e)
            self._show()
            time.sleep(0.02)

    def start_keeper(self):
        import threading
        self._mv, self._stop_keeper = threading.Lock(), threading.Event()
        self.moving, self.hold, self.keeper_error = False, None, ""
        self.status, self.lastseen = {"step": "starting", "detail": "", "pictures": 0}, None
        self._keeper = threading.Thread(target=self._keep, daemon=True)
        self._keeper.start()

    def note(self, step, detail="", pictures=None):
        self.status.update(step=step, detail=detail)
        if pictures is not None:
            self.status["pictures"] = pictures

    def _hold(self, q_deg, seconds):
        self.hold = np.asarray(q_deg, float)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.c.fault:
                raise RuntimeError(self.c.fault)
            time.sleep(0.02)

    def move(self, path):
        """Along the checked straight line to path[-1], least-jerk, no joint faster than speed."""
        if self.c.fault:
            raise RuntimeError(self.c.fault)
        a = np.degrees(self.joints())
        b = np.degrees(np.asarray(path[-1], float))
        far = np.abs(b - a).max()
        dur = max(1.0, 1.875 * far / self.speed, np.sqrt(5.774 * far / (2 * self.speed)))
        t0 = time.monotonic()
        with self._mv:
            self.moving = True
        try:
            while True:
                s = min(1.0, (time.monotonic() - t0) / dur)
                sm = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                self.c.set_target((a + (b - a) * sm).tolist())
                if self.c.fault:
                    raise RuntimeError(self.c.fault)
                st = self.c.state.latest[1]
                if s >= 1 and np.abs(np.array(st["actual_joint_pos"]) - b).max() < 0.2 and max(abs(v) for v in st["actual_joint_vel"]) < 0.2:
                    break
                if time.monotonic() - t0 > dur + 10:
                    raise RuntimeError("did not arrive in time")
                time.sleep(0.01)
        finally:
            with self._mv:
                self.hold, self.moving = b, False
        self._hold(b, SETTLE_S)

    def pictures(self, n):
        """n different frames, all taken after the arm settled."""
        out, last = [], None
        t_ask = time.monotonic()
        while len(out) < n:
            t, img = self.cam.latest()
            if t is not None and t > t_ask + 0.03 and t != last:
                out.append(img.copy())
                last = t
            if self.c.fault:
                raise RuntimeError(self.c.fault)
            time.sleep(0.004)
        return out

    def picture(self):
        """The newest frame that started after the arm settled."""
        t_ask = time.monotonic()
        while True:
            t, img = self.cam.latest()
            if t is not None and t > t_ask + 0.03:
                return img
            if self.c.fault:
                raise RuntimeError(self.c.fault)
            time.sleep(0.01)

    def _show(self, every=0.25):
        now = time.monotonic()
        if self.cam is None or now - getattr(self, "_shown", 0) < every:
            return
        self._shown = now
        t, img = self.cam.latest()
        if img is not None:
            try:
                write_overlay(img, self.label, self.status, self.moving)
            except Exception as e:  # noqa: BLE001 - the run goes on without its picture
                self.overlay_error = repr(e)

    def close(self):
        if getattr(self, "_stop_keeper", None) is not None:
            self._stop_keeper.set()
            self._keeper.join(1)
        if self.c is not None:
            self.c.stop()
            if getattr(self, "mode0", 0) != 0:
                self.rpc.Mode(self.mode0)
        if self.cam is not None:
            self.cam.stop()


# -- the run ---------------------------------------------------------------------------------------------

def say(msg, quiet):
    print(">>>", msg, flush=True)
    if not quiet:
        subprocess.Popen(["say", msg])


def last_camera():
    """The camera of the newest real calibration, as a starting guess (it is not trusted beyond that)."""
    files = sorted(paths.CALIBRATION.glob("*.json"))
    for f in reversed(files):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("kind") == "real" and "camera_in_base" in r.get("result", {}) and paths.made_here(r):
            c = r["result"]["camera_in_base"]
            T = np.eye(4)
            T[:3, :3] = Rot.from_quat(c["quat_xyzw"]).as_matrix()
            T[:3, 3] = c["position_m"]
            return T, f.name
    return None, None


def run(rig, planner, out: Path, log, sim_truth=None, find_route=None, T_guess=None, look_route=None):
    import cv2
    lens = np.array([F_GUESS, W / 2, H / 2, 0.0, 0.0])
    start = rig.joints()
    planner.begin(start)
    trail = [start]
    views = []  # (joints, T_bf, {id: corners}, picture name)
    note = getattr(rig, "note", lambda *a, **k: None)

    def save_view(v):
        """Each picture's joints and corners, written as it is taken, so a stopped run keeps them."""
        with open(out / "views.jsonl", "a") as fh:
            fh.write(json.dumps({"file": v[3], "joints_deg": np.degrees(v[0]).round(4).tolist(),
                                 "tags": {str(i): np.round(k, 3).tolist() for i, k in v[2].items()}}) + "\n")

    def shoot(q, why):
        rig.move([q])
        trail.append(rig.joints())
        frames = rig.pictures(FRAMES)
        q_real = rig.joints()
        obs_raw, obs_ref, stats = observe(frames)
        obs = obs_ref if CORNERS == "refined" else obs_raw
        lad, lab = getattr(rig, "ladder", None), getattr(rig, "label", None)
        if lad is not None and not lad.settled(lab):  # real camera: the shortest exposure that reads the tag
            from .exposure import SWITCH_S
            while not obs and lad.up(lab):
                time.sleep(SWITCH_S)
                frames = rig.pictures(FRAMES)
                obs_raw, obs_ref, stats = observe(frames)
                obs = obs_ref if CORNERS == "refined" else obs_raw
            if obs:
                lad.found(lab)
                time.sleep(SWITCH_S)
                f2 = rig.pictures(FRAMES)  # the view is taken at the exposure kept
                r2, f2_ref, s2 = observe(f2)
                if (f2_ref if CORNERS == "refined" else r2):
                    frames, obs_raw, obs_ref, stats = f2, r2, f2_ref, s2
                    obs = obs_ref if CORNERS == "refined" else obs_raw
        k = len(list(out.glob("view-*.jpg")))
        name = f"view-{k:02d}.jpg"
        cv2.imwrite(str(out / name), frames[-1])
        v = (q_real, planner.T(q_real), obs, name)
        if obs:
            views.append(v)
            with open(out / "views.jsonl", "a") as fh:
                fh.write(json.dumps({"file": name, "why": why, "joints_deg": np.degrees(q_real).round(4).tolist(),
                                     "tags_raw": {str(i): np.round(c, 3).tolist() for i, c in obs_raw.items()},
                                     "tags_refined": {str(i): np.round(c, 3).tolist() for i, c in obs_ref.items()},
                                     "stats": stats}) + "\n")
        jit = ", ".join(f"jitter {st['jitter_raw_px']:.2f}->{st['jitter_refined_px']:.2f} px" for st in stats.values()
                        if st["jitter_raw_px"] is not None)
        log(f"  {name} ({why}): {describe(obs)}" + (f" ({jit})" if jit else ""))
        return v

    def visit(q, step, detail):
        """A pose, then the wrist turned 180 for the other tag; if neither saw a tag, 90 and 270."""
        note(step, detail + ", wrist 0", len(views))
        got = [shoot(q, "wrist 0")]
        t = planner.turned(q, 180)
        if t is None:
            log("  wrist 180: not clear here, skipped")
        else:
            note(step, detail + ", wrist 180", len(views))
            got.append(shoot(t, "wrist 180"))
        if not any(v[2] for v in got):
            for d in (90, 270):
                t = planner.turned(q, d)
                if t is None:
                    log(f"  wrist {d}: not clear here, skipped")
                    continue
                note(step, detail + f", wrist {d}", len(views))
                got.append(shoot(t, f"wrist {d}"))
        return [v for v in got if v[2]]

    # 1. find
    T_bc = T_guess
    if T_bc is None:
        route = find_route if find_route is not None else planner.tour(start, planner.find_poses(start), len(FIND_DIRS))
        log(f"find: {len(route)} poses on a clear route (of {len(FIND_DIRS)} directions)")
        for k, q in enumerate(route):
            seen = visit(q, "find", f"pose {k + 1}/{len(route)}")
            big = [v for v in seen if max(side_px(p) for p in v[2].values()) >= 25]
            if big:
                T_bc = camera_guess(big, lens)
                log(f"find: tags seen; camera roughly {np.round(T_bc[:3, 3], 2).tolist()} m from the base")
                break
        if T_bc is None:
            raise RuntimeError("no tag was ever seen: point the camera at the arm, closer, and try again")
    else:
        log(f"look: starting from a known camera, {np.round(T_bc[:3, 3], 2).tolist()} m from the base")

    # 2. look
    def plan_more(T_bc, need):
        route = planner.tour(trail[-1], planner.look_poses(trail[-1], T_bc, lens), need)
        e = planner.expect(route, T_bc, lens)
        log(f"look: {e['poses']} poses planned; expected: tag 8 in {e['tag8']}, wrist can turn 180 in {e['turns']}, "
            f"tag 9 then in {e['tag9_after_turn']}")
        return route

    def camera_from(vs, T_prev):
        """The camera from the pictures so far, lens held at the guess. Used only if it explains every picture to
        3 px and does not jump (2026-12-05: a free-lens re-solve on 8 small tags turned every later pose away)."""
        try:
            s_ = solve(vs, lens, T_prev, fix_lens=True)
        except ValueError:
            return None, "no solution"
        worst = max(view_error(s_, v) for v in vs)
        jump = np.linalg.norm(s_["T_bc"][:3, 3] - T_prev[:3, 3])
        off = np.linalg.norm(s_["T_fm"][:3, 3] - T_FM_CAD[:3, 3])
        if worst > 3.0 or jump > 0.8 or off > 0.01:
            return None, f"worst picture {worst:.1f} px, camera moved {jump:.2f} m, tag 8 {off * 1000:.0f} mm off the CAD"
        return s_["T_bc"], f"worst picture {worst:.1f} px, camera moved {jump:.2f} m"

    note("planning", "poses where the camera sees the tags well", len(views))
    good_cam, visited = T_bc, 0
    route = look_route if look_route is not None else plan_more(T_bc, POSES)  # the printed plan is the one it runs
    i, misses, solved_at = 0, 0, len(views)
    while i < len(route) and visited < POSES:
        seen = visit(route[i], "look", f"pose {visited + 1}/{POSES}")
        i += 1
        visited += 1
        if not seen:
            misses += 1
            log(f"look: no tag at this pose ({misses} in a row)")
        else:
            misses, good_cam = 0, T_bc
        if misses >= 3:
            T_bc, misses = good_cam, 0
            log("look: 3 poses without a tag: back to the last camera estimate that worked; re-planning")
            note("planning", "3 poses missed: re-planning", len(views))
            route, i = plan_more(T_bc, POSES - visited), 0
        elif seen and len(views) >= max(REPLAN_AT, solved_at + REPLAN_AT):
            solved_at = len(views)
            T_new, why = camera_from(views, T_bc)
            if T_new is None:
                log(f"look: re-solve on {len(views)} not trusted ({why}); keeping the plan")
            else:
                T_bc = T_new
                log(f"look: re-solved on {len(views)} ({why}); camera {np.round(T_bc[:3, 3], 2).tolist()} m; re-planning the rest")
                note("planning", "re-planning with the better camera", len(views))
                route, i = plan_more(T_bc, POSES - visited), 0

    # 3. back, the way it came
    log("back: retracing to the start")
    note("back", "retracing to the start", len(views))
    at = rig.joints()
    for q in reversed(trail[:-1]):
        if planner.way_clear(at, start):
            rig.move([start])
            break
        rig.move([q])
        at = q

    # 4. solve
    note("solving", "camera, lens and both tags", len(views))
    if len(views) < MIN_VIEWS:
        raise RuntimeError(f"only {len(views)} pictures with a tag: too few")
    n_held = max(2, int(round(len(views) * HELD_FRAC)))
    rest = np.zeros(len(views), bool)
    rest[np.linspace(1, len(views) - 1, n_held).astype(int)] = True
    fit = [v for v, r in zip(views, rest) if not r]
    held = [v for v, r in zip(views, rest) if r]
    sol = solve(fit, lens, T_bc)
    # A corner read badly (a glint, the racket's edge, a steep view) drags everything: drop pictures that miss by
    # more than 3x the median, once, and refit.
    each = np.array([view_error(sol, v) for v in fit])
    bad = each > max(3 * np.median(each), 1.0)
    dropped = [v[3] for v, b in zip(fit, bad) if b]
    if bad.any() and (~bad).sum() >= MIN_VIEWS - n_held:
        fit = [v for v, b in zip(fit, bad) if not b]
        log(f"solve: dropped {dropped} (miss {np.round(each[bad], 2).tolist()} px vs median {np.median(each):.2f}); refitting")
        sol = solve(fit, sol["lens"], sol["T_bc"])
    sc = score(sol, held)
    rel = calib.inv(sol["T_fm"]) @ sol["T_bm"]
    n9 = sum(BACK in v[2] for v in views)
    q2 = lambda T: Rot.from_matrix(T[:3, :3]).as_quat().tolist()
    res = {"pass": sc["pass"], "px": sc["px"], "mm": sc["mm"], "mm_worst": sc["mm_worst"], "px_by_tag": sc["px_by_tag"],
           "fit_px": sol["fit_px"], "views_fit": len(fit), "views_held_out": len(held), "dropped": dropped,
           "pictures_tag8": sum(FRONT in v[2] for v in views), "pictures_tag9": n9,
           "camera_in_base": {"position_m": sol["T_bc"][:3, 3].tolist(), "quat_xyzw": q2(sol["T_bc"])},
           "marker_on_flange": {"position_m": sol["T_fm"][:3, 3].tolist(), "quat_xyzw": q2(sol["T_fm"])},
           "back_marker_on_flange": {"position_m": sol["T_bm"][:3, 3].tolist(), "quat_xyzw": q2(sol["T_bm"])},
           "mount_turn_deg": MOUNT_TURN_DEG,
           "marker_off_cad_mm": float(np.linalg.norm(sol["T_fm"][:3, 3] - T_FM_CAD[:3, 3]) * 1000),
           "marker_off_cad_deg": float(np.degrees((Rot.from_matrix(sol["T_fm"][:3, :3]) * Rot.from_matrix(T_FM_CAD[:3, :3]).inv()).magnitude())),
           "tag_gap_mm": float(np.linalg.norm(rel[:3, 3]) * 1000), "tag_gap_cad_mm": CAD_GAP_MM,
           "tag9_off_cad_mm": float(np.linalg.norm(rel[:3, 3] - BACK_REL_CAD[:3, 3]) * 1000),
           "tag9_measured": n9 >= 3}
    if sim_truth is not None:
        cm, cd = calib._gap(sol["T_bc"], sim_truth["T_bc"])
        mm_, md = calib._gap(sol["T_fm"], sim_truth["T_fm"])
        bm, bd = calib._gap(sol["T_bm"], sim_truth["T_bm"])
        res["truth"] = {"camera_mm": cm, "camera_deg": cd, "marker_mm": mm_, "marker_deg": md, "back_mm": bm, "back_deg": bd,
                        "f_true": sim_truth["f"], "f_err_pct": float((sol["lens"][0] / sim_truth["f"] - 1) * 100)}
    lensd = dict(zip(["f_px", "cx", "cy", "k1", "k2"], map(float, sol["lens"])))
    views_out = [{"file": v[3], "joints_deg": np.degrees(v[0]).round(3).tolist(),
                  "tags": {str(i): np.round(k, 2).tolist() for i, k in v[2].items()}, "held_out": bool(r)} for v, r in zip(views, rest)]
    note("done", "PASS" if res["pass"] else "FAIL", len(views))
    return res, lensd, views_out


def main(argv=None):
    global POSES, J1_SPAN, LOOK_MIN_SIDE, LOOK_TILT, DIST_WEIGHT, FRAMES, CORNERS
    from fr3.comms.client import CONFIRM, CommsError
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="the whole run in sim, with a hidden camera and rendered tags")
    ap.add_argument("--live", help="sim only: also write the overlay picture as out/fr3/cams/live/<this>.jpg")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--find", action="store_true", help="real: find the camera even if an earlier calibration knows it")
    ap.add_argument("--cam", default="0x21000032e45234", help="AVFoundation unique id (fr3.cams.avcam --list)")
    ap.add_argument("--label", default="elp-a")
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--speed", type=float, default=CAL_DEG_S, help=f"deg/s, at most {MAX_DEG_S}")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--quiet", action="store_true")
    g = ap.add_argument_group("waypoint strategy (for experiments)")
    g.add_argument("--poses", type=int, default=POSES)
    g.add_argument("--j1-span", type=float, default=J1_SPAN, help="deg the base may turn")
    g.add_argument("--min-side", type=float, default=LOOK_MIN_SIDE, help="smallest tag 8 in a look pose, px")
    g.add_argument("--tilt", type=float, default=LOOK_TILT, help="steepest view of tag 8, deg")
    g.add_argument("--dist-weight", type=float, default=DIST_WEIGHT, help="how much spreading distance from the camera counts")
    g.add_argument("--frames", type=int, default=FRAMES, help="frames averaged per still pose")
    g.add_argument("--corners", choices=("raw", "refined"), default=CORNERS)
    g.add_argument("--tag", default="", help="added to the session folder name")
    a = ap.parse_args(argv)
    POSES, J1_SPAN, LOOK_MIN_SIDE, LOOK_TILT = a.poses, a.j1_span, a.min_side, a.tilt
    DIST_WEIGHT, FRAMES, CORNERS = a.dist_weight, max(1, a.frames), a.corners
    if not 0 < a.speed <= MAX_DEG_S:
        raise SystemExit(f"--speed up to {MAX_DEG_S}")
    session = time.strftime("%Y%m%d-%H%M%S")
    out = OUT / (session + (f"-sim{a.seed}" if a.sim else "") + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
        (out / "log.txt").write_text("\n".join(lines) + "\n")

    planner = Planner(a.seed)
    log(f"mount: holder turned {MOUNT_TURN_DEG:+.0f} deg about the flange from the CAD; tags {FRONT} and {BACK}, "
        f"CAD gap between centres {CAD_GAP_MM:.1f} mm")
    if a.sim:
        rig = SimRig(a.seed, live=a.live)
        try:
            res, lensd, views = run(rig, planner, out, log, rig.truth)
        finally:
            rig.close()
        kind, how = "sim", "STags read by the real detector from MuJoCo renders; camera and tags hidden by the sim; no lens distortion in the render."
    else:
        rig = RealRig(a.host, a.cam, a.label, a.speed)
        s = rig.state()
        q = np.array(s["actual_joint_pos"])
        log(f"arm: joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, enabled {s['rbt_enable_state']}, mode {s['robot_mode']}")
        if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
            raise CommsError("not ready: fault, e-stop, collision or not enabled")
        near = planner.begin(np.radians(q))
        if near:
            log(f"start: link pairs {sorted(near)} are inside the {KEEP_AWAY*1000:.0f} mm spare here; they may stay that close, never touch")
        if not planner.arm.clear(planner.d, np.radians(q)):
            log("warning: the sim says the arm touches something (or is near the table) where it stands now")
        T_guess, src = (None, None) if a.find else last_camera()
        route = look = None
        lens0 = np.array([F_GUESS, W / 2, H / 2, 0, 0])
        if T_guess is not None:
            log(f"plan: camera guess from {src}: {np.round(T_guess[:3, 3], 2).tolist()} m from the base")
            look = planner.tour(np.radians(q), planner.look_poses(np.radians(q), T_guess, lens0), POSES)
            e = planner.expect(look, T_guess, lens0)
            log(f"plan: {e['poses']} look poses on a clear route; expected: tag 8 in {e['tag8']}, wrist can turn 180 in "
                f"{e['turns']}, tag 9 then in {e['tag9_after_turn']}")
            for k, r in enumerate(look):
                log(f"  look {k}: joints {np.degrees(r).round(1).tolist()}  flange {np.round(planner.T(r)[:3, 3] * 1000).astype(int).tolist()} mm")
        else:
            route = planner.tour(np.radians(q), planner.find_poses(np.radians(q)), len(FIND_DIRS))
            log(f"plan: {len(route)} find poses on a clear route")
        log(f"plan: base turning at most {J1_SPAN:g} deg, joints at most {a.speed:g} deg/s, {KEEP_AWAY*1000:.0f} mm spare, racket turned {MOUNT_TURN_DEG:+.0f} deg in the checks")
        if not a.go:
            log("checks passed. Nothing moved, the camera was not opened. Add --go --confirm \"at the e-stop\" to run.")
            return 0
        if a.confirm != CONFIRM:
            raise SystemExit(f"refusing: pass --confirm {CONFIRM!r}")
        lo = np.degrees(planner.arm.lo) + 3
        hi = np.degrees(planner.arm.hi) - 3
        lo[0], hi[0] = max(lo[0], q[0] - J1_SPAN - 2), min(hi[0], q[0] + J1_SPAN + 2)
        lo, hi = np.minimum(lo, q - 0.5), np.maximum(hi, q + 0.5)  # it may start nearer a limit than the plan goes
        from .exposure import lowest_for_calibration
        with lowest_for_calibration({a.label: a.cam}, log) as ladder:  # the shortest exposure that reads the tag, kept
            rig.ladder = ladder
            rig.open_camera()
            say("Calibrating. The arm will move in 5 seconds. Hands clear.", a.quiet)
            time.sleep(5)  # also lets auto exposure settle
            try:
                rig.start_arm(lo, hi, a.confirm)
                res, lensd, views = run(rig, planner, out, log, find_route=route, T_guess=T_guess, look_route=look)
            except KeyboardInterrupt:
                if rig.c is not None:
                    rig.c.halt()
                log("Ctrl-C: StopMotion sent")
                raise
            finally:
                rig.close()
        kind, how = "real", f"STags {FRONT} and {BACK} read from camera {a.cam} (raw 1280x720 frames); arm angles from the controller."
    strategy = {"seed": a.seed, "poses": POSES, "j1_span": J1_SPAN, "min_side": LOOK_MIN_SIDE, "tilt": LOOK_TILT,
                "dist_weight": DIST_WEIGHT, "frames": FRAMES, "corners": CORNERS}
    rec = {"session": session, "strategy": strategy, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "target": kind, "kind": kind, "how": how,
           "settings": {"family": "STag", "id": FRONT, "size_mm": SIZE * 1000, "mount": "racket-holder", "camera": a.label, "settle_s": SETTLE_S,
                        "mount_turn_deg": MOUNT_TURN_DEG, "back_id": BACK, "back_size_mm": MARKERS[BACK]["size"] * 1000,
                        "camera_id": None if a.sim else a.cam},
           "lens": {"width": W, "height": H, **lensd, "distortion": "k1 (radial)", "from": "fitted with the camera"},
           "limits": {"px": calib.PASS_PX, "mm": calib.PASS_MM}, "result": res, "views": views, "pictures": str(out.relative_to(ROOT)), "void": None}
    (out / "calibration.json").write_text(json.dumps(rec, indent=1))
    log(f"{'PASS' if res['pass'] else 'FAIL'}: held out {res['px']:.2f} px, {res['mm']:.1f} mm (worst {res['mm_worst']:.1f}); "
        f"fit {res['fit_px']:.2f} px on {res['views_fit']}; f {lensd['f_px']:.0f} px; pictures: tag 8 {res['pictures_tag8']}, tag 9 {res['pictures_tag9']}")
    log(f"tags: 8 is {res['marker_off_cad_mm']:.1f} mm / {res['marker_off_cad_deg']:.2f} deg off the turned CAD; centres "
        f"{res['tag_gap_mm']:.1f} mm apart (CAD {CAD_GAP_MM:.1f}); 9 is {res['tag9_off_cad_mm']:.1f} mm off its CAD place"
        + ("" if res["tag9_measured"] else " (fewer than 3 pictures of tag 9: that is the CAD, not a measurement)"))
    if "truth" in res:
        t = res["truth"]
        log(f"sim truth: camera off by {t['camera_mm']:.1f} mm / {t['camera_deg']:.2f} deg, tag 8 {t['marker_mm']:.1f} mm, "
            f"tag 9 {t['back_mm']:.1f} mm, focal {t['f_err_pct']:+.2f}%")
    if kind == "real":
        (paths.CALIBRATION / f"{session}.json").write_text(json.dumps(rec, indent=1))
        log(f"written fr3/calibration/{session}.json")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
