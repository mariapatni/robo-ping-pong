"""Calibrate BOTH cameras against the FR3 in one run, and say how far apart they put the same thing.

    .venv/bin/python -m fr3.cams.stereo_calib --sim --seed 0                        # the whole run in sim, two hidden cameras
    .venv/bin/python -m fr3.cams.stereo_calib                                       # real: checks and plans only, nothing moves
    .venv/bin/python -m fr3.cams.stereo_calib --go --confirm "at the e-stop"        # real: moves, photographs, solves
    .venv/bin/python -m fr3.cams.stereo_calib --resolve out/fr3/cams/calib/<run>    # solve again from a run's saved views

Same tags, same arm moves, same checks as fr3.cams.calibrate (one camera); what is new:

  Every pose photographs with every camera. A pose is planned for the camera that is weakest there; poses that BOTH
  cameras see well come first, because those are the ones that tie the two cameras together.

  Find   only for a camera no earlier calibration knows (Camera B the first time): the find poses are visited until
         that camera has seen a tag clearly. A camera already known is not searched for.

  Solve  two ways, and both are kept:
         alone   each camera with its own copy of the tags on the flange (fr3.cams.calibrate.solve), as if the other
                 camera were not there. Where the two copies differ is the first sign of disagreement.
         joint   ONE pair of tags on the flange for both cameras, each camera its own place and lens. This is the
                 calibration used: the tag is one physical object, so the two cameras must agree on it.

How disagreement is measured (the same way the ball will be: a centre seen by two cameras)
  For every pose where both cameras saw tag 8 (or tag 9), the tag's centre pixel in each picture gives a line of sight.
    ray gap      the shortest distance between the two lines. Zero if the cameras agree; it needs no tag size, no arm.
    crossing     the point closest to both lines, against where the arm's joints say the tag is.
    each alone   each camera's own tag position (from the tag's corners) against the other camera's: A minus B, mm.
  Held-out poses are reported apart from the rest. Pass: each camera passes RULES.md (held out < 2 px, < 5 mm) in the
  joint solve AND the median ray gap on held-out poses is under 5 mm.

How a disagreement is reconciled (a ball, or anything else seen by both)
  The fused point is the one whose picture in each camera lands nearest the pixel that camera saw (least squares in
  PIXELS, not in mm: a far camera's pixel covers more mm, so it counts for less, as it should). The ray gap is reported
  with it. A gap over 3 times the calibration's held-out ray gap (and over 10 mm) means a camera has moved or saw
  something else: then that frame's fused point is not used, and each camera's own estimate is shown instead.
  fr3.cams.ball_agree does this for the ball; the bounce policy's filter (fr3/bounce/core.py) fuses the same way.

Writes fr3/calibration/<session>-<camera>.json, one per camera, in the one-camera format (so everything that reads a
camera's calibration by its id keeps working), each carrying the joint result and a "stereo" block with the
agreement numbers, and out/fr3/cams/calib/<session>-stereo/ with the pictures, views.jsonl and stereo.json.
Stop fr3.cams.stream first and run in tmux (camera permission).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from fr3.dash import calib, hardware, paths

from . import calibrate as C
from .exposure import SWITCH_S

ROOT = C.ROOT
LABELS = {"elp-a": "Camera A", "elp-b": "Camera B"}
POSES_TOTAL = 24          # poses over both cameras (each pose photographs with both)
BOTH_FRAC = 0.5           # at most this share of the poses are picked because both cameras see tag 8
GAP_PASS_MM = 5.0         # median ray gap on held-out poses
FRONT, BACK = C.FRONT, C.BACK


# -- the two cameras' solve ---------------------------------------------------------------------------------------
# views: {label: [(joints, T_bf, {tag: corners}, name)]}; a view's name starts with its pose key "pNN-wDDD".

def pose_key(name: str) -> str:
    return name.split("_")[0]


def solve_joint(views, lens0, T0, fix_lens=False):
    """Each camera's place and lens, ONE pair of tags on the flange for all of them."""
    labs = [k for k in views if views[k]]
    n = len(labs)
    rf = Rot.from_matrix(C.MARKERS[FRONT]["T"][:3, :3])
    rb = Rot.from_matrix(C.BACK_REL_CAD[:3, :3])

    def unpack(x):
        Tc = {lab: calib.se3(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6]) for i, lab in enumerate(labs)}
        o = 6 * n
        Tf, Tb = calib.se3(x[o:o + 3], x[o + 3:o + 6]), calib.se3(x[o + 6:o + 9], x[o + 9:o + 12])
        L = {lab: x[o + 12 + 5 * i:o + 17 + 5 * i] for i, lab in enumerate(labs)}
        return Tc, Tf, Tb, L

    def resid(x, priors=True):
        Tc, Tf, Tb, L = unpack(x)
        Tm = {FRONT: Tf, BACK: Tb}
        r = [(C.project(L[lab], calib.to_camera(Tc[lab], T, Tm[mid], calib.corners(C.MARKERS[mid]["size"]))) - px).ravel()
             for lab in labs for _, T, obs, _ in views[lab] for mid, px in obs.items()]
        if not priors:
            return np.concatenate(r)
        df = (Tf[:3, 3] - C.MARKERS[FRONT]["T"][:3, 3]) / C.MARKER_SIGMA[0]
        af = np.degrees((Rot.from_matrix(Tf[:3, :3]) * rf.inv()).as_rotvec()) / C.MARKER_SIGMA[1]
        rel = calib.inv(Tf) @ Tb
        db = (rel[:3, 3] - C.BACK_REL_CAD[:3, 3]) / C.BACK_SIGMA[0]
        ab = np.degrees((Rot.from_matrix(rel[:3, :3]) * rb.inv()).as_rotvec()) / C.BACK_SIGMA[1]
        dc = [(L[lab][1:3] - (C.W / 2, C.H / 2)) / C.CENTRE_SIGMA_PX for lab in labs]
        return np.concatenate(r + [df, af, db, ab] + dc)

    eps = 1e-9
    lo, hi, x0 = [], [], []
    for lab in labs:
        x0 += list(C._se3_vec(T0[lab]))
        lo += [-np.inf] * 6
        hi += [np.inf] * 6
    x0 += list(C._se3_vec(C.MARKERS[FRONT]["T"])) + list(C._se3_vec(C.MARKERS[BACK]["T"]))
    lo += [-np.inf] * 12
    hi += [np.inf] * 12
    for lab in labs:
        L = np.asarray(lens0[lab], float).copy()
        L[4] = 0.0
        x0 += list(L)
        if fix_lens:
            lo += list(L - eps)
            hi += list(L + eps)
        else:
            lo += [0.6 * L[0], 0.3 * C.W, 0.3 * C.H, -1.0, -eps]
            hi += [1.6 * L[0], 0.7 * C.W, 0.7 * C.H, 1.0, eps]
    lo, hi = np.array(lo), np.array(hi)
    x0 = np.clip(np.array(x0), lo + 1e-12, hi - 1e-12)
    s = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, max_nfev=4000)
    Tc, Tf, Tb, L = unpack(s.x)
    out = {"T_fm": Tf, "T_bm": Tb, "cams": {}}
    for lab in labs:
        r = np.concatenate([(C.project(L[lab], calib.to_camera(Tc[lab], T, {FRONT: Tf, BACK: Tb}[mid],
                                                               calib.corners(C.MARKERS[mid]["size"]))) - px).ravel()
                            for _, T, obs, _ in views[lab] for mid, px in obs.items()])
        out["cams"][lab] = {"T_bc": Tc[lab], "lens": L[lab], "fit_px": calib.rms_px(r)}
    return out


def one(sol, lab):
    """The one-camera solution shape fr3.cams.calibrate's helpers take."""
    c = sol["cams"][lab]
    return {"T_bc": c["T_bc"], "lens": c["lens"], "T_fm": sol["T_fm"], "T_bm": sol["T_bm"], "fit_px": c["fit_px"]}


# -- seeing one point with two cameras ------------------------------------------------------------------------

def ray(T_bc, lens, px):
    """Line of sight (origin, unit direction) in the base frame for one (distorted) pixel."""
    f, cx, cy = lens[:3]
    u, v = C.undistort(lens, np.atleast_2d(np.asarray(px, float)))[0]
    d = T_bc[:3, :3] @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
    return T_bc[:3, 3].copy(), d / np.linalg.norm(d)


def ray_gap(r1, r2):
    """Shortest distance between two lines of sight, and the midpoint of that shortest segment."""
    (o1, d1), (o2, d2) = r1, r2
    w = o1 - o2
    b = d1 @ d2
    den = 1 - b * b
    if den < 1e-9:
        return float(np.linalg.norm(np.cross(w, d1))), (o1 + o2) / 2
    s = (b * (d2 @ w) - (d1 @ w)) / den
    t = ((d2 @ w) - b * (d1 @ w)) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return float(np.linalg.norm(p1 - p2)), (p1 + p2) / 2


def fuse(cams, pixels, start=None):
    """The point whose picture lands nearest each camera's pixel (least squares in pixels). cams: [(T_bc, lens)];
    pixels: [(u, v)]. Returns (point, pixel miss per camera)."""
    rays = [ray(T, L, px) for (T, L), px in zip(cams, pixels)]
    if start is None:
        start = ray_gap(rays[0], rays[1])[1] if len(rays) > 1 else rays[0][0] + rays[0][1]

    def res(p):
        return np.concatenate([C.project(L, (calib.inv(T) @ np.r_[p, 1])[None, :3]).ravel() - np.asarray(px, float)
                               for (T, L), px in zip(cams, pixels)])
    s = least_squares(res, np.asarray(start, float), method="lm")
    r = res(s.x).reshape(-1, 2)
    return s.x, np.linalg.norm(r, axis=1)


def agreement(views, sols, T_bf_of=None):
    """Per pose seen by two cameras: the ray gap between their tag-centre lines of sight, the crossing against the
    arm's own idea of the tag, and each camera's tag position (from corners) A minus B. sols: {label: one-camera sol}."""
    labs = [k for k in sols if k in views]
    if len(labs) < 2:
        return []
    a, b = labs[:2]
    by = {lab: {pose_key(v[3]): v for v in views[lab]} for lab in (a, b)}
    rows = []
    for name in sorted(set(by[a]) & set(by[b])):
        va, vb = by[a][name], by[b][name]
        for mid in (FRONT, BACK):
            if mid not in va[2] or mid not in vb[2]:
                continue
            sa, sb = sols[a], sols[b]
            T_tag = va[1] @ {FRONT: sa["T_fm"], BACK: sa["T_bm"]}[mid]   # where the arm puts the tag (cam A's tag fit)
            T_tag_b = va[1] @ {FRONT: sb["T_fm"], BACK: sb["T_bm"]}[mid]
            ca, cb = _centre(va[2][mid]), _centre(vb[2][mid])
            ra, rb = ray(sa["T_bc"], sa["lens"], ca), ray(sb["T_bc"], sb["lens"], cb)
            gap, mid_pt = ray_gap(ra, rb)
            arm = (T_tag[:3, 3] + T_tag_b[:3, 3]) / 2
            size = C.MARKERS[mid]["size"]
            pa = sa["T_bc"] @ C.marker_in_camera(sa["lens"], va[2][mid], size)
            pb = sb["T_bc"] @ C.marker_in_camera(sb["lens"], vb[2][mid], size)
            rows.append({"pose": name, "tag": mid, "gap_mm": gap * 1e3,
                         "cross_vs_arm_mm": float(np.linalg.norm(mid_pt - arm) * 1e3),
                         "corners_a_minus_b_mm": ((pa[:3, 3] - pb[:3, 3]) * 1e3).round(2).tolist(),
                         "corners_apart_mm": float(np.linalg.norm(pa[:3, 3] - pb[:3, 3]) * 1e3),
                         "a_vs_arm_mm": float(np.linalg.norm(pa[:3, 3] - arm) * 1e3),
                         "b_vs_arm_mm": float(np.linalg.norm(pb[:3, 3] - arm) * 1e3)})
    return rows


def _centre(px):
    """Where a square's two diagonals cross, in pixels (the centre's true picture, unlike the corners' mean)."""
    p = np.asarray(px, float)
    d1, d2 = p[2] - p[0], p[3] - p[1]
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-9:
        return p.mean(0)
    s = np.linalg.solve(A, p[1] - p[0])
    return p[0] + d1 * s[0]


def virtual_balls(truth, sols, labs, n=300, seed=0):
    """Sim only: balls at random places in the play area (table to 60 cm up, in front of the arm), pictured by the TRUE
    cameras (no lens distortion in the sim), placed by the CALIBRATED ones: fused error and ray gap, mm."""
    r = np.random.default_rng(seed)
    P = np.c_[r.uniform(0.25, 0.85, n), r.uniform(-0.35, 0.35, n), r.uniform(0.02, 0.6, n)]
    err, gaps = [], []
    for p in P:
        px = []
        for lab in labs:
            T = truth[lab]["T_bc"]
            pc = (calib.inv(T) @ np.r_[p, 1])[:3]
            px.append(C.project([truth[lab]["f"], C.W / 2, C.H / 2, 0, 0], pc[None])[0])
        cams = [(sols[lab]["T_bc"], sols[lab]["lens"]) for lab in labs]
        q, _ = fuse(cams, px)
        err.append(np.linalg.norm(q - p) * 1e3)
        gaps.append(ray_gap(ray(*cams[0], px[0]), ray(*cams[1], px[1]))[0] * 1e3)
    err, gaps = np.array(err), np.array(gaps)
    return {"n": n, "fused_err_median_mm": float(np.median(err)), "fused_err_p95_mm": float(np.percentile(err, 95)),
            "ray_gap_median_mm": float(np.median(gaps)), "ray_gap_p95_mm": float(np.percentile(gaps, 95))}


def summarise(rows):
    if not rows:
        return None
    g = np.array([r["gap_mm"] for r in rows])
    c = np.array([r["corners_apart_mm"] for r in rows])
    x = np.array([r["cross_vs_arm_mm"] for r in rows])
    return {"n": len(rows), "gap_median_mm": float(np.median(g)), "gap_worst_mm": float(g.max()),
            "corners_apart_median_mm": float(np.median(c)), "corners_apart_worst_mm": float(c.max()),
            "cross_vs_arm_median_mm": float(np.median(x)), "cross_vs_arm_worst_mm": float(x.max()),
            "a_minus_b_mean_mm": np.mean([r["corners_a_minus_b_mm"] for r in rows], 0).round(2).tolist()}


# -- rigs: two cameras ----------------------------------------------------------------------------------------

class SimRig2(C.SimRig):
    """C.SimRig's hidden Camera A and tags, plus a hidden Camera B about 90 deg round the arm from A."""

    def __init__(self, seed, live=None):
        super().__init__(seed, live=None)
        r = np.random.default_rng(seed + 200)
        Ta = self.truth["T_bc"]
        ang = np.radians(r.uniform(70, 110) * (1 if r.random() < 0.5 else -1))
        Rz = Rot.from_rotvec([0, 0, ang]).as_matrix()
        eye = Rz @ Ta[:3, 3] * r.uniform(0.9, 1.15)
        eye[2] = Ta[2, 3] + r.uniform(-0.1, 0.2)
        look = np.array([0.0, 0.0, 0.25]) + r.normal(0, 0.05, 3)
        z = (look - eye) / np.linalg.norm(look - eye)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Tb = np.eye(4); Tb[:3, :3] = np.stack([x, y, z], 1); Tb[:3, 3] = eye
        self.truths = {"elp-a": {"T_bc": Ta, "f": self.truth["f"]},
                       "elp-b": {"T_bc": Tb, "f": C.F_GUESS * r.uniform(0.94, 1.06)}}
        self.labels = list(self.truths)

    def render(self, lab):
        import cv2
        import mujoco
        e, t = self.eye, self.truths[lab]
        m = e.m
        Tw = self.arm.base_T(self.d) @ t["T_bc"]
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, (Tw[:3, :3] @ np.diag([1, -1, -1])).ravel())
        m.cam_pos[0], m.cam_quat[0] = Tw[:3, 3], qt
        m.cam_fovy[0] = np.degrees(2 * np.arctan(C.H / 2 / t["f"]))
        e.d.qpos[self.arm.qadr] = self.q
        mujoco.mj_forward(m, e.d)
        e.r.update_scene(e.d, 0, e.opt)
        return cv2.cvtColor(e.r.render(), cv2.COLOR_RGB2BGR)

    def pictures(self, n):
        self._k = getattr(self, "_k", 0) + 1
        out = {}
        for i, lab in enumerate(self.labels):
            base = self.render(lab).astype(np.float32)
            rng = np.random.default_rng(1000 * self._k + i)
            out[lab] = [np.clip(base + rng.normal(0, 2.0, base.shape), 0, 255).astype(np.uint8) for _ in range(n)]
        return out


class RealRig2(C.RealRig):
    """The FR3, and every camera by unique id; pictures(n) gives n frames per camera, all after the arm settled."""

    def __init__(self, host, cams: dict, speed):
        super().__init__(host, None, None, speed)
        self.uids, self.labels, self.cams = cams, list(cams), {}

    def open_camera(self):
        from .avcam import AvCam
        for lab, uid in self.uids.items():
            self.cams[lab] = AvCam("id:" + uid, C.W, C.H, 80.0, label=lab).start()
        try:  # a camera that sends nothing is opened once more; on any failure every camera opened is closed again
            C.wait_for_pictures(self.cams, self.uids)
        except BaseException:
            for c in self.cams.values():
                c.stop()
            self.cams = {}
            raise
        self.cam = next(iter(self.cams.values()))  # for the parent's checks that a camera is open
        self.start_keeper()

    def start_arm(self, lo_deg, hi_deg, confirm):
        """As the parent, then hold where it stands at once: planning (find poses, look poses) takes longer than the
        client's 0.5 s without a target (2026-12-06: the first try stopped with "no target for 0.50 s" before moving)."""
        super().start_arm(lo_deg, hi_deg, confirm)
        self.hold = np.degrees(self.joints())

    def pictures(self, n):
        out, last = {lab: [] for lab in self.cams}, {lab: None for lab in self.cams}
        t_ask = time.monotonic()
        end = t_ask + 10
        while min(len(v) for v in out.values()) < n:
            for lab, cam in self.cams.items():
                if len(out[lab]) >= n:
                    continue
                t, img = cam.latest()
                if t is not None and t > t_ask + 0.03 and t != last[lab]:
                    out[lab].append(img.copy())
                    last[lab] = t
            if self.c is not None and self.c.fault:
                raise RuntimeError(self.c.fault)
            if time.monotonic() > end:
                raise RuntimeError(f"cameras stopped sending pictures: {[(k, len(v)) for k, v in out.items()]}")
            time.sleep(0.004)
        return out

    def _show(self, every=0.4):
        now = time.monotonic()
        if not self.cams or now - getattr(self, "_shown", 0) < every:
            return
        self._shown = now
        for lab, cam in self.cams.items():
            t, img = cam.latest()
            if img is not None:
                try:
                    C.write_overlay(img, lab, self.status, self.moving)
                except Exception as e:  # noqa: BLE001
                    self.overlay_error = repr(e)

    def close(self):
        cams, self.cam = self.cams, None
        super().close()
        for c in cams.values():
            c.stop()


# -- the run ----------------------------------------------------------------------------------------------------

def known_cameras(uids: dict):
    """{label: (T_bc, file)} from the newest passing real calibration of each camera (by label, then by id)."""
    out = {}
    for f in sorted(paths.CALIBRATION.glob("*.json"), reverse=True):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        res, s = r.get("result") or {}, r.get("settings") or {}
        if r.get("kind") != "real" or "camera_in_base" not in res or not paths.made_here(r):
            continue
        lab = s.get("camera") if s.get("camera") in uids else next((k for k, u in uids.items() if u == s.get("camera_id")), None)
        if lab is None or lab in out:
            continue
        c = res["camera_in_base"]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rot.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"]
        out[lab] = (T, f.name)
    return out


def plan_look(planner, at, guesses, lens, total):
    """Poses for every camera: first those both see tag 8 in (up to BOTH_FRAC), then each camera's own in turn."""
    labs = list(guesses)
    per = {lab: planner.look_poses(at, guesses[lab], lens) for lab in labs}
    cand = [q for lab in labs for q in per[lab]]
    sees = [{lab: planner.sees(q, guesses[lab], lens, FRONT, 0.8 * C.LOOK_MIN_SIDE) for lab in labs} for q in cand]
    both = [q for q, s in zip(cand, sees) if all(s.values())]
    pick = both[:int(total * BOTH_FRAC)]
    queues = {lab: [q for q, s in zip(cand, sees) if s[lab] and not all(s.values())] for lab in labs}
    while len(pick) < total and any(queues.values()):
        for lab in sorted(labs, key=lambda k: sum(planner.sees(q, guesses[k], lens, FRONT) for q in pick)):
            if queues[lab] and len(pick) < total:
                pick.append(queues[lab].pop(0))
    route = planner.tour(at, pick, total)
    exp = {lab: int(sum(planner.sees(q, guesses[lab], lens, FRONT) for q in route)) for lab in labs}
    return route, exp, len(both)


def run(rig, planner, out: Path, log, guesses: dict, lens0, sim_truth=None):
    import cv2
    labs = rig.labels
    start = rig.joints()
    planner.begin(start)
    trail, views, k_pose = [start], {lab: [] for lab in labs}, [0]
    note = getattr(rig, "note", lambda *a, **k: None)
    lens = np.array([C.F_GUESS, C.W / 2, C.H / 2, 0.0, 0.0])

    def shoot(q, why):
        rig.move([q])
        trail.append(rig.joints())
        frames = rig.pictures(C.FRAMES)
        q_real = rig.joints()
        T = planner.T(q_real)
        key = f"p{k_pose[0]:02d}-{why.replace(' ', '')}"
        got, says = {}, []
        lad = getattr(rig, "ladder", None)  # real cameras: the shortest exposure that reads the tag
        for lab in labs:
            raw, ref, stats = C.observe(frames[lab])
            obs = ref if C.CORNERS == "refined" else raw
            if lad is not None and not lad.settled(lab):
                (out / "ladder").mkdir(exist_ok=True)  # every step tried, for the exposure study
                cv2.imwrite(str(out / "ladder" / f"{key}_{lab}_e{lad.exposure(lab)}_{'tag' if obs else 'none'}.jpg"), frames[lab][-1])
                while not obs and lad.up(lab):
                    time.sleep(SWITCH_S)
                    frames[lab] = rig.pictures(C.FRAMES)[lab]
                    raw, ref, stats = C.observe(frames[lab])
                    obs = ref if C.CORNERS == "refined" else raw
                    cv2.imwrite(str(out / "ladder" / f"{key}_{lab}_e{lad.exposure(lab)}_{'tag' if obs else 'none'}.jpg"), frames[lab][-1])
                if obs:
                    lad.found(lab)
                    time.sleep(SWITCH_S)
                    frames[lab] = rig.pictures(C.FRAMES)[lab]  # the views are taken at the exposure kept
                    raw2, ref2, stats2 = C.observe(frames[lab])
                    if (ref2 if C.CORNERS == "refined" else raw2):
                        raw, ref, stats = raw2, ref2, stats2
                        obs = ref if C.CORNERS == "refined" else raw
            name = f"{key}_{lab}.jpg"
            cv2.imwrite(str(out / name), frames[lab][-1])
            says.append(f"{lab}: {C.describe(obs)}")
            if obs:
                v = (q_real, T, obs, name)
                views[lab].append(v)
                got[lab] = v
                with open(out / "views.jsonl", "a") as fh:
                    fh.write(json.dumps({"file": name, "camera": lab, "pose": key, "why": why,
                                         "joints_deg": np.degrees(q_real).round(4).tolist(),
                                         "tags_raw": {str(i): np.round(c, 3).tolist() for i, c in raw.items()},
                                         "tags_refined": {str(i): np.round(c, 3).tolist() for i, c in ref.items()},
                                         "stats": stats}) + "\n")
        log(f"  {key}: " + "; ".join(says))
        return got

    def visit(q, step, detail):
        k_pose[0] += 1
        note(step, detail + ", wrist 0", sum(map(len, views.values())))
        t = planner.turned(q, 180)
        now = rig.joints()
        if t is not None and abs(now[5] - t[5]) < abs(now[5] - q[5]):  # the wrist is already turned: no unwinding
            got = [shoot(t, "w180"), shoot(q, "w0")]
        else:
            got = [shoot(q, "w0")]
            if t is not None:
                got.append(shoot(t, "w180"))
        if not any(got):
            for d in (90, 270):
                t = planner.turned(q, d)
                if t is not None:
                    got.append(shoot(t, f"w{d}"))
        return got

    # 1. find any camera not known yet
    missing = [lab for lab in labs if lab not in guesses]
    if missing:
        route = planner.tour(start, planner.find_poses(start), len(C.FIND_DIRS))
        log(f"find: {missing} not known yet; {len(route)} find poses")
        for k, q in enumerate(route):
            for g in visit(q, "find", f"pose {k + 1}/{len(route)}"):
                for lab, v in g.items():
                    if lab in missing and max(C.side_px(p) for p in v[2].values()) >= 25:
                        guesses[lab] = C.camera_guess([v], lens)
                        log(f"find: {lab} roughly {np.round(guesses[lab][:3, 3], 2).tolist()} m from the base")
            missing = [lab for lab in labs if lab not in guesses]
            if not missing:
                break
        if missing:
            raise RuntimeError(f"{missing} never saw a tag: point it at the arm and try again")

    # 2. look: half the route, re-solve each camera, re-plan the rest
    note("planning", "poses both cameras see", sum(map(len, views.values())))
    route, exp, nb = plan_look(planner, trail[-1], guesses, lens, POSES_TOTAL)
    log(f"look: {len(route)} poses planned ({nb} candidates seen by both); tag 8 expected in {exp}")
    visited, replanned = 0, False
    while route and visited < POSES_TOTAL:
        q = route.pop(0)
        visit(q, "look", f"pose {visited + 1}/{POSES_TOTAL}")
        visited += 1
        if not replanned and visited >= POSES_TOTAL // 2:
            replanned = True
            moved = False
            for lab in labs:
                if len(views[lab]) < 6:
                    continue
                try:
                    s_ = C.solve(views[lab], lens, guesses[lab], fix_lens=True)
                except ValueError:
                    continue
                worst = max(C.view_error(s_, v) for v in views[lab])
                jump = np.linalg.norm(s_["T_bc"][:3, 3] - guesses[lab][:3, 3])
                if worst < 3.0 and jump < 0.8:
                    log(f"look: {lab} re-solved on {len(views[lab])} (worst {worst:.1f} px, moved {jump * 100:.0f} cm)")
                    moved |= jump > 0.03
                    guesses[lab] = s_["T_bc"]
                else:
                    log(f"look: {lab} re-solve not trusted (worst {worst:.1f} px, moved {jump:.2f} m)")
            if moved:
                route, exp, nb = plan_look(planner, trail[-1], guesses, lens, POSES_TOTAL - visited)
                log(f"look: re-planned {len(route)} poses; tag 8 expected in {exp}")

    # 3. back
    note("back", "retracing to the start", sum(map(len, views.values())))
    at = rig.joints()
    for q in reversed(trail[:-1]):
        if planner.way_clear(at, start):
            rig.move([start])
            break
        rig.move([q])
        at = q
    note("solving", "both cameras, one pair of tags", sum(map(len, views.values())))
    return solve_all(views, guesses, lens0, log, sim_truth)


def split(views, frac=C.HELD_FRAC):
    """Held-out poses (the same poses for every camera, so agreement can be judged on them too)."""
    keys = sorted({pose_key(v[3]) for vs in views.values() for v in vs})
    n = max(2, int(round(len(keys) * frac)))
    held = {keys[i] for i in np.linspace(1, len(keys) - 1, n).astype(int)} if len(keys) > 2 else set()
    fit = {lab: [v for v in vs if pose_key(v[3]) not in held] for lab, vs in views.items()}
    out = {lab: [v for v in vs if pose_key(v[3]) in held] for lab, vs in views.items()}
    return fit, out, held


def solve_all(views, guesses, lens0, log, sim_truth=None):
    labs = [lab for lab in views if len(views[lab]) >= C.MIN_VIEWS // 2]
    for lab in views:
        if lab not in labs:
            log(f"solve: {lab} has only {len(views[lab])} pictures with a tag: left out")
    if not labs:
        raise RuntimeError("too few pictures with a tag")
    views = {lab: views[lab] for lab in labs}
    fit, held, held_keys = split(views)
    lens0 = {lab: lens0.get(lab, np.array([C.F_GUESS, C.W / 2, C.H / 2, 0, 0])) for lab in labs}
    T0 = {lab: guesses.get(lab) if guesses.get(lab) is not None else C.camera_guess(views[lab], lens0[lab]) for lab in labs}

    # alone: each camera with its own tags; drop pictures that miss by 3x the median, once
    alone, dropped = {}, {}
    for lab in labs:
        # the guess (an earlier calibration or a find pose) and the pictures' own median estimate both start a solve;
        # the better one is kept. 2026-12-07: B's find guess was 1.5 m off and the solve settled at f 225 px, 56 px miss;
        # from the pictures' median it reached 0.4 px.
        starts = [T0[lab]] + ([g] if (g := C.camera_guess(fit[lab], lens0[lab])) is not None and guesses.get(lab) is not None else [])
        tries = [C.solve(fit[lab], lens0[lab], T) for T in starts]
        s_ = min(tries, key=lambda s: float(np.median([C.view_error(s, v) for v in fit[lab]])))
        each = np.array([C.view_error(s_, v) for v in fit[lab]])
        bad = each > max(3 * np.median(each), 1.0)
        dropped[lab] = [v[3] for v, b in zip(fit[lab], bad) if b]
        if bad.any() and (~bad).sum() >= 6:
            fit[lab] = [v for v, b in zip(fit[lab], bad) if not b]
            log(f"solve: {lab} dropped {dropped[lab]} (miss {np.round(each[bad], 2).tolist()} px vs median {np.median(each):.2f})")
            s_ = C.solve(fit[lab], s_["lens"], s_["T_bc"])
        alone[lab] = s_
    joint = solve_joint(fit, {lab: alone[lab]["lens"] for lab in labs}, {lab: alone[lab]["T_bc"] for lab in labs})
    jsol = {lab: one(joint, lab) for lab in labs}

    res = {"cameras": labs, "held_out_poses": sorted(held_keys), "per_camera": {}, "dropped": dropped}
    for lab in labs:
        sa, sj = C.score(alone[lab], held[lab]), C.score(jsol[lab], held[lab])
        res["per_camera"][lab] = {"alone": sa, "joint": sj, "views_fit": len(fit[lab]), "views_held_out": len(held[lab]),
                                  "fit_px_joint": jsol[lab]["fit_px"], "f_px": float(jsol[lab]["lens"][0]),
                                  "camera_moved_by_joint_mm": float(np.linalg.norm(jsol[lab]["T_bc"][:3, 3] - alone[lab]["T_bc"][:3, 3]) * 1e3)}
    if len(labs) >= 2:
        a, b = labs[:2]
        dmm, ddeg = calib._gap(alone[a]["T_fm"], alone[b]["T_fm"])
        res["tag8_on_flange_alone_a_vs_b"] = {"mm": dmm, "deg": ddeg}
        rows_alone = agreement(views, alone)
        rows_joint = agreement(views, jsol)
        res["agreement"] = {
            "alone": {"all": summarise(rows_alone), "held_out": summarise([r for r in rows_alone if pose_key(r["pose"]) in held_keys])},
            "joint": {"all": summarise(rows_joint), "held_out": summarise([r for r in rows_joint if pose_key(r["pose"]) in held_keys])},
        }
        res["agreement_rows_joint"] = rows_joint
        ho = res["agreement"]["joint"]["held_out"] or res["agreement"]["joint"]["all"]
        res["gap_pass"] = bool(ho is not None and ho["gap_median_mm"] < GAP_PASS_MM)
    else:
        res["gap_pass"] = False
    res["pass"] = bool(all(res["per_camera"][lab]["joint"]["pass"] for lab in labs) and res["gap_pass"])
    if sim_truth is not None:
        res["truth"] = {}
        for lab in labs:
            t = sim_truth[lab]
            cm, cd = calib._gap(jsol[lab]["T_bc"], t["T_bc"])
            am, ad = calib._gap(alone[lab]["T_bc"], t["T_bc"])
            res["truth"][lab] = {"joint_camera_mm": cm, "joint_camera_deg": cd, "alone_camera_mm": am, "alone_camera_deg": ad,
                                 "f_err_pct": float((jsol[lab]["lens"][0] / t["f"] - 1) * 100)}
        mm_, md = calib._gap(joint["T_fm"], sim_truth["T_fm"])
        res["truth"]["tag8_mm"], res["truth"]["tag8_deg"] = mm_, md
        if len(labs) >= 2:
            res["truth"]["virtual_balls"] = virtual_balls(sim_truth, jsol, labs[:2])
    return res, joint, alone, views, held_keys


def report(res, log):
    for lab in res["cameras"]:
        p = res["per_camera"][lab]
        log(f"{lab}: joint held out {p['joint']['px']:.2f} px / {p['joint']['mm']:.1f} mm ({'PASS' if p['joint']['pass'] else 'FAIL'}); "
            f"alone {p['alone']['px']:.2f} px / {p['alone']['mm']:.1f} mm; f {p['f_px']:.0f} px; "
            f"{p['views_fit']} fit + {p['views_held_out']} held out; joint moved it {p['camera_moved_by_joint_mm']:.1f} mm")
    if "agreement" in res:
        t = res["tag8_on_flange_alone_a_vs_b"]
        log(f"alone, the two cameras put tag 8 on the flange {t['mm']:.1f} mm / {t['deg']:.2f} deg apart")
        for how in ("alone", "joint"):
            for part in ("held_out", "all"):
                s = res["agreement"][how][part]
                if s:
                    log(f"agreement {how:5s} {part:8s}: {s['n']} sightings; ray gap median {s['gap_median_mm']:.1f} mm (worst "
                        f"{s['gap_worst_mm']:.1f}); crossing vs arm {s['cross_vs_arm_median_mm']:.1f} mm; corners A-B "
                        f"{s['corners_apart_median_mm']:.1f} mm, mean A-B {s['a_minus_b_mean_mm']} mm")
    if "truth" in res:
        for lab in res["cameras"]:
            t = res["truth"][lab]
            log(f"sim truth {lab}: joint {t['joint_camera_mm']:.1f} mm / {t['joint_camera_deg']:.2f} deg, alone "
                f"{t['alone_camera_mm']:.1f} mm / {t['alone_camera_deg']:.2f} deg, focal {t['f_err_pct']:+.2f}%")
        log(f"sim truth tag 8: {res['truth']['tag8_mm']:.1f} mm / {res['truth']['tag8_deg']:.2f} deg")
        vb = res["truth"].get("virtual_balls")
        if vb:
            log(f"sim truth, {vb['n']} virtual balls in the play area: fused {vb['fused_err_median_mm']:.1f} mm median "
                f"({vb['fused_err_p95_mm']:.1f} p95); ray gap {vb['ray_gap_median_mm']:.1f} mm ({vb['ray_gap_p95_mm']:.1f} p95)")
    log(("PASS" if res["pass"] else "FAIL") + f": both cameras {'agree' if res['gap_pass'] else 'DISAGREE'} "
        f"(held-out ray gap limit {GAP_PASS_MM:g} mm)")


def records(session, kind, res, joint, views, held_keys, uids, out):
    """One calibration record per camera, in fr3.cams.calibrate's format, plus the joint stereo block."""
    q2 = lambda T: Rot.from_quat(Rot.from_matrix(T[:3, :3]).as_quat()).as_quat().tolist()
    recs = {}
    stereo = {k: v for k, v in res.items() if k not in ("agreement_rows_joint",)}
    for lab in res["cameras"]:
        c, p = joint["cams"][lab], res["per_camera"][lab]
        rel = calib.inv(joint["T_fm"]) @ joint["T_bm"]
        result = {"pass": bool(p["joint"]["pass"] and res["gap_pass"]), "px": p["joint"]["px"], "mm": p["joint"]["mm"],
                  "mm_worst": p["joint"]["mm_worst"], "px_by_tag": p["joint"]["px_by_tag"], "fit_px": p["fit_px_joint"],
                  "views_fit": p["views_fit"], "views_held_out": p["views_held_out"], "dropped": res["dropped"].get(lab, []),
                  "pictures_tag8": sum(FRONT in v[2] for v in views[lab]), "pictures_tag9": sum(BACK in v[2] for v in views[lab]),
                  "camera_in_base": {"position_m": c["T_bc"][:3, 3].tolist(), "quat_xyzw": q2(c["T_bc"])},
                  "marker_on_flange": {"position_m": joint["T_fm"][:3, 3].tolist(), "quat_xyzw": q2(joint["T_fm"])},
                  "back_marker_on_flange": {"position_m": joint["T_bm"][:3, 3].tolist(), "quat_xyzw": q2(joint["T_bm"])},
                  "mount_turn_deg": C.MOUNT_TURN_DEG,
                  "marker_off_cad_mm": float(np.linalg.norm(joint["T_fm"][:3, 3] - C.T_FM_CAD[:3, 3]) * 1000),
                  "tag_gap_mm": float(np.linalg.norm(rel[:3, 3]) * 1000), "tag_gap_cad_mm": C.CAD_GAP_MM,
                  "tag9_measured": sum(BACK in v[2] for vs in views.values() for v in vs) >= 3}
        lensd = dict(zip(["f_px", "cx", "cy", "k1", "k2"], map(float, c["lens"])))
        recs[lab] = {"session": f"{session}-{lab}", "made": time.strftime("%Y-%m-%d %H:%M:%S"), "target": kind, "kind": kind,
                     "how": f"two-camera run (fr3.cams.stereo_calib): one pair of tags shared by {', '.join(res['cameras'])}",
                     "settings": {"family": "STag", "id": FRONT, "size_mm": C.SIZE * 1000, "mount": "racket-holder", "camera": lab,
                                  "settle_s": C.SETTLE_S, "mount_turn_deg": C.MOUNT_TURN_DEG, "back_id": BACK,
                                  "back_size_mm": C.MARKERS[BACK]["size"] * 1000, "camera_id": uids.get(lab)},
                     "lens": {"width": C.W, "height": C.H, **lensd, "distortion": "k1 (radial)", "from": "fitted with the camera"},
                     "limits": {"px": calib.PASS_PX, "mm": calib.PASS_MM, "ray_gap_mm": GAP_PASS_MM}, "result": result,
                     "stereo": {"session": session, "with": [x for x in res["cameras"] if x != lab], **stereo},
                     "views": [{"file": v[3], "joints_deg": np.degrees(v[0]).round(3).tolist(),
                                "tags": {str(i): np.round(k, 2).tolist() for i, k in v[2].items()},
                                "held_out": pose_key(v[3]) in held_keys} for v in views[lab]],
                     "pictures": str(out.relative_to(ROOT)), "void": None}
    return recs


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def present_uids():
    """{label: unique id} of the cameras plugged in now, as the dashboard names them (ports move ids). No dashboard:
    asked of the USB bus itself, named the same way."""
    try:
        with urllib.request.urlopen("http://localhost:8800/api/state", timeout=3) as r:
            hw = json.load(r)["hardware"]["cameras"]
        got = {c["id"]: c["uid"] for c in hw if c.get("present") and c.get("uid")}
        if got:
            return got
    except Exception:  # noqa: BLE001 - the dashboard may be down
        pass
    return hardware.assign(hardware.usb_devices(hardware._sh(["ioreg", "-p", "IOUSB", "-l", "-a"], binary=True)))


def load_views(run_dir: Path, corners=None):
    """A run's saved views: {label: [(joints, T_bf, obs, name)]} (T_bf from the sim arm's kinematics)."""
    planner = C.Planner(0)
    out = {}
    for line in (run_dir / "views.jsonl").read_text().splitlines():
        d = json.loads(line)
        q = np.radians(d["joints_deg"])
        tags = d["tags_refined" if (corners or C.CORNERS) == "refined" else "tags_raw"]
        obs = {int(i): np.array(c) for i, c in tags.items()}
        if obs:
            out.setdefault(d["camera"], []).append((q, planner.T(q), obs, d["file"]))
    return out


def main(argv=None):
    from fr3.comms.client import CONFIRM, CommsError
    global POSES_TOTAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resolve", help="solve again from a run folder's views.jsonl (no camera, no arm)")
    ap.add_argument("--find", nargs="?", const="all", default="",
                    help="real: search for every camera even if one is known, or only the one named (--find elp-b: it was turned)")
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--speed", type=float, default=C.CAL_DEG_S)
    ap.add_argument("--poses", type=int, default=POSES_TOTAL)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    POSES_TOTAL = a.poses
    if not 0 < a.speed <= C.MAX_DEG_S:
        raise SystemExit(f"--speed up to {C.MAX_DEG_S}")
    session = time.strftime("%Y%m%d-%H%M%S")
    out = Path(a.resolve).resolve() if a.resolve else C.OUT / (session + (f"-sim{a.seed}" if a.sim else "") + "-stereo")
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(f"{time.strftime('%H:%M:%S')} {msg}")
        (out / ("resolve.txt" if a.resolve else "log.txt")).write_text("\n".join(lines) + "\n")

    lens0 = {}
    if a.resolve:
        views = load_views(out)
        meta = json.loads((out / "stereo.json").read_text()) if (out / "stereo.json").exists() else {}
        uids, kind = meta.get("uids") or present_uids(), meta.get("kind", "real")  # a stopped run wrote no stereo.json
        session = meta.get("session") or out.name.split("-sim")[0].removesuffix("-stereo")
        res, joint, alone, views, held = solve_all(views, {}, lens0, log)
    elif a.sim:
        planner = C.Planner(a.seed)
        rig = SimRig2(a.seed)
        truth = {**rig.truths, "T_fm": rig.truth["T_fm"]}
        guesses = {"elp-a": rig.truths["elp-a"]["T_bc"] @ calib.se3(np.random.default_rng(a.seed).normal(0, 0.05, 3), [0.02, -0.02, 0.01])}
        try:
            res, joint, alone, views, held = run(rig, planner, out, log, guesses, lens0, truth)
        finally:
            rig.close()
        uids, kind = {k: None for k in rig.labels}, "sim"
    else:
        planner = C.Planner(a.seed)
        uids = present_uids()
        log(f"cameras: {uids}")
        if len(uids) < 2:
            raise SystemExit("only one camera is plugged in: use fr3.cams.calibrate for one camera")
        rig = RealRig2(a.host, uids, a.speed)
        s = rig.state()
        q = np.array(s["actual_joint_pos"])
        log(f"arm: joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, enabled {s['rbt_enable_state']}")
        if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
            raise CommsError("not ready: fault, e-stop, collision or not enabled")
        planner.begin(np.radians(q))
        known = {} if a.find == "all" else {k: v for k, v in known_cameras(uids).items() if k != a.find}
        guesses = {lab: T for lab, (T, _) in known.items()}
        for lab, (T, f) in known.items():
            log(f"plan: {lab} guessed from {f}: {np.round(T[:3, 3], 2).tolist()} m")
        if len(guesses) == len(uids):
            route, exp, nb = plan_look(planner, np.radians(q), dict(guesses), np.array([C.F_GUESS, C.W / 2, C.H / 2, 0, 0]), POSES_TOTAL)
            log(f"plan: {len(route)} look poses ({nb} candidates seen by both); tag 8 expected in {exp}")
        else:
            log(f"plan: {[k for k in uids if k not in guesses]} unknown: the find poses come first")
        if not a.go:
            log("checks passed. Nothing moved, no camera opened. Add --go --confirm \"at the e-stop\" to run.")
            return 0
        if a.confirm != CONFIRM:
            raise SystemExit(f"refusing: pass --confirm {CONFIRM!r}")
        lo = np.degrees(planner.arm.lo) + 3
        hi = np.degrees(planner.arm.hi) - 3
        lo[0], hi[0] = max(lo[0], q[0] - C.J1_SPAN - 2), min(hi[0], q[0] + C.J1_SPAN + 2)
        lo, hi = np.minimum(lo, q - 0.5), np.maximum(hi, q + 0.5)
        from .exposure import lowest_for_calibration
        with lowest_for_calibration(uids, log) as ladder:  # each camera: the shortest exposure that reads the tag, kept
            rig.ladder = ladder
            rig.open_camera()
            C.say("Calibrating both cameras. The arm will move in 5 seconds. Hands clear.", a.quiet)
            time.sleep(5)  # also lets auto exposure settle
            try:
                rig.start_arm(lo, hi, a.confirm)
                res, joint, alone, views, held = run(rig, planner, out, log, guesses, lens0)
            except KeyboardInterrupt:
                if rig.c is not None:
                    rig.c.halt()
                log("Ctrl-C: StopMotion sent")
                raise
            finally:
                rig.close()
        kind = "real"
    report(res, log)
    (out / "stereo.json").write_text(json.dumps({"session": session, "kind": kind, "uids": uids, **res}, indent=1, default=_json))
    recs = records(session, kind, res, joint, views, held, uids, out)
    for lab, r in recs.items():
        (out / f"calibration-{lab}.json").write_text(json.dumps(r, indent=1, default=_json))
        if kind == "real":
            (paths.CALIBRATION / f"{session}-{lab}.json").write_text(json.dumps(r, indent=1, default=_json))
            log(f"written fr3/calibration/{session}-{lab}.json")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
