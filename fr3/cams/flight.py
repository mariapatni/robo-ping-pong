"""The ball in the AIR: one or two cameras, the colour finder, and the bounce policy's Kalman filter.

    .venv/bin/python -m fr3.cams.flight --watch                 # Camera A; toss the ball over the paddle by hand
    .venv/bin/python -m fr3.cams.flight --watch --cams a b      # both cameras (each needs a passing calibration)
    .venv/bin/python -m fr3.cams.flight --test                  # drawn pictures, no camera, no arm

Reads only: it never moves the arm. Run from tmux with fr3.cams.stream stopped (one process per camera).

How it finds the ball
  0. network  by default the small trained network (NetFinder below, fr3/eye/train_rig.py): it learned the ball in this
              room under different light, and says how sure it is. Steps 1-3 are the colour finder, kept as the fallback
              (finder="colour") and for the drawn-picture test.
  1. colour   each picture is turned into Lab colour (L lightness, a green-red, b blue-yellow). Orange is high in b; the
              threshold between ball and background is picked per window by Otsu's method, clamped to the range measured
              in this room (fr3.cams.ball --measure). The red rubber and the orange arm rings fail the a/b test or the
              shape test.
  2. where    it looks in a small window around where the filter says the ball will be in this picture; when lost, it
              searches a column above the paddle (the blade's outline projected from the face to 70 cm above it), not
              the whole picture, so the arm and the room stay out.
  3. shape    the blob must be round (circularity, fill, aspect) and 3-25 px in radius; its centre is the mask's
              centroid and its size half its width.
  4. depth    resting: the pixel's line of sight meets the plane one ball radius above the face (exact).
              flying, one camera: from the ball's size (12 px +- 0.7 px is +-8 cm at 1.5 m) and, over a few frames,
              from the fall itself (the picture of a fall accelerates by f g / depth).
              flying, two cameras: the two lines of sight cross (triangulation), a few mm.
  5. filter   core.Estimator (fr3/bounce/core.py), the same one the bounce policy uses: position and velocity, gravity
              and drag, bounces off the paddle from the joint angles; it predicts where and when the ball comes down.

Rest or flight: a ball found outside the blade, or one whose line of sight lands on the plane far from where it was a
frame ago, is flying; a flying ball that sits on the paddle plane, slow, for a few frames is resting again.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fr3.bounce import core
from fr3.dash import paths

from .ball import BLADE_R, BALL_R, CALIB, Colours, Finder, H, W, load_colours

CAMS = {"a": "0x21000032e45234", "b": "0x24000032e45234"}
LIVE = Path(__file__).resolve().parents[2] / "out" / "fr3" / "cams" / "live"
STATE = Path(__file__).resolve().parents[2] / "out" / "fr3" / "cams" / "flight_live.json"
ARRIVAL = 0.024  # s from exposure to the picture arriving (fr3-camera-checks); frames are dated this much earlier
COLUMN = 0.70  # m above the face searched when the ball is lost
REGION_STEP = math.radians(0.5)  # recompute the search column when a joint moves this much


class BrightFinder(Finder):
    """The colour finder, plus the ball's blown-out highlight. In daylight the ball's middle is near white (L 250+,
    b falls below the threshold), so the colour test alone keeps only an orange crescent that fails the roundness
    test. Very bright pixels touching orange ones count as ball, and small gaps are closed."""

    BRIGHT = 200  # L: the highlight measured 225 median, 250 at its brightest (daylight, 2026-12-06)

    def _mask(self, lab, b_lo):
        m = super()._mask(lab, b_lo)
        if not m.any():
            return m
        near = cv2.dilate(m, np.ones((9, 9), np.uint8))
        m = m | ((lab[..., 0] >= self.BRIGHT) & (near > 0)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # fill holes inside each blob
        if cnts:
            cv2.drawContours(m, cnts, -1, 255, -1)
        return m


def project(lens, p):
    """lens = (f, cx, cy, k1, k2); p in the camera frame (OpenCV axes) -> distorted pixels (as fr3/cams/calibrate.py)."""
    f, cx, cy, k1, k2 = lens
    z = np.maximum(p[:, 2], 1e-6)
    x, y = p[:, 0] / z, p[:, 1] / z
    r2 = x * x + y * y
    d = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * x * d + cx, f * y * d + cy], 1)


def undistort(lens, px):
    """Distorted pixels -> pixels of the same lens with no distortion (a few fixed-point steps)."""
    f, cx, cy, k1, k2 = lens
    xd, yd = (px[:, 0] - cx) / f, (px[:, 1] - cy) / f
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / d, yd / d
    return np.stack([f * x + cx, f * y + cy], 1)


MODEL = Path(__file__).resolve().parents[2] / "out" / "fr3" / "eye" / "rig" / "model" / "finder.onnx"
if not MODEL.exists():  # a fresh clone has no out/: the copy in the repo
    MODEL = Path(__file__).resolve().parents[1] / "eye" / "model" / "finder.onnx"


class NetFinder:
    """The trained ball network (fr3/eye/train_rig.py), with the colour finder's interface: search() and window() give
    (u, v, r) in full-resolution pixels or None; self.p is how sure it was (0-1) about its last answer.

    One pass over the whole picture shrunk to 640x368 gives, every 8 px, how likely the ball is centred there, its exact
    place in that cell and its radius. search() takes the best cell inside `region`; window() the best cell near `pred`
    (so a ball being tracked is not swapped for another orange thing). Runs on OpenCV's own ONNX engine, CPU: ~2.8 ms.
    Held out (2026-12-06): 93% found in daylight, 91% blinds closed, no false ball in 300 lamp-lit frames."""

    IW, IH, STRIDE = 640, 368, 8

    def __init__(self, model: Path = MODEL, threshold: float = 0.3):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.thr, self.p = float(threshold), 0.0
        self._cache = (None, None)

    def heat(self, img):
        """(sure, dx, dy, log r) maps for this picture; the last picture's maps are kept (search and window share them)."""
        if self._cache[0] is img:
            return self._cache[1]
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img if (w, h) == (1280, 720) else cv2.resize(img, (1280, 720)), 1 / 255.0,
                                     (self.IW, self.IH), swapRB=True)
        self.net.setInput(blob)
        y = self.net.forward()[0]
        y[0] = 1 / (1 + np.exp(-y[0]))
        self._cache = (img, y)
        return y

    WHOLE = 0.35  # a search of the whole picture asks a little more: the poster's round top scored 0.27-0.30 live

    def _answer(self, y, allowed=None, thr=None):
        p = y[0] if allowed is None else np.where(allowed, y[0], 0.0)
        i, j = np.unravel_index(int(np.argmax(p)), p.shape)
        self.p = float(p[i, j])
        if self.p < (self.thr if thr is None else thr):
            return None
        s = 1280 / self.IW
        return ((j + 0.5 + float(y[1, i, j])) * self.STRIDE * s, (i + 0.5 + float(y[2, i, j])) * self.STRIDE * s,
                float(np.exp(y[3, i, j])) * s)

    def _cells(self, region):
        """A full-resolution bool mask -> which output cells may answer."""
        gh, gw = self.IH // self.STRIDE, self.IW // self.STRIDE
        return cv2.resize(region.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).astype(bool)

    def search(self, img, region=None, box=None):
        if region is None:  # held out: 91% found, no false ball (93% at 0.3)
            return self._answer(self.heat(img), None, max(self.thr, self.WHOLE))
        return self._answer(self.heat(img), self._cells(region))

    def window(self, img, pred, r, speed=0.0, region=None):
        y = self.heat(img)
        gh, gw = y.shape[1:]
        s = self.STRIDE * 1280 / self.IW
        reach = (3 * max(float(r), 6.0) + 20 + speed / 50.0) / s  # cells
        ii, jj = np.mgrid[0:gh, 0:gw]
        near = (jj + 0.5 - pred[0] / s) ** 2 + (ii + 0.5 - pred[1] / s) ** 2 <= reach ** 2
        if region is not None:
            near &= self._cells(region)
        return self._answer(y, near)


def best_finder(colours=None, prefer="net"):
    """The network if its model is here, else the colour finder."""
    if prefer == "net" and MODEL.exists():
        return NetFinder()
    return BrightFinder(colours)


@dataclass
class Lens:
    """One calibrated camera: the distorted lens (for pictures) and the pinhole it becomes (for the filter)."""
    name: str
    lens: np.ndarray  # f, cx, cy, k1, k2
    T_bc: np.ndarray  # camera in base

    @property
    def pinhole(self) -> core.Camera:
        f, cx, cy = self.lens[:3]
        return core.Camera(f, cx, cy, self.T_bc[:3, :3], self.T_bc[:3, 3])

    def undistort(self, px) -> np.ndarray:
        return undistort(self.lens, np.atleast_2d(np.asarray(px, float)))

    def project(self, p_base) -> np.ndarray:
        P = np.atleast_2d(p_base)
        Tcb = np.linalg.inv(self.T_bc)
        pc = (Tcb[:3, :3] @ P.T).T + Tcb[:3, 3]
        return project(self.lens, pc)

    def ray(self, px_undist) -> tuple:
        f, cx, cy = self.lens[:3]
        d = self.T_bc[:3, :3] @ np.array([(px_undist[0] - cx) / f, (px_undist[1] - cy) / f, 1.0])
        return self.T_bc[:3, 3], d / np.linalg.norm(d)


def lens_from(calib_file: Path, name: str) -> Lens:
    from scipy.spatial.transform import Rotation
    d = json.loads(Path(calib_file).read_text())
    L, c = d["lens"], d["result"]["camera_in_base"]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"]
    return Lens(name, np.array([L["f_px"], L["cx"], L["cy"], L["k1"], L.get("k2", 0.0)]), T)


def newest_calibration(cam_id: str) -> Path:
    for f in sorted(CALIB.glob("*.json"), reverse=True):
        d = json.loads(f.read_text())
        if d.get("kind") == "real" and (d.get("result") or {}).get("pass") and d.get("settings", {}).get("camera_id") == cam_id and paths.made_here(d):
            return f
    raise FileNotFoundError(f"no passing real calibration for camera {cam_id} made on this computer: calibrate it first")


def bounce_geometry() -> core.Geometry:
    """The face from the joints: the bounce geometry (racket turned -90 deg)."""
    from fr3.bounce.sim import geometry
    return geometry()


def triangulate(rays) -> np.ndarray:
    """The point closest to two or more lines of sight (least squares)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


class FlightTracker:
    """step(t, pictures, q) -> dict. `pictures` is one BGR picture (or None) per camera, all taken at about time t."""

    LOST_AFTER = 4

    def __init__(self, lenses: list[Lens], geo: core.Geometry, colours: Colours | None = None, px_noise=1.0, finder="net"):
        self.lenses, self.geo = lenses, geo
        self.f = best_finder(colours, finder) if isinstance(finder, str) else finder
        self.est = core.Estimator(geo, [l.pinhole for l in lenses], px=px_noise)
        self.last = [None] * len(lenses)  # (u, v, r) per camera, distorted pixels
        self.miss = [0] * len(lenses)
        self.region_q, self.regions = None, None
        self.flying_frames, self.rest_frames = 0, 0
        self.prev_rest = None
        self.n, self.found = 0, 0

    # -- where to look --
    def _regions(self, q):
        if self.region_q is not None and np.abs(np.asarray(q) - self.region_q).max() < REGION_STEP:
            return self.regions
        F = self.geo.face_T(q)
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        R = BLADE_R + 0.05
        out = []
        for L in self.lenses:
            pts = []
            for h in (0.0, 0.15, 0.3, 0.5, COLUMN):
                loc = np.c_[R * np.cos(a), R * np.sin(a), np.full(a.size, BALL_R + h), np.ones(a.size)]
                pts.append(L.project((F @ loc.T).T[:, :3]))
            hull = cv2.convexHull(np.round(np.concatenate(pts)).astype(np.int32))
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [hull], 1)
            x0, y0 = np.maximum(hull.reshape(-1, 2).min(0) - 2, 0)
            x1, y1 = np.minimum(hull.reshape(-1, 2).max(0) + 3, [W, H])
            out.append((m.astype(bool), (int(x0), int(y0), int(x1), int(y1))))
        self.region_q, self.regions = np.array(q, float), out
        return out

    def _predicted_px(self, k, t):
        """Where the filter expects the ball in camera k's picture (distorted pixels), or None."""
        if self.est.mode != "fly":
            return None
        x = self.est.now(t)
        return self.lenses[k].project(x[:3])[0]

    # -- one moment --
    def step(self, t, pictures, q) -> dict:
        t0 = time.perf_counter()
        self.est.joints(t, q)
        regions = self._regions(q)
        seen = []
        for k, img in enumerate(pictures):
            z = None
            if img is not None:
                region, box = regions[k]
                pred = self._predicted_px(k, t)
                if pred is None and self.last[k] is not None and self.miss[k] < self.LOST_AFTER:
                    pred = self.last[k][:2]
                if pred is not None:
                    r = self.last[k][2] if self.last[k] is not None else 10.0
                    z = self.f.window(img, pred, r, speed=300.0 if self.est.mode == "fly" else 0.0, region=region)
                if z is None:
                    z = self.f.search(img, region, box)
            if z is None:
                self.miss[k] += 1
            else:
                self.last[k], self.miss[k] = z, 0
            seen.append(z)
        self.n += 1
        self.found += any(z is not None for z in seen)
        tri = self._triangulate(seen)
        self._mode(t, seen, tri, q)
        for k, z in enumerate(seen):  # into the filter: undistorted centre and size, dated when the picture was taken
            if z is None:
                self.est.frame(t, k, None)
                continue
            u, v = self.lenses[k].undistort(z[:2])[0]
            self.est.frame(t, k, (u, v, z[2]))
        return self._report(t, seen, tri, q, time.perf_counter() - t0)

    def _triangulate(self, seen):
        rays = [self.lenses[k].ray(self.lenses[k].undistort(z[:2])[0]) for k, z in enumerate(seen) if z is not None]
        return triangulate(rays) if len(rays) >= 2 else None

    def _on_plane(self, k, z, q):
        """Where camera k's line of sight meets the plane one radius above the face (the resting ball), and how far
        from the face centre that is."""
        F = self.geo.face_T(q)
        n, c = F[:3, 2], F[:3, 3] + BALL_R * F[:3, 2]
        o, d = self.lenses[k].ray(self.lenses[k].undistort(z[:2])[0])
        den = float(d @ n)
        if abs(den) < 1e-6:
            return None, np.inf
        p = o + d * float((c - o) @ n) / den
        return p, float(np.linalg.norm((p - F[:3, 3]) - ((p - F[:3, 3]) @ n) * n))

    def _mode(self, t, seen, tri, q):
        """Resting or flying."""
        e = self.est
        F = self.geo.face_T(q)
        n = F[:3, 2]
        if e.mode == "rest":
            fly = False
            if tri is not None:
                fly = float((tri - F[:3, 3]) @ n) - BALL_R > 0.03
            elif seen[0] is not None:
                p, off = self._on_plane(0, seen[0], q)
                jump = self.prev_rest is not None and p is not None and np.linalg.norm(p - self.prev_rest) > 0.015
                fly = off > BLADE_R + 0.02 or jump
                self.prev_rest = p
            self.flying_frames = self.flying_frames + 1 if fly else 0
            if self.flying_frames >= 2:
                p0 = tri if tri is not None else self._mono_guess(seen, q)
                if p0 is not None:
                    e.launched(t, p0, np.zeros(3), sp=0.01 if tri is not None else 0.06, sv=2.0)
                    self.flying_frames = 0
        else:
            x = e.now(t)
            h = float((x[:3] - F[:3, 3]) @ n) - BALL_R
            still = abs(h) < 0.01 and np.linalg.norm(x[3:]) < 0.15
            self.rest_frames = self.rest_frames + 1 if still else 0
            lost = all(m >= self.LOST_AFTER * 3 for m in self.miss)
            if self.rest_frames >= 5 or lost:
                e.landed(t if not lost else None)
                self.rest_frames, self.prev_rest = 0, None

    def _mono_guess(self, seen, q):
        """One camera, ball just seen in flight: its depth from its size."""
        for k, z in enumerate(seen):
            if z is None:
                continue
            u, v = self.lenses[k].undistort(z[:2])[0]
            o, d = self.lenses[k].ray((u, v))
            f = self.lenses[k].lens[0]
            depth = f * BALL_R / max(z[2], 1.0)  # along the optical axis
            axis = self.lenses[k].T_bc[:3, 2]
            return o + d * depth / max(float(d @ axis), 1e-3)
        return None

    def _report(self, t, seen, tri, q, dt) -> dict:
        e = self.est
        F = self.geo.face_T(q)
        x = e.now(t) if e.mode == "fly" else e.x
        land = e.landing(t, F[2, 3]) if e.mode == "fly" else None
        rel = x[:3] - F[:3, 3]
        return {"t": round(t, 4), "mode": e.mode, "ms": round(dt * 1e3, 3),
                "px": [None if z is None else [round(float(a), 1) for a in z] for z in seen],
                "ball_mm": [round(float(a) * 1e3, 1) for a in x[:3]], "speed_mm_s": [round(float(a) * 1e3) for a in x[3:]] if e.mode == "fly" else None,
                "on_paddle_mm": [round(float(a) * 1e3, 1) for a in rel], "triangulated_mm": None if tri is None else [round(float(a) * 1e3, 1) for a in tri],
                "landing": None if land is None else {"in_s": round(land[0] - t, 3), "xy_mm": [round(float(a) * 1e3, 1) for a in (land[1][:2] - F[:2, 3])],
                                                      "spread_mm": [round(float(a) * 1e3, 1) for a in land[3]]},
                "found_pct": round(100 * self.found / max(self.n, 1), 1),
                "finder": type(self.f).__name__, "sure": round(float(getattr(self.f, "p", 1.0 if any(z is not None for z in seen) else 0.0)), 3)}


# -- drawn pictures: a test with no camera and no arm ----------------------------------------------------------------

BALL_LAB = (220, 134, 167)  # the real ball under the room lights (out/fr3/cams/ball_colour.json: L 194-246, a 119-149, b 162-172)
BALL_BGR = tuple(int(c) for c in cv2.cvtColor(np.uint8([[BALL_LAB]]), cv2.COLOR_LAB2BGR)[0, 0])


def draw_ball(img, L: Lens, p, colour=BALL_BGR):
    """Paint the ball where camera L would see it, in the real ball's measured colour."""
    u, v = L.project(p)[0]
    f = L.lens[0]
    depth = float((np.linalg.inv(L.T_bc) @ np.r_[p, 1])[2])
    r = f * BALL_R / depth
    cv2.circle(img, (int(round(u)), int(round(v))), max(1, int(round(r))), colour, -1, cv2.LINE_AA)
    return u, v, r


def test(cams=1, seconds=1.2, seed=0, noise=2.0) -> dict:
    """A ball tossed from the paddle, drawn on a grey picture per camera; returns the tracker's errors."""
    from fr3.bounce.sim import calibration_camera, camera_b
    rng = np.random.default_rng(seed)
    geo = bounce_geometry()
    A = calibration_camera()
    lenses = [Lens("a", np.array([A.f, A.cx, A.cy, 0.0, 0.0]), _T(A.R, A.p))]
    if cams > 1:
        B = camera_b(geo.c_home)
        lenses.append(Lens("b", np.array([B.f, B.cx, B.cy, 0.0, 0.0]), _T(B.R, B.p)))
    tr = FlightTracker(lenses, geo, load_colours(), finder="colour")  # a painted disc on grey is not what the network learned
    q = geo.home
    p, v = geo.c_home + [0.01, -0.01, BALL_R], np.array([0.05, -0.03, 2.0])
    dt, t, rows, rest_t = 1 / 85, 0.0, [], 0.25
    while t < seconds:
        if t >= rest_t:  # flying (it starts resting on the paddle, then is thrown at 2 m/s)
            p, v = core.fly(tuple(p), tuple(v), dt)
            p, v = np.array(p), np.array(v)
            if p[2] < geo.c_home[2] + BALL_R:
                break
        pics = []
        for L in lenses:
            img = np.full((H, W, 3), 110, np.uint8)
            draw_ball(img, L, p)
            img = np.clip(img.astype(np.int16) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
            pics.append(img)
        r = tr.step(t, pics, q)
        rows.append((t, r, p.copy(), v.copy()))
        t += dt
    fly = [(r, pp, vv) for tt, r, pp, vv in rows if r["mode"] == "fly" and tt > rest_t + 0.1]
    err = np.array([np.array(r["ball_mm"]) / 1e3 - pp for r, pp, vv in fly]) if fly else np.zeros((1, 3))
    return {"cams": cams, "frames": len(rows), "found_pct": rows[-1][1]["found_pct"], "flying_frames": len(fly),
            "rest_err_mm": float(np.linalg.norm(np.array(rows[5][1]["ball_mm"]) / 1e3 - rows[5][2]) * 1e3),
            "flight_rms_mm": (np.sqrt((err ** 2).mean(0)) * 1e3).round(1).tolist(),
            "ms_median": float(np.median([r["ms"] for _, r, _, _ in rows]))}


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


# -- live (reads only) ------------------------------------------------------------------------------------------------

def overlay(img, lens: Lens, res: dict, k: int, tr: FlightTracker, q):
    out = img.copy()
    region, box = tr._regions(q)[k]
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (60, 120, 60), 1, cv2.LINE_AA)
    z = res["px"][k]
    if z:
        cv2.circle(out, (round(z[0]), round(z[1])), max(3, round(z[2]) + 3), (0, 255, 255), 2, cv2.LINE_AA)
    if res["mode"] == "fly":
        p = np.array(res["ball_mm"]) / 1e3
        u, v = lens.project(p)[0]
        cv2.circle(out, (round(u), round(v)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        if res["landing"]:
            F = tr.geo.face_T(q)
            spot = F[:3, 3] + np.r_[np.array(res["landing"]["xy_mm"]) / 1e3, BALL_R]
            u, v = lens.project(spot)[0]
            cv2.drawMarker(out, (round(u), round(v)), (80, 220, 80), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    up = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    land = res["landing"]
    text = f"{res['mode']}  " + (f"lands in {1e3 * land['in_s']:.0f} ms at {land['xy_mm'][0]:+.0f},{land['xy_mm'][1]:+.0f} mm" if land else
                                 (f"on paddle {res['on_paddle_mm'][0]:+.0f},{res['on_paddle_mm'][1]:+.0f} mm" if z else "no ball")) + \
        f"  found {res['found_pct']:.0f}%  {res['ms']:.1f} ms"
    cv2.rectangle(up, (0, 0), (up.shape[1], 34), (27, 67, 50), -1)
    cv2.putText(up, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (233, 242, 246), 1, cv2.LINE_AA)
    return up


def watch(names, seconds, host, log_dir: Path | None):
    from fr3.comms.jog_in import read

    from .avcam import AvCam
    lenses = [lens_from(newest_calibration(CAMS[n]), n) for n in names]
    cams = [AvCam("id:" + CAMS[n], W, H, 80.0, label="elp-" + n).start() for n in names]
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
    joints = lambda: np.radians(np.array(read(host, ports)["actual_joint_pos"], float))
    tr = FlightTracker(lenses, bounce_geometry(), load_colours())
    log = None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / "frames.jsonl", "w")
    try:
        end = time.monotonic() + 15
        while any(len(c.recv) < 20 for c in cams):
            if time.monotonic() > end:
                raise SystemExit("a camera sent no pictures: stop fr3.cams.stream, check the USB, run this in tmux")
            time.sleep(0.05)
        q, tq, shown, last = joints(), time.monotonic(), 0.0, None
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            got = [c.latest() for c in cams]
            t0 = got[0][0]
            if t0 is None or t0 == last:
                time.sleep(0.002)
                continue
            last = t0
            if time.monotonic() - tq > 0.1:
                q, tq = joints(), time.monotonic()
            pics = [img if (tt is not None and abs(tt - t0) < 0.02) else None for tt, img in got]
            res = tr.step(t0 - ARRIVAL, pics, q)
            if log:
                log.write(json.dumps(res) + "\n")
            if time.monotonic() - shown > 0.2:
                shown = time.monotonic()
                for k, (n, (tt, img)) in enumerate(zip(names, got)):
                    if img is not None:
                        LIVE.mkdir(parents=True, exist_ok=True)
                        tmp = LIVE / f"elp-{n}.part.jpg"
                        cv2.imwrite(str(tmp), overlay(img, lenses[k], res, k, tr, q), [cv2.IMWRITE_JPEG_QUALITY, 80])
                        tmp.replace(LIVE / f"elp-{n}.jpg")
                STATE.parent.mkdir(parents=True, exist_ok=True)
                STATE.write_text(json.dumps({**res, "cams": names, "updated": time.time()}))
    finally:
        for c in cams:
            c.stop()
        if log:
            log.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--watch", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--cams", nargs="+", default=["a"], choices=sorted(CAMS))
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--log", help="write every frame's result to this folder (frames.jsonl)")
    a = ap.parse_args(argv)
    if a.test:
        for n in (1, 2):
            print(json.dumps(test(n)))
        return 0
    watch(a.cams, a.seconds, a.host, Path(a.log) if a.log else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
