"""The orange ball on the FR3's paddle, from Camera A: where it is in the picture, and where on the paddle.

    .venv/bin/python -m fr3.cams.ball --measure        # ball on the paddle, lights as they will be: learn its colour
    .venv/bin/python -m fr3.cams.ball --watch          # live: overlay on the dashboard's Camera A, ball on the paddle in mm

Run from tmux (camera permission), with fr3.cams.stream stopped: only one process can open the camera.
Neither mode moves the arm; they only read its joint angles.

The finder is the SO-101's (so101/hw/ball_fast.py: Lab colour test in a small window around the prediction, centre
from the mask's moments, a full search only when lost), with the sizes set for this camera: from 2 m the 40 mm ball
is only 8-12 px in radius, where the SO-101's search refused anything under 12. Two changes for the FR3:

  where it looks   only inside the paddle's outline, projected from the calibration and the arm's joint angles. The
                   FR3's orange-red rings never enter the search, so roundness alone need not tell them apart.
  where the ball is  the pixel's line of sight meets the plane 20 mm above the face (the ball's centre when it rests
                   on it). One camera cannot judge depth from a 10 px ball's size; the face plane gives it instead.
The output is the ball's centre in the arm's base frame, which is what the balance policies take (obs["ball"]).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from fr3.dash import paths

ROOT = Path(__file__).resolve().parents[2]
CALIB = ROOT / "fr3" / "calibration"
COLOUR_FILE = ROOT / "out" / "fr3" / "cams" / "ball_colour.json"
LIVE = ROOT / "out" / "fr3" / "cams" / "live"
POLICY = ROOT / "fr3" / "policies" / "fr3-balance3-50ms" / "weights.npz"  # its face frame knows the turned racket
CAM = "elp-a"  # Camera A, by name: its unique id starts with its USB port, so the id changes when it is plugged elsewhere
W, H = 1280, 720
BALL_R = 0.020  # m
BLADE_R = 0.0785  # m
EDGE = 0.025  # m past the blade's edge still searched: a ball rolling off is still the ball

# sizes in full-resolution pixels, for a ball 1.5-2.5 m away
MIN_R, SEARCH_MIN_R, SEARCH_MAX_R = 3.0, 4.0, 25.0
SEARCH_FILL, SEARCH_FILL_MAX, SEARCH_CIRC, SEARCH_ASPECT = 0.55, 0.92, 0.55, 1.7
WINDOW_K, WINDOW_MARGIN = 2.5, 6.0
MERGED, NEAR, SIZE_MIN = 1.8, 2.5, 0.4


@dataclass(frozen=True)
class Colours:
    """The colour test in OpenCV Lab (0-255). Defaults are the SO-101's under a lamp; --measure writes this room's."""
    b_window: tuple = (145.0, 160.0)  # Otsu's b threshold in the window is clamped here
    b_search: float = 150.0
    l_min: float = 40.0
    a_range: tuple = (110.0, 175.0)


def load_colours(path: Path = COLOUR_FILE) -> Colours:
    if not path.exists():
        return Colours()
    d = json.loads(path.read_text())
    return Colours(tuple(d["b_window"]), float(d["b_search"]), float(d["l_min"]), tuple(d["a_range"]))


class Finder:
    """(u, v, r) of the ball in a 1280x720 BGR picture, in pixels; None if not found."""

    def __init__(self, colours: Colours | None = None):
        self.c = colours or Colours()

    def _mask(self, lab, b_lo):
        c = self.c
        return cv2.inRange(lab, (c.l_min, c.a_range[0], b_lo), (255, c.a_range[1], 255))

    def window(self, img, pred, r, speed=0.0, region=None):
        r = max(float(r), MIN_R)
        half = WINDOW_K * r + WINDOW_MARGIN + speed / 100.0
        x0, y0 = max(0, int(pred[0] - half)), max(0, int(pred[1] - half))
        x1, y1 = min(img.shape[1], int(pred[0] + half) + 1), min(img.shape[0], int(pred[1] + half) + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        lab = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
        t, _ = cv2.threshold(np.ascontiguousarray(lab[..., 2]), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = self._mask(lab, float(np.clip(t, *self.c.b_window)))
        if region is not None:
            mask[~region[y0:y1, x0:x1]] = 0
        n, labels, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        px, py = pred[0] - x0, pred[1] - y0
        best, best_score = None, 0.0
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 0.5 * math.pi * MIN_R ** 2 or w > MERGED * 2 * r:
                continue
            d = math.hypot(x + w / 2 - px, y + h / 2 - py) / r
            if d > NEAR + speed / 100.0 / r or w < SIZE_MIN * 2 * r:
                continue
            score = a * math.exp(-0.5 * (d / 1.5) ** 2) * min(a / (w * h) / 0.6, 1.0)
            if score > best_score:
                best, best_score = i, score
        if best is None:
            return None
        x, y, w, h, _ = st[best]
        M = cv2.moments((labels[y:y + h, x:x + w] == best).astype(np.uint8), binaryImage=True)
        return (x0 + x + M["m10"] / M["m00"], y0 + y + M["m01"] / M["m00"], 0.5 * w) if M["m00"] > 0 else None

    def search(self, img, region=None, box=None):
        """The roundest ball-coloured blob, only inside `region` (bool mask) and `box` (x0, y0, x1, y1)."""
        x0, y0, x1, y1 = box or (0, 0, img.shape[1], img.shape[0])
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        lab = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
        m = self._mask(lab, self.c.b_search)
        if region is not None:
            m[~region[y0:y1, x0:x1]] = 0
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None
        for k in cnts:
            A, P = cv2.contourArea(k), cv2.arcLength(k, True)
            bx, by, bw, bh = cv2.boundingRect(k)
            r = 0.5 * bw
            if not SEARCH_MIN_R <= r <= SEARCH_MAX_R:
                continue
            fill, circ, aspect = A / max(bw * bh, 1), 4 * math.pi * A / max(P * P, 1), max(bw, bh) / max(min(bw, bh), 1)
            if fill < SEARCH_FILL or fill > SEARCH_FILL_MAX or aspect > SEARCH_ASPECT or circ < SEARCH_CIRC:
                continue
            M = cv2.moments(k)
            if M["m00"] > 0 and (best is None or A * circ > best[0]):
                best = (A * circ, x0 + M["m10"] / M["m00"], y0 + M["m01"] / M["m00"], r)
        if best is None:
            return None
        return self.window(img, best[1:3], best[3], region=region) or best[1:]


def _T(p, q_xyzw):
    from scipy.spatial.transform import Rotation
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rotation.from_quat(q_xyzw).as_matrix(), p
    return M


def cam_uid() -> str:
    """Camera A's unique id now, in whichever USB port it is (2026-12-16: the id of its old port was written here, so
    balancing waited 15 s for a camera that was not there)."""
    from .stereo_calib import present_uids
    uids = present_uids()
    if CAM not in uids:
        raise SystemExit("Camera A is not plugged in")
    return uids[CAM]


def newest_calibration() -> Path:
    """The newest passing real calibration of Camera A, whichever port it was made in. Chosen by the old port's id
    before: after a port change that kept returning one from before the camera was moved (8 cm, 2026-12-16)."""
    for f in sorted(CALIB.glob(f"*-{CAM}.json"), reverse=True):
        d = json.loads(f.read_text())
        if d.get("kind") == "real" and (d.get("result") or {}).get("pass") and paths.made_here(d):
            return f
    raise FileNotFoundError("no passing real calibration of Camera A made on this computer: calibrate first")


class Paddle:
    """Camera A's calibration and the paddle face: the face's outline in the picture, and pixels to the base frame."""

    def __init__(self, calib: Path | None = None, policy: Path = POLICY):
        from fr3.balance import core
        self.file = calib or newest_calibration()
        d = json.loads(self.file.read_text())
        L, r = d["lens"], d["result"]
        if (L["width"], L["height"]) != (W, H):
            raise ValueError(f"calibration is for {L['width']}x{L['height']}, not {W}x{H}")
        self.lens = np.array([L["f_px"], L["cx"], L["cy"], L["k1"], L.get("k2", 0.0)])
        self.T_bc = _T(r["camera_in_base"]["position_m"], r["camera_in_base"]["quat_xyzw"])
        self.T_cb = np.linalg.inv(self.T_bc)
        w = np.load(policy)
        self.geo = core.Geometry(w["dh_a"], w["dh_d"], w["dh_alpha"], w["face"])

    def project(self, p_base) -> np.ndarray:
        from .calibrate import project
        p = (self.T_cb @ np.c_[np.atleast_2d(p_base), np.ones(len(np.atleast_2d(p_base)))].T).T[:, :3]
        return project(self.lens, p)

    def outline(self, q, extra=EDGE, n=48) -> np.ndarray:
        """The searched disc's edge (blade + `extra`, at the ball centre's height) in pixels."""
        F = self.geo.face_T(q)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        R = BLADE_R + extra
        pts = np.c_[R * np.cos(a), R * np.sin(a), np.full(n, BALL_R), np.ones(n)]
        return self.project((F @ pts.T).T[:, :3])

    def region(self, q, shape=(H, W)):
        """(bool mask, box) of where to look."""
        poly = self.outline(q)
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        x0, y0 = np.floor(poly.min(0)).astype(int) - 2
        x1, y1 = np.ceil(poly.max(0)).astype(int) + 3
        return m.astype(bool), (max(x0, 0), max(y0, 0), min(x1, shape[1]), min(y1, shape[0]))

    def to_base(self, uv, q) -> np.ndarray | None:
        """The ball's centre in the base frame: the pixel's line of sight meets the plane BALL_R above the face."""
        from .calibrate import undistort
        f, cx, cy = self.lens[:3]
        u, v = undistort(self.lens, np.array([uv], float))[0]
        ray = self.T_bc[:3, :3] @ np.array([(u - cx) / f, (v - cy) / f, 1.0])
        o = self.T_bc[:3, 3]
        F = self.geo.face_T(q)
        n, p0 = F[:3, 2], F[:3, 3] + BALL_R * F[:3, 2]
        den = ray @ n
        if abs(den) < 1e-6:
            return None
        s = ((p0 - o) @ n) / den
        return o + s * ray if s > 0 else None

    def on_face(self, p_base, q) -> np.ndarray:
        return self.geo.on_face(p_base, q)


class Tracker:
    """Window around the last place; a search inside the paddle's outline when lost. step(img, q) -> dict."""

    LOST_AFTER = 3  # frames without the ball before searching again

    def __init__(self, paddle: Paddle, colours: Colours | None = None):
        self.p, self.f = paddle, Finder(colours)
        self.last, self.miss, self.vel = None, 0, np.zeros(2)

    def step(self, img, q) -> dict:
        t0 = time.perf_counter()
        region, box = self.p.region(q, img.shape[:2])
        z, mode = None, "search"
        if self.last is not None and self.miss < self.LOST_AFTER:
            pred = np.array(self.last[:2]) + self.vel
            z, mode = self.f.window(img, pred, self.last[2], float(np.hypot(*self.vel)) * 80, region), "window"
        if z is None:
            z = self.f.search(img, region, box)
            mode = "search" if mode == "search" else "window+search"
        out = {"mode": mode, "ms": None, "px": None, "base": None, "face": None}
        if z is None:
            self.miss += 1
            if self.miss >= self.LOST_AFTER:
                self.last, self.vel = None, np.zeros(2)
        else:
            if self.last is not None:
                self.vel = 0.5 * self.vel + 0.5 * (np.array(z[:2]) - np.array(self.last[:2]))
            self.last, self.miss = z, 0
            b = self.p.to_base(z[:2], q)
            out.update(px=[float(z[0]), float(z[1]), float(z[2])], base=None if b is None else b.tolist(),
                       face=None if b is None else self.p.on_face(b, q).tolist())
        out["ms"] = 1e3 * (time.perf_counter() - t0)
        return out


def draw(img, q, paddle: Paddle, res: dict | None, note=""):
    """The overlay for the dashboard, turned upright like fr3.cams.stream's pictures."""
    out = img.copy()
    cv2.polylines(out, [np.round(paddle.outline(q, 0.0)).astype(np.int32)], True, (60, 200, 60), 1, cv2.LINE_AA)
    cv2.polylines(out, [np.round(paddle.outline(q)).astype(np.int32)], True, (60, 120, 60), 1, cv2.LINE_AA)
    if res and res.get("px"):
        u, v, r = res["px"]
        cv2.circle(out, (round(u), round(v)), max(3, round(r) + 3), (0, 255, 255), 2, cv2.LINE_AA)
    up = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    face = res.get("face") if res else None
    text = (f"ball {1e3 * face[0]:+.0f}, {1e3 * face[1]:+.0f} mm on paddle" if face else "no ball") + \
        (f"  {res['ms']:.1f} ms" if res else "") + (f"  {note}" if note else "")
    cv2.rectangle(up, (0, 0), (up.shape[1], 34), (27, 67, 50), -1)
    cv2.putText(up, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (233, 242, 246), 1, cv2.LINE_AA)
    return up


# -- live, on the real camera and arm (reads only) -----------------------------------------------------------------

def _open(host):
    from fr3.comms.jog_in import read

    from .avcam import AvCam
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
    cam = AvCam("id:" + cam_uid(), W, H, 80.0, label=CAM).start()
    end = time.monotonic() + 15
    while len(cam.recv) < 40:
        if time.monotonic() > end:
            cam.stop()
            raise SystemExit("the camera sent no pictures: stop fr3.cams.stream, and run this in tmux")
        time.sleep(0.05)
    return cam, lambda: np.radians(np.array(read(host, ports)["actual_joint_pos"], float))


def _write(img):
    LIVE.mkdir(parents=True, exist_ok=True)
    tmp = LIVE / "elp-a.part.jpg"
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    tmp.replace(LIVE / "elp-a.jpg")


def measure(paddle: Paddle, cam, joints, seconds=5.0) -> dict:
    """The ball's colour, and the paddle region's, from pictures with the ball resting on the paddle. The ball is the
    most orange round blob inside the outline, found with a loose test; the thresholds go between it and the rest."""
    balls, rest, n = [], [], 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        _, img = cam.latest()
        q = joints()
        region, (x0, y0, x1, y1) = paddle.region(q)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        loose = Finder(Colours(b_window=(150, 175), b_search=152, l_min=60, a_range=(105, 168)))  # red rubber is a 181: out
        z = loose.search(img, region, (x0, y0, x1, y1))
        if z is None:
            time.sleep(0.1)
            continue
        u, v, r = z
        yy, xx = np.mgrid[0:H, 0:W]
        d = np.hypot(xx - u, yy - v)
        balls.append(lab[(d < 0.7 * r)])
        rest.append(lab[region & (d > 1.8 * r)])
        n += 1
        time.sleep(0.1)
    if n < 5:
        raise SystemExit(f"found a ball in only {n} pictures: is it on the paddle, and lit?")
    B, R = np.concatenate(balls).astype(float), np.concatenate(rest).astype(float)
    pb = lambda a, k, c: float(np.percentile(a[:, c], k))
    ball_b_lo, rest_b_hi = pb(B, 10, 2), pb(R, 99.5, 2)
    if ball_b_lo <= rest_b_hi:
        print(f"warning: ball and paddle area overlap in b ({ball_b_lo:.0f} vs {rest_b_hi:.0f}); more light helps")
    mid = (ball_b_lo + rest_b_hi) / 2
    c = Colours(b_window=(round(min(mid, rest_b_hi + 2)), round(max(mid, ball_b_lo))), b_search=round(mid),
                l_min=round(max(5.0, pb(B, 2, 0) - 5)), a_range=(round(pb(B, 1, 1) - 6), round(pb(B, 99, 1) + 6)))
    rep = {**asdict(c), "pictures": n, "measured": time.strftime("%Y-%m-%d %H:%M"), "calibration": paddle.file.name,
           "ball_Lab_p10_p50_p90": np.percentile(B, [10, 50, 90], 0).round(1).tolist(),
           "paddle_area_b_p50_p99_5": [pb(R, 50, 2), rest_b_hi]}
    COLOUR_FILE.parent.mkdir(parents=True, exist_ok=True)
    COLOUR_FILE.write_text(json.dumps(rep, indent=1))
    return rep


def watch(paddle: Paddle, cam, joints, seconds: float, colours: Colours):
    tr = Tracker(paddle, colours)
    t_end, n, found, ms, shown, q, tq = time.monotonic() + seconds, 0, 0, [], 0.0, joints(), 0.0
    last_t = None
    while time.monotonic() < t_end:
        t, img = cam.latest()
        if t == last_t:
            time.sleep(0.002)
            continue
        last_t = t
        if time.monotonic() - tq > 0.1:  # the joints over the network, ten times a second: the arm is still here
            q, tq = joints(), time.monotonic()
        res = tr.step(img, q)
        n += 1
        found += res["px"] is not None
        ms.append(res["ms"])
        if time.monotonic() - shown > 0.2:
            _write(draw(img, q, paddle, res, f"found {100 * found / n:.0f}%"))
            shown = time.monotonic()
            f = res["face"]
            print(f"{n:6d} {res['mode']:13s} " + (f"face {1e3 * f[0]:+6.1f} {1e3 * f[1]:+6.1f} mm, height {1e3 * f[2]:+5.1f}  px {res['px'][0]:.1f},{res['px'][1]:.1f} r {res['px'][2]:.1f}"
                                                  if f else "no ball") + f"  {res['ms']:.2f} ms", flush=True)
    print(f"{n} pictures, ball found in {100 * found / max(n, 1):.0f}%, finder {np.median(ms):.2f} ms median, {np.max(ms):.2f} worst")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--measure", action="store_true", help="learn the ball's colour (ball resting on the paddle)")
    g.add_argument("--watch", action="store_true", help="track live and show it on the dashboard")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--calibration", help="a fr3/calibration/*.json (default: newest passing one of Camera A)")
    a = ap.parse_args(argv)
    paddle = Paddle(Path(a.calibration) if a.calibration else None)
    print("calibration", paddle.file.name)
    cam, joints = _open(a.host)
    try:
        if a.measure:
            rep = measure(paddle, cam, joints, min(a.seconds, 10.0))
            print(json.dumps(rep, indent=1))
        else:
            watch(paddle, cam, joints, a.seconds, load_colours())
    finally:
        cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
