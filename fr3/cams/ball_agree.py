"""Where do the two cameras say a STILL ball is, relative to the robot, and how far apart are they?

    .venv/bin/python -m fr3.cams.ball_agree                      # newest two-camera calibration, ~2 s of pictures
    .venv/bin/python -m fr3.cams.ball_agree --seconds 4 --table-z 0.0

Reads only: never moves the arm. Stop fr3.cams.stream first and run in tmux (camera permission).

For each camera, the ball is found in every picture (the trained network, the colour finder if the network misses) and
the median centre and radius are kept. Then, in the robot's base frame:

  each camera alone, two ways
    on the table   its line of sight meets the plane one ball radius above the table top (--table-z, the base frame's
                   z of the surface the ball rests on; the arm is bolted to the table, so 0)
    by its size    its line of sight at the depth the ball's size says (f x 20 mm / radius px; rough: 0.5 px is ~5 cm)
  both together
    ray gap        the shortest distance between the two lines of sight: the disagreement itself, no table, no size
    fused          the point whose picture lands nearest both pixels (least squares in pixels, fr3.cams.stereo_calib.fuse)
                   and how far it is from the table plane (a check that needs neither camera to be right on its own)

Writes out/fr3/cams/ball_agree/<time>/ (result.json; pictures stay in out/, they show the room).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from fr3.dash import paths

from . import calibrate as C
from . import stereo_calib as S
from .ball import BALL_R

OUT = C.ROOT / "out" / "fr3" / "cams" / "ball_agree"


def newest_stereo(anyones=False):
    """{label: record} of the newest two-camera calibration (both files of one session). `anyones`: also one made on
    another computer, for drawn pictures only, never for a real arm or camera."""
    by = {}
    for f in sorted(paths.CALIBRATION.glob("*.json"), reverse=True):
        r = json.loads(f.read_text())
        st = r.get("stereo")
        if r.get("kind") == "real" and st and (anyones or paths.made_here(r)):
            by.setdefault(st["session"], {})[r["settings"]["camera"]] = r
            if len(by[st["session"]]) >= 2:
                return st["session"], by[st["session"]]
    raise FileNotFoundError("no two-camera calibration made on this computer: run fr3.cams.stereo_calib first")


def cam_of(rec):
    L, c = rec["lens"], rec["result"]["camera_in_base"]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rot.from_quat(c["quat_xyzw"]).as_matrix(), c["position_m"]
    return T, np.array([L["f_px"], L["cx"], L["cy"], L["k1"], L.get("k2", 0.0)])


def brighten(img, target=120.0):
    """A dark picture (fixed short exposure) scaled up to about the brightness the ball network learned on (auto)."""
    m = float(img.mean())
    return img if m >= 0.8 * target else cv2.convertScaleAbs(img, alpha=min(target / max(m, 1.0), 6.0))


def _blob(L, u, v, r, mask=None):
    """Otsu on lightness (only over `mask` if given): the blob nearest (u, v) -> (cx, cy, area, roundness) or None."""
    vals = L[mask] if mask is not None else L.ravel()
    if vals.size < 16:
        return None
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((L > t) & (mask if mask is not None else True)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        d = np.hypot(cen[i][0] - u, cen[i][1] - v)
        if st[i, cv2.CC_STAT_AREA] > 20 and d < 2 * r + 5 and (best is None or d < best[0]):
            best = (d, i)
    if best is None:
        return None
    i = best[1]
    ys, xs = np.nonzero(lab == i)
    far = float(np.sqrt(((xs - cen[i][0]) ** 2 + (ys - cen[i][1]) ** 2).max())) + 0.5
    a = float(st[i, cv2.CC_STAT_AREA])
    return float(cen[i][0]), float(cen[i][1]), a, a / (np.pi * far * far), lab == i


def refine(img, z):
    """The ball's centre from its own pixels: in a window around a finder's guess (u, v, r), the bright blob nearest the
    guess (Otsu on Lab lightness), its centroid and the radius of a disc of its area. The network's centre drifts to
    the ball's edge in dim light (2026-12-06 evening: 11 mm ray gap from the network, 0.8 mm refined). None if no blob.
    When the lit paddle joins the ball in that blob (not round), Otsu again inside the blob keeps the brighter ball:
    at 10 ms Camera A's ball came out 21 px instead of 14, its centre 4 px off (7 mm ray gap)."""
    u, v, r = z
    h = int(max(3 * r, 25))
    x0, y0 = max(int(u) - h, 0), max(int(v) - h, 0)
    win = img[y0:int(v) + h, x0:int(u) + h]
    if win.shape[0] < 8 or win.shape[1] < 8:
        return None
    L = cv2.GaussianBlur(cv2.cvtColor(win, cv2.COLOR_BGR2LAB)[..., 0], (3, 3), 0)
    b = _blob(L, u - x0, v - y0, r)
    for _ in range(2):  # not round: split it again, inside itself
        if b is None or b[3] >= 0.6:
            break
        b2 = _blob(L, u - x0, v - y0, r, b[4])
        if b2 is None or b2[2] < 0.25 * np.pi * r * r or b2[3] <= b[3]:
            break
        b = b2
    if b is None:
        return None
    rr = float(np.sqrt(b[2] / np.pi))
    if not 0.5 * r <= rr <= 3 * r + 5:  # not a ball-sized blob: keep the finder's answer
        return None
    return (b[0] + x0, b[1] + y0, rr)


def _yellow(g, u, v, r, lo, hi, reach):
    h = g.shape
    yy, xx = np.mgrid[0:h[0], 0:h[1]]
    d = np.hypot(xx - u, yy - v)
    core, ring = g[d < 0.5 * r], g[(d > 1.6 * r) & (d < 2.4 * r)]
    if core.size < 10 or ring.size < 10:
        return None
    core, bg = float(np.median(core)), float(np.median(ring))
    if core - bg < 6:
        return None
    n, lab, st, cen = cv2.connectedComponentsWithStats(((g > (core + bg) / 2) & (d < reach * r)).astype(np.uint8), connectivity=4)
    i = lab[min(max(int(round(v)), 0), h[0] - 1), min(max(int(round(u)), 0), h[1] - 1)]
    if i == 0:
        return None
    rr = float(np.sqrt(st[i, cv2.CC_STAT_AREA] / np.pi))
    return (float(cen[i][0]), float(cen[i][1]), rr) if lo * r <= rr <= hi * r else None


def centre_by_colour(img, z):
    """The ball's centre from its yellow (Lab b), the ball being 11-17 px in both cameras over the paddle. Lightness
    (`refine`) joins the ball with a hand or the wooden chair in daylight: on 2026-12-16, the real ball held 10-20 cm up,
    the two cameras' lines passed 17.5 mm apart with it and 2.0 mm with this; by night 2.5 mm. None when not clear."""
    u, v, r = z
    r, h = min(max(float(r), 11.0), 17.0), 48
    x0, y0 = max(int(u) - h, 0), max(int(v) - h, 0)
    win = img[y0:int(v) + h, x0:int(u) + h]
    if win.shape[0] < 8 or win.shape[1] < 8:
        return None
    g = cv2.GaussianBlur(cv2.cvtColor(win, cv2.COLOR_BGR2LAB)[..., 2], (3, 3), 0)
    b = _yellow(g, u - x0, v - y0, r, 0.5, 1.7, 1.9)
    if b is not None:  # again from its own centre and size
        b = _yellow(g, b[0], b[1], min(max(b[2], 11.0), 17.0), 0.6, 1.4, 1.5)
    return None if b is None else (b[0] + x0, b[1] + y0, b[2])


class Finders:
    def __init__(self):
        from .flight import BrightFinder, NetFinder, MODEL
        from .ball import load_colours
        self.net = NetFinder() if MODEL.exists() else None
        self.col = BrightFinder(load_colours())

    def __call__(self, img):
        """(u, v, r) or None, and which finder answered (its centre refined from the ball's own pixels when possible)."""
        z, how = self._find(img)
        if z is not None and self.refine:
            zr = refine(img, z)
            if zr is not None:
                return zr, how + "+refined"
        return z, how

    refine = True

    def _find(self, img):
        img = brighten(img)
        z = self.net.search(img) if self.net is not None else None
        if z is not None:
            return tuple(z[:3]), "net"
        z = self.col.search(img)
        if z is not None:
            return tuple(z[:3]), "colour"
        if self.net is not None:  # dim evening light: the network is less sure of a ball it learned in daylight
            z = self.net._answer(self.net.heat(img), None, self.LOW)
            if z is not None:
                return tuple(z[:3]), "net-low"
        return None, None

    LOW = 0.15


def find_ball(frames, finders=None):
    """Median (u, v, r) over the frames, and the share found. frames: pictures, or (t, picture) pairs."""
    finders = finders or Finders()
    hits, how = [], []
    for img in frames:
        img = img[1] if isinstance(img, tuple) else img
        z, h = finders(img)
        how.append(h)
        if z is not None:
            hits.append(z)
    if not hits:
        return None, 0.0, how
    h = np.array(hits, float)
    med = np.median(h, 0)
    keep = np.linalg.norm(h[:, :2] - med[:2], axis=1) < max(3.0, med[2])  # one ball: drop stray answers
    return np.median(h[keep], 0), float(keep.sum() / len(frames)), how


def pairs(cams, pics, table_z, finders=None, within=0.006):
    """Frame by frame: the two cameras' pictures taken at about the same moment (arrival within `within` s), the
    ball in each, and the disagreement of that pair. Works for a ball that moves."""
    finders = finders or Finders()
    a, b = list(cams)[:2]
    found = {lab: [(t, finders(img)[0]) for t, img in pics[lab]] for lab in (a, b)}
    tb = np.array([t for t, _ in found[b]])
    rows = []
    for t, za in found[a]:
        if za is None or not len(tb):
            continue
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) > within or found[b][j][1] is None:
            continue
        zb = found[b][j][1]
        ra, rb = S.ray(*cams[a], za[:2]), S.ray(*cams[b], zb[:2])
        gap, _ = S.ray_gap(ra, rb)
        p, miss = S.fuse([cams[a], cams[b]], [za[:2], zb[:2]])
        rows.append({"t": t, "dt_ms": (tb[j] - t) * 1e3, "gap_mm": gap * 1e3, "fused_m": p, "miss_px": miss,
                     "r_px": (za[2], zb[2]), "px": (za[:2], zb[:2])})
    if not rows:
        return {"pairs": 0, "found": {lab: sum(z is not None for _, z in found[lab]) / max(len(found[lab]), 1) for lab in (a, b)}}
    g = np.array([r["gap_mm"] for r in rows])
    P = np.array([r["fused_m"] for r in rows])
    M = np.array([r["miss_px"] for r in rows])
    still = np.linalg.norm(P - np.median(P, 0), axis=1) < 0.01
    return {"pairs": len(rows), "found": {lab: sum(z is not None for _, z in found[lab]) / len(found[lab]) for lab in (a, b)},
            "ray_gap_median_mm": float(np.median(g)), "ray_gap_p90_mm": float(np.percentile(g, 90)),
            "ray_gap_worst_mm": float(g.max()), "pixel_miss_median_px": dict(zip((a, b), np.median(M, 0).round(2).tolist())),
            "fused_median_m": np.median(P, 0).tolist(), "ball_moved_mm": float(np.linalg.norm(P.max(0) - P.min(0)) * 1e3),
            "still_pairs": int(still.sum()), "fused_above_table_mm": float((np.median(P, 0)[2] - table_z - BALL_R) * 1e3),
            "pair_dt_ms_median": float(np.median([abs(r["dt_ms"]) for r in rows])),
            "first_last": [{"t": round(r["t"] - rows[0]["t"], 3), "gap_mm": round(r["gap_mm"], 2),
                            "fused_mm": (np.array(r["fused_m"]) * 1e3).round(1).tolist()} for r in (rows[0], rows[len(rows) // 2], rows[-1])]}


def alone(T, lens, uvr, table_z):
    o, d = S.ray(T, lens, uvr[:2])
    out = {"ray_origin_m": o.tolist(), "ray_dir": d.tolist()}
    zt = table_z + BALL_R
    if abs(d[2]) > 1e-6 and (zt - o[2]) / d[2] > 0:
        out["on_table_m"] = (o + (zt - o[2]) / d[2] * d).tolist()
    f = lens[0]
    depth = f * BALL_R / uvr[2]                     # along the optical axis
    cosang = d @ T[:3, 2]
    out["by_size_m"] = (o + depth / cosang * d).tolist()
    out["depth_by_size_m"] = float(depth)
    return out


def measure(cams, pics, table_z):
    """cams {lab: (T_bc, lens)}, pics {lab: [(t, picture)]} -> the full comparison: frame pairs, then medians."""
    labs = list(cams)
    fd = Finders()
    seen, res = {}, {"cameras": {}}
    if len(labs) >= 2:
        res["pairs"] = pairs(cams, pics, table_z, fd)
    for lab in labs:
        uvr, found, how = find_ball(pics[lab], fd)
        res["cameras"][lab] = {"found_share": found, "finder": {k: list(map(str, how)).count(k) for k in sorted(set(map(str, how)))}}
        if uvr is None:
            continue
        seen[lab] = uvr
        res["cameras"][lab].update({"px": uvr[:2].round(2).tolist(), "radius_px": round(float(uvr[2]), 2),
                                    **alone(*cams[lab], uvr, table_z)})
    if len(seen) < 2:
        res["error"] = "the ball was not found by both cameras: " + ", ".join(f"{k} {res['cameras'][k]['found_share']:.0%}" for k in labs)
        return res
    a, b = labs[:2]
    ra, rb = S.ray(*cams[a], seen[a][:2]), S.ray(*cams[b], seen[b][:2])
    gap, mid = S.ray_gap(ra, rb)
    p, miss = S.fuse([cams[a], cams[b]], [seen[a][:2], seen[b][:2]])
    ca, cb = res["cameras"][a], res["cameras"][b]
    res["both"] = {"ray_gap_mm": gap * 1e3, "midpoint_m": mid.tolist(), "fused_m": p.tolist(),
                   "fused_pixel_miss_px": dict(zip((a, b), miss.round(2).tolist())),
                   "fused_above_table_mm": (p[2] - table_z - BALL_R) * 1e3,
                   "angle_between_rays_deg": float(np.degrees(np.arccos(np.clip(abs(ra[1] @ rb[1]), 0, 1))))}
    if "on_table_m" in ca and "on_table_m" in cb:
        dA, dB = np.array(ca["on_table_m"]), np.array(cb["on_table_m"])
        res["both"]["on_table_a_minus_b_mm"] = ((dA - dB) * 1e3).round(1).tolist()
        res["both"]["on_table_apart_mm"] = float(np.linalg.norm(dA - dB) * 1e3)
        for lab, d in ((a, dA), (b, dB)):
            res["cameras"][lab]["on_table_vs_fused_mm"] = float(np.linalg.norm(d - p) * 1e3)
    sA, sB = np.array(ca["by_size_m"]), np.array(cb["by_size_m"])
    res["both"]["by_size_apart_mm"] = float(np.linalg.norm(sA - sB) * 1e3)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--table-z", type=float, default=0.0, help="m: base-frame z of the surface the ball rests on")
    a = ap.parse_args(argv)
    session, recs = newest_stereo()
    uids = S.present_uids()
    labs = [lab for lab in recs if lab in uids]
    cams = {lab: cam_of(recs[lab]) for lab in labs}
    from .avcam import AvCam
    out = OUT / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    av = {lab: AvCam("id:" + uids[lab], C.W, C.H, 80.0, label=lab).start() for lab in labs}
    pics = {lab: [] for lab in labs}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0 and min(len(c.recv) for c in av.values()) < 20:
            time.sleep(0.05)
        last = {lab: None for lab in labs}
        t1 = time.monotonic()
        while time.monotonic() - t1 < a.seconds:
            for lab, cam in av.items():
                t, img = cam.latest()
                if img is not None and t != last[lab]:
                    pics[lab].append((t, img.copy()))
                    last[lab] = t
            time.sleep(0.01)
    finally:
        for c in av.values():
            c.stop()
    res = measure(cams, pics, a.table_z)
    res.pop("first_last", None)
    res.update(session=session, frames={lab: len(v) for lab, v in pics.items()}, table_z_m=a.table_z)
    for lab in labs:
        if pics[lab]:
            for n in (0, len(pics[lab]) // 2, -1):  # untouched pictures, for checking the finders afterwards
                cv2.imwrite(str(out / f"raw-{lab}-{n % len(pics[lab]):03d}.png"), pics[lab][n][1])
            img = brighten(pics[lab][-1][1].copy())
            c = res["cameras"][lab]
            if "px" in c:
                cv2.circle(img, tuple(int(round(x)) for x in c["px"]), int(round(c["radius_px"])) + 6, (0, 255, 0), 2)
            cv2.imwrite(str(out / f"{lab}.jpg"), img)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=S._json))
    print(json.dumps(res, indent=1, default=S._json))
    print(f"written {out.relative_to(C.ROOT)}")
    return 0 if "both" in res else 1


if __name__ == "__main__":
    raise SystemExit(main())
