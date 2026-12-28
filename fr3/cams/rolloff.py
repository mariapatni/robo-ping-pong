"""Where does the tracker think the ball is at the moment it really goes over the paddle's rim?

    .venv/bin/python -m fr3.cams.rolloff out/fr3/cams/record/<run>          # a fr3.cams.record_pair recording

The user rolled the ball off the resting paddle (bounce home, arm still) in different directions (2026-12-09). A ball
starts to drop the instant its centre passes the rim: from then on it pivots about the rim's edge, so its centre moves
on a circle of radius BALL_R about that edge point. Truth needs no camera: in the paddle's face frame, the tipping path is

    (r - R_rim)^2 + h^2 = BALL_R^2       r: centre's distance from the face centre; h: its height above the face

Each take's tracked path (both cameras, fused, face frame) is fitted to that circle with one unknown radial offset dr:
dr is how far out the tracker puts the ball at the rim (+: it thinks the ball is further out than it is). Also kept:
the height of the resting ball (truth BALL_R), the direction of each roll, and how many frames each camera found.

Pictures are read from out/ and never copied anywhere. Writes <run>/rolloff.json and a summary to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from fr3.dash import paths

PAIR_S = 0.008  # two cameras' pictures taken within this (by AVFoundation's stamps) are a pair


def load_frames(run: Path):
    rows = [json.loads(l) for l in open(run / "frames.jsonl")]
    by = {"elp-a": [], "elp-b": []}
    for r in rows:
        by[r["cam"]].append(r)
    return by


def find_all(run: Path, lens, F, label, every=1):
    """(pts, (u, v, r) undistorted or None, distorted z) for every frame of one camera."""
    from fr3.bounce.real import Eye
    eye = Eye(lens)
    out = []
    frames = load_frames(run)[label]
    for k, r in enumerate(frames):
        if k % every:
            continue
        img = cv2.imread(str(run / label / f"{r['n']:06d}.jpg"))
        if img is None:
            continue
        z = eye.find(img, F)
        out.append((r["pts"] if r["pts"] else r["recv"], z))
        if k % 2000 == 0:
            print(f"  {label}: {k}/{len(frames)}", flush=True, file=sys.stderr)
    return out


def fuse_pairs(found, lenses):
    from fr3.cams import stereo_calib as S
    cams = [(L.T_bc, L.lens) for L in lenses]
    A, B = found
    tb = np.array([t for t, _ in B])
    pts = []
    for t, za in A:
        if za is None:
            continue
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) > PAIR_S or B[j][1] is None:
            continue
        zb = B[j][1]
        p, miss = S.fuse(cams, [za[:2], zb[:2]])
        pts.append((0.5 * (t + tb[j]), p, float(max(miss))))
    return pts


def takes(t, r, h, rest_h, gap=0.6):
    """Each roll-off: a stretch with the ball on the face (h near rest) that ends with it going over the rim.
    Returns index ranges (i0, i_tip_start, i_end) where the tip phase is where h falls from rest to rest - BALL_R."""
    from fr3.bounce.core import BALL_R
    out, i, n = [], 0, len(t)
    while i < n:
        if not (abs(h[i] - rest_h) < 0.004):
            i += 1
            continue
        j = i
        while j + 1 < n and t[j + 1] - t[j] < gap and h[j + 1] > rest_h - 0.004:
            j += 1
        # j: last frame resting; then the tip
        k = j
        while k + 1 < n and t[k + 1] - t[k] < 0.1 and h[k + 1] > rest_h - BALL_R and h[k + 1] < h[k] + 0.003:
            k += 1
        if k - j >= 3 and h[k] < rest_h - 0.006 and r[j] > 0.04:
            out.append((i, j, k))
        i = max(k, j) + 1
    return out


def fit_dr(r, h, R_rim, ball_r, rest_h):
    """Radial offset dr so the tipping points sit on the circle about the rim edge: (r - dr - R_rim)^2 + h'^2 = ball_r^2,
    h' = height of the centre above the rim edge (rest_h - ball_r is the tracker's own height bias, taken out)."""
    hb = h - (rest_h - ball_r)  # tracker height, with its resting bias removed: a resting ball is at ball_r
    best = None
    for dr in np.arange(-0.03, 0.03, 0.0002):
        x = r - dr - R_rim
        res = np.sqrt(np.maximum(x, 0) ** 2 + hb ** 2) - ball_r
        c = float(np.mean(res ** 2))
        if best is None or c < best[0]:
            best = (c, dr)
    return best[1], math.sqrt(best[0])


def main(argv=None) -> int:
    from fr3.bounce import sim as BS
    from fr3.bounce.core import BALL_R, BLADE_R
    from fr3.bounce.real import Lens, newest_pair
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args(argv)
    run = paths.ROOT / a.run
    session, recs = newest_pair()
    lenses = [Lens(lab, recs[lab]) for lab in ("elp-a", "elp-b")]
    J = [json.loads(l) for l in open(run / "joints.jsonl")]
    q = np.radians(np.median([j["q_deg"] for j in J if "q_deg" in j], 0))
    geo = BS.geometry(tuple(np.degrees(q)))
    F = geo.face_T(q)
    print("calibration", session, "joints", np.degrees(q).round(2).tolist(), file=sys.stderr)
    found = [find_all(run, L, F, L.label, a.every) for L in lenses]
    np.savez(run / "rolloff_finds.npz", **{f"{L.label}_t": np.array([t for t, _ in f]) for L, f in zip(lenses, found)},
             **{f"{L.label}_z": np.array([z if z is not None else (np.nan,) * 3 for _, z in f], float) for L, f in zip(lenses, found)})
    seen = [sum(z is not None for _, z in f) / max(len(f), 1) for f in found]
    P = fuse_pairs(found, lenses)
    t = np.array([p[0] for p in P])
    Fi = np.linalg.inv(F)
    loc = np.array([(Fi @ np.r_[p[1], 1])[:3] for p in P])
    r, h = np.hypot(loc[:, 0], loc[:, 1]), loc[:, 2]
    on = (r < 0.05) & (np.abs(h - BALL_R) < 0.01)
    rest_h = float(np.median(h[on])) if on.any() else BALL_R
    res = {"run": a.run, "calibration": session, "found": [round(s, 3) for s in seen], "pairs": len(P),
           "rest_height_mm": round(rest_h * 1e3, 2), "rest_height_truth_mm": BALL_R * 1e3,
           "pair_miss_px_median": round(float(np.median([p[2] for p in P])), 2), "rim_mm": BLADE_R * 1e3, "takes": []}
    for i0, j, k in takes(t, r, h, rest_h):
        sl = slice(j, k + 1)
        dr, rms = fit_dr(r[sl], h[sl], BLADE_R, BALL_R, rest_h)
        ang = math.degrees(math.atan2(loc[j, 1], loc[j, 0]))
        res["takes"].append({"t": round(float(t[j] - t[0]), 2), "direction_deg": round(ang, 1),
                             "r_at_tip_start_mm": round(float(r[j]) * 1e3, 1), "tip_frames": int(k - j + 1),
                             "dr_mm": round(dr * 1e3, 1), "fit_rms_mm": round(rms * 1e3, 2),
                             "speed_mm_s": round(float(np.hypot(*(loc[j, :2] - loc[max(i0, j - 8), :2])) / max(t[j] - t[max(i0, j - 8)], 1e-3)) * 1e3)})
    d = [x["dr_mm"] for x in res["takes"]]
    if d:
        res["dr_mm_median"], res["dr_mm_spread"] = float(np.median(d)), float(np.std(d))
    (run / "rolloff.json").write_text(json.dumps(res, indent=1))
    np.savez(run / "rolloff_track.npz", t=t, loc=loc)
    print(json.dumps({k: v for k, v in res.items() if k != "takes"}, indent=1))
    for x in res["takes"]:
        print(x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
