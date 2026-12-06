"""How close is the camera calibration to reality? Pools every calibration session's pictures and measures it.

    .venv/bin/python -m fr3.cams.calib_eval                      # every real session in out/fr3/cams/calib/
    .venv/bin/python -m fr3.cams.calib_eval --since 20261205-0100 --sim

There is no ruler in the room, so reality is checked against what we DO know independently of the camera:
the arm's own joint readings (its kinematics match the box's to 0.4 mm, fr3-zero-pose-matches), the printed tag
sizes (70 and 56 mm), and the CAD gap between the two tags (65.8 mm).

  paddle_mm      THE headline. Sessions left out of the fit, one at a time: where the arm + calibration put the
                 middle of the racket's blade, against where the camera alone sees it in that picture (the tag's pose
                 from its four corners, carried to the blade by the CAD). Split into sideways (across the camera's
                 line of sight, which a ball position needs) and depth (along it; one small tag measures that badly).
  held_px/mm     Pixel miss on those left-out sessions, and that miss in mm at the tag's distance.
  scale          Tag sizes solved as unknowns: 1.000 means the lens and distance are consistent with the arm's metres.
  tag_gap_mm     Distance between the two tag centres, against the CAD's 65.8 mm (only if tag 9 was seen enough).
  camera_spread  How far apart independent sessions put the camera: repeatability, not accuracy.
  jitter_px      Corner noise with the arm still, before and after the edge refinement: the floor for everything.
Every figure is given for raw detector corners and for refined ones.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from fr3.dash import calib

from . import calibrate as C

PADDLE_TIP = np.r_[C.TURN[:3, :3] @ np.array([0.0, 0.0, C.S.PADDLE_REACH]), 1.0]  # middle of the blade, tool frame
EVAL = C.ROOT / "out" / "fr3" / "cams" / "eval"


def load(sessions_dir: Path, since: str = "", sim: bool = False):
    """{session: [(joints, T_bf, {id: corners}, name, raw/refined dicts, stats)]} from views.jsonl files."""
    planner = C.Planner(0)
    out = {}
    for d in sorted(sessions_dir.iterdir()):
        f = d / "views.jsonl"
        if not f.exists() or d.name < since or (("-sim" in d.name) != sim):
            continue
        rows = []
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "tags_refined" not in r:  # sessions before refinement existed
                continue
            q = np.radians(r["joints_deg"])
            T = planner.T(q)
            rows.append({"q": q, "T": T, "name": r["file"],
                         "raw": {int(k): np.array(v) for k, v in r["tags_raw"].items()},
                         "refined": {int(k): np.array(v) for k, v in r["tags_refined"].items()},
                         "stats": r.get("stats", {})})
        if rows:
            out[d.name] = rows
    return out


def views_of(rows, kind):
    return [(r["q"], r["T"], r[kind], r["name"]) for r in rows if r[kind]]


def solve_scaled(views, lens0, T0, scale):
    """The solve with both printed tag sizes multiplied by `scale`."""
    keep = {m: C.MARKERS[m]["size"] for m in C.MARKERS}
    try:
        for m in C.MARKERS:
            C.MARKERS[m]["size"] = keep[m] * scale
        return C.solve(views, lens0, T0)
    finally:
        for m in C.MARKERS:
            C.MARKERS[m]["size"] = keep[m]


def paddle_errors(sol, views):
    """Per picture with tag 8: blade middle by arm + calibration vs by the camera alone. (sideways, depth) in mm."""
    side, depth = [], []
    for _, T_bf, obs, _ in views:
        if C.FRONT not in obs:
            continue
        T_cm = C.marker_in_camera(sol["lens"], obs[C.FRONT], C.MARKERS[C.FRONT]["size"])
        seen = sol["T_bc"] @ T_cm @ calib.inv(sol["T_fm"]) @ PADDLE_TIP
        pred = T_bf @ PADDLE_TIP
        ray = pred[:3] - sol["T_bc"][:3, 3]
        ray /= np.linalg.norm(ray)
        e = (seen - pred)[:3]
        depth.append(abs(e @ ray) * 1000)
        side.append(np.linalg.norm(e - (e @ ray) * ray) * 1000)
    return np.array(side), np.array(depth)


def rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else None


def evaluate(sessions: dict, kind: str) -> dict:
    lens0 = np.array([C.F_GUESS, C.W / 2, C.H / 2, 0, 0])
    allv = [v for rows in sessions.values() for v in views_of(rows, kind)]
    if len(allv) < C.MIN_VIEWS:
        return {"views": len(allv), "note": "too few pictures"}
    pooled = C.solve(allv, lens0)
    out = {"views": len(allv), "sessions": len(sessions), "fit_px": pooled["fit_px"],
           "lens": dict(zip(["f_px", "cx", "cy", "k1", "k2"], map(float, pooled["lens"]))),
           "camera_m": pooled["T_bc"][:3, 3].round(4).tolist()}
    # scale: the tag size the arm's metres prefer
    cost = lambda s: sum(C.view_error(solve_scaled(allv, pooled["lens"], pooled["T_bc"], s), v) ** 2 for v in allv)
    best = minimize_scalar(cost, bounds=(0.94, 1.06), method="bounded", options={"xatol": 1e-4})
    out["scale"] = float(best.x)
    out["tag8_mm_from_scale"] = float(best.x * C.MARKERS[C.FRONT]["size"] * 1000)
    # tags
    n9 = sum(C.BACK in v[2] for v in allv)
    rel = calib.inv(pooled["T_fm"]) @ pooled["T_bm"]
    out["tag9_pictures"] = n9
    out["tag_gap_mm"] = float(np.linalg.norm(rel[:3, 3]) * 1000) if n9 >= 3 else None
    out["tag8_off_cad_mm"] = float(np.linalg.norm(pooled["T_fm"][:3, 3] - C.T_FM_CAD[:3, 3]) * 1000)
    # leave one session out
    held_px, held_mm, side, depth, per = [], [], [], [], {}
    for name, rows in sessions.items():
        test = views_of(rows, kind)
        train = [v for n, r in sessions.items() if n != name for v in views_of(r, kind)]
        if len(test) < 3 or len(train) < C.MIN_VIEWS:
            continue
        sol = C.solve(train, pooled["lens"], pooled["T_bc"])
        sc = C.score(sol, test)
        s_, d_ = paddle_errors(sol, test)
        held_px.append(sc["px"]); held_mm.append(sc["mm"]); side += list(s_); depth += list(d_)
        per[name] = {"px": sc["px"], "mm": sc["mm"], "paddle_side_mm": rms(s_), "paddle_depth_mm": rms(d_)}
    if len(sessions) == 1:  # one session: hold out every fourth picture instead
        # every fifth picture: pictures alternate tag 8 / tag 9 (wrist 0 / 180), so a step of 4 would test one tag only
        test, train = allv[2::5], [v for k, v in enumerate(allv) if k % 5 != 2]
        sol = C.solve(train, pooled["lens"], pooled["T_bc"])
        sc = C.score(sol, test)
        s_, d_ = paddle_errors(sol, test)
        held_px, held_mm, side, depth = [sc["px"]], [sc["mm"]], list(s_), list(d_)
        out["held_out_by"] = "every fifth picture (only one session)"
    out.update({"held_px": rms(held_px), "held_mm": rms(held_mm), "paddle_side_mm": rms(side),
                "paddle_side_p95_mm": float(np.percentile(side, 95)) if side else None,
                "paddle_depth_mm": rms(depth), "per_session": per})
    # repeatability
    cams = []
    for name, rows in sessions.items():
        v = views_of(rows, kind)
        if len(v) >= C.MIN_VIEWS:
            try:
                cams.append(C.solve(v, pooled["lens"], pooled["T_bc"])["T_bc"][:3, 3])
            except ValueError:
                pass
    out["camera_spread_mm"] = float(np.linalg.norm(np.std(cams, 0)) * 1000) if len(cams) >= 2 else None
    # noise floor
    key = "jitter_raw_px" if kind == "raw" else "jitter_refined_px"
    jit = [st[key] for rows in sessions.values() for r in rows for st in r["stats"].values() if st.get(key) is not None]
    out["jitter_px"] = float(np.median(jit)) if jit else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="", help="only sessions whose folder name sorts at or after this")
    ap.add_argument("--sim", action="store_true", help="sim sessions instead of real ones")
    ap.add_argument("--out", help="write the report here (default out/fr3/cams/eval/<time>.json)")
    a = ap.parse_args(argv)
    sessions = load(C.OUT, a.since, a.sim)
    if not sessions:
        print("no sessions with refined corners yet")
        return 1
    rep = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "sessions": list(sessions),
           "raw": evaluate(sessions, "raw"), "refined": evaluate(sessions, "refined")}
    EVAL.mkdir(parents=True, exist_ok=True)
    path = Path(a.out) if a.out else EVAL / (time.strftime("%Y%m%d-%H%M%S") + ".json")
    path.write_text(json.dumps(rep, indent=1, default=float))
    for kind in ("raw", "refined"):
        r = rep[kind]
        if "held_px" not in r:
            print(kind, r)
            continue
        f = lambda x, n=1: "-" if x is None else f"{x:.{n}f}"
        print(f"{kind:8s} {r['sessions']} sessions, {r['views']} pictures | held out {f(r['held_px'], 2)} px, {f(r['held_mm'])} mm | "
              f"paddle sideways {f(r['paddle_side_mm'])} mm (p95 {f(r['paddle_side_p95_mm'])}), depth {f(r['paddle_depth_mm'])} mm | "
              f"scale {r['scale']:.4f} (tag 8 = {r['tag8_mm_from_scale']:.2f} mm) | tag gap {f(r['tag_gap_mm'])} mm (CAD {C.CAD_GAP_MM:.1f}) | "
              f"camera spread {f(r['camera_spread_mm'])} mm | jitter {f(r['jitter_px'], 3)} px")
    print("written", path.relative_to(C.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
