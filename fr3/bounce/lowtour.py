"""The low-point tour: does the clamper keep the paddle 10 in above the table, with the base held still? (user 2026-12-13)

From the balance home, with the base (j1) locked, the paddle is asked to go DOWN, slowly, at many places and tilts, and
to keep going: the reference path ends 30 cm lower, far below what is allowed. Only the clamper (fr3/bounce/clamp.py)
stops it, at 10 in (25.4 cm) above the table for any part of the paddle and the two wrist links that carry it. The
arm holds there for a moment, then comes back up the same way to home. Positions only: joints at most SPEED deg/s.

The table is a flat plane at the base's mounting face, everywhere, also past the round table's edge (fr3/sim/floor.py).

    .venv/bin/python -m fr3.bounce.lowtour --sim                                  # plan + every sim check, arm still
    .venv/bin/python -m fr3.bounce.lowtour --go --confirm "at the e-stop"         # drives the real arm

The whole stream is the clamper's output, computed first and checked pose by pose in sim (keep-out guard, the 10 in
floor, base still); a stop that fails any check is dropped and never driven. On the real arm the stream goes through
fr3/comms/client.py (guard again) with the base boxed to home +-0.3 deg, and the measured joints are logged: the report
gives the lowest paddle point from where the arm really was, and how far the base really moved.

Writes out/fr3/bounce/lowtour/<time>/result.json (and camera pictures at each low point: they show the room, out/ only).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np

from fr3.dash import paths

OUT = paths.ROOT / "out" / "fr3" / "bounce" / "lowtour"
LIVE = paths.ROOT / "out" / "fr3" / "cams" / "live"
HOME_DEG = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)  # balance home (Bounce 5/6 run from here; the user keeps it)
SPEED = 20.0  # deg/s, every joint: this round is about positions, not speed
ACC = 60.0  # deg/s2
DOWN = 0.30  # m the reference goes down: far past the 10 in floor, so only the clamper stops it
RATE = 0.04  # m/s the reference goes down and up
DWELL = 1.5  # s held at the lowest point
SHIFT = 0.10  # m the paddle's centre is moved forward/back/sideways
TILT = 25.0  # deg the face is leaned
TICK = 0.010
LIFT = 0.06  # m above the home height where the way back untilts
J1_BOX = 0.3  # deg: the real client refuses the base any further from home


def stops():
    """(name, centre shift (x, y) m, lean (wx, wy) deg): five places x five leans."""
    places = [("middle", (0, 0)), ("out", (SHIFT, 0)), ("in", (-SHIFT, 0)), ("left", (0, SHIFT)), ("right", (0, -SHIFT))]
    leans = [("level", (0, 0)), ("lean +x", (0, TILT)), ("lean -x", (0, -TILT)), ("lean +y", (-TILT, 0)), ("lean -y", (TILT, 0))]
    return [(f"{p} / {l}", np.array(c, float), np.radians(w)) for p, c in places for l, w in leans]


def reference(geo, shift, lean):
    """Joint path (rad) from home: tilt + move sideways at home height, then straight down DOWN m; the IK keeps the base
    at home (core.Geometry.lock). Returns (path, the index where the downward part starts, IK error m)."""
    q, out, worst = geo.home.copy(), [geo.home.copy()], 0.0
    c0 = geo.c_home
    n1 = max(int(np.linalg.norm(shift) / (RATE * TICK)), int(np.degrees(np.abs(lean).max()) / (SPEED * 0.7 * TICK)), 1)
    n2 = int(DOWN / (RATE * TICK))
    for k in range(1, n1 + n2 + 1):
        s1 = min(k / n1, 1.0)
        s1 = s1 * s1 * (3 - 2 * s1)
        dz = -DOWN * max(0, k - n1) / n2
        Td = geo.target_T(c0 + np.array([shift[0] * s1, shift[1] * s1, dz]), lean * s1)
        q = geo.ik(Td, q, iters=4)
        T = geo.face_T(q)
        worst = max(worst, float(np.linalg.norm(T[:3, 3] - Td[:3, 3])))
        out.append(q.copy())
    return np.array(out), n1, worst


def back_home(geo, q_bottom):
    """Joint path from a low pose back to home that never lowers any point of the paddle until it is well clear:
    straight up (orientation kept) to LIFT above the home height, there untilt and slide back over home, then straight
    down to home. Retracing the way down does not work: a tilted paddle resting on the floor dips its rim on the first
    step back, and the clamper (rightly) holds still for ever (sim 2026-12-13, every lean +x stop)."""
    from fr3.bounce.core import rotvec_to_R
    T0, q, out = geo.face_T(q_bottom), np.array(q_bottom, float), []
    top = geo.c_home[2] + LIFT
    R_rel = T0[:3, :3] @ geo.R_home.T
    w = np.array([R_rel[2, 1] - R_rel[1, 2], R_rel[0, 2] - R_rel[2, 0], R_rel[1, 0] - R_rel[0, 1]]) / 2
    ang = float(np.arcsin(min(np.linalg.norm(w), 1.0)))
    axis = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-9 else np.zeros(3)

    def pose(c, turn):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rotvec_to_R(axis * turn) @ geo.R_home, c
        return T
    c = T0[:3, 3].copy()
    legs = [(np.array([c[0], c[1], top]), ang), (np.array([*geo.c_home[:2], top]), 0.0), (geo.c_home.copy(), 0.0)]
    cur, turn = c, ang
    for c1, t1 in legs:
        n = max(int(np.linalg.norm(c1 - cur) / (RATE * TICK)), int(np.degrees(abs(t1 - turn)) / (SPEED * 0.5 * TICK)), 1)
        for k in range(1, n + 1):
            s_ = k / n
            q = geo.ik(pose(cur + (c1 - cur) * s_, turn + (t1 - turn) * s_), q, iters=4)
            out.append(q.copy())
        cur, turn = c1, t1
    m = int(np.degrees(np.abs(geo.home - q).max()) / (SPEED * 0.5 * TICK)) + 1
    out += [q + (geo.home - q) * (k / m) for k in range(1, m + 1)]
    return out


def plan_stop(name, shift, lean, geo, guard):
    from fr3.bounce.clamp import Clamp
    ref, n1, ik_err = reference(geo, shift, lean)
    cl = Clamp(geo.home, vmax_deg=SPEED, amax_deg=ACC)
    pad = np.array([n.startswith("paddle") for n in cl.names])
    stream, why = [], ""
    for r in ref:  # down: the clamper follows the reference until the floor stops it
        stream.append(cl(r))
    held = 0
    while held < int(DWELL / TICK):  # the reference stays at the bottom; the clamper must keep holding
        stream.append(cl(ref[-1]))
        held += 1
    low_i = len(stream) - 1
    for r in back_home(geo, stream[-1]):  # up with the tilt kept, untilt high, down to home
        stream.append(cl(r))
    for _ in range(int(3.0 / TICK)):
        stream.append(cl(geo.home))
        if np.abs(stream[-1] - geo.home).max() < 1e-4:
            break
    stream = np.array(stream)
    h = np.array([cl._h(q) for q in stream[::2]])
    lowest = h.min(0)
    for q in stream[::5]:
        w = guard.why(np.degrees(q))
        if w:
            why = "keep-out guard: " + w
            break
    if not why and (lowest < cl.floor - 1e-4).any():
        why = "below the clamper's floor"
    if not why and np.abs(stream[:, 0] - geo.home[0]).max() > 1e-9:
        why = "the base moved"
    if not why and np.abs(stream[-1] - geo.home).max() > 1e-3:
        why = "did not get back home"
    bottom = stream[low_i]
    return {
        "stop": name, "shift_cm": (shift * 100).round(1).tolist(), "lean_deg": np.degrees(lean).round(1).tolist(),
        "ok": not why, "why": why, "ik_err_mm": round(ik_err * 1e3, 2),
        "bottom_deg": np.degrees(bottom).round(2).tolist(),
        "bottom_paddle_cm": round(float(cl._h(bottom)[pad].min()) * 100, 2),
        "bottom_face_centre_cm": round(float(geo.face_T(bottom)[2, 3]) * 100, 2),
        "lowest_cm": {n: round(float(x) * 100, 2) for n, x, f in zip(cl.names, lowest, cl.floor) if np.isfinite(f)},
        "base_range_deg": float(np.degrees(np.ptp(stream[:, 0]))),
        "clamp": dict(cl.n), "seconds": round(len(stream) * TICK, 1), "low_index": low_i,
        "stream_deg": np.degrees(stream).round(4).tolist(),
    }


def build():
    from fr3.bounce import sim as SIM
    from fr3.comms.guard import shared
    geo = SIM.geometry(HOME_DEG)
    geo.lock = 0
    guard = shared().fork()
    guard.begin(HOME_DEG)
    plan = []
    for name, shift, lean in stops():
        p = plan_stop(name, shift, lean, geo, guard)
        plan.append(p)
        print(f"{name:20s} {'ok ' if p['ok'] else 'DROPPED (' + p['why'] + ')'}  paddle bottom {p['bottom_paddle_cm']:5.1f} cm"
              f"  face centre {p['bottom_face_centre_cm']:5.1f} cm  base moved {p['base_range_deg']:.3f} deg  {p['seconds']:.0f} s",
              flush=True)
    return plan


def real_heights(q_deg_rows):
    from fr3.bounce.clamp import Clamp
    cl = Clamp(np.radians(HOME_DEG))
    pad = np.array([n.startswith("paddle") for n in cl.names])
    h = np.array([cl._h(np.radians(q)) for q in q_deg_rows])
    return h, pad, cl


def drive(plan, host, confirm, run):
    from fr3.balance.real import move_home
    from fr3.cams import calibrate as C
    home = np.array(HOME_DEG)
    move_home(host, confirm, np.radians(home))
    # the client's own limiter (vel = speed, acc = 2 x speed) must be looser than the clamper, or it reshapes the
    # path joint by joint and the arm cuts corners below the floor (fake controller, 2026-12-13: 3 mm under)
    rig = C.RealRig(host, "unused", "elp-a", 2 * SPEED)
    allq = np.concatenate([np.array(p["stream_deg"]) for p in plan if p["ok"]])
    lo, hi = allq.min(0) - 3, allq.max(0) + 3
    lo[0], hi[0] = home[0] - J1_BOX, home[0] + J1_BOX
    rig.start_keeper()
    rig.start_arm(lo, hi, confirm)
    log = []  # (t, stop index, sent deg, measured deg)
    try:
        for k, p in enumerate(plan):
            if not p["ok"]:
                continue
            print(f"[{k + 1}/{len(plan)}] {p['stop']}", flush=True)
            s = np.array(p["stream_deg"])
            with rig._mv:
                rig.moving = True
            t0 = time.monotonic()
            try:
                i = 0
                while i < len(s):
                    rig.c.set_target(s[i].tolist())
                    if rig.c.fault:
                        raise RuntimeError(rig.c.fault)
                    st = rig.c.state.latest[1]
                    log.append((time.monotonic(), k, s[i].tolist(), list(st["actual_joint_pos"])))
                    if i == p["low_index"]:
                        for lab in ("elp-a", "elp-b"):
                            if (LIVE / f"{lab}.jpg").exists():
                                shutil.copy(LIVE / f"{lab}.jpg", run / f"{k:02d}-{lab}.jpg")
                    i = int((time.monotonic() - t0) / TICK) + 1
                    time.sleep(max(0.0, t0 + i * TICK - time.monotonic()))
            finally:
                with rig._mv:
                    rig.hold, rig.moving = home.copy(), False
            time.sleep(0.8)
            p["driven"] = True
    finally:
        rig.close()
        np.save(run / "log_measured_deg.npy", np.array([r[3] for r in log]))
        (run / "log.json").write_text(json.dumps([{"t": r[0], "stop": r[1], "sent": r[2], "got": r[3]} for r in log]))
    return log


def summary_real(plan, log):
    got = np.array([r[3] for r in log])
    h, pad, cl = real_heights(got[::3])
    stops_ = np.array([r[1] for r in log])[::3]
    out = {"base_moved_deg": round(float(np.abs(got[:, 0] - HOME_DEG[0]).max()), 3),
           "paddle_lowest_cm": round(float(h[:, pad].min()) * 100, 2),
           "lowest_cm": {n: round(float(x) * 100, 2) for n, x, f in zip(cl.names, h.min(0), cl.floor) if np.isfinite(f)},
           "per_stop": {}}
    for k, p in enumerate(plan):
        m = stops_ == k
        if m.any():
            p["real_paddle_lowest_cm"] = round(float(h[m][:, pad].min()) * 100, 2)
            out["per_stop"][p["stop"]] = p["real_paddle_lowest_cm"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true", help="plan and check in sim; the arm does not move")
    g.add_argument("--go", action="store_true", help="drive the real arm through the checked stops")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--only", help="comma-separated stop numbers (1-based) to drive")
    a = ap.parse_args(argv)
    run = OUT / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    plan = build()
    if a.only:
        keep = {int(x) - 1 for x in a.only.split(",")}
        for k, p in enumerate(plan):
            if k not in keep:
                p["ok"], p["why"] = False, p["why"] or "not chosen (--only)"
    ok = [p for p in plan if p["ok"]]
    res = {"home_deg": HOME_DEG, "speed_deg_s": SPEED, "acc_deg_s2": ACC, "table": "flat plane at the base's mounting face",
           "floors_cm": None, "sim": {"stops": len(plan), "ok": len(ok),
                                       "paddle_lowest_cm": min(p["lowest_cm"]["paddle"] for p in ok) if ok else None,
                                       "base_moved_deg": max(p["base_range_deg"] for p in plan),
                                       "minutes": round(sum(p["seconds"] + 0.8 for p in ok) / 60, 1)},
           "driven": False}
    from fr3.bounce.clamp import FLOORS
    res["floors_cm"] = {k: round(v * 100, 1) for k, v in FLOORS.items()}
    print(f"\nsim: {len(ok)}/{len(plan)} stops pass; lowest paddle point {res['sim']['paddle_lowest_cm']} cm "
          f"(floor {FLOORS['paddle'] * 100:.1f}); base moved {res['sim']['base_moved_deg']:.4f} deg; "
          f"real tour would take {res['sim']['minutes']} min", flush=True)

    def write():
        (run / "result.json").write_text(json.dumps({**res, "stops": [{k: v for k, v in p.items() if k != "stream_deg"} for p in plan]}, indent=1))
    if a.sim:
        write()
        print("wrote", run.relative_to(paths.ROOT))
        return 0
    log = []
    try:
        log = drive(plan, a.host, a.confirm, run)
        res["driven"] = True
    finally:
        if log:
            res["real"] = summary_real(plan, log)
            print(f"\nreal: lowest paddle point {res['real']['paddle_lowest_cm']} cm (from measured joints); "
                  f"base moved at most {res['real']['base_moved_deg']} deg", flush=True)
        write()
        print("wrote", run.relative_to(paths.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
