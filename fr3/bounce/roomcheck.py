"""Walk a bounce policy's joint box on the real arm, without a ball: is every edge of home +- room_deg clear?

    .venv/bin/python -m fr3.bounce.roomcheck fr3-bounce5a --confirm "at the e-stop"            # moves the arm
    .venv/bin/python -m fr3.bounce.roomcheck fr3-bounce5a --sim                                 # the sim checks only

From the policy's home, one joint at a time to home + room, back, to home - room, back (straight joint paths, slow), then
a few corners that a rally's hardest moves combine (sideways with low, forwards with low). Each path is first checked in
the calibration sim (links and racket kept KEEP mm apart, the table there): a path that is not clear is skipped and
reported, never driven. The dashboard's live camera pictures are copied at every extreme into out/ (they show the room).

Writes out/fr3/bounce/roomcheck/<time>/result.json: per move, clear in sim or not, reached or not, the joints reached.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np

from fr3.dash import paths

OUT = paths.ROOT / "out" / "fr3" / "bounce" / "roomcheck"
LIVE = paths.ROOT / "out" / "fr3" / "cams" / "live"
SPEED = 25.0  # deg/s
KEEP = 0.010  # m: as fr3.balance.real.move_home (home itself has two wrist links 12 mm apart)
FRAC = 0.9  # drive to this fraction of the box (the box's very edge is only ever touched by a clamped target)


def moves(home, lo, hi):
    """Targets (deg) from home: each joint alone both ways, then a few combinations."""
    out = []
    room = np.minimum(lo, hi)
    for j in range(6):
        for s in (1, -1):
            q = np.array(home, float)
            q[j] += s * FRAC * (hi[j] if s > 0 else lo[j])
            out.append((f"j{j + 1} {'+' if s > 0 else '-'}{FRAC * (hi[j] if s > 0 else lo[j]):.0f}", q))
    # combinations a hard hit uses: base swung with shoulder/elbow folded (paddle low and sideways), and the reverse
    for s1 in (1, -1):
        for s2 in (1, -1):
            q = np.array(home, float)
            q[0] += s1 * 0.7 * room[0]
            q[1] += s2 * 0.7 * room[1]
            q[2] -= s2 * 0.5 * room[2]
            q[3] += s2 * 0.5 * room[3]
            out.append((f"combo j1{'+' if s1 > 0 else '-'} j2{'+' if s2 > 0 else '-'}", q))
    return out


def main(argv=None) -> int:
    from fr3.cams import calibrate as C
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--sim", action="store_true", help="the sim checks only; the arm does not move")
    a = ap.parse_args(argv)
    card = paths.read_json(paths.POLICIES / a.policy / "card.json")
    home = np.array(card["deploy"]["home_deg"], float)
    from .sim import room_box
    lo_d, hi_d = room_box(card["deploy"].get("room_deg") or (12.0, 25.0, 30.0, 30.0, 25.0, 25.0))
    C.KEEP_AWAY, C.J1_SPAN = KEEP, 999.0
    P = C.Planner(0)
    P.begin(np.radians(home))
    plan = []
    for name, q in moves(home, lo_d, hi_d):
        ok = bool(P.clear(np.radians(q)) and P.way_clear(np.radians(home), np.radians(q)))
        plan.append({"move": name, "target_deg": q.round(2).tolist(), "clear_in_sim": ok})
        print(f"{name:16s} {'clear' if ok else 'NOT CLEAR in sim'}  {q.round(1).tolist()}", flush=True)
    run = OUT / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    res = {"policy": a.policy, "home_deg": home.tolist(), "room_minus_deg": lo_d.tolist(), "room_plus_deg": hi_d.tolist(), "fraction": FRAC, "speed_deg_s": SPEED,
           "moves": plan, "driven": False}
    if a.sim:
        (run / "result.json").write_text(json.dumps(res, indent=1))
        return 0
    from fr3.balance.real import move_home
    move_home(a.host, a.confirm, np.radians(home))
    rig = C.RealRig(a.host, "unused", "elp-a", SPEED)
    lo, hi = home - lo_d - 2, home + hi_d + 2
    rig.start_keeper()
    rig.start_arm(lo, hi, a.confirm)
    try:
        for k, m in enumerate(plan):
            if not m["clear_in_sim"]:
                continue
            q = np.radians(m["target_deg"])
            rig.move([q])
            time.sleep(0.6)
            got = np.degrees(rig.joints())
            m["reached_deg"] = got.round(2).tolist()
            m["reached"] = bool(np.abs(got - np.array(m["target_deg"])).max() < 1.0)
            for lab in ("elp-a", "elp-b"):
                if (LIVE / f"{lab}.jpg").exists():
                    shutil.copy(LIVE / f"{lab}.jpg", run / f"{k:02d}-{lab}.jpg")
            rig.move([np.radians(home)])
            print(f"{m['move']:16s} reached {m['reached']}", flush=True)
        res["driven"] = True
    finally:
        rig.close()
        (run / "result.json").write_text(json.dumps(res, indent=1))
    print("wrote", run.relative_to(paths.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
