"""Tip test: unfold the arm to its longest level reach and hold it, in stages.

    python -m fr3.comms.extend --to 0.5                                     # checks only
    python -m fr3.comms.extend --to 0.5 --go --confirm "at the e-stop"      # halfway, hold, stay
    python -m fr3.comms.extend --to 1 --go --confirm "at the e-stop"        # full reach, hold, stay
    python -m fr3.comms.extend --to 0 --go --confirm "at the e-stop"        # fold back

The path is the straight line in joint space between FOLDED (as shipped, wrist at -25) and
EXTENDED: only joint 3 (elbow, -148 -> -10) and joint 4 (wrist level, -122 -> -90) move.
Targets are fed along that line so joint 3 never beats `--speed`; the limiter only smooths.
The elbow stops 10 deg short of straight: straight is a singular pose (fault 10).
Sim, 2026-12-03: whole line clear of the arm and table, lowest link 140 mm above the top,
highest 484 mm, hand 653 mm out from the base axis at the end, along the upper arm's
direction (base angle 45 deg, so the reach points to about 242 deg in the base frame).

THE E-STOP FREEZES THE ARM WHERE IT IS; it does not fold it back. If a leg lifts, hold the
table down first, then fold back with --to 0.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from fr3.comms.client import CONFIRM, Client, CommsError, Config, Limits, rpc_proxy
from fr3.comms.jog_in import read

FOLDED = np.array([45.01, -1.07, -147.96, -122.22, -25.0, 0.0])
EXTENDED = np.array([45.01, -1.07, -10.0, -90.0, -25.0, 0.0])
MOVING = (2, 3)


def where(q):
    """Fraction along FOLDED -> EXTENDED, and the worst distance off that line (deg)."""
    s = float(np.clip((q[2] - FOLDED[2]) / (EXTENDED[2] - FOLDED[2]), 0, 1))
    return s, float(np.max(np.abs(q - (FOLDED + (EXTENDED - FOLDED) * s))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--to", type=float, required=True, help="0 = folded, 1 = full reach")
    ap.add_argument("--speed", type=float, default=10.0, help="elbow deg/s, at most 10")
    ap.add_argument("--hold", type=float, default=10.0, help="seconds to hold at the end")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not 0 <= a.to <= 1 or not 0 < a.speed <= 10 or not 0 <= a.hold <= 60:
        raise SystemExit("--to 0..1, --speed up to 10, --hold up to 60")
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    s = read(a.host, ports)
    q = np.array(s["actual_joint_pos"])
    s0, off = where(q)
    print(f"joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}; at {s0:.2f} of the way, {off:.2f} deg off the path", flush=True)
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise CommsError("not ready: fault, e-stop, collision or not enabled")
    if off > 1.0:
        raise CommsError("the arm is not on the checked path (more than 1 deg off); not moving")
    if max(abs(v) for v in s["actual_joint_vel"]) > 0.5:
        raise CommsError("the arm is moving")
    goal = FOLDED + (EXTENDED - FOLDED) * a.to
    lo = np.minimum(FOLDED, EXTENDED) - 0.5
    hi = np.maximum(FOLDED, EXTENDED) + 0.5
    print(f"plan: {s0:.2f} -> {a.to:.2f}: elbow {q[2]:.1f} -> {goal[2]:.1f}, wrist {q[3]:.1f} -> {goal[3]:.1f}, "
          f"elbow at {a.speed} deg/s, then hold {a.hold} s and stay", flush=True)
    if not a.go:
        print("checks passed. Nothing sent.")
        return 0
    if a.confirm != CONFIRM:
        raise SystemExit(f"refusing: pass --confirm {CONFIRM!r}")

    rpc = rpc_proxy(a.host, ports["xmlrpc"], 2)
    mode0 = s["robot_mode"]
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    cfg = Config(transport="udp", legacy_start=True, track_deg=4.0,
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=a.speed, acc=2 * a.speed))
    c = Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    trace, t0, err = [], time.monotonic(), None
    try:
        c.connect().start()
        q0 = np.array(c.state.latest[1]["actual_joint_pos"])
        start = where(q0)[0]
        span = abs(a.to - start) * abs(EXTENDED[2] - FOLDED[2])     # elbow degrees to travel
        dur = span / a.speed
        t_start = time.monotonic()
        while True:
            f = min(1.0, (time.monotonic() - t_start) / dur) if dur > 0 else 1.0
            sf = start + (a.to - start) * f
            tgt = FOLDED + (EXTENDED - FOLDED) * sf
            tgt[[0, 1, 4, 5]] = q0[[0, 1, 4, 5]]
            c.set_target(tgt.tolist())
            st = c.state.latest[1]
            trace.append([round(time.monotonic() - t0, 3), round(sf, 4)] + [round(st["actual_joint_pos"][k], 3) for k in MOVING])
            if c.fault:
                raise CommsError(c.fault)
            if f >= 1.0 and abs(st["actual_joint_pos"][2] - goal[2]) < 0.2 and abs(st["actual_joint_vel"][2]) < 0.2:
                break
            if time.monotonic() - t_start > dur + 10:
                raise CommsError("did not arrive in time")
            time.sleep(0.01)
        print(f"arrived at {a.to:.2f}; holding {a.hold} s", flush=True)
        t_h = time.monotonic()
        while time.monotonic() - t_h < a.hold:
            c.set_target(tgt.tolist())
            if c.fault:
                raise CommsError(c.fault)
            time.sleep(0.02)
    except KeyboardInterrupt:
        c.halt()
        err = "Ctrl-C: StopMotion sent"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    finally:
        c.stop()
        if mode0 != 0:
            rpc.Mode(mode0)
        s = read(a.host, ports)
        qe = np.array(s["actual_joint_pos"])
        msg = (f"{'stopped: ' + err if err else 'done'}; now at {where(qe)[0]:.2f} of the way; joints {np.round(qe, 2).tolist()}; "
               f"fault {s['main_code']}-{s['sub_code']}; overruns {c.overruns}")
        print(msg)
        if a.out:
            json.dump({"result": msg, "to": a.to, "speed": a.speed, "hold": a.hold, "trace": trace}, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
