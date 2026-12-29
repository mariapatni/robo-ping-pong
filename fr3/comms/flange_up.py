"""Turn the wrist so the flange faces the ceiling, for bolting the paddle on; and back.

    python -m fr3.comms.flange_up                                   # checks only
    python -m fr3.comms.flange_up --go --confirm "at the e-stop"    # folded -> flange up
    python -m fr3.comms.flange_up --back --go --confirm "at the e-stop"   # flange up -> folded

Only joint 5 (-25 -> -90) and joint 4 (-122.22 -> -120.97) move, in a straight line in joint
space, joint 5 at --speed deg/s. Sim, 2026-12-04: flange axis exactly vertical at the end
(tilt < 0.001 deg), no contact anywhere on the path, flange centre rises from 309 to 369 mm
above the base. Says "moving the wrist" out loud and waits 5 s before anything moves.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np

from fr3.comms.client import CONFIRM, Client, CommsError, Config, Limits, rpc_proxy
from fr3.comms.extend import FOLDED
from fr3.comms.jog_in import read

UP = np.array([45.01, -1.07, -147.96, -120.97, -90.0, 0.0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--back", action="store_true")
    ap.add_argument("--speed", type=float, default=5.0, help="joint 5 deg/s, at most 10")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not 0 < a.speed <= 10:
        raise SystemExit("--speed up to 10")
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    start, goal = (UP, FOLDED) if a.back else (FOLDED, UP)
    s = read(a.host, ports)
    q = np.array(s["actual_joint_pos"])
    off = float(np.max(np.abs(q - start)))
    print(f"joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}; "
          f"{off:.2f} deg from the start pose", flush=True)
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise CommsError("not ready: fault, e-stop, collision or not enabled")
    if off > 1.0:
        raise CommsError("not at the start pose (more than 1 deg off); not moving")
    if max(abs(v) for v in s["actual_joint_vel"]) > 0.5:
        raise CommsError("the arm is moving")
    dur = float(np.max(np.abs(goal - q))) / a.speed
    print(f"plan: joint 4 {q[3]:.2f} -> {goal[3]:.2f}, joint 5 {q[4]:.2f} -> {goal[4]:.2f}, {dur:.1f} s", flush=True)
    if not a.go:
        print("checks passed. Nothing sent.")
        return 0
    if a.confirm != CONFIRM:
        raise SystemExit(f"refusing: pass --confirm {CONFIRM!r}")

    print(">>> Moving the wrist in 5 seconds. Hands clear.", flush=True)
    if not a.quiet:
        subprocess.Popen(["say", "Moving the wrist in 5 seconds. Hands clear."])
    time.sleep(5.0)
    rpc = rpc_proxy(a.host, ports["xmlrpc"], 2)
    mode0 = s["robot_mode"]
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    lo = np.minimum(FOLDED, UP) - 0.5
    hi = np.maximum(FOLDED, UP) + 0.5
    cfg = Config(transport="udp", legacy_start=True, track_deg=4.0,
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=a.speed, acc=2 * a.speed))
    c = Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    err = None
    try:
        c.connect().start()
        q0 = np.array(c.state.latest[1]["actual_joint_pos"])
        t0 = time.monotonic()
        while True:
            f = min(1.0, (time.monotonic() - t0) / dur) if dur > 0 else 1.0
            tgt = q0 + (goal - q0) * f
            c.set_target(tgt.tolist())
            if c.fault:
                raise CommsError(c.fault)
            st = c.state.latest[1]
            qa = np.array(st["actual_joint_pos"])
            if f >= 1.0 and np.max(np.abs(qa - goal)) < 0.2 and max(abs(v) for v in st["actual_joint_vel"]) < 0.2:
                break
            if time.monotonic() - t0 > dur + 10:
                raise CommsError("did not arrive in time")
            time.sleep(0.01)
        t_h = time.monotonic()
        while time.monotonic() - t_h < 1.0:
            c.set_target(goal.tolist())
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
        print(f"{'stopped: ' + err if err else 'done'}; joints {np.round(s['actual_joint_pos'], 2).tolist()}; "
              f"fault {s['main_code']}-{s['sub_code']}; overruns {c.overruns}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
