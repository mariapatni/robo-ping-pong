"""Say hi through the Mac's speaker and wave the wrist (joint 5). For fun, under the same guards.

    python -m fr3.comms.wave                                   # checks only
    python -m fr3.comms.wave --go --confirm "at the e-stop"

Joint 5 first goes to `--center` (default -25), swings +-amp (at most 15 deg) `--waves`
times at up to 15 deg/s, and stays at the center. Every other joint is boxed to +-0.5 deg.

Joint 5 = 0 is the wrist singularity: the first version waved through 0 and the box raised
fault 10 (singular pose). So the wave must stay 10 deg or more below 0. Sim, from the
shipped-folded pose (joint 3 -148): joint 5 from -60 to +20 keeps the 12 mm gap already
there; at +30 the hand hits the upper arm. Negative joint 5 raises the hand.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

from fr3.comms.client import CONFIRM, Client, CommsError, Config, Limits, rpc_proxy
from fr3.comms.jog_in import read

J = 4  # joint 5
HOME_J3 = -147.96   # the pose the sim check was done from


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--amp", type=float, default=15.0)
    ap.add_argument("--center", type=float, default=-25.0)
    ap.add_argument("--waves", type=int, default=3)
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--quiet", action="store_true", help="do not speak")
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not 0 < a.amp <= 15 or not 0 < a.speed <= 15 or not 1 <= a.waves <= 5:
        raise SystemExit("amp up to 15 deg, speed up to 15 deg/s, 1-5 waves")
    if a.center + a.amp > -10 or a.center - a.amp < -55:
        raise SystemExit("the wave must stay between -55 and -10 deg on joint 5 (singularity at 0, sim-checked range)")
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    s = read(a.host, ports)
    q = list(s["actual_joint_pos"])
    print(f"joints {[round(v, 2) for v in q]}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}", flush=True)
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise CommsError("not ready: fault, e-stop, collision or not enabled")
    if abs(q[2] - HOME_J3) > 2 or abs(q[3] + 122.22) > 2 or not -45 <= q[J] <= 2:
        raise CommsError("the arm is not in the pose the sim clearance check was done from; re-check first")
    lo = [v - 0.5 for v in q]
    hi = [v + 0.5 for v in q]
    lo[J], hi[J] = min(q[J], a.center - a.amp) - 0.5, max(q[J], a.center + a.amp) + 0.5
    print(f"plan: joint 5 {q[J]:.1f} -> {a.center} then +-{a.amp} deg, {a.waves} waves, {a.speed} deg/s, stays at {a.center}", flush=True)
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
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=a.speed, acc=4 * a.speed))
    c = Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    trace, t0, err = [], time.monotonic(), None
    try:
        c.connect().start()
        q0 = list(c.state.latest[1]["actual_joint_pos"])
        if not a.quiet:
            subprocess.Popen(["say", "Hi! I'm the robot. Hello!"])

        def go(v, extra=0.3):
            tgt = list(q0)
            tgt[J] = v
            end = time.monotonic() + abs(v - c.lim.q[J]) / a.speed + 1.0 + extra
            while time.monotonic() < end:
                c.set_target(tgt)
                st = c.state.latest[1]
                trace.append([round(time.monotonic() - t0, 3), round(c.lim.q[J], 3), round(st["actual_joint_pos"][J], 3)])
                if c.fault:
                    raise CommsError(c.fault)
                if abs(c.lim.q[J] - tgt[J]) < 0.05 and abs(st["actual_joint_pos"][J] - tgt[J]) < 1.0:
                    return
                time.sleep(0.01)

        go(a.center)
        for _ in range(a.waves):
            go(a.center + a.amp, 0)
            go(a.center - a.amp, 0)
        go(a.center, 0.8)                                    # hold the target while it settles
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
        others = max(abs(s["actual_joint_pos"][k] - q[k]) for k in range(6) if k != J)
        msg = (f"{'stopped: ' + err if err else 'waved'}; joint 5 ends at {s['actual_joint_pos'][J]:.2f}; "
               f"others moved {others:.3f} deg; fault {s['main_code']}-{s['sub_code']}; client {c.fault}; overruns {c.overruns}")
        print(msg)
        if a.out:
            json.dump({"result": msg, "amp": a.amp, "speed": a.speed, "waves": a.waves, "trace": trace}, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
