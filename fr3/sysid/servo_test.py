"""Step C of the sim calibration: delay and servo response, one joint at a time.

    python -m fr3.sysid.servo_test                                   # checks only
    python -m fr3.sysid.servo_test --go --confirm "at the e-stop"    # all six joints, ~4 min
    python -m fr3.sysid.servo_test --joints 6 5 --go --confirm "at the e-stop"

Runs at the calibration pose: halfway along the checked unfold path (fr3.comms.extend, 0.5),
where no joint is near a limit or a singular point. Per joint, from that pose:
  1. steps: +2 deg, hold 1.5 s, back, hold 1.5 s, three times (limiter: 25 deg/s, 300 deg/s^2)
  2. a slow-to-fast wiggle, 0.2 -> 2 Hz in 20 s, sized so speed stays under 20 deg/s and
     acceleration under 250 deg/s^2 (at most 2 deg)
Every other joint is boxed to +-0.5 deg. Records every point sent (Mac clock) and every state
frame at 2 ms (Mac clock and robot clock): joint angles, speeds, the box's targets, the load
signal, servoj_time. Writes out/fr3/sysid/servo-<time>.npz. Bare flange: no tool mass.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from fr3.comms import client as C
from fr3.comms.extend import EXTENDED, FOLDED
from fr3.comms.jog_in import read

POSE = FOLDED + (EXTENDED - FOLDED) * 0.5
ROOT = Path(__file__).resolve().parents[2]
EXTRA = ["timestamp_us", "actual_joint_torque", "target_joint_vel", "servoj_time"]
STEP, HOLD, NSTEP = 2.0, 1.5, 3
F0, F1, TCHIRP, AMAX, VMAX, ACCMAX = 0.2, 2.0, 20.0, 2.0, 20.0, 250.0


def profile(t: float) -> float:
    """Offset in degrees at time t into one joint's test; None when the test is over."""
    t_steps = NSTEP * 2 * HOLD
    if t < t_steps:
        return STEP if (t // HOLD) % 2 == 0 else 0.0
    t -= t_steps + 1.0
    if t < 0:
        return 0.0
    if t > TCHIRP:
        return None if t > TCHIRP + 1.5 else 0.0
    k = math.log(F1 / F0) / TCHIRP                      # exponential sweep
    f = F0 * math.exp(k * t)
    amp = min(AMAX, VMAX / (2 * math.pi * f), ACCMAX / (2 * math.pi * f) ** 2)
    ramp = min(1.0, t / 1.0, (TCHIRP - t) / 1.0)        # fade in and out
    return amp * ramp * math.sin(2 * math.pi * F0 * (math.exp(k * t) - 1) / k)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--joints", type=int, nargs="+", default=[6, 5, 4, 3, 2, 1])
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--state-ms", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    s = read(a.host, ports)
    q = np.array(s["actual_joint_pos"])
    off = float(np.max(np.abs(q - POSE)))
    print(f"joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}; {off:.2f} deg from the calibration pose", flush=True)
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise C.CommsError("not ready: fault, e-stop, collision or not enabled")
    if off > 0.5:
        raise C.CommsError("not at the calibration pose: run  python -m fr3.comms.extend --to 0.5 --go --confirm 'at the e-stop'  first")
    per = NSTEP * 2 * HOLD + 1.0 + TCHIRP + 1.5
    print(f"plan: joints {a.joints}, {per:.0f} s each, {per * len(a.joints) / 60:.1f} min; steps {STEP} deg, wiggle {F0}-{F1} Hz", flush=True)
    if not a.go:
        print("checks passed. Nothing sent.")
        return 0
    if a.confirm != C.CONFIRM:
        raise SystemExit(f"refusing: pass --confirm {C.CONFIRM!r}")

    rpc = C.rpc_proxy(a.host, ports["xmlrpc"], 2)
    mode0 = s["robot_mode"]
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    names = C.STATE_NAMES + [n for n in EXTRA if n not in C.STATE_NAMES]
    C.STATE_NAMES[:] = names                                    # record the extra fields too
    out = {"joint": [], "t0": []}
    frames, fl = [], threading.Lock()
    status = "done"
    try:
        for jn in a.joints:
            j = jn - 1
            lo, hi = q - 0.5, q + 0.5
            lo[j], hi[j] = q[j] - AMAX - STEP - 0.5, q[j] + AMAX + STEP + 0.5
            cfg = C.Config(transport="udp", legacy_start=True, track_deg=4.0, state_ms=a.state_ms,
                           limits=C.Limits(lo=tuple(lo), hi=tuple(hi), vel=25.0, acc=300.0))
            c = C.Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
            c.connect()

            def on(t, st, j=j):
                with fl:
                    frames.append((jn, t, st["timestamp_us"], *st["actual_joint_pos"], *st["actual_joint_vel"],
                                   *st["target_joint_pos"], *st["actual_joint_torque"], st["servoJ_cmd_num"],
                                   st["motion_queue_len"], *st["servoj_time"]))
            c.state.on_frame = on
            c.start()
            t0 = time.perf_counter()
            out["joint"].append(jn)
            out["t0"].append(t0)
            print(f"joint {jn}: running", flush=True)
            try:
                while True:
                    o = profile(time.perf_counter() - t0)
                    if o is None:
                        break
                    tgt = q.copy()
                    tgt[j] += o
                    c.set_target(tgt.tolist())
                    if c.fault:
                        raise C.CommsError(c.fault)
                    time.sleep(0.002)
            finally:
                c.stop()
                sent = np.array([(jn, t, *p) for t, p in c.log])
                out.setdefault("sent", []).append(sent)
                print(f"joint {jn}: {len(sent)} points sent, client {c.fault}, overruns {c.overruns}", flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        status = "Ctrl-C"
        rpc.StopMotion()
    except Exception as e:
        status = f"stopped: {type(e).__name__}: {e}"
    finally:
        if mode0 != 0:
            rpc.Mode(mode0)
        path = Path(a.out) if a.out else ROOT / "out/fr3/sysid" / time.strftime("servo-%Y%m%d-%H%M%S.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with fl:
            fr = np.array(frames, dtype=float)
        np.savez_compressed(path, frames=fr, sent=np.concatenate(out.get("sent", [np.zeros((0, 8))])),
                            pose=q, joints=np.array(out["joint"]), t0=np.array(out["t0"]),
                            frame_cols=np.array(["joint", "t_mac_ns", "t_robot_us"] + [f"q{i}" for i in range(1, 7)]
                                                + [f"v{i}" for i in range(1, 7)] + [f"target{i}" for i in range(1, 7)]
                                                + [f"load{i}" for i in range(1, 7)] + ["servoj_num", "queue"]
                                                + [f"servoj_time{i}" for i in range(5)]),
                            sent_cols=np.array(["joint", "t_mac_s"] + [f"cmd{i}" for i in range(1, 7)]), status=status)
        s = read(a.host, ports)
        print(f"{status}; saved {path} ({len(fr)} frames); end joints {np.round(s['actual_joint_pos'], 2).tolist()}; "
              f"fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
