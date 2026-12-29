"""Three short probes of what the box does, all on joint 6 (wrist roll) at the calibration pose.

    python -m fr3.comms.probe late   [--go --confirm "at the e-stop"]   # gaps in the stream
    python -m fr3.comms.probe speed  [--go --confirm "at the e-stop"]   # a brisk 4 deg step
    python -m fr3.comms.probe unplug [--go --confirm "at the e-stop"]   # someone pulls the cable

late:   joint 6 sweeps +-3 deg at 2 deg/s. Mid-sweep, the Mac's points are thrown away for 16,
        40, 100, 300 and 1000 ms, one gap per pass, as if the network lost them: the setpoint
        keeps moving, so the first point after a gap jumps (at most 2 deg). Answers
        fr3-late-points: does the arm hold, stutter or fault when points stop coming?
speed:  joint 6 steps 4 deg and back, three times, through the limiter at 90 deg/s and
        2000 deg/s^2: about 5x the acceleration of anything so far. Answers fr3-speed-settings:
        if the box's 360 deg/s^2 setting applies to streamed moves, the joint's acceleration
        is capped there; if not, it follows the measured delay + 47 ms lag (about 1900 deg/s^2).
unplug: joint 6 sweeps +-3 deg at 3 deg/s. The Mac says "pull the cable now". When the state
        stream goes silent it says "plug it back in", waits, then reads the box again. Answers
        fr3-cable-pulled: did it stop, how far did it go after the last frame we saw, did it fault?

Joint 6 turns only the bare flange, so none of this can move the table. Every other joint is
boxed to +-0.5 deg, the arm must be within 0.5 deg of the calibration pose, and any fault stops
the probe. Each writes out/fr3/comms/probe-<name>-<time>.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from fr3.comms import client as C
from fr3.comms.jog_in import read
from fr3.sysid.servo_test import POSE

ROOT = Path(__file__).resolve().parents[2]
J = 5                                     # joint 6
GAPS = (0.016, 0.040, 0.100, 0.300, 1.000)
EXTRA = ["timestamp_us", "actual_joint_torque"]


class GapClient(C.Client):
    """A client that can be told to send nothing for a while, as if every point were lost."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.quiet_until = 0.0
        self.dropped = 0

    def _send(self, q):
        if time.perf_counter() < self.quiet_until:
            self.dropped += 1
            return
        super()._send(q)


def say(text, quiet):
    print(f">>> {text}", flush=True)
    if not quiet:
        subprocess.Popen(["say", text])


def sweep(t, amp, speed):
    """Triangle wave on joint 6: 0 -> +amp -> -amp -> 0 ..., at constant speed."""
    period = 4 * amp / speed
    x = (t / period) % 1.0
    return amp * (4 * x if x < 0.25 else 2 - 4 * x if x < 0.75 else 4 * x - 4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", choices=["late", "speed", "unplug"])
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--wait", type=float, default=180.0, help="unplug: seconds to wait for the cable to come back")
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    s = read(a.host, ports)
    q = np.array(s["actual_joint_pos"])
    off = float(np.max(np.abs(q - POSE)))
    print(f"joints {np.round(q, 2).tolist()}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}; "
          f"{off:.2f} deg from the calibration pose", flush=True)
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise C.CommsError("not ready: fault, e-stop, collision or not enabled")
    if off > 0.5:
        raise C.CommsError("not at the calibration pose: python -m fr3.comms.extend --to 0.5 --go --confirm 'at the e-stop'")
    vel, acc, amp, sp = {"late": (10, 100, 3.0, 2.0), "speed": (90, 2000, 4.0, None), "unplug": (10, 100, 3.0, 3.0)}[a.probe]
    print(f"plan: {a.probe} on joint 6, at most {amp} deg, limiter {vel} deg/s, {acc} deg/s^2", flush=True)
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
    C.STATE_NAMES[:] = C.STATE_NAMES + [n for n in EXTRA if n not in C.STATE_NAMES]
    lo, hi = q - 0.5, q + 0.5
    lo[J], hi[J] = q[J] - amp - 0.5, q[J] + amp + 0.5
    cfg = C.Config(transport="udp", legacy_start=True, track_deg=4.0, state_ms=2,
                   end_after=1.5 if a.probe == "late" else 0.5,
                   limits=C.Limits(lo=tuple(lo), hi=tuple(hi), vel=float(vel), acc=float(acc)))
    c = GapClient(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    frames, fl, events = [], threading.Lock(), []

    def on(t, st):
        with fl:
            frames.append((t, st["timestamp_us"], st["actual_joint_pos"][J], st["actual_joint_vel"][J],
                           st["target_joint_pos"][J], st["actual_joint_torque"][J], st["main_code"], st["sub_code"],
                           st["motion_queue_len"], max(abs(st["actual_joint_pos"][k] - q[k]) for k in range(6) if k != J)))

    status, after = "done", None
    try:
        c.connect()
        c.state.on_frame = on
        c.start()
        t0 = time.perf_counter()

        def hold_target(off_deg):
            tgt = q.copy()
            tgt[J] += off_deg
            c.set_target(tgt.tolist())
            if c.fault:
                raise C.CommsError(c.fault)

        if a.probe == "late":
            period = 4 * amp / sp                                  # 2.4 s per pass
            gaps = list(GAPS)
            next_gap = t0 + 0.3 * period
            while True:
                t = time.perf_counter()
                if gaps and t >= next_gap:
                    g = gaps.pop(0)
                    c.quiet_until = t + g
                    events.append(("gap", t, g))
                    next_gap = t + g + period
                if not gaps and t > next_gap - 0.3 * period:
                    break
                hold_target(sweep(t - t0, amp, sp))
                time.sleep(0.002)
            end = time.perf_counter() + 1.5
            while time.perf_counter() < end:
                hold_target(0.0)
                time.sleep(0.002)
        elif a.probe == "speed":
            for _ in range(3):
                for o in (amp, 0.0):
                    events.append(("step", time.perf_counter(), o))
                    end = time.perf_counter() + 1.2
                    while time.perf_counter() < end:
                        hold_target(o)
                        time.sleep(0.002)
        else:
            said = False
            while True:
                t = time.perf_counter()
                if not said and t - t0 > 4.0:
                    say("Pull the network cable now.", a.quiet)
                    events.append(("ask_pull", t, 0))
                    said = True
                if t - t0 > 90:
                    raise C.CommsError("cable not pulled within 90 s")
                try:
                    hold_target(sweep(t - t0, amp, sp))
                except C.CommsError as e:
                    events.append(("lost", time.perf_counter(), 0))
                    status = f"link lost: {e}"
                    break
                time.sleep(0.002)
    except KeyboardInterrupt:
        status = "Ctrl-C"
        c.halt()
    except Exception as e:
        status = f"stopped: {type(e).__name__}: {e}"
    finally:
        c.stop()
        if a.probe == "unplug" and status.startswith("link lost"):
            say("Plug the network cable back in.", a.quiet)
            t_ask = time.perf_counter()
            while time.perf_counter() - t_ask < a.wait:
                try:
                    after = read(a.host, ports)
                    events.append(("back", time.perf_counter(), 0))
                    try:                                  # the box may still think we are streaming
                        events.append(("servo_end_rc", time.perf_counter(), C.rpc_proxy(a.host, ports["xmlrpc"], 2).ServoMoveEnd()))
                    except Exception as e:
                        status += f"; ServoMoveEnd after reconnect: {e}"
                    break
                except Exception:
                    time.sleep(1.0)
        try:
            if mode0 != 0:
                C.rpc_proxy(a.host, ports["xmlrpc"], 2).Mode(mode0)
            fin = read(a.host, ports)
        except Exception as e:
            fin = None
            status += f"; could not read the box afterwards: {e}"
        path = Path(a.out) if a.out else ROOT / "out/fr3/comms" / time.strftime(f"probe-{a.probe}-%Y%m%d-%H%M%S.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with fl:
            fr = np.array(frames, dtype=float)
        sent = np.array([(t, p[J]) for t, p in c.log]) if c.log else np.zeros((0, 2))
        np.savez_compressed(path, frames=fr, sent=sent, pose=q, status=status, dropped=c.dropped,
                            events=np.array([(n, t, v) for n, t, v in events], dtype=object),
                            frame_cols=np.array(["t_mac_ns", "t_robot_us", "q6", "v6", "target6", "load6",
                                                 "main_code", "sub_code", "queue", "others_off"]),
                            after=json.dumps({k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in (after or {}).items()}))
        print(f"{status}; client {c.fault}; points thrown away {c.dropped}; saved {path} ({len(fr)} frames)", flush=True)
        if after:
            print(f"after reconnect: joints {np.round(after['actual_joint_pos'], 3).tolist()}, "
                  f"fault {after['main_code']}-{after['sub_code']}, mode {after['robot_mode']}, enabled {after['rbt_enable_state']}")
        if fin:
            print(f"end: joints {np.round(fin['actual_joint_pos'], 3).tolist()}; fault {fin['main_code']}-{fin['sub_code']}, mode {fin['robot_mode']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
