"""Tests 1 and a first small step (fr3/docs/comms.md section 6), one joint only.

    python -m fr3.comms.small_move --joint 6 --deg 2                         # checks only
    python -m fr3.comms.small_move --joint 6 --deg 2 --go --confirm "at the e-stop"

1. stream the current pose for 2 s: servoJ_cmd_num must advance, joints drift < 0.05 deg
2. move the joint by --deg (at most 3) at 5 deg/s, hold 0.5 s, come back, hold 0.5 s
Limits are a box around where the arm is: the joint may travel 0.5 deg beyond the step,
every other joint 0.5 deg. Mode goes to automatic for the stream and back to manual after.
Delay is read where command and measurement each cross the halfway point of the step.
"""
from __future__ import annotations

import argparse
import json
import time

from fr3.comms.client import CONFIRM, Client, CommsError, Config, Limits, rpc_proxy
from fr3.comms.jog_in import read


def cross(trace, col, level, up, t_from):
    for row in trace:
        if row[0] >= t_from and ((row[col] >= level) if up else (row[col] <= level)):
            return row[0]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--joint", type=int, default=6)
    ap.add_argument("--deg", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--transport", default="xmlrpc", choices=("xmlrpc", "udp"))
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    j = a.joint - 1
    if not 0 <= j < 6 or not 0 < abs(a.deg) <= 3 or not 0 < a.speed <= 5:
        raise SystemExit("joint 1-6, |deg| up to 3, speed up to 5 deg/s")
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    rec = {"host": a.host, "joint": a.joint, "deg": a.deg, "speed": a.speed, "transport": a.transport,
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}

    def note(m):
        print(m, flush=True)
        rec["steps"].append(m)

    s = read(a.host, ports)
    q = list(s["actual_joint_pos"])
    note(f"joints {[round(v, 2) for v in q]}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}, enabled {s['rbt_enable_state']}")
    if s["main_code"] or s["emergency_stop"] or s["collision_state"] or not s["rbt_enable_state"]:
        raise CommsError("not ready: fault, e-stop, collision or not enabled")
    if max(abs(v) for v in s["actual_joint_vel"]) > 0.5:
        raise CommsError("the arm is moving")
    lo = [v - 0.5 for v in q]
    hi = [v + 0.5 for v in q]
    lo[j], hi[j] = min(q[j], q[j] + a.deg) - 0.5, max(q[j], q[j] + a.deg) + 0.5
    note(f"plan: hold 2 s, then joint {a.joint} {q[j]:.2f} -> {q[j] + a.deg:.2f} -> back, {a.speed} deg/s, {a.transport}")
    if not a.go:
        note("checks passed. Nothing sent.")
        return 0
    if a.confirm != CONFIRM:
        raise SystemExit(f"refusing: pass --confirm {CONFIRM!r}")

    rpc = rpc_proxy(a.host, ports["xmlrpc"], 2)
    mode0 = s["robot_mode"]
    if mode0 != 0:
        note(f"Mode(0) automatic -> {rpc.Mode(0)}")
        time.sleep(0.3)
    cfg = Config(transport=a.transport, legacy_start=True, track_deg=2.0,
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=a.speed, acc=4 * a.speed))
    c = Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    trace, t0 = [], time.monotonic()
    try:
        c.connect().start()
        q0 = list(c.state.latest[1]["actual_joint_pos"])

        def run(target, secs, until=None):
            end = time.monotonic() + secs
            while time.monotonic() < end:
                c.set_target(target)
                st = c.state.latest[1]
                trace.append([round(time.monotonic() - t0, 4), round(c.lim.q[j], 4), round(st["actual_joint_pos"][j], 4),
                              st["servoJ_cmd_num"], st["motion_queue_len"]])
                if c.fault:
                    raise CommsError(c.fault)
                if until and until(st):
                    return True
                time.sleep(0.01)
            return False

        n0 = c.state.latest[1]["servoJ_cmd_num"]
        run(q0, 2.0)
        st = c.state.latest[1]
        drift = max(abs(x - y) for x, y in zip(st["actual_joint_pos"], q0))
        note(f"test 1, hold 2 s: sent {c.sent}, servoJ_cmd_num {n0} -> {st['servoJ_cmd_num']}, queue {st['motion_queue_len']}, drift {drift:.4f} deg")
        if drift > 0.05:
            raise CommsError(f"drifted {drift:.4f} deg while holding")
        if st["servoJ_cmd_num"] == n0:
            raise CommsError("servoJ_cmd_num did not advance: points not accepted")
        out = list(q0)
        out[j] += a.deg
        near = lambda goal: (lambda st: abs(st["actual_joint_pos"][j] - goal) < 0.05 and abs(st["actual_joint_vel"][j]) < 0.2)
        t_out = time.monotonic() - t0
        ok1 = run(out, abs(a.deg) / a.speed + 4, near(out[j]))
        run(out, 0.5)
        t_back = time.monotonic() - t0
        ok2 = run(q0, abs(a.deg) / a.speed + 4, near(q0[j]))
        run(q0, 0.5)
        mid, up = q0[j] + a.deg / 2, a.deg > 0
        d = []
        for t_from, u in ((t_out, up), (t_back, not up)):
            tc, tm = cross(trace, 1, mid, u, t_from), cross(trace, 2, mid, u, t_from)
            d.append(round((tm - tc) * 1000, 1) if tc and tm else None)
        rec["delay_ms"] = d
        st = c.state.latest[1]
        others = max(abs(st["actual_joint_pos"][k] - q0[k]) for k in range(6) if k != j)
        note(f"step out {'reached' if ok1 else 'NOT reached'}, back {'reached' if ok2 else 'NOT reached'}; "
             f"delay command->arm at halfway {d} ms; other joints moved {others:.3f} deg; overruns {c.overruns}")
    except KeyboardInterrupt:
        c.halt()
        note("Ctrl-C: StopMotion sent")
    except Exception as e:
        note(f"stopped: {type(e).__name__}: {e}")
    finally:
        c.stop()
        rec["trace_cols"] = ["t_s", "commanded", "measured", "servoJ_cmd_num", "queue"]
        rec["trace"] = trace
        rec["client"] = {"fault": c.fault, "sent": c.sent, "skipped": c.skipped, "overruns": c.overruns}
        if mode0 != 0:
            note(f"Mode({mode0}) back -> {rpc.Mode(mode0)}")
        try:
            s = read(a.host, ports)
            note(f"end: joints {[round(v, 2) for v in s['actual_joint_pos']]}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}")
        except Exception as e:
            note(f"end state unreadable: {e}")
        if a.out:
            json.dump(rec, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
