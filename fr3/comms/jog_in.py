"""Bring ONE joint that sits past its soft limit back inside, slowly. Nothing else moves.

    python -m fr3.comms.jog_in --joint 3 --to -148                       # checks only, sends nothing
    python -m fr3.comms.jog_in --joint 3 --to -148 --go --confirm "at the e-stop"

Why its own script: `Client.start()` refuses to start with a joint outside its limits, and
its limiter would clamp that joint to the limit in one 8 ms step. Here the limits are set
to a narrow box around where the arm really is: the chosen joint may travel only between
where it is and the goal, every other joint only +-0.5 deg. Speed 5 deg/s, accel 20 deg/s^2.

Order: read state -> refuse unless only this joint is out, by under 10 deg, nothing moving,
no e-stop or collision -> clear the soft-limit fault ONCE -> automatic mode -> stream the
current pose for 0.5 s (nothing should move) -> stream the goal -> brake, ServoMoveEnd.
Ctrl-C sends StopMotion. This is software on a laptop; the e-stop is the safety.
"""
from __future__ import annotations

import argparse
import json
import time

from fr3.comms.client import CONFIRM, SOFT_HI, SOFT_LO, Client, CommsError, Config, Limits, StateStream, rpc_proxy

NAMES = ["actual_joint_pos", "actual_joint_vel", "robot_mode", "rbt_enable_state", "main_code",
         "sub_code", "emergency_stop", "collision_state"]
MAX_OUT = 10.0        # deg past the soft limit we are willing to start from
MAX_MOVE = 12.0       # deg of travel, at most


def read(host, ports):
    s = StateStream(host, ports["cnde"], NAMES, 8)
    try:
        end = time.monotonic() + 2
        while not s.latest:
            if time.monotonic() > end:
                raise CommsError("no state from the controller")
            time.sleep(0.01)
        time.sleep(0.05)
        return dict(s.latest[1])
    finally:
        s.close()


def plan(q, j, goal):
    """Checks that only joint j is out, and returns the per-joint box (lo, hi). j is 0-based."""
    out = [k for k in range(6) if not SOFT_LO[k] <= q[k] <= SOFT_HI[k]]
    if out != [j]:
        raise CommsError(f"joints outside their soft limits: {[k + 1 for k in out]}; this script handles only joint {j + 1} alone")
    past = max(SOFT_LO[j] - q[j], q[j] - SOFT_HI[j])
    if past > MAX_OUT:
        raise CommsError(f"joint {j + 1} is {past:.1f} deg past its limit; more than {MAX_OUT}: do it by hand")
    if not SOFT_LO[j] + 1 <= goal <= SOFT_HI[j] - 1:
        raise CommsError(f"goal {goal} is not at least 1 deg inside joint {j + 1}'s limits {SOFT_LO[j]}..{SOFT_HI[j]}")
    inward = (goal > q[j]) if q[j] < SOFT_LO[j] else (goal < q[j])
    if not inward:
        raise CommsError("the goal is not on the inward side")
    if abs(goal - q[j]) > MAX_MOVE:
        raise CommsError(f"move of {abs(goal - q[j]):.1f} deg is over {MAX_MOVE}")
    lo = [v - 0.5 for v in q]
    hi = [v + 0.5 for v in q]
    lo[j], hi[j] = min(q[j], goal) - 0.5, max(q[j], goal) + 0.5
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--joint", type=int, required=True, help="1-6")
    ap.add_argument("--to", type=float, required=True, help="goal in degrees")
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--transport", default="xmlrpc", choices=("xmlrpc", "udp"))
    ap.add_argument("--go", action="store_true", help="actually move; without it only checks")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--out")
    ap.add_argument("--ports", help=argparse.SUPPRESS)          # JSON, for the mock
    a = ap.parse_args(argv)
    j = a.joint - 1
    if not 0 <= j < 6 or not 0 < a.speed <= 5.0:
        raise SystemExit("joint 1-6, speed up to 5 deg/s")
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080} | (json.loads(a.ports) if a.ports else {})
    rec = {"host": a.host, "joint": a.joint, "goal": a.to, "speed": a.speed, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}

    def note(msg):
        print(msg, flush=True)
        rec["steps"].append(msg)

    def save():
        if a.out:
            json.dump(rec, open(a.out, "w"), indent=1)

    s = read(a.host, ports)
    q = list(s["actual_joint_pos"])
    note(f"joints now {[round(v, 2) for v in q]}; fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}, enabled {s['rbt_enable_state']}")
    lo, hi = plan(q, j, a.to)
    if s["emergency_stop"] or s["collision_state"]:
        raise CommsError("e-stop or collision flag is set")
    if max(abs(v) for v in s["actual_joint_vel"]) > 0.5:
        raise CommsError("the arm is moving")
    if s["main_code"] not in (0, 3) or (s["main_code"] == 3 and s["sub_code"] != a.joint):
        raise CommsError(f"fault {s['main_code']}-{s['sub_code']} is not joint {a.joint}'s soft limit; not touching it")
    note(f"plan: joint {a.joint} {q[j]:.2f} -> {a.to:.2f} deg at {a.speed} deg/s; others held within 0.5 deg")
    if not a.go:
        note("checks passed. Nothing sent. Add --go --confirm 'at the e-stop' to move.")
        save()
        return 0
    if a.confirm != CONFIRM:
        raise SystemExit(f"refusing: pass --confirm {CONFIRM!r} when someone is at the e-stop")

    rpc = rpc_proxy(a.host, ports["xmlrpc"], 2)
    if s["main_code"]:
        note(f"ResetAllError -> {rpc.ResetAllError()}")          # once, never in a loop
    if s["robot_mode"] != 0:
        note(f"Mode(0) automatic -> {rpc.Mode(0)}")
    if not s["rbt_enable_state"]:
        note(f"RobotEnable(1) -> {rpc.RobotEnable(1)}")
    time.sleep(0.3)
    s = read(a.host, ports)
    note(f"after: fault {s['main_code']}-{s['sub_code']}, mode {s['robot_mode']}, enabled {s['rbt_enable_state']}")
    if s["main_code"]:
        note("the controller still holds a fault, so it will not take a stream; stopping. Jog this joint with the vendor tools.")
        save()
        return 2

    cfg = Config(transport=a.transport, legacy_start=True, track_deg=2.0,
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=a.speed, acc=4 * a.speed))
    c = Client(a.host, ports=ports, dry_run=False, confirm=a.confirm, cfg=cfg)
    trace = []
    try:
        c.connect().start()
        q0 = list(c.state.latest[1]["actual_joint_pos"])
        n0 = None

        def tick(target, secs, until=None):
            end = time.monotonic() + secs
            while time.monotonic() < end:
                c.set_target(target)
                st = c.state.latest[1]
                trace.append([round(time.monotonic(), 3), round(st["actual_joint_pos"][j], 3), round(c.lim.q[j], 3)])
                if until and until(st):
                    return True
                time.sleep(0.02)
            return False

        tick(q0, 0.5)                                            # hold: nothing should move
        st = c.state.latest[1]
        drift = max(abs(x - y) for x, y in zip(st["actual_joint_pos"], q0))
        note(f"hold 0.5 s: servoJ_cmd_num {st['servoJ_cmd_num']}, sent {c.sent}, drift {drift:.3f} deg")
        if drift > 0.1:
            raise CommsError(f"joints drifted {drift:.3f} deg while holding")
        goal = list(q0)
        goal[j] = a.to
        t_max = abs(a.to - q0[j]) / a.speed + 5
        ok = tick(goal, t_max, until=lambda st: abs(st["actual_joint_pos"][j] - a.to) < 0.3 and abs(st["actual_joint_vel"][j]) < 0.5)
        note(f"{'reached' if ok else 'did NOT reach'} goal; joint {a.joint} at {c.state.latest[1]['actual_joint_pos'][j]:.2f}; client fault: {c.fault or 'none'}")
    except KeyboardInterrupt:
        c.halt()
        note("Ctrl-C: StopMotion sent")
    except Exception as e:
        note(f"stopped: {type(e).__name__}: {e}")
    finally:
        c.stop()
        rec["trace"] = trace
        rec["client"] = {"fault": c.fault, "sent": c.sent, "skipped": c.skipped, "overruns": c.overruns}
        try:
            s = read(a.host, ports)
            note(f"end: joints {[round(v, 2) for v in s['actual_joint_pos']]}; fault {s['main_code']}-{s['sub_code']}")
        except Exception as e:
            note(f"end state unreadable: {e}")
        save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
