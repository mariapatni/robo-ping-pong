"""Joint 3 jog taps toward -148, max 4 deg each, 4 % speed. Stops at once on anything odd."""
import json, sys, time
from fr3.comms.client import rpc_proxy
from fr3.comms.guard import shared as guard  # StartJOG bypasses the client: each tap is checked here instead
H = "192.168.57.2"; J = 2; GOAL = -148.0; V = 4.0
r = rpc_proxy(H, 20003, 2); fast = rpc_proxy(H, 20003, 0.5)
def joints():
    x = r.GetActualJointPosDegree(0)
    if x[0] != 0: raise RuntimeError(f"joint read rc {x[0]}")
    return list(x[1:])
log = []
q0 = joints(); print("start", [round(v,2) for v in q0], "err", r.GetRobotErrorCode(), flush=True)
for tap in range(3):
    q = joints()
    if q[J] >= GOAL - 0.3: break
    g = guard(); g.begin(q)
    reach = list(q); reach[J] += 4.0 + 1.0  # a tap moves at most 4 deg; check a degree past it
    why = g.segment_why(q, reach)
    if why: print(f"guard refuses the tap: {why}", flush=True); break
    rc = r.StartJOG(0, J + 1, 1, V, V, V)
    print(f"tap {tap+1}: StartJOG -> {rc}", flush=True)
    if rc != 0:
        fast.ImmStopJOG(); break
    t0 = time.monotonic(); why = "timeout"
    while time.monotonic() - t0 < 3.0:
        p = joints(); log.append([round(time.monotonic()-t0,3)] + [round(v,3) for v in p])
        if p[J] < q[J] - 0.3: why = "WRONG DIRECTION"; break
        if max(abs(p[k]-q[k]) for k in range(6) if k != J) > 0.3: why = "other joint moved"; break
        if p[J] >= GOAL: why = "at goal"; break
        time.sleep(0.02)
    print(f"  ImmStopJOG -> {fast.ImmStopJOG()} ({why})", flush=True)
    time.sleep(0.5)
    p = joints(); print(f"  joint 3 {q[J]:.2f} -> {p[J]:.2f}; err {r.GetRobotErrorCode()}", flush=True)
    if why in ("WRONG DIRECTION", "other joint moved") or abs(p[J]-q[J]) < 0.05: break
q1 = joints(); print("end", [round(v,2) for v in q1], "err", r.GetRobotErrorCode())
json.dump({"q0": q0, "q1": q1, "trace": log}, open(sys.argv[1], "w"))
