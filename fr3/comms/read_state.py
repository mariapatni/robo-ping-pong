"""Test 0: connect and read only. Sends no motion command.

    python -m fr3.comms.read_state --host 192.168.57.2 --seconds 15
"""
import argparse
import json
import statistics
import time

from fr3.comms import wire
from fr3.comms.client import StateStream, rpc_proxy

READ_ONLY_RPC = ["GetSoftwareVersion", "GetFirmwareVersion", "GetHardwareVersion",
                 "GetControllerSoftwareVersion", "GetSDKVersion"]
NAMES = ["timestamp_us", "actual_joint_pos", "actual_joint_vel", "robot_mode", "robot_state",
         "rbt_enable_state", "main_code", "sub_code", "emergency_stop", "collision_state",
         "motion_queue_len", "servoJ_cmd_num"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.57.2")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--period-ms", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = {"host": a.host, "date": time.strftime("%Y-%m-%d %H:%M"), "rpc": {}}

    rpc = rpc_proxy(a.host, 20003, timeout=2)
    for name in READ_ONLY_RPC:
        try:
            out["rpc"][name] = getattr(rpc, name)()
        except Exception as e:
            out["rpc"][name] = f"error: {type(e).__name__}: {e}"

    gaps, frames, first, last = [], [], None, None
    try:
        ss = StateStream(a.host, 20005, NAMES, a.period_ms)
        prev = [None]

        def on(t, st):
            if prev[0] is not None:
                gaps.append((t - prev[0]) / 1e6)
            prev[0] = t
        ss.on_frame = on
        time.sleep(a.seconds)
        ss.close()
        first = ss.latest[1] if ss.latest else None
        out["cnde"] = {"period_ms": a.period_ms, "frames": ss.frames, "lost": ss.lost,
                       "gap_ms_p50": statistics.median(gaps) if gaps else None,
                       "gap_ms_p99": sorted(gaps)[int(0.99 * len(gaps))] if gaps else None,
                       "gap_ms_max": max(gaps) if gaps else None,
                       "last": first}
    except Exception as e:
        out["cnde"] = f"error: {type(e).__name__}: {e}"

    text = json.dumps(out, indent=1, default=str)
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
