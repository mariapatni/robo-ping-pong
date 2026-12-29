"""The ball rolls off the paddle by itself: tilt slowly, record both cameras, compare the tracker with the rim.

    # 1. cameras (tmux, fr3.cams.stream stopped):
    .venv/bin/python -m fr3.cams.record_pair --name tiltroll --seconds 150
    # 2. the arm, in another tmux window, at once:
    .venv/bin/python -m fr3.bounce.tiltroll --confirm "at the e-stop"
    # 3. afterwards:
    .venv/bin/python -m fr3.cams.rolloff out/fr3/cams/record/<run>

Why: the first roll-off recording (2026-12-09 morning) had a hand on the ball nearly all the time, and the finder took
fingers for the ball. Here nobody touches it. The arm sits at the balance home with the paddle level; for each of four
directions it waits LEVEL_S (put the ball near the middle and let go: the arm counts down on the terminal), then tilts
the face at RATE deg/s about one axis up to MAX_DEG, holds, and levels again. The ball starts to roll at some tilt
(rolling resistance), speeds up (3/5 g sin tilt for a hollow ball), and drops when its centre passes the rim (78.5 mm).

Only joints 4 and 6 move (the balancer's tilt map), at most MAX_DEG, at RATE deg/s: no ball needed to test it.
Writes out/fr3/bounce/tiltroll/<time>.jsonl: Mac time, tilt asked, joints measured (the cameras' record has its own).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from fr3.dash import paths

HOME = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
RATE, MAX_DEG, LEVEL_S, HOLD_S = 0.5, 8.0, 8.0, 2.0
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # tilt (about the face's x, about its y) as the balancer names them
TICK = 0.01
OUT = paths.ROOT / "out" / "fr3" / "bounce" / "tiltroll"


def plan():
    """[(t_end, tilt2 function of t)] for the whole run, and its length."""
    segs, t = [], 0.0
    for d in DIRS:
        d = np.array(d, float)
        segs.append((t, t + LEVEL_S, lambda s, d=d: np.zeros(2), "level: put the ball on"))
        t += LEVEL_S
        up = MAX_DEG / RATE
        segs.append((t, t + up, lambda s, d=d, t0=t: d * RATE * (s - t0), f"tilt {d.tolist()}"))
        t += up
        segs.append((t, t + HOLD_S, lambda s, d=d: d * MAX_DEG, "hold"))
        t += HOLD_S
        segs.append((t, t + 3.0, lambda s, d=d, t0=t: d * MAX_DEG * (1 - (s - t0) / 3.0), "level again"))
        t += 3.0
    return segs, t


def joints_for(tilt_deg):
    """The balancer's map (fr3-balance3-50ms deploy.joints_for): j6 rolls, j4 nods."""
    q = np.array(HOME, float)
    q[5] += tilt_deg[0]
    q[3] -= tilt_deg[1]
    return q


def main(argv=None) -> int:
    from fr3.bounce.real import ACC, PORTS
    from fr3.comms.client import CONFIRM, STATE_NAMES, Client, Config, Limits, StateStream, rpc_proxy
    from fr3.balance.real import move_home
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", default="")
    ap.add_argument("--host", default="192.168.57.2")
    a = ap.parse_args(argv)
    if a.confirm != CONFIRM:
        raise SystemExit(f"moving the arm: pass --confirm {CONFIRM!r}")
    home = np.array(HOME)
    move_home(a.host, a.confirm, np.radians(home))
    st = StateStream(a.host, PORTS["cnde"], STATE_NAMES, 8)
    while not st.latest:
        time.sleep(0.01)
    mode0 = st.latest[1]["robot_mode"]
    st.close()
    rpc = rpc_proxy(a.host, PORTS["xmlrpc"], 2)
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    room = np.array([0.5, 0.5, 0.5, MAX_DEG + 1, 0.5, MAX_DEG + 1])
    cfg = Config(transport="udp", legacy_start=True, track_deg=8.0, stale_state=0.25,
                 limits=Limits(lo=tuple(home - room), hi=tuple(home + room), vel=10.0, acc=100.0))
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / (time.strftime("%Y%m%d-%H%M%S") + ".jsonl"), "w")
    c = Client(a.host, ports=PORTS, dry_run=False, confirm=a.confirm, cfg=cfg)
    c.connect()
    c.start()
    segs, T = plan()
    said = None
    try:
        t0 = time.monotonic()
        while (t := time.monotonic() - t0) < T and not c.fault:
            seg = next(s for s in segs if s[0] <= t < s[1])
            if seg[3] != said:
                said = seg[3]
                print(f"{t:6.1f} s  {said}", flush=True)
            if seg[3].startswith("level: put") and seg[1] - t < 3.0:
                print(f"   tilting in {seg[1] - t:.0f} s: hands off", end="\r", flush=True)
            tilt = seg[2](t)
            q = joints_for(tilt)
            c.set_target(q.tolist())
            s = c.state.latest[1]
            log.write(json.dumps({"t": time.monotonic(), "tilt_deg": np.round(tilt, 3).tolist(),
                                  "q_deg": s["actual_joint_pos"]}) + "\n")
            time.sleep(max(0.0, t0 + (int(t / TICK) + 1) * TICK - time.monotonic()))
        for _ in range(50):
            c.set_target(home.tolist())
            time.sleep(TICK)
    finally:
        print("\nended:", c.fault or "done", flush=True)
        try:
            c.stop()
        except Exception as e:  # noqa: BLE001
            print("could not stop servo cleanly:", e)
        log.close()
        if mode0 != 0:
            try:
                rpc.Mode(mode0)
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
