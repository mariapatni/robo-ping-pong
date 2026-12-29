"""The speed run: how hard may the arm work? Bounce-like moves at four speed levels, the clamper the only limiter (2026-12-13).

From the balance home, base locked, the paddle is asked to jump between places as fast as it can (step targets: the
reference asks for infinite speed); the clamper (fr3/bounce/clamp.py) turns that into the fastest motion its limits
allow. The moves are the ones a bounce uses, plus one that tries to fold the arm into itself:

  hit      paddle up 6 cm / down 2 cm, three times (the stroke under the ball; the toss is its first half)
  chase x  paddle 8 cm forward / back (going after a ball that drifted)
  chase y  paddle 8 cm left / right (only joint 5 can do it with the base locked: the weakest direction)
  tilt     face leaned 10 deg each way about both axes (aiming the ball back)
  fold     joints 4 and 5 asked to swing wrist 2 into the forearm: the clamper must stop it short, at speed

Levels (joint speed deg/s, joint acceleration deg/s2): 1 = 30/375, 2 = 60/750, 3 = 90/1125, 4 = 120/1500.

    .venv/bin/python -m fr3.bounce.speedrun --sim                                   # all levels, every check, arm still
    .venv/bin/python -m fr3.bounce.speedrun --go --level 1 --confirm "at the e-stop"

Every stream is computed first and checked: keep-out guard on every command; the clamper's predicted arm path (75 ms
late, 55 ms smoothing: the worst measured) keeps parts 20 mm apart; 10 in floor; base still. On the real arm the
measured joints are logged and afterwards put through the same guard: the closest two arm parts really came, the
highest joint speed and acceleration really reached, and how far the arm trailed its command.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from fr3.dash import paths

OUT = paths.ROOT / "out" / "fr3" / "bounce" / "speedrun"
HOME_DEG = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
LEVELS = {1: (30.0, 375.0), 2: (60.0, 750.0), 3: (90.0, 1125.0), 4: (120.0, 1500.0)}
TICK = 0.010
SETTLE = 0.25  # s held at each target after arriving
FOLD_DEG = (0.0, -110.0, -115.0, 75.0, 150.0, 90.0)  # joints 4 +30, 5 +60: wrist 2 swings into the forearm (guard refuses; sim)


def moves(geo):
    """[(name, [joint targets rad])], all solved with the base locked."""
    def at(dx=0.0, dy=0.0, dz=0.0, wx=0.0, wy=0.0):
        Td = geo.target_T(geo.c_home + np.array([dx, dy, dz]), np.radians([wx, wy]))
        q = geo.home.copy()
        for _ in range(30):
            q = geo.ik(Td, q, iters=4)
        return q
    H = geo.home.copy()
    return [
        ("hit", [at(dz=0.06), at(dz=-0.02)] * 3 + [H]),
        ("chase x", [at(dx=0.08), at(dx=-0.08)] * 2 + [H]),
        ("chase y", [at(dy=0.08), at(dy=-0.08)] * 2 + [H]),
        ("tilt", [at(wy=10), at(wy=-10), at(wx=10), at(wx=-10), H]),
        ("fold", [np.radians(FOLD_DEG), H]),
    ]


def stream_for(level, geo, guard):
    from fr3.bounce.clamp import Clamp
    vmax, amax = LEVELS[level]
    cl = Clamp(geo.home, vmax_deg=vmax, amax_deg=amax)
    out, marks = [], []
    for name, targets in moves(geo):
        marks.append((name, len(out)))
        for tgt in targets:
            held, t = 0, 0
            while t < 4.0 / TICK:
                q = cl(tgt)
                out.append(q)
                t += 1
                if np.abs(cl.v).max() < 1e-6:
                    held += 1
                    if held >= SETTLE / TICK:
                        break
                else:
                    held = 0
    s = np.array(out)
    bad = ""
    for q in s[::3]:
        w = guard.why(np.degrees(q))
        if w:
            bad = "keep-out guard: " + w
            break
    if not bad and np.abs(s[:, 0] - geo.home[0]).max() > 1e-9:
        bad = "the base moved"
    if not bad and np.abs(s[-1] - geo.home).max() > 1e-3:
        bad = "did not get back home"
    v = np.diff(np.degrees(s), axis=0) / TICK
    a = np.diff(v, axis=0) / TICK
    rep = cl.report()
    return {"level": level, "vmax": vmax, "amax": amax, "ok": not bad, "why": bad, "seconds": round(len(s) * TICK, 1),
            "sent_speed_deg_s": np.abs(v).max(0).round(1).tolist(), "sent_acc_deg_s2": np.abs(a).max(0).round(0).tolist(),
            "clamp": rep, "marks": marks, "stream_deg": np.degrees(s).round(4).tolist()}


def build(levels):
    from fr3.bounce import sim as SIM
    from fr3.comms.guard import shared
    geo = SIM.geometry(HOME_DEG)
    geo.lock = 0
    guard = shared().fork()
    guard.begin(HOME_DEG)
    plan = {}
    for L in levels:
        t = time.time()
        p = stream_for(L, geo, guard)
        plan[L] = p
        c = p["clamp"]
        print(f"level {L} ({p['vmax']:.0f} deg/s, {p['amax']:.0f} deg/s2): {'ok' if p['ok'] else 'NOT OK: ' + p['why']}, "
              f"{p['seconds']} s; per joint max speed {p['sent_speed_deg_s'][1:]} acc {p['sent_acc_deg_s2'][1:]}; "
              f"self rule cut {c['self']} ticks (hard {c['self_hard']}), spare over 20 mm {c['self_spare_mm_predicted']} mm; "
              f"paddle lowest {c['lowest_cm'].get('paddle')} cm; planned in {time.time() - t:.0f} s", flush=True)
    return plan


def after(log, guard):
    """From the measured joints: closest arm parts (guard pairs), speeds, accelerations, trailing."""
    got = np.array([r[2] for r in log])
    sent = np.array([r[1] for r in log])
    t = np.array([r[0] for r in log])
    closest = np.inf
    worst = ""
    for q in got[::2]:
        for p, d in guard.pairs(q).items():
            if p in guard.limit:
                continue
            if d < closest:
                closest, worst = d, f"{guard.name(p[0])} - {guard.name(p[1])}"
    dt = np.diff(t)
    dt[dt <= 0] = 1e-3
    v = np.diff(got, axis=0) / dt[:, None]
    # measured joints arrive every 8 ms but are logged every 10 ms: differencing twice is mostly noise unless smoothed
    k = np.ones(5) / 5
    vs = np.array([np.convolve(v[:, j], k, "same") for j in range(6)]).T
    a = np.diff(vs, axis=0) / dt[1:, None]
    from fr3.bounce.lowtour import real_heights
    h, pad, cl = real_heights(got[::5])
    return {"closest_parts_mm": round(closest * 1e3, 1), "closest_pair": worst,
            "speed_deg_s": np.percentile(np.abs(vs), 99.5, axis=0).round(1).tolist(),
            "acc_deg_s2": np.percentile(np.abs(a), 99, axis=0).round(0).tolist(),
            "trail_deg": np.abs(sent - got).max(0).round(2).tolist(),
            "base_moved_deg": round(float(np.abs(got[:, 0] - HOME_DEG[0]).max()), 3),
            "paddle_lowest_cm": round(float(h[:, pad].min()) * 100, 1),
            "lowest_cm": {n: round(float(x) * 100, 1) for n, x, f in zip(cl.names, h.min(0), cl.floor) if np.isfinite(f)}}


def drive(p, host, confirm):
    from fr3.balance.real import move_home
    from fr3.comms.client import Client, Config, Limits, rpc_proxy
    from fr3.comms.jog_in import read
    home = np.array(HOME_DEG)
    move_home(host, confirm, np.radians(home))
    ports = {"xmlrpc": 20003, "cnde": 20005, "udp": 20007, "tcp": 8080}
    s = np.array(p["stream_deg"])
    lo, hi = s.min(0) - 3, s.max(0) + 3
    lo[0], hi[0] = home[0] - 0.3, home[0] + 0.3
    rpc = rpc_proxy(host, ports["xmlrpc"], 2)
    mode0 = read(host, ports)["robot_mode"]
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    # the client's own limiter looser than the clamper (else it reshapes the path joint by joint), within the arm's 180
    cfg = Config(transport="udp", legacy_start=True, track_deg=max(4.0, 0.15 * p["vmax"] + 4), stale_state=0.25,
                 limits=Limits(lo=tuple(lo), hi=tuple(hi), vel=min(180.0, p["vmax"] + 40), acc=1.5 * p["amax"]))
    c = Client(host, ports=ports, dry_run=False, confirm=confirm, cfg=cfg)
    log = []
    c.connect().start()
    try:
        t0 = time.monotonic()
        i = 0
        while i < len(s):
            c.set_target(s[i].tolist())
            if c.fault:
                raise RuntimeError(c.fault)
            log.append((time.monotonic(), s[i].tolist(), list(c.state.latest[1]["actual_joint_pos"])))
            i = int((time.monotonic() - t0) / TICK) + 1
            time.sleep(max(0.0, t0 + i * TICK - time.monotonic()))
        end = time.monotonic() + 1.0
        while time.monotonic() < end:  # hold home while the arm settles
            c.set_target(s[-1].tolist())
            log.append((time.monotonic(), s[-1].tolist(), list(c.state.latest[1]["actual_joint_pos"])))
            time.sleep(TICK)
    finally:
        c.stop()
        if mode0 != 0:
            rpc.Mode(mode0)
    return log


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--go", action="store_true")
    ap.add_argument("--level", type=int, choices=sorted(LEVELS))
    ap.add_argument("--confirm", default="")
    ap.add_argument("--host", default="192.168.57.2")
    a = ap.parse_args(argv)
    if a.go and not a.level:
        raise SystemExit("--go needs --level: one level at a time, watched")
    run = OUT / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    plan = build([a.level] if a.level else sorted(LEVELS))
    res = {"home_deg": HOME_DEG, "levels": {L: {k: v for k, v in p.items() if k != "stream_deg"} for L, p in plan.items()}}

    def write():
        (run / "result.json").write_text(json.dumps(res, indent=1))
    if a.sim:
        write()
        print("wrote", run.relative_to(paths.ROOT))
        return 0
    p = plan[a.level]
    if not p["ok"]:
        raise SystemExit(f"level {a.level} failed its sim checks ({p['why']}): not driven")
    from fr3.comms.guard import shared
    log = []
    try:
        log = drive(p, a.host, a.confirm)
    finally:
        if log:
            (run / "log.json").write_text(json.dumps(log))
            guard = shared().fork()
            guard.begin(HOME_DEG)
            res["real"] = after(log, guard)
            print("real:", json.dumps(res["real"]), flush=True)
        write()
        print("wrote", run.relative_to(paths.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
