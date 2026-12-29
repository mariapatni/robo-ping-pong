"""Play a sim rally's joint targets on the real arm, without a ball, and see how the arm really follows them.

    .venv/bin/python -m fr3.bounce.replay fr3-bounce5a --sim                         # make the targets, fit nothing
    .venv/bin/python -m fr3.bounce.replay fr3-bounce5a --go --confirm "at the e-stop"   # the arm moves (no ball!)
    .venv/bin/python -m fr3.bounce.replay --fit out/fr3/bounce/replay/<run>           # fit again from a record

The targets: the policy's own controller in sim (world fr3.bounce.train.R5, its home and joint box), every 10 ms from
the toss on, for --seconds of rally. They are streamed exactly as fr3.bounce.real streams them: UDP, the client's
limiter at the runner's VEL and ACC, its joint box and tracking guard. Every state frame from the arm is kept (Mac
time, the controller's own microsecond clock, measured joints).

The fit: the sim's arm (fr3.bounce.sim.Arm: the streamer's limiter, then a pure delay and a first-order lag) is run on
the same targets for a grid of delay and lag; the pair that best matches the measured joints is the arm as it is. The
sim's REAL world draws delay 45-75 ms and lag 30-55 ms; the 2026-12-06 live runs gave ~100 ms from target to motion.

Writes out/fr3/bounce/replay/<time>/: targets.npy, frames.jsonl, fit.json.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fr3.dash import paths

OUT = paths.ROOT / "out" / "fr3" / "bounce" / "replay"
TICK = 0.01


def targets(pid, seconds, seed=11):
    """(T x 6 rad) joint targets every TICK from the toss on, from a sim try that rallies, and the home."""
    from . import train as TR
    from .evaluate import load_core
    from .sim import Sim
    mod, net = load_core(pid)
    for k in range(20):
        s = Sim(replace(TR.R5, seconds=seconds + 8.0), bouncer=mod.Bouncer).reset(seed=seed + k)
        out, on = [], [False]
        orig, lo_hi = s.bot.tick, None

        def tk(t, q, orig=orig):
            q_t = orig(t, q)
            if s.bot.phase in ("launch", "rally"):
                on[0] = True
            if on[0]:
                out.append(np.asarray(q_t, float).copy())
            return q_t
        s.bot.tick = tk
        while s.run_until_decision():
            s.bot.decide(net(s.bot.obs(s.t)))
        if len(out) * TICK >= seconds and s.bot.n_bounce >= 15:
            from .sim import room_box
            lo, hi = room_box(s.world.room_deg)
            Q = np.clip(np.array(out[:int(seconds / TICK)]), s.geo.home - np.radians(lo), s.geo.home + np.radians(hi))
            return Q, np.asarray(s.geo.home, float), {"seed": seed + k, "hits_in_sim": s.bot.n_bounce}
    raise SystemExit("no sim try rallied long enough")


def sim_arm(Q, home, delay, tau, vmax_deg=180.0, acc_deg=4000.0):
    """The sim's arm on targets Q (one per TICK): joints every TICK."""
    from .sim import PHYS, Arm
    arm = Arm(home, np.radians(vmax_deg), np.radians(acc_deg), delay, tau, 0.0, np.random.default_rng(0))
    out = []
    for q in Q:
        arm.command(q)
        for _ in range(round(TICK / PHYS)):
            arm.step()
        out.append(arm.q.copy())
    return np.array(out)


def fit(run: Path) -> dict:
    Q = np.load(run / "targets.npy")
    meta = json.loads((run / "meta.json").read_text())
    home = np.radians(meta["home_deg"])
    F = [json.loads(l) for l in open(run / "frames.jsonl")]
    t_send0 = meta["t_send0"]
    tm = np.array([f["t"] for f in F]) - t_send0
    qm = np.radians(np.array([f["q"] for f in F]))
    keep = (tm >= 0) & (tm <= len(Q) * TICK)
    tm, qm = tm[keep], qm[keep]
    moving = np.ptp(Q, 0) > np.radians(2.0)
    best = None
    rows = []
    for d in np.arange(0.0, 0.161, 0.005):
        for tau in np.arange(0.0, 0.101, 0.005):
            S = sim_arm(Q, home, max(d, 0.002), max(tau, 0.001), meta["vel"], meta["acc"])
            ts = (np.arange(len(Q)) + 1) * TICK
            Si = np.stack([np.interp(tm, ts, S[:, j]) for j in range(6)], 1)
            err = float(np.sqrt(np.mean(np.square(np.degrees(Si - qm)[:, moving]))))
            rows.append((d, tau, err))
            if best is None or err < best[2]:
                best = (d, tau, err)
    sim_real = [r for r in rows if 0.045 <= r[0] <= 0.075 and 0.030 <= r[1] <= 0.055]
    track = np.degrees(np.abs(np.stack([np.interp(tm, (np.arange(len(Q)) + 1) * TICK, Q[:, j]) for j in range(6)], 1) - qm)).max(0)
    out = {"delay_ms": round(best[0] * 1e3, 1), "lag_ms": round(best[1] * 1e3, 1), "rms_deg": round(best[2], 3),
           "rms_deg_at_sim_real_middle": round(min(sim_real, key=lambda r: abs(r[0] - 0.06) + abs(r[1] - 0.0425))[2], 3),
           "worst_in_sim_real_range_deg": round(max(r[2] for r in sim_real), 3),
           "target_minus_measured_max_deg": track.round(2).tolist(), "joints_fitted": np.flatnonzero(moving).tolist(),
           "frames": int(len(tm))}
    (run / "fit.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?", default="fr3-bounce5a")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sim", action="store_true")
    g.add_argument("--go", action="store_true")
    g.add_argument("--fit")
    ap.add_argument("--confirm", default="")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--host", default="192.168.57.2")
    a = ap.parse_args(argv)
    if a.fit:
        print(json.dumps(fit(paths.ROOT / a.fit), indent=1))
        return 0
    from .real import ACC, PORTS, TRACK_DEG, VEL
    from .sim import room_box
    Q, home, info = targets(a.policy, a.seconds)
    card = paths.read_json(paths.POLICIES / a.policy / "card.json")
    lo_d, hi_d = room_box(card["deploy"].get("room_deg"))
    print(f"targets: {len(Q)} ticks, sim seed {info['seed']} ({info['hits_in_sim']} hits); widest from home (deg):",
          np.degrees(np.abs(Q - home)).max(0).round(1).tolist(), flush=True)
    if not a.go:
        return 0
    from fr3.comms.client import CONFIRM, STATE_NAMES, Client, Config, Limits, StateStream, rpc_proxy
    from fr3.balance.real import move_home
    if a.confirm != CONFIRM:
        raise SystemExit(f"moving the arm: pass --confirm {CONFIRM!r}")
    move_home(a.host, a.confirm, home)
    st = StateStream(a.host, PORTS["cnde"], STATE_NAMES, 8)
    while not st.latest:
        time.sleep(0.01)
    s0 = st.latest[1]
    if s0["main_code"] or s0["emergency_stop"] or not s0["rbt_enable_state"]:
        raise SystemExit("the arm reports a fault, an e-stop, or is disabled")
    mode0 = s0["robot_mode"]
    st.close()
    run = OUT / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    np.save(run / "targets.npy", Q)
    hd = np.degrees(home)
    cfg = Config(transport="udp", legacy_start=True, track_deg=TRACK_DEG, stale_state=0.25,
                 limits=Limits(lo=tuple(hd - lo_d), hi=tuple(hd + hi_d), vel=VEL, acc=ACC))
    rpc = rpc_proxy(a.host, PORTS["xmlrpc"], 2)
    if mode0 != 0:
        rpc.Mode(0)
        time.sleep(0.3)
    frames = open(run / "frames.jsonl", "w")
    c = Client(a.host, ports=PORTS, dry_run=False, confirm=a.confirm, cfg=cfg)
    why = "done"
    c.connect()
    c.state.on_frame = lambda t_ns, s: frames.write(json.dumps({"t": time.monotonic(), "q": s["actual_joint_pos"]}) + "\n")
    c.start()
    try:
        for _ in range(50):  # half a second still at home
            c.set_target(hd.tolist())
            time.sleep(TICK)
        t0 = time.monotonic()
        for k, q in enumerate(Q):
            if c.fault:
                why = f"controller: {c.fault}"
                break
            c.set_target(np.degrees(q).tolist())
            time.sleep(max(0.0, t0 + (k + 1) * TICK - time.monotonic()))
        a0 = np.degrees(Q[min(k, len(Q) - 1)])
        s1 = time.monotonic()
        while (x := (time.monotonic() - s1) / 1.5) < 1 and not c.fault:
            c.set_target((a0 + (hd - a0) * (10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5)).tolist())
            time.sleep(TICK)
        for _ in range(40):
            c.set_target(hd.tolist())
            time.sleep(TICK)
    finally:
        try:
            c.stop()
        except Exception as e:  # noqa: BLE001
            print("could not stop servo cleanly:", e)
        frames.close()
        if mode0 != 0:
            try:
                rpc.Mode(mode0)
            except Exception:  # noqa: BLE001
                pass
        (run / "meta.json").write_text(json.dumps({"policy": a.policy, "home_deg": hd.tolist(), "t_send0": t0, "vel": VEL,
                                                   "acc": ACC, "why": why, **info}, indent=1))
    print("ended:", why, "->", run.relative_to(paths.ROOT), flush=True)
    print(json.dumps(fit(run), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
