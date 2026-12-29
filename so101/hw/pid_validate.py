"""Validate tuned servo gains with tests the tuner never used to choose them.

    SO101_ARM=arm2 .venv/bin/python -m hw.pid_validate --gains out/hw/pid_tune_<stamp>/best.json \\
        --start-from out/hw/play_ethan/20261113_200209/try_06.npz \\
        --pose <5 rad> --pose <5 rad> ...        # held-out poses, NOT the ones tuned at

docs/pid-tuning.md, "Validation". For the joints in --gains (the rest stay at factory):

  1. held-out poses  at each: still probe, a 1 deg kick per tuned joint, and the tuner's step
                     test per tuned joint. Fails on ringing, overshoot past max(2 ticks, 10%), or
                     a deadband over --max-deadband.
  2. Griffin replay  the joint commands griffin sent in a recorded real try, replayed at its
                     own 250 Hz with no ball - once at factory gains, once tuned. Per joint:
                     tracking RMS, and the share of commanded moves of >= 1 tick that the joint
                     followed within 60 ms. Tuned must cut the RMS on every tuned joint by
                     --min-gain (default: halve it) and follow more of the moves.
  3. heat            the replay looped for --heat-s, then held as long: temperature rise and
                     any joint ringing at the end.

A full calibration under the gains (hw.stag_calibrate --gains, ~80 poses, stops itself on any
oscillation) is the fourth test, run separately. The gains stay on the servos only if every
test passes; otherwise every servo goes back to factory.

Out: out/hw/pid_validate_<stamp>/{report.json, replay_factory.npz, replay_tuned.npz, log.txt}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hw import feetech as ft  # noqa: E402
from hw.actuator_verify import JOINTS, bus_retry, run_segment  # noqa: E402
from hw.pid_tune import FACTORY, GAINS, TICK_DEG, Tuner, score, test_segment  # noqa: E402

TICK = np.radians(TICK_DEG)


def replay_commands(npz: Path) -> tuple[np.ndarray, np.ndarray]:
    """A play_ethan try's joint commands in arm angles (rad), at 250 Hz: its per-decision sim
    commands through the calibration it ran with, linearly between decisions as his
    controller steps them."""
    from hw.ball_hover import ArmModel, latest_cal, load_cal

    z = np.load(npz)
    t, cmd_sim = z["rec"][:, 0], z["raw"][:, 5:10]
    res, flip = load_cal(latest_cal())
    model = ArmModel(res, flip)
    cmd_arm = np.array([model.to_arm(q) for q in cmd_sim])
    tt = np.arange(t[0], t[-1], 0.004)
    return tt - tt[0], np.column_stack([np.interp(tt, t, cmd_arm[:, j]) for j in range(5)])


def replay(arm, t_cmd, q_cmd, loops: int = 1) -> dict:
    """Send the commands on time at 250 Hz, reading every joint between writes."""
    bus_retry("to the start", lambda: arm.move_to(q_cmd[0], speed=0.3))
    time.sleep(0.5)
    sent_t, sent, read_t, read = [], [], [], []
    period = t_cmd[-1] + 0.004
    t0 = time.perf_counter()
    for loop in range(loops):
        for k in range(len(t_cmd)):
            due = t0 + loop * period + t_cmd[k]
            while time.perf_counter() < due:
                pass
            tk = arm.to_ticks(q_cmd[k])
            bus_retry("write", lambda tk=tk: arm.write_ticks(tk), pause=0.0)
            sent_t.append(time.perf_counter() - t0)
            sent.append(arm.to_rad(tk))
            try:
                v = arm.q()
                read_t.append(time.perf_counter() - t0)
                read.append(v)
            except ft.BusError:
                pass
    return {"sent_t": np.array(sent_t), "sent": np.array(sent), "read_t": np.array(read_t),
            "read": np.array(read)}


def replay_metrics(r: dict) -> list[dict]:
    """Per joint: tracking RMS (deg) of the encoder against the latest command, and the share
    of commanded moves of >= 1 tick (since the last such move) the joint followed - got within
    a tick of - within 60 ms."""
    out = []
    k = np.searchsorted(r["sent_t"], r["read_t"], side="right") - 1
    cmd_at_read = r["sent"][np.clip(k, 0, len(r["sent"]) - 1)]
    for j in range(5):
        err = r["read"][:, j] - cmd_at_read[:, j]
        moves, followed, last = 0, 0, r["sent"][0, j]
        for i in range(1, len(r["sent_t"])):
            if abs(r["sent"][i, j] - last) >= TICK * 0.99:
                last = r["sent"][i, j]
                moves += 1
                w = (r["read_t"] >= r["sent_t"][i]) & (r["read_t"] <= r["sent_t"][i] + 0.06)
                if w.any() and np.min(np.abs(r["read"][w, j] - last)) <= TICK * 1.01:
                    followed += 1
        out.append({"rms_deg": round(float(np.degrees(np.sqrt(np.mean(err ** 2)))), 3),
                    "moves": moves, "followed": round(followed / moves, 3) if moves else None})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gains", type=Path, required=True, help="a pid_tune best.json")
    p.add_argument("--start-from", type=Path, required=True, help="a play_ethan try_NN.npz (home pose and replay)")
    p.add_argument("--pose", type=float, nargs=5, action="append", default=[], help="held-out pose, arm rad")
    p.add_argument("--torque-cap", type=float, default=0.8)
    p.add_argument("--max-deadband", type=float, default=0.5, help="deg")
    p.add_argument("--min-gain", type=float, default=0.5, help="tuned replay RMS must be <= this x factory")
    p.add_argument("--heat-s", type=float, default=60.0)
    p.add_argument("--keep", action="store_true", help="leave the gains on even if a test fails")
    args = p.parse_args(argv)

    from hw.so101 import MIN_SUPPLY_V, SO101
    from lab.live import Live

    tuned = {k: v["gains"] for k, v in json.loads(args.gains.read_text()).items()}
    idx = [JOINTS.index(n) for n in tuned]
    out = ROOT / "out" / "hw" / f"pid_validate_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("pid_validate", "PID validation (real arm)",
                f"Tuned gains {tuned} checked on held-out poses, a replay of griffin's commands "
                "(factory vs tuned) and a heat soak.", kind="hardware")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        live.log(s)

    home = np.load(args.start_from)["raw"][0, 0:5].copy()
    t_cmd, q_cmd = replay_commands(args.start_from)
    arm = SO101()
    targs = argparse.Namespace(amps_deg=[0.25, 0.5, 1.0, 2.0, 5.0], repeats=2, hold=0.5, rest=3.0,
                               torque_cap=args.torque_cap, max_overshoot=10.0, min_voltage=MIN_SUPPLY_V)
    tuner = Tuner(arm, [], targs, out, live, log)

    def set_all(gains_by_joint):
        for j in range(5):
            tuner.write_gains(j + 1, gains_by_joint.get(JOINTS[j], FACTORY))

    report = {"gains": tuned, "tests": {}}
    passed = True
    arm.configure(acceleration=0, torque_limit=int(args.torque_cap * 1000))
    arm.torque(True)
    try:
        bus_retry("unfold", arm.unfold)
        # 1. held-out poses
        set_all(tuned)
        poses = []
        for i, q0 in enumerate([np.array(q, float) for q in args.pose]):
            bus_retry("move", lambda q0=q0: arm.move_to(q0, speed=0.3))
            still = tuner.probe(idx[0])
            entry = {"pose": np.round(q0, 3).tolist(), "still_ticks": round(still, 2), "joints": {}}
            if still > 1.5:
                entry["fail"] = f"oscillating while held ({still:.1f} ticks)"
                set_all({})
            else:
                for j in idx:
                    kick = tuner.kick_probe(j, q0)
                    r = {"kick_ticks": round(kick, 2)}
                    if kick > 1.5:
                        r["fail"] = f"rings after a kick ({kick:.1f} ticks)"
                        set_all({})
                    else:
                        rec = run_segment(arm, test_segment(q0, j, targs.amps_deg, 2, 0.5, 3.0),
                                          args.torque_cap, MIN_SUPPLY_V)
                        s = score(rec, j, targs.amps_deg, 3.0, 10.0)
                        r.update(deadband_deg=s["deadband_deg"], cost=s["cost"], fails=s["fails"])
                        if s["fails"] or s["deadband_deg"] is None or s["deadband_deg"] > args.max_deadband:
                            r["fail"] = "; ".join(s["fails"]) or f"deadband {s['deadband_deg']} deg"
                    entry["joints"][JOINTS[j]] = r
                    log(f"pose {i} {JOINTS[j]}: {r}")
                    if "fail" in r:
                        break
            poses.append(entry)
            if "fail" in entry or any("fail" in r for r in entry["joints"].values()):
                passed = False
                break
        report["tests"]["held_out_poses"] = poses

        # 2. griffin's commands, factory then tuned
        if passed:
            res = {}
            for label, g in (("factory", {}), ("tuned", tuned)):
                set_all(g)
                r = replay(arm, t_cmd, q_cmd)
                np.savez(out / f"replay_{label}.npz", **r)
                res[label] = replay_metrics(r)
                log(f"replay {label}: " + "  ".join(
                    f"{JOINTS[j]} rms {m['rms_deg']} deg, followed {m['followed']}" for j, m in enumerate(res[label])))
            ok = {}
            for j in idx:
                f, t = res["factory"][j], res["tuned"][j]
                ok[JOINTS[j]] = bool(t["rms_deg"] <= args.min_gain * f["rms_deg"]
                                     and (t["followed"] or 0) >= (f["followed"] or 0))
            res["pass"] = ok
            report["tests"]["griffin_replay"] = res
            passed = passed and all(ok.values())

        # 3. heat: replay looped, then held
        if passed:
            set_all(tuned)
            temp0 = [bus_retry("temp", lambda i=i: arm.bus.read(i, ft.TEMPERATURE)) for i in range(1, 6)]
            loops = max(1, int(args.heat_s / (t_cmd[-1] + 0.004)))
            replay(arm, t_cmd, q_cmd, loops=loops)
            bus_retry("home", lambda: arm.move_to(home, speed=0.3))
            time.sleep(args.heat_s)
            still = tuner.probe(idx[0])
            temp1 = [bus_retry("temp", lambda i=i: arm.bus.read(i, ft.TEMPERATURE)) for i in range(1, 6)]
            rise = [b - a for a, b in zip(temp0, temp1)]
            heat_ok = max(temp1) <= 55 and max(rise) <= 10 and still <= 1.5
            report["tests"]["heat"] = {"temp_before": temp0, "temp_after": temp1, "still_ticks": round(still, 2),
                                       "pass": heat_ok}
            log(f"heat: {temp0} -> {temp1} C, still {still:.1f} ticks: {'pass' if heat_ok else 'FAIL'}")
            passed = passed and heat_ok
    finally:
        report["passed"] = passed
        if not passed and not args.keep:
            set_all({})
            log("FAILED: every servo back to factory gains")
        else:
            set_all(tuned)
            log("PASSED: tuned gains left on the servos" if passed else "failed, but --keep: tuned gains left on")
        (out / "report.json").write_text(json.dumps(report, indent=2))
        bus_retry("hold", arm.hold)
        bus_retry("configure", lambda: arm.configure(acceleration=40, torque_limit=500))
        bus_retry("fold", arm.fold)
        bus_retry("torque off", lambda: arm.torque(False))
        live.done(passed=passed) if passed else live.failed("validation failed")
        log(f"wrote {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
