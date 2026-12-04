"""Tune each servo's P, D, I and punch on the real arm, iteratively, one joint at a time.

    SO101_ARM=arm2 .venv/bin/python -m hw.pid_tune --start-from out/hw/play_ethan/<stamp>/try_06.npz
    SO101_ARM=arm2 .venv/bin/python -m hw.pid_tune --joints elbow_flex --start-from ...
    SO101_ARM=arm2 .venv/bin/python -m hw.pid_tune --revert          # every servo back to factory gains

The process is docs/pid-tuning.md. Per joint, coordinate descent over
P -> D -> I -> punch, each scored by one ~25 s test from the start pose:

  steps   0.25, 0.5, 1, 2, 5 deg out and back, `--repeats` times, `--hold` s each
  hold    `--rest` s still at the start pose afterwards: encoder spread (a limit
          cycle or buzz shows here), peak load and temperature

Lower cost is better. A setting fails outright (cost inf, reverted at once) on
overshoot past `--max-overshoot`, a limit cycle at hold, the load watchdog, or
a servo over 55 C. Pass 1 sweeps coarse values; later passes try values around
the best; a joint stops after a pass that improves its cost by under 5%.

Gains are EEPROM writes (LOCK 0, write, LOCK 1): they persist. Every servo's
gains are read and saved before anything changes (before.json), and every test
is appended to tests.jsonl. On any stop, the joint being tuned is left at its
best tested gains. Live on the dashboard (card "PID tuning").

Out: out/hw/pid_tune_<stamp>/{before.json, tests.jsonl, best.json, log.txt}.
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
from hw.actuator_verify import JOINTS, Recording, Segment, bus_retry, run_segment, step_metrics  # noqa: E402

PUNCH = (24, 2)
GAINS = {"P": ft.P_GAIN, "D": ft.D_GAIN, "I": ft.I_GAIN, "punch": PUNCH}
LIMITS = {"P": (1, 254), "D": (0, 254), "I": (0, 254), "punch": (0, 1000)}
FACTORY = {"P": 16, "D": 32, "I": 0, "punch": 16}  # arm 2 as it arrived (all five servos)
COARSE = {"P": [16, 24, 32, 48, 64, 80, 96], "D": [0, 16, 32, 48, 64, 80], "I": [0, 1, 2, 4, 8],
          "punch": [16, 32, 64, 100]}
TICK_DEG = 360.0 / 4096
AMPS_DEG = (0.25, 0.5, 1.0, 2.0, 5.0)
# A balancing policy's corrections are under 1 deg a decision: those step sizes count most.
STEP_WEIGHT = {0.25: 2.0, 0.5: 2.0, 1.0: 1.5, 2.0: 1.0, 5.0: 0.5}
P_LADDER = [16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 200, 254]
MAX_TEMP_C = 55


def test_segment(q0, j, amps_deg, repeats, hold, rest) -> Segment:
    """All step sizes in one segment (no moves to a start in between), then a still hold."""
    t, q = [], []
    for a in np.radians(amps_deg):
        for _ in range(repeats):
            for target in (a, 0.0, -a, 0.0):
                qq = np.array(q0, float)
                qq[j] += target
                t.append(len(t) * hold)
                q.append(qq)
    return Segment(f"tune_{JOINTS[j]}", "steps", j, np.array(t), np.array(q), tail=hold + rest,
                   meta={"hold": hold, "rest": rest})


def reach_ms(rec: Recording, j: int) -> list[float]:
    """Per command that moved joint j (in step_metrics' order): ms until the joint is within one
    encoder tick of its target, nan if it never got there. One tick, not 90% of the move: a
    0.25 deg step is 3 ticks, so 90% of it would mean landing exactly."""
    out = []
    tol = np.radians(TICK_DEG) * 1.01
    for k in range(1, len(rec.cmd_t)):
        if abs(rec.cmd_q[k, j] - rec.cmd_q[k - 1, j]) < 1e-3:
            continue
        t0 = rec.cmd_t[k]
        t1 = rec.cmd_t[k + 1] if k + 1 < len(rec.cmd_t) else rec.read_t[-1]
        m = (rec.read_t >= t0) & (rec.read_t < t1)
        if m.sum() < 10:
            continue
        near = np.abs(rec.read_q[m, j] - rec.cmd_q[k, j]) <= tol
        out.append(1000 * float(rec.read_t[m][np.argmax(near)] - t0) if near.any() else np.nan)
    return out


def score(rec: Recording, j: int, amps_deg, rest: float, max_overshoot: float) -> dict:
    """The metrics of one test, and its cost (inf on a hard fail)."""
    ms = step_metrics(rec, j)
    for x, r in zip(ms, reach_ms(rec, j)):
        x["reach_ms"] = r
    per = {}
    for a in amps_deg:
        a_r = np.radians(a)
        m = [x for x in ms if abs(abs(x["move"]) - a_r) < max(0.0008, 0.15 * a_r)]
        if not m:
            continue
        col = lambda k: np.array([x[k] for x in m], float)  # noqa: E731
        per[a] = {"reached": float(np.mean(np.isfinite(col("reach_ms")))),
                  "dead_ms": float(np.nanmean(col("dead_ms"))) if np.isfinite(col("dead_ms")).any() else None,
                  "reach_ms": float(np.nanmean(col("reach_ms"))) if np.isfinite(col("reach_ms")).any() else None,
                  "overshoot_pct": float(np.nanmean(col("overshoot_pct"))),
                  "settled_abs_deg": float(np.nanmean(np.abs(col("settled_err_deg"))))}
    # The hold: the last `rest` s, after the final step back has settled (0.5 s).
    m = rec.read_t > rec.cmd_t[-1] + 0.5
    y = np.degrees(rec.read_q[m, j]) if m.sum() > 10 else np.array([0.0])
    hold_std, hold_ptp = float(y.std()), float(np.ptp(y))
    deadband = next((a for a in amps_deg if a in per and per[a]["reached"] >= 0.8), None)

    fails = []
    # Overshoot in encoder ticks: on a 1 deg step (11 ticks) one tick is 9%, so a percentage
    # alone fails gains for quantisation. A step fails past max(2 ticks, max_overshoot %).
    over = {a: per[a]["overshoot_pct"] / 100 * a / TICK_DEG for a in per}
    allow = {a: max(2.0, max_overshoot / 100 * a / TICK_DEG) for a in per}
    worst = [a for a in per if over[a] > allow[a]]
    if worst:
        fails.append("overshoot " + ", ".join(f"{over[a]:.1f} ticks on {a:g} deg" for a in worst))
    # Judged on spread, not peak-to-peak: with I on, a joint creeps the last few ticks into place
    # (a large p-p, a small spread), which is not an oscillation.
    if hold_std > 1.5 * TICK_DEG:
        fails.append(f"limit cycle at hold (std {hold_std:.3f} deg, p-p {hold_ptp:.3f} deg)")

    cost = 0.0
    for a in amps_deg:  # a step size that doesn't finish costs its weight: the small ones most
        cost += STEP_WEIGHT.get(a, 1.0) * (1.0 - (per[a]["reached"] if a in per else 0.0))
    settled = [per[a]["settled_abs_deg"] for a in per]
    cost += float(np.mean(settled)) / 0.25 if settled else 4.0  # 0.25 deg of offset costs 1
    t5 = per.get(5.0, {}).get("reach_ms")
    cost += (t5 if t5 is not None else 400.0) / 200.0  # 200 ms to land a 5 deg step costs 1
    # Overshoot past max(1 tick, 5%): every 2 ticks of it costs 1.
    cost += sum(max(0.0, over[a] - max(1.0, 0.05 * a / TICK_DEG)) for a in per) / 2.0
    return {"cost": float("inf") if fails else round(cost, 3), "fails": fails, "deadband_deg": deadband,
            "hold_std_deg": round(hold_std, 4), "hold_ptp_deg": round(hold_ptp, 4),
            "steps": {str(a): v for a, v in per.items()}}


def around(best: int, name: str) -> list[int]:
    """A finer pass's candidates: the best, and values a little either side."""
    lo, hi = LIMITS[name]
    step = max(1, round(best * 0.25)) if best else (1 if name == "I" else 8)
    vals = {best, best - step, best + step, best - step // 2, best + step // 2}
    return sorted(v for v in vals if lo <= v <= hi)


class Tuner:
    def __init__(self, arm, q0s, args, out: Path, live, log):
        """q0s: the poses every setting is tested at, hardest first (a setting failing there
        is not tried at the rest). Its cost is the worst over them."""
        self.arm, self.q0s, self.args, self.out, self.live, self.log = arm, q0s, args, out, live, log
        self.n = 0

    def probe(self, j: int) -> float:
        """1.5 s still at the current pose, at the bus's full rate: the worst joint's spread in
        ticks (a gain gone unstable shows here in a second, before any step test)."""
        t0, buf = time.perf_counter(), []
        while time.perf_counter() - t0 < 1.5:
            buf.append(np.array(bus_retry("probe", self.arm.ticks), float))
        late = np.array(buf)[len(buf) // 3:]
        return float(late.std(axis=0).max())

    def read_gains(self, sid: int) -> dict:
        return {k: bus_retry("read gain", lambda r=r: self.arm.bus.read(sid, r)) for k, r in GAINS.items()}

    def write_gains(self, sid: int, g: dict) -> None:
        bus = self.arm.bus
        bus_retry("unlock", lambda: bus.write(sid, ft.LOCK, 0))
        for k, v in g.items():
            bus_retry(f"write {k}", lambda k=k, v=v: bus.write(sid, GAINS[k], int(v)))
        bus_retry("lock", lambda: bus.write(sid, ft.LOCK, 1))
        time.sleep(0.05)
        got = self.read_gains(sid)
        if any(got[k] != int(v) for k, v in g.items()):
            raise RuntimeError(f"servo {sid}: wrote {g}, reads back {got}")

    def test(self, j: int, g: dict) -> dict:
        from hw.so101 import LowSupply

        a = self.args
        sid = j + 1
        self.write_gains(sid, g)
        poses = []
        for i, q0 in enumerate(self.q0s):
            bus_retry("settle", lambda q0=q0: self.arm.move_to(q0, speed=0.3))
            spread = self.probe(j)
            if spread > 1.5:
                bus_retry("hold", self.arm.hold)
                self.write_gains(sid, dict(FACTORY))  # off the unstable gain at once
                poses.append({"cost": float("inf"), "deadband_deg": None,
                              "fails": [f"pose {i}: oscillating while held ({spread:.1f} ticks spread)"]})
                break
            seg = test_segment(q0, j, a.amps_deg, a.repeats, a.hold, a.rest)
            try:
                rec = run_segment(self.arm, seg, a.torque_cap, a.min_voltage)
                r = score(rec, j, a.amps_deg, a.rest, a.max_overshoot)
                r["volts"] = round(float(rec.volt[:, 1].min()), 2) if len(rec.volt) else None
            except LowSupply:
                raise
            except RuntimeError as e:  # the load watchdog
                r = {"cost": float("inf"), "fails": [str(e)], "deadband_deg": None}
            r["fails"] = [f"pose {i}: {f}" for f in r["fails"]]
            poses.append(r)
            if r["fails"]:
                break
        worst = max(poses, key=lambda r: r["cost"])
        res = {**worst, "fails": [f for r in poses for f in r["fails"]],
               "per_pose": [{k: r.get(k) for k in ("cost", "deadband_deg", "hold_std_deg")} for r in poses]}
        temp = bus_retry("temperature", lambda: self.arm.bus.read(sid, ft.TEMPERATURE))
        if temp > MAX_TEMP_C:
            res["cost"], res["fails"] = float("inf"), res.get("fails", []) + [f"{temp} C"]
        res.update(joint=JOINTS[j], gains=dict(g), temp_c=temp, t=time.strftime("%H:%M:%S"))
        self.n += 1
        with open(self.out / "tests.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        db = res.get("deadband_deg")
        self.log(f"  [{self.n}] {JOINTS[j]} {g}: cost {res['cost']}, deadband "
                 f"{'>5' if db is None else db} deg, hold std {res.get('hold_std_deg')} deg, {temp} C"
                 + (f"  FAIL: {'; '.join(res['fails'])}" if res["fails"] else ""))
        if np.isfinite(res["cost"]):
            self.live.point(JOINTS[j], self.n, res["cost"])
        if res["fails"]:  # never leave a failing gain in place, even for a moment
            bus_retry("hold", self.arm.hold)
        return res

    def kick_probe(self, j: int, q0, kick_deg: float = 1.0) -> float:
        """Held at q0: a small step out and back on joint j, each held 1 s, then every joint's
        spread over the last 0.6 s of each hold. A gain past its stability limit rings on
        after a kick even if it sits still untouched. Worst joint's spread, in ticks."""
        worst = 0.0
        base = self.arm.to_ticks(q0)
        for d in (kick_deg, 0.0):
            tk = base.copy()
            tk[j] = base[j] + np.sign(self.arm.sign[j] if hasattr(self.arm, "sign") else 1) * d / TICK_DEG
            bus_retry("kick", lambda tk=tk: self.arm.write_ticks(np.round(tk).astype(int)), pause=0.0)
            t0, buf = time.perf_counter(), []
            while time.perf_counter() - t0 < 1.0:
                t = time.perf_counter() - t0
                v = np.array(bus_retry("kick read", self.arm.ticks), float)
                if t > 0.4:
                    buf.append(v)
                if len(buf) > 20 and np.array(buf).std(axis=0).max() > 4:  # ringing hard: stop now
                    return float(np.array(buf).std(axis=0).max())
            worst = max(worst, float(np.array(buf).std(axis=0).max()))
        return worst

    def stability_limit(self, j: int, d: int) -> tuple[int | None, list]:
        """Raise P (D fixed, I 0) until any pose rings after a kick or won't sit still: the
        lowest P that does, over every pose. Wrist flex back to factory the moment it rings."""
        sid = j + 1
        trail = []
        for P in P_LADDER:
            g = {**FACTORY, "P": P, "D": d, "I": 0}
            self.write_gains(sid, g)
            for i, q0 in enumerate(self.q0s):
                bus_retry("move", lambda q0=q0: self.arm.move_to(q0, speed=0.3))
                still = self.probe(j)
                kick = self.kick_probe(j, q0) if still <= 1.5 else still
                trail.append({"P": P, "D": d, "pose": i, "still": round(still, 2), "kick": round(kick, 2)})
                self.log(f"  limit {JOINTS[j]} P {P} D {d}, pose {i}: spread still {still:.1f}, "
                         f"after kick {kick:.1f} ticks")
                with open(self.out / "limit.jsonl", "a") as f:
                    f.write(json.dumps({**trail[-1], "joint": JOINTS[j]}) + "\n")
                if still > 1.5 or kick > 1.5:
                    bus_retry("hold", self.arm.hold)
                    self.write_gains(sid, dict(FACTORY))
                    return P, trail
        self.write_gains(sid, dict(FACTORY))
        return None, trail

    def averaged(self, j: int, g: dict, k: int) -> dict:
        """The test `k` times; cost is the mean (inf if any run fails), kept with its spread."""
        runs = []
        for _ in range(k):
            r = self.test(j, g)
            runs.append(r)
            if not np.isfinite(r["cost"]):
                break
        costs = [r["cost"] for r in runs]
        best = dict(runs[-1])
        best["cost"] = float("inf") if not all(np.isfinite(costs)) else round(float(np.mean(costs)), 3)
        best["cost_spread"] = round(float(np.std(costs)), 3) if all(np.isfinite(costs)) else None
        self.log(f"  => {JOINTS[j]} {g}: mean cost {best['cost']} (+/- {best['cost_spread']}) over {len(runs)}")
        return best

    def tune_margin(self, j: int) -> dict:
        """docs/pid-tuning.md, margin method: find P's stability limit over every pose, run at
        `margin` of it, then D and I by averaged tests at that P."""
        a = self.args
        sid = j + 1
        self.live.status(phase=f"{JOINTS[j]}: stability limit", joint=JOINTS[j])
        p_crit, trail = self.stability_limit(j, a.limit_d)
        top = P_LADDER[-1] if p_crit is None else p_crit
        P = max(FACTORY["P"], int(round(a.margin * top)))
        self.log(f"{JOINTS[j]}: rings from P {p_crit} (D {a.limit_d}) at the worst pose -> P {P} "
                 f"({a.margin:.0%} of it)")
        best_g = {**FACTORY, "P": P, "D": a.limit_d, "I": 0}
        best = {"cost": float("inf")}
        try:
            best = self.averaged(j, best_g, a.avg)
            for name, cands in (("D", [16, 32, 48, 64, 80, 96]), ("I", [0, 1, 2, 4, 8])):
                for v in cands:
                    if v == best_g[name]:
                        continue
                    self.live.status(phase=f"{JOINTS[j]}: {name} = {v} at P {P}", best=str(best_g),
                                     best_cost=best["cost"])
                    g = {**best_g, name: v}
                    r = self.averaged(j, g, a.avg)
                    # Only a difference larger than the noise counts.
                    noise = max(best.get("cost_spread") or 0.0, r.get("cost_spread") or 0.0)
                    if r["cost"] < best["cost"] - noise:
                        best, best_g = r, g
        finally:
            if not np.isfinite(best["cost"]):  # nothing passed: never leave a failing gain on
                best_g = dict(FACTORY)
                self.log(f"{JOINTS[j]}: no setting passed at every pose - back to factory")
            self.write_gains(sid, best_g)
        return {"gains": best_g, "p_limit": p_crit, "limit_d": a.limit_d,
                **{k: best.get(k) for k in ("cost", "cost_spread", "deadband_deg", "per_pose", "steps")}}

    def tune(self, j: int) -> dict:
        sid = j + 1
        best_g = self.read_gains(sid)
        self.live.status(phase=f"{JOINTS[j]}: baseline", joint=JOINTS[j])
        best = self.test(j, best_g)
        if not np.isfinite(best["cost"]):  # the current gains fail: start from factory
            best_g = dict(FACTORY)
            best = self.test(j, best_g)
        try:
            for p in range(1, self.args.passes + 1):
                start_cost = best["cost"]
                for name in ("P", "D", "I", "punch"):
                    cands = COARSE[name] if p == 1 else around(best_g[name], name)
                    if name == "punch" and best.get("deadband_deg") == AMPS_DEG[0]:
                        continue  # the smallest step already finishes: punch can only add buzz
                    for v in cands:
                        if v == best_g[name]:
                            continue
                        self.live.status(phase=f"{JOINTS[j]}: pass {p}, {name} = {v}", best=str(best_g),
                                         best_cost=best["cost"])
                        g = {**best_g, name: v}
                        r = self.test(j, g)
                        if r["cost"] < best["cost"]:
                            best, best_g = r, g
                self.log(f"{JOINTS[j]} pass {p}: best {best_g}, cost {start_cost} -> {best['cost']}")
                if start_cost - best["cost"] < 0.05 * start_cost:
                    break
        finally:
            if not np.isfinite(best["cost"]):
                best_g = dict(FACTORY)
            self.write_gains(sid, best_g)
        return {"gains": best_g, **{k: best.get(k) for k in ("cost", "deadband_deg", "hold_std_deg", "steps")}}


def revert(arm, log) -> None:
    for sid in range(1, 6):
        arm.bus.write(sid, ft.LOCK, 0)
        for k, v in FACTORY.items():
            arm.bus.write(sid, GAINS[k], v)
        arm.bus.write(sid, ft.LOCK, 1)
    log(f"all servos back to factory gains {FACTORY}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joints", nargs="*", default=["elbow_flex", "shoulder_lift", "wrist_flex",
                                                   "shoulder_pan", "wrist_roll"])
    p.add_argument("--start-from", type=Path, default=None,
                   help="a play_ethan try_NN.npz: tune at the pose the arm held at that try's start")
    p.add_argument("--pose", type=float, nargs=5, action="append", default=[],
                   help="another pose to test every setting at, arm angles in rad (repeatable); "
                        "tested before the start pose, hardest first")
    p.add_argument("--amps-deg", type=float, nargs="*", default=list(AMPS_DEG))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--hold", type=float, default=0.5)
    p.add_argument("--rest", type=float, default=3.0)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--torque-cap", type=float, default=0.8)
    p.add_argument("--max-overshoot", type=float, default=10.0, help="percent")
    p.add_argument("--min-voltage", type=float, default=None)
    p.add_argument("--margin-method", action="store_true",
                   help="find P's stability limit over every pose, run at --margin of it, then D and I "
                        "by averaged tests (instead of coordinate descent)")
    p.add_argument("--margin", type=float, default=0.5, help="fraction of the stability-limit P to run at")
    p.add_argument("--limit-d", type=int, default=32, help="D held while finding the P limit")
    p.add_argument("--avg", type=int, default=3, help="repeats averaged per setting (margin method)")
    p.add_argument("--revert", action="store_true", help="every servo back to factory gains, then stop")
    args = p.parse_args(argv)
    args.amps_deg = [float(a) for a in args.amps_deg]

    from hw.so101 import MIN_SUPPLY_V, SO101
    from lab.live import Live

    arm = SO101()
    if args.revert:
        revert(arm, print)
        return 0
    if args.min_voltage is None:
        args.min_voltage = MIN_SUPPLY_V
    if args.start_from:
        q0 = np.load(args.start_from)["raw"][0, 0:5].copy()
    else:
        from sim.keepup import KeepUpEnv

        q0 = KeepUpEnv().q0
    out = ROOT / "out" / "hw" / f"pid_tune_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")
    live = Live("pid_tune", "PID tuning (real arm)",
                "Each joint's P, D, I and punch tuned on the servo by coordinate descent: one ~25 s step "
                "test (0.25-5 deg) and hold per setting. Curves: each joint's cost per test (lower is better).",
                kind="hardware")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
        live.log(s)

    tuner = Tuner(arm, [np.array(q, float) for q in args.pose] + [q0], args, out, live, log)
    before = {JOINTS[i - 1]: tuner.read_gains(i) for i in range(1, 6)}
    (out / "before.json").write_text(json.dumps(before, indent=2))
    log(f"start pose {np.round(np.degrees(q0), 2)} deg; gains before {before}")
    v0 = bus_retry("supply check", lambda: arm.check_supply(args.min_voltage))
    log(f"supply {v0:.1f} V")
    arm.configure(acceleration=0, torque_limit=int(args.torque_cap * 1000))
    arm.torque(True)
    results = {}
    try:
        bus_retry("unfold", arm.unfold)
        bus_retry("move to the start pose", lambda: arm.move_to(q0, speed=0.25))
        for name in args.joints:
            j = JOINTS.index(name)
            log(f"== {name}")
            results[name] = tuner.tune_margin(j) if args.margin_method else tuner.tune(j)
            log(f"== {name} done: {results[name]['gains']}, cost {results[name]['cost']}, "
                f"deadband {results[name]['deadband_deg']} deg")
            (out / "best.json").write_text(json.dumps(results, indent=2))
        live.done(**{k: str(v["gains"]) for k, v in results.items()})
    except BaseException as e:
        live.failed(f"{type(e).__name__}: {e}")
        raise
    finally:
        bus_retry("hold", arm.hold)
        bus_retry("configure", lambda: arm.configure(acceleration=40, torque_limit=500))
        bus_retry("fold", arm.fold)
        bus_retry("torque off", lambda: arm.torque(False))
        (out / "best.json").write_text(json.dumps(results, indent=2))
        log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
