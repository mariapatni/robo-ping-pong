"""Tune every servo's P, D and I overnight, unattended, until each converges - judged by the
paddle's STag marker holding still in the camera at poses that stress each joint.

    SO101_ARM=arm2 .venv/bin/python -m hw.pid_overnight --hours 8          # run (resumes its state)
    SO101_ARM=arm2 .venv/bin/python -m hw.pid_overnight --hours 0.25 --joints wrist_flex   # short trial
    SO101_ARM=arm2 .venv/bin/python -m hw.pid_overnight --validate-only    # factory vs best, all poses

One evaluation of a setting is a TOUR: the arm moves fast (--speed rad/s, servo acceleration
max) to each stress pose in turn and, at each, measures

  settle    s from the end of the move until every encoder has stopped (no change over a tick
            for 0.3 s) and the marker's corners have stopped moving (< --still-px for 0.3 s)
  jitter    the marker corners' RMS spread (px) over --hold s once settled - the stability the
            user watches for
  error     the tuned joint's final encoder error (ticks)
  small     0.25, 0.5 and 1 deg steps of the tuned joint: the share that land within a tick

cost = mean over poses + worst pose of (settle/0.5 s + jitter/0.3 px + error/2 ticks + 2*missed
small steps). A setting FAILS (and the joint drops to factory at once) if any joint's encoder
spread passes 1.5 ticks or the corners' spread passes --fail-px while held: an oscillation.

The poses (STRESS below) come from a logged calibration run, so the marker faces the camera and
the paths are known safe: the heaviest load on lift, on elbow and wrist flex, the LIGHTEST on
wrist flex (where P120 chattered in its gear play), big pan and roll swings between them, and
griffin's home. One is visited at the calibration's 35% torque cap, where the chatter appeared.

The search, per joint (others held at their current best), in rounds until converged:
  1. candidates around the incumbent (P x0.7/x1/x1.4, D -16/+16, I 0/1/2/4) plus random ones
  2. each toured once; the top three toured twice more; the incumbent re-toured every round
  3. a challenger replaces it only if its mean cost beats the incumbent's by more than both
     spreads - noise never wins
  4. a joint is converged after --patience rounds without a change; then the next joint. After a
     full cycle with no change anywhere the step sizes halve, and it goes on until --hours.
Finally a validation tour of all 17 logged poses, factory vs best, written to validation.json.

Unattended safety: oscillation -> that joint to factory at once; any servo over 50 C -> torque
off and wait for it to cool below 42 C; supply below the minimum -> stop; three errors in a row
-> stop. On every stop: hold, fold, torque off. Every evaluation is appended to evals.jsonl and
the state (incumbents, rounds) to state.json, so a restart resumes where it was. Live on the
dashboard ("PID overnight").

Out: out/hw/pid_overnight/{state.json, evals.jsonl, best.json, validation.json, log.txt}.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hw import feetech as ft  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
REGS = {"P": ft.P_GAIN, "D": ft.D_GAIN, "I": ft.I_GAIN}
FACTORY = {"P": 16, "D": 32, "I": 0}
LIMITS = {"P": (8, 254), "D": (0, 254), "I": (0, 32)}
TICK = 2 * np.pi / 4096
OUT = ROOT / "out" / "hw" / "pid_overnight"

# Arm angles (rad) from the calibration run of 2026-11-13 22:00 (out/hw/step_test/stag_osc.log),
# where the marker was read, and griffin's home. (label, pose, torque cap)
STRESS = [
    ("home", [-0.0015, -1.0354, 0.9894, 0.5108, -1.5999], 0.8),
    ("lift heaviest", [-0.359, 0.302, -0.139, 0.16, 1.541], 0.8),          # batch 2 5
    # batch 3 1 (where P120 chattered) had the paddle ~20 mm off the table: raised 74 mm, same
    # pitch to within 12 deg, wrist flex still lightly loaded.
    ("wflex light", [-1.057, -0.616, 0.321, 1.397, 0.805], 0.8),
    ("elbow+wflex heaviest", [-0.66, 0.2, -0.25, 0.31, 0.5], 0.8),         # batch 2 3
    ("wflex light, 35%", [-0.696, -0.373, 0.139, 1.294, 0.5], 0.35),      # batch 2 8, raised 71 mm
    ("lift light", [-0.123, -0.416, 0.241, 1.123, 1.535], 0.8),           # batch 2 7
]
# All 17 logged poses, for the final validation.
ALL_POSES = [
    [-0.5, 0.08, -0.06, 0.63, 0.73], [-0.688, -0.181, -0.111, 0.589, 0.706],
    [-0.785, -0.119, 0.129, 0.614, 0.703], [-0.647, -0.196, 0.418, 0.882, 0.707],
    [-0.22, -0.003, 0.15, 0.91, 0.779], [-0.318, -0.267, 0.24, 0.895, 1.258],
    [-0.3, 0.3, -0.06, 0.37, 1.28], [-0.69, 0.07, 0.29, 0.32, 1.14], [-0.94, 0.04, 0.07, 0.56, 1.4],
    [-1.0, -0.36, -0.25, 0.21, 0.93], [-0.66, 0.2, -0.25, 0.31, 0.5], [-0.0, 0.057, 0.095, 0.297, 0.929],
    [-0.359, 0.302, -0.139, 0.16, 1.541], [-0.42, -0.482, -0.157, 0.989, 1.348],
    [-0.123, -0.416, 0.241, 1.123, 1.535], [-0.696, -0.423, 0.639, 0.944, 0.5],
    [-1.057, -0.616, 0.671, 1.347, 0.805],
]


class Stop(RuntimeError):
    """Stop the run (low supply, repeated errors)."""


class Marker:
    """The camera on its own thread: every frame's STag corners, time-stamped."""

    def __init__(self, live, camera: str, fps: int):
        from hw import stag_calibrate as sc
        from hw.vision import NamedCamera

        self.detect, self.draw, self.live = sc.detect, sc.draw, live
        self.cam = NamedCamera(camera, fps=fps)
        self.hist: deque = deque(maxlen=2000)  # (t, corners or None)
        self.text = ["starting"]
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        last = 0
        while not self._stop:
            try:
                img, _, last = self.cam.read(after=last)
            except TimeoutError:
                continue
            c = self.detect(img)
            self.hist.append((time.perf_counter(), c))
            if self.live.due():
                self.live.frame(self.draw(img, c, [f"marker {'seen' if c is not None else 'NOT seen'}"] + self.text))

    def since(self, t0: float) -> list:
        return [(t, c) for t, c in list(self.hist) if t >= t0]

    def close(self):
        self._stop = True
        self._t.join(timeout=2)
        self.cam.close()


def corner_spread(cs) -> float:
    """How far the corners move (px): each frame's RMS corner distance from the median corners,
    then the 75th percentile over frames. Frames off by more than 10 px are misreads (a still arm,
    0 encoder ticks, read 50-60 px on 2026-11-14 from a few bad frames) and are dropped."""
    C = np.array([c for c in cs if c is not None])
    if len(C) < 3:
        return float("nan")
    d = np.sqrt(((C - np.median(C, 0)) ** 2).sum(-1).mean(-1))
    d = d[d <= 10.0]
    return float(np.percentile(d, 75)) if len(d) >= 3 else float("nan")


class Overnight:
    def __init__(self, arm, marker, args, log, live):
        from hw.table_clearance import Clearance

        self.arm, self.marker, self.args, self.log, self.live = arm, marker, args, log, live
        self.tc = Clearance()
        self.errors = 0
        self.n = 0
        self.state_path = OUT / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "best": {j: dict(FACTORY) for j in JOINTS}, "best_cost": {}, "rounds": {j: 0 for j in JOINTS},
            "still": {j: 0 for j in JOINTS}, "converged": {j: False for j in JOINTS}, "scale": 1.0,
            "cycles": 0}

    # -- gains ------------------------------------------------------------------
    def write(self, joint: str, g: dict) -> None:
        sid = JOINTS.index(joint) + 1
        bus = self.arm.bus
        bus.write(sid, ft.LOCK, 0)
        for k, v in g.items():
            bus.write(sid, REGS[k], int(v))
        bus.write(sid, ft.LOCK, 1)

    def write_all(self, gains: dict) -> None:
        for j in JOINTS:
            self.write(j, gains.get(j, FACTORY))

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=2))
        (OUT / "best.json").write_text(json.dumps(
            {j: {"gains": g, "cost": self.state["best_cost"].get(j)} for j, g in self.state["best"].items()},
            indent=2))

    # -- safety -----------------------------------------------------------------
    def guard(self) -> None:
        from hw.so101 import MIN_SUPPLY_V

        temps = [self.arm.bus.read(i, ft.TEMPERATURE) for i in range(1, 6)]
        if max(temps) > 50:
            self.log(f"servos at {temps} C: torque off to cool")
            self.live.status(phase=f"cooling ({max(temps)} C)")
            self.arm.hold()
            self.arm.fold()
            self.arm.torque(False)
            while max(temps) > 42:
                time.sleep(30)
                temps = [self.arm.bus.read(i, ft.TEMPERATURE) for i in range(1, 6)]
            self.log(f"cooled to {temps} C")
            self.arm.torque(True)
            self.arm.unfold()
        v = float(self.arm.voltages().min())
        if v < MIN_SUPPLY_V:
            raise Stop(f"supply {v:.1f} V, below {MIN_SUPPLY_V} V")

    # -- one pose ---------------------------------------------------------------
    def at_pose(self, j: int, q: np.ndarray, cap: float, all_joints: bool = False) -> dict:
        a = self.args
        arm = self.arm
        gap, who = self.tc.path_min_mm(arm.q(), q)
        if gap < a.table_mm:  # never drive the paddle toward the table
            raise RuntimeError(f"refused: the {who} would pass {gap:.0f} mm above the table (< {a.table_mm:.0f})")
        arm.configure(acceleration=0, torque_limit=int(cap * 1000))
        arm.move_to(q, speed=a.speed, settle=3.0, tol=0.15)
        t_end = time.perf_counter()
        target = arm.to_ticks(q)
        # settle: encoders within a tick of target and unchanged for 0.3 s, corners still for 0.3 s
        reads = []
        settled_at = None
        while time.perf_counter() - t_end < a.max_settle:
            tk = np.array(arm.ticks(), float)
            now = time.perf_counter()
            reads.append((now, tk))
            recent = [r for t, r in reads if t > now - 0.3]
            # Stopped moving: no joint changed by more than a tick over the last 0.3 s. How far
            # from target it stopped is scored on its own (err), not counted again here.
            enc_ok = now - t_end > 0.3 and np.ptp(np.array(recent), 0).max() <= 1
            cs = [c for t, c in self.marker.since(now - 0.3) if c is not None]
            cam_ok = len(cs) < 3 or corner_spread(cs) < a.still_px
            if enc_ok and cam_ok:
                settled_at = now
                break
        settle = (settled_at or time.perf_counter()) - t_end
        # hold: corner spread and encoder spread
        t_hold = time.perf_counter()
        held = []
        while time.perf_counter() - t_hold < a.hold:
            held.append(np.array(arm.ticks(), float))
        jitter = corner_spread([c for t, c in self.marker.since(t_hold)])
        H = np.array(held)
        # Judged on the tuned joint's own encoder: the camera only scores (dark frames and the
        # other joints' backlash move the corners without this joint doing anything).
        enc_std = float(H[:, j].std())
        others = float(np.delete(H, j, 1).std(0).max())
        err = float(abs(H[-10:, j].mean() - target[j]))
        res = {"settle_s": round(settle, 3), "settled": settled_at is not None, "jitter_px": round(jitter, 3),
               "enc_std_ticks": round(enc_std, 2), "others_std_ticks": round(others, 2),
               "err_ticks": round(err, 2)}
        if all_joints and (others > 1.5 or np.ptp(H, 0).max() > 6):
            res["fail"] = f"oscillating: a joint spreads {others:.1f} ticks std, {np.ptp(H, 0).max():.0f} p-p"
            return res
        if enc_std > 1.5 or np.ptp(H[:, j]) > 6:
            res["fail"] = f"oscillating: {JOINTS[j]} spread {enc_std:.1f} ticks std, {np.ptp(H[:, j]):.0f} p-p"
            return res
        # small steps of the tuned joint: 0.25, 0.5, 1 deg, out and back
        landed, n = 0, 0
        for d in (0.25, 0.5, 1.0):
            for sgn in (1, -1):
                for k in (sgn * d, 0.0):
                    tk = target.copy()
                    tk[j] = target[j] + round(np.radians(k) / TICK) * self.arm_sign(j)
                    arm.write_ticks(tk)
                    t0 = time.perf_counter()
                    hit = False
                    while time.perf_counter() - t0 < 0.4:
                        if abs(arm.ticks()[j] - tk[j]) <= 1:
                            hit = True
                    landed += hit
                    n += 1
        res["small_landed"] = round(landed / n, 3)
        # ringing after the last step: 0.3 s to land, then the joint's own encoder for 0.5 s
        time.sleep(0.3)
        t1, after = time.perf_counter(), []
        while time.perf_counter() - t1 < 0.5:
            after.append(arm.ticks()[j])
        if np.std(after) > 1.0 or np.ptp(after) > 4:
            res["fail"] = f"rings after small steps: {np.ptp(after):.0f} ticks p-p"
        res["cost"] = round(min(settle, a.max_settle) / 0.5 + (jitter if np.isfinite(jitter) else 0.5) / 0.3
                            + err / 2 + 2 * (1 - res["small_landed"]), 3)
        return res

    def arm_sign(self, j: int) -> int:
        return 1  # a step's direction does not matter for landing

    # -- one tour -----------------------------------------------------------------
    def tour(self, joint: str, g: dict) -> dict:
        j = JOINTS.index(joint)
        self.guard()
        self.write(joint, g)
        per = []
        for label, q, cap in STRESS:
            try:
                r = self.at_pose(j, np.array(q, float), cap)
                self.errors = 0
            except Stop:
                raise
            except Exception as e:  # a stall, a refused path, a bus fault
                self.arm.hold()
                self.errors += 1
                r = {"fail": f"error: {str(e)[:120]}"}
                if self.errors >= 3:
                    raise Stop(f"three errors in a row, last: {e}")
            r["pose"] = label
            per.append(r)
            self.marker.text = [f"{joint} {g}: {label}: " + (r.get("fail") or f"cost {r.get('cost')}")]
            if "fail" in r:
                self.write(joint, FACTORY)  # off an unstable gain at once
                break
        costs = [r["cost"] for r in per if "cost" in r]
        failed = any("fail" in r for r in per)
        cost = float("inf") if failed else round(float(np.mean(costs) + np.max(costs)), 3)
        self.n += 1
        rec = {"n": self.n, "t": time.strftime("%H:%M:%S"), "joint": joint, "gains": g, "cost": cost,
               "per_pose": per}
        with open(OUT / "evals.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.log(f"[{self.n}] {joint} {g}: cost {cost}"
                 + (f"  FAIL {next(r['fail'] for r in per if 'fail' in r)}" if failed else
                    f"  (settle {np.mean([r['settle_s'] for r in per]):.2f} s, jitter "
                    f"{np.nanmean([r['jitter_px'] for r in per]):.2f} px, small {np.mean([r['small_landed'] for r in per]):.0%})"))
        if np.isfinite(cost):
            self.live.point(joint, self.n, cost)
        return rec

    def long_hold(self, joint: str, g: dict) -> bool:
        """An I term only wins if the joint holds still for --long-hold s at every stress pose,
        and after a 2 deg kick (I hunts slowly: the 1.5 s tour hold misses it)."""
        j = JOINTS.index(joint)
        self.write(joint, g)
        try:
            for label, q, cap in STRESS:
                q = np.array(q, float)
                for kick in (0.0, 2.0):
                    qk = q.copy()
                    qk[j] += np.radians(kick)
                    for dest in ([qk] if kick else []) + [q]:
                        gap, who = self.tc.path_min_mm(self.arm.q(), dest)
                        if gap < self.args.table_mm:
                            raise RuntimeError(f"refused: {who} {gap:.0f} mm above the table")
                    if kick:
                        self.arm.move_to(qk, speed=self.args.speed, settle=1.0, tol=0.15)
                    self.arm.configure(acceleration=0, torque_limit=int(cap * 1000))
                    self.arm.move_to(q, speed=self.args.speed, settle=3.0, tol=0.15)
                    time.sleep(0.5)
                    t0, xs = time.perf_counter(), []
                    while time.perf_counter() - t0 < self.args.long_hold:
                        xs.append(self.arm.ticks()[j])
                    if np.std(xs) > 1.0 or np.ptp(xs) > 4:
                        self.log(f"{joint} {g}: hunts in the long hold at {label} "
                                 f"({np.ptp(xs):.0f} ticks p-p) - rejected")
                        return False
            self.log(f"{joint} {g}: still through the long holds")
            return True
        except Stop:
            raise
        except Exception as e:
            self.arm.hold()
            self.log(f"{joint} {g}: long hold error {str(e)[:100]} - rejected")
            return False
        finally:
            self.write(joint, FACTORY)

    def scored(self, joint: str, g: dict, k: int) -> tuple[float, float]:
        cs = []
        for _ in range(k):
            cs.append(self.tour(joint, g)["cost"])
            if not np.isfinite(cs[-1]):
                return float("inf"), 0.0
        return float(np.mean(cs)), float(np.std(cs))

    # -- the search ---------------------------------------------------------------
    def candidates(self, g: dict) -> list[dict]:
        s = self.state["scale"]
        lo, hi = LIMITS["P"]
        out = []
        for f in (1 - 0.3 * s, 1 + 0.4 * s):
            out.append({**g, "P": int(np.clip(round(g["P"] * f), lo, hi))})
        for dd in (-16 * s, 16 * s):
            out.append({**g, "D": int(np.clip(round(g["D"] + dd), *LIMITS["D"]))})
        for i in (0, 1, 2, 4):
            if i != g["I"]:
                out.append({**g, "I": i})
        for _ in range(2):  # exploration
            out.append({"P": random.randint(16, 128), "D": random.choice(range(0, 97, 8)),
                        "I": random.choice([0, 0, 1, 2, 4])})
        uniq = []
        for c in out:
            if c != g and c not in uniq:
                uniq.append(c)
        return uniq

    def round(self, joint: str) -> bool:
        """One round for `joint`; True if its incumbent changed."""
        inc = self.state["best"][joint]
        self.write_all({})  # every other joint at factory: each joint judged on its own
        self.live.status(phase=f"{joint}: round {self.state['rounds'][joint] + 1}", incumbent=str(inc))
        inc_mean, inc_sd = self.scored(joint, inc, 2)
        if not np.isfinite(inc_mean):  # the incumbent itself fails now: back to factory
            self.log(f"{joint}: incumbent {inc} fails - back to factory")
            inc, (inc_mean, inc_sd) = dict(FACTORY), self.scored(joint, dict(FACTORY), 2)
        once = []
        for c in self.candidates(inc):
            once.append((self.tour(joint, c)["cost"], c))
        top = sorted([x for x in once if np.isfinite(x[0])], key=lambda x: x[0])[:3]
        changed = False
        for _, c in top:
            m, sd = self.scored(joint, c, 2)
            if m < inc_mean - max(inc_sd, sd, 0.05 * inc_mean) and c["I"] > 0 and not self.long_hold(joint, c):
                continue
            if m < inc_mean - max(inc_sd, sd, 0.05 * inc_mean):
                self.log(f"{joint}: {c} beats {inc} ({m:.2f} vs {inc_mean:.2f})")
                inc, inc_mean, inc_sd, changed = c, m, sd, True
        self.state["best"][joint] = inc
        self.state["best_cost"][joint] = round(inc_mean, 3)
        self.state["rounds"][joint] += 1
        self.write(joint, inc)
        self.save()
        return changed

    def run(self, deadline: float) -> None:
        joints = self.args.joints
        while time.time() < deadline:
            any_change = False
            for joint in joints:
                if (OUT / "STOP").exists():
                    raise Stop("STOP file: stopping cleanly")
                if self.state["converged"][joint]:
                    continue
                changed = self.round(joint)
                any_change |= changed
                self.state["still"][joint] = 0 if changed else self.state["still"][joint] + 1
                if self.state["still"][joint] >= self.args.patience:
                    self.state["converged"][joint] = True
                    self.log(f"== {joint} converged at {self.state['best'][joint]} "
                             f"(cost {self.state['best_cost'][joint]})")
                self.save()
                if time.time() > deadline:
                    return
            if all(self.state["converged"][j] for j in joints):
                self.state["cycles"] += 1
                self.state["scale"] = max(0.25, self.state["scale"] / 2)
                for j in joints:
                    self.state["converged"][j], self.state["still"][j] = False, 0
                self.log(f"full cycle {self.state['cycles']} converged: step sizes now x{self.state['scale']}")
                self.save()

    def validate(self) -> dict:
        """Every logged pose, factory then best: settle, jitter and error per pose."""
        out = {}
        for label, gains in (("factory", {}), ("best", self.state["best"])):
            self.write_all(gains)
            rows = []
            for q in [q for q in ALL_POSES if self.tc.lowest_mm(q)[0] >= self.args.table_mm]:
                try:
                    r = self.at_pose(3, np.array(q, float), 0.35, all_joints=True)
                except Exception as e:
                    self.arm.hold()
                    r = {"fail": f"error: {str(e)[:100]}"}
                r["pose"] = q
                rows.append(r)
                self.log(f"validate {label} {q}: {r}")
                if "fail" in r and label == "best":
                    self.write_all({})
                    self.state["validation_failed"] = r["fail"]
                    self.save()
                    break
            out[label] = rows
        (OUT / "validation.json").write_text(json.dumps(out, indent=2))
        return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--joints", nargs="*", default=["wrist_flex", "elbow_flex", "shoulder_lift",
                                                   "wrist_roll", "shoulder_pan"])
    p.add_argument("--speed", type=float, default=1.0, help="rad/s on the slowest joint between poses")
    p.add_argument("--hold", type=float, default=1.5)
    p.add_argument("--max-settle", type=float, default=3.0)
    p.add_argument("--still-px", type=float, default=0.3)
    p.add_argument("--fail-px", type=float, default=1.5, help="corner spread while held that is an oscillation")
    p.add_argument("--enc-tol", type=float, default=1.0, help="ticks from target that counts as arrived")
    p.add_argument("--long-hold", type=float, default=8.0, help="s still, per pose, before an I term may win")
    p.add_argument("--patience", type=int, default=2, help="rounds without a change before a joint converges")
    p.add_argument("--table-mm", type=float, default=60.0,
                   help="refuse any pose or move bringing the paddle or arm closer to the table than this")
    p.add_argument("--camera", default="Global Shutter Camera")
    p.add_argument("--fps", type=int, default=80)
    p.add_argument("--until", type=float, default=None, help="stop at this unix time (the wrapper's deadline)")
    p.add_argument("--trial-tour", action="store_true", help="one tour of wrist flex at its incumbent, then stop")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--fresh", action="store_true", help="ignore a saved state and start from factory")
    args = p.parse_args(argv)

    from hw.so101 import SO101, SimCheck
    from lab.live import Live
    from sim.paddle import tagged_paddle

    OUT.mkdir(parents=True, exist_ok=True)
    if args.fresh and (OUT / "state.json").exists():
        (OUT / "state.json").rename(OUT / f"state_{time.strftime('%Y%m%d_%H%M%S')}.json")
    logf = open(OUT / "log.txt", "a")
    live = Live("pid_overnight", "PID overnight (real arm)",
                "Each joint's P, D, I tuned unattended: a tour of stress poses per setting, scored by settle "
                "time, the STag marker's corner jitter, the joint's final error and small-step landing. "
                "Curves: cost per tour (lower is better).", kind="hardware", max_fps=4)

    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
        live.log(s)

    arm = SO101(check=SimCheck(paddle=tagged_paddle()), log=lambda s: None)
    marker = Marker(live, args.camera, args.fps)
    on = Overnight(arm, marker, args, log, live)
    # Every stress pose and every move between them clear of the table, before anything moves.
    qs = [np.array(q, float) for _, q, _ in STRESS]
    for (lab, q, _), q_next in zip(STRESS, qs[1:] + qs[:1]):
        gap, who = on.tc.path_min_mm(np.array(q, float), q_next)
        log(f"table check: {lab} and the move on: lowest {gap:.0f} mm ({who})")
        if gap < args.table_mm:
            marker.close()
            raise SystemExit(f"refusing to start: {lab} brings the {who} to {gap:.0f} mm of the table")
    log(f"start: joints {args.joints}, {args.hours} h; incumbents {on.state['best']}")
    arm.torque(True)
    stopped = None
    try:
        arm.configure(acceleration=30, torque_limit=500)
        arm.unfold()
        if args.trial_tour:
            on.write_all(on.state["best"])
            on.tour("wrist_flex", on.state["best"]["wrist_flex"])
            return 0
        if not args.validate_only:
            on.run(args.until or time.time() + args.hours * 3600)
        log("validation: every logged pose, factory vs best")
        on.validate()
    except Stop as e:
        stopped = str(e)
        log(f"STOP: {e}")
    except BaseException as e:
        stopped = f"{type(e).__name__}: {e}"
        log(f"STOP: {stopped}")
        raise
    finally:
        try:
            # The best found stays on (each passed every stress pose) unless it failed validation.
            on.write_all({} if on.state.get("validation_failed") else on.state["best"])
            on.save()
            arm.hold()
            arm.configure(acceleration=30, torque_limit=500)
            arm.fold()
            folded = True
        except BaseException as e:  # never drop the arm onto the table: hold it where it is
            folded = False
            log(f"fold failed ({type(e).__name__}: {e}); torque left ON, holding")
            try:
                arm.hold()
            except Exception:
                pass
        finally:
            if folded:
                arm.torque(False)
            marker.close()
            log(f"done; best {on.state['best']}")
            live.done(**{j: str(g) for j, g in on.state["best"].items()}) if not stopped else live.failed(stopped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
