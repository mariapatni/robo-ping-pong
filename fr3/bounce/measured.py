"""The sim world our recordings describe (2026-12-15), and the exam a bounce policy takes in it.

    .venv/bin/python -m fr3.bounce.measured fr3-bounce8 --tries 100       # writes out/fr3/bounce/exam-<id>.json

Measured: bounciness, arm lag (12 logs), camera timing, pixel noise and misses, how fast real tosses leave.
Guesses: grip (mu), bounce scatter, the paddle's and cameras' small tilts.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from fr3.dash import paths

from . import sim as S

HOME_DEG = (0.0, -110.0, -115.0, 45.0, 90.0, 90.0)
ROOM_DEG = (20.0, (22.0, 35.0), 35.0, 35.0, 30.0, 25.0)
MEASURED = S.World(
    stereo=True, real_cams=True, home_deg=HOME_DEG, room_deg=ROOM_DEG, clamp=True, seconds=28.0,
    e=(0.73, 0.81), e_speed=(0.0, 0.01), mu=(0.25, 0.6), bump_deg=(0.3, 1.2),
    arm_delay=(0.038, 0.052), arm_tau=(0.042, 0.051), vmax_deg=(120.0, 120.0), acc_deg=(1500.0, 1500.0), track_deg=0.02,
    joint_bias_deg=0.2, fps=(81.0, 84.0), cam_lat=(0.028, 0.034), lat_jit=0.004, late_p=0.04, late_s=(0.04, 0.13),
    px=(0.5, 1.5), rad_px=(0.3, 0.9), rad_scale=(0.78, 0.9), miss=(0.02, 0.12), stamp_ms=4.0, stamp_jit_ms=2.5,
    false_rate=0.005, cal_mm=10.0, cal_deg=0.3, level_deg=1.0, face_deg=1.5, start_r=0.03, start_v=0.02,
    late_tick=0.005, stall_p=0.0002)


class RealBall(S.Ball):
    """Deader near the rim (two real hits 50-70 mm out kept 0.59), and off the first toss faster than the paddle's own
    path allows (3 of 3 clean runs, about 0.3 m/s; cause unknown: arm, flex or camera height)."""

    kick = (0.05, 0.4)  # m/s

    def step(self, t, T, Tp, Tpp, g):
        w = self.w
        w.setdefault("e0", w["e"])
        rel = self.p - T[:3, 3]
        r = np.linalg.norm(rel - (rel @ T[:3, 2]) * T[:3, 2])
        w["e"] = w["e0"] - 0.18 * min(1.0, max(0.0, (r - 0.045) / 0.015))
        n0 = len(self.events)
        out = super().step(t, T, Tp, Tpp, g)
        if not w.get("kicked") and any(y[1] == "leave" and y[4][2] > 0.6 for y in self.events[n0:]):
            w["kicked"] = 1
            self.v = self.v + np.array([0, 0, self.rng.uniform(*self.kick)])
        return out


class MeasuredSim(S.Sim):
    ball_class = RealBall


def true_hits(events) -> int:
    """Hits after the first toss until the ball lies down, counted from the true ball (grazes left out)."""
    n, last, rel = 0, -9.0, None
    for y in events:
        if y[1] == "leave":
            rel, last = y[0] if rel is None else rel, max(last, y[0])
        elif y[1] == "lie" and rel is not None and y[0] > rel + 0.15:
            break
        elif y[1] == "bounce":
            n += y[0] - last > 0.15
            last = y[0]
    return n


_keep = {}


def one(job):
    pid, seed, kw = job
    from .evaluate import brain_for
    if pid not in _keep:
        _keep[pid] = (brain_for(pid)[1], S.real_cameras())
    B, cams = _keep[pid]
    s = MeasuredSim(replace(MEASURED, **kw), bouncer=B, cams_nominal=cams, clamp=_keep.get("clamp")).reset(seed=seed)
    c = _keep["clamp"] = s.clamp
    on, low, pv, acc, t0 = np.isfinite(c.line), 9.0, s.arm.cv.copy(), 0.0, None
    while not s.done:
        s.tick()
        low = min(low, float((c._h(s.arm.q) - c.line)[on].min()))
        acc, pv = max(acc, float(np.abs(s.arm.cv - pv).max()) / S.TICK), s.arm.cv.copy()
        if s.bot.tosses and t0 is None:
            t0 = s.t
        if t0 is not None and s.t > t0 + 21:
            s.cause = "time"
            break
    return {"seed": seed, "hits": int(true_hits(s.ball.events)) if t0 else 0, "counted": s.bot.n_bounce, "cause": s.cause, "over": s.bot.over,
            "tossed": t0 is not None, "start_s": t0, "arm_over_line_cm": low * 100, "deg_s": float(np.degrees(s.max_joint_v)),
            "deg_s2": float(np.degrees(acc)), "guard": s.guard_why}


def exam(pid, tries=100, seed=64_000_000, procs=7, **world) -> dict:
    with mp.get_context("spawn").Pool(procs) as P:
        R = P.map(one, [(pid, seed + i, world) for i in range(tries)], chunksize=2)
    h = np.array([r["hits"] for r in R])
    return {"tries": tries, "median": float(np.median(h)), "reach_10": float(np.mean(h >= 10)), "reach_20": float(np.mean(h >= 20)), "best": int(h.max()),
            "tossed": float(np.mean([r["tossed"] for r in R])), "arm_over_line_cm": round(min(r["arm_over_line_cm"] for r in R), 2),
            "deg_s": round(max(r["deg_s"] for r in R), 1), "deg_s2": round(max(r["deg_s2"] for r in R)), "guard_ends": sum(bool(r["guard"]) for r in R),
            "counter_off_by": float(np.median([abs(r["hits"] - r["counted"]) for r in R])), "hits": h.tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--tries", type=int, default=100)
    a = ap.parse_args(argv)
    r = exam(a.policy, a.tries)
    out = paths.ROOT / "out" / "fr3" / "bounce" / f"exam-{a.policy}.json"
    out.write_text(json.dumps(r, indent=1))
    print({k: v for k, v in r.items() if k != "hits"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
