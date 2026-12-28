"""What each Bounce 7 training stage really does, measured in the sim (not read from the settings).

    .venv/bin/python -m fr3.bounce.stages [--tries 8]  ->  out/fr3/bounce/stages.json

Runs the planner alone (the network's zero answer) in each stage's world and measures: where the ball is put down, how
far the ball filter's position is from the true ball (in flight and at rest), the arm's delay and smoothing as drawn,
how many controller ticks came late, the joint reading error, the base's swing, what the clamper cut, and the reward
weights. Beside each, the number measured on the real rig.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from fr3.dash import paths

REAL = {  # measured on the rig (fr3.bounce.train, comments above B7)
    "ball pixel wobble, px (1 sigma)": "0.68-0.99 median, 1.5-1.65 p90",
    "ball at rest, filtered, sd x / y / z mm": "1.0-2.3 / 1.3-3.4 / 0.1-0.6 (12 live runs)",
    "two cameras' disagreement, mm": "2-3",
    "arm delay, ms": "60-70 at speed, 50 slow",
    "arm smoothing, ms": "~60 at speed, 160 slow",
    "late ticks": "loop median 11.6 ms: ~14% fewer ticks than 100 Hz; max stall 147 ms",
    "joint reading noise, deg": "0.0002-0.002",
}


def one(args):
    k, seed = args
    from fr3.bounce import core, env as E, train as TR
    w = replace(TR.B7_STAGES[k][1], seconds=20.0)
    env = E.BounceEnv(w, seed=seed)
    env.sim.record = True
    env.reset()
    s = env.sim
    start = (s.ball.p - s.geo.c_home)[:2]
    done, parts = False, []
    while not done:
        _, _, a, b, info = env.step(np.zeros(core.N_ACT))
        done = a or b
        if info["parts"]:
            parts.append(info["parts"])
    tr = s.trace
    # from 0.3 s on (the filter's state is zero before Camera A's first frame), while both agree on the ball's mode
    fly = np.array([x["est"] - x["ball"] for x in tr if x["t"] > 0.3 and x["est_mode"] == "fly" and x["mode"] == "fly"]).reshape(-1, 3)
    rest = np.array([x["est"] - x["ball"] for x in tr if x["t"] > 0.3 and x["est_mode"] == "rest" and x["mode"] == "roll"]).reshape(-1, 3)
    q = np.degrees(np.array([x["q"] for x in tr]))
    return {"stage": k, "start_mm": float(np.linalg.norm(start) * 1e3), "fly_err_mm": (fly * 1e3).tolist()[::5],
            "rest_err_mm": (rest * 1e3).tolist()[::5], "delay_ms": s.w["arm_delay"] * 1e3, "tau_ms": s.w["arm_tau"] * 1e3,
            "px": s.w["px"], "cal_mm": float(np.linalg.norm(s.w["cal_dp"]) * 1e3), "late": s.n_late / max(s.ticks, 1),
            "bias_deg": float(np.degrees(np.abs(s.joint_bias).max())), "jitter_deg": float(np.degrees(s.arm.jitter)),
            "base_deg": float(np.ptp(q[:, 0])), "lock": s.geo.lock, "clamp": dict(s.clamp.n) if s.clamp else None,
            "hits": info["hits"], "smooth_w": w.smooth_w, "drift": float(np.linalg.norm(s.w.get("drift", np.zeros(3)))),
            "pull_x": float(s.w["g"][0]), "shake_mm": float(w.shake_mm), "kick": w.kick_v, "level": w.level_deg,
            "motion": [p.get("flaw_motion", 0) for p in parts], "stay": [p.get("flaw_stay", 0) for p in parts]}


def main(argv=None) -> int:
    from fr3.bounce import train as TR
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=8)
    a = ap.parse_args(argv)
    jobs = [(k, 7_700_000 + i) for k in range(len(TR.B7_STAGES)) for i in range(a.tries)]
    with mp.get_context("spawn").Pool(7) as p:
        rows = p.map(one, jobs)
    out = {"real": REAL, "stages": []}
    # robust sd (1.4826 x median absolute deviation): a ball that rolled off the paddle leaves the filter's last guess
    # far behind, which is not the noise the question is about
    def sd(v):
        v = np.array(v).reshape(-1, 3)
        return [round(float(x), 1) for x in 1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)] if len(v) else None
    for k, name in enumerate(TR.B7_NAMES):
        r = [x for x in rows if x["stage"] == k]
        fly = [e for x in r for e in x["fly_err_mm"]]
        rest = [e for x in r for e in x["rest_err_mm"]]
        c = {key: sum(x["clamp"][key] for x in r) for key in r[0]["clamp"]}
        st = {"stage": name,
              "ball put down, mm from the middle": [round(min(x["start_mm"] for x in r)), round(max(x["start_mm"] for x in r))],
              "sideways shove each bounce, m/s": r[0]["kick"],
              "push away from the robot each bounce, m/s": [round(min(x["drift"] for x in r), 3), round(max(x["drift"] for x in r), 3)],
              "tilt pulls away (gravity x > 0) in tries": f'{sum(x["pull_x"] > 0 for x in r)} of {len(r)}',
              "camera shake per 1500 deg/s2, mm": r[0]["shake_mm"], "paddle off level, up to deg": r[0]["level"],
              "pixel wobble drawn, px": [round(min(x["px"] for x in r), 2), round(max(x["px"] for x in r), 2)],
              "camera place error drawn, mm": [round(min(x["cal_mm"] for x in r), 1), round(max(x["cal_mm"] for x in r), 1)],
              "ball filter error in flight, sd x/y/z mm": sd(fly), "ball filter error at rest, sd x/y/z mm": sd(rest),
              "ball filter bias in flight, x/y/z mm": [round(float(x), 1) for x in np.median(np.array(fly).reshape(-1, 3), 0)] if fly else None,
              "arm delay drawn, ms": [round(min(x["delay_ms"] for x in r)), round(max(x["delay_ms"] for x in r))],
              "arm smoothing drawn, ms": [round(min(x["tau_ms"] for x in r)), round(max(x["tau_ms"] for x in r))],
              "late ticks, measured": round(float(np.mean([x["late"] for x in r])), 3),
              "joint zero error, up to deg": round(max(x["bias_deg"] for x in r), 3),
              "joint reading noise, deg": round(r[0]["jitter_deg"], 3),
              "base swing, deg (locked)": round(max(x["base_deg"] for x in r), 4), "base lock": r[0]["lock"],
              "clamper cut (ticks)": c, "smoothness and stay-home weight": r[0]["smooth_w"],
              "planner alone, hits in 20 s": [x["hits"] for x in r]}
        out["stages"].append(st)
    path = paths.ROOT / "out" / "fr3" / "bounce" / "stages.json"
    path.write_text(json.dumps(out, indent=1))
    for st in out["stages"]:
        print(st["stage"])
        for key, v in st.items():
            if key != "stage":
                print(f"   {key}: {v}")
    print("real rig:", json.dumps(REAL, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
