"""Test bounce controllers on worlds they never trained on, one flaw at a time and all together.

    .venv/bin/python -m fr3.bounce.evaluate                      every fr3-bounce-* policy and the planner alone
    .venv/bin/python -m fr3.bounce.evaluate --ids planner fr3-bounce-1 --tries 96

Every row plays the same seeds: same balls, same arms, same cameras. Each policy runs with its own frozen copy of the
controller (fr3/policies/<id>/deploy.py), so a later change to core.py never changes an old policy's numbers.

Writes out/fr3/bounce/eval.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np

from fr3.dash import paths

from . import core
from .sim import CALM, Sim, World

OUT = paths.ROOT / "out" / "fr3" / "bounce"
TEST_SEED = 2_000_000  # training draws seeds from a far larger range at random; these are fixed
SECONDS = 30.0
PROCS = int(__import__("os").environ.get("BOUNCE_PROCS", 6))

# One flaw at a time: everything else pinned to its middle (sim.CALM), this one pushed to or past its edge.
NOISES = {
    "none": {},
    "pixel noise x2": {"px": (1.6, 2.4)},
    "size noise x2 (depth)": {"rad_px": (1.2, 1.8)},
    "camera 70-100 ms late": {"cam_lat": (0.070, 0.100)},
    "camera 2x off (12 mm, 0.6 deg)": {"cal_mm": 12.0, "cal_deg": 0.6},
    "15% of frames missed": {"miss": (0.15, 0.15)},
    "dead ball (bounce 0.65-0.75)": {"e": (0.65, 0.75)},
    "lively ball (bounce 0.90-0.95)": {"e": (0.90, 0.95)},
    "bumpy rubber (2-3 deg)": {"bump_deg": (2.0, 3.0)},
    "slippery rubber (grip 0.1-0.2)": {"mu": (0.1, 0.2)},
    "arm 40-60 ms late": {"arm_delay": (0.040, 0.060)},
    "arm 80-100 ms smoothing": {"arm_tau": (0.080, 0.100)},
    "slow joints (100-120 deg/s)": {"vmax_deg": (100.0, 120.0)},
    "weak joints (1500-2000 deg/s2)": {"acc_deg": (1500.0, 2000.0)},
    "paddle 3 deg off level": {"level_deg": 3.0},
    "spin lift x2": {"magnus": (0.008, 0.012)},
}


def load_core(pid: str):
    """The policy's own controller: its frozen deploy.py, and its network."""
    d = paths.POLICIES / pid
    spec = importlib.util.spec_from_file_location(f"bounce_{pid.replace('-', '_')}", d / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = np.load(d / "weights.npz")
    n = sum(k.startswith("W") for k in w.files)
    return mod, mod.Net([(w[f"W{i}"], w[f"b{i}"]) for i in range(n)])


def brain_for(pid: str):
    """(brain, Bouncer class). 'planner' is the hand-written controller alone (no network)."""
    if pid == "planner":
        return core.Zero(), core.Bouncer
    if pid.startswith("planner@"):  # the planner alone, as frozen with that policy (its baseline)
        mod, _ = load_core(pid.split("@", 1)[1])
        return mod.Zero(), mod.Bouncer
    mod, net = load_core(pid)
    return net, mod.Bouncer


def world_for(pid: str, base: World | None = None) -> World:
    w = base or World()
    if "stereo" in pid:
        w = replace(w, stereo=True)
    return w


def one(args):
    pid, seed, world = args
    brain, Bouncer = brain_for(pid)
    s = Sim(world, bouncer=Bouncer).reset(seed=seed)
    t0 = time.process_time()
    decisions = 0
    while s.run_until_decision():
        s.bot.decide(brain(s.bot.obs(s.t)))
        decisions += 1
    rally = [L for L in s.bot.log if L["kind"] == "hit"]
    apex = [L["seen_apex"] for L in s.bot.log if L.get("seen_apex") is not None]
    err = [np.hypot(*L["err_mm"]) for L in s.bot.log if L.get("err_mm") is not None and L["kind"] == "hit"]
    first_hit = next((L["t_plan"] for L in s.bot.log if L["kind"] == "launch"), None)
    return {"seed": seed, "cause": s.cause, "t": s.t, "hits": s.bot.n_bounce, "rally_hits": len(rally),
            "launches": sum(L["kind"] == "launch" for L in s.bot.log), "apex_med": float(np.median(apex)) if apex else 0.0,
            "big": int(sum(a > 0.15 for a in apex)), "err_mm": float(np.median(err)) if err else None,
            "first_toss_s": first_hit, "cpu_s": time.process_time() - t0, "decisions": decisions}


def summary(rows) -> dict:
    h = np.array([r["hits"] for r in rows])
    t = np.array([r["t"] for r in rows])
    errs = [r["err_mm"] for r in rows if r["err_mm"] is not None]
    return {"tries": len(rows), "hits_mean": float(h.mean()), "hits_median": float(np.median(h)), "seconds_mean": float(t.mean()),
            "full_time": float(np.mean([r["cause"] == "time" and r["hits"] > 0 for r in rows])),
            "ten_plus": float(np.mean(h >= 10)), "launched": float(np.mean([r["launches"] > 0 for r in rows])),
            "reached_15cm": float(np.mean([r["big"] > 0 for r in rows])), "pred_err_mm": float(np.median(errs)) if errs else None,
            "causes": {c: int(sum(r["cause"] == c for r in rows)) for c in sorted({r["cause"] for r in rows})}}


def play(pool, pid, world, tries=48, seed=TEST_SEED) -> dict:
    rows = pool.map(one, [(pid, seed + i, world) for i in range(tries)])
    return {**summary(rows), "rows": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Bounce controllers on unseen worlds.")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--tries", type=int, default=64)
    p.add_argument("--noises", action="store_true", help="also one flaw at a time")
    p.add_argument("--noise-tries", type=int, default=48)
    p.add_argument("--stereo", action="store_true", help="also with a second camera")
    p.add_argument("--wide", action="store_true", help="also in a world 1.6 times wilder (Bounce 2's)")
    p.add_argument("--real-cams", action="store_true", help="both cameras where the newest two-camera calibration put them")
    p.add_argument("--out", default=str(OUT / "eval.json"))
    a = p.parse_args(argv)
    ids = a.ids or ["planner"] + sorted(d.name for d in paths.POLICIES.glob("fr3-bounce-*") if (d / "weights.npz").exists())
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"made": time.strftime("%Y-%m-%d %H:%M"), "seconds": SECONDS, "tries": a.tries, "kind": "sim", "rows": {}}
    with mp.get_context("spawn").Pool(PROCS) as pool:
        for pid in ids:
            base = world_for(pid, World(seconds=SECONDS))
            if a.real_cams:
                base = replace(base, stereo=True, real_cams=True)
            r = {"all": play(pool, pid, base, a.tries)}
            print(pid, "all", {k: v for k, v in r["all"].items() if k != "rows"}, flush=True)
            if a.stereo and not base.stereo:
                r["stereo"] = play(pool, pid, replace(base, stereo=True), a.tries)
                print(pid, "stereo", {k: v for k, v in r["stereo"].items() if k != "rows"}, flush=True)
            if a.wide:
                r["wide"] = play(pool, pid, replace(base, scale=1.6), a.tries)
                print(pid, "wide", {k: v for k, v in r["wide"].items() if k != "rows"}, flush=True)
            if a.noises:
                for name, kw in NOISES.items():
                    w = replace(CALM, seconds=SECONDS, stereo=base.stereo, real_cams=base.real_cams, **kw)
                    r[name] = play(pool, pid, w, a.noise_tries)
                    print(pid, name, {k: v for k, v in r[name].items() if k not in ("rows", "causes")}, flush=True)
            res["rows"][pid] = r
            json.dump(res, open(a.out, "w"), indent=1)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
